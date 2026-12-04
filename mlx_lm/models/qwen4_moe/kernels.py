"""Fused Metal kernels for decode with few tokens (one sequence).

All weights are 4-bit affine with group size 64. A kernel replaces a chain of
small ops by one dispatch: at decode the dispatch count sets the speed.
"""

import mlx.core as mx

__all__ = [
    "attn_prep",
    "attn_sdpa",
    "embed",
    "gdn_post",
    "gdn_prep",
    "hc_down",
    "hc_up_mix",
    "moe_down_inject",
    "moe_logits",
    "moe_up",
    "ple_gate",
    "ple_lookup",
    "qmv",
    "qmv_inject",
]

_EPS = "1e-6f"

_MSL_TYPES = {
    mx.float32: "float",
    mx.float16: "half",
    mx.uint32: "uint32_t",
    mx.int32: "int",
    mx.int64: "int64_t",
    mx.uint8: "uint8_t",
}

_MSL_ATTRIBUTES = """
    uint3 thread_position_in_grid [[thread_position_in_grid]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]"""


class Kernel:
    """A Metal kernel body. It runs as an MLX custom kernel (one graph node per
    call), or as a function of a kernel program (see program.py)."""

    def __init__(
        self,
        name: str,
        inputs: list[str],
        outputs: list[str],
        source: str,
        header: str = "",
        scalars: tuple[str, ...] = (),
    ):
        self.name = name
        self.inputs = inputs
        self.outputs = outputs
        self.source = source
        self.header = header
        # Inputs that are int scalars, not arrays.
        self.scalars = scalars
        self._fast = None

    def __call__(self, **kwargs):
        if self._fast is None:
            self._fast = mx.fast.metal_kernel(
                name=self.name,
                input_names=self.inputs,
                output_names=self.outputs,
                source=self.source,
                header=self.header,
            )
        return self._fast(**kwargs)

    def msl(self, fn: str, in_dtypes: list, out_dtypes: list, template: list) -> str:
        """The kernel as a Metal function `fn`. The buffers are the array inputs,
        the outputs, then the scalars."""
        arrays = [n for n in self.inputs if n not in self.scalars]
        params = [
            f"const device {_MSL_TYPES[t]}* {n} [[buffer({i})]]"
            for i, (n, t) in enumerate(zip(arrays, in_dtypes, strict=True))
        ]
        base = len(params)
        params += [
            f"device {_MSL_TYPES[t]}* {n} [[buffer({base + i})]]"
            for i, (n, t) in enumerate(zip(self.outputs, out_dtypes, strict=True))
        ]
        base = len(params)
        params += [
            f"const constant int& {n} [[buffer({base + i})]]"
            for i, n in enumerate(self.scalars)
        ]
        defs = []
        for k, v in template:
            if isinstance(v, bool):
                defs.append(f"    constexpr bool {k} = {'true' if v else 'false'};")
            elif isinstance(v, int):
                defs.append(f"    constexpr int {k} = {v};")
            else:
                defs.append(f"    typedef {_MSL_TYPES[v]} {k};")
        return (
            f"[[kernel]] void {fn}(\n    "
            + ",\n    ".join(params)
            + ","
            + _MSL_ATTRIBUTES
            + ") {\n"
            + "\n".join(defs)
            + "\n"
            + self.source
            + "\n}\n"
        )


_HEADER = """
inline float sigmoid_f(float x) { return 1.0f / (1.0f + metal::exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + metal::exp(-x)); }

// 16 4-bit values from 8 bytes. The high value of a byte keeps its shift:
// the input holds x / 16 at the odd positions.
inline void load_w16(const device uint8_t* w, thread float* wv) {
    for (int i = 0; i < 8; i++) {
        uint8_t b = w[i];
        wv[2 * i] = float(b & 0x0f);
        wv[2 * i + 1] = float(b & 0xf0);
    }
}

inline float dot16(const thread float* x, const thread float* wv) {
    float acc = 0.0f;
    for (int i = 0; i < 16; i++) acc += x[i] * wv[i];
    return acc;
}
"""

# A simdgroup makes 4 output rows; a lane holds 16 values of each block of 512.
_ROW_SETUP = """
    constexpr int VPT = 16;
    constexpr int BLOCK = VPT * 32;
    constexpr int ROWS = 4;
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
"""

# Loads 16 values of each row of x (pointer xp, row stride XS) into xt, xsum.
_LOAD_X = """
        for (int s = 0; s < S; s++) {
            float sum = 0.0f;
            for (int i = 0; i < VPT; i += 2) {
                float a = xp[s * XS + i], b = xp[s * XS + i + 1];
                sum += a + b;
                xt[s][i] = a;
                xt[s][i + 1] = b * 0.0625f;
            }
            xsum[s] = sum;
        }
"""

_QMV = (
    _ROW_SETUP
    + """
    constexpr int XS = IN;
    int out_row = threadgroup_position_in_grid.y * (2 * ROWS) + gid * ROWS;
    const device uint8_t* ws = (const device uint8_t*)w + size_t(out_row) * (IN / 2) + lid * 8;
    auto sc = scales + size_t(out_row) * (IN / 64) + lid / 4;
    auto bi = biases + size_t(out_row) * (IN / 64) + lid / 4;
    auto xp = x + lid * VPT;

    float xt[S][VPT];
    float xsum[S];
    float wv[VPT];
    float res[ROWS][S];
    for (int r = 0; r < ROWS; r++) for (int s = 0; s < S; s++) res[r][s] = 0.0f;

    for (int k = 0; k < IN; k += BLOCK) {
"""
    + _LOAD_X
    + """
        for (int r = 0; r < ROWS; r++) {
            load_w16(ws + size_t(r) * (IN / 2), wv);
            float scale = sc[r * (IN / 64)];
            float bias = bi[r * (IN / 64)];
            for (int s = 0; s < S; s++) {
                res[r][s] += scale * dot16(xt[s], wv) + xsum[s] * bias;
            }
        }
        ws += BLOCK / 2;
        sc += BLOCK / 64;
        bi += BLOCK / 64;
        xp += BLOCK;
    }
"""
)

_qmv = Kernel(
    name="q4_qmv",
    inputs=["x", "w", "scales", "biases"],
    outputs=["y"],
    header=_HEADER,
    source=_QMV + """
    for (int r = 0; r < ROWS; r++) {
        for (int s = 0; s < S; s++) {
            float v = simd_sum(res[r][s]);
            if (lid == 0) y[s * OUT + out_row + r] = v;
        }
    }
""",
)


def qmv(x: mx.array, lin: tuple) -> mx.array:
    """x [S, IN] times a quantized matrix (w, scales, biases) of OUT rows."""
    w, scales, biases = lin
    S, IN = x.shape
    OUT = w.shape[0]
    return _qmv(
        inputs=[x, w, scales, biases],
        template=[("S", S), ("IN", IN), ("OUT", OUT)],
        grid=(64, OUT // 8, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(S, OUT)],
        output_dtypes=[mx.float32],
    )[0]


# The matrix product, then the result goes into every stream of h.
_qmv_inject = Kernel(
    name="q4_qmv_inject",
    inputs=["x", "gate", "w", "scales", "biases", "h", "dw"],
    outputs=["hn"],
    header=_HEADER,
    source=_ROW_SETUP + """
    constexpr int XS = IN;
    int out_row = threadgroup_position_in_grid.y * (2 * ROWS) + gid * ROWS;
    const device uint8_t* ws = (const device uint8_t*)w + size_t(out_row) * (IN / 2) + lid * 8;
    auto sc = scales + size_t(out_row) * (IN / 64) + lid / 4;
    auto bi = biases + size_t(out_row) * (IN / 64) + lid / 4;
    auto xp = x + lid * VPT;
    auto gp = gate + lid * VPT;

    float xt[S][VPT];
    float xsum[S];
    float wv[VPT];
    float res[ROWS][S];
    for (int r = 0; r < ROWS; r++) for (int s = 0; s < S; s++) res[r][s] = 0.0f;

    for (int k = 0; k < IN; k += BLOCK) {
        for (int s = 0; s < S; s++) {
            float sum = 0.0f;
            for (int i = 0; i < VPT; i += 2) {
                float a = xp[s * XS + i], b = xp[s * XS + i + 1];
                if (GATED) {
                    a *= sigmoid_f(gp[s * XS + i]);
                    b *= sigmoid_f(gp[s * XS + i + 1]);
                }
                sum += a + b;
                xt[s][i] = a;
                xt[s][i + 1] = b * 0.0625f;
            }
            xsum[s] = sum;
        }
        for (int r = 0; r < ROWS; r++) {
            load_w16(ws + size_t(r) * (IN / 2), wv);
            float scale = sc[r * (IN / 64)];
            float bias = bi[r * (IN / 64)];
            for (int s = 0; s < S; s++) {
                res[r][s] += scale * dot16(xt[s], wv) + xsum[s] * bias;
            }
        }
        ws += BLOCK / 2;
        sc += BLOCK / 64;
        bi += BLOCK / 64;
        xp += BLOCK;
        gp += BLOCK;
    }
    // Lane l writes row l / 4 of stream l % 4.
    int r_out = lid / HC, st = lid % HC;
    for (int s = 0; s < S; s++) {
        float v = 0.0f;
        for (int r = 0; r < ROWS; r++) {
            float t = simd_sum(res[r][s]);
            v = (r == r_out) ? t : v;
        }
        if (lid < ROWS * HC) {
            size_t i = size_t(s) * HC * D + st * D + out_row + r_out;
            hn[i] = h[i] + v * dw[s * R + LR + st];
        }
    }
""",
)


def qmv_inject(
    x: mx.array, lin: tuple, h: mx.array, dw: mx.array, gate: mx.array | None = None
) -> mx.array:
    """h plus (x [* sigmoid(gate)] times the matrix) in every stream, scaled by
    the inject factors in dw."""
    w, scales, biases = lin
    S, IN = x.shape
    D = w.shape[0]
    return _qmv_inject(
        inputs=[x, x if gate is None else gate, w, scales, biases, h, dw],
        template=[
            ("S", S),
            ("IN", IN),
            ("D", D),
            ("HC", h.shape[1] // D),
            ("R", dw.shape[1]),
            ("LR", 256),
            ("GATED", gate is not None),
        ],
        grid=(64, D // 8, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[mx.float32],
    )[0]


# The per-stream RMS norm, the mix down, and its activations. A threadgroup
# makes ROWS rows; each of its simdgroups takes one block of 512 inputs, so a
# thread has few loads.
_hc_down = Kernel(
    name="q4_hc_down",
    inputs=["h", "nw", "w", "scales", "biases"],
    outputs=["dw", "rinv"],
    header=_HEADER,
    source="""
    constexpr int IN = HC * D;
    constexpr int VPT = 16;
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = IN / BLOCK;
    constexpr int BPS = D / BLOCK;
    threadgroup float pss[NB * S];
    threadgroup float pres[NB * ROWS * S];
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
    int tg = threadgroup_position_in_grid.y;
    int out_row = tg * ROWS;
    const device uint8_t* ws = (const device uint8_t*)w + size_t(out_row) * (IN / 2)
        + gid * (BLOCK / 2) + lid * 8;
    auto sc = scales + size_t(out_row) * (IN / 64) + gid * (BLOCK / 64) + lid / 4;
    auto bi = biases + size_t(out_row) * (IN / 64) + gid * (BLOCK / 64) + lid / 4;
    auto xp = h + gid * BLOCK + lid * VPT;
    auto np = nw + gid * BLOCK + lid * VPT;

    float xt[S][VPT];
    float xsum[S];
    for (int s = 0; s < S; s++) {
        float sum = 0.0f, ss = 0.0f;
        for (int i = 0; i < VPT; i += 2) {
            float a = xp[s * IN + i], b = xp[s * IN + i + 1];
            ss += a * a + b * b;
            a *= float(np[i]);
            b *= float(np[i + 1]);
            sum += a + b;
            xt[s][i] = a;
            xt[s][i + 1] = b * 0.0625f;
        }
        xsum[s] = sum;
        ss = simd_sum(ss);
        if (lid == 0) pss[gid * S + s] = ss;
    }
    float wv[VPT];
    for (int r = 0; r < ROWS; r++) {
        load_w16(ws + size_t(r) * (IN / 2), wv);
        float scale = sc[r * (IN / 64)];
        float bias = bi[r * (IN / 64)];
        for (int s = 0; s < S; s++) {
            float v = simd_sum(scale * dot16(xt[s], wv) + xsum[s] * bias);
            if (lid == 0) pres[(gid * ROWS + r) * S + s] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lane r of the first simdgroup finishes row r.
    if (gid == 0 && lid < ROWS) {
        int row = out_row + lid;
        for (int s = 0; s < S; s++) {
            float o = 0.0f;
            for (int st = 0; st < HC; st++) {
                float sq = 0.0f, pr = 0.0f;
                for (int j = 0; j < BPS; j++) {
                    int g = st * BPS + j;
                    sq += pss[g * S + s];
                    pr += pres[(g * ROWS + lid) * S + s];
                }
                float ri = metal::rsqrt(sq / D + EPS);
                o += ri * pr;
                if (tg == 0 && lid == 0) rinv[s * HC + st] = ri;
            }
            float v = o / HC;
            dw[s * R + row] = row < LR ? silu_f(v) : 2.0f * sigmoid_f(v);
        }
    }
""".replace("EPS", _EPS),
)

_HC_DOWN_ROWS = 8


def hc_down(h: mx.array, hc: dict) -> tuple[mx.array, mx.array]:
    """From the streams h [S, HC * D]: dw [S, R] holds the mix weights (first 256)
    then the inject factors; rinv [S, HC] is the inverse RMS of each stream."""
    w, scales, biases = hc["down"]
    S = h.shape[0]
    R = w.shape[0]
    D = hc["d"]
    HC = h.shape[1] // D
    return _hc_down(
        inputs=[h, hc["nw"], w, scales, biases],
        template=hc_down_template(S, D, HC, R),
        grid=hc_down_grid(D, HC, R),
        threadgroup=(HC * D // 16, 1, 1),
        output_shapes=[(S, R), (S, HC)],
        output_dtypes=[mx.float32, mx.float32],
    )


def hc_down_template(S: int, D: int, HC: int, R: int) -> list:
    return [
        ("S", S),
        ("D", D),
        ("HC", HC),
        ("R", R),
        ("LR", 256),
        ("ROWS", _HC_DOWN_ROWS),
    ]


def hc_down_grid(D: int, HC: int, R: int) -> tuple[int, int, int]:
    return (HC * D // 16, R // _HC_DOWN_ROWS, 1)


# The mix up, its sigmoid, and the mean over the streams of gate * normed.
# A simdgroup makes JPS outputs, each from one row per stream; lane l finishes
# the gate of row l.
_hc_up_mix = Kernel(
    name="q4_hc_up_mix",
    inputs=["dw", "h", "rinv", "nw", "w", "scales", "biases"],
    outputs=["mixed"],
    header=_HEADER,
    source="""
    constexpr int LR = 256;
    constexpr int NR = JPS * HC;
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
    int j0 = threadgroup_position_in_grid.y * (2 * JPS) + gid * JPS;

    float xt[S][8];
    float xsum[S];
    for (int s = 0; s < S; s++) {
        float sum = 0.0f;
        for (int i = 0; i < 8; i += 2) {
            float a = dw[s * R + lid * 8 + i], b = dw[s * R + lid * 8 + i + 1];
            sum += a + b;
            xt[s][i] = a;
            xt[s][i + 1] = b * 0.0625f;
        }
        xsum[s] = sum;
    }
    // My row: output j0 + lid / HC, stream lid % HC.
    float mine[S];
    for (int s = 0; s < S; s++) mine[s] = 0.0f;
    float wv[8];
    for (int n = 0; n < NR; n++) {
        size_t row = size_t(n % HC) * D + j0 + n / HC;
        const device uint8_t* wl = (const device uint8_t*)w + row * (LR / 2) + lid * 4;
        float scale = scales[row * (LR / 64) + lid / 8];
        float bias = biases[row * (LR / 64) + lid / 8];
        for (int i = 0; i < 4; i++) {
            uint8_t b = wl[i];
            wv[2 * i] = float(b & 0x0f);
            wv[2 * i + 1] = float(b & 0xf0);
        }
        for (int s = 0; s < S; s++) {
            float acc = 0.0f;
            for (int i = 0; i < 8; i++) acc += xt[s][i] * wv[i];
            float d = simd_sum(scale * acc + xsum[s] * bias);
            mine[s] = (n == int(lid)) ? d : mine[s];
        }
    }
    for (int s = 0; s < S; s++) {
        float term = 0.0f;
        if (lid < NR) {
            int st = lid % HC;
            size_t row = size_t(st) * D + j0 + lid / HC;
            term = sigmoid_f(mine[s]) * float(h[size_t(s) * HC * D + row])
                * rinv[s * HC + st] * float(nw[row]);
        }
        for (int j = 0; j < JPS; j++) {
            float m = simd_sum((int(lid) / HC == j) ? term : 0.0f);
            if (lid == 0) mixed[s * D + j0 + j] = m / HC;
        }
    }
""",
)

_HC_UP_JPS = 4


def hc_up_mix(dw: mx.array, h: mx.array, rinv: mx.array, hc: dict) -> mx.array:
    """The block input [S, D]: the gated mean of the normed streams."""
    w, scales, biases = hc["up"]
    S = h.shape[0]
    D = hc["d"]
    return _hc_up_mix(
        inputs=[dw, h, rinv, hc["nw"], w, scales, biases],
        template=hc_up_template(S, D, h.shape[1] // D, dw.shape[1]),
        grid=hc_up_grid(D),
        threadgroup=(64, 1, 1),
        output_shapes=[(S, D)],
        output_dtypes=[mx.float32],
    )[0]


def hc_up_template(S: int, D: int, HC: int, R: int) -> list:
    return [("S", S), ("D", D), ("HC", HC), ("R", R), ("JPS", _HC_UP_JPS)]


def hc_up_grid(D: int) -> tuple[int, int, int]:
    return (64, D // (2 * _HC_UP_JPS), 1)


# The deltanet's depthwise conv, SiLU, q/k norms and gates. A simdgroup holds
# one head of 128 channels: 16 q heads, 16 k heads, then 32 v heads.
_gdn_prep = Kernel(
    name="q4_gdn_prep",
    inputs=["u", "cstate", "cw", "a_log", "dt_bias"],
    outputs=["q", "k", "v", "g", "beta", "ncs"],
    header=_HEADER,
    source="""
    constexpr int C = 8192;
    constexpr int KH = 16;
    constexpr int NH = 32;
    constexpr int DH = 128;
    uint lid = thread_index_in_simdgroup;
    int slot = threadgroup_position_in_grid.y;
    int c0 = slot * DH + lid * 4;

    float val[S][4];
    for (int i = 0; i < 4; i++) {
        int c = c0 + i;
        float win[3 + S];
        for (int j = 0; j < 3; j++) win[j] = cstate[j * C + c];
        for (int s = 0; s < S; s++) win[3 + s] = u[s * UW + c];
        for (int s = 0; s < S; s++) {
            float a = 0.0f;
            for (int j = 0; j < 4; j++) a += float(cw[c * 4 + j]) * win[s + j];
            val[s][i] = silu_f(a);
        }
        for (int j = 0; j < 3; j++) ncs[j * C + c] = static_cast<CST>(win[S + j]);
    }
    for (int s = 0; s < S; s++) {
        if (slot < 2 * KH) {
            float ssq = 0.0f;
            for (int i = 0; i < 4; i++) ssq += val[s][i] * val[s][i];
            float rn = metal::rsqrt(simd_sum(ssq) + 1e-6f);
            int hd = slot % KH;
            if (slot < KH) {
                // The readout scale Dk^-0.5 goes into q.
                rn *= metal::rsqrt(float(DH));
                for (int i = 0; i < 4; i++) q[(s * KH + hd) * DH + lid * 4 + i] = val[s][i] * rn;
            } else {
                for (int i = 0; i < 4; i++) k[(s * KH + hd) * DH + lid * 4 + i] = val[s][i] * rn;
            }
        } else {
            int hd = slot - 2 * KH;
            for (int i = 0; i < 4; i++) v[(s * NH + hd) * DH + lid * 4 + i] = val[s][i];
        }
        if (slot == 0) {
            float av = u[s * UW + OFF_A + lid] + float(dt_bias[lid]);
            float sp = metal::max(av, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(av)));
            g[s * NH + lid] = metal::exp(-metal::exp(float(a_log[lid])) * sp);
            beta[s * NH + lid] = sigmoid_f(u[s * UW + OFF_B + lid]);
        }
    }
""",
)


def gdn_prep(u: mx.array, cstate: mx.array, lin: dict):
    """From the merged projection u [S, UW] and the conv state [1, 3, C]: the
    deltanet inputs q, k, v, g, beta, and the next conv state."""
    S, UW = u.shape
    return _gdn_prep(
        inputs=[u, cstate, lin["cw"], lin["a_log"], lin["dt_bias"]],
        template=[
            ("S", S),
            ("UW", UW),
            ("OFF_B", 12288),
            ("OFF_A", 12320),
            ("CST", cstate.dtype),
        ],
        grid=(32, 64, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, S, 16, 128),
            (1, S, 16, 128),
            (1, S, 32, 128),
            (1, S, 32),
            (1, S, 32),
            (1, 3, 8192),
        ],
        output_dtypes=[mx.float32] * 5 + [cstate.dtype],
    )


# The deltanet output norm (RMS per head, weight) and the sigmoid gate z.
_gdn_post = Kernel(
    name="q4_gdn_post",
    inputs=["y", "u", "nw"],
    outputs=["a"],
    header=_HEADER,
    source="""
    constexpr int NH = 32;
    constexpr int DV = 128;
    uint lid = thread_index_in_simdgroup;
    int tg = threadgroup_position_in_grid.y;
    int hd = tg % NH, s = tg / NH;
    int base = (s * NH + hd) * DV + lid * 4;
    float val[4];
    float ss = 0.0f;
    for (int i = 0; i < 4; i++) {
        val[i] = y[base + i];
        ss += val[i] * val[i];
    }
    float rn = metal::rsqrt(simd_sum(ss) / DV + EPS);
    for (int i = 0; i < 4; i++) {
        float z = u[s * UW + OFF_Z + hd * DV + lid * 4 + i];
        a[base + i] = val[i] * rn * float(nw[lid * 4 + i]) * sigmoid_f(z);
    }
""".replace("EPS", _EPS),
)


def gdn_post(y: mx.array, u: mx.array, nw: mx.array) -> mx.array:
    S, UW = u.shape
    return _gdn_post(
        inputs=[y, u, nw],
        template=[("UW", UW), ("OFF_Z", 8192)],
        grid=(32, 32 * S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, 4096)],
        output_dtypes=[mx.float32],
    )[0]


# The router logits and the gate logit of the shared expert (float weights
# [E + 1, D]). A simdgroup makes one row.
_moe_logits = Kernel(
    name="q4_moe_logits",
    inputs=["x", "w"],
    outputs=["lg"],
    source="""
    constexpr int D = 2048;
    constexpr int PER = D / 32;
    uint lid = thread_index_in_simdgroup;
    int tg = threadgroup_position_in_grid.y;
    int row = tg % NR, s = tg / NR;
    auto xp = x + s * D + lid * PER;
    auto wp = w + size_t(row) * D + lid * PER;
    float acc = 0.0f;
    for (int i = 0; i < PER; i++) acc += float(xp[i]) * float(wp[i]);
    acc = simd_sum(acc);
    if (lid == 0) lg[s * NR + row] = acc;
""",
)


def moe_logits(x: mx.array, wrs: mx.array) -> mx.array:
    S, NR = x.shape[0], wrs.shape[0]
    return _moe_logits(
        inputs=[x, wrs],
        template=[("NR", NR)],
        grid=(32, NR * S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, NR)],
        output_dtypes=[mx.float32],
    )[0]


# The top K of the router logits, in every simdgroup: a lane holds 8 logits.
# Ties go to the lowest expert.
_TOPK = """
    float tw[K];
    int te[K];
    {
        float cand[E / 32];
        for (int i = 0; i < E / 32; i++) cand[i] = lg[s * (E + 1) + lid + 32 * i];
        for (int k = 0; k < K; k++) {
            float best = -3.0e38f;
            int be = E;
            for (int i = 0; i < E / 32; i++) {
                if (cand[i] > best) {
                    best = cand[i];
                    be = lid + 32 * i;
                }
            }
            float top = simd_max(best);
            int win = metal::min(simd_min(best == top ? be : E), E - 1);
            for (int i = 0; i < E / 32; i++) {
                if (int(lid) + 32 * i == win) cand[i] = -3.0e38f;
            }
            tw[k] = top;
            te[k] = win;
        }
    }
"""

# silu(gate) * up for the 8 routed experts and the shared one (slot 8). It
# also writes the experts and their softmax weights (gate of the shared last).
_moe_up = Kernel(
    name="q4_moe_up",
    inputs=[
        "x",
        "lg",
        "gw",
        "gs",
        "gb",
        "uw",
        "us",
        "ub",
        "sgw",
        "sgs",
        "sgb",
        "suw",
        "sus",
        "sub",
    ],
    outputs=["act", "inds", "wts"],
    header=_HEADER,
    source="""
    constexpr int VPT = 16;
    constexpr int BLOCK = VPT * 32;
    constexpr int IN = 2048;
    constexpr int HID = 512;
    constexpr int K = 8;
    constexpr int E = 256;
    constexpr int TGE = HID / (2 * ROWS);
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
    int tg = threadgroup_position_in_grid.y;
    int e = (tg / TGE) % (K + 1);
    int s = tg / (TGE * (K + 1));
    int out_row = (tg % TGE) * (2 * ROWS) + gid * ROWS;
"""
    + _TOPK
    + """
    if (tg % (TGE * (K + 1)) == 0 && gid == 0 && lid == 0) {
        float z = 0.0f;
        for (int k = 0; k < K; k++) z += metal::exp(tw[k] - tw[0]);
        for (int k = 0; k < K; k++) {
            inds[s * K + k] = te[k];
            wts[s * (K + 1) + k] = metal::exp(tw[k] - tw[0]) / z;
        }
        wts[s * (K + 1) + K] = sigmoid_f(lg[s * (E + 1) + E]);
    }

    bool routed = e < K;
    size_t row = out_row;
    if (routed) row += size_t(te[e]) * HID;
    const device uint8_t* wg = (const device uint8_t*)(routed ? gw : sgw);
    const device uint8_t* wu = (const device uint8_t*)(routed ? uw : suw);
    auto scg = routed ? gs : sgs;
    auto big = routed ? gb : sgb;
    auto scu = routed ? us : sus;
    auto biu = routed ? ub : sub;
    wg += row * (IN / 2) + lid * 8;
    wu += row * (IN / 2) + lid * 8;
    scg += row * (IN / 64) + lid / 4;
    big += row * (IN / 64) + lid / 4;
    scu += row * (IN / 64) + lid / 4;
    biu += row * (IN / 64) + lid / 4;
    auto xp = x + s * IN + lid * VPT;

    float xt[VPT];
    float wv[VPT];
    float rg[ROWS];
    float ru[ROWS];
    for (int r = 0; r < ROWS; r++) { rg[r] = 0.0f; ru[r] = 0.0f; }

    for (int k = 0; k < IN; k += BLOCK) {
        float sum = 0.0f;
        for (int i = 0; i < VPT; i += 2) {
            float a = xp[i], b = xp[i + 1];
            sum += a + b;
            xt[i] = a;
            xt[i + 1] = b * 0.0625f;
        }
        for (int r = 0; r < ROWS; r++) {
            load_w16(wg + size_t(r) * (IN / 2), wv);
            rg[r] += float(scg[r * (IN / 64)]) * dot16(xt, wv) + sum * float(big[r * (IN / 64)]);
            load_w16(wu + size_t(r) * (IN / 2), wv);
            ru[r] += float(scu[r * (IN / 64)]) * dot16(xt, wv) + sum * float(biu[r * (IN / 64)]);
        }
        wg += BLOCK / 2; wu += BLOCK / 2;
        scg += BLOCK / 64; big += BLOCK / 64;
        scu += BLOCK / 64; biu += BLOCK / 64;
        xp += BLOCK;
    }
    for (int r = 0; r < ROWS; r++) {
        float gv = simd_sum(rg[r]);
        float uv = simd_sum(ru[r]);
        if (lid == 0) act[(s * (K + 1) + e) * HID + out_row + r] = silu_f(gv) * uv;
    }
""",
)

_MOE_UP_ROWS = 4


def moe_up(x: mx.array, lg: mx.array, moe: dict) -> tuple[mx.array, mx.array, mx.array]:
    """From the block input and the router logits: the expert activations
    [S, 9, 512], the 8 experts [S, 8] and their weights [S, 9]."""
    S = x.shape[0]
    return _moe_up(
        inputs=[x, lg, *moe["gate"], *moe["up"], *moe["sgate"], *moe["sup"]],
        template=[("ROWS", _MOE_UP_ROWS)],
        grid=moe_up_grid(S),
        threadgroup=(64, 1, 1),
        output_shapes=[(S, 9, 512), (S, 8), (S, 9)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32],
    )


def moe_up_grid(S: int) -> tuple[int, int, int]:
    return (64, 512 // (2 * _MOE_UP_ROWS) * 9 * S, 1)


# The weighted sum of the expert outputs, into every stream of h.
_moe_down_inject = Kernel(
    name="q4_moe_down_inject",
    inputs=[
        "act",
        "inds",
        "wts",
        "dnw",
        "dns",
        "dnb",
        "sdw",
        "sds",
        "sdb",
        "h",
        "dw",
    ],
    outputs=["hn"],
    header=_HEADER,
    source="""
    constexpr int VPT = 16;
    constexpr int HID = 512;
    constexpr int D = 2048;
    constexpr int K = 8;
    constexpr int LR = 256;
    constexpr int TGS = D / (2 * ROWS);
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
    int tg = threadgroup_position_in_grid.y;
    int s = tg / TGS;
    int out_row = (tg % TGS) * (2 * ROWS) + gid * ROWS;

    float xt[VPT];
    float wv[VPT];
    float res[ROWS];
    for (int r = 0; r < ROWS; r++) res[r] = 0.0f;

    for (int e = 0; e <= K; e++) {
        bool routed = e < K;
        size_t row = out_row;
        if (routed) row += size_t(inds[s * K + e]) * D;
        const device uint8_t* wl = (const device uint8_t*)(routed ? dnw : sdw);
        auto sc = routed ? dns : sds;
        auto bi = routed ? dnb : sdb;
        wl += row * (HID / 2) + lid * 8;
        sc += row * (HID / 64) + lid / 4;
        bi += row * (HID / 64) + lid / 4;
        auto ap = act + (s * (K + 1) + e) * HID + lid * VPT;
        float sum = 0.0f;
        for (int i = 0; i < VPT; i += 2) {
            float a = ap[i], b = ap[i + 1];
            sum += a + b;
            xt[i] = a;
            xt[i + 1] = b * 0.0625f;
        }
        float we = wts[s * (K + 1) + e];
        for (int r = 0; r < ROWS; r++) {
            load_w16(wl + size_t(r) * (HID / 2), wv);
            res[r] += we * (float(sc[r * (HID / 64)]) * dot16(xt, wv) + sum * float(bi[r * (HID / 64)]));
        }
    }
    // Lane l writes row l / HC of stream l % HC.
    int r_out = lid / HC, st = lid % HC;
    float v = 0.0f;
    for (int r = 0; r < ROWS; r++) {
        float t = simd_sum(res[r]);
        v = (r == r_out) ? t : v;
    }
    if (lid < ROWS * HC) {
        size_t i = size_t(s) * HC * D + st * D + out_row + r_out;
        hn[i] = h[i] + v * dw[s * R + LR + st];
    }
""",
)

_MOE_DOWN_ROWS = 4


def moe_down_inject(
    act: mx.array,
    inds: mx.array,
    wts: mx.array,
    moe: dict,
    h: mx.array,
    dw: mx.array,
) -> mx.array:
    S = act.shape[0]
    return _moe_down_inject(
        inputs=[act, inds, wts, *moe["down"], *moe["sdown"], h, dw],
        template=moe_down_template(h.shape[1] // 2048, dw.shape[1]),
        grid=moe_down_grid(S),
        threadgroup=(64, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[mx.float32],
    )[0]


def moe_down_template(HC: int, R: int) -> list:
    return [("HC", HC), ("R", R), ("ROWS", _MOE_DOWN_ROWS)]


def moe_down_grid(S: int) -> tuple[int, int, int]:
    return (64, 2048 // (2 * _MOE_DOWN_ROWS) * S, 1)


# One row of an 8-bit embedding into every stream of h.
_embed = Kernel(
    name="q4_embed",
    inputs=["ids", "w", "scales", "biases"],
    outputs=["h"],
    source="""
    uint i = thread_position_in_grid.x;
    int s = i / D, d = i % D;
    size_t row = size_t(ids[s]);
    uint8_t qv = ((const device uint8_t*)w)[row * D + d];
    float v = float(scales[row * (D / 64) + d / 64]) * float(qv)
        + float(biases[row * (D / 64) + d / 64]);
    for (int st = 0; st < HC; st++) h[(s * HC + st) * D + d] = v;
""",
)


def embed(ids: mx.array, emb: tuple, hc: int) -> mx.array:
    """The streams [S, hc * D] of the token embeddings (8-bit table)."""
    w, scales, biases = emb
    S = ids.size
    D = scales.shape[1] * 64
    return _embed(
        inputs=[ids, w, scales, biases],
        template=[("D", D), ("HC", hc)],
        grid=(S * D, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S, hc * D)],
        output_dtypes=[mx.float32],
    )[0]


# Attention inputs from the merged projection u: the norms and RoPE of q and
# k, the values, and the indexer's query, raw key and block key. A simdgroup
# holds one head; a lane holds the dims l + 32 j, so a RoPE pair is in one lane.
_attn_prep = Kernel(
    name="q4_attn_prep",
    inputs=["u", "qnw", "knw", "iqnw", "iknw", "cs", "csb", "ikeys", "T0"],
    outputs=["qh", "kh", "vh", "qi", "rawk", "blk"],
    header=_HEADER,
    scalars=("T0",),
    source="""
    constexpr int NH = 16;
    constexpr int KVH = 2;
    constexpr int IH = 4;
    constexpr int HD = 256;
    constexpr int ID = 128;
    constexpr int NSLOT = NH + 2 * KVH + IH + 1;
    constexpr int OFF_K = NH * 2 * HD;
    constexpr int OFF_V = OFF_K + KVH * HD;
    constexpr int OFF_I = OFF_V + KVH * HD;
    constexpr int OFF_R = OFF_I + IH * ID;
    uint lid = thread_index_in_simdgroup;
    int tg = threadgroup_position_in_grid.y;
    int slot = tg % NSLOT, s = tg / NSLOT;
    auto up = u + s * UW;
    float c = cs[s * 64 + lid], sn = cs[s * 64 + 32 + lid];

    if (slot < NH + KVH) {
        bool isq = slot < NH;
        int hd = isq ? slot : slot - NH;
        int base = isq ? hd * 2 * HD : OFF_K + hd * HD;
        float val[8];
        float ss = 0.0f;
        for (int j = 0; j < 8; j++) {
            val[j] = up[base + lid + 32 * j];
            ss += val[j] * val[j];
        }
        float rn = metal::rsqrt(simd_sum(ss) / HD + EPS);
        for (int j = 0; j < 8; j++) {
            int d = lid + 32 * j;
            val[j] *= rn * (isq ? float(qnw[d]) : float(knw[d]));
        }
        float x1 = val[0], x2 = val[1];
        val[0] = x1 * c - x2 * sn;
        val[1] = x1 * sn + x2 * c;
        for (int j = 0; j < 8; j++) {
            int d = lid + 32 * j;
            if (isq) {
                qh[(s * NH + hd) * HD + d] = val[j];
            } else {
                kh[(hd * S + s) * HD + d] = static_cast<KT>(val[j]);
            }
        }
    } else if (slot < NH + 2 * KVH) {
        int hd = slot - NH - KVH;
        for (int j = 0; j < 8; j++) {
            int d = lid + 32 * j;
            vh[(hd * S + s) * HD + d] = static_cast<KT>(up[OFF_V + hd * HD + d]);
        }
    } else if (slot < NH + 2 * KVH + IH) {
        int hd = slot - NH - 2 * KVH;
        float val[4];
        float ss = 0.0f;
        for (int j = 0; j < 4; j++) {
            val[j] = up[OFF_I + hd * ID + lid + 32 * j];
            ss += val[j] * val[j];
        }
        float rn = metal::rsqrt(simd_sum(ss) / ID + EPS);
        for (int j = 0; j < 4; j++) val[j] *= rn * float(iqnw[lid + 32 * j]);
        float x1 = val[0], x2 = val[1];
        val[0] = x1 * c - x2 * sn;
        val[1] = x1 * sn + x2 * c;
        for (int j = 0; j < 4; j++) qi[(hd * S + s) * ID + lid + 32 * j] = val[j];
    } else {
        // The block key of a row: the mean of the 4 raw keys that end at it.
        int row = T0 + s;
        float val[4];
        float ss = 0.0f;
        for (int j = 0; j < 4; j++) {
            int d = lid + 32 * j;
            float raw = up[OFF_R + d];
            rawk[s * ID + d] = static_cast<KT>(raw);
            float acc = raw;
            for (int b = 1; b < 4; b++) {
                int r = row - b;
                if (r >= T0) {
                    acc += u[(r - T0) * UW + OFF_R + d];
                } else if (r >= 0) {
                    acc += float(ikeys[size_t(r) * ID + d]);
                }
            }
            val[j] = acc * 0.25f;
            ss += val[j] * val[j];
        }
        float rn = metal::rsqrt(simd_sum(ss) / ID + EPS);
        for (int j = 0; j < 4; j++) val[j] *= rn * float(iknw[lid + 32 * j]);
        float cb = csb[s * 64 + lid], sb = csb[s * 64 + 32 + lid];
        float x1 = val[0], x2 = val[1];
        val[0] = x1 * cb - x2 * sb;
        val[1] = x1 * sb + x2 * cb;
        for (int j = 0; j < 4; j++) blk[s * ID + lid + 32 * j] = static_cast<KT>(val[j]);
    }
""".replace("EPS", _EPS),
)


def attn_prep(
    u: mx.array,
    att: dict,
    cs: mx.array,
    csb: mx.array,
    ikeys: mx.array | None,
    t0: int,
    dtype: mx.Dtype,
):
    """From the merged projection u [S, UW]: q [S, 16, 256]; k and v [1, 2, S, 256];
    the indexer query [1, 4, S, 128], raw key and block key [1, 1, S, 128]."""
    S, UW = u.shape
    if ikeys is None:
        ikeys = mx.zeros((1, 1, 1, 128), dtype=dtype)
    return _attn_prep(
        inputs=[
            u,
            att["qnw"],
            att["knw"],
            att["iqnw"],
            att["iknw"],
            cs,
            csb,
            ikeys,
            t0,
        ],
        template=[("S", S), ("UW", UW), ("KT", dtype)],
        grid=(32, 25 * S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (S, 16, 256),
            (1, 2, S, 256),
            (1, 2, S, 256),
            (1, 4, S, 128),
            (1, 1, S, 128),
            (1, 1, S, 128),
        ],
        output_dtypes=[mx.float32, dtype, dtype, mx.float32, dtype, dtype],
    )


# Attention of each query head over its keys, then the output gate. One
# threadgroup of 32 simdgroups per query head: a simdgroup takes every 32nd
# key with a running softmax, so no score is stored. Sparse: the keys are the
# rows in sel (-1 skips).
_attn_sdpa = Kernel(
    name="q4_attn_sdpa",
    inputs=["qh", "keys", "values", "u", "sel", "T", "CAP"],
    outputs=["out"],
    header=_HEADER,
    scalars=("T", "CAP"),
    source="""
    constexpr int NH = 16;
    constexpr int KVH = 2;
    constexpr int HD = 256;
    constexpr int EPT = HD / 32;
    threadgroup float tmax[32];
    threadgroup float tsum[32];
    threadgroup float outs[32 * 32];
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
    int tg = threadgroup_position_in_grid.y;
    int hd = tg % NH, s = tg / NH;
    int kvh = hd / (NH / KVH);
    size_t cap = CAP;
    int nk = SPARSE ? NSEL : (T - S + s + 1);
    auto kp = keys + size_t(kvh) * cap * HD + lid * EPT;
    auto vp = values + size_t(kvh) * cap * HD + lid * EPT;

    float q[EPT];
    float o[EPT];
    for (int i = 0; i < EPT; i++) {
        // The attention scale HD^-0.5 goes into q.
        q[i] = qh[(s * NH + hd) * HD + lid * EPT + i] * 0.0625f;
        o[i] = 0.0f;
    }
    float smax = -1e30f;
    float ssum = 0.0f;
    for (int n = gid; n < nk; n += 32) {
        int row = SPARSE ? int(sel[s * NSEL + n]) : n;
        if (row < 0) continue;
        auto kr = kp + size_t(row) * HD;
        auto vr = vp + size_t(row) * HD;
        float part = 0.0f;
        for (int i = 0; i < EPT; i++) part += q[i] * float(kr[i]);
        float sc = simd_sum(part);
        float nmax = metal::max(smax, sc);
        float f = metal::exp(smax - nmax);
        float e = metal::exp(sc - nmax);
        smax = nmax;
        ssum = ssum * f + e;
        for (int i = 0; i < EPT; i++) o[i] = o[i] * f + e * float(vr[i]);
    }
    if (lid == 0) {
        tmax[gid] = smax;
        tsum[gid] = ssum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = tmax[0];
    for (int g = 1; g < 32; g++) gmax = metal::max(gmax, tmax[g]);
    float tot = 0.0f;
    for (int g = 0; g < 32; g++) tot += tsum[g] * metal::exp(tmax[g] - gmax);
    float fme = metal::exp(smax - gmax);
    for (int i = 0; i < EPT; i++) {
        outs[gid * 32 + lid] = o[i] * fme;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gid == 0) {
            float acc = 0.0f;
            for (int g = 0; g < 32; g++) acc += outs[g * 32 + lid];
            int d = lid * EPT + i;
            float gt = u[s * UW + hd * 2 * HD + HD + d];
            out[(s * NH + hd) * HD + d] = acc / tot * sigmoid_f(gt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
""",
)


_NO_SEL = mx.zeros((1,), dtype=mx.int32)


def attn_sdpa(
    qh: mx.array,
    keys: mx.array,
    values: mx.array,
    u: mx.array,
    total: int,
    sel: mx.array | None = None,
) -> mx.array:
    """The gated attention output [S, 4096]. keys and values are the cache
    buffers [1, 2, cap, 256] with `total` rows in use; sel [S, n] picks rows."""
    S, UW = u.shape
    sparse = sel is not None
    nsel = sel.shape[1] if sparse else 1
    return _attn_sdpa(
        inputs=[qh, keys, values, u, sel if sparse else _NO_SEL, total, keys.shape[2]],
        template=[
            ("S", S),
            ("UW", UW),
            ("SPARSE", sparse),
            ("NSEL", nsel),
        ],
        grid=(1024, 16 * S, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(S, 4096)],
        output_dtypes=[mx.float32],
    )[0]


_PLE_HEADER = """
// Value d of a row of 6-bit values, dequantized (group size 64).
template <typename W, typename T>
inline float deq6(const device W* w, const device T* sc, const device T* bi, size_t row, int d) {
    const device uint8_t* p = (const device uint8_t*)w + row * 96 + (6 * d) / 8;
    int sh = (6 * d) % 8;
    uint v = uint(p[0]) >> sh;
    if (sh > 2) v |= uint(p[1]) << (8 - sh);
    return float(sc[row * 2 + d / 64]) * float(v & 0x3f) + float(bi[row * 2 + d / 64]);
}
"""

_PLE_TABLES = [f"{n}{i}" for i in range(8) for n in ("w", "s", "b")]

# The n-gram hash and the rows of 8 of its tables. A simdgroup holds one head.
_ple_lookup = Kernel(
    name="q4_ple_lookup",
    inputs=["toks", "mults", "sizes", *_PLE_TABLES],
    outputs=["emb"],
    header=_PLE_HEADER,
    source="""
    uint lid = thread_index_in_simdgroup;
    int tg = threadgroup_position_in_grid.y;
    int hl = tg % 8, s = tg / 8;
    int head = H0 + hl;
    // toks holds the 2 tokens before the new ones. Past an EOS, older tokens read as EOS.
    long t0 = toks[s + 2], t1 = toks[s + 1];
    long t2 = (t1 == EOS) ? long(EOS) : long(toks[s]);
    long mixed = (t0 * mults[0]) ^ (t1 * mults[1]);
    if (head >= 8) mixed ^= t2 * mults[2];
    size_t row = size_t(mixed % sizes[head]);
    for (int i = 0; i < 4; i++) {
        int d = lid * 4 + i;
        float v;
        switch (hl) {
            case 0: v = deq6(w0, s0, b0, row, d); break;
            case 1: v = deq6(w1, s1, b1, row, d); break;
            case 2: v = deq6(w2, s2, b2, row, d); break;
            case 3: v = deq6(w3, s3, b3, row, d); break;
            case 4: v = deq6(w4, s4, b4, row, d); break;
            case 5: v = deq6(w5, s5, b5, row, d); break;
            case 6: v = deq6(w6, s6, b6, row, d); break;
            default: v = deq6(w7, s7, b7, row, d); break;
        }
        emb[s * EW + EOFF + hl * 128 + d] = v;
    }
""",
)


def ple_lookup(toks: mx.array, ple: dict, first_head: int) -> mx.array:
    """The n-gram embeddings of 8 heads [S, 1024]; toks [S + 2] starts with the
    2 tokens before the new ones."""
    S = toks.size - 2
    tables = ple["tables"][first_head : first_head + 8]
    return _ple_lookup(
        inputs=[toks, ple["mults"], ple["sizes"], *[a for t in tables for a in t]],
        template=[("H0", first_head), ("EOS", ple["eos"]), ("EW", 1024), ("EOFF", 0)],
        grid=(32, 8 * S, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, 1024)],
        output_dtypes=[mx.float32],
    )[0]


# The PLE gate of each stream, the gated value, its short conv, and the sum
# into h. One threadgroup of 1024 threads per stream.
_ple_gate = Kernel(
    name="q4_ple_gate",
    inputs=["h", "kv", "nwk", "nwq", "nwc", "cstate", "cw"],
    outputs=["hn", "ncs"],
    header=_HEADER,
    source="""
    constexpr int D = 2048;
    constexpr int HC = 4;
    constexpr int C = HC * D;
    constexpr int NST = 9;
    threadgroup float red[32 * 4];
    uint t = thread_position_in_threadgroup.x;
    uint lid = thread_index_in_simdgroup;
    uint gid = simdgroup_index_in_threadgroup;
    int tg = threadgroup_position_in_grid.y;
    int st = tg % HC, s = tg / HC;
    auto kp = kv + s * KW;
    auto hp = h + s * C;

    float kk = 0.0f, qq = 0.0f, kq = 0.0f, vv = 0.0f;
    for (int i = 0; i < 2; i++) {
        int d = 2 * t + i;
        int c = st * D + d;
        float a = kp[c], b = hp[c], v = kp[C + d];
        kk += a * a;
        qq += b * b;
        kq += a * float(nwk[c]) * b * float(nwq[c]);
        vv += v * v;
    }
    kk = simd_sum(kk); qq = simd_sum(qq); kq = simd_sum(kq); vv = simd_sum(vv);
    if (lid == 0) {
        red[gid * 4] = kk; red[gid * 4 + 1] = qq; red[gid * 4 + 2] = kq; red[gid * 4 + 3] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kk = 0.0f; qq = 0.0f; kq = 0.0f; vv = 0.0f;
    for (int i = 0; i < 32; i++) {
        kk += red[i * 4]; qq += red[i * 4 + 1]; kq += red[i * 4 + 2]; vv += red[i * 4 + 3];
    }
    float gate = kq * metal::rsqrt(kk / D + EPS) * metal::rsqrt(qq / D + EPS) * metal::rsqrt(float(D));
    gate = metal::sqrt(metal::max(metal::abs(gate), 1e-6f)) * metal::sign(gate);
    float g = sigmoid_f(gate);
    float rc = metal::rsqrt(g * g * vv / D + EPS);

    for (int i = 0; i < 2; i++) {
        int d = 2 * t + i;
        int c = st * D + d;
        float gated = g * kp[C + d];
        float nrm = gated * rc * float(nwc[c]);
        // Rows s, s + 3, s + 6 of the state, then the new row.
        float a = float(cw[c * 4 + 3]) * nrm;
        for (int j = 0; j < 3; j++) a += float(cw[c * 4 + j]) * float(cstate[(s + 3 * j) * C + c]);
        hn[s * C + c] = hp[c] + gated + silu_f(a);
        ncs[(NST - S + s) * C + c] = static_cast<CST>(nrm);
        if (s == 0) {
            for (int m = 0; m < NST - S; m++) ncs[m * C + c] = cstate[(m + S) * C + c];
        }
    }
""".replace("EPS", _EPS),
)


def ple_gate(h: mx.array, kv: mx.array, ple: dict, cstate: mx.array):
    """h plus the PLE output, and the next conv state [1, 9, C]. kv [S, C + D]
    holds the key and value projections of the n-gram embedding."""
    S, KW = kv.shape
    return _ple_gate(
        inputs=[h, kv, ple["nwk"], ple["nwq"], ple["nwc"], cstate, ple["cw"]],
        template=[("S", S), ("KW", KW), ("CST", cstate.dtype)],
        grid=(1024, 4 * S, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[h.shape, cstate.shape],
        output_dtypes=[mx.float32, cstate.dtype],
    )


# The kernels below run only in a kernel program (program.py).


def _replaced(source: str, pairs: list[tuple[str, str]]) -> str:
    for old, new in pairs:
        if old not in source:
            raise ValueError(f"Kernel source has no `{old}`.")
        source = source.replace(old, new)
    return source


# attn_prep that writes the new rows into the cache buffers (row T0 on).
_attn_prep_ip = Kernel(
    name="q4_attn_prep_ip",
    inputs=["u", "qnw", "knw", "iqnw", "iknw", "cs", "csb", "T0", "CAPK"],
    outputs=["qh", "qi", "kc", "vc", "ikc", "ivc"],
    header=_HEADER,
    scalars=("T0", "CAPK"),
    source=_replaced(
        _attn_prep.source,
        [
            (
                "kh[(hd * S + s) * HD + d] = static_cast<KT>(val[j]);",
                "kc[(size_t(hd) * CAPK + T0 + s) * HD + d] = static_cast<KT>(val[j]);",
            ),
            (
                "vh[(hd * S + s) * HD + d] = static_cast<KT>(up[OFF_V + hd * HD + d]);",
                "vc[(size_t(hd) * CAPK + T0 + s) * HD + d] = static_cast<KT>(up[OFF_V + hd * HD + d]);",
            ),
            (
                "rawk[s * ID + d] = static_cast<KT>(raw);",
                "ikc[size_t(T0 + s) * ID + d] = static_cast<KT>(raw);",
            ),
            (
                "acc += float(ikeys[size_t(r) * ID + d]);",
                "acc += float(ikc[size_t(r) * ID + d]);",
            ),
            (
                "blk[s * ID + lid + 32 * j] = static_cast<KT>(val[j]);",
                "ivc[size_t(T0 + s) * ID + lid + 32 * j] = static_cast<KT>(val[j]);",
            ),
        ],
    ),
)

# The gated delta rule. A simdgroup holds one value row of the state of one
# head; a lane holds 4 of its values.
_gdn_step = Kernel(
    name="q4_gdn_step",
    inputs=["q", "k", "v", "g", "beta", "state_in"],
    outputs=["y", "state_out"],
    source="""
    constexpr int NH = 32;
    constexpr int KH = 16;
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int NPT = DK / 32;
    uint lid = thread_index_in_simdgroup;
    int row = threadgroup_position_in_grid.y;
    int hv = row / DV, dv = row % DV;
    int hk = hv / (NH / KH);
    float st[NPT];
    for (int i = 0; i < NPT; i++) st[i] = state_in[size_t(row) * DK + lid * NPT + i];
    for (int t = 0; t < S; t++) {
        auto kp = k + (t * KH + hk) * DK + lid * NPT;
        auto qp = q + (t * KH + hk) * DK + lid * NPT;
        float gg = g[t * NH + hv];
        float kv = 0.0f;
        for (int i = 0; i < NPT; i++) {
            st[i] *= gg;
            kv += st[i] * kp[i];
        }
        float delta = (v[(t * NH + hv) * DV + dv] - simd_sum(kv)) * beta[t * NH + hv];
        float o = 0.0f;
        for (int i = 0; i < NPT; i++) {
            st[i] += kp[i] * delta;
            o += st[i] * qp[i];
        }
        o = simd_sum(o);
        if (lid == 0) y[(t * NH + hv) * DV + dv] = o;
    }
    for (int i = 0; i < NPT; i++) state_out[size_t(row) * DK + lid * NPT + i] = st[i];
""",
)

_copy_f32 = Kernel(
    name="q4_copy_f32",
    inputs=["src"],
    outputs=["dst"],
    source="""
    uint i = thread_position_in_grid.x;
    dst[i] = src[i];
""",
)

MSL_PREAMBLE = (
    """#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"""
    + _HEADER
    + _PLE_HEADER
    + """
[[kernel]] void q4_copy(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    uint3 pos [[thread_position_in_grid]]) {
    dst[pos.x] = src[pos.x];
}
"""
)
