"""A whole decode step as one MLX op: the kernels of turbo.py in a kernel program.

MLX takes about as long to issue a small kernel as the GPU takes to run it. The
program issues all the kernels of a token from one graph node (ext/qprog.cpp).
"""

import hashlib
from typing import Any

import mlx.core as mx

from mlx_lm.models.qwen4_moe import kernels as K

try:
    from mlx_lm.models.qwen4_moe import _qprog
except ImportError:
    _qprog = None

__all__ = [
    "Decoder",
    "available",
]

Slot = tuple[str, int]


def available() -> bool:
    return _qprog is not None


class _Builder:
    def __init__(self):
        self.consts: list[mx.array] = []
        self._const_ids: dict[int, int] = {}
        self.in_dtypes: list[mx.Dtype] = []
        self.outs: list[tuple] = []
        self.temps: list[tuple] = []
        self._free: dict[tuple, list[Slot]] = {}
        self.steps: list[tuple] = []
        self._fns: dict[tuple, str] = {}
        self._sources: list[str] = []
        # Profiling: run the steps of these kernels this many more times.
        self.repeat: dict[str, int] = {}

    def const(self, a: mx.array) -> Slot:
        i = self._const_ids.get(id(a))
        if i is None:
            i = self._const_ids[id(a)] = len(self.consts)
            self.consts.append(a)
        return ("c", i)

    def consts_of(self, arrays) -> list[Slot]:
        return [self.const(a) for a in arrays]

    def inp(self, dtype: mx.Dtype) -> Slot:
        self.in_dtypes.append(dtype)
        return ("i", len(self.in_dtypes) - 1)

    def out(self, shape, dtype: mx.Dtype, donor: Slot | None = None) -> Slot:
        self.outs.append((list(shape), dtype, -1 if donor is None else donor[1]))
        return ("o", len(self.outs) - 1)

    def tmp(self, shape, dtype: mx.Dtype = mx.float32) -> Slot:
        pool = self._free.get((tuple(shape), dtype))
        if pool:
            return pool.pop()
        self.temps.append((list(shape), dtype, -1))
        return ("t", len(self.temps) - 1)

    def free(self, *slots: Slot) -> None:
        """Let later steps use these temporaries again."""
        for s in slots:
            if s[0] == "t":
                shape, dtype, _ = self.temps[s[1]]
                self._free.setdefault((tuple(shape), dtype), []).append(s)

    def dtype(self, slot: Slot) -> mx.Dtype:
        kind, i = slot
        if kind == "c":
            return self.consts[i].dtype
        if kind == "i":
            return self.in_dtypes[i]
        return (self.outs if kind == "o" else self.temps)[i][1]

    def step(
        self, kernel, ins, outs, *, grid, group, template=(), scalars=(), after=None
    ) -> None:
        in_dtypes = [self.dtype(s) for s in ins]
        out_dtypes = [self.dtype(s) for s in outs]
        key = (kernel.name, repr(list(template)), repr(in_dtypes), repr(out_dtypes))
        fn = self._fns.get(key)
        if fn is None:
            fn = self._fns[key] = f"{kernel.name}_{len(self._fns)}"
            self._sources.append(kernel.msl(fn, in_dtypes, out_dtypes, list(template)))
        for _ in range(1 + self.repeat.get(kernel.name, 0)):
            self.steps.append(
                (
                    fn,
                    list(ins) + list(outs),
                    len(ins),
                    list(scalars),
                    grid,
                    group,
                    after,
                )
            )

    def build(self, name: str):
        nc = len(self.consts)
        ni = nc + len(self.in_dtypes)
        base = {"c": 0, "i": nc, "o": ni, "t": ni + len(self.outs)}
        steps = [
            (
                fn,
                [base[k] + i for k, i in slots],
                n_in,
                scalars,
                grid,
                group,
                -1 if after is None else base[after[0]] + after[1],
            )
            for fn, slots, n_in, scalars, grid, group, after in self.steps
        ]
        source = K.MSL_PREAMBLE + "\n".join(self._sources)
        name = f"{name}_{hashlib.sha1(source.encode()).hexdigest()[:12]}"
        return _qprog.make_program(
            name,
            source,
            self.consts,
            len(self.in_dtypes),
            self.outs,
            self.temps,
            steps,
            "q4_copy",
        )


# The scalars of a program.
_T0, _CAP, _TOTAL = 0, 1, 2


def _hc(b: _Builder, h: Slot, hc: dict, S: int, C: int) -> tuple[Slot, Slot, Slot]:
    """The steps of a hyper-connection: dw, rinv and the block input x."""
    D = hc["d"]
    R = hc["down"][0].shape[0]
    dw, rinv, x = b.tmp((S, R)), b.tmp((S, C // D)), b.tmp((S, D))
    nw = b.const(hc["nw"])
    b.step(
        K._hc_down,
        [h, nw, *b.consts_of(hc["down"])],
        [dw, rinv],
        grid=K.hc_down_grid(D, C // D, R),
        group=(C // 16, 1, 1),
        template=K.hc_down_template(S, D, C // D, R),
    )
    b.step(
        K._hc_up_mix,
        [dw, h, rinv, nw, *b.consts_of(hc["up"])],
        [x],
        grid=K.hc_up_grid(D),
        group=(64, 1, 1),
        template=K.hc_up_template(S, D, C // D, R),
    )
    return dw, rinv, x


def _qmv(b: _Builder, x: Slot, lin: tuple, S: int, out: Slot | None = None) -> Slot:
    OUT, IN = lin[0].shape[0], lin[1].shape[1] * 64
    y = out or b.tmp((S, OUT))
    b.step(
        K._qmv,
        [x, *b.consts_of(lin)],
        [y],
        grid=(64, OUT // 8, 1),
        group=(64, 1, 1),
        template=[("S", S), ("IN", IN), ("OUT", OUT)],
    )
    return y


def _inject(b, x: Slot, lin: tuple, h: Slot, dw: Slot, S: int, C: int, R: int) -> Slot:
    D, IN = lin[0].shape[0], lin[1].shape[1] * 64
    hn = b.tmp((S, C))
    b.step(
        K._qmv_inject,
        [x, x, *b.consts_of(lin), h, dw],
        [hn],
        grid=(64, D // 8, 1),
        group=(64, 1, 1),
        template=[
            ("S", S),
            ("IN", IN),
            ("D", D),
            ("HC", C // D),
            ("R", R),
            ("LR", 256),
            ("GATED", False),
        ],
    )
    return hn


class _Segment:
    """One kernel program of a decode step, with its inputs and outputs by name."""

    def __init__(self, turbo, S: int, repeat: dict | None):
        self.b = _Builder()
        self.b.repeat = repeat or {}
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self._slots: dict[str, Slot] = {}
        self.program = None

    def inp(self, name: str, dtype: mx.Dtype) -> Slot:
        slot = self._slots.get(name)
        if slot is None:
            slot = self._slots[name] = self.b.inp(dtype)
            self.inputs.append(name)
        return slot

    def out(self, name: str, shape, dtype: mx.Dtype, donor: str | None = None) -> Slot:
        slot = self.b.out(shape, dtype, None if donor is None else self._slots[donor])
        self.outputs.append(name)
        return slot


class Decoder:
    """Decode steps for one sequence as kernel programs. With at most `budget`
    cached tokens a step is one program; else it is one program per attention
    layer, with the block selection (MLX ops) between them."""

    def __init__(self, turbo):
        self.turbo = turbo
        self._programs: dict[tuple, list[_Segment]] = {}
        self._rope_e: dict[int, mx.array] = {}

    def supports(self, S: int, cache: list[Any]) -> bool:
        if _qprog is None or S > 2:
            return False
        for p, c in zip(self.turbo.layers, cache):
            if "att" in p:
                kvc, ic = c[0], c[1]
                if kvc.offset != ic.offset:
                    return False
                if kvc.keys is not None and kvc.keys.dtype != mx.float16:
                    return False
            elif c[0] is not None and c[0].dtype != mx.float16:
                return False
        return True

    def _build(
        self, S: int, sparse: bool, repeat: dict | None = None
    ) -> list[_Segment]:
        t = self.turbo
        f16, f32 = mx.float16, mx.float32
        D = t.embed[1].shape[1] * 64
        C = t.hc * D
        nsel = (t.budget // 4 + 1) * 4
        segments = [_Segment(t, S, repeat)]
        seg = segments[0]
        b = seg.b

        h = b.tmp((S, C))
        b.step(
            K._embed,
            [seg.inp("ids", mx.int32), *b.consts_of(t.embed)],
            [h],
            grid=(S * D, 1, 1),
            group=(256, 1, 1),
            template=[("D", D), ("HC", t.hc)],
        )
        n_layers = len(t.layers)
        for li, p in enumerate(t.layers):
            if "ple" in p:
                ple = p["ple"]
                pstate = seg.inp(f"ps{li}", f16)
                npstate = seg.out(f"ps{li}", (1, 9, C), f16)
                toks = seg.inp("toks", mx.int32)
                emb = b.tmp((S, 2048))
                for h0 in (0, 8):
                    tables = [a for tb in ple["tables"][h0 : h0 + 8] for a in tb]
                    b.step(
                        K._ple_lookup,
                        [
                            toks,
                            b.const(ple["mults"]),
                            b.const(ple["sizes"]),
                            *b.consts_of(tables),
                        ],
                        [emb],
                        grid=(32, 8 * S, 1),
                        group=(32, 1, 1),
                        template=[
                            ("H0", h0),
                            ("EOS", ple["eos"]),
                            ("EW", 2048),
                            ("EOFF", h0 * 128),
                        ],
                    )
                kv = _qmv(b, emb, ple["kv"], S)
                hn = b.tmp((S, C))
                b.step(
                    K._ple_gate,
                    [
                        h,
                        kv,
                        b.const(ple["nwk"]),
                        b.const(ple["nwq"]),
                        b.const(ple["nwc"]),
                        pstate,
                        b.const(ple["cw"]),
                    ],
                    [hn, npstate],
                    grid=(1024, 4 * S, 1),
                    group=(1024, 1, 1),
                    template=[("S", S), ("KW", C + D), ("CST", f16)],
                )
                b.free(h, emb, kv)
                h = hn

            hc = p["attn_hc"]
            R = hc["down"][0].shape[0]
            dw, rinv, x = _hc(b, h, hc, S, C)
            if "lin" in p:
                lin = p["lin"]
                cstate, state = seg.inp(f"cs{li}", f16), seg.inp(f"st{li}", f32)
                ncs = seg.out(f"cs{li}", (1, 3, 8192), f16)
                nstate = seg.out(f"st{li}", (1, 32, 128, 128), f32)
                u = _qmv(b, x, lin["in"], S)
                UW = lin["in"][0].shape[0]
                q, k = b.tmp((1, S, 16, 128)), b.tmp((1, S, 16, 128))
                v, y = b.tmp((1, S, 32, 128)), b.tmp((1, S, 32, 128))
                g, beta = b.tmp((1, S, 32)), b.tmp((1, S, 32))
                b.step(
                    K._gdn_prep,
                    [
                        u,
                        cstate,
                        b.const(lin["cw"]),
                        b.const(lin["a_log"]),
                        b.const(lin["dt_bias"]),
                    ],
                    [q, k, v, g, beta, ncs],
                    grid=(32, 64, 1),
                    group=(32, 1, 1),
                    template=[
                        ("S", S),
                        ("UW", UW),
                        ("OFF_B", 12288),
                        ("OFF_A", 12320),
                        ("CST", f16),
                    ],
                )
                b.step(
                    K._gdn_step,
                    [q, k, v, g, beta, state],
                    [y, nstate],
                    grid=(32, 32 * 128, 1),
                    group=(32, 1, 1),
                    template=[("S", S)],
                )
                a = b.tmp((S, 4096))
                b.step(
                    K._gdn_post,
                    [y, u, b.const(lin["nw"])],
                    [a],
                    grid=(32, 32 * S, 1),
                    group=(32, 1, 1),
                    template=[("UW", UW), ("OFF_Z", 8192)],
                )
                hn = _inject(b, a, lin["out"], h, dw, S, C, R)
                b.free(u, q, k, v, y, g, beta, a)
            else:
                att = p["att"]
                UW = att["in"][0].shape[0]
                names = [f"k{li}", f"v{li}", f"ik{li}", f"iv{li}"]
                for n in names:
                    seg.inp(n, f16)
                kc, vc, ikc, ivc = (seg.out(n, (), f16, donor=n) for n in names)
                u = _qmv(b, x, att["in"], S)
                if sparse:
                    # The block selection runs between two programs.
                    qh = seg.out("qh", (S, 16, 256), f32)
                    qi = seg.out(f"qi{li}", (1, 4, S, 128), f32)
                else:
                    qh, qi = b.tmp((S, 16, 256)), b.tmp((1, 4, S, 128))
                b.step(
                    K._attn_prep_ip,
                    [
                        u,
                        *b.consts_of(
                            [att["qnw"], att["knw"], att["iqnw"], att["iknw"]]
                        ),
                        seg.inp("cs", f32),
                        seg.inp("csb", f32),
                    ],
                    [qh, qi, kc, vc, ikc, ivc],
                    grid=(32, 25 * S, 1),
                    group=(32, 1, 1),
                    template=[("S", S), ("UW", UW), ("KT", f16)],
                    scalars=[_T0, _CAP],
                )
                if sparse:
                    # The next program continues from these values.
                    for name, slot, shape in (
                        ("h", h, (S, C)),
                        ("dw", dw, (S, R)),
                        ("u", u, (S, UW)),
                    ):
                        carried = seg.out(name, shape, f32)
                        b.step(
                            K._copy_f32,
                            [slot],
                            [carried],
                            grid=(shape[0] * shape[1], 1, 1),
                            group=(256, 1, 1),
                        )
                    seg = _Segment(t, S, repeat)
                    segments.append(seg)
                    b = seg.b
                    h, dw, u = seg.inp("h", f32), seg.inp("dw", f32), seg.inp("u", f32)
                    qh = seg.inp("qh", f32)
                    kc, vc = seg.inp(f"k{li}", f16), seg.inp(f"v{li}", f16)
                    sel = seg.inp(f"sel{li}", mx.int32)
                else:
                    sel = b.const(K._NO_SEL)
                o = b.tmp((S, 4096))
                b.step(
                    K._attn_sdpa,
                    [qh, kc, vc, u, sel],
                    [o],
                    grid=(1024, 16 * S, 1),
                    group=(1024, 1, 1),
                    template=[
                        ("S", S),
                        ("UW", UW),
                        ("SPARSE", sparse),
                        ("NSEL", nsel if sparse else 1),
                    ],
                    scalars=[_TOTAL, _CAP],
                )
                hn = _inject(b, o, att["out"], h, dw, S, C, R)
                if sparse:
                    rinv = x = None
                else:
                    b.free(u, qh, qi)
                b.free(o)
            if rinv is not None:
                b.free(h, dw, rinv, x)
            h = hn

            hc = p["mlp_hc"]
            R = hc["down"][0].shape[0]
            dw, rinv, x = _hc(b, h, hc, S, C)
            moe = p["moe"]
            inds, wts, act = b.tmp((S, 8), mx.uint32), b.tmp((S, 9)), b.tmp((S, 9, 512))
            lg = b.tmp((S, moe["wrs"].shape[0]))
            b.step(
                K._moe_logits,
                [x, b.const(moe["wrs"])],
                [lg],
                grid=(32, moe["wrs"].shape[0] * S, 1),
                group=(32, 1, 1),
                template=[("NR", moe["wrs"].shape[0])],
            )
            b.step(
                K._moe_up,
                [
                    x,
                    lg,
                    *b.consts_of(
                        [*moe["gate"], *moe["up"], *moe["sgate"], *moe["sup"]]
                    ),
                ],
                [act, inds, wts],
                grid=K.moe_up_grid(S),
                group=(64, 1, 1),
                template=[("ROWS", K._MOE_UP_ROWS)],
            )
            # The streams after the last layer are an output (the MTP head reads them).
            hn = (
                seg.out("streams", (S, C), f32) if li == n_layers - 1 else b.tmp((S, C))
            )
            b.step(
                K._moe_down_inject,
                [act, inds, wts, *b.consts_of([*moe["down"], *moe["sdown"]]), h, dw],
                [hn],
                grid=K.moe_down_grid(S),
                group=(64, 1, 1),
                template=K.moe_down_template(t.hc, R),
            )
            b.free(h, dw, rinv, x, inds, wts, act, lg)
            h = hn

        dw, rinv, x = _hc(b, h, t.mixer, S, C)
        _qmv(b, x, t.head, S, out=seg.out("logits", (S, t.head[0].shape[0]), f32))
        for i, sg in enumerate(segments):
            sg.program = sg.b.build(
                f"q4_decode_s{S}_{'sparse' if sparse else 'dense'}_{i}"
            )
        return segments

    def __call__(self, ids: mx.array, cache: list[Any]) -> tuple[mx.array, mx.array]:
        """The logits [S, V] and the streams [S, hc * d] of the tokens ids [1, S]."""
        t = self.turbo
        S = ids.shape[1]
        env: dict[str, Any] = {"ids": ids.astype(mx.int32)}
        t0 = cap = None
        for li, (p, c) in enumerate(zip(t.layers, cache, strict=True)):
            if "ple" in p:
                eos = p["ple"]["eos"]
                # Slot 3 holds the last tokens as `token ^ eos`, as NGramEmbedding.
                prev = (
                    c[3] ^ eos if c[3] is not None else mx.full((1, 2), eos, ids.dtype)
                )
                history = mx.concatenate([prev, ids], axis=1)
                c[3] = history[:, -2:] ^ eos
                env["toks"] = history[0].astype(mx.int32)
                env[f"ps{li}"] = (
                    c[2]
                    if c[2] is not None
                    else mx.zeros((1, 9, t.hc * 2048), mx.float16)
                )
            if "lin" in p:
                env[f"cs{li}"] = (
                    c[0] if c[0] is not None else mx.zeros((1, 3, 8192), mx.float16)
                )
                env[f"st{li}"] = (
                    c[1]
                    if c[1] is not None
                    else mx.zeros((1, 32, 128, 128), mx.float32)
                )
            else:
                kvc, ic = c[0], c[1]
                _reserve(kvc, S, heads=2, dims=256)
                _reserve(ic, S, heads=1, dims=128)
                if t0 is None:
                    t0, cap = kvc.offset, kvc.keys.shape[2]
                elif (t0, cap) != (kvc.offset, kvc.keys.shape[2]) or ic.keys.shape[
                    2
                ] < t0 + S:
                    raise ValueError("The attention caches must have one length.")
                env[f"k{li}"], env[f"v{li}"] = kvc.keys, kvc.values
                env[f"ik{li}"], env[f"iv{li}"] = ic.keys, ic.values
                # Only the op holds the buffers: it writes the new rows in place.
                kvc.keys = kvc.values = ic.keys = ic.values = None

        sparse = t0 + S > t.budget
        segments = self._programs.get((S, sparse))
        if segments is None:
            segments = self._programs[(S, sparse)] = self._build(S, sparse)
        e = self._rope_e.get(S)
        if e is None:
            half = t.rope_dims // 2
            e = self._rope_e[S] = mx.concatenate(
                [mx.ones((1, S, half)), mx.zeros((1, S, half))], axis=-1
            )
        kw = {"traditional": False, "base": t.rope_base, "scale": 1.0}
        env["cs"] = mx.fast.rope(e, t.rope_dims, offset=t0, **kw)[0]
        env["csb"] = mx.fast.rope(e, t.rope_dims, offset=t0 - 3, **kw)[0]

        scalars = [t0, cap, t0 + S]
        for seg in segments:
            inputs = [env[n] for n in seg.inputs]
            # Drop the values this program replaces: a buffer that only the op
            # holds is written in place.
            for n in seg.outputs:
                env.pop(n, None)
            outs = _qprog.run(seg.program, inputs, scalars)
            del inputs
            env.update(zip(seg.outputs, outs))
            del outs
            for n in seg.outputs:
                if n.startswith("qi"):
                    li = int(n[2:])
                    env[f"sel{li}"] = t.select(
                        env.pop(n), env[f"iv{li}"], t.layers[li]["att"], t0, S
                    )

        for li, (p, c) in enumerate(zip(t.layers, cache, strict=True)):
            if "ple" in p:
                c[2] = env[f"ps{li}"]
            if "lin" in p:
                c[0], c[1] = env[f"cs{li}"], env[f"st{li}"]
                c.advance(S)
            else:
                kvc, ic = c[0], c[1]
                kvc.keys, kvc.values = env[f"k{li}"], env[f"v{li}"]
                ic.keys, ic.values = env[f"ik{li}"], env[f"iv{li}"]
                kvc.offset += S
                ic.offset += S
        return env["logits"], env["streams"]


def _reserve(c: Any, S: int, *, heads: int, dims: int) -> None:
    """Room for S more rows in a KVCache, as KVCache.update_and_fetch."""
    prev = c.offset
    if c.keys is not None and prev + S <= c.keys.shape[2]:
        return
    n = (c.step + S - 1) // c.step * c.step
    dtype = c.keys.dtype if c.keys is not None else mx.float16
    new_k = mx.zeros((1, heads, n, dims), dtype)
    new_v = mx.zeros((1, heads, n, dims), dtype)
    if c.keys is None:
        c.keys, c.values = new_k, new_v
        return
    if prev % c.step != 0:
        c.keys = c.keys[..., :prev, :]
        c.values = c.values[..., :prev, :]
    c.keys = mx.concatenate([c.keys, new_k], axis=2)
    c.values = mx.concatenate([c.values, new_v], axis=2)
