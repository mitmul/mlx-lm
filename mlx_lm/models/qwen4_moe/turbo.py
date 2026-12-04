"""Decode path for one sequence and few tokens, built on fused kernels."""

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.models.qwen4_moe import kernels as K

__all__ = [
    "Turbo",
]


def _quant(m: nn.Module, bits: int = 4) -> tuple[mx.array, mx.array, mx.array]:
    """The parts of a quantized layer; the kernels support only this format."""
    if getattr(m, "bits", None) != bits or m.group_size != 64 or m.mode != "affine":
        raise ValueError(
            f"The fast path needs {bits}-bit affine weights, group size 64."
        )
    return m["weight"], m["scales"], m["biases"]


def _merge(parts: list[tuple]) -> tuple[mx.array, mx.array, mx.array]:
    """Stack quantized matrices along the output rows; pad to 8 rows."""
    out = [mx.concatenate(t, axis=0) for t in zip(*parts)]
    pad = -out[0].shape[0] % 8
    if pad:
        out = [mx.pad(t, [(0, pad), (0, 0)]) for t in out]
    return tuple(out)


def _hc(m: nn.Module, d: int) -> dict:
    return {
        "nw": m.hc_norm.weight,
        "down": _merge([_quant(m.input_mix_weight_down)]),
        "up": _quant(m.input_mix_weight_up),
        "d": d,
    }


def _moe(mlp: nn.Module) -> dict:
    sg = mlp.shared_expert_gate
    if isinstance(sg, nn.QuantizedLinear):
        wsg = mx.dequantize(
            sg.weight, sg.scales, sg.biases, group_size=64, bits=sg.bits
        )
    else:
        wsg = sg.weight
    router = mlp.gate.weight
    return {
        # The router rows, then the gate row of the shared expert.
        "wrs": mx.concatenate([router, wsg.reshape(1, -1).astype(router.dtype)]),
        "gate": _quant(mlp.switch_mlp.gate_proj),
        "up": _quant(mlp.switch_mlp.up_proj),
        "down": _quant(mlp.switch_mlp.down_proj),
        "sgate": _quant(mlp.shared_expert.gate_proj),
        "sup": _quant(mlp.shared_expert.up_proj),
        "sdown": _quant(mlp.shared_expert.down_proj),
    }


def _attention(sa: nn.Module) -> dict:
    return {
        # One matrix for q with its gate, k, v, and the indexer's q and k.
        "in": _merge(
            [
                _quant(sa.q_proj),
                _quant(sa.k_proj),
                _quant(sa.v_proj),
                _quant(sa.indexer.index_qk_proj),
            ]
        ),
        "qnw": sa.q_norm.weight,
        "knw": sa.k_norm.weight,
        "iqnw": sa.indexer.q_layernorm.weight,
        "iknw": sa.indexer.k_layernorm.weight,
        "out": _quant(sa.o_proj),
        "indexer": sa.indexer,
    }


def _linear(la: nn.Module) -> dict:
    return {
        # One matrix for q, k, v, then z, b and a.
        "in": _merge(
            [
                _quant(la.in_proj_qkv),
                _quant(la.in_proj_z),
                _quant(la.in_proj_b),
                _quant(la.in_proj_a),
            ]
        ),
        "cw": la.conv1d.weight.reshape(la.conv_dim, -1),
        "a_log": la.A_log,
        "dt_bias": la.dt_bias,
        "nw": la.norm.weight,
        "out": _quant(la.out_proj),
    }


def _ple(pl: nn.Module) -> dict:
    table = pl.ple_embedding
    return {
        "tables": [_quant(e, bits=6) for e in table.ngram_embedding],
        "mults": table._mults,
        "sizes": table._sizes,
        "eos": table.eos_token_id,
        "kv": _merge([_quant(pl.key_proj), _quant(pl.value_proj)]),
        "nwk": pl.norm_key.weight,
        "nwq": pl.norm_query.weight,
        "nwc": pl.norm_conv.weight,
        "cw": pl.conv1d.weight.reshape(pl.conv1d.weight.shape[0], -1),
    }


def _arrays(o: Any):
    if isinstance(o, mx.array):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _arrays(v)
    elif isinstance(o, (tuple, list)):
        for v in o:
            yield from _arrays(v)


class Turbo:
    def __init__(self, model: nn.Module):
        self.model = model
        args = model.args.text
        if args.rms_norm_eps != 1e-6 or args.output_gate_type != "sigmoid":
            raise ValueError("The fast path does not support this config.")
        d = args.hidden_size
        self.hc = args.hc_count
        self.rope_dims = int(args.head_dim * args.partial_rotary_factor)
        self.rope_base = args.rope_theta
        self.budget = args.indexer_budget
        self.embed = _quant(model.model.embed_tokens, bits=8)
        self.layers = []
        for layer in model.model.layers:
            p = {
                "attn_hc": _hc(layer.attn_hyper_connection, d),
                "mlp_hc": _hc(layer.mlp_hyper_connection, d),
                "moe": _moe(layer.mlp),
            }
            if layer.layer_type == "linear_attention":
                p["lin"] = _linear(layer.linear_attn)
            else:
                p["att"] = _attention(layer.self_attn)
            if layer.ple is not None:
                p["ple"] = _ple(layer.ple)
            self.layers.append(p)
        self.mixer = _hc(model.model.hyper_connection_mixer, d)
        self.head = _quant(model.lm_head)
        mx.eval(list(_arrays([self.layers, self.mixer])))

    def _rope_tables(self, S: int, offset: int) -> tuple[mx.array, mx.array]:
        """cos | sin [S, dims] at the token positions, and 3 positions before
        (the first token of the indexer block that ends at each token)."""
        half = self.rope_dims // 2
        e = mx.concatenate([mx.ones((1, S, half)), mx.zeros((1, S, half))], axis=-1)
        kw = {"traditional": False, "base": self.rope_base, "scale": 1.0}
        return (
            mx.fast.rope(e, self.rope_dims, offset=offset, **kw)[0],
            mx.fast.rope(e, self.rope_dims, offset=offset - 3, **kw)[0],
        )

    def select(
        self, qi: mx.array, ivalues: mx.array, att: dict, offset: int, S: int
    ) -> mx.array:
        """The key rows of each query [S, (k + 1) * r]: the picked blocks, then
        the query's own block; -1 where there is none. As QSAIndexer. `ivalues`
        is the buffer of the block keys, with offset + S rows in use."""
        ind = att["indexer"]
        r = ind.compress_ratio
        kv_len = offset + S
        n_blocks = kv_len // r
        block_keys = ivalues[:, 0, r - 1 : n_blocks * r : r]
        n_complete = mx.broadcast_to((offset + 1 + mx.arange(S)) // r, (1, S))
        k = min(ind.block_topk, n_blocks)
        scores = qi @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(ind.head_dim)
        cols = mx.arange(n_blocks)
        if offset + 1 < n_blocks * r:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        cols = mx.broadcast_to(cols, scores.shape)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(cols, top, axis=-1)
        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r)).reshape(1, S, -1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((1, S, 1), mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (
            tok <= mx.arange(kv_len - S, kv_len)[:, None]
        )
        return mx.where(valid, tok, -1)[0].astype(mx.int32)

    def _ple(self, h: mx.array, ids: mx.array, c: Any, ple: dict) -> mx.array:
        eos = ple["eos"]
        # Slot 3 holds the last tokens as `token ^ eos`, as NGramEmbedding.
        if c[3] is not None:
            prev = c[3] ^ eos
        else:
            prev = mx.full((1, 2), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        c[3] = history[:, -2:] ^ eos
        toks = history[0].astype(mx.int32)
        emb = mx.concatenate(
            [K.ple_lookup(toks, ple, 0), K.ple_lookup(toks, ple, 8)], axis=1
        )
        cstate = c[2]
        if cstate is None:
            cstate = mx.zeros((1, 9, h.shape[1]), dtype=mx.float16)
        h, c[2] = K.ple_gate(h, K.qmv(emb, ple["kv"]), ple, cstate)
        return h

    def _attention(
        self, x: mx.array, c: Any, att: dict, rope: tuple, h: mx.array, dw: mx.array
    ) -> mx.array:
        S = x.shape[0]
        kvc, ic = c[0], c[1]
        offset = kvc.offset
        dtype = kvc.keys.dtype if kvc.keys is not None else mx.float16
        u = K.qmv(x, att["in"])
        qh, kh, vh, qi, rawk, blk = K.attn_prep(
            u, att, rope[0], rope[1], ic.keys, ic.offset, dtype
        )
        kvc.update_and_fetch(kh, vh)
        ic.update_and_fetch(rawk, blk)
        if kvc.offset <= self.budget:
            # Nothing reads the indexer cache: keep its graph from growing.
            kvc.keys = mx.depends(kvc.keys, (ic.keys, ic.values))
            sel = None
        else:
            sel = self.select(qi, ic.values, att, offset, S)
        o = K.attn_sdpa(qh, kvc.keys, kvc.values, u, kvc.offset, sel)
        return K.qmv_inject(o, att["out"], h, dw)

    def streams(
        self, ids: mx.array, cache: list[Any], trace: list | None = None
    ) -> mx.array:
        """The hyper-connection streams [S, hc * d] for the tokens ids [1, S]."""
        S = ids.shape[1]
        h = K.embed(ids, self.embed, self.hc)
        rope = None
        for p, c in zip(self.layers, cache, strict=True):
            if "ple" in p:
                h = self._ple(h, ids, c, p["ple"])

            hc = p["attn_hc"]
            dw, rinv = K.hc_down(h, hc)
            x = K.hc_up_mix(dw, h, rinv, hc)
            if "lin" in p:
                lin = p["lin"]
                u = K.qmv(x, lin["in"])
                cstate = c[0]
                if cstate is None:
                    cstate = mx.zeros((1, 3, 8192), dtype=mx.float16)
                state = c[1]
                if state is None:
                    state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
                q, k, v, g, beta, c[0] = K.gdn_prep(u, cstate, lin)
                y, c[1] = gated_delta_kernel(q, k, v, g, beta, state)
                c.advance(S)
                h = K.qmv_inject(K.gdn_post(y, u, lin["nw"]), lin["out"], h, dw)
            else:
                if rope is None:
                    rope = self._rope_tables(S, c[0].offset)
                h = self._attention(x, c, p["att"], rope, h, dw)

            hc = p["mlp_hc"]
            dw, rinv = K.hc_down(h, hc)
            x = K.hc_up_mix(dw, h, rinv, hc)
            moe = p["moe"]
            act, inds, wts = K.moe_up(x, K.moe_logits(x, moe["wrs"]), moe)
            h = K.moe_down_inject(act, inds, wts, moe, h, dw)
            if trace is not None:
                trace.append(h)
        return h

    def logits(self, h: mx.array) -> mx.array:
        dw, rinv = K.hc_down(h, self.mixer)
        return K.qmv(K.hc_up_mix(dw, h, rinv, self.mixer), self.head)

    def __call__(self, ids: mx.array, cache: list[Any]) -> mx.array:
        return self.logits(self.streams(ids, cache))[None]
