import dataclasses
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint
from mlx_lm.models.qwen4_exp.config import ModelArgs, TextArgs
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual, RMSNorm
from mlx_lm.models.qwen4_exp.model import Model as Qwen4ExpModelWithHead
from mlx_lm.models.qwen4_exp.model import Qwen4ExpModel

__all__ = [
    "MTP",
    "Model",
    "Qwen4MoeModel",
]

# HF stores these as `w` for a `1 + w` scale, like the tower's norms.
_MTP_FOLD_ONE = (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


class Qwen4MoeModel(Qwen4ExpModel):
    def hidden_streams(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        """The hyper-connection streams before the final mixer, [B, S, hc * d]."""
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])

        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
        return h

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        return self.hyper_connection_mixer(
            self.hidden_streams(ids, cache, input_embeddings)
        )


class MTP(nn.Module):
    """The multi-token prediction head: one attention layer on the tower's streams."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        self.d = args.hidden_size
        self.pre_fc_norm_embedding = RMSNorm(self.d, eps=args.rms_norm_eps)
        # One statistic over all streams, not one per stream.
        self.pre_fc_norm_hidden = RMSNorm(self.d * self.hc, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        layer_args = dataclasses.replace(
            args, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[]
        )
        self.layers = [DecoderLayer(layer_args, layer_idx=0)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)

    def make_cache(self) -> list[Any]:
        return [CacheList(KVCache(), KVCache())]

    def __call__(
        self,
        embeddings: mx.array,
        streams: mx.array,
        cache: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """`embeddings` [B, S, d] of the tokens after the positions of `streams`
        [B, S, hc * d]. Returns the head input for the next tokens and the streams
        for the next draft step."""
        B, S, _ = streams.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        h = self.pre_fc_norm_hidden(streams).reshape(B, S, self.hc, self.d)
        x = (e[..., None, :] + self.fc_hidden(h)).reshape(B, S, -1)
        c = cache[0] if cache is not None else None
        mask = create_attention_mask(x, cache=c[0] if c is not None else None)
        x = self.layers[0](x, mask=mask, conv_mask=None, cache=c, ids=None)
        return self.hyper_connection_mixer(x), x


# The fast path takes one sequence of at most this many tokens.
_FAST_TOKENS = 2


def _plain_cache(cache: list[Any] | None) -> bool:
    """True for the caches of `make_cache` with one unpadded sequence."""
    if cache is None:
        return False
    for c in cache:
        if type(c) is ArraysCache:
            if c.left_padding is not None or c.lengths is not None:
                return False
        elif not (
            type(c) is CacheList
            and len(c.caches) == 2
            and all(type(k) is KVCache for k in c.caches)
        ):
            return False
    return True


class Model(Qwen4ExpModelWithHead):
    def __init__(self, args: ModelArgs):
        super().__init__(args)
        self.model = Qwen4MoeModel(args.text)
        if args.text_config.get("mtp_num_hidden_layers", 0) > 0:
            self.mtp = MTP(args.text)
        # Built at the first decode step: None before, False if not supported.
        self._fast = None

    def _fast_path(self):
        """The fused decode path (turbo.py, program.py), for 4-bit weights."""
        if self._fast is None:
            from mlx_lm.models.qwen4_moe.program import Decoder
            from mlx_lm.models.qwen4_moe.turbo import Turbo

            try:
                turbo = Turbo(self)
                self._fast = (turbo, Decoder(turbo))
            except ValueError, AttributeError, KeyError:
                self._fast = False
        return self._fast

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if (
            input_embeddings is None
            and not self.training
            and inputs.ndim == 2
            and inputs.shape[0] == 1
            and 0 < inputs.shape[1] <= _FAST_TOKENS
            and _plain_cache(cache)
            and self._fast_path()
        ):
            turbo, decoder = self._fast
            if decoder.supports(inputs.shape[1], cache):
                return decoder(inputs, cache)[0][None]
            return turbo(inputs, cache)
        return super().__call__(inputs, cache, input_embeddings)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        mtp = {k: weights.pop(k) for k in list(weights) if k.startswith("mtp.")}
        if "mtp" not in self:
            mtp = {}
        # The HF layout: the tower's rules apply to the head under its prefix.
        hf = any(k.startswith("model.language_model.") for k in weights)
        if hf:
            for k, v in mtp.items():
                if k.endswith(_MTP_FOLD_ONE):
                    v = 1.0 + v
                weights["model.language_model." + k] = v
        out = checkpoint.sanitize(self, weights)
        if hf:
            for k in [k for k in out if k.startswith("model.mtp.")]:
                out[k[len("model.") :]] = out.pop(k)
        else:
            out.update(mtp)
        return out
