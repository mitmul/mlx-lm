# Qwen4 (qwen4_moe): the qwen4_exp tower with its MTP head. Text only.

from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_moe.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]
