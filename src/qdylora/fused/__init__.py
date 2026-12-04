"""Hardware-adaptive NVFP4/FP8/BF16 fused training engine and extensible ``FusedModelBase`` registry."""

from .base import FusedModelBase, check_bias_free, extract_text_backbone, unwrap
from .check import engine_check, kernel_check, optimizer_check
from .data import LAYOUTS, FusedBatch, computed_tokens, fused_collate, plan_microbatches
from .decode import greedy
from .linear import GroupLinear, LinearOptions, QuantSites
from .measure import ladder
from .quant import (
    AUTO,
    BF16,
    CONFIG_PRECISIONS,
    FP8,
    NVFP4,
    PRECISIONS,
    QMat,
    dequantize,
    hardware_supports,
    qmm,
    quantize_fp8,
    quantize_nvfp4,
    quantize_ref,
    resolve_precision,
)
from .registry import FusedOptions, get_fused_model_cls, register_fused_model, registered_model_types

__all__ = [
    "AUTO",
    "BF16",
    "CONFIG_PRECISIONS",
    "FP8",
    "FusedBatch",
    "FusedModelBase",
    "FusedOptions",
    "GroupLinear",
    "LAYOUTS",
    "LinearOptions",
    "NVFP4",
    "PRECISIONS",
    "QMat",
    "QuantSites",
    "check_bias_free",
    "computed_tokens",
    "dequantize",
    "engine_check",
    "extract_text_backbone",
    "fused_collate",
    "get_fused_model_cls",
    "greedy",
    "hardware_supports",
    "kernel_check",
    "ladder",
    "optimizer_check",
    "plan_microbatches",
    "qmm",
    "quantize_fp8",
    "quantize_nvfp4",
    "quantize_ref",
    "register_fused_model",
    "registered_model_types",
    "resolve_precision",
    "unwrap",
]
