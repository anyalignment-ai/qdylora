"""Optional Modal cloud runners for qDyLoRA (`pip install "qdylora[modal]"`)."""

from .presets import PRESETS, ModelPreset, cached_snapshot_dir, resolve_model_spec
from .runtime import (
    DEFAULT_TRAIN_GPUS,
    SUPPORTED_GPUS,
    modal_gpu_arg,
    resolve_gpu_preferences,
    usd_per_second,
    with_options_gpu,
)

__all__ = [
    "DEFAULT_TRAIN_GPUS",
    "ModelPreset",
    "PRESETS",
    "SUPPORTED_GPUS",
    "cached_snapshot_dir",
    "modal_gpu_arg",
    "resolve_gpu_preferences",
    "resolve_model_spec",
    "usd_per_second",
    "with_options_gpu",
]
