"""Model-agnostic nested-rank LoRA primitives ready for standalone use or ``huggingface/peft`` integration."""

from .export import adapter_config, adapter_params, export_prefixes, load_exported_into_gate
from .gate import (
    DEFAULT_LEVELS,
    PEFT_PREFIX,
    QDYLORA_VERSION,
    LoraModule,
    PrefixFactors,
    RankGate,
    RankSampler,
    build_lora_config,
    default_levels,
    load_base_model,
    prefix_tensors,
    rank_levels,
    wrap_model,
)
from .merge import Adapter, merge_adapter, verify_merged
from .optim import AdamHyper, MaskedAdamW, rank_stride
from .targets import ALL_PROJ, ATTN_PROJ, EXPERT_PROJ, GDN_PROJ, MLP_PROJ, projections_with_experts, target_regex

__all__ = [
    "ALL_PROJ",
    "ATTN_PROJ",
    "AdamHyper",
    "Adapter",
    "DEFAULT_LEVELS",
    "EXPERT_PROJ",
    "GDN_PROJ",
    "LoraModule",
    "MLP_PROJ",
    "MaskedAdamW",
    "PEFT_PREFIX",
    "PrefixFactors",
    "QDYLORA_VERSION",
    "RankGate",
    "RankSampler",
    "adapter_config",
    "adapter_params",
    "build_lora_config",
    "default_levels",
    "export_prefixes",
    "load_base_model",
    "load_exported_into_gate",
    "merge_adapter",
    "prefix_tensors",
    "projections_with_experts",
    "rank_levels",
    "rank_stride",
    "target_regex",
    "verify_merged",
    "wrap_model",
]
