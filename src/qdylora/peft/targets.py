"""Model-agnostic LoRA target-module and MoE target-parameter discovery for Hugging Face transformers.

Supports both text-only CausalLMs (``model.layers.N.*``: Llama, Qwen2/3, Mistral, Gemma2, Phi3, DeepSeek)
and multimodal ConditionalGeneration wrappers (``model.language_model.layers.N.*``: Qwen3.5/3.8, Gemma3/4),
while safely excluding vision/audio towers, MTP heads, norms, embeddings, and ``lm_head``.

Callers with custom architectures (e.g. GPT-2, ViT, or plain ``nn.Module``s) can also pass explicit
``target_modules`` (regex string or list of module suffixes, or ``"all-linear"``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "out_proj")
GDN_PROJ = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2", "w1", "w2", "w3")
ALL_PROJ = tuple(dict.fromkeys(ATTN_PROJ + GDN_PROJ + MLP_PROJ))

# 3D stacked Mixture-of-Experts weights adapted via PEFT's ``target_parameters`` (e.g. Gemma 4 26B-A4B).
EXPERT_PROJ = ("experts.gate_up_proj", "experts.down_proj")

_BLOCK_MAP: dict[str, tuple[str, ...]] = {
    "q_proj": ("self_attn", "attn"),
    "k_proj": ("self_attn", "attn"),
    "v_proj": ("self_attn", "attn"),
    "o_proj": ("self_attn", "attn"),
    "qkv_proj": ("self_attn", "attn"),
    "in_proj_qkv": ("linear_attn",),
    "in_proj_z": ("linear_attn",),
    "in_proj_a": ("linear_attn",),
    "in_proj_b": ("linear_attn",),
    "out_proj": ("linear_attn", "self_attn", "attn"),
    "gate_proj": ("mlp", "block_sparse_moe"),
    "up_proj": ("mlp", "block_sparse_moe"),
    "down_proj": ("mlp", "block_sparse_moe"),
    "gate_up_proj": ("mlp",),
    "fc1": ("mlp",),
    "fc2": ("mlp",),
    "w1": ("mlp", "block_sparse_moe"),
    "w2": ("mlp", "block_sparse_moe"),
    "w3": ("mlp", "block_sparse_moe"),
}


def projections_with_experts(include_experts: bool = False) -> tuple[str, ...]:
    return ALL_PROJ + EXPERT_PROJ if include_experts else ALL_PROJ


def target_regex(projections: Sequence[str] = ALL_PROJ, layers: tuple[int, int] | None = None) -> str:
    """Build a PEFT ``target_modules`` full-match regex over language-model transformer layers.

    Matches both ``model.layers.<i...>`` (standard CausalLM) and ``model.language_model.layers.<i...>``
    (multimodal ConditionalGeneration), never matching ``visual``, ``vision_tower``, ``audio_tower``,
    ``mtp``, or ``lm_head``.
    """
    unknown = sorted(set(projections) - set(ALL_PROJ) - set(EXPERT_PROJ))
    dense = [p for p in projections if p not in EXPERT_PROJ]
    if unknown or not dense:
        raise ValueError(f"unknown or empty dense projections {unknown}; choose from {ALL_PROJ} (+ {EXPERT_PROJ})")
    if layers is None:
        layer = r"\d+"
    else:
        lo, hi = layers
        if not 0 <= lo <= hi:
            raise ValueError(f"bad layer range {layers}")
        layer = "(?:" + "|".join(str(i) for i in range(lo, hi + 1)) + ")"
    by_block: dict[str, set[str]] = {}
    for p in dense:
        for blk in _BLOCK_MAP[p]:
            by_block.setdefault(blk, set()).add(p)
    alts = "|".join(rf"{blk}\.(?:{'|'.join(sorted(ps))})" for blk, ps in sorted(by_block.items()))
    return rf"(?:.*\.)?(?:model\.(?:language_model\.)?|transformer\.)?(?:layers|h)\.{layer}\.(?:{alts})"


def target_parameters(projections: Sequence[str], layers: tuple[int, int] | None = None) -> list[str]:
    """PEFT ``target_parameters`` suffixes for 3D MoE expert parameter stacks."""
    names = [p for p in EXPERT_PROJ if p in projections]
    if not names or layers is None:
        return names
    out: list[str] = []
    for i in range(layers[0], layers[1] + 1):
        for p in names:
            out.append(f"layers.{i}.{p}")
    return out


def matches_target(name: str, projections: Sequence[str] = ALL_PROJ, layers: tuple[int, int] | None = None) -> bool:
    return re.fullmatch(target_regex(projections, layers), name) is not None
