"""Wire-protocol specification for native nested-rank LoRA (qDyLoRA) inside ThinkingMachines Tinker.

Tinker exposes a remote stateful LoRA training loop built around three RPC primitives:
1. ``create_lora_training_client(base_model, rank=R, ...)``
2. ``forward_backward(datums, loss_fn="cross_entropy", ...)``
3. ``optim_step(adam_params)``
4. ``save_weights_for_sampler(...)`` / ``save_state(...)``

To support prefix-invariant nested-rank LoRA natively in Tinker with **zero overhead to standard fixed-rank runs**,
only three minimal protocol extensions are needed on the worker side:

1. **Forward/Backward Active Prefix (`active_rank: int | None`)**:
   - Keep LoRA scaling **constant at ``alpha / R``** (never ``alpha / active_rank``!).
   - Mask rank components ``[active_rank, R)`` to zero in ``lora_A`` (2D projections and 3D MoE expert stacks).
2. **Masked AdamW (`active_ranks: tuple[bool, ...] | None`)**:
   - Update ``m``, ``v``, decoupled weight decay, and bias-correction step counters ``steps[r]`` **only** where
     ``active_ranks[r]`` is ``True``; compute gradient clipping norm in FP64 over ``active_ranks`` only.
3. **Prefix Sampler/Adapter Export (`prefix_rank: int | None`)**:
   - Slice ``A[:r]`` and ``B[:, :r] * (alpha / R)`` (or 3D expert-major / rank-major equivalents) and write
     ``lora_alpha = r``, yielding a standard standalone rank-``r`` LoRA checkpoint for vLLM/SGLang/Tinker samplers!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..peft.gate import RankSampler, rank_levels
from ..peft.optim import AdamHyper


@dataclass(frozen=True)
class TinkerDyLoRAConfig:
    """Configuration negotiated at ``create_lora_training_client`` or scheduled client-side per step."""

    max_rank: int = 0  # 0 (or omitted): inferred as max(levels) when levels given, else 16
    levels: tuple[int, ...] | None = None  # None -> powers of 2 up to max_rank
    level_weights: tuple[float, ...] | None = None
    alpha: float | None = None  # None -> alpha = max_rank (constant scale 1.0 across all truncations)
    frozen_lower: bool = False
    seed: int = 0
    adam: AdamHyper = field(default_factory=AdamHyper)

    def __post_init__(self) -> None:
        if self.levels is not None:
            object.__setattr__(self, "levels", tuple(self.levels))
            if not self.levels:
                raise ValueError("levels must not be empty")
        resolved = self.max_rank if self.max_rank else (max(self.levels) if self.levels is not None else 16)
        object.__setattr__(self, "max_rank", int(resolved))
        object.__setattr__(self, "levels", rank_levels(int(resolved), self.levels))

    @property
    def schedule_levels(self) -> tuple[int, ...]:
        return rank_levels(self.max_rank, self.levels)

    @property
    def constant_scaling(self) -> float:
        eff_alpha = float(self.alpha if self.alpha is not None else self.max_rank)
        return eff_alpha / self.max_rank

    def sampler(self) -> RankSampler:
        return RankSampler(self.schedule_levels, self.level_weights, self.seed)

    def to_wire(self) -> dict[str, Any]:
        d = asdict(self)
        d["schedule_levels"] = list(self.schedule_levels)
        d["constant_scaling"] = self.constant_scaling
        return d


@dataclass(frozen=True)
class ForwardBackwardRankExt:
    """Extension field on Tinker ``ForwardBackwardRequest``."""

    active_rank: int
    max_rank: int

    def __post_init__(self) -> None:
        if not 1 <= self.active_rank <= self.max_rank:
            raise ValueError(f"active_rank {self.active_rank} outside [1, {self.max_rank}]")

    def to_wire(self) -> dict[str, int]:
        return {"active_rank": self.active_rank, "max_rank": self.max_rank}


@dataclass(frozen=True)
class OptimStepMaskExt:
    """Extension field on Tinker ``OptimStepRequest``."""

    active_mask: tuple[bool, ...]
    learning_rate: float
    adam: AdamHyper = field(default_factory=AdamHyper)

    def to_wire(self) -> dict[str, Any]:
        return {
            "active_mask": list(self.active_mask),
            "learning_rate": self.learning_rate,
            **self.adam.as_dict(),
        }


@dataclass(frozen=True)
class SamplerPrefixExportExt:
    """Extension field on Tinker ``SaveWeightsForSamplerRequest``."""

    prefix_rank: int
    fold_scaling_into_b: bool = True

    def to_wire(self) -> dict[str, Any]:
        return {"prefix_rank": self.prefix_rank, "fold_scaling_into_b": self.fold_scaling_into_b}
