"""Client-side Tinker helpers: ``TrainRow`` <-> ``Datum`` conversion and deterministic step schedules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ..data.rows import TrainRow
from ..trainer.schedule import cosine_lr
from .protocol import ForwardBackwardRankExt, OptimStepMaskExt, SamplerPrefixExportExt, TinkerDyLoRAConfig


def row_to_datum_dict(row: TrainRow) -> dict[str, Any]:
    """Serialize a ``TrainRow`` into Tinker's ``Datum`` schema (shifted causal targets + aligned loss weights)."""
    return {
        "model_input": {"tokens": list(row.tokens[:-1])},
        "loss_fn_inputs": {
            "target_tokens": list(row.tokens[1:]),
            "weights": [float(w) for w in row.weights[1:]],
        },
    }


def to_tinker_datum(row: TrainRow) -> Any:
    """Construct a ``tinker.types.Datum`` when the ``tinker`` SDK is installed, else return the wire dict."""
    try:
        from tinker import types

        return types.Datum(
            model_input=types.ModelInput.from_ints(list(row.tokens[:-1])),
            loss_fn_inputs={
                "target_tokens": types.TensorData(
                    data=list(row.tokens[1:]), dtype="int64", shape=[row.model_input_len]
                ),
                "weights": types.TensorData(
                    data=[float(w) for w in row.weights[1:]], dtype="float32", shape=[row.model_input_len]
                ),
            },
        )
    except ImportError:
        return row_to_datum_dict(row)


@dataclass(frozen=True)
class TinkerStepPlan:
    step: int
    active_rank: int
    active_mask: tuple[bool, ...]
    learning_rate: float
    fb_ext: ForwardBackwardRankExt
    opt_ext: OptimStepMaskExt

    def active_tensor(self) -> torch.Tensor:
        return torch.tensor(self.active_mask, dtype=torch.bool)


class TinkerNestedDriver:
    """Deterministic step planner emitting ``(ForwardBackwardRankExt, OptimStepMaskExt)`` per logical step."""

    def __init__(
        self,
        cfg: TinkerDyLoRAConfig,
        *,
        total_steps: int,
        peak_lr: float = 2e-4,
        lr_floor: float = 0.1,
        warmup_fraction: float = 0.05,
    ) -> None:
        self.cfg = cfg
        self.sampler = cfg.sampler()
        self.total_steps = total_steps
        self.peak_lr = peak_lr
        self.lr_floor = lr_floor
        self.warmup_fraction = warmup_fraction

    def step_plan(self, step: int) -> TinkerStepPlan:
        b = self.sampler.sample(step)
        lo, hi = self.sampler.block(b) if self.cfg.frozen_lower else (0, b)
        mask = tuple(lo <= i < hi for i in range(self.cfg.max_rank))
        lr = cosine_lr(step, self.total_steps, self.peak_lr, self.lr_floor, self.warmup_fraction)
        return TinkerStepPlan(
            step=step,
            active_rank=b,
            active_mask=mask,
            learning_rate=lr,
            fb_ext=ForwardBackwardRankExt(active_rank=b, max_rank=self.cfg.max_rank),
            opt_ext=OptimStepMaskExt(active_mask=mask, learning_rate=lr, adam=self.cfg.adam),
        )

    def export_specs(self, ranks: tuple[int, ...] | None = None) -> list[SamplerPrefixExportExt]:
        chosen = ranks or self.cfg.schedule_levels
        return [SamplerPrefixExportExt(prefix_rank=r) for r in chosen]


class TinkerWorkerProtocol(Protocol):
    def forward_backward(self, datums: list[Any], *, active_rank: int) -> dict[str, Any]: ...

    def optim_step(self, *, active_mask: tuple[bool, ...], lr: float) -> float: ...

    def save_sampler_prefix(self, *, prefix_rank: int) -> dict[str, torch.Tensor]: ...
