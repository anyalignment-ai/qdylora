"""Epoch batch scheduling and cosine / WSD / constant learning-rate schedules."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from ..data.rows import TrainRow

SCHEDULES = ("cosine", "wsd", "constant")


@dataclass(frozen=True)
class Step:
    index: int
    epoch: int
    batch: int
    rows: tuple[int, ...]
    tokens: int
    checkpoint: str | None


@dataclass
class EpochSchedule:
    steps: list[Step] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(s.tokens for s in self.steps)


def epoch_order(n: int, epoch: int, seed: int) -> list[int]:
    order = list(range(n))
    random.Random(f"qdylora-schedule-v1/{seed}/{epoch}").shuffle(order)
    return order


def build_epoch_schedule(
    rows: list[TrainRow],
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    checkpoints_per_epoch: int = 2,
) -> EpochSchedule:
    n_batches = math.ceil(len(rows) / batch_size)
    marks: dict[int, str] = {}
    if checkpoints_per_epoch > 0:
        for e in range(epochs):
            for j in range(1, checkpoints_per_epoch + 1):
                idx = e * n_batches + math.ceil(n_batches * j / checkpoints_per_epoch) - 1
                marks[idx] = f"e{e + j / checkpoints_per_epoch:g}"
    sched = EpochSchedule()
    for e in range(epochs):
        order = epoch_order(len(rows), e, seed)
        for b in range(n_batches):
            idx = e * n_batches + b
            chosen = tuple(order[b * batch_size : (b + 1) * batch_size])
            sched.steps.append(
                Step(
                    index=idx,
                    epoch=e,
                    batch=b,
                    rows=chosen,
                    tokens=sum(rows[i].model_input_len for i in chosen),
                    checkpoint=marks.get(idx),
                )
            )
    return sched


@dataclass(frozen=True)
class Cooldown:
    start: int
    length: int
    trigger: str  # "planned_end" | "signal"

    @property
    def end(self) -> int:
        return self.start + self.length - 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def warmup_steps(total: int, warmup_fraction: float) -> int:
    return max(1, math.ceil(total * warmup_fraction)) if warmup_fraction > 0 else 0


def cosine_lr(step: int, total: int, base: float, floor: float, warmup_fraction: float) -> float:
    warm = warmup_steps(total, warmup_fraction)
    if step < warm:
        return base * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm - 1)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def planned_cooldown(total: int, cooldown_fraction: float) -> Cooldown:
    if total < 2:
        return Cooldown(0, max(1, total), "planned_end")
    start = min(total - 1, max(1, round(total / (1 + cooldown_fraction))))
    return Cooldown(start, total - start, "planned_end")


def signal_cooldown(completed: int, total: int, cooldown_fraction: float) -> Cooldown:
    length = max(1, round(cooldown_fraction * completed))
    return Cooldown(completed, max(1, min(length, total - completed)), "signal")


def wsd_lr(step: int, total: int, base: float, floor: float, warmup_fraction: float, cooldown: Cooldown) -> float:
    warm = warmup_steps(total, warmup_fraction)
    if step < warm and step < cooldown.start:
        return base * (step + 1) / warm
    if step >= cooldown.start:
        done = min(step - cooldown.start + 1, cooldown.length)
        return base * (1 - (1 - floor) * done / cooldown.length)
    return base


def active_cooldown(state_cooldown: dict[str, Any] | None, total: int, cooldown_fraction: float) -> Cooldown:
    if state_cooldown:
        return Cooldown(int(state_cooldown["start"]), int(state_cooldown["length"]), str(state_cooldown["trigger"]))
    return planned_cooldown(total, cooldown_fraction)


def lr_for(
    schedule: str,
    step: int,
    total: int,
    base: float,
    floor: float,
    warmup_fraction: float,
    cooldown: Cooldown | None,
) -> float:
    if schedule == "constant":
        warm = warmup_steps(total, warmup_fraction)
        return base * (step + 1) / warm if step < warm else base
    if schedule == "cosine":
        return cosine_lr(step, total, base, floor, warmup_fraction)
    if schedule == "wsd":
        if cooldown is None:
            raise ValueError("wsd schedule requires a Cooldown")
        return wsd_lr(step, total, base, floor, warmup_fraction, cooldown)
    raise ValueError(f"schedule must be one of {SCHEDULES}")


def check_steps(total: int, every_fraction: float | None) -> list[int]:
    if not every_fraction:
        return []
    if not 0 < every_fraction <= 1:
        raise ValueError("check_every_fraction must be in (0, 1]")
    n = math.ceil(1 / every_fraction - 1e-9)
    steps = {min(total - 1, max(0, math.ceil(total * every_fraction * i) - 1)) for i in range(1, n + 1)}
    return sorted(steps | {total - 1})
