"""Configuration and deterministic run planning for nested-rank qDyLoRA training."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..data.rows import TrainRow, load_rendered, split_rows
from ..fused.data import LAYOUTS
from ..fused.quant import AUTO, CONFIG_PRECISIONS
from ..peft.checkpoint_io import sha256_file
from ..peft.gate import QDYLORA_VERSION, RankGate, load_base_model, rank_levels, wrap_model
from ..peft.optim import AdamHyper
from ..peft.targets import ALL_PROJ, EXPERT_PROJ
from .schedule import SCHEDULES, EpochSchedule, build_epoch_schedule, check_steps, planned_cooldown

ENGINES = ("auto", "fused", "hf")
PLAN_KEYS = ("config", "data_sha256", "n_rows", "n_val_rows", "steps")


@dataclass(frozen=True)
class NestedConfig:
    run_name: str
    data: Path
    base_dir: Path
    rank: int = 0  # 0 (or omitted): inferred as max(levels) when levels given, else 16
    levels: tuple[int, ...] | None = None  # None: powers of 2 up to rank (1, 2, 4, ..., rank)
    level_weights: tuple[float, ...] | None = None
    frozen_lower: bool = False
    alpha: float | None = None
    projections: tuple[str, ...] = ALL_PROJ
    experts: bool = False  # convenience flag appending 3D MoE ``EXPERT_PROJ`` to ``projections``
    layers: tuple[int, int] | None = None
    target_modules: str | tuple[str, ...] | None = None
    learning_rate: float = 2e-4
    epochs: int = 2
    batch_size: int = 48
    seed: int = 20261107
    lr_floor: float = 0.1
    warmup_fraction: float = 0.05
    val_fraction: float = 0.05
    checkpoints_per_epoch: int = 2
    max_tokens: int = 16384
    microbatch_tokens: int = 8192
    loss_chunk: int = 2048
    adam: AdamHyper = field(default_factory=AdamHyper)
    gradient_checkpointing: bool = True
    checkpoint_tokens: int | None = None
    save_every_steps: int = 50
    save_every_seconds: float | None = None
    val_at_start: bool = False
    arm_prefix: str = ""
    schedule: str = "wsd"  # "cosine" | "wsd" | "constant"
    cooldown_fraction: float = 0.1
    cooldown_start_step: int | None = None
    check_every_fraction: float | None = None
    canary_path: Path | None = None
    canary_ranks: tuple[int, ...] = (4, 16)
    canary_max_new_tokens: int = 512
    val_rows_limit: int | None = None
    val_levels: tuple[int, ...] | None = None
    val_design: str = "paired"  # "full" | "paired"
    val_check_rows: int = 100
    val_final_rows: int = 300
    val_check_levels: tuple[int, ...] | None = None
    engine: str = "auto"  # "auto" | "fused" | "hf"
    base_precision: str = AUTO  # "auto" | "bf16" | "fp8" | "nvfp4"
    keep_bf16_base: bool = True
    emulate_quantized: bool | None = None
    nvfp4_headroom: float = 8.0
    layout: str = "packed"  # "padded" | "packed"
    length_grid: int = 128
    eval_microbatch_tokens: int | None = None
    recompute_tokens: int | None = None
    flash_qla: bool = True
    export_levels: tuple[int, ...] | None = None
    check_exports: bool = True
    check_checkpoints: bool = True
    init_from: str | None = None  # "<run>/ckpt/<name>" under out_root
    warmstart_adapter_dir: Path | None = None  # weights-only full-rank PEFT export directory

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", Path(self.data))
        object.__setattr__(self, "base_dir", Path(self.base_dir))
        if self.levels is not None:
            object.__setattr__(self, "levels", tuple(self.levels))
            if not self.levels:
                raise ValueError("levels must not be empty")
        resolved_rank = self.rank if self.rank else (max(self.levels) if self.levels is not None else 16)
        object.__setattr__(self, "rank", int(resolved_rank))
        resolved_levels = rank_levels(int(resolved_rank), self.levels)
        object.__setattr__(self, "levels", resolved_levels)
        if self.canary_path is not None:
            object.__setattr__(self, "canary_path", Path(self.canary_path))
        if self.warmstart_adapter_dir is not None:
            object.__setattr__(self, "warmstart_adapter_dir", Path(self.warmstart_adapter_dir))
        if self.experts:
            merged = tuple(dict.fromkeys((*self.projections, *EXPERT_PROJ)))
            object.__setattr__(self, "projections", merged)
        if self.engine == "lean":
            object.__setattr__(self, "engine", "fused")
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, got {self.engine!r}")
        if self.base_precision not in CONFIG_PRECISIONS:
            raise ValueError(f"base_precision must be one of {CONFIG_PRECISIONS}, got {self.base_precision!r}")
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {self.layout!r}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {self.schedule!r}")
        if self.val_design not in ("full", "paired"):
            raise ValueError("val_design must be 'full' or 'paired'")
        if self.recompute_tokens is not None and (type(self.recompute_tokens) is not int or self.recompute_tokens < 0):
            raise ValueError("recompute_tokens must be None or a nonnegative integer")
        if self.init_from and self.warmstart_adapter_dir:
            raise ValueError("init_from and warmstart_adapter_dir are mutually exclusive")
        if self.export_levels is not None and not set(self.export_levels) <= set(self.schedule_levels):
            raise ValueError(f"export_levels must be a subset of {self.schedule_levels}")

    @property
    def schedule_levels(self) -> tuple[int, ...]:
        return rank_levels(self.rank, self.levels)

    @property
    def exported_levels(self) -> tuple[int, ...]:
        if self.export_levels is None:
            return self.schedule_levels
        return tuple(r for r in self.schedule_levels if r in set(self.export_levels))

    @property
    def heldout_levels(self) -> tuple[int, ...]:
        return self.val_levels or self.schedule_levels

    @property
    def check_levels(self) -> tuple[int, ...]:
        if self.val_check_levels:
            return self.val_check_levels
        return tuple(r for r in self.heldout_levels if r in (1, 4, self.rank)) or self.heldout_levels

    @property
    def arms_prefix(self) -> str:
        return self.arm_prefix or f"qdylora_r{self.rank}"

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["data"], d["base_dir"] = str(self.data), str(self.base_dir)
        d["canary_path"] = str(self.canary_path) if self.canary_path else None
        d["warmstart_adapter_dir"] = str(self.warmstart_adapter_dir) if self.warmstart_adapter_dir else None
        d["schedule_levels"] = list(self.schedule_levels)
        return d


ModelFactory = Callable[[NestedConfig], tuple[Any, RankGate]]


def build_default_model(cfg: NestedConfig, device: str) -> tuple[Any, RankGate]:
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    base = load_base_model(cfg.base_dir, device=device, dtype=dtype)
    return wrap_model(
        base,
        rank=cfg.rank,
        alpha=cfg.alpha,
        projections=cfg.projections,
        layers=cfg.layers,
        target_modules=cfg.target_modules,
        init_seed=cfg.seed,
    )


def make_plan(
    cfg: NestedConfig,
    rows: list[TrainRow],
    val_rows: list[TrainRow],
    sched: EpochSchedule,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    total = len(sched.steps)
    checks = check_steps(total, cfg.check_every_fraction)
    n_evals = len(checks) if checks else sum(1 for s in sched.steps if s.checkpoint)
    val_tokens = sum(r.model_input_len for r in val_rows)
    val_forward = val_tokens * len(cfg.schedule_levels) * n_evals
    if cfg.schedule == "wsd":
        cd = planned_cooldown(total, cfg.cooldown_fraction)
        lr_text = (
            f"wsd: warmup {cfg.warmup_fraction:g}, constant {cfg.learning_rate:g}, "
            f"cooldown to {cfg.lr_floor:g}x (steps {cd.start}-{cd.end})"
        )
    elif cfg.schedule == "constant":
        lr_text = f"warmup {cfg.warmup_fraction:g}, constant {cfg.learning_rate:g}"
    else:
        lr_text = f"warmup {cfg.warmup_fraction:g}, cosine to {cfg.lr_floor:g}x {cfg.learning_rate:g}"
    return {
        "version": QDYLORA_VERSION,
        "config": cfg.public(),
        "data_sha256": sha256_file(cfg.data),
        "data_manifest": manifest,
        "n_rows": len(rows),
        "n_val_rows": len(val_rows),
        "steps": total,
        "steps_per_epoch": total // cfg.epochs,
        "checkpoints": {s.checkpoint: s.index for s in sched.steps if s.checkpoint},
        "checks": checks,
        "train_tokens": sched.tokens,
        "supervised_tokens_per_epoch": sum(r.target_weight for r in rows),
        "val_tokens_per_rank": val_tokens,
        "val_forward_tokens": val_forward,
        "lr_schedule": lr_text,
        "scaling": "constant alpha / R across all prefix ranks; exports fold scale into B with alpha = r",
    }


def plan_only(cfg: NestedConfig) -> dict[str, Any]:
    all_rows, manifest = load_rendered(cfg.data, cfg.max_tokens)
    rows, val_rows = split_rows(all_rows, cfg.val_fraction, cfg.seed)
    sched = build_epoch_schedule(
        rows,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        checkpoints_per_epoch=cfg.checkpoints_per_epoch,
    )
    return make_plan(cfg, rows, val_rows, sched, manifest)


def plan_matches(prior: dict[str, Any], plan: dict[str, Any]) -> bool:
    p1 = json.loads(json.dumps(prior, default=str))
    p2 = json.loads(json.dumps(plan, default=str))
    return all(p1.get(k) == p2.get(k) for k in PLAN_KEYS)
