"""Throughput, memory, and precision ladder benchmark for fused models."""

from __future__ import annotations

import dataclasses
import gc
import subprocess
import threading
import time
from typing import Any

import torch

from ..data.rows import load_rendered, split_rows
from ..peft.gate import RankSampler
from ..peft.optim import MaskedAdamW
from .quant import hardware_supports, resolve_precision


class GpuSampler:
    def __init__(self, every: float = 0.25) -> None:
        self.every, self.live = every, True
        self.samples: list[float] = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.live:
            try:
                text = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout
                self.samples.append(float(text.split()[0]))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                self.live = False
            time.sleep(self.every)

    def reset(self) -> None:
        self.samples = []

    def mean(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None

    def stop(self) -> None:
        self.live = False


def ladder(
    cfg: Any,
    *,
    device: str = "cuda",
    budgets: list[int],
    precisions: list[str],
    steps: int = 3,
    model_factory: Any = None,
) -> dict[str, Any]:
    """Run warm + timed steps across ``precisions`` and ``budgets`` to find optimal throughput and VRAM."""
    from ..trainer.config import build_default_model
    from ..trainer.engine import FusedEngine
    from ..trainer.schedule import build_epoch_schedule, cosine_lr

    all_rows, _ = load_rendered(cfg.data, cfg.max_tokens)
    train_rows, _ = split_rows(all_rows, cfg.val_fraction, cfg.seed)
    sched = build_epoch_schedule(
        train_rows,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        checkpoints_per_epoch=cfg.checkpoints_per_epoch,
    )
    t0 = time.time()
    model, gate = (model_factory or (lambda c: build_default_model(c, device)))(cfg)
    model.train()
    cuda = device.startswith("cuda")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None
    out: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if cuda else device,
        "device_total_gb": total_gb,
        "load_seconds": time.time() - t0,
        "weights_gb": torch.cuda.memory_allocated() / 2**30 if cuda else None,
        "batch_size": cfg.batch_size,
        "layout": cfg.layout,
        "length_grid": cfg.length_grid,
        "rungs": [],
    }
    sampler = RankSampler(cfg.schedule_levels, cfg.level_weights, cfg.seed)
    gpu = GpuSampler() if cuda else None
    for req_prec in precisions:
        precision = resolve_precision(req_prec, device)
        if precision != "bf16" and cuda and not hardware_supports(precision, device):
            out["rungs"].append({"precision": precision, "skipped": "GPU lacks native scaled GEMM for this format"})
            continue
        base_cfg = dataclasses.replace(cfg, engine="fused", base_precision=precision)
        t0 = time.time()
        engine = FusedEngine(model, gate, base_cfg, device)
        build_s = time.time() - t0
        for budget in sorted(budgets):
            engine.cfg = dataclasses.replace(base_cfg, microbatch_tokens=budget)
            opt = MaskedAdamW(gate.parameters(), cfg.rank, cfg.adam)
            rung: dict[str, Any] = {"precision": precision, "microbatch_tokens": budget, "engine_seconds": build_s}
            try:
                timed: list[tuple[int, float, int, int]] = []
                res: dict[str, Any] = {}
                for warm in (True, False):
                    if cuda and not warm:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        if gpu is not None:
                            gpu.reset()
                    w0 = time.time()
                    for step in sched.steps[:steps]:
                        s0 = time.time()
                        b = sampler.sample(step.index)
                        lr = cosine_lr(
                            step.index, len(sched.steps), cfg.learning_rate, cfg.lr_floor, cfg.warmup_fraction
                        )
                        res = engine.train_step(opt, [train_rows[j] for j in step.rows], b, gate.active(0, b), lr)
                        if cuda:
                            torch.cuda.synchronize()
                        if not warm:
                            timed.append((step.tokens, time.time() - s0, res["computed_tokens"], res["microbatches"]))
                    if warm:
                        rung["first_pass_seconds"] = time.time() - w0
                tok, sec = sum(t[0] for t in timed), sum(t[1] for t in timed)
                rung |= {
                    "tokens_per_s": tok / sec,
                    "step_seconds": sec / len(timed),
                    "padding_fraction": sum(t[2] for t in timed) / tok - 1.0,
                    "microbatches_per_step": sum(t[3] for t in timed) / len(timed),
                    "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
                    "gpu_utilization": gpu.mean() if gpu else None,
                    "engine_memory": engine.fused.memory(),
                    "quant_growth": engine.fused.quant_growth(),
                    "nll": res.get("nll"),
                }
            except torch.OutOfMemoryError as exc:
                rung["out_of_memory"] = str(exc)[:160]
            opt.zero_grad()
            del opt
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            out["rungs"].append(rung)
            if "out_of_memory" in rung:
                break
        del engine
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    if gpu:
        gpu.stop()
    return out
