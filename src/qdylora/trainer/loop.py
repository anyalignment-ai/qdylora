"""Resumable qDyLoRA training loop with multi-rank paired validation, WSD signals, and PEFT prefix export."""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from ..data.rows import TrainRow, load_rendered, split_rows
from ..peft.checkpoint_io import atomic_json, require_finite_scalar, require_finite_tensors, snapshot_identity
from ..peft.export import export_prefixes, load_exported_into_gate
from ..peft.gate import RankGate, RankSampler
from ..peft.optim import MaskedAdamW
from .config import PLAN_KEYS, ModelFactory, NestedConfig, build_default_model, make_plan, plan_matches
from .engine import Engine, build_engine
from .schedule import (
    Cooldown,
    active_cooldown,
    build_epoch_schedule,
    check_steps,
    lr_for,
    signal_cooldown,
    warmup_steps,
)
from .state import RunDir, load_checkpoint, now, save_checkpoint
from .telemetry import Telemetry
from .validation import PairedValidation, base_cache_path, load_canary

TERMINAL = ("complete", "stopped")


class _CheckRunner:
    def __init__(
        self,
        cfg: NestedConfig,
        run: RunDir,
        engine: Engine,
        gate: RankGate,
        val_rows: list[TrainRow],
        validation: PairedValidation | None,
        canary: list[dict[str, Any]],
        tokenizer: Any,
        telemetry: Telemetry,
        total: int,
    ) -> None:
        self.cfg, self.run, self.engine, self.gate = cfg, run, engine, gate
        self.val_rows, self.validation, self.canary, self.tok = val_rows, validation, canary, tokenizer
        self.telemetry, self.total = telemetry, total

    def __call__(self, step: int, lr: float, state: dict[str, Any], is_last: bool) -> dict[str, Any]:
        cfg, run = self.cfg, self.run
        out = run.check_dir(step)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        detail: dict[int, dict[str, Any]] = {}
        if self.validation is not None:
            detail = self.validation.check(step, is_last, out)
            vals = {r: d["nll"] for r, d in detail.items()}
        else:
            vals = self.engine.evaluate(self.val_rows, cfg.heldout_levels) if self.val_rows else {}
        val_s = time.time() - t0
        name = f"check-{step}"
        for r, nll in vals.items():
            extra = {k: v for k, v in detail.get(r, {}).items() if k != "nll"}
            run.append(run.val, {"step": step, "checkpoint": name, "rank": r, "nll": nll, **extra})
        t1 = time.time()
        ranks = sorted({r for r in cfg.canary_ranks if r <= cfg.rank}) if self.canary else []
        canaries = self.engine.answer(self.tok, self.canary, ranks, out, cfg.canary_max_new_tokens) if ranks else []
        canary_s = time.time() - t1
        base_id = snapshot_identity(cfg.base_dir)
        training = {"run": cfg.run_name, "step": step, "check": name, "base_identity": base_id}
        if cfg.check_exports:
            require_finite_tensors((f"factor[{i}]", p) for i, (p, _) in enumerate(self.gate.parameters()))
            export_prefixes(
                self.gate,
                out / "adapters",
                cfg.exported_levels,
                arm_prefix=cfg.arms_prefix,
                base_id=base_id,
                training=training,
            )
        secs = {"val": val_s, "canary": canary_s, "total": time.time() - t0}
        heldout = {str(r): v for r, v in vals.items()}
        table: dict[str, Any] = {
            "run": cfg.run_name,
            "step": step,
            "completed_steps": step + 1,
            "planned_steps": self.total,
            "fraction": (step + 1) / self.total,
            "lr": lr,
            "heldout_nll": heldout,
            "heldout_detail": {str(r): d for r, d in detail.items()},
            "base_nll": (state.get("base_val") or {}).get("nll"),
            "cooldown": state.get("cooldown"),
            "canary": canaries,
            "adapters": str(out / "adapters") if cfg.check_exports else None,
            "seconds": secs,
            "finished": now(),
        }
        atomic_json(out / "heldout.json", table)
        metrics: dict[str, Any] = {f"val/r{r}/nll": v for r, v in vals.items()}
        metrics |= {"check/seconds": secs["total"], "check/val_seconds": val_s, "check/canary_seconds": canary_s}
        self.telemetry.log(metrics, step)
        state["final_val"] = heldout or state.get("final_val")
        state.setdefault("checks", []).append({"step": step, "dir": str(out.relative_to(run.dir)), "val": heldout})
        print(
            json.dumps({"run": cfg.run_name, "check": step, "val": heldout, "seconds": secs}),
            file=sys.stderr,
            flush=True,
        )
        return table


def run_nested(
    cfg: NestedConfig,
    *,
    out_root: Path,
    device: str = "cpu",
    model_factory: ModelFactory | None = None,
    wandb_mode: str = "auto",
    wandb_group: str | None = None,
    wandb_factory: Any = None,
    stop_after_steps: int | None = None,
    max_seconds: float | None = None,
    on_save: Callable[[], None] | None = None,
    tokenizer: Any = None,
    before_signals: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Train or resume a nested-rank qDyLoRA run and export standalone PEFT prefix adapters."""
    started = time.time()
    out_root = Path(out_root)
    run = RunDir(out_root / cfg.run_name)
    all_rows, manifest = load_rendered(cfg.data, cfg.max_tokens)
    rows, val_rows = split_rows(all_rows, cfg.val_fraction, cfg.seed)
    sched = build_epoch_schedule(
        rows,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        checkpoints_per_epoch=cfg.checkpoints_per_epoch,
    )
    plan = make_plan(cfg, rows, val_rows, sched, manifest)
    if cfg.val_design == "full" and cfg.val_rows_limit and len(val_rows) > cfg.val_rows_limit:
        keep = sorted(random.Random(f"qdylora-valcap-v1/{cfg.seed}").sample(range(len(val_rows)), cfg.val_rows_limit))
        val_rows = [val_rows[i] for i in keep]
        plan["eval_val_ids"] = [r.id for r in val_rows]
    if run.plan.exists() and not plan_matches(json.loads(run.plan.read_text()), plan):
        raise RuntimeError(f"{cfg.run_name}: existing run directory has a conflicting plan.json")
    state = run.read_state()
    if state["status"] in TERMINAL:
        return {"run": cfg.run_name, "status": state["status"], "skipped": True, "exports": state.get("exports")}
    telemetry = Telemetry(wandb_mode, run_name=cfg.run_name, group=wandb_group, factory=wandb_factory)
    run.dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run.plan, plan)
    if cfg.init_from and state["status"] == "new" and not state.get("latest"):
        src = out_root / cfg.init_from
        meta = json.loads((src / "meta.json").read_text())
        shutil.copytree(src, run.ckpt / "latest", dirs_exist_ok=True)
        state["latest"] = {"name": "latest", "step": meta["step"], "path": "ckpt/latest"}
        state["completed_steps"] = meta["step"] + 1
        state["init_from"] = {"path": str(src), "meta": meta, "copied": now()}
        run.write_state(state)
    os.environ["FLA_FLASH_QLA"] = "1" if cfg.flash_qla else "0"
    model, gate = (model_factory or (lambda c: build_default_model(c, device)))(cfg)
    if cfg.warmstart_adapter_dir is not None and not state.get("latest"):
        state["warmstart"] = load_exported_into_gate(cfg.warmstart_adapter_dir, gate)
    model.train()
    engine = build_engine(cfg, model, gate, device)
    validation = None
    val_scheduled = cfg.val_at_start or cfg.check_every_fraction or any(s.checkpoint for s in sched.steps)
    if cfg.val_design == "paired" and val_rows and val_scheduled:
        identity = snapshot_identity(cfg.base_dir)
        eval_prec = engine.effective_precision if engine.name == "fused" and not cfg.keep_bf16_base else "bf16"
        validation = PairedValidation(
            val_rows,
            engine.score_rows,
            check_rows=cfg.val_check_rows,
            final_rows=cfg.val_final_rows,
            check_levels=cfg.check_levels,
            final_levels=cfg.heldout_levels,
            base_path=base_cache_path(cfg.data, identity, eval_prec),
            base_meta={"data": str(cfg.data), "base": identity, "precision": eval_prec, "engine": engine.name},
        )
        if state.get("checks"):
            validation.restore(run.dir / state["checks"][-1]["dir"] / "heldout_rows.json")
    opt = MaskedAdamW(gate.parameters(), cfg.rank, cfg.adam)
    sampler = RankSampler(cfg.schedule_levels, cfg.level_weights, cfg.seed)
    resume_at = 0
    if state.get("latest"):
        resume_at = load_checkpoint(run.dir / state["latest"]["path"], gate, opt) + 1
    run.trim(resume_at)
    if cfg.cooldown_start_step is not None and not state.get("cooldown") and resume_at >= cfg.cooldown_start_step:
        raise ValueError(f"cooldown_start_step {cfg.cooldown_start_step} must be > resume_at {resume_at}")
    telemetry.start({**cfg.public(), **{k: plan[k] for k in PLAN_KEYS[2:]}}, resumed=bool(resume_at))
    state["status"] = "running"
    state.setdefault("wandb_url", telemetry.url)
    state.setdefault("signals_acted", [])
    state["sessions"].append(
        {
            "started": now(),
            "resume_at": resume_at,
            "device": device,
            "engine": engine.name,
            "effective_precision": engine.effective_precision,
        }
    )
    run.write_state(state)
    total = len(sched.steps)
    checks = set(check_steps(total, cfg.check_every_fraction))
    canary = load_canary(cfg.canary_path) if cfg.canary_path and checks else []
    if tokenizer is None and canary:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(cfg.base_dir))
    check = _CheckRunner(cfg, run, engine, gate, val_rows, validation, canary, tokenizer, telemetry, total)

    def commit() -> None:
        if on_save:
            on_save()

    if validation is not None and "base_val" not in state:
        state["base_val"] = validation.ensure_base()
        telemetry.log({"val/base/nll": state["base_val"]["nll"]}, 0)
        run.write_state(state)
        commit()
    elif cfg.val_at_start and resume_at == 0 and val_rows and "base_val" not in state:
        zero_b = all(float(m.b.detach().abs().max()) == 0.0 for m in gate.modules)
        base_nll = engine.evaluate(val_rows, (cfg.rank,))[cfg.rank]
        state["base_val"] = {"nll": base_nll, "adapter_is_zero": zero_b}
        for r in cfg.schedule_levels:
            run.append(run.val, {"step": -1, "checkpoint": "e0", "rank": r, "nll": base_nll, "base": zero_b})
        telemetry.log({"val/base/nll": base_nll, **{f"val/r{r}/nll": base_nll for r in cfg.schedule_levels}}, 0)
        run.write_state(state)
        commit()

    last_save = [time.time()]

    def cooldown() -> Cooldown | None:
        return active_cooldown(state.get("cooldown"), total, cfg.cooldown_fraction) if cfg.schedule == "wsd" else None

    def save(name: str, step: int, named: bool) -> None:
        cd = cooldown()
        context = {
            "plan": plan,
            "base_identity": snapshot_identity(cfg.base_dir),
            "completed_steps": step + 1,
            "cooldown": cd.as_dict() if cd else None,
            "last_lr": lr_for(cfg.schedule, step, total, cfg.learning_rate, cfg.lr_floor, cfg.warmup_fraction, cd)
            if step >= 0
            else None,
        }
        path = save_checkpoint(run, name, step, gate, opt, context=context)
        last_save[0] = time.time()
        state["latest"] = {"name": name, "step": step, "path": str(path.relative_to(run.dir))}
        if named:
            state["checkpoints"].append({"name": name, "step": step, "path": str(path.relative_to(run.dir))})
            shutil.rmtree(run.ckpt / "latest", ignore_errors=True)
        state["completed_steps"] = step + 1
        run.write_state(state)
        commit()

    def save_continuation(step: int) -> None:
        prefix = "pre-cooldown" if cfg.schedule == "wsd" else "pre-anneal"
        name = f"{prefix}-{step}"
        if (state.get("continuation_checkpoint") or {}).get("name") != name and step >= 0:
            state["continuation_checkpoint"] = {"name": name, "step": step, "path": f"ckpt/{name}"}
            save(name, step, named=True)

    end = cd.end if (cd := cooldown()) else total - 1
    ended_by = "planned_end"
    last_step = resume_at - 1
    for done_here, step in enumerate(sched.steps[resume_at : end + 1], start=1):
        cd = cooldown()
        anneal_at = (
            cd.start if cd else (warmup_steps(total, cfg.warmup_fraction) + 1 if cfg.schedule == "cosine" else None)
        )
        if step.index == anneal_at and step.index > 0:
            save_continuation(step.index - 1)
        t0 = time.time()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        b = sampler.sample(step.index)
        lo, hi = sampler.block(b) if cfg.frozen_lower else (0, b)
        lr = lr_for(cfg.schedule, step.index, total, cfg.learning_rate, cfg.lr_floor, cfg.warmup_fraction, cooldown())
        batch_rows = [rows[i] for i in step.rows]
        try:
            res = engine.train_step(opt, batch_rows, b, gate.active(lo, hi), lr)
        except FloatingPointError as exc:
            state.update(status="failed_nonfinite", failed_step=step.index, error=str(exc), finished=now())
            run.write_state(state)
            commit()
            telemetry.finish()
            raise
        seconds = time.time() - t0
        line = {
            "step": step.index,
            "epoch": step.epoch,
            "batch": step.batch,
            "lr": lr,
            "rank": b,
            **res,
            "sequences": len(batch_rows),
            "tokens": step.tokens,
            "seconds": seconds,
            "tokens_per_s": step.tokens / max(seconds, 1e-9),
        }
        if device.startswith("cuda"):
            line["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        run.append(run.loss, line)
        metrics = {f"train/{k}": v for k, v in line.items() if k not in ("step", "batch")}
        metrics[f"train/r{b}/nll"] = res["nll"]
        telemetry.log(metrics, step.index)
        state["final_loss"] = res["nll"]
        last_step = step.index
        is_end = step.index == end
        if checks and (step.index in checks or is_end):
            check(step.index, lr, state, is_end)
            if cfg.check_checkpoints:
                save(f"check-{step.index}", step.index, named=True)
            else:
                state["completed_steps"] = step.index + 1
                run.write_state(state)
                commit()
            if before_signals:
                before_signals()
            signals = run.signals()
            if "STOP" in signals and not is_end:
                state["signals_acted"].append({"signal": "STOP", "step": step.index, "at": now()})
                ended_by = "stop_signal"
                break
            cd = cooldown()
            if "COOLDOWN" in signals and cd is not None and not state.get("cooldown") and step.index + 1 < cd.start:
                new = signal_cooldown(step.index + 1, total, cfg.cooldown_fraction)
                state["cooldown"] = new.as_dict()
                state["signals_acted"].append({"signal": "COOLDOWN", "step": step.index, "at": now(), **new.as_dict()})
                end = new.end
                run.write_state(state)
                commit()
                print(json.dumps({"run": cfg.run_name, "cooldown": new.as_dict()}), file=sys.stderr, flush=True)
        elif step.checkpoint:
            if val_rows and not (checks and validation is not None):
                if validation is not None:
                    vals = {r: d["nll"] for r, d in validation.check(step.index, False).items()}
                else:
                    vals = engine.evaluate(val_rows, cfg.heldout_levels)
                for r, nll in vals.items():
                    run.append(run.val, {"step": step.index, "checkpoint": step.checkpoint, "rank": r, "nll": nll})
                telemetry.log({f"val/r{r}/nll": nll for r, nll in vals.items()}, step.index)
                state["final_val"] = {str(r): v for r, v in vals.items()}
            save(step.checkpoint, step.index, named=True)
            print(
                json.dumps(
                    {
                        "run": cfg.run_name,
                        "checkpoint": step.checkpoint,
                        "step": step.index,
                        "val": state.get("final_val"),
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
        elif (
            time.time() - last_save[0] >= cfg.save_every_seconds
            if cfg.save_every_seconds
            else bool(cfg.save_every_steps and (step.index + 1) % cfg.save_every_steps == 0)
        ):
            save("latest", step.index, named=False)
        cd = cooldown()
        if (
            cfg.cooldown_start_step is not None
            and step.index + 1 == cfg.cooldown_start_step
            and cd is not None
            and not state.get("cooldown")
            and step.index + 1 < cd.start
        ):
            new = signal_cooldown(step.index + 1, total, cfg.cooldown_fraction)
            state["cooldown"] = new.as_dict()
            state["signals_acted"].append(
                {"signal": "cooldown_start_step", "step": step.index, "at": now(), **new.as_dict()}
            )
            end = new.end
            save_continuation(step.index)
            print(json.dumps({"run": cfg.run_name, "cooldown": new.as_dict()}), file=sys.stderr, flush=True)
        if is_end:
            ended_by = "signal_cooldown" if state.get("cooldown") else "planned_end"
            break
        out_of_time = max_seconds is not None and time.time() - started > max_seconds
        if (stop_after_steps is not None and done_here >= stop_after_steps) or out_of_time:
            if (state.get("latest") or {}).get("step") != step.index:
                save("latest", step.index, named=False)
            state["status"] = "paused"
            run.write_state(state)
            telemetry.finish()
            return {"run": cfg.run_name, "status": "paused", "completed_steps": step.index + 1, "steps": total}

    if (state.get("latest") or {}).get("name") != "final" or state["latest"]["step"] != last_step:
        save("final", last_step, named=True)
    require_finite_tensors((f"factor[{i}]", p) for i, (p, _) in enumerate(gate.parameters()))
    require_finite_scalar(float(state["final_loss"]), "final training loss before export")
    base_id = snapshot_identity(cfg.base_dir)
    training_meta = {
        "run": cfg.run_name,
        "steps": total,
        "completed_steps": state.get("completed_steps"),
        "ended_by": ended_by,
        "data_sha256": plan["data_sha256"],
        "config": cfg.public(),
        "final_val": state.get("final_val"),
        "base_identity": base_id,
        "engine": engine.name,
        "effective_precision": engine.effective_precision,
    }
    index = export_prefixes(
        gate,
        run.exports,
        cfg.exported_levels,
        arm_prefix=cfg.arms_prefix,
        base_id=base_id,
        training=training_meta,
    )
    status = "stopped" if ended_by == "stop_signal" else "complete"
    exported = list(index["arms"])
    state.update(status=status, ended_by=ended_by, finished=now(), exports=exported)
    run.write_state(state)
    commit()
    telemetry.finish(
        {
            "final_loss": state.get("final_loss"),
            "ended_by": ended_by,
            **{f"final_val/r{r}": v for r, v in (state.get("final_val") or {}).items()},
        }
    )
    return {
        "run": cfg.run_name,
        "status": status,
        "ended_by": ended_by,
        "completed_steps": state.get("completed_steps"),
        "engine": engine.name,
        "effective_precision": engine.effective_precision,
        "exports": exported,
        "final_val": state.get("final_val"),
    }
