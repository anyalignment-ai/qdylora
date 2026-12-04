"""Command-line interface for standalone qDyLoRA rendering, planning, training, verification, and merging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .data.render import render_jsonl
from .fused.check import engine_check, kernel_check
from .fused.measure import ladder
from .peft.merge import merge_adapter, verify_merged
from .peft.optim import AdamHyper
from .trainer.config import NestedConfig, plan_only
from .trainer.loop import run_nested


def _ints(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _build_nested_config(args: argparse.Namespace) -> NestedConfig:
    overrides: dict[str, Any] = json.loads(args.config) if getattr(args, "config", "") else {}
    if "adam" in overrides and isinstance(overrides["adam"], dict):
        overrides["adam"] = AdamHyper(**overrides["adam"])
    for tup_key in ("levels", "level_weights", "projections", "layers", "canary_ranks", "val_levels", "export_levels"):
        if tup_key in overrides and overrides[tup_key] is not None:
            overrides[tup_key] = tuple(overrides[tup_key])
    base_kwargs: dict[str, Any] = {
        "run_name": args.run,
        "data": Path(args.data),
        "base_dir": Path(args.model),
        "rank": args.rank,
        "levels": _ints(args.levels) if args.levels else None,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "microbatch_tokens": args.microbatch_tokens,
        "schedule": args.schedule,
        "engine": args.engine,
        "base_precision": args.precision,
        "layout": args.layout,
        "length_grid": args.length_grid,
        "experts": args.experts,
    }
    base_kwargs.update(overrides)
    return NestedConfig(**base_kwargs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qdylora", description="Hardware-adaptive NVFP4/FP8/BF16 nested-rank LoRA")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="Render chat JSONL through a Hugging Face tokenizer into SFT token/weight rows")
    r.add_argument("--source", type=Path, required=True, help="Input JSONL (messages or prompt/response)")
    r.add_argument("--out", type=Path, required=True, help="Output rendered JSONL path")
    r.add_argument("--model", required=True, help="HF repo ID or local snapshot directory for AutoTokenizer")
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--thinking", action="store_true", help="Enable model's native thinking template mode")
    r.add_argument("--system", default=None, help="Optional default system prompt when absent from input rows")

    def add_common_train_flags(sp: argparse.ArgumentParser, *, default_run: str = "") -> None:
        sp.add_argument("--run", default=default_run, required=not bool(default_run), help="Run identifier")
        sp.add_argument("--data", required=True, help="Rendered JSONL path")
        sp.add_argument("--model", required=True, help="Base model directory or HF snapshot path")
        sp.add_argument("--rank", type=int, default=0, help="Max LoRA rank R (default: max(--levels) or 16)")
        sp.add_argument("--levels", default="", help="Comma-separated prefix ranks, e.g. '4,8,16,32,64,128'")
        sp.add_argument("--lr", type=float, default=2e-4)
        sp.add_argument("--epochs", type=int, default=2)
        sp.add_argument("--batch-size", type=int, default=48)
        sp.add_argument("--microbatch-tokens", type=int, default=8192)
        sp.add_argument("--schedule", default="wsd", choices=("cosine", "wsd", "constant"))
        sp.add_argument("--engine", default="auto", choices=("auto", "fused", "hf"))
        sp.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp8", "nvfp4"))
        sp.add_argument("--layout", default="packed", choices=("padded", "packed"))
        sp.add_argument("--length-grid", type=int, default=128)
        sp.add_argument("--experts", action="store_true", help="Also adapt 3D MoE expert stacks (e.g. Gemma 4 26B-A4B)")
        sp.add_argument("--config", default="", help="Optional JSON overrides for any NestedConfig field")

    pl = sub.add_parser("plan", help="Compute deterministic train/val split, steps, and token schedule")
    add_common_train_flags(pl, default_run="plan-preview")

    tr = sub.add_parser("train", help="Run or resume nested-rank qDyLoRA training and export prefix PEFT adapters")
    add_common_train_flags(tr)
    tr.add_argument("--out-root", type=Path, default=Path("runs"), help="Root directory for run state and exports")
    tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    tr.add_argument("--wandb", default="auto", choices=("off", "auto", "required"))

    ck = sub.add_parser("check", help="Run numerical parity check (FusedEngine vs HF autograd + Triton kernels)")
    ck.add_argument("--model", type=Path, required=True)
    ck.add_argument("--data", type=Path, required=True)
    ck.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ck.add_argument("--dtype", default="bf16" if torch.cuda.is_available() else "fp32", choices=("bf16", "fp32"))
    ck.add_argument("--rank", type=int, default=16)
    ck.add_argument("--tokens", type=int, default=2048)
    ck.add_argument("--exact", action="store_true")
    ck.add_argument("--kernels-only", action="store_true")

    ld = sub.add_parser("ladder", help="Benchmark throughput and VRAM across precisions and microbatch token budgets")
    add_common_train_flags(ld, default_run="ladder")
    ld.add_argument("--budgets", default="4096,8192,16384")
    ld.add_argument("--precisions", default="bf16,fp8,nvfp4")
    ld.add_argument("--steps", type=int, default=3)
    ld.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    mg = sub.add_parser("merge", help="Merge an exported prefix PEFT adapter into a standalone HF checkpoint")
    mg.add_argument("--base", type=Path, required=True)
    mg.add_argument("--adapter", type=Path, required=True)
    mg.add_argument("--out", type=Path, required=True)
    mg.add_argument("--scale", type=float, default=1.0)
    mg.add_argument("--verify", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "render":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
        res = render_jsonl(
            args.source,
            args.out,
            tok,
            max_tokens=args.max_tokens,
            thinking=bool(args.thinking),
            default_system=args.system,
        )
    elif args.command == "plan":
        res = plan_only(_build_nested_config(args))
    elif args.command == "train":
        cfg = _build_nested_config(args)
        res = run_nested(cfg, out_root=args.out_root, device=args.device, wandb_mode=args.wandb)
    elif args.command == "check":
        if args.kernels_only:
            res = kernel_check(args.device)
        else:
            dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
            res = engine_check(
                args.model,
                args.data,
                device=args.device,
                dtype=dt,
                rank=args.rank,
                tokens=args.tokens,
                exact=args.exact,
            )
    elif args.command == "ladder":
        cfg = _build_nested_config(args)
        res = ladder(
            cfg,
            device=args.device,
            budgets=list(_ints(args.budgets)),
            precisions=[x.strip() for x in args.precisions.split(",") if x.strip()],
            steps=args.steps,
        )
    elif args.command == "merge":
        res = merge_adapter(args.base, args.adapter, args.out, scale=args.scale)
        if args.verify:
            res["verification"] = verify_merged(args.out)
    else:
        raise SystemExit(f"Unknown command {args.command}")
    print(json.dumps(res, indent=2, default=str))
    return 0
