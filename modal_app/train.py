"""Unified Modal runner for qDyLoRA across Gemma 4, Qwen 3.5/3.8, Llama, and arbitrary HF models.

Quickstart examples (requires ``pip install "qdylora[modal]"`` or ``uv run --extra modal``):

    # 1. End-to-end GPU smoke test (tiny Qwen 3.5 + Gemma 4 incl. 3D MoE experts + Triton kernel check)
    modal run modal_app/train.py --action smoke --gpu L4

    # 2. Download base weights into the persistent Modal HF cache volume
    modal run modal_app/train.py --action fetch --model gemma4-a4b
    modal run modal_app/train.py --action fetch --model qwen3.8-27b

    # 3. Render a local chat JSONL file through the model's native chat template onto the Modal workspace volume
    modal run modal_app/train.py --action render --model gemma4-a4b --local-source sft.jsonl --data train.jsonl

    # 4. Launch qDyLoRA on whichever GPU is available first (B300 -> B200 -> H200 -> H100), auto-selecting
    #    NVFP4 on Blackwell (B300/B200) or FP8 on Hopper (H200/H100), and exporting ranks 1, 2, 4, 8, 16!
    modal run modal_app/train.py --action train --model gemma4-a4b --experts --data train.jsonl --run my-gemma-run
    modal run modal_app/train.py --action train --model qwen3.8-27b --data train.jsonl --run my-qwen-run --gpu B300
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

from modal_app.images import build_image
from modal_app.presets import PRESETS, cached_snapshot_dir, resolve_model_spec
from modal_app.runtime import (
    DEFAULT_TRAIN_GPUS,
    BackgroundCommit,
    detect_allocated_gpu,
    modal_gpu_arg,
    resolve_gpu_preferences,
    save_kernel_caches,
    usd_per_second,
    use_kernel_caches,
    with_options_gpu,
)

HF_CACHE_PATH = "/root/.cache/huggingface"
WORKSPACE_PATH = "/workspace"
HF_VOLUME_NAME = os.environ.get("QDYLORA_HF_VOLUME", "qdylora-hf-cache")
WORKSPACE_VOLUME_NAME = os.environ.get("QDYLORA_WORKSPACE_VOLUME", "qdylora-workspace")


def _cli_flag(flag: str, default: str = "") -> str:
    if not modal.is_local():
        return default
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def _static_gpu_spec(default_gpu: str = "auto") -> str | list[str]:
    """Build the ``@app.function(gpu=...)`` spec (where Modal natively accepts ranked ``list[str]``)."""
    if not modal.is_local():
        return list(DEFAULT_TRAIN_GPUS)
    gpu_flag = _cli_flag("--gpu", default_gpu)
    prec_flag = _cli_flag("--precision", "auto")
    allow_flag = _cli_flag("--available-gpus", os.environ.get("QDYLORA_AVAILABLE_GPUS", ""))
    try:
        prefs = resolve_gpu_preferences(gpu_flag, precision=prec_flag, available_gpus=allow_flag)
        return modal_gpu_arg(prefs)
    except ValueError:
        return list(DEFAULT_TRAIN_GPUS)


app = modal.App("qdylora")
hf_volume = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)
workspace = modal.Volume.from_name(WORKSPACE_VOLUME_NAME, create_if_missing=True)
image = build_image()
VOLUMES: dict[str | os.PathLike[str], modal.Volume] = {HF_CACHE_PATH: hf_volume, WORKSPACE_PATH: workspace}
STATIC_GPU = _static_gpu_spec("auto")
SMOKE_STATIC_GPU = _static_gpu_spec("L4")


def _env_secrets() -> list[modal.Secret]:
    env_Forward = {
        k: os.environ[k] for k in ("HF_TOKEN", "WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT") if os.environ.get(k)
    }
    return [modal.Secret.from_dict(env_Forward)] if env_Forward else []


def _cost_receipt(
    out_dir: Path, stage: str, gpu: str, started: float, cpu: int, memory_gib: int, **extra: Any
) -> dict[str, Any]:
    elapsed = time.time() - started
    row = {
        "provider": "modal",
        "stage": stage,
        "gpu": gpu,
        "cpu": cpu,
        "memory_gib": memory_gib,
        "started_at": started,
        "elapsed_seconds": elapsed,
        "estimated_usd": elapsed * usd_per_second(gpu, cpu, memory_gib),
        **extra,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"cost-{stage}-{int(started)}.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


@app.function(image=image, cpu=8, memory=16384, timeout=3 * 3600, volumes={HF_CACHE_PATH: hf_volume})
def fetch_remote(model_spec: str) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    started = time.time()
    preset = resolve_model_spec(model_spec)
    path = Path(
        snapshot_download(
            preset.repo,
            revision=preset.revision,
            cache_dir=f"{HF_CACHE_PATH}/hub",
            max_workers=8,
        )
    )
    files = {p.name: p.stat().st_size for p in sorted(path.iterdir()) if p.is_file()}
    hf_volume.commit()
    return {
        "model": preset.key,
        "repo": preset.repo,
        "path": str(path),
        "gib": sum(files.values()) / 2**30,
        "seconds": time.time() - started,
    }


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def render_remote(
    model_spec: str,
    raw_gz: bytes,
    expected_sha: str,
    data_name: str,
    max_tokens: int,
    thinking: bool,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from qdylora.data.render import render_jsonl

    hf_volume.reload()
    workspace.reload()
    raw = gzip.decompress(raw_gz)
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Uploaded source JSONL SHA-256 mismatch")
    preset = resolve_model_spec(model_spec)
    snap = cached_snapshot_dir(preset, HF_CACHE_PATH)
    tok = AutoTokenizer.from_pretrained(str(snap))
    tmp_src = Path("/tmp/source_sft.jsonl")
    tmp_src.write_bytes(raw)
    out_path = Path(WORKSPACE_PATH) / "datasets" / data_name
    manifest = render_jsonl(tmp_src, out_path, tok, max_tokens=max_tokens, thinking=thinking)
    workspace.commit()
    return {"dataset": str(out_path), **manifest}


@app.function(gpu=SMOKE_STATIC_GPU, image=image, cpu=4, memory=32768, timeout=1800, volumes={WORKSPACE_PATH: workspace})
def smoke_remote() -> dict[str, Any]:
    started = time.time()
    caches = use_kernel_caches("smoke")
    import torch

    from qdylora.data.tiny import GEMMA_VARIANTS, tiny_gemma4_model, tiny_qwen35_model, write_synthetic_rendered
    from qdylora.fused.check import engine_check, kernel_check
    from qdylora.peft.targets import ALL_PROJ, EXPERT_PROJ
    from qdylora.trainer import NestedConfig, run_nested

    gpu_name = detect_allocated_gpu(
        torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30
    )
    root = Path("/tmp/qdylora-smoke")
    shutil.rmtree(root, ignore_errors=True)
    data = write_synthetic_rendered(root / "data" / "syn.jsonl", n=64, seed=4)
    out: dict[str, Any] = {"device": torch.cuda.get_device_name(0), "gpu": gpu_name, "kernels": kernel_check("cuda")}

    qwen_dir = tiny_qwen35_model(root / "qwen35")
    out["qwen35"] = engine_check(
        qwen_dir, data, device="cuda", dtype=torch.bfloat16, rank=4, tokens=256, longest=64, b_scale=0.2
    )
    qwen_cfg = NestedConfig(
        "smoke-qwen35-r128",
        data,
        qwen_dir,
        levels=(4, 8, 16, 32, 64, 128),
        batch_size=16,
        epochs=1,
        microbatch_tokens=256,
        save_every_steps=0,
    )
    out["qwen35"]["train_r128"] = run_nested(qwen_cfg, out_root=root / "runs", device="cuda", wandb_mode="off")

    for label, variant, exp in [(v, v, False) for v in GEMMA_VARIANTS] + [("moe-experts", "moe", True)]:
        gdir = tiny_gemma4_model(root / label, variant)
        projs = ALL_PROJ + EXPERT_PROJ if exp else ALL_PROJ
        out[label] = engine_check(
            gdir,
            data,
            device="cuda",
            dtype=torch.bfloat16,
            rank=4,
            tokens=256,
            longest=64,
            b_scale=0.2,
            projections=projs,
        )
        gcfg = NestedConfig(
            f"smoke-{label}",
            data,
            gdir,
            rank=4,
            batch_size=16,
            epochs=1,
            microbatch_tokens=256,
            experts=exp,
            save_every_steps=0,
        )
        out[label]["train"] = run_nested(gcfg, out_root=root / "runs", device="cuda", wandb_mode="off")

    save_kernel_caches(*caches)
    receipt = _cost_receipt(Path(WORKSPACE_PATH) / "smoke", "smoke", gpu_name, started, 4, 32)
    workspace.commit()
    out["estimated_usd"] = receipt["estimated_usd"]
    out["smoke_ok"] = bool(out["kernels"]["worst"] < 5e-2)
    return out


@app.function(gpu=STATIC_GPU, image=image, cpu=4, memory=65536, timeout=3 * 3600, volumes=VOLUMES)
def check_remote(model_spec: str, data_name: str, rank: int, tokens: int, exact: bool, experts: bool) -> dict[str, Any]:
    started = time.time()
    hf_volume.reload()
    workspace.reload()
    import torch

    gpu_name = detect_allocated_gpu(
        torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30
    )
    caches = use_kernel_caches(gpu_name)
    from qdylora.fused.check import engine_check, kernel_check
    from qdylora.peft.targets import ALL_PROJ, EXPERT_PROJ

    preset = resolve_model_spec(model_spec)
    snap = cached_snapshot_dir(preset, HF_CACHE_PATH)
    data_path = Path(WORKSPACE_PATH) / "datasets" / data_name
    projs = ALL_PROJ + EXPERT_PROJ if experts else ALL_PROJ
    res = {
        "model": preset.key,
        "gpu": torch.cuda.get_device_name(0),
        "kernels": kernel_check("cuda"),
        "engine": engine_check(
            snap,
            data_path,
            device="cuda",
            dtype=torch.bfloat16,
            rank=rank,
            tokens=tokens,
            longest=tokens,
            exact=exact,
            projections=projs,
        ),
    }
    out_dir = Path(WORKSPACE_PATH) / "checks" / preset.key / f"{gpu_name}-{int(started)}"
    _cost_receipt(out_dir, "check", gpu_name, started, 4, 64, model=preset.key)
    save_kernel_caches(*caches)
    workspace.commit()
    return res


@app.function(gpu=STATIC_GPU, image=image, cpu=4, memory=65536, timeout=3 * 3600, volumes=VOLUMES)
def ladder_remote(
    model_spec: str,
    cfg_dict: dict[str, Any],
    budgets: list[int],
    precisions: list[str],
    steps: int,
    cpu: int,
    memory_gib: int,
) -> dict[str, Any]:
    started = time.time()
    hf_volume.reload()
    workspace.reload()
    import torch

    gpu_name = detect_allocated_gpu(
        torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30
    )
    caches = use_kernel_caches(gpu_name)
    from qdylora.fused.measure import ladder
    from qdylora.trainer import NestedConfig

    preset = resolve_model_spec(model_spec)
    snap = cached_snapshot_dir(preset, HF_CACHE_PATH)
    cfg = NestedConfig(
        **{
            **cfg_dict,
            "base_dir": snap,
            "data": Path(WORKSPACE_PATH) / "datasets" / str(cfg_dict["data"]),
        }
    )
    res = ladder(cfg, device="cuda", budgets=budgets or [preset.microbatch_tokens], precisions=precisions, steps=steps)
    rate = usd_per_second(gpu_name, cpu, memory_gib)
    for rung in res["rungs"]:
        if "tokens_per_s" in rung:
            rung["usd_per_million_tokens"] = rate / rung["tokens_per_s"] * 1e6
    out_dir = Path(WORKSPACE_PATH) / "ladder" / preset.key / f"{gpu_name}-{int(started)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ladder.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    _cost_receipt(out_dir, "ladder", gpu_name, started, cpu, memory_gib, model=preset.key)
    save_kernel_caches(*caches)
    workspace.commit()
    return res


@app.function(gpu=STATIC_GPU, image=image, cpu=8, memory=98304, timeout=24 * 3600, volumes=VOLUMES)
def train_remote(
    model_spec: str,
    cfg_dict: dict[str, Any],
    resume: bool,
    max_hours: float,
    wandb_mode: str,
    cpu: int,
    memory_gib: int,
) -> dict[str, Any]:
    started = time.time()
    hf_volume.reload()
    workspace.reload()
    import torch

    gpu_name = detect_allocated_gpu(
        torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30
    )
    caches = use_kernel_caches(gpu_name)
    from qdylora.peft.optim import AdamHyper
    from qdylora.trainer import NestedConfig, RunDir, run_nested

    preset = resolve_model_spec(model_spec)
    snap = cached_snapshot_dir(preset, HF_CACHE_PATH)
    c = dict(cfg_dict)
    if "adam" in c and isinstance(c["adam"], dict):
        c["adam"] = AdamHyper(**c["adam"])
    for k in ("levels", "level_weights", "projections", "layers", "canary_ranks", "val_levels", "export_levels"):
        if c.get(k) is not None:
            c[k] = tuple(c[k])
    c["base_dir"] = snap
    c["data"] = Path(WORKSPACE_PATH) / "datasets" / str(c["data"])
    c["microbatch_tokens"] = c.get("microbatch_tokens") or preset.microbatch_tokens
    cfg = NestedConfig(**c)

    runs_root = Path(WORKSPACE_PATH) / "runs" / preset.key
    run = RunDir(runs_root / cfg.run_name)
    if run.state.exists() and not resume:
        raise FileExistsError(f"{run.dir} already exists; pass --resume or pick a new --run")

    commits = BackgroundCommit(workspace)

    def refresh() -> None:
        commits.wait()
        save_kernel_caches(*caches)
        workspace.commit()
        workspace.reload()

    try:
        res = run_nested(
            cfg,
            out_root=runs_root,
            device="cuda",
            wandb_mode=wandb_mode,
            wandb_group=f"qdylora-{preset.key}",
            max_seconds=max_hours * 3600,
            on_save=commits.request,
            before_signals=refresh,
        )
        commits.wait()
        receipt = _cost_receipt(
            run.dir, "train", gpu_name, started, cpu, memory_gib, model=preset.key, run=cfg.run_name
        )
        res["allocated_gpu"] = gpu_name
        res["estimated_usd"] = receipt["estimated_usd"]
        res["elapsed_seconds"] = receipt["elapsed_seconds"]
        return res
    finally:
        save_kernel_caches(*caches)
        workspace.commit()


def _parse_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


@app.local_entrypoint()
def main(
    action: str = "smoke",
    model: str = "gemma4-e4b",
    run: str = "",
    data: str = "train.jsonl",
    local_source: str = "",
    gpu: str = "auto",
    available_gpus: str = "",
    precision: str = "auto",
    engine: str = "auto",
    rank: int = 0,
    levels: str = "",
    lr: float = 2e-4,
    epochs: int = 2,
    batch_size: int = 48,
    microbatch_tokens: int = 0,
    schedule: str = "wsd",
    check_every_fraction: float = 0.25,
    experts: bool = False,
    thinking: bool = False,
    max_tokens: int = 16384,
    budgets: str = "",
    precisions: str = "bf16,fp8,nvfp4",
    steps: int = 3,
    exact: bool = False,
    resume: bool = False,
    wandb: str = "auto",
    max_hours: float = 23.0,
    cpu: int = 8,
    memory_gib: int = 96,
    config: str = "",
) -> None:
    secrets = _env_secrets()
    if action == "fetch":
        res = fetch_remote.with_options(secrets=secrets).remote(model)
        print(json.dumps(res, indent=2, default=str))
        return
    if action == "render":
        if not local_source:
            raise SystemExit("--action render requires --local-source <local_chat.jsonl>")
        raw = Path(local_source).read_bytes()
        res = render_remote.with_options(secrets=secrets).remote(
            model, gzip.compress(raw, compresslevel=6), hashlib.sha256(raw).hexdigest(), data, max_tokens, thinking
        )
        print(json.dumps(res, indent=2, default=str))
        return

    allow = available_gpus or os.environ.get("QDYLORA_AVAILABLE_GPUS", "")
    gpu_prefs = resolve_gpu_preferences(
        gpu if action != "smoke" or gpu != "auto" else "L4", precision=precision, available_gpus=allow
    )
    dyn_gpu = with_options_gpu(gpu_prefs)

    if action == "smoke":
        fn_smoke = smoke_remote.with_options(gpu=dyn_gpu) if dyn_gpu is not None else smoke_remote
        res = fn_smoke.remote()
        print(json.dumps(res, indent=2, default=str))
        return

    preset = resolve_model_spec(model)
    parsed_levels = _parse_ints(levels) if levels.strip() else None
    resolved_rank = rank or (max(parsed_levels) if parsed_levels else 16)
    cfg_dict: dict[str, Any] = {
        "run_name": run or f"{preset.key}-qdylora",
        "data": data,
        "rank": resolved_rank,
        "levels": parsed_levels,
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "microbatch_tokens": microbatch_tokens or preset.microbatch_tokens,
        "schedule": schedule,
        "check_every_fraction": check_every_fraction or None,
        "engine": engine,
        "base_precision": precision,
        "experts": experts,
    }
    if config:
        cfg_dict.update(json.loads(config))

    sized: dict[str, Any] = {"cpu": cpu, "memory": memory_gib * 1024, "secrets": secrets}
    if dyn_gpu is not None:
        sized["gpu"] = dyn_gpu
    if action == "check":
        res = check_remote.with_options(**sized).remote(model, data, rank, microbatch_tokens or 2048, exact, experts)
    elif action == "ladder":
        res = ladder_remote.with_options(**sized).remote(
            model,
            cfg_dict,
            _parse_ints(budgets),
            [p.strip() for p in precisions.split(",") if p.strip()],
            steps,
            cpu,
            memory_gib,
        )
    elif action == "train":
        if not run:
            raise SystemExit("--action train requires --run <name> (presets: " + ", ".join(PRESETS) + ")")
        print(json.dumps({"model": preset.repo, "gpu_preferences": gpu_prefs, "precision": precision}), flush=True)
        while True:
            res = train_remote.with_options(**sized).remote(model, cfg_dict, resume, max_hours, wandb, cpu, memory_gib)
            if res.get("status") != "paused":
                break
            print(json.dumps({"paused": res}), flush=True)
            resume = True
    else:
        raise SystemExit(f"Unknown --action {action!r}; choose from smoke, fetch, render, check, ladder, train")
    print(json.dumps(res, indent=2, default=str))
