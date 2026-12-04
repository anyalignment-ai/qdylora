"""End-to-end trainer tests: pause/resume determinism, WSD cooldown signals, warmstart, and lossless merge."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from qdylora.data.tiny import tiny_gemma4_model, tiny_llama_model, write_synthetic_rendered
from qdylora.peft import load_base_model, merge_adapter, verify_merged
from qdylora.trainer import NestedConfig, run_nested


def test_trainer_pause_resume_and_merge_roundtrip(tmp_path: Path) -> None:
    base_dir = tiny_llama_model(tmp_path / "llama")
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=24, seed=10)

    # 1. Uninterrupted reference run
    cfg_full = NestedConfig(
        "full-run",
        data,
        base_dir,
        rank=4,
        levels=(1, 2, 4),
        batch_size=6,
        epochs=2,
        microbatch_tokens=128,
        schedule="wsd",
        check_every_fraction=0.5,
        val_check_rows=2,
        val_final_rows=0,
        save_every_steps=2,
    )
    res_full = run_nested(cfg_full, out_root=tmp_path / "runs", device="cpu", wandb_mode="off")
    assert res_full["status"] == "complete"
    assert res_full["exports"] == ["qdylora_r4_r1", "qdylora_r4_r2", "qdylora_r4_r4"]

    # 2. Paused and resumed run must produce identical final losses!
    cfg_res = NestedConfig(
        "resumed-run",
        data,
        base_dir,
        rank=4,
        levels=(1, 2, 4),
        batch_size=6,
        epochs=2,
        microbatch_tokens=128,
        schedule="wsd",
        check_every_fraction=0.5,
        val_check_rows=2,
        val_final_rows=0,
        save_every_steps=2,
    )
    paused = run_nested(cfg_res, out_root=tmp_path / "runs", device="cpu", wandb_mode="off", stop_after_steps=3)
    assert paused["status"] == "paused"
    resumed = run_nested(cfg_res, out_root=tmp_path / "runs", device="cpu", wandb_mode="off")
    assert resumed["status"] == "complete"

    loss_a = [json.loads(x)["nll"] for x in (tmp_path / "runs" / "full-run" / "loss.jsonl").read_text().splitlines()]
    loss_b = [json.loads(x)["nll"] for x in (tmp_path / "runs" / "resumed-run" / "loss.jsonl").read_text().splitlines()]
    assert len(loss_a) == len(loss_b)
    for a, b in zip(loss_a, loss_b, strict=True):
        assert abs(a - b) < 1e-6

    # 3. Warm-start from exported full-rank adapter
    r4_export = tmp_path / "runs" / "full-run" / "exports" / "qdylora_r4_r4"
    cfg_warm = NestedConfig(
        "warm-run",
        data,
        base_dir,
        rank=4,
        levels=(1, 2, 4),
        batch_size=12,
        epochs=1,
        microbatch_tokens=128,
        warmstart_adapter_dir=r4_export,
    )
    warm_res = run_nested(cfg_warm, out_root=tmp_path / "runs", device="cpu", wandb_mode="off")
    assert warm_res["status"] == "complete"

    # 4. Merge r=2 adapter onto base and verify logits match PeftModel!
    from peft import PeftModel

    r2_export = tmp_path / "runs" / "full-run" / "exports" / "qdylora_r4_r2"
    merged_dir = tmp_path / "merged_r2"
    merge_adapter(base_dir, r2_export, merged_dir)
    assert verify_merged(merged_dir)["ok"]

    ids = torch.tensor([[1, 12, 34, 56, 78]])
    peft_live = PeftModel.from_pretrained(
        load_base_model(base_dir, device="cpu", dtype=torch.float32), str(r2_export)
    ).eval()
    merged_live = load_base_model(merged_dir, device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        diff = float((peft_live(input_ids=ids).logits - merged_live(input_ids=ids).logits).abs().max())
    assert diff < 1e-5


def test_moe_experts_merge_and_stop_signal(tmp_path: Path) -> None:
    base_dir = tiny_gemma4_model(tmp_path / "gemma_moe", variant="moe")
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=24, seed=21)
    run_dir = tmp_path / "runs" / "moe-stop"
    run_dir.mkdir(parents=True)
    (run_dir / "STOP").write_text("")

    cfg = NestedConfig(
        "moe-stop",
        data,
        base_dir,
        rank=4,
        levels=(2, 4),
        experts=True,
        batch_size=6,
        epochs=2,
        microbatch_tokens=128,
        check_every_fraction=0.5,
        val_check_rows=2,
    )
    res = run_nested(cfg, out_root=tmp_path / "runs", device="cpu", wandb_mode="off")
    assert res["status"] == "stopped"
    assert res["completed_steps"] < 8  # stopped early at first check!

    # Merge 3D MoE expert adapter and verify forward match
    from peft import PeftModel

    r2_dir = run_dir / "exports" / "qdylora_r4_r2"
    merged_dir = tmp_path / "merged_moe_r2"
    merge_adapter(base_dir, r2_dir, merged_dir)
    assert verify_merged(merged_dir)["ok"]

    ids = torch.tensor([[2, 11, 22, 33, 44]])
    peft_m = PeftModel.from_pretrained(load_base_model(base_dir, device="cpu", dtype=torch.float32), str(r2_dir)).eval()
    merged_m = load_base_model(merged_dir, device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        diff = float((peft_m(input_ids=ids).logits - merged_m(input_ids=ids).logits).abs().max())
    assert diff < 2e-5
