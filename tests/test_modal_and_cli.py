"""Tests for the standalone CLI (render, plan, train, merge) and Modal runner configuration helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modal_app.presets import resolve_model_spec
from modal_app.runtime import DEFAULT_TRAIN_GPUS, modal_gpu_arg, resolve_gpu_preferences, with_options_gpu
from qdylora.cli import main as cli_main
from qdylora.data.tiny import tiny_llama_model


def test_cli_render_plan_train_and_merge_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_dir = tiny_llama_model(tmp_path / "llama")
    raw_sft = tmp_path / "raw_sft.jsonl"
    with raw_sft.open("w", encoding="utf-8") as f:
        for i in range(12):
            row = {
                "id": f"ex-{i}",
                "messages": [
                    {"role": "user", "content": f"Question {i}?"},
                    {"role": "assistant", "content": f"Answer {i}."},
                ],
            }
            f.write(json.dumps(row) + "\n")

    rendered = tmp_path / "rendered.jsonl"
    assert cli_main(["render", "--source", str(raw_sft), "--out", str(rendered), "--model", str(base_dir)]) == 0
    render_out = json.loads(capsys.readouterr().out)
    assert render_out["counts"]["rendered"] == 12

    assert cli_main(["plan", "--data", str(rendered), "--model", str(base_dir), "--batch-size", "4"]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["steps"] > 0

    runs_dir = tmp_path / "runs"
    assert (
        cli_main(
            [
                "train",
                "--run",
                "cli-demo",
                "--data",
                str(rendered),
                "--model",
                str(base_dir),
                "--rank",
                "4",
                "--levels",
                "2,4",
                "--batch-size",
                "4",
                "--epochs",
                "1",
                "--out-root",
                str(runs_dir),
                "--device",
                "cpu",
                "--wandb",
                "off",
            ]
        )
        == 0
    )
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["status"] == "complete"
    assert "qdylora_r4_r2" in train_out["exports"]

    merged = tmp_path / "merged"
    adapter = runs_dir / "cli-demo" / "exports" / "qdylora_r4_r2"
    assert (
        cli_main(["merge", "--base", str(base_dir), "--adapter", str(adapter), "--out", str(merged), "--verify"]) == 0
    )
    merge_out = json.loads(capsys.readouterr().out)
    assert merge_out["verification"]["ok"] is True


def test_modal_presets_and_gpu_preferences() -> None:
    p_gemma = resolve_model_spec("gemma4-a4b")
    assert p_gemma.repo == "google/gemma-4-26B-A4B-it"
    assert p_gemma.supports_experts is True

    p_custom = resolve_model_spec("NousResearch/Arete-27B@108f0afb")
    assert p_custom.repo == "NousResearch/Arete-27B"
    assert p_custom.revision == "108f0afb"

    # Auto GPU + auto precision prioritizes B300 -> B200 -> H200 -> H100
    prefs = resolve_gpu_preferences("auto", precision="auto")
    assert prefs == list(DEFAULT_TRAIN_GPUS)
    assert modal_gpu_arg(prefs) == list(DEFAULT_TRAIN_GPUS)
    assert with_options_gpu(prefs) is None  # Modal Function.with_options requires str | None!
    assert with_options_gpu(["B300"]) == "B300"
    # Explicit NVFP4 restricts auto GPU to Blackwell B300/B200
    assert resolve_gpu_preferences("auto", precision="nvfp4") == ["B300", "B200"]
    # Allowlist filters cleanly
    assert resolve_gpu_preferences("auto", precision="auto", available_gpus="H200,H100") == ["H200", "H100"]

    with pytest.raises(ValueError, match="Blackwell"):
        resolve_gpu_preferences("H100", precision="nvfp4")


def test_custom_high_ranks_4_to_128_inferred_without_silent_truncation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from qdylora.data.tiny import write_synthetic_rendered
    from qdylora.tinker import TinkerDyLoRAConfig
    from qdylora.trainer import NestedConfig, run_nested

    base_dir = tiny_llama_model(tmp_path / "llama")
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=12, seed=5)

    # 1. Passing --levels 4,8,16,32,64,128 on CLI (without --rank) infers rank=128 and keeps exact 6 levels!
    assert cli_main(["plan", "--data", str(data), "--model", str(base_dir), "--levels", "4,8,16,32,64,128"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["config"]["rank"] == 128
    assert plan["config"]["schedule_levels"] == [4, 8, 16, 32, 64, 128]

    # 2. Passing --rank 128 alone generates full power-of-two ladder up to 128
    cfg_r128 = NestedConfig("r128-auto", data, base_dir, rank=128)
    assert cfg_r128.schedule_levels == (1, 2, 4, 8, 16, 32, 64, 128)

    # 3. Conflicting rank < max(levels) raises ValueError rather than silently dropping high ranks
    with pytest.raises(ValueError, match="exceed max_rank=16"):
        NestedConfig("bad", data, base_dir, rank=16, levels=(4, 8, 16, 32, 64, 128))

    # 4. Tinker config also infers max_rank=128 from levels=(4,8,16,32,64,128)
    tcfg = TinkerDyLoRAConfig(levels=(4, 8, 16, 32, 64, 128))
    assert tcfg.max_rank == 128
    assert tcfg.schedule_levels == (4, 8, 16, 32, 64, 128)

    # 5. End-to-end training & export of all 6 high-rank prefix adapters (4, 8, 16, 32, 64, 128)
    cfg = NestedConfig(
        "high-rank-run",
        data,
        base_dir,
        levels=(4, 8, 16, 32, 64, 128),
        batch_size=6,
        epochs=1,
        microbatch_tokens=128,
        save_every_steps=0,
    )
    res = run_nested(cfg, out_root=tmp_path / "runs", device="cpu", wandb_mode="off")
    assert res["exports"] == [f"qdylora_r128_r{r}" for r in (4, 8, 16, 32, 64, 128)]
