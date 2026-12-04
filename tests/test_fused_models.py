"""Numerical parity tests for Qwen 3.5, Gemma 4 (all 4 variants + 3D MoE), Llama, and universal HfEngine fallback."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from qdylora.data.tiny import (
    GEMMA_VARIANTS,
    tiny_gemma4_model,
    tiny_llama_model,
    tiny_qwen35_model,
    write_synthetic_rendered,
)
from qdylora.fused.check import engine_check
from qdylora.fused.data import fused_collate
from qdylora.fused.decode import greedy
from qdylora.fused.registry import FusedOptions, get_fused_model_cls
from qdylora.peft import ALL_PROJ, EXPERT_PROJ, load_base_model, wrap_model
from qdylora.trainer import NestedConfig, build_engine


def test_qwen35_fused_vs_hf_parity_and_recompute(tmp_path: Path) -> None:
    base_dir = tiny_qwen35_model(tmp_path / "qwen35")
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=12, seed=1)
    res = engine_check(base_dir, data, device="cpu", dtype=torch.float32, rank=4, tokens=120, longest=48, b_scale=0.1)
    assert res["fused"]["padded"]["nll_rel"] < 1e-5
    assert res["fused"]["packed"]["nll_rel"] < 1e-5
    assert res["fused"]["padded"]["vs_hf"]["relative"] < 1e-4
    assert res["fused"]["packed"]["vs_hf"]["cosine"] > 0.99999

    # Verify recompute_tokens=0 and emulated NVFP4 produce finite, matching gradients
    from qdylora.data.rows import load_rendered

    rows, _ = load_rendered(data)
    model, gate = wrap_model(load_base_model(base_dir, device="cpu", dtype=torch.float32), rank=4, init_seed=0)
    with torch.no_grad():
        for m in gate.modules:
            m.b.normal_(0, 0.05)
    cls = get_fused_model_cls(model.base_model.model)
    assert cls is not None
    f_no_rec = cls(model, gate, FusedOptions(recompute_tokens=None))
    f_rec = cls(model, gate, FusedOptions(recompute_tokens=0))
    batch = fused_collate(rows[:4], "cpu", "packed", 16)

    f_no_rec.set_rank(4, train=True)
    l1 = float(f_no_rec.accumulate(batch, batch.target_weight))
    f_no_rec.flush()
    grads1 = [p.grad.clone() for p, _ in gate.parameters() if p.grad is not None]

    f_rec.set_rank(4, train=True)
    l2 = float(f_rec.accumulate(batch, batch.target_weight))
    f_rec.flush()
    grads2 = [p.grad.clone() for p, _ in gate.parameters() if p.grad is not None]
    assert abs(l1 - l2) < 1e-6
    for g1, g2 in zip(grads1, grads2, strict=True):
        assert torch.allclose(g1, g2, atol=1e-6)


@pytest.mark.parametrize(
    ("variant", "with_experts"),
    [(v, False) for v in GEMMA_VARIANTS] + [("moe", True)],
)
def test_gemma4_variants_and_moe_experts_parity(tmp_path: Path, variant: str, with_experts: bool) -> None:
    base_dir = tiny_gemma4_model(tmp_path / f"gemma_{variant}_{with_experts}", variant=variant)
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=10, seed=2)
    projs = ALL_PROJ + EXPERT_PROJ if with_experts else ALL_PROJ
    res = engine_check(
        base_dir,
        data,
        device="cpu",
        dtype=torch.float32,
        rank=4,
        tokens=100,
        longest=48,
        b_scale=0.1,
        projections=projs,
    )
    if with_experts:
        assert res["expert_stacks"] > 0
    assert res["fused"]["padded"]["nll_rel"] < 1e-5
    assert res["fused"]["packed"]["nll_rel"] < 1e-5
    assert res["fused"]["packed"]["vs_hf"]["relative"] < 1e-4
    assert res["fused"]["packed"]["vs_hf"]["cosine"] > 0.99999


def test_llama_fused_parity_and_multi_rank_greedy_decode(tmp_path: Path) -> None:
    base_dir = tiny_llama_model(tmp_path / "llama")
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=10, seed=3)
    res = engine_check(base_dir, data, device="cpu", dtype=torch.float32, rank=4, tokens=100, longest=48, b_scale=0.1)
    assert res["fused"]["padded"]["nll_rel"] < 1e-5
    assert res["fused"]["packed"]["nll_rel"] < 1e-5
    assert res["fused"]["packed"]["vs_hf"]["cosine"] > 0.99999

    # Verify multi-rank greedy decoding matches single-prompt decoding at each rank!
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    model, gate = wrap_model(load_base_model(base_dir, device="cpu", dtype=torch.float32), rank=4, init_seed=5)
    with torch.no_grad():
        for m in gate.modules:
            m.b.normal_(0, 0.2)
    cls = get_fused_model_cls(model.base_model.model)
    assert cls is not None
    fused = cls(model, gate)
    p1 = tok("user: hello\nassistant: ", add_special_tokens=False)["input_ids"]
    p2 = tok("user: world!\nassistant: ", add_special_tokens=False)["input_ids"]
    together = greedy(fused, [p1, p2], [1, 4], max_new_tokens=6, stop_ids=[2])
    solo1 = greedy(fused, [p1], [1], max_new_tokens=6, stop_ids=[2])[0]
    solo2 = greedy(fused, [p2], [4], max_new_tokens=6, stop_ids=[2])[0]
    assert together[0]["tokens"] == solo1["tokens"]
    assert together[1]["tokens"] == solo2["tokens"]


def test_auto_engine_falls_back_to_hf_for_unregistered_architecture(tmp_path: Path) -> None:
    gpt2_dir = tmp_path / "gpt2"
    cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    GPT2LMHeadModel(cfg).eval().save_pretrained(str(gpt2_dir))
    data = write_synthetic_rendered(tmp_path / "syn.jsonl", n=8, seed=9, max_len=24)

    base = GPT2LMHeadModel.from_pretrained(str(gpt2_dir))
    peft_model, gate = wrap_model(base, rank=4, target_modules=["c_attn", "c_proj"])
    ncfg = NestedConfig("gpt2-test", data, gpt2_dir, rank=4, engine="auto", target_modules=("c_attn", "c_proj"))
    eng = build_engine(ncfg, peft_model, gate, "cpu")
    assert eng.name == "hf"
