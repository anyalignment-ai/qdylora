"""Tests for the PR-ready ``qdylora.peft`` core (2D Linear + 3D MoE RankGate, MaskedAdamW, PEFT export)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from peft import PeftModel

from qdylora.data.tiny import tiny_gemma4_model, tiny_llama_model
from qdylora.peft import (
    ALL_PROJ,
    EXPERT_PROJ,
    AdamHyper,
    MaskedAdamW,
    RankSampler,
    export_prefixes,
    load_base_model,
    wrap_model,
)


def test_rank_sampler_determinism_and_blocks() -> None:
    s1 = RankSampler((1, 2, 4, 8, 16), weights=(1.0, 1.0, 2.0, 2.0, 4.0), seed=123)
    s2 = RankSampler((1, 2, 4, 8, 16), weights=(1.0, 1.0, 2.0, 2.0, 4.0), seed=123)
    draws = [s1.sample(step) for step in range(30)]
    assert draws == [s2.sample(step) for step in range(30)]
    assert set(draws) <= {1, 2, 4, 8, 16}
    assert s1.block(1) == (0, 1)
    assert s1.block(4) == (2, 4)
    assert s1.block(16) == (8, 16)


def test_masked_adamw_isolates_inactive_components_2d_and_3d() -> None:
    rank, experts = 8, 4
    g = torch.Generator().manual_seed(7)
    # 2D A/B + 3D stacked MoE A (expert-major) / B (rank-major)
    p_a2 = torch.nn.Parameter(torch.randn(rank, 16, generator=g))
    p_b2 = torch.nn.Parameter(torch.randn(12, rank, generator=g))
    p_a3 = torch.nn.Parameter(torch.randn(experts * rank, 16, generator=g))
    p_b3 = torch.nn.Parameter(torch.randn(12, rank * experts, generator=g))
    params = [(p_a2, 0), (p_b2, 1), (p_a3, 0), (p_b3, 1)]
    snap = [p.detach().clone() for p, _ in params]

    opt = MaskedAdamW(params, max_rank=rank, hyper=AdamHyper(weight_decay=0.1, max_grad_norm=0.5), use_kernels=False)
    # Step 1: update only components [0, 2) even though full tensors have non-zero gradients + weight decay!
    for p, _ in params:
        p.grad = torch.randn(p.shape, generator=g)
    active = torch.tensor([True, True, False, False, False, False, False, False])
    norm = opt.step(active, lr=1e-2)
    assert norm > 0.0
    assert opt.steps.tolist() == [1, 1, 0, 0, 0, 0, 0, 0]

    # Inactive components [2, 8) must be bit-identical to initial snapshot, with zero moments!
    assert torch.equal(p_a2[2:], snap[0][2:])
    assert torch.equal(p_b2[:, 2:], snap[1][:, 2:])
    assert torch.equal(p_a3.view(experts, rank, 16)[:, 2:], snap[2].view(experts, rank, 16)[:, 2:])
    assert torch.equal(p_b3.view(12, rank, experts)[:, 2:], snap[3].view(12, rank, experts)[:, 2:])
    assert float(opt.m[0][2:].abs().max()) == 0.0
    assert float(opt.v[3].view(12, rank, experts)[:, 2:].abs().max()) == 0.0

    # Checkpoint roundtrip preserves clocks and moments
    sd = opt.state_dict()
    opt2 = MaskedAdamW(params, max_rank=rank, hyper=AdamHyper(weight_decay=0.1, max_grad_norm=0.5), use_kernels=False)
    opt2.load_state_dict(sd)
    assert torch.equal(opt2.steps, opt.steps)


@pytest.mark.parametrize("with_experts", [False, True])
def test_prefix_export_matches_gated_forward_exactly(tmp_path: Path, with_experts: bool) -> None:
    if with_experts:
        base_dir = tiny_gemma4_model(tmp_path / "base_moe", variant="moe")
        projs = ALL_PROJ + EXPERT_PROJ
    else:
        base_dir = tiny_llama_model(tmp_path / "base_llama")
        projs = ALL_PROJ

    # Use non-unit scaling (alpha=24, rank=8 -> scaling=3.0) to prove constant alpha/R folding works!
    base = load_base_model(base_dir, device="cpu", dtype=torch.float32)
    peft_model, gate = wrap_model(base, rank=8, alpha=24.0, projections=projs, init_seed=11)
    peft_model.eval()
    rng = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for m in gate.modules:
            m.b.copy_(torch.randn(m.b.shape, generator=rng) * 0.05)

    ids = torch.tensor([[2, 15, 29, 44, 61, 88, 103, 120]])
    gated_logits: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for r in (1, 2, 4, 8):
            with gate.at_rank(r):
                gated_logits[r] = peft_model(input_ids=ids, use_cache=False).logits.clone()

    # Inactive components must receive exact zero gradient when gated to b=2
    peft_model.zero_grad()
    with gate.at_rank(2):
        loss = peft_model(input_ids=ids, use_cache=False).logits.sum()
        loss.backward()
    for m in gate.modules:
        assert m.a.grad is not None and m.b.grad is not None
        if m.experts == 1:
            assert float(m.a.grad[2:].abs().max()) == 0.0
            assert float(m.b.grad[:, 2:].abs().max()) == 0.0
        else:
            assert float(m.a.grad.view(m.experts, 8, -1)[:, 2:].abs().max()) == 0.0
            assert float(m.b.grad.view(-1, 8, m.experts)[:, 2:].abs().max()) == 0.0

    # Export standalone PEFT adapters and load each into a fresh PeftModel.from_pretrained!
    export_dir = tmp_path / "exports"
    export_prefixes(gate, export_dir, (1, 2, 4, 8), arm_prefix="test")
    for r in (1, 2, 4, 8):
        fresh_base = load_base_model(base_dir, device="cpu", dtype=torch.float32)
        loaded = PeftModel.from_pretrained(fresh_base, str(export_dir / f"test_r{r}")).eval()
        with torch.no_grad():
            standalone = loaded(input_ids=ids, use_cache=False).logits
        max_diff = float((standalone - gated_logits[r]).abs().max())
        assert max_diff < 2e-5, f"rank {r} mismatch: {max_diff}"
