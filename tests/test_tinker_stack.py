"""Tests for ThinkingMachines Tinker protocol, client driver, and drop-in worker reference runtime."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from qdylora.data.rows import TrainRow
from qdylora.data.tiny import tiny_gemma4_model, tiny_llama_model
from qdylora.peft import ALL_PROJ, EXPERT_PROJ, MaskedAdamW, load_base_model, wrap_model
from qdylora.tinker import TinkerDyLoRAConfig, TinkerNestedDriver, TinkerWorkerRuntime, row_to_datum_dict


@pytest.mark.parametrize("with_experts", [False, True])
def test_tinker_worker_runtime_matches_peft_trajectory_bit_for_bit(tmp_path: Path, with_experts: bool) -> None:
    if with_experts:
        base_dir = tiny_gemma4_model(tmp_path / "moe", variant="moe")
        projs = ALL_PROJ + EXPERT_PROJ
    else:
        base_dir = tiny_llama_model(tmp_path / "llama")
        projs = ALL_PROJ

    # Build two identical PEFT models: one driven via TinkerWorkerRuntime, one directly via qdylora.peft
    m_tinker, _ = wrap_model(
        load_base_model(base_dir, device="cpu", dtype=torch.float32), rank=8, projections=projs, init_seed=77
    )
    m_direct, gate_direct = wrap_model(
        load_base_model(base_dir, device="cpu", dtype=torch.float32), rank=8, projections=projs, init_seed=77
    )

    tcfg = TinkerDyLoRAConfig(max_rank=8, levels=(1, 2, 4, 8), frozen_lower=False, seed=42)
    driver = TinkerNestedDriver(tcfg, total_steps=6, peak_lr=5e-3)
    worker = TinkerWorkerRuntime(m_tinker, tcfg, use_kernels=False)
    opt_direct = MaskedAdamW(gate_direct.parameters(), max_rank=8, hyper=tcfg.adam, use_kernels=False)

    g = torch.Generator().manual_seed(101)
    for step in range(6):
        plan = driver.step_plan(step)
        ids = torch.randint(3, 120, (2, 10), generator=g)
        tgts = torch.randint(3, 120, (2, 10), generator=g)
        wts = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 2)

        # 1. Tinker worker RPC simulation
        fb_res = worker.forward_backward(ids, tgts, wts, active_rank=plan.fb_ext.active_rank)
        opt_res = worker.optim_step(active_mask=plan.opt_ext.active_mask, lr=plan.opt_ext.learning_rate)

        # 2. Direct qdylora.peft step
        opt_direct.zero_grad()
        with gate_direct.at_rank(plan.active_rank):
            logits = m_direct(input_ids=ids, use_cache=False).logits.float()
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgts.reshape(-1), reduction="none"
            )
            loss = (nll * wts.reshape(-1)).sum() / wts.sum()
            loss.backward()
        direct_norm = opt_direct.step(plan.active_tensor(), plan.learning_rate)
        opt_direct.zero_grad()

        assert abs(fb_res["mean_nll"] - float(loss.detach())) < 1e-6
        assert abs(opt_res["grad_norm"] - direct_norm) < 1e-6

    assert worker.optim.steps.tolist() == opt_direct.steps.tolist()
    for r in (1, 2, 4, 8):
        t_pref = worker.save_sampler_prefix(prefix_rank=r)
        d_pref = gate_direct.prefix(r)
        assert set(t_pref) == set(d_pref)
        for k in t_pref:
            assert torch.allclose(t_pref[k], d_pref[k], atol=1e-7)


def test_datum_conversion() -> None:
    row = TrainRow(id="r1", tokens=[10, 20, 30, 40], weights=[0.0, 0.0, 1.0, 1.0])
    d = row_to_datum_dict(row)
    assert d["model_input"]["tokens"] == [10, 20, 30]
    assert d["loss_fn_inputs"]["target_tokens"] == [20, 30, 40]
    assert d["loss_fn_inputs"]["weights"] == [0.0, 1.0, 1.0]
