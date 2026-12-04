"""Tests for NVFP4 & FP8 reference quantizers, swizzled scale layout, QuantSites, and auto-precision."""

from __future__ import annotations

import torch

from qdylora.fused.linear import QuantSites
from qdylora.fused.quant import (
    FP8,
    NVFP4,
    dequantize,
    e4m3_decode,
    e4m3_encode,
    qmm,
    quantize_fp8,
    quantize_nvfp4,
    resolve_precision,
)


def test_e4m3_roundtrip_and_saturation() -> None:
    vals = torch.tensor([-600.0, -448.0, -12.5, -0.00390625, 0.0, 0.001953125, 1.5, 448.0, 999.0])
    codes = e4m3_encode(vals)
    dec = e4m3_decode(codes)
    assert float(dec[0]) == -448.0
    assert float(dec[-1]) == 448.0
    assert float(dec[4]) == 0.0
    assert torch.allclose(dec[2:7], vals[2:7], rtol=0.1, atol=1e-4)


def test_fp8_and_nvfp4_reference_qmm_accuracy() -> None:
    g = torch.Generator().manual_seed(42)
    a = torch.randn(37, 128, generator=g, dtype=torch.bfloat16)
    b = torch.randn(53, 128, generator=g, dtype=torch.bfloat16)
    exact = (a.float() @ b.float().t()).float()

    qa_8, qb_8 = quantize_fp8(a), quantize_fp8(b)
    assert qa_8.fmt == FP8
    y8, alpha8 = qmm(qa_8, qb_8, hardware=False, dtype=torch.bfloat16)
    assert alpha8 == 1.0
    rel8 = float((y8.float() - exact).norm() / exact.norm())
    assert rel8 < 0.06

    qa_4, qb_4 = quantize_nvfp4(a), quantize_nvfp4(b)
    assert qa_4.fmt == NVFP4
    deq_a = dequantize(qa_4)
    assert deq_a.shape == a.shape
    y4, alpha4 = qmm(qa_4, qb_4, hardware=False, dtype=torch.bfloat16)
    assert alpha4 == 1.0
    rel4 = float((y4.float() - exact).norm() / exact.norm())
    assert rel4 < 0.16


def test_quant_sites_amax_tracking_and_replay() -> None:
    sites = QuantSites(headroom=8.0, device="cpu")
    s0 = sites.add()
    x1 = torch.ones(8, 64, dtype=torch.bfloat16) * 2.0
    q1 = sites.quantize(s0, x1, NVFP4)
    assert q1.gscale is not None
    sites.sync()
    assert sites.g[s0] is not None
    saved_last = sites.last[s0]

    # During recompute replay, larger activations must NOT mutate the recorded observation buffer
    with sites.replay():
        _ = sites.quantize(s0, x1 * 10.0, NVFP4)
    sites.sync()
    assert sites.last[s0] == saved_last


def test_resolve_precision_cpu() -> None:
    assert resolve_precision("auto", "cpu") == "bf16"
    assert resolve_precision("bf16", "cpu") == "bf16"
    assert resolve_precision("nvfp4", "cpu") == "nvfp4"
