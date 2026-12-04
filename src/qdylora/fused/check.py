"""Numerical parity verification: fused engine vs. HF autograd, Triton kernels vs. PyTorch references, NVFP4/FP8."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from ..data.rows import TrainRow, collate, inner_model, load_rendered, nll_sum
from ..peft.gate import RankGate, load_base_model, wrap_model
from ..peft.optim import AdamHyper, MaskedAdamW
from ..peft.targets import ALL_PROJ
from . import ops
from .data import Layout, fused_collate
from .experts import gmm, gouter
from .quant import hardware_supports
from .registry import FusedOptions, get_fused_model_cls


def _gap(gate: RankGate, ref: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, float]:
    num = den = dot = mine = 0.0
    for m, (a, b) in zip(gate.modules, ref, strict=True):
        for g, r in ((m.a.grad, a), (m.b.grad, b)):
            assert g is not None
            g64, r64 = g.double(), r.double()
            num += float((g64 - r64).pow(2).sum())
            den += float(r64.pow(2).sum())
            mine += float(g64.pow(2).sum())
            dot += float((g64 * r64).sum())
    return {"relative": (num / den) ** 0.5, "cosine": dot / (den * mine) ** 0.5, "norm_ratio": (mine / den) ** 0.5}


def _grads(gate: RankGate) -> list[tuple[torch.Tensor, torch.Tensor]]:
    out = []
    for m in gate.modules:
        assert m.a.grad is not None and m.b.grad is not None
        out.append((m.a.grad.detach().clone(), m.b.grad.detach().clone()))
    return out


def _pick(rows: list[TrainRow], tokens: int, longest: int) -> list[TrainRow]:
    ordered = sorted((r for r in rows if r.model_input_len <= longest), key=lambda r: -r.model_input_len)
    out: list[TrainRow] = []
    for r in ordered[:: max(1, len(ordered) // 64)]:
        if sum(x.model_input_len for x in out) + r.model_input_len <= tokens:
            out.append(r)
    return out or ordered[-1:]


def _free(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def _loaded(
    base_dir: Path, device: str, dtype: torch.dtype, rank: int, b_scale: float, projections: Sequence[str] = ALL_PROJ
) -> tuple[Any, RankGate]:
    model, gate = wrap_model(
        load_base_model(base_dir, device=device, dtype=dtype), rank=rank, projections=projections, init_seed=0
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in gate.modules:
            m.b.copy_((torch.randn(m.b.shape, generator=g) * b_scale).to(m.b.device))
    return model.eval(), gate


def _hf_pass(model: Any, gate: RankGate, batches: list[list[TrainRow]], weight: float, device: str) -> float:
    lm = inner_model(model)
    half = next(lm.parameters()).dtype == torch.bfloat16
    for p, _ in gate.parameters():
        p.grad = None
    gate.set(gate.max_rank)
    total = 0.0
    for rows in batches:
        ctx: Any
        if half and device.startswith("cuda"):
            ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            ctx = torch.autocast(device.split(":")[0], enabled=False)
        with ctx:
            part = nll_sum(model, collate(rows, device), 2048)
            (part / weight).backward()
        total += float(part.detach())
        del part
    return total / weight


def engine_check(
    base_dir: Path,
    data: Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    rank: int = 16,
    tokens: int = 2048,
    longest: int = 2048,
    b_scale: float = 2e-3,
    exact: bool = False,
    projections: Sequence[str] = ALL_PROJ,
) -> dict[str, Any]:
    """Compare ``FusedModelBase`` forward/backward gradients against HF autograd across layouts and precisions."""
    rows, _ = load_rendered(data, 1 << 20)
    mb = _pick(rows, tokens, longest)
    weight = float(sum(r.target_weight for r in mb))
    half = dtype == torch.bfloat16
    out: dict[str, Any] = {
        "dtype": str(dtype).removeprefix("torch."),
        "rows": len(mb),
        "tokens": sum(r.model_input_len for r in mb),
        "longest_row": max(r.model_input_len for r in mb),
    }
    truth = None
    if exact and half:
        model, gate = _loaded(base_dir, device, torch.float32, rank, b_scale, projections)
        out["exact_nll"] = _hf_pass(model, gate, [[r] for r in mb], weight, device)
        truth = [(a.cpu(), b.cpu()) for a, b in _grads(gate)]
        del model, gate
        _free(device)
    t0 = time.time()
    model, gate = _loaded(base_dir, device, dtype, rank, b_scale, projections)
    out |= {"load_seconds": time.time() - t0, "lora_modules": len(gate.modules)}
    out["expert_stacks"] = sum(m.experts > 1 for m in gate.modules)
    if truth is not None:
        truth = [(a.to(device), b.to(device)) for a, b in truth]
    out["hf_nll"] = _hf_pass(model, gate, [[r] for r in mb], weight, device)
    ref = _grads(gate)
    for p, _ in gate.parameters():
        p.grad = None
    _free(device)
    cls = get_fused_model_cls(inner_model(model))
    if cls is None:
        raise ValueError(f"Model {base_dir} has no registered FusedModelBase implementation")
    fused = cls(model, gate)

    def run(eng: Any, layout: str, grid: int) -> dict[str, Any]:
        eng.set_rank(rank, train=True)
        loss = float(eng.accumulate(fused_collate(mb, device, layout, grid), weight)) / weight
        eng.flush()
        res: dict[str, Any] = {
            "nll": loss,
            "nll_rel": abs(loss - out["hf_nll"]) / out["hf_nll"],
            "vs_hf": _gap(gate, ref),
        }
        if truth is not None:
            res["vs_exact"] = _gap(gate, truth)
        return res

    out["fused"] = {"padded": run(fused, "padded", 16), "packed": run(fused, "packed", 32)}
    kernels = _grads(gate)
    if half and device.startswith("cuda"):
        ops.KERNELS = False
        try:
            out["reference_ops"] = run(fused, "packed", 32)
        finally:
            ops.KERNELS = True
        out["kernels_vs_reference_ops"] = _gap(gate, kernels)
        for precision in ("fp8", "nvfp4"):
            del fused
            _free(device)
            hw = hardware_supports(precision, device)
            fused = cls(model, gate, FusedOptions(precision=precision, keep_base=True, emulate=not hw))
            out[precision] = {"hardware_gemm": hw, **run(fused, "packed", 32), "vs_bf16_kernels": _gap(gate, kernels)}
    return out


def optimizer_check(device: str, rank: int = 16, experts: int = 6) -> float:
    g = torch.Generator().manual_seed(3)
    shapes = [((rank, 64), 0), ((48, rank), 1), ((experts * rank, 64), 0), ((48, rank * experts), 1)]

    def factors() -> list[tuple[torch.nn.Parameter, int]]:
        g.manual_seed(3)
        return [(torch.nn.Parameter(torch.randn(s, generator=g).to(device)), axis) for s, axis in shapes]

    fast_p, slow_p = factors(), factors()
    opts = [
        MaskedAdamW(p, rank, AdamHyper(max_grad_norm=1.0), use_kernels=k) for p, k in ((fast_p, True), (slow_p, False))
    ]
    for lo, hi in ((0, 1), (2, 5), (0, rank)):
        active = (torch.arange(rank) >= lo) & (torch.arange(rank) < hi)
        grads = [torch.randn(s, generator=g).to(device) for s, _ in shapes]
        for params, opt in zip((fast_p, slow_p), opts, strict=True):
            for (p, _), grad in zip(params, grads, strict=True):
                p.grad = grad.clone()
            opt.step(active, 1e-2)
    return max(float((a - b).abs().max() / b.abs().max()) for (a, _), (b, _) in zip(fast_p, slow_p, strict=True))


def kernel_check(device: str, rows: int = 384, width: int = 5376, vocab: int = 262144) -> dict[str, Any]:
    """Verify Triton CUDA kernels against exact PyTorch references across gates, softcap CE, GQA-512, MoE, and AdamW."""
    g = torch.Generator().manual_seed(0)

    def rand(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * scale).to(device=device, dtype=torch.bfloat16)

    def both(fn: Any) -> tuple[Any, Any]:
        fast_out = fn()
        ops.KERNELS = False
        try:
            return fast_out, fn()
        finally:
            ops.KERNELS = True

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).norm() / b.float().norm())

    out: dict[str, Any] = {}
    gu, gh = rand(rows, 2 * width, scale=2.0), rand(rows, width)
    for name, gelu in (("silu", False), ("gelu", True)):
        h, h0 = both(lambda gelu=gelu: ops.swiglu_fwd(gu[:, :width], gu[:, width:], gelu))

        def back(gelu: bool = gelu) -> torch.Tensor:
            c = gu.clone()
            ops.swiglu_bwd_(gh, c[:, :width], c[:, width:], gelu)
            return c

        d, d0 = both(back)
        out[f"gate_{name}"] = {"forward": rel(h, h0), "backward": rel(d, d0)}
    small = min(rows, 96)
    logits, t = rand(small, vocab, scale=12.0), torch.randint(0, vocab, (small,), generator=g).to(device)
    w = torch.rand(small, generator=g).to(device)
    for cap in (0.0, 30.0):

        def ce(cap: float = cap) -> tuple[torch.Tensor, torch.Tensor]:
            work = logits.clone()
            return ops.ce_rows(work, t, w, 1.0 / 37.0, True, cap), work

        (loss, grad), (loss0, grad0) = both(ce)
        out[f"ce_cap{cap:g}"] = {"loss": rel(loss, loss0), "gradient": rel(grad, grad0)}
    shapes: dict[str, tuple[Any, ...]] = {
        "sliding_short": (8, 2, 256, 512, (448, 448, 448)),
        "sliding_window": (8, 2, 256, 512, (1408, 1000, 517)),
        "full_512": (8, 2, 512, 0, (704, 333)),
        "full_512_one_key_head": (16, 1, 512, 0, (832, 832)),
    }

    def attention(h: int, kv: int, d: int, window: int, lens: tuple[int, ...]) -> dict[str, float]:
        b, n, total = len(lens), max(lens), sum(lens)
        starts = torch.tensor([sum(lens[:i]) for i in range(b)])
        slot = torch.arange(n)[None, :]
        tok = torch.where(slot < torch.tensor(lens)[:, None], starts[:, None] + slot, starts[:, None]).reshape(-1)
        live = (slot < torch.tensor(lens)[:, None]).reshape(-1)
        lay = Layout(b, n, tok.to(device), torch.tensor(lens, dtype=torch.int32, device=device), live.to(device))
        y = rand(total, (h + 2 * kv) * d)
        wq = (torch.rand(d, generator=g) + 0.5).to(device)
        wk = (torch.rand(d, generator=g) + 0.5).to(device)
        one = torch.ones(d, device=device)
        pos = torch.arange(n).float()[:, None] / (10000.0 ** (torch.arange(0, d, 2).float() / d))[None, :]
        cs = tuple(
            x_t.to(device=device, dtype=torch.bfloat16).contiguous()
            for x_t in (torch.cat((pos, pos), 1).cos(), torch.cat((pos, pos), 1).sin())
        )
        gc_t = rand(total, h * d)

        def run() -> Any:
            q, rq = ops.heads_fwd(y, 0, h, d, wq * 0.2, cs, 1e-6, lay)
            k, rk = ops.heads_fwd(y, h * d, kv, d, wk * 0.2, cs, 1e-6, lay)
            v, rv = ops.heads_fwd(y, (h + kv) * d, kv, d, one, None, 1e-6, lay)
            c, saved = ops.attn_fwd(q, k, v, window, lay, total)
            dq, dk, dv = ops.attn_bwd(q, k, v, c, saved, gc_t, window, lay)
            gy = torch.zeros_like(y)
            ops.heads_bwd(dq, y, 0, wq * 0.2, rq, cs, lay, gy)
            ops.heads_bwd(dk, y, h * d, wk * 0.2, rk, cs, lay, gy)
            ops.heads_bwd(dv, y, (h + kv) * d, one, rv, None, lay, gy)
            keep = live.to(device)[None, None, :, None].reshape(b, 1, n, 1)
            return q * keep, c, dq * keep, dk * keep, dv * keep, gy

        fast_, slow = both(run)
        return dict(zip(("heads", "forward", "dq", "dk", "dv", "dy"), map(rel, fast_, slow), strict=True))

    for name, shape in shapes.items():
        out[f"attention_{name}"] = attention(*shape)
    experts, hidden, mid = 128, 2816, 704
    counts = torch.randint(1, 13, (experts,), generator=g) * 8
    counts[torch.randperm(experts, generator=g)[:9]] = 0
    offs = torch.cumsum(counts, 0).to(device=device, dtype=torch.int32)
    n = int(counts.sum())
    x, gy, w_exp = rand(n, hidden), rand(n, 2 * mid), rand(experts, 2 * mid, hidden, scale=0.02)
    res = {
        "forward": rel(*both(lambda: gmm(x, w_exp, offs))),
        "backward": rel(*both(lambda: gmm(gy, w_exp, offs, True))),
    }
    for r in (8, 16):
        a, b_t, xa = rand(experts, r, hidden, scale=0.05), rand(experts, 2 * mid, r, scale=0.05), rand(n, r)
        res[f"lora_code_r{r}"] = rel(*both(lambda a=a: gmm(x, a, offs)))
        res[f"lora_out_r{r}"] = rel(*both(lambda b_t=b_t, xa=xa: gmm(xa, b_t, offs)))
        res[f"lora_back_r{r}"] = rel(*both(lambda b_t=b_t: gmm(gy, b_t, offs, True)))
        res[f"lora_grad_a_r{r}"] = rel(*both(lambda xa=xa: gouter(xa, x, offs)))
        res[f"lora_grad_b_r{r}"] = rel(*both(lambda xa=xa: gouter(gy, xa, offs)))
    out["experts"] = res
    # Quantizer + hardware scaled_mm parity on 128-aligned shapes (exercises FP8 on Hopper+ and NVFP4 on Blackwell)
    from . import quant_kernels as QK
    from .quant import qmm, quantize_ref

    qa_in, qb_in = rand(256, 512), rand(384, 512)
    q_res: dict[str, float] = {}
    for fmt in ("fp8", "nvfp4"):
        qa_fast = QK.quantize(qa_in, fmt)
        qa_ref = quantize_ref(qa_in, fmt, qa_fast.gscale)
        qb_fast = QK.quantize(qb_in, fmt)
        q_res[f"{fmt}_data_mismatch"] = float((qa_fast.data != qa_ref.data).float().mean())
        q_res[f"{fmt}_scale_mismatch"] = float((qa_fast.scale != qa_ref.scale).float().mean())
        if hardware_supports(fmt, device):
            y_hw, alpha_hw = qmm(qa_fast, qb_fast, hardware=True, dtype=torch.bfloat16)
            y_ref, _ = qmm(qa_fast, qb_fast, hardware=False, dtype=torch.bfloat16)
            q_res[f"{fmt}_hw_vs_dequant"] = rel(y_hw * alpha_hw, y_ref)
    out["quant"] = q_res
    out["optimizer"] = {"stacked_factors": optimizer_check(device)}
    out["worst"] = max(v for d in out.values() for v in d.values())
    return out
