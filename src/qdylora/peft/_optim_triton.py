"""CUDA-only 2-kernel Triton fused ``MaskedAdamW`` (FP64 norm reduction + in-place masked AdamW update).

A single flat tile map spans all 2D and 3D-stacked LoRA factors: flat element ``i`` of factor ``p`` belongs
to rank index ``(i // stride) % R``. Inactive components are never written, and gradient norm reduction runs
in FP64 with a single host readback per step.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from .checkpoint_io import require_finite_scalar

BLOCK = 2048


@triton.jit  # type: ignore[untyped-decorator]
def _norm(G, Sizes, Strides, Params, Offsets, Active, Norm, R, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    tile = tl.program_id(0)
    p = tl.load(Params + tile)
    i = tl.load(Offsets + tile) + tl.arange(0, BLOCK)
    size, stride = tl.load(Sizes + p), tl.load(Strides + p)
    rank = (i // stride) % R
    active = tl.load(Active + rank, i < size, other=0)
    addr = tl.load(G + p)
    g = tl.load(addr.to(tl.pointer_type(tl.float32)) + i, (i < size) & active & (addr != 0), other=0)
    g = g.to(tl.float64)
    tl.store(Norm + tile, tl.sum(g * g, 0))


@triton.jit  # type: ignore[untyped-decorator]
def _update(  # type: ignore[no-untyped-def]
    P,
    G,
    M,
    V,
    Sizes,
    Strides,
    Params,
    Offsets,
    Active,
    BC1,
    BC2,
    R,
    lr,
    clip,
    beta1: tl.constexpr,
    beta2: tl.constexpr,
    eps: tl.constexpr,
    decay: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    p = tl.load(Params + tile)
    i = tl.load(Offsets + tile) + tl.arange(0, BLOCK)
    size, stride = tl.load(Sizes + p), tl.load(Strides + p)
    rank = (i // stride) % R
    active = tl.load(Active + rank, i < size, other=0)
    gaddr = tl.load(G + p)
    mask = (i < size) & active & (gaddr != 0)
    pp = tl.load(P + p).to(tl.pointer_type(tl.float32)) + i
    mp = tl.load(M + p).to(tl.pointer_type(tl.float32)) + i
    vp = tl.load(V + p).to(tl.pointer_type(tl.float32)) + i
    g = tl.load(gaddr.to(tl.pointer_type(tl.float32)) + i, mask, other=0) * clip
    weight = tl.load(pp, mask, other=0)
    m = beta1 * tl.load(mp, mask, other=0) + (1 - beta1) * g
    v = beta2 * tl.load(vp, mask, other=0) + (1 - beta2) * g * g
    bc1 = tl.load(BC1 + rank, i < size, other=1)
    bc2 = tl.load(BC2 + rank, i < size, other=1)
    update = (m / bc1) / (tl.sqrt(v / bc2) + eps) + decay * weight
    tl.store(mp, m, mask)
    tl.store(vp, v, mask)
    tl.store(pp, weight - lr * update, mask)


class FusedMaskedAdamW:
    """Metadata-only Triton dispatcher over ``MaskedAdamW``'s parameter and moment buffers."""

    def __init__(self, params: list[tuple[torch.nn.Parameter, int]], m: list[Any], v: list[Any], max_rank: int) -> None:
        self.params = params
        self.device = params[0][0].device
        if any(not p.is_contiguous() or p.device != self.device or p.ndim != 2 for p, _ in params):
            raise ValueError("FusedMaskedAdamW requires contiguous 2D matrices on a single CUDA device")
        self.p = self._tensor([p.data_ptr() for p, _ in params])
        self.m = self._tensor([t.data_ptr() for t in m])
        self.v = self._tensor([t.data_ptr() for t in v])
        self.sizes = self._tensor([p.numel() for p, _ in params])
        self.strides = self._tensor([self._stride(p, axis, max_rank) for p, axis in params])
        self.max_rank = max_rank
        tiles, offsets = [], []
        for idx, (p, _) in enumerate(params):
            for offset in range(0, p.numel(), BLOCK):
                tiles.append(idx)
                offsets.append(offset)
        self.tiles, self.offsets = self._tensor(tiles), self._tensor(offsets)
        self.partial_norm = torch.empty(len(tiles), dtype=torch.float64, device=self.device)

    @staticmethod
    def _stride(p: torch.Tensor, axis: int, max_rank: int) -> int:
        return int(p.shape[1] if axis == 0 else p.shape[1] // max_rank)

    def _tensor(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device=self.device)

    def step(self, active: torch.Tensor, steps: torch.Tensor, lr: float, hyper: Any) -> float:
        grads = self._tensor([p.grad.data_ptr() if p.grad is not None else 0 for p, _ in self.params])
        active_gpu = active.to(self.device)
        grid = (self.tiles.numel(),)
        metadata = (self.sizes, self.strides, self.tiles, self.offsets, active_gpu)
        _norm[grid](grads, *metadata, self.partial_norm, self.max_rank, BLOCK, enable_fp_fusion=False)
        norm = float(self.partial_norm.sum().sqrt())
        require_finite_scalar(norm, "fused gradient norm before optimizer update")
        clip = hyper.max_grad_norm / (norm + 1e-6) if hyper.max_grad_norm > 0 and norm > hyper.max_grad_norm else 1.0
        steps[active] += 1
        t = steps.clamp(min=1)
        bc1 = (1 - hyper.beta1**t).float().to(self.device)
        bc2 = (1 - hyper.beta2**t).float().to(self.device)
        _update[grid](
            self.p,
            grads,
            self.m,
            self.v,
            *metadata,
            bc1,
            bc2,
            self.max_rank,
            lr,
            clip,
            hyper.beta1,
            hyper.beta2,
            hyper.eps,
            hyper.weight_decay,
            BLOCK,
            enable_fp_fusion=False,
        )
        return norm
