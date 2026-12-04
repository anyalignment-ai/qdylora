"""Masked AdamW for nested-rank LoRA: inactive rank components keep exact weights, moments, and step clocks.

Standard ``torch.optim.AdamW`` updates every parameter element on every step: even when a rank component has zero
gradient, momentum carries earlier updates forward, decoupled weight decay shrinks the weights, and the global
step counter advances bias correction. ``MaskedAdamW`` updates **only** the ``active`` slice of the rank axis:

* ``m``, ``v``, and the weights of inactive components ``~active`` are completely untouched;
* each rank component ``r in [0, R)`` maintains its own integer step clock ``steps[r]`` for bias correction
  ``1 - beta1 ** steps[r]`` and ``1 - beta2 ** steps[r]``;
* gradient norm clipping is computed over ``active`` components in FP64 with a single device readback;
* handles both 2D ``nn.Linear`` LoRA factors (``(R, in)`` / ``(out, R)``) and 3D stacked MoE expert factors
  (``(E*R, in)`` expert-major / ``(out, R*E)`` rank-major) via ``rank_stride``;
* automatically dispatches to a fused 2-kernel Triton implementation (``_optim_triton.py``) on CUDA when available.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .checkpoint_io import require_finite_scalar


def rank_stride(p: torch.Tensor, axis: int, max_rank: int) -> int:
    """Stride of the rank index along ``axis``: ``1`` on ``A`` (expert-major) and ``E`` on ``B`` (rank-major)."""
    n = int(p.shape[axis])
    if n < max_rank or n % max_rank:
        raise ValueError(f"factor shape {tuple(p.shape)} on axis {axis} is not a multiple of max_rank={max_rank}")
    return 1 if axis == 0 else n // max_rank


def _rank_view(t: torch.Tensor, axis: int, max_rank: int) -> torch.Tensor:
    """View ``t`` with the ``max_rank`` axis separated out so ``active`` indexes it directly."""
    if t.shape[axis] == max_rank:
        return t
    e = t.shape[axis] // max_rank
    return t.view(e, max_rank, t.shape[1]) if axis == 0 else t.view(t.shape[0], max_rank, e)


@dataclass(frozen=True)
class AdamHyper:
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class MaskedAdamW:
    """Rank-masked AdamW with FP32 master moments, per-rank step clocks, and optional Triton CUDA fusion."""

    def __init__(
        self,
        params: list[tuple[torch.nn.Parameter, int]],
        max_rank: int,
        hyper: AdamHyper = AdamHyper(),
        *,
        use_kernels: bool = True,
    ) -> None:
        if not params:
            raise ValueError("MaskedAdamW received no parameters")
        for p, axis in params:
            if p.dtype != torch.float32:
                raise ValueError(f"LoRA parameters must be fp32, got {p.dtype}")
            if axis not in (0, 1):
                raise ValueError(f"rank axis must be 0 or 1, got {axis}")
            rank_stride(p, axis, max_rank)
        self.params = list(params)
        self.max_rank = max_rank
        self.hyper = hyper
        self.steps = torch.zeros(max_rank, dtype=torch.long)
        self.m = [torch.zeros_like(p, memory_format=torch.preserve_format) for p, _ in self.params]
        self.v = [torch.zeros_like(p, memory_format=torch.preserve_format) for p, _ in self.params]
        self._fused: Any = None
        if use_kernels and self.params[0][0].is_cuda:
            try:
                from ._optim_triton import FusedMaskedAdamW

                self._fused = FusedMaskedAdamW(self.params, self.m, self.v, max_rank)
            except ImportError:
                self._fused = None

    def zero_grad(self) -> None:
        for p, _ in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, active: torch.Tensor, lr: float) -> float:
        """Apply one AdamW update to ``active`` rank components (bool mask of shape ``(R,)``). Returns grad norm."""
        if active.dtype != torch.bool or active.shape != (self.max_rank,):
            raise ValueError(f"active mask must be bool ({self.max_rank},), got {active.dtype} {tuple(active.shape)}")
        if not bool(active.any()):
            return 0.0
        if self._fused is not None:
            return float(self._fused.step(active, self.steps, lr, self.hyper))
        h = self.hyper
        device = self.params[0][0].device
        act = active.to(device)
        sq = torch.zeros((), dtype=torch.float64, device=device)
        for p, axis in self.params:
            if p.grad is not None:
                gv = _rank_view(p.grad.detach(), axis, self.max_rank)
                g = gv[:, act] if gv.ndim == 3 or axis == 1 else gv[act]
                sq = sq + g.double().pow(2).sum()
        norm = float(sq.sqrt())
        require_finite_scalar(norm, "gradient norm before optimizer update")
        clip = h.max_grad_norm / (norm + 1e-6) if h.max_grad_norm > 0 and norm > h.max_grad_norm else 1.0
        self.steps[active] += 1
        t = self.steps[active].double()
        bc1 = (1.0 - h.beta1**t).float().to(device)
        bc2 = (1.0 - h.beta2**t).float().to(device)
        for (p, axis), m, v in zip(self.params, self.m, self.v, strict=True):
            if p.grad is None:
                continue
            pv = _rank_view(p, axis, self.max_rank)
            gv = _rank_view(p.grad, axis, self.max_rank)
            mv = _rank_view(m, axis, self.max_rank)
            vv = _rank_view(v, axis, self.max_rank)
            c1 = bc1[None, :, None] if pv.ndim == 3 else (bc1[:, None] if axis == 0 else bc1[None, :])
            c2 = bc2[None, :, None] if pv.ndim == 3 else (bc2[:, None] if axis == 0 else bc2[None, :])
            sl: Any = (slice(None), act) if pv.ndim == 3 or axis == 1 else act
            g = gv[sl].float() * clip
            m_new = h.beta1 * mv[sl] + (1.0 - h.beta1) * g
            v_new = h.beta2 * vv[sl] + (1.0 - h.beta2) * g.square()
            mv[sl] = m_new
            vv[sl] = v_new
            upd = (m_new / c1) / ((v_new / c2).sqrt() + h.eps)
            if h.weight_decay:
                upd = upd + h.weight_decay * pv[sl]
            pv[sl] = pv[sl] - lr * upd
        return norm

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_rank": self.max_rank,
            "hyper": self.hyper.as_dict(),
            "steps": self.steps.clone(),
            "m": [t.cpu().clone() for t in self.m],
            "v": [t.cpu().clone() for t in self.v],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["max_rank"] != self.max_rank or len(state["m"]) != len(self.m):
            raise ValueError("optimizer state shape does not match parameters")
        self.steps.copy_(state["steps"])
        for dst, src in zip(self.m, state["m"], strict=True):
            dst.copy_(src.to(dst.device))
        for dst, src in zip(self.v, state["v"], strict=True):
            dst.copy_(src.to(dst.device))
