"""Drop-in server-side reference implementation of qDyLoRA for ThinkingMachines Tinker's LoRA worker runtime.

Demonstrates the exact worker state and ~120 lines of tensor/optimizer logic needed in Tinker's GPU worker
to execute ``forward_backward(..., active_rank=b)``, ``optim_step(..., active_mask=mask, lr=lr)``, and
``save_sampler_prefix(prefix_rank=r)`` across both 2D projections and 3D MoE expert stacks—with bit-exact
numerical equivalence to ``qdylora.peft``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..peft.gate import LoraModule, RankGate, prefix_tensors
from ..peft.optim import MaskedAdamW
from .protocol import TinkerDyLoRAConfig


class TinkerWorkerRuntime:
    """Reference stateful LoRA worker implementing Tinker's RPC contract with native qDyLoRA extensions."""

    def __init__(self, peft_model: nn.Module, cfg: TinkerDyLoRAConfig, *, use_kernels: bool = True) -> None:
        self.model = peft_model
        self.cfg = cfg
        self.gate = RankGate(peft_model, cfg.max_rank)
        self.optim = MaskedAdamW(self.gate.parameters(), cfg.max_rank, cfg.adam, use_kernels=use_kernels)

    @property
    def modules(self) -> list[LoraModule]:
        return self.gate.modules

    def forward_backward(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        active_rank: int | None = None,
    ) -> dict[str, Any]:
        """Execute one worker ``forward_backward`` pass at ``active_rank`` (default: full ``max_rank``)."""
        b = active_rank if active_rank is not None else self.cfg.max_rank
        self.optim.zero_grad()
        total_w = float(weights.sum().item())
        if total_w <= 0:
            raise ValueError("forward_backward requires positive total target weight")
        with self.gate.at_rank(b):
            logits = self.model(input_ids=input_ids, use_cache=False).logits.float()
            flat_logits = logits.reshape(-1, logits.shape[-1])
            nll = torch.nn.functional.cross_entropy(flat_logits, target_ids.reshape(-1), reduction="none")
            weighted = (nll * weights.reshape(-1).float()).sum()
            (weighted / total_w).backward()
        return {"mean_nll": float(weighted.detach().item()) / total_w, "target_tokens": total_w, "active_rank": b}

    def optim_step(self, *, active_mask: tuple[bool, ...] | None = None, lr: float) -> dict[str, Any]:
        """Execute one worker ``optim_step`` updating only ``active_mask`` components and their step clocks."""
        if active_mask is None:
            mask = torch.ones(self.cfg.max_rank, dtype=torch.bool)
        else:
            mask = torch.tensor(active_mask, dtype=torch.bool)
        grad_norm = self.optim.step(mask, lr)
        self.optim.zero_grad()
        return {"grad_norm": grad_norm, "component_steps": self.optim.steps.tolist()}

    def save_sampler_prefix(self, *, prefix_rank: int) -> dict[str, torch.Tensor]:
        """Export standalone rank-``prefix_rank`` LoRA tensors ready for Tinker's inference sampler."""
        return prefix_tensors(self.gate.modules, self.cfg.max_rank, prefix_rank)

    def save_state(self) -> dict[str, Any]:
        """Full resumable training checkpoint (unscaled fp32 factors + per-component AdamW moments/clocks)."""
        return {"adapter": self.gate.state_dict(), "optimizer": self.optim.state_dict()}

    def load_state(self, state: dict[str, Any]) -> None:
        self.gate.load_state_dict(state["adapter"])
        self.optim.load_state_dict(state["optimizer"])
