"""Grouped 3D MoE expert forward/backward (`grouped_mm`) with per-expert rank-truncated LoRA."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..peft.gate import LoraModule
from . import ops
from .base import check_bias_free

STACKS = ("gate_up_proj", "down_proj")
ALIGN = 8


def unwrapped(experts: Any) -> Any:
    while hasattr(experts, "parameter_name"):
        experts = experts.base_layer
    return experts


def gmm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    if ops.fast(x) and hasattr(F, "grouped_mm"):
        return F.grouped_mm(x, w if transpose else w.transpose(-2, -1), offs=offs)
    out = x.new_empty(x.shape[0], w.shape[2] if transpose else w.shape[1])
    lo = 0
    for e, hi in enumerate(offs.tolist()):
        if hi > lo:
            out[lo:hi] = x[lo:hi] @ (w[e] if transpose else w[e].t())
        lo = hi
    return out


def gouter(g: torch.Tensor, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if ops.fast(x) and hasattr(F, "grouped_mm"):
        return F.grouped_mm(g.t().contiguous(), x, offs=offs)
    out = x.new_zeros(offs.shape[0], g.shape[1], x.shape[1])
    lo = 0
    for e, hi in enumerate(offs.tolist()):
        if hi > lo:
            out[e] = g[lo:hi].t() @ x[lo:hi]
        lo = hi
    return out


class ExpertGroup:
    """Routed 3D MoE expert branch with 16-byte aligned ``grouped_mm`` buckets and per-expert LoRA."""

    def __init__(self, layer: Any, loras: dict[str, LoraModule], name: str, model: Any) -> None:
        self.model = model
        router, experts = layer.router, unwrapped(layer.experts)
        self.w = tuple(getattr(experts, s).detach() for s in STACKS)
        self.experts, self.mid = int(self.w[0].shape[0]), int(self.w[1].shape[2])
        self.dtype, self.device = self.w[0].dtype, self.w[0].device
        self.router_w = check_bias_free(router.proj).weight.detach()
        self.router_scale, self.router_root = router.scale.detach(), float(router.scalar_root_size)
        self.expert_scale, self.top_k = router.per_expert_scale.detach(), int(router.config.top_k_experts)
        self.w_pre = layer.pre_feedforward_layernorm_2.weight.detach().float().contiguous()
        self.w_post = layer.post_feedforward_layernorm_2.weight.detach().float().contiguous()
        found = {m.param: m for m in (loras.get(name), loras.get(f"{name}.base_layer")) if m is not None}
        self.lora = [(i, found[s]) for i, s in enumerate(STACKS) if s in found]
        self.b = self.width = 0
        self.index: torch.Tensor | None = None
        self.fac: list[tuple[torch.Tensor, torch.Tensor] | None] = [None, None]
        self.acc: list[tuple[torch.Tensor, torch.Tensor] | None] = [None, None]

    def refresh(self, b: int, *, train: bool) -> None:
        self.b, self.fac, self.acc = b, [None, None], [None, None]
        self.width = width = -(-b // ALIGN) * ALIGN
        if b == 0:
            return
        e = self.experts
        for i, m in self.lora:
            cols, rows = m.a.shape[1], m.b.shape[0]
            a = torch.zeros(e, width, cols, dtype=self.dtype, device=self.device)
            bb = torch.zeros(e, rows, width, dtype=self.dtype, device=self.device)
            a[:, :b] = m.a.detach().view(e, -1, cols)[:, :b]
            block = m.b.detach().view(rows, -1, e)[:, :b].permute(2, 0, 1)
            bb[:, :, :b] = block if m.scaling == 1.0 else block * m.scaling
            self.fac[i] = (a, bb)
            if train:
                self.acc[i] = (
                    torch.zeros(e, width, cols, dtype=torch.float32, device=self.device),
                    torch.zeros(e, rows, width, dtype=torch.float32, device=self.device),
                )

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        routed = ops.rms_norm(x, m.ones(x.shape[1]), m.eps) * self.router_scale * self.router_root
        probs = F.softmax(torch.mm(routed, self.router_w.t()), dim=-1, dtype=torch.float32)
        weights, index = torch.topk(probs, k=self.top_k, dim=-1)
        return weights / weights.sum(dim=-1, keepdim=True) * self.expert_scale[index], index

    def _proj(
        self, i: int, x: torch.Tensor, offs: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        y = gmm(x, self.w[i], offs)
        fac = self.fac[i]
        if fac is None:
            return y, None
        xa = gmm(x, fac[0], offs)
        if mask is not None:
            xa = xa * mask
        return y.add_(gmm(xa, fac[1], offs)), xa

    def _proj_bwd(
        self, i: int, gy: torch.Tensor, x: torch.Tensor, xa: torch.Tensor | None, offs: torch.Tensor
    ) -> torch.Tensor:
        gx = gmm(gy, self.w[i], offs, transpose=True)
        fac, acc = self.fac[i], self.acc[i]
        if fac is not None and acc is not None and xa is not None:
            gxa = gmm(gy, fac[1], offs, transpose=True)
            acc[0].add_(gouter(gxa, x, offs))
            acc[1].add_(gouter(gy, xa, offs))
            gx.add_(gmm(gxa, fac[0], offs, transpose=True))
        return gx

    def _layout(self, index: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        e, flat = self.experts, index.reshape(-1)
        pairs = flat.shape[0]
        total = -(-(pairs + e * (ALIGN - 1)) // ALIGN) * ALIGN
        counts = torch.bincount(flat, minlength=e)
        padded = (counts + (ALIGN - 1)) // ALIGN * ALIGN
        ends = torch.cumsum(padded, 0)
        starts = ends - padded
        ends[-1] = total
        first = torch.cumsum(counts, 0) - counts
        sorted_expert, perm = torch.sort(flat, stable=True)
        dest = torch.arange(pairs, device=flat.device) + (starts - first)[sorted_expert]
        tok = torch.zeros(total, dtype=torch.long, device=flat.device).index_copy_(0, dest, perm // self.top_k)
        ws = weights.new_zeros(total).index_copy_(0, dest, weights.reshape(-1).index_select(0, perm))
        return perm, dest, tok, ws, ends.to(torch.int32)

    def fwd(self, x: torch.Tensor, train: bool, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, Any]:
        eps, mid, leaf = self.model.eps, self.mid, None
        if train:
            with torch.enable_grad():
                leaf = x.detach().requires_grad_()
                weights, index = self._route(leaf)
        else:
            weights, index = self._route(x)
        self.index = index
        perm, dest, tok, ws, offs = self._layout(index, weights.detach())
        n, r_pre = ops.rms_fwd(x, self.w_pre, eps)
        rows = None if mask is None else F.pad(mask[:, : self.b], (0, self.width - self.b)).index_select(0, tok)
        gu, xa1 = self._proj(0, n.index_select(0, tok), offs, rows)
        h = ops.swiglu_fwd(gu[:, :mid], gu[:, mid:], gelu=True)
        d, xa2 = self._proj(1, h, offs, rows)
        out = torch.zeros_like(x).index_add_(0, tok, (ops._wide(d) * ws[:, None]).to(x.dtype))
        y, r_post = ops.rms_fwd(out, self.w_post, eps)
        if not train:
            return y, None
        return y, (x, leaf, weights, perm, dest, tok, offs, ws, n, r_pre, xa1, gu, h, xa2, d, out, r_post)

    def bwd(self, g: torch.Tensor, tape: Any) -> torch.Tensor:
        x, leaf, weights, perm, dest, tok, offs, ws, n, r_pre, xa1, gu, h, xa2, d, out, r_post = tape
        mid = self.mid
        gs = ops._wide(ops.rms_bwd(g, out, self.w_post, r_post).index_select(0, tok))
        gws = (gs * ops._wide(d)).sum(-1).index_select(0, dest)
        gh = self._proj_bwd(1, (gs * ws[:, None]).to(g.dtype), h, xa2, offs)
        ops.swiglu_bwd_(gh, gu[:, :mid], gu[:, mid:], gelu=True)
        gxs = self._proj_bwd(0, gu, n.index_select(0, tok), xa1, offs)
        gx = ops.rms_bwd(torch.zeros_like(x).index_add_(0, tok, gxs), x, self.w_pre, r_pre)
        gw = torch.zeros_like(gws).index_copy_(0, perm, gws).view_as(weights)
        (routed,) = torch.autograd.grad(weights, leaf, gw.to(weights.dtype))
        return gx.add_(routed)

    def flush(self) -> None:
        b, e = self.b, self.experts
        for i, m in self.lora:
            acc_pair = self.acc[i]
            assert acc_pair is not None
            ga, gb = acc_pair
            a_grad, b_grad = torch.zeros_like(m.a), torch.zeros_like(m.b)
            a_grad.view(e, -1, m.a.shape[1])[:, :b] = ga[:, :b]
            gb_active = gb[:, :, :b] if m.scaling == 1.0 else gb[:, :, :b] * m.scaling
            b_grad.view(m.b.shape[0], -1, e)[:, :b] = gb_active.permute(1, 2, 0)
            m.a.grad, m.b.grad = a_grad, b_grad
            ga.zero_()
            gb.zero_()

    def nbytes(self) -> dict[str, int]:
        return {"bf16": sum(w.numel() * w.element_size() for w in self.w), "quantized": 0}
