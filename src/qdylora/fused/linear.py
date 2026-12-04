"""Stacked projection groups (QKV, Gate/Up, etc.) with NVFP4/FP8/BF16 base GEMMs and active-rank LoRA."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from .ops import fast
from .quant import BF16, FP8, NVFP4, PRECISIONS, QMat, hardware_supports, nvfp4_gscale, qmm, quantize_ref


@dataclass(frozen=True)
class LinearOptions:
    precision: str = BF16
    keep_base: bool = True
    emulate: bool | None = None
    nvfp4_headroom: float = 8.0

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(
                f"LinearOptions.precision must be a resolved precision in {PRECISIONS}, got {self.precision!r}"
            )


def quantize(x: torch.Tensor, fmt: str, gscale: float | None = None, amax_cell: torch.Tensor | None = None) -> QMat:
    if fast(x):
        from . import quant_kernels as QK

        return QK.quantize(x, fmt, gscale, amax_cell)
    q = quantize_ref(x, fmt, gscale)
    if amax_cell is not None and fmt == NVFP4:
        amax_cell.copy_(torch.maximum(amax_cell, x.detach().abs().max().float().reshape(1)))
    return q


class QuantSites:
    """Host-resident NVFP4 activation scale tracker updated once per optimizer step without GPU stalls."""

    DECAY = 0.8

    def __init__(self, headroom: float, device: torch.device | str) -> None:
        self.headroom, self.device = headroom, device
        self.g: list[float | None] = []
        self.last: list[float] = []
        self.buf: torch.Tensor | None = None
        self.growth = 0.0
        self._replaying = False

    def add(self) -> int:
        self.g.append(None)
        self.last.append(0.0)
        self.buf = None
        return len(self.g) - 1

    def quantize(self, site: int, x: torch.Tensor, fmt: str) -> QMat:
        if fmt == FP8:
            return quantize(x, FP8)
        if self.buf is None:
            self.buf = torch.zeros(len(self.g), dtype=torch.float32, device=self.device)
        g = self.g[site] if self.headroom > 0 else None
        cell = None if self._replaying else self.buf[site : site + 1]
        return quantize(x, NVFP4, g, cell)

    @contextmanager
    def replay(self) -> Iterator[None]:
        previous = self._replaying
        self._replaying = True
        try:
            yield
        finally:
            self._replaying = previous

    def sync(self) -> None:
        if self.buf is None or self.headroom <= 0:
            return
        seen = self.buf.tolist()
        self.buf.zero_()
        for i, amax in enumerate(seen):
            if amax > 0:
                if self.last[i] > 0:
                    self.growth = max(self.growth, amax / self.last[i])
                self.last[i] = max(amax, self.DECAY * self.last[i])
                self.g[i] = nvfp4_gscale(self.last[i] * self.headroom)


class GroupLinear:
    """Fused linear group sharing an input activation, with quantized base GEMMs and rank-sliced LoRA."""

    def __init__(
        self, bases: Sequence[Any], loras: Sequence[Any | None], opts: LinearOptions, sites: QuantSites
    ) -> None:
        self.opts, self.sites = opts, sites
        self.in_features = int(bases[0].in_features)
        self.outs = [int(b.out_features) for b in bases]
        self.offsets = [sum(self.outs[:i]) for i in range(len(bases))]
        total = sum(self.outs)
        self.width = total if opts.precision == BF16 else -(-total // 64) * 64
        ref = bases[0].weight
        self.dtype, self.device = ref.dtype, ref.device
        w = torch.zeros(self.width, self.in_features, dtype=self.dtype, device=self.device)
        for b, off in zip(bases, self.offsets, strict=True):
            w[off : off + b.out_features] = b.weight.detach()
        for b, off in zip(bases, self.offsets, strict=True):
            b.weight = torch.nn.Parameter(w[off : off + b.out_features], requires_grad=False)
        self.w: torch.Tensor | None = w
        self.qf: QMat | None = None
        self.qb: QMat | None = None
        self.hardware = False
        if opts.precision != BF16:
            # cuBLASLt scaled_mm (FP8 and NVFP4 SWIZZLE_32_4_4) requires 64-element row/contraction alignment;
            # tiny synthetic test matrices with unaligned hidden dims transparently use the dequantized reference.
            aligned = (self.in_features % 64 == 0) and (self.width % 64 == 0)
            self.hardware = (
                hardware_supports(opts.precision, self.device) and self.dtype == torch.bfloat16 and aligned
                if opts.emulate is None
                else (not opts.emulate and aligned)
            )
            self.qf = quantize(w, opts.precision)
            self.qb = quantize(w.t().contiguous(), opts.precision)
            if not opts.keep_base:
                self.w = None
                for b in bases:
                    b.weight = torch.nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
        self.site_x, self.site_g = sites.add(), sites.add()
        self.lora = [(i, m) for i, m in enumerate(loras) if m is not None]
        self.b = 0
        self.a_cat: torch.Tensor | None = None
        self.b_cat: torch.Tensor | None = None
        self.ga: torch.Tensor | None = None
        self.gb: torch.Tensor | None = None

    def precision(self, training: bool) -> str:
        return self.opts.precision if training or self.w is None else BF16

    def refresh(self, b: int, *, train: bool) -> None:
        self.b = b
        self.ga = self.gb = None
        if not self.lora or b == 0:
            self.a_cat = self.b_cat = None
            return
        n = len(self.lora)
        self.a_cat = torch.cat([m.a.detach()[:b] for _, m in self.lora]).to(self.dtype)
        b_cat = torch.zeros(self.width, n * b, dtype=self.dtype, device=self.device)
        for j, (i, m) in enumerate(self.lora):
            block = m.b.detach()[:, :b]
            b_cat[self.offsets[i] : self.offsets[i] + self.outs[i], j * b : (j + 1) * b] = (
                block if m.scaling == 1.0 else block * m.scaling
            )
        self.b_cat = b_cat
        if train:
            self.ga = torch.zeros(n * b, self.in_features, dtype=torch.float32, device=self.device)
            self.gb = torch.zeros(self.width, n * b, dtype=torch.float32, device=self.device)

    def fwd(
        self,
        x: torch.Tensor,
        precision: str,
        mask: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        alpha = 1.0
        if precision == BF16 and residual is not None:
            assert self.w is not None
            y = torch.addmm(residual, x, self.w.t())
        elif precision == BF16:
            assert self.w is not None
            y = torch.mm(x, self.w.t())
        else:
            assert self.qf is not None
            xq = self.sites.quantize(self.site_x, x, precision)
            y, alpha = qmm(xq, self.qf, hardware=self.hardware, dtype=x.dtype)
        if self.a_cat is None:
            return (y if alpha == 1.0 else y.mul_(alpha)), None
        assert self.b_cat is not None
        xa = torch.mm(x, self.a_cat.t())
        if mask is not None:
            xa = xa * mask
        y.addmm_(xa, self.b_cat.t(), beta=alpha)
        return y, xa

    def bwd(
        self, gy: torch.Tensor, x: torch.Tensor, xa: torch.Tensor | None, precision: str, need_gx: bool = True
    ) -> torch.Tensor | None:
        gxa = None
        if self.a_cat is not None:
            assert self.b_cat is not None and self.ga is not None and self.gb is not None and xa is not None
            gxa = torch.mm(gy, self.b_cat)
            self.ga.add_(torch.mm(gxa.t(), x))
            self.gb.add_(torch.mm(gy.t(), xa))
        if not need_gx:
            return None
        alpha = 1.0
        if precision == BF16:
            assert self.w is not None
            gx = torch.mm(gy, self.w)
        else:
            assert self.qb is not None
            gq = self.sites.quantize(self.site_g, gy, precision)
            gx, alpha = qmm(gq, self.qb, hardware=self.hardware, dtype=gy.dtype)
        if gxa is not None:
            assert self.a_cat is not None
            gx.addmm_(gxa, self.a_cat, beta=alpha)
        elif alpha != 1.0:
            gx.mul_(alpha)
        return gx

    def flush(self) -> None:
        b = self.b
        for j, (i, m) in enumerate(self.lora):
            assert self.ga is not None and self.gb is not None
            ga = torch.zeros_like(m.a)
            ga[:b] = self.ga[j * b : (j + 1) * b]
            gb = torch.zeros_like(m.b)
            block = self.gb[self.offsets[i] : self.offsets[i] + self.outs[i], j * b : (j + 1) * b]
            gb[:, :b] = block if m.scaling == 1.0 else block * m.scaling
            m.a.grad, m.b.grad = ga, gb
        if self.ga is not None and self.gb is not None:
            self.ga.zero_()
            self.gb.zero_()

    def nbytes(self) -> dict[str, int]:
        out = {"bf16": 0 if self.w is None else self.w.numel() * self.w.element_size()}
        out["quantized"] = sum(q.nbytes() for q in (self.qf, self.qb) if q is not None)
        return out
