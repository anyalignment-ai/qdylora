"""Single-pass Triton CUDA quantizers for FP8 (rowwise E4M3) and NVFP4 (BlockWise1x16 E2M1 + swizzled E4M3)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .quant import FP8, NIBBLE_LOW_FIRST, NVFP4, NVFP4_BLOCK, QMat, nvfp4_gscale, tile_length


@triton.jit
def _e4m3(a):  # type: ignore[no-untyped-def]
    u = a.to(tl.int32, bitcast=True)
    r = (u + 0x7FFFF + ((u >> 20) & 1)) & -1048576
    normal = (((r >> 23) - 120) << 3) | ((r >> 20) & 7)
    y = a * 512.0
    f = tl.floor(y)
    fi = f.to(tl.int32)
    frac = y - f
    sub = fi + tl.where((frac > 0.5) | ((frac == 0.5) & ((fi & 1) == 1)), 1, 0)
    small = a < 0.015625
    code = tl.where(small, sub, normal)
    dec = tl.where(small, sub.to(tl.float32) * 0.001953125, r.to(tl.float32, bitcast=True))
    return code, dec


@triton.jit  # type: ignore[untyped-decorator]
def _quant_fp8(X, Y, S, XS, K: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    mv = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mv = tl.maximum(mv, tl.abs(tl.load(X + row * XS + offs, mask=offs < K, other=0.0).to(tl.float32)))
    amax = tl.max(mv, axis=0)
    dec = tl.where(amax > 0, amax / 448.0, 1.0)
    inv = 1.0 / dec
    tl.store(S + row, dec)
    for start in range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < K
        v = tl.load(X + row * XS + offs, mask=mask, other=0.0).to(tl.float32) * inv
        code, _ = _e4m3(tl.minimum(tl.abs(v), 448.0))
        tl.store(Y + row * K + offs, (code | tl.where(v < 0, 128, 0)).to(tl.uint8), mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _quant_nvfp4(X, Y, SC, PMAX, g, XS, NBT, K: tl.constexpr, BC: tl.constexpr, LOW_FIRST: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    pmv = tl.zeros((BC // 16,), tl.float32)
    for start in range(0, K, BC):
        offs = start + tl.arange(0, BC)
        x = tl.load(X + row * XS + offs, mask=offs < K, other=0.0).to(tl.float32)
        bmax = tl.max(tl.reshape(tl.abs(x), (BC // 16, 16)), axis=1)
        code, dec = _e4m3(tl.minimum((bmax / 6.0) / g, 448.0))
        den = dec * g
        inv = tl.where(den > 0, 1.0 / den, 0.0)
        y = x * tl.reshape(tl.broadcast_to(tl.expand_dims(inv, 1), (BC // 16, 16)), (BC,))
        a = tl.minimum(tl.abs(y), 6.0)
        idx = tl.where(
            a < 2.0, tl.floor(a * 2.0 + 0.5), tl.where(a < 4.0, tl.floor(a + 0.5) + 2.0, tl.floor(a * 0.5 + 0.5) + 4.0)
        ).to(tl.int32)
        first, second = tl.split(tl.reshape(idx | tl.where(y < 0, 8, 0), (BC // 2, 2)))
        if LOW_FIRST:  # noqa: SIM108
            byte = first | (second << 4)
        else:
            byte = second | (first << 4)
        boffs = start // 2 + tl.arange(0, BC // 2)
        tl.store(Y + row * (K // 2) + boffs, byte.to(tl.uint8), mask=boffs < K // 2)
        blk = start // 16 + tl.arange(0, BC // 16)
        off = ((row // 128) * NBT + blk // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + blk % 4
        tl.store(SC + off, code.to(tl.uint8), mask=blk < K // 16)
        pmv = tl.maximum(pmv, bmax)
    tl.atomic_max(PMAX, tl.max(pmv, axis=0))


def quantize_fp8(x: torch.Tensor, block: int = 4096) -> QMat:
    rows, cols = x.shape
    data = torch.empty(rows, cols, dtype=torch.uint8, device=x.device)
    scale = torch.empty(rows, dtype=torch.float32, device=x.device)
    _quant_fp8[(rows,)](x, data, scale, x.stride(0), cols, block, enable_fp_fusion=False)
    return QMat(FP8, data, scale, None, rows, cols)


def quantize_nvfp4(
    x: torch.Tensor, gscale: float | None = None, amax_cell: torch.Tensor | None = None, block: int = 1024
) -> QMat:
    rows, cols = x.shape
    if cols % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 requires row length divisible by {NVFP4_BLOCK}, got {cols}")
    if gscale is None:
        gscale = nvfp4_gscale(float(torch.linalg.vector_norm(x, ord=float("inf"))))
    if amax_cell is None:
        amax_cell = torch.zeros(1, dtype=torch.float32, device=x.device)
    n_bt = -(-(cols // NVFP4_BLOCK) // 4)
    data = torch.empty(rows, cols // 2, dtype=torch.uint8, device=x.device)
    scale = torch.zeros(tile_length(rows, cols // NVFP4_BLOCK), dtype=torch.uint8, device=x.device)
    _quant_nvfp4[(rows,)](
        x, data, scale, amax_cell, gscale, x.stride(0), n_bt, cols, block, NIBBLE_LOW_FIRST, enable_fp_fusion=False
    )
    return QMat(NVFP4, data, scale, gscale, rows, cols)


def quantize(x: torch.Tensor, fmt: str, gscale: float | None = None, amax_cell: torch.Tensor | None = None) -> QMat:
    return quantize_fp8(x) if fmt == FP8 else quantize_nvfp4(x, gscale, amax_cell)
