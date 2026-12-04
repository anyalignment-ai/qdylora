"""Triton Flash-style sliding & full GQA kernels (supporting head_dim=512) + fused per-head norm/RoPE."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

START_TILES = (64, 64)
_TILES: dict[tuple[str, int], tuple[int, int]] = {}


def _launch(name: str, kernel: Any, n: int, programs: int, args: tuple[Any, ...], d: int) -> None:
    from triton.runtime.errors import OutOfResources

    outer, inner = _TILES.get((name, d), START_TILES)
    while True:
        try:
            kernel[(triton.cdiv(n, outer), programs)](
                *args, d, outer, inner, num_warps=8 if d >= 256 else 4, num_stages=2
            )
            _TILES[(name, d)] = (outer, inner)
            return
        except OutOfResources:
            if outer >= inner and outer > 16:
                outer //= 2
            elif inner > 16:
                inner //= 2
            else:
                raise


@triton.jit  # type: ignore[untyped-decorator]
def _attn_fwd(Q, K, V, OUT, LSE, LEN, TOK, N, H, G, WINDOW, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):  # type: ignore[no-untyped-def]
    bh = tl.program_id(1)
    b = bh // H
    kvh = (b * (H // G) + (bh % H) // G).to(tl.int64)
    length = tl.load(LEN + b)
    start_m = tl.program_id(0) * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row = bh.to(tl.int64) * N
    q = tl.load(Q + (row + offs_m[:, None]) * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    hi = tl.minimum(start_m + BM, length)
    lo = 0
    if WINDOW > 0:
        lo = (tl.maximum(start_m - WINDOW + 1, 0) // BN) * BN
    for start_n in range(lo, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kn = (kvh * N + offs_n) * D
        k = tl.load(K + kn[None, :] + offs_d[:, None], mask=offs_n[None, :] < N, other=0.0)
        qk = tl.dot(q, k)
        seen = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] < length)
        if WINDOW > 0:
            seen = seen & (offs_m[:, None] - offs_n[None, :] < WINDOW)
        qk = tl.where(seen, qk, -1.0e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + kn[:, None] + offs_d[None, :], mask=offs_n[:, None] < N, other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij
    live = offs_m < length
    tok = tl.load(TOK + b.to(tl.int64) * N + offs_m, mask=live, other=0)
    spot = (tok[:, None] * H + bh % H) * D + offs_d[None, :]
    tl.store(OUT + spot, (acc / l_i[:, None]).to(OUT.dtype.element_ty), mask=live[:, None])
    tl.store(LSE + row + offs_m, m_i + tl.log(l_i), mask=live)


@triton.jit  # type: ignore[untyped-decorator]
def _attn_bwd_q(  # type: ignore[no-untyped-def]
    Q, K, V, OUT, DO, LSE, DELTA, DQ, LEN, TOK, N, H, G, WINDOW, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    bh = tl.program_id(1)
    b = bh // H
    kvh = (b * (H // G) + (bh % H) // G).to(tl.int64)
    length = tl.load(LEN + b)
    start_m = tl.program_id(0) * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row = bh.to(tl.int64) * N
    live = offs_m < length
    tok = tl.load(TOK + b.to(tl.int64) * N + offs_m, mask=live, other=0)
    spot = (tok[:, None] * H + bh % H) * D + offs_d[None, :]
    q = tl.load(Q + (row + offs_m[:, None]) * D + offs_d[None, :], mask=live[:, None], other=0.0)
    do = tl.load(DO + spot, mask=live[:, None], other=0.0)
    lse = tl.load(LSE + row + offs_m, mask=live, other=0.0)
    delta = tl.sum(tl.load(OUT + spot, mask=live[:, None], other=0.0).to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + row + offs_m, delta, mask=live)
    dq = tl.zeros((BM, D), tl.float32)
    hi = tl.minimum(start_m + BM, length)
    lo = 0
    if WINDOW > 0:
        lo = (tl.maximum(start_m - WINDOW + 1, 0) // BN) * BN
    for start_n in range(lo, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        kn = (kvh * N + offs_n) * D
        kt = tl.load(K + kn[None, :] + offs_d[:, None], mask=offs_n[None, :] < N, other=0.0)
        vt = tl.load(V + kn[None, :] + offs_d[:, None], mask=offs_n[None, :] < N, other=0.0)
        seen = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] < length) & live[:, None]
        if WINDOW > 0:
            seen = seen & (offs_m[:, None] - offs_n[None, :] < WINDOW)
        p = tl.where(seen, tl.exp(tl.dot(q, kt) - lse[:, None]), 0.0)
        ds = p * (tl.dot(do, vt) - delta[:, None])
        dq = tl.dot(ds.to(kt.dtype), tl.trans(kt), dq)
    tl.store(DQ + (row + offs_m[:, None]) * D + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=live[:, None])


@triton.jit  # type: ignore[untyped-decorator]
def _attn_bwd_kv(  # type: ignore[no-untyped-def]
    Q, K, V, DO, LSE, DELTA, DK, DV, LEN, TOK, N, H, G, WINDOW, D: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr
):
    bh = tl.program_id(1)
    b = bh // H
    kvh = (b * (H // G) + (bh % H) // G).to(tl.int64)
    length = tl.load(LEN + b)
    start_n = tl.program_id(0) * BN
    offs_n = start_n + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    row = bh.to(tl.int64) * N
    alive = offs_n < length
    kn = (kvh * N + offs_n) * D
    k = tl.load(K + kn[:, None] + offs_d[None, :], mask=alive[:, None], other=0.0)
    v = tl.load(V + kn[:, None] + offs_d[None, :], mask=alive[:, None], other=0.0)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    lo = (start_n // BM) * BM
    hi = length
    if WINDOW > 0:
        hi = tl.minimum(length, start_n + BN + WINDOW - 1)
    for start_m in range(lo, hi, BM):
        offs_m = start_m + tl.arange(0, BM)
        live = offs_m < length
        tok = tl.load(TOK + b.to(tl.int64) * N + offs_m, mask=live, other=0)
        qt = tl.load(Q + (row + offs_m[None, :]) * D + offs_d[:, None], mask=live[None, :], other=0.0)
        do = tl.load(DO + (tok[:, None] * H + bh % H) * D + offs_d[None, :], mask=live[:, None], other=0.0)
        lse = tl.load(LSE + row + offs_m, mask=live, other=0.0)
        delta = tl.load(DELTA + row + offs_m, mask=live, other=0.0)
        seen = (offs_n[:, None] <= offs_m[None, :]) & alive[:, None] & live[None, :]
        if WINDOW > 0:
            seen = seen & (offs_m[None, :] - offs_n[:, None] < WINDOW)
        pt = tl.where(seen, tl.exp(tl.dot(k, qt) - lse[None, :]), 0.0)
        dv = tl.dot(pt.to(do.dtype), do, dv)
        dst = pt * (tl.dot(v, tl.trans(do)) - delta[None, :])
        dk = tl.dot(dst.to(qt.dtype), tl.trans(qt), dk)
    tl.store(DK + (row + offs_n[:, None]) * D + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=alive[:, None])
    tl.store(DV + (row + offs_n[:, None]) * D + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=alive[:, None])


@triton.jit  # type: ignore[untyped-decorator]
def _heads_fwd(Y, TOK, LEN, Wt, COS, SIN, X, R, YS, COL, N, H, eps, D: tl.constexpr, ROT: tl.constexpr):  # type: ignore[no-untyped-def]
    slot = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    b = slot // N
    pos = slot % N
    live = pos < tl.load(LEN + b)
    offs = tl.arange(0, D)
    src = Y + tl.load(TOK + slot) * YS + COL + h * D
    x = tl.load(src + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    out = x * r * tl.load(Wt + offs)
    if ROT:
        mate = (offs + D // 2) % D
        turned = tl.load(src + mate).to(tl.float32) * r * tl.load(Wt + mate)
        turned = tl.where(offs < D // 2, -turned, turned)
        out = out * tl.load(COS + pos * D + offs) + turned * tl.load(SIN + pos * D + offs)
    at = (b * H + h) * N + pos
    tl.store(X + at * D + offs, out.to(X.dtype.element_ty), mask=live & (offs < D))
    tl.store(R + at, r, mask=live)


@triton.jit  # type: ignore[untyped-decorator]
def _heads_bwd(  # type: ignore[no-untyped-def]
    GX, Y, TOK, LEN, Wt, R, COS, SIN, GY, YS, COL, N, H, D: tl.constexpr, ROT: tl.constexpr, ADD: tl.constexpr
):
    slot = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    b = slot // N
    pos = slot % N
    live = pos < tl.load(LEN + b)
    offs = tl.arange(0, D)
    at = (b * H + h) * N + pos
    g = tl.load(GX + at * D + offs).to(tl.float32)
    if ROT:
        mate = (offs + D // 2) % D
        back = tl.load(GX + at * D + mate).to(tl.float32) * tl.load(SIN + pos * D + mate)
        g = g * tl.load(COS + pos * D + offs) + tl.where(offs < D // 2, back, -back)
    a = g * tl.load(Wt + offs)
    cell = tl.load(TOK + slot) * YS + COL + h * D + offs
    x = tl.load(Y + cell).to(tl.float32)
    r = tl.load(R + at)
    gx = r * a - x * (r * r * r) * (tl.sum(a * x, axis=0) / D)
    if ADD:
        gx += tl.load(GY + cell, mask=live & (offs < D), other=0.0).to(tl.float32)
    tl.store(GY + cell, gx.to(GY.dtype.element_ty), mask=live & (offs < D))


def heads_fwd(
    y: torch.Tensor, col: int, heads: int, d: int, w: torch.Tensor, cs: Any, eps: float, lay: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.zeros(lay.b, heads, lay.n, d, dtype=y.dtype, device=y.device)
    r = torch.zeros(lay.b, heads, lay.n, dtype=torch.float32, device=y.device)
    cos, sin = cs if cs is not None else (w, w)
    grid = (lay.b * lay.n, heads)
    _heads_fwd[grid](y, lay.tok, lay.lens, w, cos, sin, x, r, y.stride(0), col, lay.n, heads, eps, d, cs is not None)
    return x, r


def heads_bwd(
    gx: torch.Tensor,
    y: torch.Tensor,
    col: int,
    w: torch.Tensor,
    r: torch.Tensor,
    cs: Any,
    lay: Any,
    gy: torch.Tensor,
    add: bool,
) -> None:
    heads, d = gx.shape[1], gx.shape[3]
    cos, sin = cs if cs is not None else (w, w)
    grid = (lay.b * lay.n, heads)
    _heads_bwd[grid](
        gx, y, lay.tok, lay.lens, w, r, cos, sin, gy, y.stride(0), col, lay.n, heads, d, cs is not None, add
    )


def attn_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, lay: Any, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, h, n, d = q.shape
    out = torch.zeros(rows, h * d, dtype=q.dtype, device=q.device)
    lse = torch.zeros(b, h, n, dtype=torch.float32, device=q.device)
    _launch("fwd", _attn_fwd, n, b * h, (q, k, v, out, lse, lay.lens, lay.tok, n, h, h // k.shape[1], window), d)
    return out, lse


def attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    gout: torch.Tensor,
    window: int,
    lay: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, h, n, d = q.shape
    kv = k.shape[1]
    delta = torch.zeros(b, h, n, dtype=torch.float32, device=q.device)
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(q), torch.zeros_like(q)
    tail = (lay.lens, lay.tok, n, h, h // kv, window)
    _launch("bwd_q", _attn_bwd_q, n, b * h, (q, k, v, out, gout, lse, delta, dq, *tail), d)
    _launch("bwd_kv", _attn_bwd_kv, n, b * h, (q, k, v, gout, lse, delta, dk, dv, *tail), d)
    if h != kv:
        dk, dv = dk.view(b, kv, h // kv, n, d).sum(dim=2), dv.view(b, kv, h // kv, n, d).sum(dim=2)
    return dq, dk, dv
