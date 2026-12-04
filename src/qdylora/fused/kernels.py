"""Triton CUDA kernels for RMSNorm, Gated RMSNorm, SwiGLU/GeGLU, GDN causal conv1d, and softcapped cross-entropy."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _pow2(n: int) -> int:
    return int(triton.next_power_of_2(n))


@triton.jit  # type: ignore[untyped-decorator]
def _rms_fwd(X, W, Y, R, eps, D: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(X + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(Y + row * D + offs, (x * r * w).to(Y.dtype.element_ty), mask=mask)
    tl.store(R + row, r)


@triton.jit  # type: ignore[untyped-decorator]
def _rms_bwd(DY, X, W, R, RES, DX, D: tl.constexpr, BLOCK: tl.constexpr, HAS_RES: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(X + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(DY + row * D + offs, mask=mask, other=0.0).to(tl.float32) * tl.load(W + offs, mask=mask, other=0.0)
    r = tl.load(R + row)
    dx = r * a - x * (r * r * r) * (tl.sum(a * x, axis=0) / D)
    if HAS_RES:
        dx += tl.load(RES + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(DX + row * D + offs, dx.to(DX.dtype.element_ty), mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _gated_fwd(Ov, Z, W, Y, R, eps, ZS, H, D: tl.constexpr, BH: tl.constexpr):  # type: ignore[no-untyped-def]
    t = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * BH + tl.arange(0, BH)
    offs = tl.arange(0, D)
    hm = (hs < H)[:, None]
    idx = (t * H + hs)[:, None] * D + offs[None, :]
    o = tl.load(Ov + idx, mask=hm, other=0.0).to(tl.float32)
    z = tl.load(Z + t * ZS + hs[:, None] * D + offs[None, :], mask=hm, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(o * o, axis=1) / D + eps)
    y = tl.load(W + offs)[None, :] * o * r[:, None] * (z * tl.sigmoid(z))
    tl.store(Y + idx, y.to(Y.dtype.element_ty), mask=hm)
    tl.store(R + t * H + hs, r, mask=hs < H)


@triton.jit  # type: ignore[untyped-decorator]
def _gated_bwd(DY, Ov, Z, W, R, DO, DZ, ZS, H, D: tl.constexpr, BH: tl.constexpr):  # type: ignore[no-untyped-def]
    t = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * BH + tl.arange(0, BH)
    offs = tl.arange(0, D)
    hm = (hs < H)[:, None]
    idx = (t * H + hs)[:, None] * D + offs[None, :]
    o = tl.load(Ov + idx, mask=hm, other=0.0).to(tl.float32)
    z = tl.load(Z + t * ZS + hs[:, None] * D + offs[None, :], mask=hm, other=0.0).to(tl.float32)
    dy = tl.load(DY + idx, mask=hm, other=0.0).to(tl.float32)
    w = tl.load(W + offs)[None, :]
    r = tl.load(R + t * H + hs, mask=hs < H, other=0.0)[:, None]
    sg = tl.sigmoid(z)
    a = dy * w * (z * sg)
    do = r * a - o * (r * r * r) * (tl.sum(a * o, axis=1) / D)[:, None]
    dz = dy * w * o * r * (sg * (1.0 + z * (1.0 - sg)))
    tl.store(DO + idx, do.to(DO.dtype.element_ty), mask=hm)
    tl.store(DZ + idx, dz.to(DZ.dtype.element_ty), mask=hm)


@triton.jit  # type: ignore[untyped-decorator]
def _swiglu_fwd(G, U, Hh, GS, US, M, BLOCK: tl.constexpr, GELU: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < M
    g = tl.load(G + row * GS + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + row * US + cols, mask=mask, other=0.0).to(tl.float32)
    if GELU:  # noqa: SIM108
        s = tl.sigmoid(1.5957691216057308 * (g + 0.044715 * g * g * g))
    else:
        s = tl.sigmoid(g)
    tl.store(Hh + row * M + cols, (g * s * u).to(Hh.dtype.element_ty), mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _swiglu_bwd(DH, G, U, GS, US, M, BLOCK: tl.constexpr, GELU: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < M
    dh = tl.load(DH + row * M + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + row * GS + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + row * US + cols, mask=mask, other=0.0).to(tl.float32)
    if GELU:
        s = tl.sigmoid(1.5957691216057308 * (g + 0.044715 * g * g * g))
        slope = 1.5957691216057308 * (1.0 + 0.134145 * g * g)
    else:
        s = tl.sigmoid(g)
        slope = 1.0
    tl.store(G + row * GS + cols, (dh * u * s * (1.0 + g * (1.0 - s) * slope)).to(G.dtype.element_ty), mask=mask)
    tl.store(U + row * US + cols, (dh * g * s).to(U.dtype.element_ty), mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _conv_fwd(  # type: ignore[no-untyped-def]
    X, Wc, POS, Y, DP, DY, XS, NC, T, BT: tl.constexpr, BC: tl.constexpr, TAPS: tl.constexpr, BWD: tl.constexpr
):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    rm, cm = rows < T, cols < NC
    full = rm[:, None] & cm[None, :]
    p = tl.load(POS + rows, mask=rm, other=0)
    acc = tl.zeros((BT, BC), tl.float32)
    for j in tl.static_range(TAPS):
        s = TAPS - 1 - j
        ok = (rm & (p >= s))[:, None] & cm[None, :]
        src = tl.maximum(rows - s, 0)
        x = tl.load(X + src[:, None] * XS + cols[None, :], mask=ok, other=0.0).to(tl.float32)
        acc += x * tl.load(Wc + cols * TAPS + j, mask=cm, other=0.0).to(tl.float32)[None, :]
    sg = tl.sigmoid(acc)
    out = rows[:, None] * NC + cols[None, :]
    if BWD:
        dy = tl.load(DY + out, mask=full, other=0.0).to(tl.float32)
        tl.store(DP + out, (dy * sg * (1.0 + acc * (1.0 - sg))).to(DP.dtype.element_ty), mask=full)
    else:
        tl.store(Y + out, (acc * sg).to(Y.dtype.element_ty), mask=full)


@triton.jit  # type: ignore[untyped-decorator]
def _conv_taps_bwd(DP, Wc, POS, DX, DXS, NC, T, BT: tl.constexpr, BC: tl.constexpr, TAPS: tl.constexpr):  # type: ignore[no-untyped-def]
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    rm, cm = rows < T, cols < NC
    acc = tl.zeros((BT, BC), tl.float32)
    for k in tl.static_range(TAPS):
        tk = tl.minimum(rows + k, T - 1)
        pk = tl.load(POS + tk, mask=rm, other=0)
        ok = (rm & (rows + k < T) & (pk >= k))[:, None] & cm[None, :]
        d = tl.load(DP + tk[:, None] * NC + cols[None, :], mask=ok, other=0.0).to(tl.float32)
        acc += d * tl.load(Wc + cols * TAPS + (TAPS - 1 - k), mask=cm, other=0.0).to(tl.float32)[None, :]
    tl.store(DX + rows[:, None] * DXS + cols[None, :], acc.to(DX.dtype.element_ty), mask=rm[:, None] & cm[None, :])


@triton.jit  # type: ignore[untyped-decorator]
def _conv_step(X, ST, Wc, Q, K, V, XS, C, KD, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cm = cols < C
    x = tl.load(X + row * XS + cols, mask=cm, other=0.0)
    s0 = tl.load(ST + (row * 3 + 0) * C + cols, mask=cm, other=0.0)
    s1 = tl.load(ST + (row * 3 + 1) * C + cols, mask=cm, other=0.0)
    s2 = tl.load(ST + (row * 3 + 2) * C + cols, mask=cm, other=0.0)
    acc = s0.to(tl.float32) * tl.load(Wc + cols * 4 + 0, mask=cm, other=0.0)
    acc += s1.to(tl.float32) * tl.load(Wc + cols * 4 + 1, mask=cm, other=0.0)
    acc += s2.to(tl.float32) * tl.load(Wc + cols * 4 + 2, mask=cm, other=0.0)
    acc += x.to(tl.float32) * tl.load(Wc + cols * 4 + 3, mask=cm, other=0.0)
    tl.store(ST + (row * 3 + 0) * C + cols, s1, mask=cm)
    tl.store(ST + (row * 3 + 1) * C + cols, s2, mask=cm)
    tl.store(ST + (row * 3 + 2) * C + cols, x.to(ST.dtype.element_ty), mask=cm)
    y = (acc * tl.sigmoid(acc)).to(Q.dtype.element_ty)
    tl.store(Q + row * KD + cols, y, mask=cols < KD)
    tl.store(K + row * KD + (cols - KD), y, mask=(cols >= KD) & (cols < 2 * KD))
    tl.store(V + row * (C - 2 * KD) + (cols - 2 * KD), y, mask=(cols >= 2 * KD) & cm)


@triton.jit  # type: ignore[untyped-decorator]
def _gate_step(BA, AEXP, DT, BETA, G, BS, HV, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK)
    m = h < HV
    b = tl.load(BA + row * BS + h, mask=m, other=0.0).to(tl.float32)
    a = tl.load(BA + row * BS + HV + h, mask=m, other=0.0).to(tl.float32) + tl.load(DT + h, mask=m, other=0.0)
    softplus = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    tl.store(BETA + row * HV + h, tl.sigmoid(b).to(BETA.dtype.element_ty), mask=m)
    tl.store(G + row * HV + h, -tl.load(AEXP + h, mask=m, other=0.0) * softplus, mask=m)


@triton.jit  # type: ignore[untyped-decorator]
def _ce(L, Tg, WT, LOSS, gscale, cap, V: tl.constexpr, BLOCK: tl.constexpr, GRAD: tl.constexpr, CAP: tl.constexpr):  # type: ignore[no-untyped-def]
    row = tl.program_id(0).to(tl.int64)
    base = L + row * V
    mxv = tl.full((BLOCK,), float("-inf"), tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        if CAP:
            x = tl.where(offs < V, cap * (2.0 * tl.sigmoid(2.0 * x / cap) - 1.0), float("-inf"))
        mxv = tl.maximum(mxv, x)
    mx = tl.max(mxv, axis=0)
    accv = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        if CAP:
            x = tl.where(offs < V, cap * (2.0 * tl.sigmoid(2.0 * x / cap) - 1.0), float("-inf"))
        accv += tl.exp(x - mx)
    acc = tl.sum(accv, axis=0)
    t = tl.load(Tg + row)
    w = tl.load(WT + row)
    picked = tl.load(base + t).to(tl.float32)
    if CAP:
        picked = cap * (2.0 * tl.sigmoid(2.0 * picked / cap) - 1.0)
    tl.store(LOSS + row, w * (mx + tl.log(acc) - picked))
    if GRAD:
        inv = gscale * w / acc
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < V
            x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
            if CAP:
                th = 2.0 * tl.sigmoid(2.0 * x / cap) - 1.0
                p = (tl.exp(cap * th - mx) * inv - tl.where(offs == t, gscale * w, 0.0)) * (1.0 - th * th)
            else:
                p = tl.exp(x - mx) * inv - tl.where(offs == t, gscale * w, 0.0)
            tl.store(base + offs, p.to(L.dtype.element_ty), mask=mask)


def rms_fwd(x: torch.Tensor, w1: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = x.shape
    y = torch.empty_like(x)
    r = torch.empty(n, dtype=torch.float32, device=x.device)
    _rms_fwd[(n,)](x, w1, y, r, eps, d, _pow2(d))
    return y, r


def rms_bwd(
    gy: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, r: torch.Tensor, residual: torch.Tensor | None
) -> torch.Tensor:
    n, d = x.shape
    gx = torch.empty_like(x)
    _rms_bwd[(n,)](gy, x, w1, r, residual if residual is not None else gy, gx, d, _pow2(d), residual is not None)
    return gx


def gated_fwd(
    o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    t, width = o.shape
    heads = width // head_dim
    y = torch.empty_like(o)
    r = torch.empty(t * heads, dtype=torch.float32, device=o.device)
    _gated_fwd[(t, triton.cdiv(heads, 16))](o, z, w, y, r, eps, z.stride(0), heads, head_dim, 16)
    return y, r


def gated_bwd(
    gy: torch.Tensor, o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, r: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    t, width = o.shape
    heads = width // head_dim
    go, gz = torch.empty_like(o), torch.empty_like(o)
    _gated_bwd[(t, triton.cdiv(heads, 16))](gy, o, z, w, r, go, gz, z.stride(0), heads, head_dim, 16)
    return go, gz


def swiglu_fwd(g: torch.Tensor, u: torch.Tensor, gelu: bool = False, block: int = 4096) -> torch.Tensor:
    t, m = g.shape
    h = torch.empty(t, m, dtype=g.dtype, device=g.device)
    _swiglu_fwd[(t, triton.cdiv(m, block))](g, u, h, g.stride(0), u.stride(0), m, block, gelu)
    return h


def swiglu_bwd_(gh: torch.Tensor, g: torch.Tensor, u: torch.Tensor, gelu: bool = False, block: int = 4096) -> None:
    t, m = g.shape
    _swiglu_bwd[(t, triton.cdiv(m, block))](gh, g, u, g.stride(0), u.stride(0), m, block, gelu)


CONV_TILE = (8, 256)


def conv_fwd(x: torch.Tensor, w: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    t, c = x.shape
    bt, bc = CONV_TILE
    y = torch.empty(t, c, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(t, bt), triton.cdiv(c, bc))
    _conv_fwd[grid](x, w, pos, y, y, y, x.stride(0), c, t, bt, bc, w.shape[1], False)
    return y


def conv_bwd_into(gy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, gx: torch.Tensor) -> None:
    t, c = x.shape
    bt, bc = CONV_TILE
    dp = torch.empty(t, c, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(t, bt), triton.cdiv(c, bc))
    _conv_fwd[grid](x, w, pos, dp, dp, gy, x.stride(0), c, t, bt, bc, w.shape[1], True)
    _conv_taps_bwd[grid](dp, w, pos, gx, gx.stride(0), c, t, bt, bc, w.shape[1])


def gdn_step(
    yqkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    yba: torch.Tensor,
    a_exp: torch.Tensor,
    dt_bias: torch.Tensor,
    kd: int,
    block: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, c = yqkv.shape
    hv = a_exp.shape[0]
    if conv_w.shape[1] != 4:
        raise ValueError("decode conv kernel assumes width 4")
    dt, dev = yqkv.dtype, yqkv.device
    q, k = torch.empty(n, kd, dtype=dt, device=dev), torch.empty(n, kd, dtype=dt, device=dev)
    v = torch.empty(n, c - 2 * kd, dtype=dt, device=dev)
    _conv_step[(n, triton.cdiv(c, block))](yqkv, conv_state, conv_w, q, k, v, yqkv.stride(0), c, kd, block)
    beta = torch.empty(n, hv, dtype=dt, device=dev)
    g = torch.empty(n, hv, dtype=torch.float32, device=dev)
    _gate_step[(n,)](yba, a_exp, dt_bias, beta, g, yba.stride(0), hv, _pow2(hv))
    return q, k, v, beta, g


def ce_rows(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    gscale: float,
    grad: bool,
    cap: float = 0.0,
    block: int = 4096,
) -> torch.Tensor:
    n, v = logits.shape
    loss = torch.empty(n, dtype=torch.float32, device=logits.device)
    _ce[(n,)](logits, targets, weights, loss, gscale, cap or 1.0, v, block, grad, cap > 0)
    return loss
