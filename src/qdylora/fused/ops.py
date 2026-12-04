"""Reference PyTorch ops + automatic Triton CUDA dispatch for norms, SwiGLU/GeGLU, softcap CE, GDN, and attention."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F

KERNELS = True
GVA = True
GELU_C2, GELU_K = 1.5957691216057308, 0.044715


def fast(t: torch.Tensor) -> bool:
    if not (KERNELS and t.is_cuda and t.dtype == torch.bfloat16):
        return False
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False


def _wide(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.float64 else t.float()


def rms_fwd(x: torch.Tensor, w1: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if fast(x):
        from . import kernels as K

        return K.rms_fwd(x, w1, eps)
    xf = _wide(x)
    r = torch.rsqrt(xf.pow(2).mean(-1) + eps)
    return (xf * r[:, None] * w1).to(x.dtype), r


def rms_bwd(
    gy: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, r: torch.Tensor, residual: torch.Tensor | None = None
) -> torch.Tensor:
    if fast(x):
        from . import kernels as K

        return K.rms_bwd(gy, x, w1, r, residual)
    a, xf = _wide(gy) * w1, _wide(x)
    gx = r[:, None] * a - xf * (r.pow(3) * (a * xf).mean(-1))[:, None]
    if residual is not None:
        gx = gx + _wide(residual)
    return gx.to(x.dtype)


def swiglu_fwd(g: torch.Tensor, u: torch.Tensor, gelu: bool = False) -> torch.Tensor:
    if fast(g):
        from . import kernels as K

        return K.swiglu_fwd(g, u, gelu)
    gf = _wide(g)
    act = F.gelu(gf, approximate="tanh") if gelu else gf * torch.sigmoid(gf)
    return (act * _wide(u)).to(g.dtype)


def gate_slope(g: torch.Tensor, gelu: bool = False) -> torch.Tensor:
    gf = _wide(g)
    if not gelu:
        s = torch.sigmoid(gf)
        return s * (1.0 + gf * (1.0 - s))
    s = torch.sigmoid(GELU_C2 * (gf + GELU_K * gf.pow(3)))
    return s * (1.0 + gf * (1.0 - s) * GELU_C2 * (1.0 + 3.0 * GELU_K * gf.pow(2)))


def swiglu_bwd_(gh: torch.Tensor, g: torch.Tensor, u: torch.Tensor, gelu: bool = False) -> None:
    if fast(g):
        from . import kernels as K

        K.swiglu_bwd_(gh, g, u, gelu)
        return
    gf, uf, hf = _wide(g), _wide(u), _wide(gh)
    act = F.gelu(gf, approximate="tanh") if gelu else gf * torch.sigmoid(gf)
    dg, du = hf * uf * gate_slope(gf, gelu), hf * act
    g.copy_(dg)
    u.copy_(du)


def soft_cap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(logits / cap) * cap if cap else logits


def ce_rows(
    logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, gscale: float, grad: bool, cap: float = 0.0
) -> Any:
    if fast(logits):
        from . import kernels as K

        return K.ce_rows(logits, targets, weights, gscale, grad, cap)
    lf = soft_cap(_wide(logits), cap)
    lse = torch.logsumexp(lf, dim=-1)
    loss = weights * (lse - lf.gather(-1, targets[:, None]).squeeze(-1))
    if grad:
        p = torch.exp(lf - lse[:, None]) * (gscale * weights)[:, None]
        p[torch.arange(p.shape[0], device=p.device), targets] -= gscale * weights
        if cap:
            p = p * (1.0 - (lf / cap).pow(2))
        logits.copy_(p)
    return loss.float()


def heads_fwd(
    y: torch.Tensor, col: int, heads: int, d: int, w: torch.Tensor, cs: Any, eps: float, lay: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    if fast(y):
        from . import attn_kernels as A

        return A.heads_fwd(y, col, heads, d, w, cs, eps, lay)
    x = _wide(y[:, col : col + heads * d]).index_select(0, lay.tok).view(lay.b, lay.n, heads, d)
    r = torch.rsqrt(x.pow(2).mean(-1) + eps)
    out = (x * r[..., None] * w).transpose(1, 2)
    if cs is not None:
        cos, sin = _wide(cs[0]), _wide(cs[1])
        out = out * cos + torch.cat((-out[..., d // 2 :], out[..., : d // 2]), dim=-1) * sin
    return out.to(y.dtype).contiguous(), r.transpose(1, 2).contiguous()


def heads_bwd(
    gx: torch.Tensor,
    y: torch.Tensor,
    col: int,
    w: torch.Tensor,
    r: torch.Tensor,
    cs: Any,
    lay: Any,
    gy: torch.Tensor,
    add: bool = False,
) -> None:
    if fast(y):
        from . import attn_kernels as A

        A.heads_bwd(gx, y, col, w, r, cs, lay, gy, add)
        return
    heads, d = gx.shape[1], gx.shape[3]
    g = _wide(gx)
    if cs is not None:
        gs = g * _wide(cs[1])
        g = g * _wide(cs[0]) + torch.cat((gs[..., d // 2 :], -gs[..., : d // 2]), dim=-1)
    a = (g * w).transpose(1, 2)
    x = _wide(y[:, col : col + heads * d]).index_select(0, lay.tok).view(lay.b, lay.n, heads, d)
    rr = r.transpose(1, 2)[..., None]
    out = (rr * a - x * rr.pow(3) * (a * x).mean(-1, keepdim=True)).reshape(lay.b * lay.n, heads * d)
    cols, rows = gy[:, col : col + heads * d], lay.tok[lay.live]
    if add:
        cols.index_add_(0, rows, out[lay.live].to(gy.dtype))
    else:
        cols.index_copy_(0, rows, out[lay.live].to(gy.dtype))


def _attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, window: int) -> torch.Tensor:
    b, h, n, d = query.shape
    kv = key.shape[1]
    if h != kv:
        key = key[:, :, None].expand(b, kv, h // kv, n, d).reshape(b, h, n, d)
        value = value[:, :, None].expand(b, kv, h // kv, n, d).reshape(b, h, n, d)
    if not window or n <= window:
        return F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=1.0)
    i = torch.arange(n, device=query.device)
    away = i[:, None] - i[None, :]
    mask = torch.zeros(n, n, dtype=query.dtype, device=query.device)
    mask.masked_fill_((away < 0) | (away >= window), float("-inf"))
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=1.0)


def attn_fwd(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, window: int, lay: Any, rows: int
) -> tuple[torch.Tensor, Any]:
    if fast(query):
        from . import attn_kernels as A

        return A.attn_fwd(query, key, value, window, lay, rows)
    out = _attend(query, key, value, window)
    b, h, n, d = out.shape
    flat = out.transpose(1, 2).reshape(b * n, h * d)
    res = torch.zeros(rows, h * d, dtype=query.dtype, device=query.device)
    return res.index_copy_(0, lay.tok[lay.live], flat[lay.live]), None


def attn_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    saved: Any,
    gout: torch.Tensor,
    window: int,
    lay: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if fast(query):
        from . import attn_kernels as A

        return A.attn_bwd(query, key, value, out, saved, gout, window, lay)
    b, h, n, d = query.shape
    go = (gout.index_select(0, lay.tok) * lay.live[:, None]).view(b, n, h, d).transpose(1, 2)
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_() for t in (query, key, value)]
        res = _attend(leaves[0], leaves[1], leaves[2], window)
    dq, dk, dv = torch.autograd.grad(res, leaves, go)
    return dq, dk, dv


class _RmsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w1: torch.Tensor, eps: float) -> torch.Tensor:
        from . import kernels as K

        y, r = K.rms_fwd(x, w1, eps)
        ctx.save_for_backward(x, w1, r)
        return y

    @staticmethod
    def backward(ctx: Any, gy: torch.Tensor) -> tuple[Any, ...]:
        from . import kernels as K

        x, w1, r = ctx.saved_tensors
        return K.rms_bwd(gy.contiguous(), x, w1, r, None), None, None


def rms_norm(x: torch.Tensor, w1: torch.Tensor, eps: float) -> torch.Tensor:
    if fast(x):
        return _RmsFn.apply(x.contiguous(), w1, eps)  # type: ignore[no-any-return]
    xf = _wide(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w1).to(x.dtype)


class _GatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, d: int) -> torch.Tensor:
        from . import kernels as K

        y, r = K.gated_fwd(o, z, w, eps, d)
        ctx.save_for_backward(o, z, w, r)
        ctx.d = d
        return y

    @staticmethod
    def backward(ctx: Any, gy: torch.Tensor) -> tuple[Any, ...]:
        from . import kernels as K

        o, z, w, r = ctx.saved_tensors
        go, gz = K.gated_bwd(gy.contiguous(), o, z, w, r, ctx.d)
        return go, gz, None, None, None


def gated_norm(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, head_dim: int) -> torch.Tensor:
    if fast(o):
        return _GatedFn.apply(o.contiguous(), z, w, eps, head_dim)  # type: ignore[no-any-return]
    t = o.shape[0]
    of = _wide(o).reshape(t, -1, head_dim)
    n = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(o.dtype)
    y = (w * n) * F.silu(_wide(z).reshape(t, -1, head_dim))
    return y.to(o.dtype).reshape(t, -1)


class _ConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, splits: tuple[int, ...]) -> Any:
        from . import kernels as K

        outs, c0 = [], 0
        for nc in splits:
            outs.append(K.conv_fwd(x[:, c0 : c0 + nc], w[c0 : c0 + nc], pos))
            c0 += nc
        ctx.save_for_backward(x, w, pos)
        ctx.splits = splits
        return tuple(outs)

    @staticmethod
    def backward(ctx: Any, *gys: torch.Tensor | None) -> tuple[Any, ...]:
        from . import kernels as K

        x, w, pos = ctx.saved_tensors
        gx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        c0 = 0
        for nc, gy in zip(ctx.splits, gys, strict=True):
            part = gx[:, c0 : c0 + nc]
            if gy is None:
                part.zero_()
            else:
                K.conv_bwd_into(gy.contiguous(), x[:, c0 : c0 + nc], w[c0 : c0 + nc], pos, part)
            c0 += nc
        return gx, None, None, None


def conv_silu(x: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, splits: tuple[int, ...]) -> tuple[Any, ...]:
    if fast(x):
        return _ConvFn.apply(x, w, pos, tuple(splits))  # type: ignore[no-any-return]
    taps, xf = w.shape[1], _wide(x)
    acc = torch.zeros_like(xf)
    for j in range(taps):
        s = taps - 1 - j
        xs = xf if s == 0 else torch.cat([xf.new_zeros(s, x.shape[1]), xf[:-s]])
        acc = acc + xs * (pos >= s)[:, None] * w[:, j]
    return tuple(part.contiguous() for part in F.silu(acc).to(x.dtype).split(list(splits), dim=1))


def delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu: torch.Tensor | None = None,
    cu_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    rep = v.shape[2] // q.shape[2]
    if q.is_cuda and KERNELS:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            if rep > 1 and not GVA:
                q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
            out: torch.Tensor = chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu, cu_seqlens_cpu=cu_cpu
            )[0]
            return out
        except ImportError:
            pass
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as ref

    if rep > 1:
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
    if cu is None:
        return ref(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0]  # type: ignore[no-any-return]
    bounds = [int(c) for c in cu]
    parts = [
        ref(q[:, a:b], k[:, a:b], v[:, a:b], g=g[:, a:b], beta=beta[:, a:b], use_qk_l2norm_in_kernel=True)[0]
        for a, b in pairwise(bounds)
        if b > a
    ]
    return torch.cat(parts, dim=1)
