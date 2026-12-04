"""Fused forward/backward model for Qwen 3.5 / 3.8 (hybrid gated GQA + Gated DeltaNet)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .. import ops
from ..base import FusedModelBase, check_bias_free, narrow, widen
from ..data import FusedBatch
from ..linear import GroupLinear
from ..registry import register_fused_model


def _w1(norm: Any) -> torch.Tensor:
    out: torch.Tensor = (1.0 + norm.weight.detach().float()).contiguous()
    return out


def rotate_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rd = cos.shape[-1]
    xr, rest = x[..., :rd], x[..., rd:]
    half = torch.cat((-xr[..., rd // 2 :], xr[..., : rd // 2]), dim=-1)
    return torch.cat((xr * cos + half * sin, rest), dim=-1)


class _Qwen35Layer:
    def __init__(self, idx: int, layer: Any, loras: dict[str, Any], model: Qwen35FusedModel) -> None:
        self.idx, self.model = idx, model
        opts = model.opts.linear(model.device)
        prefix = model.layer_prefix

        def group(block: str, names: tuple[str, ...]) -> GroupLinear:
            mods = [getattr(getattr(layer, block), n) for n in names]
            return GroupLinear(
                [check_bias_free(m) for m in mods],
                [loras.get(f"{prefix}{idx}.{block}.{n}") for n in names],
                opts,
                model.sites,
            )

        self.w1_in, self.w1_mlp = _w1(layer.input_layernorm), _w1(layer.post_attention_layernorm)
        self.mlp_in, self.mlp_out = group("mlp", ("gate_proj", "up_proj")), group("mlp", ("down_proj",))
        self.mid = self.mlp_in.outs[0]
        self.gelu = False
        self.gdn = hasattr(layer, "linear_attn")
        if self.gdn:
            g = layer.linear_attn
            self.mix_in = group("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"))
            self.mix_out = group("linear_attn", ("out_proj",))
            if g.conv1d.bias is not None:
                raise ValueError("Qwen35FusedModel requires bias-free Gated DeltaNet conv1d")
            self.conv_w = g.conv1d.weight.detach().squeeze(1).float().contiguous()
            self.a_exp, self.dt_bias = g.A_log.detach().float().exp(), g.dt_bias.detach().float()
            self.gn_w = g.norm.weight.detach().float().contiguous()
            self.hk, self.hv, self.dk, self.dv = g.num_k_heads, g.num_v_heads, g.head_k_dim, g.head_v_dim
            self.cuts: tuple[int, ...] = (g.conv_dim, g.value_dim, 2 * g.num_v_heads)
        else:
            a = layer.self_attn
            self.mix_in = group("self_attn", ("q_proj", "k_proj", "v_proj"))
            self.mix_out = group("self_attn", ("o_proj",))
            self.wq1, self.wk1 = _w1(a.q_norm), _w1(a.k_norm)
            self.hd = a.head_dim
            self.heads, self.kv = self.mix_in.outs[0] // (2 * a.head_dim), self.mix_in.outs[1] // a.head_dim
            self.cuts = tuple(self.mix_in.outs)
        self.groups = [self.mix_in, self.mix_out, self.mlp_in, self.mlp_out]

    def _views(self, y: torch.Tensor) -> list[torch.Tensor]:
        out, c0 = [], 0
        for n in self.cuts:
            out.append(y[:, c0 : c0 + n])
            c0 += n
        return out

    def core(self, leaves: list[torch.Tensor], batch: FusedBatch) -> torch.Tensor:
        a, b, c = leaves
        return self._gdn(a, b, c, batch) if self.gdn else self._attn(a, b, c, batch)

    def _gdn(self, yqkv: torch.Tensor, yz: torch.Tensor, yba: torch.Tensor, batch: FusedBatch) -> torch.Tensor:
        t, kd, vd, hv = yqkv.shape[0], self.hk * self.dk, self.hv * self.dv, self.hv
        q, k, v = ops.conv_silu(yqkv, self.conv_w, batch.pos, (kd, kd, vd))
        beta = torch.sigmoid(yba[:, :hv])
        g = -self.a_exp * F.softplus(yba[:, hv:].float() + self.dt_bias)
        b, n = batch.shape or (1, t)
        o = ops.delta_rule(
            q.view(b, n, self.hk, self.dk),
            k.view(b, n, self.hk, self.dk),
            v.view(b, n, hv, self.dv),
            g.view(b, n, hv),
            beta.view(b, n, hv),
            batch.cu,
            batch.cu_cpu,
        )
        return ops.gated_norm(o.reshape(t, vd), yz, self.gn_w, self.model.eps, self.dv)

    def _attn(self, yq: torch.Tensor, yk: torch.Tensor, yv: torch.Tensor, batch: FusedBatch) -> torch.Tensor:
        h, kv, hd, eps = self.heads, self.kv, self.hd, self.model.eps
        if batch.shape is None:
            assert batch.pad_idx is not None and batch.unpad_idx is not None
            b, n = batch.pad_idx.shape
            idx = batch.pad_idx.reshape(-1)
            yq, yk, yv = yq.index_select(0, idx), yk.index_select(0, idx), yv.index_select(0, idx)
        else:
            b, n = batch.shape
        qg = yq.reshape(b, n, h, 2 * hd)
        query, gate = qg[..., :hd], qg[..., hd:]
        query = ops.rms_norm(query.reshape(-1, hd), self.wq1, eps).view(b, n, h, hd).transpose(1, 2)
        key = ops.rms_norm(yk.reshape(-1, hd), self.wk1, eps).view(b, n, kv, hd).transpose(1, 2)
        value = yv.reshape(b, n, kv, hd).transpose(1, 2)
        cos, sin = self.model.rot(n, query.dtype)
        query, key = rotate_partial(query, cos, sin), rotate_partial(key, cos, sin)
        if h != kv:
            key = key[:, :, None].expand(b, kv, h // kv, n, hd).reshape(b, h, n, hd)
            value = value[:, :, None].expand(b, kv, h // kv, n, hd).reshape(b, h, n, hd)
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        out = out.transpose(1, 2).reshape(b * n, h * hd) * torch.sigmoid(gate.reshape(b * n, h * hd))
        if batch.shape is not None:
            return out
        assert batch.unpad_idx is not None
        return out.index_select(0, batch.unpad_idx)

    def fwd(self, x: torch.Tensor, batch: FusedBatch, train: bool) -> tuple[torch.Tensor, Any]:
        eps, d = self.model.eps, x.shape[1]
        p_in, p_out = self.mix_in.precision(train), self.mix_out.precision(train)
        n, r = ops.rms_fwd(x, self.w1_in, eps)
        y, xa = self.mix_in.fwd(n, p_in)
        leaves = self._views(y)
        if train:
            with torch.enable_grad():
                leaves = [v.requires_grad_() for v in leaves]
                core = self.core(leaves, batch)
            c = core.detach()
        else:
            core = None
            c = self.core(leaves, batch)
        out, xa2 = self.mix_out.fwd(c, p_out)
        x2 = narrow(out, d).add_(x)
        n2, r2 = ops.rms_fwd(x2, self.w1_mlp, eps)
        gu, xa3 = self.mlp_in.fwd(n2, self.mlp_in.precision(train))
        m = self.mid
        hmid = ops.swiglu_fwd(gu[:, :m], gu[:, m : 2 * m])
        out2, xa4 = self.mlp_out.fwd(hmid, self.mlp_out.precision(train))
        x3 = narrow(out2, d).add_(x2)
        tape = (x, r, n, xa, leaves, core, c, xa2, x2, r2, n2, xa3, gu, hmid, xa4) if train else None
        return x3, tape

    def bwd(self, g: torch.Tensor, tape: Any, batch: FusedBatch) -> torch.Tensor | None:
        x, r, n, xa, leaves, core, c, xa2, x2, r2, n2, xa3, gu, hmid, xa4 = tape
        m = self.mid
        gh = self.mlp_out.bwd(widen(g, self.mlp_out.width), hmid, xa4, self.mlp_out.precision(True))
        assert gh is not None
        ops.swiglu_bwd_(gh, gu[:, :m], gu[:, m : 2 * m])
        gn2 = self.mlp_in.bwd(gu, n2, xa3, self.mlp_in.precision(True))
        assert gn2 is not None
        gx2 = ops.rms_bwd(gn2, x2, self.w1_mlp, r2, residual=g)
        gc = self.mix_out.bwd(widen(gx2, self.mix_out.width), c, xa2, self.mix_out.precision(True))
        assert gc is not None
        grads = torch.autograd.grad(core, leaves, gc)
        gy = widen(torch.cat(grads, dim=1), self.mix_in.width)
        first = self.idx == 0
        gn = self.mix_in.bwd(gy, n, xa, self.mix_in.precision(True), need_gx=not first)
        if first:
            return None
        assert gn is not None
        return ops.rms_bwd(gn, x, self.w1_in, r, residual=gx2)


@register_fused_model("qwen3_5")
class Qwen35FusedModel(FusedModelBase):
    def _build(self, lm: Any, text: Any, loras: dict[str, Any]) -> None:
        self.w1_final = _w1(text.norm)
        self.inv_freq = text.rotary_emb.inv_freq.detach().float()
        self._rot: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self.layers = [_Qwen35Layer(i, layer, loras, self) for i, layer in enumerate(text.layers)]

    def rot(self, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (length, dtype)
        if key not in self._rot:
            f = torch.arange(length, device=self.device).float()[:, None] * self.inv_freq.to(self.device)[None, :]
            emb = torch.cat((f, f), dim=-1)
            self._rot[key] = (emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None])
        return self._rot[key]
