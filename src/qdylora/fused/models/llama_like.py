"""Fused forward/backward model for standard RoPE + GQA + SwiGLU/GeGLU CausalLMs (Llama 3, Mistral, Qwen 3).

Serves as both a ready-to-run fused backend for Llama-family models (including optional Qwen 3 per-head QK-norm)
and a concise ~120-line reference example of how to add a new ``FusedModelBase`` subclass via
``@register_fused_model``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .. import ops
from ..base import FusedModelBase, check_bias_free, extract_text_backbone, narrow, widen
from ..data import FusedBatch
from ..linear import GroupLinear
from ..registry import register_fused_model
from .qwen3_5 import rotate_partial


def _w(norm: Any) -> torch.Tensor:
    out: torch.Tensor = norm.weight.detach().float().contiguous()
    return out


def _can_fuse_llama_like(lm: Any) -> bool:
    """Verify bias-free projections and standard SiLU/tanh-GELU MLP before selecting the fused path."""
    try:
        text, _ = extract_text_backbone(lm)
    except ValueError:
        return False
    act = getattr(text.config, "hidden_act", "silu")
    if act not in ("silu", "gelu_pytorch_tanh"):
        return False
    for layer in text.layers:
        for block, names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            sub = getattr(layer, block, None)
            if sub is None:
                return False
            for n in names:
                mod = getattr(sub, n, None)
                if mod is None:
                    return False
                lin = getattr(mod, "base_layer", mod)
                if getattr(lin, "bias", None) is not None:
                    return False
    return True


class _LlamaLikeLayer:
    gdn = False
    has_out_gate = False

    def __init__(self, idx: int, layer: Any, loras: dict[str, Any], model: LlamaLikeFusedModel) -> None:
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

        a = layer.self_attn
        self.w1_in = _w(layer.input_layernorm)
        self.w1_mlp = _w(layer.post_attention_layernorm)
        self.mix_in = group("self_attn", ("q_proj", "k_proj", "v_proj"))
        self.mix_out = group("self_attn", ("o_proj",))
        self.mlp_in = group("mlp", ("gate_proj", "up_proj"))
        self.mlp_out = group("mlp", ("down_proj",))
        self.mid = self.mlp_in.outs[0]
        self.gelu = model.gelu
        self.hd = int(getattr(a, "head_dim", model.hidden_size // model.num_heads))
        self.heads = self.mix_in.outs[0] // self.hd
        self.kv = self.mix_in.outs[1] // self.hd
        self.cuts = tuple(self.mix_in.outs)
        self.wq1 = _w(a.q_norm) if getattr(a, "q_norm", None) is not None else None
        self.wk1 = _w(a.k_norm) if getattr(a, "k_norm", None) is not None else None
        self.window = int(getattr(a, "sliding_window", 0) or 0)
        self.groups = [self.mix_in, self.mix_out, self.mlp_in, self.mlp_out]

    def _views(self, y: torch.Tensor) -> list[torch.Tensor]:
        out, c0 = [], 0
        for n in self.cuts:
            out.append(y[:, c0 : c0 + n])
            c0 += n
        return out

    def core(self, leaves: list[torch.Tensor], batch: FusedBatch) -> torch.Tensor:
        yq, yk, yv = leaves
        h, kv, hd, eps = self.heads, self.kv, self.hd, self.model.eps
        if batch.shape is None:
            assert batch.pad_idx is not None and batch.unpad_idx is not None
            b, n = batch.pad_idx.shape
            idx = batch.pad_idx.reshape(-1)
            yq, yk, yv = yq.index_select(0, idx), yk.index_select(0, idx), yv.index_select(0, idx)
        else:
            b, n = batch.shape
        if self.wq1 is not None and self.wk1 is not None:
            query = ops.rms_norm(yq.reshape(-1, hd), self.wq1, eps).view(b, n, h, hd).transpose(1, 2)
            key = ops.rms_norm(yk.reshape(-1, hd), self.wk1, eps).view(b, n, kv, hd).transpose(1, 2)
        else:
            query = yq.reshape(b, n, h, hd).transpose(1, 2)
            key = yk.reshape(b, n, kv, hd).transpose(1, 2)
        value = yv.reshape(b, n, kv, hd).transpose(1, 2)
        cos, sin = self.model.rot(n, query.dtype)
        query, key = rotate_partial(query, cos, sin), rotate_partial(key, cos, sin)
        if h != kv:
            key = key[:, :, None].expand(b, kv, h // kv, n, hd).reshape(b, h, n, hd)
            value = value[:, :, None].expand(b, kv, h // kv, n, hd).reshape(b, h, n, hd)
        if self.window and n > self.window:
            i = torch.arange(n, device=query.device)
            away = i[:, None] - i[None, :]
            mask = torch.zeros(n, n, dtype=query.dtype, device=query.device)
            mask.masked_fill_((away < 0) | (away >= self.window), float("-inf"))
            out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        out = out.transpose(1, 2).reshape(b * n, h * hd)
        if batch.shape is not None:
            return out
        assert batch.unpad_idx is not None
        return out.index_select(0, batch.unpad_idx)

    def fwd(self, x: torch.Tensor, batch: FusedBatch, train: bool) -> tuple[torch.Tensor, Any]:
        eps, d = self.model.eps, x.shape[1]
        n, r = ops.rms_fwd(x, self.w1_in, eps)
        y, xa = self.mix_in.fwd(n, self.mix_in.precision(train))
        leaves = self._views(y)
        if train:
            with torch.enable_grad():
                leaves = [v.requires_grad_() for v in leaves]
                core = self.core(leaves, batch)
            c = core.detach()
        else:
            core = None
            c = self.core(leaves, batch)
        out, xa2 = self.mix_out.fwd(c, self.mix_out.precision(train))
        x2 = narrow(out, d).add_(x)
        n2, r2 = ops.rms_fwd(x2, self.w1_mlp, eps)
        gu, xa3 = self.mlp_in.fwd(n2, self.mlp_in.precision(train))
        m = self.mid
        hmid = ops.swiglu_fwd(gu[:, :m], gu[:, m : 2 * m], gelu=self.gelu)
        out2, xa4 = self.mlp_out.fwd(hmid, self.mlp_out.precision(train))
        x3 = narrow(out2, d).add_(x2)
        tape = (x, r, n, xa, leaves, core, c, xa2, x2, r2, n2, xa3, gu, hmid, xa4) if train else None
        return x3, tape

    def bwd(self, g: torch.Tensor, tape: Any, batch: FusedBatch) -> torch.Tensor | None:
        x, r, n, xa, leaves, core, c, xa2, x2, r2, n2, xa3, gu, hmid, xa4 = tape
        m = self.mid
        gh = self.mlp_out.bwd(widen(g, self.mlp_out.width), hmid, xa4, self.mlp_out.precision(True))
        assert gh is not None
        ops.swiglu_bwd_(gh, gu[:, :m], gu[:, m : 2 * m], gelu=self.gelu)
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


@register_fused_model("llama", "mistral", "qwen3", "qwen2", can_fuse=_can_fuse_llama_like)
class LlamaLikeFusedModel(FusedModelBase):
    def _build(self, lm: Any, text: Any, loras: dict[str, Any]) -> None:
        cfg = text.config
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.gelu = getattr(cfg, "hidden_act", "silu") == "gelu_pytorch_tanh"
        self.w1_final = _w(text.norm)
        self.inv_freq = text.rotary_emb.inv_freq.detach().float()
        self.attention_scaling = float(getattr(text.rotary_emb, "attention_scaling", 1.0))
        self._rot: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self.layers = [_LlamaLikeLayer(i, layer, loras, self) for i, layer in enumerate(text.layers)]

    def rot(self, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (length, dtype)
        if key not in self._rot:
            f = torch.arange(length, device=self.device).float()[:, None] * self.inv_freq.to(self.device)[None, :]
            emb = torch.cat((f, f), dim=-1)
            scale = self.attention_scaling
            self._rot[key] = ((emb.cos() * scale).to(dtype)[None, None], (emb.sin() * scale).to(dtype)[None, None])
        return self._rot[key]
