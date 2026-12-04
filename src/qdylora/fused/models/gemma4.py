"""Fused forward/backward model for Gemma 4 (E2B, E4B, 12B Unified, 26B-A4B MoE + 3D experts, and 31B)."""

from __future__ import annotations

from typing import Any

import torch

from .. import ops
from ..base import FusedModelBase, check_bias_free, narrow, widen
from ..data import FusedBatch, layout_of
from ..experts import ExpertGroup
from ..linear import GroupLinear
from ..registry import register_fused_model


def _w(norm: Any) -> torch.Tensor:
    out: torch.Tensor = norm.weight.detach().float().contiguous()
    return out


def rotate_full(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


class _Gemma4Layer:
    def __init__(self, idx: int, layer: Any, loras: dict[str, Any], model: Gemma4FusedModel) -> None:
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
        self.kind: str = a.layer_type
        self.window = int(a.sliding_window) if a.is_sliding else 0
        self.hd = int(a.head_dim)
        self.shared = bool(a.is_kv_shared_layer)
        self.store = False
        names: tuple[str, ...] = ("q_proj",)
        if not self.shared:
            names += ("k_proj", "v_proj") if getattr(a, "v_proj", None) is not None else ("k_proj",)
        self.has_v = len(names) == 3
        self.mix_in, self.mix_out = group("self_attn", names), group("self_attn", ("o_proj",))
        self.cuts = tuple(self.mix_in.outs)
        self.heads = self.mix_in.outs[0] // self.hd
        self.kv = 0 if self.shared else self.mix_in.outs[1] // self.hd
        self.wq = _w(a.q_norm)
        self.wk = None if self.shared else _w(a.k_norm)
        self.w_in, self.w_att = _w(layer.input_layernorm), _w(layer.post_attention_layernorm)
        self.w_pre, self.w_post = _w(layer.pre_feedforward_layernorm), _w(layer.post_feedforward_layernorm)
        self.mlp_in, self.mlp_out = group("mlp", ("gate_proj", "up_proj")), group("mlp", ("down_proj",))
        self.mid = self.mlp_in.outs[0]
        self.scalar = float(layer.layer_scalar)
        self.groups: list[Any] = [self.mix_in, self.mix_out, self.mlp_in, self.mlp_out]
        self.ple = int(getattr(layer, "hidden_size_per_layer_input", 0) or 0)
        if self.ple:
            self.ple_gate = check_bias_free(layer.per_layer_input_gate).weight.detach()
            self.ple_proj = check_bias_free(layer.per_layer_projection).weight.detach()
            self.w_ple = _w(layer.post_per_layer_input_norm)
        self.moe = bool(getattr(layer, "enable_moe_block", False))
        if self.moe:
            self.exp = ExpertGroup(layer, loras, f"{prefix}{idx}.experts", model)
            self.w_post1 = _w(layer.post_feedforward_layernorm_1)
            self.groups.append(self.exp)

    def _views(self, y: torch.Tensor) -> list[torch.Tensor]:
        out, c0 = [], 0
        for n in self.cuts:
            out.append(y[:, c0 : c0 + n])
            c0 += n
        return out

    def _attend(self, y: torch.Tensor, rows: int) -> tuple[torch.Tensor, Any]:
        m, hd, eps, lay = self.model, self.hd, self.model.eps, self.model.lay
        rot = m.rotary(self.kind, lay.n, y.dtype)
        query, rq = ops.heads_fwd(y, 0, self.heads, hd, self.wq, rot, eps, lay)
        rk = rv = None
        if self.shared:
            key, value = m.kv[self.kind]
        else:
            assert self.wk is not None
            col = self.cuts[0]
            key, rk = ops.heads_fwd(y, col, self.kv, hd, self.wk, rot, eps, lay)
            value, rv = ops.heads_fwd(
                y, col + self.cuts[1] if self.has_v else col, self.kv, hd, m.ones(hd), None, eps, lay
            )
        if self.store:
            m.kv[self.kind] = (key, value)
        c, lse = ops.attn_fwd(query, key, value, self.window, lay, rows)
        return c, (query, key, value, rq, rk, rv, lse)

    def _attend_bwd(self, gc: torch.Tensor, c: torch.Tensor, y: torch.Tensor, saved: Any) -> torch.Tensor:
        query, key, value, rq, rk, rv, lse = saved
        m, lay = self.model, self.model.lay
        rot = m.rotary(self.kind, lay.n, y.dtype)
        dq, dk, dv = ops.attn_bwd(query, key, value, c, lse, gc, self.window, lay)
        sent = m.kv_grad.pop(self.kind, None) if self.store else None
        if sent is not None:
            dk, dv = (ops._wide(dk) + sent[0]).to(dk.dtype), (ops._wide(dv) + sent[1]).to(dv.dtype)
        gy = torch.zeros(y.shape[0], self.mix_in.width, dtype=y.dtype, device=y.device)
        ops.heads_bwd(dq, y, 0, self.wq, rq, rot, lay, gy)
        if self.shared:
            acc = m.kv_grad.get(self.kind)
            gk, gv = ops._wide(dk), ops._wide(dv)
            m.kv_grad[self.kind] = (gk, gv) if acc is None else (acc[0] + gk, acc[1] + gv)
            return gy
        assert self.wk is not None and rk is not None and rv is not None
        col = self.cuts[0]
        ops.heads_bwd(dk, y, col, self.wk, rk, rot, lay, gy)
        if self.has_v:
            ops.heads_bwd(dv, y, col + self.cuts[1], m.ones(self.hd), rv, None, lay, gy)
        else:
            ops.heads_bwd(dv, y, col, m.ones(self.hd), rv, None, lay, gy, add=True)
        return gy

    def _ple(self, x: torch.Tensor) -> tuple[torch.Tensor, Any]:
        assert self.model.pli is not None
        pli = self.model.pli[:, self.idx * self.ple : (self.idx + 1) * self.ple]
        hg = torch.mm(x, self.ple_gate.t())
        hp = torch.mm(ops.swiglu_fwd(hg, pli, gelu=True), self.ple_proj.t())
        hn, r = ops.rms_fwd(hp, self.w_ple, self.model.eps)
        return hn.add_(x), (pli, hg, hp, r)

    def _ple_bwd(self, g: torch.Tensor, saved: Any) -> torch.Tensor:
        pli, hg, hp, r = saved
        ghm = torch.mm(ops.rms_bwd(g, hp, self.w_ple, r), self.ple_proj)
        ghg = (ghm.float() * pli.float() * ops.gate_slope(hg, gelu=True)).to(g.dtype)
        return torch.addmm(g, ghg, self.ple_gate)

    def tail(self, x2: torch.Tensor, mask: Any = None) -> torch.Tensor:
        eps, d, mid = self.model.eps, x2.shape[1], self.mid
        pick = mask or (lambda _group: None)
        n2, _ = ops.rms_fwd(x2, self.w_pre, eps)
        gu, _ = self.mlp_in.fwd(n2, self.mlp_in.precision(False), pick(self.mlp_in))
        hmid = ops.swiglu_fwd(gu[:, :mid], gu[:, mid : 2 * mid], gelu=True)
        f = narrow(self.mlp_out.fwd(hmid, self.mlp_out.precision(False), pick(self.mlp_out))[0], d)
        if self.moe:
            f = ops.rms_fwd(f, self.w_post1, eps)[0].add_(self.exp.fwd(x2, False, pick(self.exp))[0])
        x3 = ops.rms_fwd(f, self.w_post, eps)[0].add_(x2)
        if self.ple:
            x3 = self._ple(x3)[0]
        return x3.mul_(self.scalar) if self.scalar != 1.0 else x3

    def fwd(self, x: torch.Tensor, batch: FusedBatch, train: bool) -> tuple[torch.Tensor, Any]:
        eps, d, mid = self.model.eps, x.shape[1], self.mid
        n, r = ops.rms_fwd(x, self.w_in, eps)
        y, xa = self.mix_in.fwd(n, self.mix_in.precision(train))
        c, att = self._attend(y, x.shape[0])
        if not train:
            o = narrow(self.mix_out.fwd(c, self.mix_out.precision(False))[0], d)
            return self.tail(ops.rms_fwd(o, self.w_att, eps)[0].add_(x)), None
        o, xa2 = self.mix_out.fwd(c, self.mix_out.precision(True))
        o = narrow(o, d)
        a, r_att = ops.rms_fwd(o, self.w_att, eps)
        x2 = a.add_(x)
        n2, r2 = ops.rms_fwd(x2, self.w_pre, eps)
        gu, xa3 = self.mlp_in.fwd(n2, self.mlp_in.precision(True))
        hmid = ops.swiglu_fwd(gu[:, :mid], gu[:, mid : 2 * mid], gelu=True)
        f, xa4 = self.mlp_out.fwd(hmid, self.mlp_out.precision(True))
        f = narrow(f, d)
        moe = None
        s = f
        if self.moe:
            f1, r_f1 = ops.rms_fwd(f, self.w_post1, eps)
            h2, routed = self.exp.fwd(x2, True)
            s = f1.add_(h2)
            moe = (routed, r_f1)
        fin, r_post = ops.rms_fwd(s, self.w_post, eps)
        x3 = fin.add_(x2)
        ple = None
        if self.ple:
            x3, ple = self._ple(x3)
        if self.scalar != 1.0:
            x3.mul_(self.scalar)
        tape = (x, r, n, xa, y, att, c, xa2, o, r_att, x2, r2, n2, xa3, gu, hmid, xa4, f, s)
        return x3, (*tape, r_post, moe, ple)

    def bwd(self, g: torch.Tensor, tape: Any, batch: FusedBatch) -> torch.Tensor | None:
        x, r, n, xa, y, att, c, xa2, o, r_att, x2, r2, n2, xa3, gu, hmid, xa4, f, s = tape[:19]
        r_post, moe, ple = tape[19:]
        mid = self.mid
        if self.scalar != 1.0:
            g = g.mul(self.scalar)
        if ple is not None:
            g = self._ple_bwd(g, ple)
        gf = ops.rms_bwd(g, s, self.w_post, r_post)
        gmoe = None
        if moe is not None:
            routed, r_f1 = moe
            gmoe = self.exp.bwd(gf, routed)
            gf = ops.rms_bwd(gf, f, self.w_post1, r_f1)
        gh = self.mlp_out.bwd(widen(gf, self.mlp_out.width), hmid, xa4, self.mlp_out.precision(True))
        assert gh is not None
        ops.swiglu_bwd_(gh, gu[:, :mid], gu[:, mid : 2 * mid], gelu=True)
        gn2 = self.mlp_in.bwd(gu, n2, xa3, self.mlp_in.precision(True))
        assert gn2 is not None
        gx2 = ops.rms_bwd(gn2, x2, self.w_pre, r2, residual=g)
        if gmoe is not None:
            gx2.add_(gmoe)
        go = ops.rms_bwd(gx2, o, self.w_att, r_att)
        gc = self.mix_out.bwd(widen(go, self.mix_out.width), c, xa2, self.mix_out.precision(True))
        assert gc is not None
        gy = self._attend_bwd(gc, c, y, att)
        first = self.idx == 0
        gn = self.mix_in.bwd(gy, n, xa, self.mix_in.precision(True), need_gx=not first)
        if first:
            return None
        assert gn is not None
        return ops.rms_bwd(gn, x, self.w_in, r, residual=gx2)


@register_fused_model("gemma4", "gemma4_unified")
class Gemma4FusedModel(FusedModelBase):
    def _build(self, lm: Any, text: Any, loras: dict[str, Any]) -> None:
        cfg = text.config
        if cfg.hidden_activation != "gelu_pytorch_tanh":
            raise ValueError(f"Gemma4FusedModel expects tanh-GELU activation, got {cfg.hidden_activation!r}")
        if getattr(cfg, "use_bidirectional_attention", None) == "all":
            raise ValueError("Gemma4FusedModel requires causal attention")
        self.softcap = float(cfg.final_logit_softcapping or 0.0)
        self.w1_final = _w(text.norm)
        self.embed_scale = text.embed_tokens.embed_scale.detach().to(self.embed.dtype)
        self.freqs = {
            kind: getattr(text.rotary_emb, f"{kind}_inv_freq").detach().float() for kind in set(cfg.layer_types)
        }
        self._rotary: dict[tuple[str, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._ones: dict[int, torch.Tensor] = {}
        self.kv: dict[str, Any] = {}
        self.kv_grad: dict[str, Any] = {}
        self.pli: torch.Tensor | None = None
        self.lay: Any = None
        self.ple = int(getattr(text, "hidden_size_per_layer_input", 0) or 0)
        if self.ple:
            table = text.embed_tokens_per_layer
            self.ple_embed = table.weight.detach()
            self.ple_embed_scale = table.embed_scale.detach().to(self.ple_embed.dtype)
            self.ple_w = check_bias_free(text.per_layer_model_projection).weight.detach()
            self.ple_scales = (float(text.per_layer_model_projection_scale), float(text.per_layer_input_scale))
            self.w_ple = _w(text.per_layer_projection_norm)
        self.layers = [_Gemma4Layer(i, layer, loras, self) for i, layer in enumerate(text.layers)]
        for kind in {layer.kind for layer in self.layers if layer.shared}:
            source = max(layer.idx for layer in self.layers if layer.kind == kind and not layer.shared)
            if not text.layers[source].self_attn.store_full_length_kv:
                raise ValueError(f"layer {source} does not publish shared KV for {kind}")
            self.layers[source].store = True

    def rotary(self, kind: str, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (kind, length, dtype)
        if key not in self._rotary:
            freq = self.freqs[kind].to(self.device)
            f = torch.arange(length, device=self.device).float()[:, None] * freq[None, :]
            emb = torch.cat((f, f), dim=-1)
            self._rotary[key] = (emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous())
        return self._rotary[key]

    def ones(self, n: int) -> torch.Tensor:
        if n not in self._ones:
            self._ones[n] = torch.ones(n, dtype=torch.float32, device=self.device)
        return self._ones[n]

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        x: torch.Tensor = self.embed.index_select(0, ids) * self.embed_scale
        if self.ple:
            proj_scale, in_scale = self.ple_scales
            proj = torch.mm(x, self.ple_w.t()) * proj_scale
            proj = ops.rms_fwd(proj.view(-1, self.ple), self.w_ple, self.eps)[0].view(ids.shape[0], -1)
            self.pli = (proj + self.ple_embed.index_select(0, ids) * self.ple_embed_scale) * in_scale
        return x

    def hidden(self, batch: FusedBatch, train: bool = False) -> tuple[torch.Tensor, list[Any]]:
        self.kv, self.kv_grad, self.lay = {}, {}, layout_of(batch)
        return super().hidden(batch, train)

    def decoder(self, n: int, total: int, comp: torch.Tensor | None) -> Any:
        from ..decode import Gemma4Decoder

        return Gemma4Decoder(self, n, total, comp)
