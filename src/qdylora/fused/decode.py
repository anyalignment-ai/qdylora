"""Multi-rank batched greedy decoding on fused models (Qwen 3.5 GDN, Gemma 4 sliding/shared KV, Llama/Qwen 3)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import ops
from .base import FusedModelBase, narrow
from .models.gemma4 import rotate_full
from .models.qwen3_5 import rotate_partial

ATTN_BUCKET = 256


def _delta_step(
    state: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, hv, dk, dv = state.shape
    if state.is_cuda and ops.KERNELS:
        try:
            from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

            o, new = fused_recurrent_gated_delta_rule_fwd(
                q[:, None].contiguous(),
                k[:, None].contiguous(),
                v[:, None].contiguous(),
                g=g[:, None].contiguous(),
                beta=beta[:, None].contiguous(),
                scale=dk**-0.5,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            return o[:, 0], new
        except ImportError:
            pass
    qf, kf = q.float(), k.float()
    qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * dk**-0.5
    kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    rep = hv // q.shape[1]
    if rep > 1:
        qf, kf = qf.repeat_interleave(rep, dim=1), kf.repeat_interleave(rep, dim=1)
    flat = (state * g.float().exp()[..., None, None]).view(n * hv, dk, dv)
    mem = torch.bmm(kf.reshape(-1, 1, dk), flat)
    delta = (v.float().reshape(-1, 1, dv) - mem) * beta.float().reshape(-1, 1, 1)
    flat = torch.baddbmm(flat, kf.reshape(-1, dk, 1), delta)
    return torch.bmm(qf.reshape(-1, 1, dk), flat).view(n, hv, dv), flat.view(n, hv, dk, dv)


class BaseDecoder:
    """KV + recurrent GDN decode state for Qwen 3.5/3.8 and Llama/Mistral/Qwen 3."""

    def __init__(self, fused: Any, n: int, total: int, comp: torch.Tensor | None) -> None:
        self.fused, self.total, self.comp = fused, total, comp
        dev, dtype = fused.device, fused.embed.dtype
        self.state: list[dict[str, torch.Tensor]] = []
        for layer in fused.layers:
            if getattr(layer, "gdn", False):
                taps, channels = layer.conv_w.shape[1], layer.conv_w.shape[0]
                self.state.append(
                    {
                        "conv": torch.zeros(n, taps - 1, channels, dtype=dtype, device=dev),
                        "s": torch.zeros(n, layer.hv, layer.dk, layer.dv, dtype=torch.float32, device=dev),
                    }
                )
            else:
                shape = (n, layer.kv, total, layer.hd)
                self.state.append(
                    {"k": torch.zeros(shape, dtype=dtype, device=dev), "v": torch.zeros(shape, dtype=dtype, device=dev)}
                )
        self._masks: dict[int, torch.Tensor] = {}

    def keep(self, idx: torch.Tensor) -> None:
        self.state = [{k: v.index_select(0, idx) for k, v in st.items()} for st in self.state]
        if self.comp is not None:
            self.comp = self.comp.index_select(0, idx)
        self._masks.clear()

    def mask(self, group: Any) -> torch.Tensor | None:
        if self.comp is None or not group.lora:
            return None
        n = len(group.lora)
        if n not in self._masks:
            self._masks[n] = self.comp.repeat(1, n)
        return self._masks[n]

    def _out(self, group: Any, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        precision = group.precision(False)
        if group.w is not None and group.width == x.shape[1] and precision == "bf16":
            return group.fwd(h, precision, self.mask(group), residual=x)[0]  # type: ignore[no-any-return]
        return narrow(group.fwd(h, precision, self.mask(group))[0], x.shape[1]).add_(x)

    def step(self, x: torch.Tensor, t: int) -> torch.Tensor:
        fused, eps = self.fused, self.fused.eps
        n = x.shape[0]
        fast = ops.fast(x)
        for layer, st in zip(fused.layers, self.state, strict=True):
            h, _ = ops.rms_fwd(x, layer.w1_in, eps)
            y, _ = layer.mix_in.fwd(h, layer.mix_in.precision(False), self.mask(layer.mix_in))
            if getattr(layer, "gdn", False):
                yqkv, yz, yba = layer._views(y)
                kd, vd, hv = layer.hk * layer.dk, layer.hv * layer.dv, layer.hv
                if fast:
                    from . import kernels as K

                    q, k, v, beta, g = K.gdn_step(yqkv, st["conv"], layer.conv_w, yba, layer.a_exp, layer.dt_bias, kd)
                else:
                    hist = torch.cat((st["conv"], yqkv[:, None]), dim=1)
                    st["conv"] = hist[:, 1:]
                    qkv = F.silu((hist.float() * layer.conv_w.t()).sum(dim=1)).to(x.dtype)
                    q, k, v = qkv.split((kd, kd, vd), dim=1)
                    beta = torch.sigmoid(yba[:, :hv])
                    g = -layer.a_exp * F.softplus(yba[:, hv:].float() + layer.dt_bias)
                o, st["s"] = _delta_step(
                    st["s"],
                    q.reshape(n, layer.hk, layer.dk),
                    k.reshape(n, layer.hk, layer.dk),
                    v.reshape(n, hv, layer.dv),
                    g,
                    beta,
                )
                if fast:
                    core, _ = K.gated_fwd(o.reshape(n, vd), yz, layer.gn_w, eps, layer.dv)
                else:
                    core = ops.gated_norm(o.reshape(n, vd).to(x.dtype), yz, layer.gn_w, eps, layer.dv)
            else:
                yq, yk, yv = layer._views(y)
                heads, kv, hd = layer.heads, layer.kv, layer.hd
                has_gate = getattr(layer, "has_out_gate", True)
                if has_gate:
                    qg = yq.reshape(n, heads, 2 * hd)
                    query, gate = qg[..., :hd], qg[..., hd:]
                else:
                    query, gate = yq.reshape(n, heads, hd), None
                if layer.wq1 is not None and layer.wk1 is not None:
                    query = ops.rms_norm(query.reshape(-1, hd), layer.wq1, eps).view(n, heads, hd)
                    key = ops.rms_norm(yk.reshape(-1, hd), layer.wk1, eps).view(n, kv, hd)
                else:
                    key = yk.reshape(n, kv, hd)
                cos, sin = fused.rot(self.total, x.dtype)
                query = rotate_partial(query, cos[0, 0, t], sin[0, 0, t])
                key = rotate_partial(key, cos[0, 0, t], sin[0, 0, t])
                st["k"][:, :, t] = key
                st["v"][:, :, t] = yv.reshape(n, kv, hd)
                span = min(self.total, -(-(t + 1) // ATTN_BUCKET) * ATTN_BUCKET)
                at = torch.arange(span, device=x.device)
                window = getattr(layer, "window", 0)
                seen = (at <= t) & (at > t - window) if window else (at <= t)
                att = F.scaled_dot_product_attention(
                    query.reshape(n, kv, heads // kv, hd),
                    st["k"][:, :, :span],
                    st["v"][:, :, :span],
                    attn_mask=seen[None, :],
                )
                core = att.reshape(n, heads * hd)
                if gate is not None:
                    core = core * torch.sigmoid(gate.reshape(n, heads * hd))
            x = self._out(layer.mix_out, core, x)
            h, _ = ops.rms_fwd(x, layer.w1_mlp, eps)
            gu, _ = layer.mlp_in.fwd(h, layer.mlp_in.precision(False), self.mask(layer.mlp_in))
            mid = ops.swiglu_fwd(
                gu[:, : layer.mid], gu[:, layer.mid : 2 * layer.mid], gelu=getattr(layer, "gelu", False)
            )
            x = self._out(layer.mlp_out, mid, x)
        h, _ = ops.rms_fwd(x, fused.w1_final, eps)
        return torch.mm(h, fused.head.t())


class Gemma4Decoder(BaseDecoder):
    """Per-token KV-cache decoder for Gemma 4 (supporting shared KV layers, sliding window, and MoE tail)."""

    def __init__(self, fused: Any, n: int, total: int, comp: torch.Tensor | None) -> None:
        self.fused, self.total, self.comp = fused, total, comp
        dev, dtype = fused.device, fused.embed.dtype
        self.state: list[dict[str, torch.Tensor]] = []
        source: dict[str, int] = {}
        for layer in fused.layers:
            if layer.shared:
                self.state.append(self.state[source[layer.kind]])
                continue
            shape = (n, layer.kv, total, layer.hd)
            self.state.append(
                {"k": torch.zeros(shape, dtype=dtype, device=dev), "v": torch.zeros(shape, dtype=dtype, device=dev)}
            )
            if layer.store:
                source[layer.kind] = layer.idx
        self._masks: dict[int, torch.Tensor] = {}

    def keep(self, idx: torch.Tensor) -> None:
        kept: dict[int, dict[str, torch.Tensor]] = {}
        for st in self.state:
            if id(st) not in kept:
                kept[id(st)] = {k: v.index_select(0, idx) for k, v in st.items()}
        self.state = [kept[id(st)] for st in self.state]
        if self.comp is not None:
            self.comp = self.comp.index_select(0, idx)
        self._masks.clear()

    def step(self, x: torch.Tensor, t: int) -> torch.Tensor:
        fused = self.fused
        eps = fused.eps
        n = x.shape[0]
        span = min(self.total, -(-(t + 1) // ATTN_BUCKET) * ATTN_BUCKET)
        at = torch.arange(span, device=x.device)
        for layer, st in zip(fused.layers, self.state, strict=True):
            hd, heads = layer.hd, layer.heads
            h, _ = ops.rms_fwd(x, layer.w_in, eps)
            y, _ = layer.mix_in.fwd(h, layer.mix_in.precision(False), self.mask(layer.mix_in))
            views = layer._views(y)
            cos, sin = fused.rotary(layer.kind, self.total, x.dtype)
            cos_t, sin_t = cos[t], sin[t]
            query = rotate_full(ops.rms_norm(views[0].reshape(-1, hd), layer.wq, eps).view(n, heads, hd), cos_t, sin_t)
            if not layer.shared:
                yk = views[1].reshape(-1, hd)
                yv = views[2].reshape(-1, hd) if layer.has_v else yk
                st["k"][:, :, t] = rotate_full(ops.rms_norm(yk, layer.wk, eps).view(n, layer.kv, hd), cos_t, sin_t)
                st["v"][:, :, t] = ops.rms_norm(yv, fused.ones(hd), eps).view(n, layer.kv, hd)
            kv = st["k"].shape[1]
            seen = (at <= t) & (at > t - layer.window) if layer.window else at <= t
            att = F.scaled_dot_product_attention(
                query.reshape(n, kv, heads // kv, hd),
                st["k"][:, :, :span],
                st["v"][:, :, :span],
                attn_mask=seen[None, :],
                scale=1.0,
            )
            o = layer.mix_out.fwd(att.reshape(n, heads * hd), layer.mix_out.precision(False), self.mask(layer.mix_out))
            x = layer.tail(ops.rms_fwd(narrow(o[0], x.shape[1]), layer.w_att, eps)[0].add_(x), self.mask)
        h, _ = ops.rms_fwd(x, fused.w1_final, eps)
        return torch.mm(h, fused.head.t())


def greedy(
    fused: FusedModelBase,
    prompts: list[list[int]],
    ranks: list[int],
    *,
    max_new_tokens: int,
    stop_ids: list[int],
    check_every: int = 8,
    suppress_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Decode each prompt greedily at its own prefix rank in a single multi-rank batch."""
    if len(prompts) != len(ranks) or not prompts or min(len(p) for p in prompts) < 1:
        raise ValueError("one rank per non-empty prompt required")
    dev, dtype = fused.device, fused.embed.dtype
    n, top = len(prompts), max(ranks)
    fused.set_rank(top, train=False)
    lens = torch.tensor([len(p) for p in prompts], device=dev)
    width = int(lens.max())
    padded = torch.zeros(n, width, dtype=torch.long)
    for i, p in enumerate(prompts):
        padded[i, : len(p)] = torch.tensor(p)
    padded = padded.to(dev)
    comp = None
    if any(r != top for r in ranks):
        comp = (torch.arange(top, device=dev)[None, :] < torch.tensor(ranks, device=dev)[:, None]).to(dtype)
    total = width + max_new_tokens
    stops = torch.tensor(sorted(set(stop_ids)), device=dev)
    banned = torch.tensor(sorted(set(suppress_ids)), device=dev) if suppress_ids else None
    outs = torch.zeros(n, total, dtype=torch.long, device=dev)
    with torch.no_grad():
        dec = fused.decoder(n, total, comp)
        alive = torch.arange(n, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        prev = padded[:, 0]
        steps = 0
        for t in range(total - 1):
            inp = torch.where(t < lens, padded[:, min(t, width - 1)], prev)
            logits = dec.step(fused.embed_tokens(inp), t)
            if banned is not None:
                logits.index_fill_(1, banned, float("-inf"))
            nxt = logits.argmax(dim=-1)
            outs[alive, t] = nxt
            emitted = t - (lens - 1)
            done = done | ((emitted >= 0) & torch.isin(nxt, stops)) | (emitted + 1 >= max_new_tokens)
            prev = nxt
            steps = t + 1
            if steps % check_every == 0:
                live = (~done).nonzero().flatten()
                if live.numel() == 0:
                    break
                if live.numel() <= 0.75 * done.numel():
                    dec.keep(live)
                    alive, lens, padded = alive[live], lens[live], padded[live]
                    done, prev = done[live], prev[live]
    outs_cpu, stop_set = outs.cpu().tolist(), set(stop_ids)
    results = []
    for i, p in enumerate(prompts):
        new = outs_cpu[i][len(p) - 1 : len(p) - 1 + max_new_tokens]
        new = new[: max(0, steps - (len(p) - 1))]
        cut = next((j for j, tok in enumerate(new) if tok in stop_set), None)
        results.append(
            {
                "tokens": new if cut is None else new[:cut],
                "finish_reason": "stop" if cut is not None else "length",
                "steps": steps,
            }
        )
    return results
