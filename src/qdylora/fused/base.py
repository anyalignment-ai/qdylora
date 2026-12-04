"""Base class for fused nested-rank LoRA models: shared embeddings, chunked CE head, and manual layer tape."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..peft.gate import RankGate
from . import ops
from .activation import LayerInput
from .data import FusedBatch
from .linear import QuantSites
from .registry import FusedOptions


def unwrap(model: Any) -> Any:
    """Return the underlying CausalLM / ConditionalGeneration model inside a ``PeftModel``."""
    base = getattr(model, "base_model", None)
    return base.model if base is not None and hasattr(base, "model") else model


def extract_text_backbone(lm: Any) -> tuple[Any, str]:
    """Return ``(text_model, layer_prefix)`` across multimodal and text-only Hugging Face CausalLMs."""
    inner = getattr(lm, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner.language_model, "model.language_model.layers."
    if inner is not None and hasattr(inner, "layers"):
        return inner, "model.layers."
    raise ValueError(f"Unsupported backbone layout on {type(lm).__name__}")


def check_bias_free(mod: Any) -> Any:
    lin = getattr(mod, "base_layer", mod)
    if getattr(lin, "bias", None) is not None:
        raise ValueError("Fused GroupLinear requires bias-free projections (use engine='hf' for biased linears)")
    return lin


def narrow(y: torch.Tensor, d: int) -> torch.Tensor:
    return y if y.shape[1] == d else y[:, :d].contiguous()


def widen(g: torch.Tensor, width: int) -> torch.Tensor:
    return g if g.shape[1] == width else F.pad(g, (0, width - g.shape[1]))


class FusedModelBase:
    """Shared base class for architecture-specific fused engines.

    Subclasses implement ``_build(lm, text, loras)`` to populate ``self.layers`` (each exposing ``groups``,
    ``fwd(x, batch, train)``, and ``bwd(g, tape, batch)``) and ``self.w1_final`` (final RMSNorm multiplier).
    """

    softcap: float = 0.0

    def __init__(self, model: Any, gate: RankGate, opts: FusedOptions | None = None) -> None:
        self.opts = opts or FusedOptions()
        lm = unwrap(model)
        text, self.layer_prefix = extract_text_backbone(lm)
        head_mod = getattr(lm, "lm_head", None) or lm.get_output_embeddings()
        self.embed = text.embed_tokens.weight.detach()
        self.head = head_mod.weight.detach()
        self.eps = float(text.config.rms_norm_eps)
        self.max_rank = gate.max_rank
        self.sites = QuantSites(self.opts.nvfp4_headroom, self.embed.device)
        self.layers: list[Any] = []
        self.w1_final: torch.Tensor
        self._build(lm, text, {m.name: m for m in gate.modules})
        self.groups = [g for layer in self.layers for g in layer.groups]
        found = sum(len(g.lora) for g in self.groups)
        if found != len(gate.modules):
            raise ValueError(f"{len(gate.modules) - found} LoRA modules were not mapped into fused groups")
        self.rank = 0

    def _build(self, lm: Any, text: Any, loras: dict[str, Any]) -> None:
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        dev: torch.device = self.embed.device
        return dev

    @property
    def effective_precision(self) -> str:
        return self.opts.linear(self.device).precision

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.embed.index_select(0, ids)
        return out

    def decoder(self, n: int, total: int, comp: torch.Tensor | None) -> Any:
        from .decode import BaseDecoder

        return BaseDecoder(self, n, total, comp)

    def set_rank(self, b: int, *, train: bool) -> None:
        if not (0 if not train else 1) <= b <= self.max_rank:
            raise ValueError(f"truncation rank {b} outside [{0 if not train else 1}, {self.max_rank}]")
        self.rank = b
        for g in self.groups:
            g.refresh(b, train=train)

    def hidden(self, batch: FusedBatch, train: bool = False) -> tuple[torch.Tensor, list[Any]]:
        x = self.embed_tokens(batch.ids)
        tapes = []
        threshold = self.opts.recompute_tokens
        recompute = train and threshold is not None and batch.computed > threshold
        for layer in self.layers:
            saved = LayerInput.capture(x) if recompute else None
            x, tape = layer.fwd(x, batch, train)
            tapes.append(saved if recompute else tape)
            del tape
        return x, tapes

    def _head(self, x: torch.Tensor, batch: FusedBatch, gscale: float, grad: bool) -> tuple[torch.Tensor, Any]:
        n, r = ops.rms_fwd(x, self.w1_final, self.eps)
        hs = n.index_select(0, batch.sup_idx)
        loss = torch.empty(hs.shape[0], dtype=torch.float32, device=x.device)
        ghs = torch.empty_like(hs) if grad else None
        step = self.opts.loss_chunk
        for i in range(0, hs.shape[0], step):
            logits = torch.mm(hs[i : i + step], self.head.t())
            loss[i : i + step] = ops.ce_rows(
                logits, batch.targets[i : i + step], batch.weights[i : i + step], gscale, grad, self.softcap
            )
            if grad:
                assert ghs is not None
                ghs[i : i + step] = torch.mm(logits, self.head)
        if not grad:
            return loss, None
        assert ghs is not None
        gn = torch.zeros_like(n)
        gn.index_copy_(0, batch.sup_idx, ghs)
        return loss, ops.rms_bwd(gn, x, self.w1_final, r)

    def accumulate(self, batch: FusedBatch, total_weight: float) -> torch.Tensor:
        with torch.no_grad():
            x, tapes = self.hidden(batch, train=True)
            loss, g = self._head(x, batch, 1.0 / total_weight, grad=True)
            del x
            for layer in reversed(self.layers):
                tape = tapes.pop()
                if isinstance(tape, LayerInput):
                    with tape.replay_rng(), self.sites.replay():
                        replayed, tape = layer.fwd(tape.x, batch, train=True)
                    del replayed
                g = layer.bwd(g, tape, batch)
                del tape
        return loss.sum()

    def flush(self) -> None:
        for g in self.groups:
            g.flush()
        self.sites.sync()

    def nll_rows(self, batch: FusedBatch) -> torch.Tensor:
        with torch.no_grad():
            x, _ = self.hidden(batch, train=False)
            loss, _ = self._head(x, batch, 0.0, grad=False)
            rows = torch.zeros(batch.n_rows, dtype=torch.float64, device=x.device)
            return rows.index_add_(0, batch.row_of, loss.double())

    def logits(self, batch: FusedBatch) -> torch.Tensor:
        with torch.no_grad():
            x, _ = self.hidden(batch, train=False)
            n, _ = ops.rms_fwd(x, self.w1_final, self.eps)
            return ops.soft_cap(torch.mm(n, self.head.t()), self.softcap)

    def memory(self) -> dict[str, float]:
        tot = {"bf16": 0, "quantized": 0}
        for g in self.groups:
            for k, v in g.nbytes().items():
                tot[k] += v
        return {k + "_gib": v / 2**30 for k, v in tot.items()}

    def quant_growth(self) -> float:
        return self.sites.growth
