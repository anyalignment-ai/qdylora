"""Training engines: universal GPU/CPU ``HfEngine`` and high-throughput quantized ``FusedEngine``."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import torch

from ..data.rows import TrainRow, backbone_and_head, collate, inner_model, microbatches, nll_sum, soft_cap
from ..fused.data import computed_tokens, fused_collate, plan_microbatches
from ..fused.decode import greedy
from ..fused.registry import FusedOptions, get_fused_model_cls
from ..peft.checkpoint_io import require_finite_scalar
from ..peft.gate import RankGate
from ..peft.optim import MaskedAdamW
from .validation import canary_prompts, generate_canary_hf, write_canary


class Engine(Protocol):
    name: str
    effective_precision: str

    def train_step(self, opt: MaskedAdamW, rows: list[TrainRow], b: int, active: torch.Tensor, lr: float) -> Any: ...

    def evaluate(self, rows: list[TrainRow], levels: tuple[int, ...]) -> dict[int, float]: ...

    def score_rows(self, rows: list[TrainRow], rank: int) -> list[float]: ...

    def answer(
        self, tok: Any, items: list[dict[str, Any]], ranks: list[int], out_dir: Path, max_new_tokens: int
    ) -> list[dict[str, Any]]: ...


@contextmanager
def _autocast(device: str, model: Any = None) -> Iterator[None]:
    if device.startswith("cuda"):
        from peft.helpers import disable_input_dtype_casting

        with disable_input_dtype_casting(model, active=model is not None), torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    else:
        with torch.autocast("cpu", enabled=False):
            yield


def set_gradient_checkpointing(model: Any, enabled: bool) -> None:
    lm = inner_model(model)
    if hasattr(lm, "is_activation_checkpointing"):
        if enabled != lm.is_activation_checkpointing:
            if enabled:
                lm.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                lm.activation_checkpointing_disable()
        return
    if not hasattr(lm, "is_gradient_checkpointing"):
        return
    if enabled != lm.is_gradient_checkpointing:
        if enabled:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            lm.gradient_checkpointing_disable()


def _levels(score: Any, rows: list[TrainRow], levels: tuple[int, ...]) -> dict[int, float]:
    weight = float(sum(r.target_weight for r in rows))
    return {r: (sum(score(rows, r)) / weight if weight else float("nan")) for r in levels}


class HfEngine:
    """Universal Hugging Face + PEFT nested-rank engine (runs on any CausalLM/ConditionalLM on GPU or CPU)."""

    name = "hf"

    def __init__(self, model: Any, gate: RankGate, cfg: Any, device: str) -> None:
        self.model, self.gate, self.cfg, self.device = model, gate, cfg, device
        self.effective_precision = "bf16" if device.startswith("cuda") else "fp32"
        if cfg.gradient_checkpointing:
            set_gradient_checkpointing(model, True)

    def train_step(
        self, opt: MaskedAdamW, rows: list[TrainRow], b: int, active: torch.Tensor, lr: float
    ) -> dict[str, Any]:
        cfg = self.cfg
        self.gate.set(b)
        total_w = float(sum(r.target_weight for r in rows))
        acc = 0.0
        mbs = microbatches(rows, cfg.microbatch_tokens)
        computed = 0
        for mb in mbs:
            batch = collate(mb, self.device)
            computed += int(batch.input_ids.numel())
            if cfg.checkpoint_tokens is not None:
                set_gradient_checkpointing(
                    self.model, cfg.gradient_checkpointing and batch.input_ids.numel() > cfg.checkpoint_tokens
                )
            with _autocast(self.device, self.model):
                part = nll_sum(self.model, batch, cfg.loss_chunk)
                part_val = float(part.detach())
                require_finite_scalar(part_val, f"microbatch loss at rank {b}")
                (part / total_w).backward()
            acc += part_val
        norm = opt.step(active, lr)
        opt.zero_grad()
        return {
            "nll": acc / total_w,
            "target_tokens": total_w,
            "microbatches": len(mbs),
            "grad_norm": norm,
            "computed_tokens": computed,
        }

    def score_rows(self, rows: list[TrainRow], rank: int) -> list[float]:
        cfg = self.cfg
        backbone, head, cap = backbone_and_head(self.model)
        out = dict.fromkeys((r.id for r in rows), 0.0)
        was_training = self.model.training
        self.model.eval()
        self.gate.set(rank or self.gate.max_rank)
        try:
            with torch.no_grad(), _autocast(self.device, self.model):
                for mb in microbatches(rows, cfg.eval_microbatch_tokens or cfg.microbatch_tokens):
                    batch = collate(mb, self.device)
                    kwargs = {"input_ids": batch.input_ids, "attention_mask": batch.attention_mask, "use_cache": False}
                    if rank:
                        h = backbone(**kwargs).last_hidden_state
                    else:
                        with self.model.disable_adapter():
                            h = backbone(**kwargs).last_hidden_state
                    sel = batch.weights > 0
                    hs, ts, ws = h[sel], batch.targets[sel], batch.weights[sel]
                    row_idx = torch.arange(len(mb), device=h.device)[:, None].expand_as(batch.weights)[sel]
                    acc = torch.zeros(len(mb), dtype=torch.float64, device=h.device)
                    for i in range(0, hs.shape[0], cfg.loss_chunk):
                        logits = soft_cap((hs[i : i + cfg.loss_chunk] @ head.T.to(hs.dtype)).float(), cap)
                        picked = logits.gather(-1, ts[i : i + cfg.loss_chunk, None]).squeeze(-1)
                        nll = (torch.logsumexp(logits, dim=-1) - picked) * ws[i : i + cfg.loss_chunk]
                        acc.index_add_(0, row_idx[i : i + cfg.loss_chunk], nll.double())
                    for r, v in zip(mb, acc.tolist(), strict=True):
                        out[r.id] = v
        finally:
            self.gate.set(self.gate.max_rank)
            self.model.train(was_training)
        return [out[r.id] for r in rows]

    def evaluate(self, rows: list[TrainRow], levels: tuple[int, ...]) -> dict[int, float]:
        return _levels(self.score_rows, rows, levels)

    def answer(
        self, tok: Any, items: list[dict[str, Any]], ranks: list[int], out_dir: Path, max_new_tokens: int
    ) -> list[dict[str, Any]]:
        return [
            generate_canary_hf(
                self.model,
                self.gate,
                tok,
                items,
                r,
                out_dir,
                max_new_tokens=max_new_tokens,
                device=self.device,
                autocast=_autocast(self.device, self.model),
            )
            for r in ranks
        ]


class FusedEngine:
    """High-throughput fused manual-backward engine with NVFP4 / FP8 / BF16 base GEMMs."""

    name = "fused"

    def __init__(self, model: Any, gate: RankGate, cfg: Any, device: str) -> None:
        self.cfg, self.device, self.gate = cfg, device, gate
        self.hf = inner_model(model)
        cls = get_fused_model_cls(self.hf)
        if cls is None:
            raise ValueError(
                f"No FusedModelBase registered for model_type={getattr(self.hf.config, 'model_type', None)!r}; "
                "use engine='auto' or engine='hf', or register a FusedModelBase via @register_fused_model."
            )
        self.fused = cls(
            model,
            gate,
            FusedOptions(
                precision=cfg.base_precision,
                keep_base=cfg.keep_bf16_base,
                emulate=cfg.emulate_quantized,
                nvfp4_headroom=cfg.nvfp4_headroom,
                loss_chunk=cfg.loss_chunk,
                recompute_tokens=cfg.recompute_tokens,
            ),
        )
        self.effective_precision = self.fused.effective_precision

    def train_step(
        self, opt: MaskedAdamW, rows: list[TrainRow], b: int, active: torch.Tensor, lr: float
    ) -> dict[str, Any]:
        cfg, fused = self.cfg, self.fused
        fused.set_rank(b, train=True)
        total_w = float(sum(r.target_weight for r in rows))
        mbs = plan_microbatches(rows, cfg.microbatch_tokens, cfg.layout, cfg.length_grid)
        acc = torch.zeros((), dtype=torch.float32, device=fused.device)
        for mb in mbs:
            batch = fused_collate(mb, self.device, cfg.layout, cfg.length_grid)
            acc += fused.accumulate(batch, total_w)
        fused.flush()
        norm = opt.step(active, lr)
        opt.zero_grad()
        return {
            "nll": float(acc) / total_w,
            "target_tokens": total_w,
            "microbatches": len(mbs),
            "grad_norm": norm,
            "computed_tokens": sum(computed_tokens(mb, cfg.layout, cfg.length_grid) for mb in mbs),
        }

    def score_rows(self, rows: list[TrainRow], rank: int) -> list[float]:
        cfg, fused = self.cfg, self.fused
        fused.set_rank(rank, train=False)
        budget = cfg.eval_microbatch_tokens or cfg.microbatch_tokens
        out: dict[str, float] = {}
        pending = []
        for mb in plan_microbatches(rows, budget, cfg.layout, cfg.length_grid):
            batch = fused_collate(mb, self.device, cfg.layout, cfg.length_grid)
            pending.append((mb, fused.nll_rows(batch)))
        for mb, scores in pending:
            for r, v in zip(mb, scores.tolist(), strict=True):
                out[r.id] = v
        return [out[r.id] for r in rows]

    def evaluate(self, rows: list[TrainRow], levels: tuple[int, ...]) -> dict[int, float]:
        return _levels(self.score_rows, rows, levels)

    def answer(
        self, tok: Any, items: list[dict[str, Any]], ranks: list[int], out_dir: Path, max_new_tokens: int
    ) -> list[dict[str, Any]]:
        text_cfg = self.hf.config.get_text_config() if hasattr(self.hf.config, "get_text_config") else self.hf.config
        eos = self.hf.generation_config.eos_token_id or getattr(text_cfg, "eos_token_id", None)
        prompts, stops = canary_prompts(tok, items, eos)
        t0 = time.time()
        res = greedy(
            self.fused,
            [p for _ in ranks for p in prompts],
            [r for r in ranks for _ in prompts],
            max_new_tokens=max_new_tokens,
            stop_ids=stops,
            suppress_ids=getattr(self.hf.generation_config, "suppress_tokens", None),
        )
        seconds = time.time() - t0
        out = []
        for j, r in enumerate(ranks):
            rows_out = [
                {
                    "id": str(it["id"]),
                    "response": tok.decode(x["tokens"], skip_special_tokens=True).strip(),
                    "completion_tokens": len(x["tokens"]),
                    "finish_reason": x["finish_reason"],
                }
                for it, x in zip(items, res[j * len(items) : (j + 1) * len(items)], strict=True)
            ]
            out.append(write_canary(rows_out, r, out_dir, seconds / len(ranks), max_new_tokens))
        return out


def build_engine(cfg: Any, model: Any, gate: RankGate, device: str) -> Engine:
    """Instantiate ``FusedEngine`` or ``HfEngine`` (auto-selecting ``FusedEngine`` when registered)."""
    if cfg.engine == "hf":
        return HfEngine(model, gate, cfg, device)
    if cfg.engine == "fused":
        return FusedEngine(model, gate, cfg, device)
    if get_fused_model_cls(inner_model(model)) is not None:
        return FusedEngine(model, gate, cfg, device)
    return HfEngine(model, gate, cfg, device)
