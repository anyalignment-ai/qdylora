"""Tokenized SFT rows, padded batch collation, and reference NLL evaluation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class TrainRow:
    """One rendered SFT training sequence (prompt weight 0, supervised completion weight > 0)."""

    id: str
    tokens: list[int]
    weights: list[float]

    @property
    def model_input_len(self) -> int:
        return len(self.tokens) - 1

    @property
    def target_weight(self) -> float:
        return float(sum(self.weights[1:]))


def load_rendered(path: Path, max_tokens: int = 16384) -> tuple[list[TrainRow], dict[str, Any]]:
    """Read a rendered JSONL (and its optional ``.manifest.json``) into ``TrainRow`` records."""
    path = Path(path)
    manifest_path = path.with_name(path.name.removesuffix(".jsonl") + ".manifest.json")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    rows: list[TrainRow] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            tokens = [int(t) for t in raw["tokens"]]
            weights = [float(w) for w in raw["weights"]]
            if len(tokens) != len(weights) or len(tokens) < 2:
                raise ValueError(f"{path}:{line_no}: tokens and weights must have equal length >= 2")
            if len(tokens) > max_tokens:
                raise ValueError(f"{path}:{line_no}: row {raw.get('id')} has {len(tokens)} tokens > {max_tokens}")
            if sum(weights[1:]) <= 0:
                raise ValueError(f"{path}:{line_no}: row {raw.get('id')} has zero supervised target weight")
            rows.append(TrainRow(str(raw["id"]), tokens, weights))
    if not rows:
        raise ValueError(f"{path}: dataset contains zero rows")
    return rows, manifest


def split_rows(rows: list[TrainRow], val_fraction: float, seed: int) -> tuple[list[TrainRow], list[TrainRow]]:
    """Deterministic train/validation split; ``val_fraction = 0`` keeps all rows in training."""
    if not 0.0 <= val_fraction < 0.5:
        raise ValueError("val_fraction must be in [0, 0.5)")
    n_val = round(len(rows) * val_fraction)
    if n_val == 0:
        return list(rows), []
    order = list(range(len(rows)))
    random.Random(f"qdylora-split-v1/val/{seed}").shuffle(order)
    chosen = set(order[:n_val])
    return [r for i, r in enumerate(rows) if i not in chosen], [rows[i] for i in sorted(chosen)]


def microbatches(rows: list[TrainRow], budget: int) -> list[list[TrainRow]]:
    """Longest-first greedy bin packing where ``longest_input * count <= budget``."""
    out: list[list[TrainRow]] = []
    cur: list[TrainRow] = []
    for r in sorted(rows, key=lambda r: (-r.model_input_len, r.id)):
        if cur and cur[0].model_input_len * (len(cur) + 1) > budget:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


@dataclass
class Batch:
    input_ids: torch.Tensor  # (n, L) long, right-padded with 0
    attention_mask: torch.Tensor  # (n, L) long
    targets: torch.Tensor  # (n, L) long
    weights: torch.Tensor  # (n, L) float32, 0 on padding and prompt
    tokens: int  # real input tokens

    @property
    def target_weight(self) -> float:
        return float(self.weights.sum())


def collate(rows: list[TrainRow], device: str | torch.device = "cpu") -> Batch:
    n, length = len(rows), max(r.model_input_len for r in rows)
    ids = torch.zeros(n, length, dtype=torch.long)
    mask = torch.zeros(n, length, dtype=torch.long)
    tgt = torch.zeros(n, length, dtype=torch.long)
    w = torch.zeros(n, length, dtype=torch.float32)
    for i, r in enumerate(rows):
        k = r.model_input_len
        ids[i, :k] = torch.tensor(r.tokens[:-1])
        tgt[i, :k] = torch.tensor(r.tokens[1:])
        w[i, :k] = torch.tensor(r.weights[1:], dtype=torch.float32)
        mask[i, :k] = 1
    return Batch(ids.to(device), mask.to(device), tgt.to(device), w.to(device), sum(r.model_input_len for r in rows))


def soft_cap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(logits / cap) * cap if cap else logits


def logit_cap(lm: Any) -> float:
    text_cfg = lm.config.get_text_config() if hasattr(lm.config, "get_text_config") else lm.config
    return float(getattr(text_cfg, "final_logit_softcapping", None) or 0.0)


def inner_model(peft_model: Any) -> Any:
    """Return the causal/conditional language model underneath a ``PeftModel``."""
    base = getattr(peft_model, "base_model", None)
    return base.model if base is not None and hasattr(base, "model") else peft_model


def backbone_and_head(peft_model: Any) -> tuple[Any, torch.Tensor, float]:
    """Extract ``(backbone_module, lm_head_weight, final_logit_softcapping)`` across HF causal/multimodal LMs."""
    lm = inner_model(peft_model)
    backbone = getattr(lm, "model", None) or getattr(lm, "transformer", None)
    if backbone is None:
        raise ValueError(f"Unsupported HF model wrapper {type(lm).__name__}: expected .model or .transformer")
    head_mod = getattr(lm, "lm_head", None) or lm.get_output_embeddings()
    return backbone, head_mod.weight, logit_cap(lm)


def _chunk_nll(h: torch.Tensor, t: torch.Tensor, w: torch.Tensor, head: torch.Tensor, cap: float = 0.0) -> torch.Tensor:
    logits = soft_cap((h @ head.T.to(h.dtype)).float(), cap)
    picked = logits.gather(-1, t[:, None]).squeeze(-1)
    return ((torch.logsumexp(logits, dim=-1) - picked) * w).sum()


def nll_sum(peft_model: Any, batch: Batch, chunk: int = 2048) -> torch.Tensor:
    """Compute ``sum(w * nll)`` over supervised positions in checkpointed chunks (never materializes full logits)."""
    backbone, head, cap = backbone_and_head(peft_model)
    hidden = backbone(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
    h = hidden.last_hidden_state
    sel = batch.weights > 0
    hs, ts, ws = h[sel], batch.targets[sel], batch.weights[sel]
    total = torch.zeros((), dtype=torch.float32, device=h.device)
    for i in range(0, hs.shape[0], chunk):
        args = (hs[i : i + chunk], ts[i : i + chunk], ws[i : i + chunk], head, cap)
        part = checkpoint(_chunk_nll, *args, use_reentrant=False) if torch.is_grad_enabled() else _chunk_nll(*args)
        total = total + part
    return total


def reference_nll_sum(peft_model: Any, row: TrainRow) -> float:
    """Unpadded, unchunked full-logit NLL for a single row (for numerical unit tests)."""
    ids = torch.tensor([row.tokens[:-1]])
    with torch.no_grad():
        logits = peft_model(input_ids=ids, use_cache=False).logits[0].float()
    nll = torch.nn.functional.cross_entropy(logits, torch.tensor(row.tokens[1:]), reduction="none")
    return float((nll * torch.tensor(row.weights[1:], dtype=torch.float32)).sum())
