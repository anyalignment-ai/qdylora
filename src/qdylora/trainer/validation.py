"""Paired holdout validation (base-anchored ratio estimator) and multi-rank canary generation."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from ..data.rows import TrainRow, inner_model
from ..peft.checkpoint_io import atomic_json
from ..peft.gate import RankGate

ORDER_KEY = "qdylora-holdout-order-v1"
DEFAULT_SYSTEM = "You are a helpful assistant."
Scorer = Callable[[list[TrainRow], int], list[float]]


def ordered_holdout(val_rows: Sequence[TrainRow]) -> list[TrainRow]:
    return sorted(val_rows, key=lambda r: hashlib.sha256(f"{ORDER_KEY}/{r.id}".encode()).hexdigest())


def ratio(num: Sequence[float], weight: Sequence[float]) -> float:
    total = float(sum(weight))
    return float(sum(num)) / total if total else float("nan")


def ratio_se(num: Sequence[float], weight: Sequence[float], population: int) -> float:
    n = len(num)
    if n < 2 or n >= population:
        return 0.0
    r = ratio(num, weight)
    resid = [a - r * w for a, w in zip(num, weight, strict=True)]
    mean = sum(resid) / n
    var = sum((e - mean) ** 2 for e in resid) / (n - 1)
    return math.sqrt((1 - n / population) * var / n) / (sum(weight) / n)


def paired(a: dict[str, float], b: dict[str, float], weight: dict[str, float], population: int) -> dict[str, Any]:
    ids = sorted(set(a) & set(b))
    diff, w = [a[i] - b[i] for i in ids], [weight[i] for i in ids]
    return {"rows": len(ids), "delta": ratio(diff, w), "se": ratio_se(diff, w, population)}


def base_cache_path(data: Path, base_identity: dict[str, Any], precision: str) -> Path:
    tag = hashlib.sha256(
        json.dumps(
            [base_identity.get("repo"), base_identity.get("revision"), base_identity.get("path"), precision]
        ).encode()
    )
    return data.with_name(data.name.removesuffix(".jsonl") + f".base-nll-{tag.hexdigest()[:12]}.json")


class PairedValidation:
    """Paired holdout NLL tracker comparing every check against cached full-holdout base NLL and prior checks."""

    def __init__(
        self,
        val_rows: Sequence[TrainRow],
        scorer: Scorer,
        *,
        check_rows: int,
        final_rows: int,
        check_levels: Sequence[int],
        final_levels: Sequence[int],
        base_path: Path,
        base_meta: dict[str, Any] | None = None,
    ) -> None:
        self.order = ordered_holdout(val_rows)
        self.population = len(self.order)
        self.scorer = scorer
        self.check_rows = self.order[: min(check_rows, self.population)]
        self.final_rows = self.order[: min(final_rows, self.population)] if final_rows else self.order
        self.check_levels, self.final_levels = tuple(check_levels), tuple(final_levels)
        self.weight = {r.id: float(r.target_weight) for r in self.order}
        self.base_path, self.base_meta = base_path, base_meta or {}
        self.base: dict[str, float] | None = self._load_base(base_path)
        self.prev: dict[int, dict[str, float]] = {}
        self.prev_step: int | None = None

    def _load_base(self, path: Path) -> dict[str, float] | None:
        if not path.exists():
            return None
        rows = dict(json.loads(path.read_text()).get("row_nll_sum", {}))
        return rows if set(rows) == {r.id for r in self.order} else None

    def ensure_base(self) -> dict[str, Any]:
        computed = self.base is None
        if computed:
            scores = self.scorer(self.order, 0)
            self.base = {r.id: s for r, s in zip(self.order, scores, strict=True)}
            atomic_json(
                self.base_path,
                {"order_key": ORDER_KEY, "rows": self.population, **self.base_meta, "row_nll_sum": self.base},
            )
        assert self.base is not None
        nll = ratio(list(self.base.values()), [self.weight[i] for i in self.base])
        return {"nll": nll, "rows": self.population, "computed": computed, "path": str(self.base_path)}

    def restore(self, rows_file: Path) -> None:
        if rows_file.exists():
            blob = json.loads(rows_file.read_text())
            self.prev = {int(r): v for r, v in blob["levels"].items()}
            self.prev_step = int(blob["step"])

    def check(self, step: int, is_last: bool, out_dir: Path | None = None) -> dict[int, dict[str, Any]]:
        rows = self.final_rows if is_last else self.check_rows
        levels = self.final_levels if is_last else self.check_levels
        w = [self.weight[r.id] for r in rows]
        base_full = (
            ratio(list(self.base.values()), [self.weight[i] for i in self.base]) if self.base is not None else None
        )
        out: dict[int, dict[str, Any]] = {}
        scored: dict[int, dict[str, float]] = {}
        for level in levels:
            scores = self.scorer(list(rows), level)
            cur = {r.id: s for r, s in zip(rows, scores, strict=True)}
            scored[level] = cur
            res: dict[str, Any] = {
                "rows": len(rows),
                "nll_raw": ratio(scores, w),
                "se_raw": ratio_se(scores, w, self.population),
            }
            if self.base is not None and base_full is not None:
                diff = [s - self.base[r.id] for r, s in zip(rows, scores, strict=True)]
                res["vs_base"], res["se"] = ratio(diff, w), ratio_se(diff, w, self.population)
                res["nll"] = base_full + res["vs_base"]
            else:
                res["nll"], res["se"] = res["nll_raw"], res["se_raw"]
            if level in self.prev:
                res["change"] = paired(cur, self.prev[level], self.weight, self.population) | {"since": self.prev_step}
            out[level] = res
        top = max(levels)
        for level in levels:
            if level != top:
                out[level]["gap_to_top"] = paired(scored[level], scored[top], self.weight, self.population) | {
                    "top": top
                }
        for level, cur in scored.items():
            self.prev[level] = cur
        self.prev_step = step
        if out_dir is not None:
            atomic_json(
                out_dir / "heldout_rows.json",
                {"step": step, "order_key": ORDER_KEY, "population": self.population, "levels": scored},
            )
        return out


def load_canary(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _canary_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    msgs = [m for m in item["messages"] if m["role"] != "system"]
    return [{"role": "system", "content": DEFAULT_SYSTEM}, *msgs]


def _stop_ids(tok: Any, model_eos: Any) -> list[int]:
    ids: set[int] = set()
    for special in ("<|im_end|>", "<turn|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", None):
            ids.add(tid)
    for e in model_eos if isinstance(model_eos, list) else [model_eos]:
        if e is not None:
            ids.add(int(e))
    return sorted(ids) or [0]


def _canary_texts(tok: Any, items: list[dict[str, Any]]) -> list[str]:
    out = []
    for it in items:
        try:
            t = tok.apply_chat_template(
                _canary_messages(it), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            t = tok.apply_chat_template(_canary_messages(it), tokenize=False, add_generation_prompt=True)
        out.append(str(t))
    return out


def canary_prompts(tok: Any, items: list[dict[str, Any]], model_eos: Any) -> tuple[list[list[int]], list[int]]:
    prompts = [[int(x) for x in tok(t, add_special_tokens=False)["input_ids"]] for t in _canary_texts(tok, items)]
    return prompts, _stop_ids(tok, model_eos)


def write_canary(
    results: list[dict[str, Any]], rank: int, out_dir: Path, seconds: float, max_new_tokens: int
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = out_dir / f"canary-r{rank}.completions.jsonl"
    with comp.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"id": r["id"], "response": r["response"]}, ensure_ascii=False) + "\n")
    n_tokens = sum(int(r["completion_tokens"]) for r in results)
    return {
        "rank": rank,
        "path": str(comp),
        "items": len(results),
        "seconds": seconds,
        "completion_tokens": n_tokens,
        "mean_completion_tokens": n_tokens / max(1, len(results)),
        "truncated": sum(r["finish_reason"] == "length" for r in results),
    }


def generate_canary_hf(
    model: Any,
    gate: RankGate,
    tok: Any,
    items: list[dict[str, Any]],
    rank: int,
    out_dir: Path,
    *,
    max_new_tokens: int,
    device: str,
    autocast: Any,
) -> dict[str, Any]:
    lm = inner_model(model)
    was_training = model.training
    model.eval()
    gate.set(rank)
    t0 = time.time()
    try:
        texts = _canary_texts(tok, items)
        tok.padding_side = "left"
        text_cfg = lm.config.get_text_config() if hasattr(lm.config, "get_text_config") else lm.config
        stops = _stop_ids(tok, lm.generation_config.eos_token_id or getattr(text_cfg, "eos_token_id", None))
        pad = tok.pad_token_id if isinstance(tok.pad_token_id, int) else stops[0]
        enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        width = max(len(e) for e in enc)
        ids = torch.full((len(enc), width), int(pad), dtype=torch.long)
        mask = torch.zeros((len(enc), width), dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, width - len(e) :] = torch.tensor(e)
            mask[j, width - len(e) :] = 1
        with torch.no_grad(), autocast:
            gen = lm.generate(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stops,
                pad_token_id=int(pad),
                use_cache=True,
            )
        results = []
        for j, it in enumerate(items):
            new = gen[j, width:].tolist()
            cut = next((k for k, tok_id in enumerate(new) if tok_id in stops), None)
            body = new if cut is None else new[:cut]
            results.append(
                {
                    "id": str(it["id"]),
                    "response": tok.decode(body, skip_special_tokens=True).strip(),
                    "completion_tokens": len(body),
                    "finish_reason": "stop" if cut is not None else "length",
                }
            )
    finally:
        gate.set(gate.max_rank)
        model.train(was_training)
    return write_canary(results, rank, out_dir, time.time() - t0, max_new_tokens)
