"""Microbatch planning and flat token collation (``padded`` and ``packed`` layouts) for the fused engine."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..data.rows import TrainRow

LAYOUTS = ("padded", "packed")


def _up(n: int, grid: int) -> int:
    return -(-n // grid) * grid


def plan_microbatches(rows: list[TrainRow], budget: int, layout: str = "padded", grid: int = 1) -> list[list[TrainRow]]:
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}")
    out: list[list[TrainRow]] = []
    cur: list[TrainRow] = []
    used = 0
    for r in sorted(rows, key=lambda r: (-r.model_input_len, r.id)):
        if layout == "packed":
            full = bool(cur) and used + r.model_input_len > budget
        else:
            full = bool(cur) and _up(cur[0].model_input_len, grid) * (len(cur) + 1) > budget
        if full:
            out.append(cur)
            cur, used = [], 0
        cur.append(r)
        used += r.model_input_len
    if cur:
        out.append(cur)
    return out


def computed_tokens(mb: list[TrainRow], layout: str, grid: int) -> int:
    if layout == "packed":
        return _up(sum(r.model_input_len for r in mb), grid)
    return len(mb) * _up(max(r.model_input_len for r in mb), grid)


@dataclass
class FusedBatch:
    ids: torch.Tensor
    pos: torch.Tensor
    shape: tuple[int, int] | None
    cu: torch.Tensor | None
    cu_cpu: torch.Tensor | None
    pad_idx: torch.Tensor | None
    unpad_idx: torch.Tensor | None
    sup_idx: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor
    row_of: torch.Tensor
    n_rows: int
    tokens: int
    target_weight: float
    lens: torch.Tensor | None = None

    @property
    def computed(self) -> int:
        return int(self.ids.numel())


def fused_collate(
    rows: list[TrainRow], device: str | torch.device = "cpu", layout: str = "padded", grid: int = 1, attn_grid: int = 64
) -> FusedBatch:
    lens = [r.model_input_len for r in rows]
    n, real = len(rows), sum(lens)
    packed = layout == "packed"
    width = _up(max(lens), grid)
    total = _up(real, grid) if packed else n * width
    ids = torch.zeros(total, dtype=torch.long)
    pos = torch.zeros(total, dtype=torch.int32)
    starts: list[int] = []
    sup, tgt, wts, row_of = [], [], [], []
    at = 0
    for i, r in enumerate(rows):
        k = lens[i]
        start = at if packed else i * width
        starts.append(start)
        ids[start : start + k] = torch.tensor(r.tokens[:-1])
        span = k if packed else width
        pos[start : start + span] = torch.arange(span, dtype=torch.int32)
        w = torch.tensor(r.weights[1:], dtype=torch.float32)
        j = w.nonzero().flatten()
        sup.append(start + j)
        tgt.append(torch.tensor(r.tokens[1:], dtype=torch.long)[j])
        wts.append(w[j])
        row_of.append(torch.full((j.numel(),), i, dtype=torch.long))
        at += k
    cu = pad_idx = unpad_idx = None
    if packed:
        bounds = [*starts, real] + ([total] if total > real else [])
        if total > real:
            pos[real:] = torch.arange(total - real, dtype=torch.int32)
        cu = torch.tensor(bounds, dtype=torch.long)
        lmax = _up(max(lens), attn_grid)
        slot = torch.arange(lmax)[None, :]
        length = torch.tensor(lens)[:, None]
        base = torch.tensor(starts)[:, None]
        pad_idx = torch.where(slot < length, base + slot, base)
        unpad_idx = torch.zeros(total, dtype=torch.long)
        for i, (start, k) in enumerate(zip(starts, lens, strict=True)):
            unpad_idx[start : start + k] = i * lmax + torch.arange(k)

    def dev(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.to(device)

    weights = torch.cat(wts)
    return FusedBatch(
        ids=ids.to(device),
        pos=pos.to(device),
        shape=None if packed else (n, width),
        cu=dev(cu),
        cu_cpu=cu,
        pad_idx=dev(pad_idx),
        unpad_idx=dev(unpad_idx),
        sup_idx=torch.cat(sup).to(device),
        targets=torch.cat(tgt).to(device),
        weights=weights.to(device),
        row_of=torch.cat(row_of).to(device),
        n_rows=n,
        tokens=real,
        target_weight=float(weights.sum()),
        lens=torch.tensor(lens, dtype=torch.int32).to(device) if packed else None,
    )


@dataclass
class Layout:
    b: int
    n: int
    tok: torch.Tensor
    lens: torch.Tensor
    live: torch.Tensor


def layout_of(batch: FusedBatch) -> Layout:
    dev = batch.ids.device
    if batch.shape is not None:
        b, n = batch.shape
        tok = torch.arange(b * n, device=dev)
        return Layout(
            b,
            n,
            tok,
            torch.full((b,), n, dtype=torch.int32, device=dev),
            torch.ones(b * n, dtype=torch.bool, device=dev),
        )
    assert batch.pad_idx is not None and batch.lens is not None
    b, n = batch.pad_idx.shape
    lens = batch.lens
    live = (torch.arange(n, device=dev)[None, :] < lens[:, None]).reshape(-1)
    return Layout(b, n, batch.pad_idx.reshape(-1).contiguous(), lens, live)
