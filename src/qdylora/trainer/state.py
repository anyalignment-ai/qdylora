"""Run-directory state, resumable checkpoints, and ``STOP`` / ``COOLDOWN`` control file signals."""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from ..peft.checkpoint_io import atomic_json
from ..peft.gate import QDYLORA_VERSION, RankGate
from ..peft.optim import MaskedAdamW

SIGNALS = ("STOP", "COOLDOWN")


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


class RunDir:
    def __init__(self, root: Path) -> None:
        self.dir = Path(root)
        self.plan = self.dir / "plan.json"
        self.state = self.dir / "state.json"
        self.loss = self.dir / "loss.jsonl"
        self.val = self.dir / "val.jsonl"
        self.ckpt = self.dir / "ckpt"
        self.exports = self.dir / "exports"
        self.checks = self.dir / "checks"

    def read_state(self) -> dict[str, Any]:
        if self.state.exists():
            return dict(json.loads(self.state.read_text()))
        return {"status": "new", "checkpoints": [], "latest": None, "completed_steps": 0, "sessions": []}

    def write_state(self, state: dict[str, Any]) -> None:
        atomic_json(self.state, state)

    def trim(self, keep_below: int) -> None:
        for path in (self.loss, self.val):
            if path.exists():
                kept = [
                    ln for ln in path.read_text().splitlines() if ln.strip() and json.loads(ln)["step"] < keep_below
                ]
                path.write_text("".join(ln + "\n" for ln in kept))

    def append(self, path: Path, row: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def signals(self) -> set[str]:
        return {s for s in SIGNALS if (self.dir / s).exists()}

    def check_dir(self, step: int) -> Path:
        return self.checks / str(step)


def save_checkpoint(
    run: RunDir,
    name: str,
    step: int,
    gate: RankGate,
    opt: MaskedAdamW,
    *,
    context: dict[str, Any] | None = None,
) -> Path:
    dest = run.ckpt / name
    tmp = run.ckpt / f".{name}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file(gate.state_dict(), str(tmp / "adapter.safetensors"), metadata={"format": "pt", "step": str(step)})
    rng: dict[str, Any] = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save({"optimizer": opt.state_dict(), "rng": rng, "step": step}, tmp / "optim.pt")
    if context is not None:
        atomic_json(tmp / "training-context.json", context)
    atomic_json(tmp / "meta.json", {"name": name, "step": step, "saved": now(), "version": QDYLORA_VERSION})
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    return dest


def load_checkpoint(path: Path, gate: RankGate, opt: MaskedAdamW) -> int:
    gate.load_state_dict(load_file(str(path / "adapter.safetensors")))
    blob = torch.load(path / "optim.pt", weights_only=False)
    opt.load_state_dict(blob["optimizer"])
    torch.set_rng_state(blob["rng"]["torch"])
    random.setstate(blob["rng"]["python"])
    if "cuda" in blob["rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["rng"]["cuda"])
    return int(blob["step"])
