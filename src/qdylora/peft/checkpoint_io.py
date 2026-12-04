"""Memory-mapped safetensors checkpoint utilities and numerical finiteness guards."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

INDEX = "model.safetensors.index.json"


def snapshot_identity(path: Path) -> dict[str, str | None]:
    """Extract ``{"repo", "revision", "path"}`` from an HF Hub snapshot path, else record the local path."""
    m = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{7,64})", str(path))
    if m:
        return {"repo": f"{m.group(1)}/{m.group(2)}", "revision": m.group(3), "path": str(path)}
    return {"repo": None, "revision": None, "path": str(path)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def require_finite_scalar(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise FloatingPointError(f"nonfinite {label}: {value}")


def require_finite_tensors(values: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Check every element (including inactive rank components) with at most one host sync per device."""
    entries = list(values)
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for _, tensor in entries:
        by_device.setdefault(tensor.device, []).append(torch.isfinite(tensor.detach()).all())
    if all(bool(torch.stack(flags).all()) for flags in by_device.values()):
        return
    bad = [name for name, tensor in entries if not bool(torch.isfinite(tensor.detach()).all())]
    raise FloatingPointError(f"nonfinite tensors ({len(bad)}): {', '.join(bad[:8])}")


def require_finite_metrics(values: Mapping[Any, float], label: str) -> None:
    for key, value in values.items():
        require_finite_scalar(float(value), f"{label}/{key}")


class Checkpoint:
    """A directory containing ``model.safetensors.index.json`` or a single ``model.safetensors``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        index = self.root / INDEX
        if index.exists():
            raw = json.loads(index.read_text())
            self.weight_map: dict[str, str] = dict(raw["weight_map"])
            self.index_metadata: dict[str, Any] = dict(raw.get("metadata") or {})
        elif (self.root / "model.safetensors").exists():
            with safe_open(str(self.root / "model.safetensors"), framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}  # noqa: SIM118
            self.index_metadata = {}
        else:
            raise FileNotFoundError(f"{self.root}: no {INDEX} or model.safetensors")
        self._stack = ExitStack()
        self._open: dict[str, Any] = {}

    def __enter__(self) -> Checkpoint:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()
        self._open.clear()

    @property
    def config(self) -> dict[str, Any]:
        path = self.root / "config.json"
        return dict(json.loads(path.read_text())) if path.exists() else {}

    def shards(self) -> list[str]:
        return sorted(set(self.weight_map.values()))

    def names_in(self, shard: str) -> list[str]:
        return [n for n, s in self.weight_map.items() if s == shard]

    def handle(self, shard: str) -> Any:
        if shard not in self._open:
            self._open[shard] = self._stack.enter_context(safe_open(str(self.root / shard), framework="pt"))
        return self._open[shard]

    def shape(self, name: str) -> list[int]:
        return list(self.handle(self.weight_map[name]).get_slice(name).get_shape())

    def dtype(self, name: str) -> str:
        return str(self.handle(self.weight_map[name]).get_slice(name).get_dtype())

    def get(self, name: str) -> torch.Tensor:
        t: torch.Tensor = self.handle(self.weight_map[name]).get_tensor(name)
        return t

    def rows(self, name: str, start: int, stop: int) -> torch.Tensor:
        t: torch.Tensor = self.handle(self.weight_map[name]).get_slice(name)[start:stop]
        return t

    def iter_rows(self, name: str, chunk: int = 16384) -> Iterator[torch.Tensor]:
        shape = self.shape(name)
        if len(shape) < 2:
            yield self.get(name)
            return
        for start in range(0, shape[0], chunk):
            yield self.rows(name, start, min(shape[0], start + chunk))

    def aux_files(self) -> list[Path]:
        """Non-weight metadata files (config, tokenizer, chat template); shard index is regenerated."""
        return sorted(
            p for p in self.root.iterdir() if p.is_file() and not p.name.endswith(".safetensors") and p.name != INDEX
        )


def torch_dtype(name: str) -> torch.dtype:
    table = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
    return table[name.upper()]
