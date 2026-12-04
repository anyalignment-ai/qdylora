"""Shard-streaming fp32 LoRA adapter merger (supports 2D projections, split QKV, and 3D MoE expert stacks)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoint_io import INDEX, Checkpoint, atomic_json, sha256_file, snapshot_identity, torch_dtype

SPLIT_QKV = ("in_proj_q", "in_proj_k", "in_proj_v")


def _pattern_key(patterns: dict[str, Any], module: str) -> str | None:
    for key in patterns:
        if re.match(rf"(.*\.)?({key})$", module):
            return key
    return None


class Adapter:
    """Reader for a PEFT LoRA directory (including 3D MoE ``expert_stacks`` and Tinker split-QKV exports)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.config: dict[str, Any] = json.loads((self.root / "adapter_config.json").read_text())
        if self.config.get("peft_type") != "LORA" or self.config.get("use_dora") or self.config.get("use_rslora"):
            raise ValueError(f"{root}: only plain LoRA adapters are supported")
        tensors: dict[str, dict[str, torch.Tensor]] = {}
        with safe_open(str(self.root / "adapter_model.safetensors"), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118
                m = re.match(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.default)?\.weight$", key)
                if not m:
                    raise ValueError(f"{root}: unexpected adapter key {key}")
                tensors.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(key).float()
        self.modules: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        stacked: dict[str, str] = self.manifest.get("expert_stacks") or {}
        self.stacks: dict[str, tuple[str, int]] = {}
        for module, ab in tensors.items():
            a, b = ab["A"], ab["B"]
            rk = _pattern_key(self.config.get("rank_pattern") or {}, module)
            ak = _pattern_key(self.config.get("alpha_pattern") or {}, module)
            r = int(self.config["rank_pattern"][rk]) if rk else int(self.config["r"])
            alpha = float(self.config["alpha_pattern"][ak]) if ak else float(self.config["lora_alpha"])
            experts = a.shape[0] // r if module in stacked else 1
            if a.shape[0] != r * experts or b.shape[1] != r * experts:
                raise ValueError(f"{module}: factors {tuple(a.shape)}, {tuple(b.shape)} disagree with r={r}")
            if module in stacked:
                self.stacks[f"{module.replace('.base_layer', '')}.{stacked[module]}"] = (module, experts)
            self.modules[module] = (a, b, alpha / r)
        self.fused: dict[str, list[str]] = {}
        for module in self.modules:
            prefix, _, leaf = module.rpartition(".")
            if leaf in SPLIT_QKV:
                self.fused[f"{prefix}.in_proj_qkv"] = [f"{prefix}.{x}" for x in SPLIT_QKV]

    @property
    def manifest(self) -> dict[str, Any]:
        path = self.root / "extract.json"
        return dict(json.loads(path.read_text())) if path.exists() else {}

    def covers(self, module: str) -> bool:
        return module in self.modules or module in self.fused or module in self.stacks

    def _one(self, module: str) -> torch.Tensor:
        a, b, scaling = self.modules[module]
        return (b @ a) * scaling

    def delta(self, module: str) -> torch.Tensor | None:
        if module in self.stacks:
            source, e = self.stacks[module]
            a, b, scaling = self.modules[source]
            return torch.einsum("ore,eri->eoi", b.view(b.shape[0], -1, e), a.view(e, -1, a.shape[1])) * scaling
        if module in self.modules:
            return self._one(module)
        if module in self.fused:
            missing = [m for m in self.fused[module] if m not in self.modules]
            if missing:
                raise ValueError(f"split QKV fusion onto {module} needs all of q/k/v; missing {missing}")
            return torch.cat([self._one(m) for m in self.fused[module]], dim=0)
        return None


def merge_adapter(
    base_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    *,
    arm: str | None = None,
    scale: float = 1.0,
    on_shard_done: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Merge ``adapter_dir`` onto ``base_dir`` shard-by-shard in fp32, rounding once to the base tensor dtype."""
    started = time.time()
    lora = Adapter(adapter_dir)
    arm_name = arm or adapter_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    changed: Counter[str] = Counter()
    shards_sha: dict[str, str] = {}
    total_bytes = 0
    weight_map: dict[str, str] = {}
    with Checkpoint(base_dir) as base:
        for shard in base.shards():
            tensors: dict[str, torch.Tensor] = {}
            for name in base.names_in(shard):
                w = base.get(name)
                target_dtype = torch_dtype(base.dtype(name)) if w.dtype != torch.bfloat16 else w.dtype
                stem = name.removesuffix(".weight")
                d = lora.delta(stem) if name.endswith(".weight") else None
                if d is None:
                    d = lora.delta(name)
                if d is not None:
                    w = (w.float() + scale * d.to(w.device)).to(target_dtype).contiguous()
                    changed["adapted"] += 1
                else:
                    changed["unchanged"] += 1
                tensors[name] = w
                weight_map[name] = shard
                total_bytes += w.numel() * w.element_size()
            tmp = out_dir / (shard + ".tmp")
            save_file(tensors, str(tmp), metadata={"format": "pt"})
            os.replace(tmp, out_dir / shard)
            shards_sha[shard] = sha256_file(out_dir / shard)
            if on_shard_done:
                on_shard_done(shard)
        for aux in base.aux_files():
            shutil.copy2(aux, out_dir / aux.name)
        if (base_dir / INDEX).exists() or len(shards_sha) > 1:
            atomic_json(out_dir / INDEX, {"metadata": {"total_size": total_bytes}, "weight_map": weight_map})
    summary = {
        "arm": arm_name,
        "base": snapshot_identity(base_dir),
        "adapter": str(adapter_dir),
        "adapter_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
        "scale": scale,
        "changed": dict(changed),
        "shards": shards_sha,
        "seconds": time.time() - started,
    }
    atomic_json(out_dir / "arm.json", summary)
    return summary


def verify_merged(out_dir: Path, shard: str | None = None) -> dict[str, Any]:
    manifest = json.loads((out_dir / "arm.json").read_text())
    shards = sorted(manifest["shards"])
    chosen = shard or shards[int(hashlib.sha256(manifest["arm"].encode()).hexdigest(), 16) % len(shards)]
    actual = sha256_file(out_dir / chosen)
    return {"arm": manifest["arm"], "shard": chosen, "ok": actual == manifest["shards"][chosen], "sha256": actual}
