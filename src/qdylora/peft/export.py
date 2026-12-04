"""Standalone PEFT prefix-adapter export and weights-only warmstart loading."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .checkpoint_io import atomic_json, sha256_file
from .gate import PEFT_PREFIX, QDYLORA_VERSION, PrefixFactors, RankGate


def adapter_config(
    ranks: dict[str, int], base_id: dict[str, str | None], default_rank: int | None = None
) -> dict[str, Any]:
    """Build standard ``peft`` ``adapter_config.json`` with ``lora_alpha = r`` (unit effective scaling)."""
    live = {m: r for m, r in ranks.items() if r > 0}
    r0 = default_rank if default_rank is not None else (Counter(live.values()).most_common(1)[0][0] if live else 1)
    pattern = {re.escape(m): r for m, r in sorted(live.items()) if r != r0}
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_id.get("repo") or base_id.get("path"),
        "revision": base_id.get("revision"),
        "r": r0,
        "lora_alpha": r0,
        "rank_pattern": pattern,
        "alpha_pattern": dict(pattern),
        "target_modules": sorted(live),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
        "modules_to_save": None,
        "inference_mode": True,
    }


def adapter_params(gate: PrefixFactors, r: int) -> int:
    return sum(r * m.experts * (m.a.shape[1] + m.b.shape[0]) for m in gate.modules)


def export_prefixes(
    gate: PrefixFactors,
    out_root: Path,
    levels: Sequence[int],
    *,
    arm_prefix: str = "qdylora",
    base_id: dict[str, str | None] | None = None,
    training: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one standard PEFT adapter directory per prefix rank ``r`` in ``levels``.

    Each directory ``<out_root>/<arm_prefix>_r<r>/`` contains:
    * ``adapter_config.json`` (``r = lora_alpha = r``)
    * ``adapter_model.safetensors`` (fp32, with constant training scale ``alpha / R`` folded into ``B``)
    * ``extract.json`` (provenance manifest including SHA-256 and 3D ``expert_stacks`` map if present)
    """
    base_meta = base_id or {"repo": None, "revision": None, "path": None}
    train_meta = training or {}
    arms: dict[str, Any] = {}
    for r in levels:
        arm = f"{arm_prefix}_r{r}"
        out = out_root / arm
        out.mkdir(parents=True, exist_ok=True)
        tensors = gate.prefix(r)
        save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
        cfg = adapter_config({m.name: r for m in gate.modules if m.experts == 1}, base_meta, default_rank=r)
        stacks = sorted(f"{m.name.replace('.base_layer', '')}.{m.param}" for m in gate.modules if m.experts > 1)
        if stacks:
            cfg["target_parameters"] = stacks
        atomic_json(out / "adapter_config.json", cfg)
        manifest = {
            "arm": arm,
            "spec": {"method": "qdylora", "rank": r, "max_rank": gate.max_rank},
            "params": adapter_params(gate, r),
            "modules": len(gate.modules),
            "base": base_meta,
            "adapter_sha256": sha256_file(out / "adapter_model.safetensors"),
            "scaling_folded_into_B": sorted({m.scaling for m in gate.modules}),
            "expert_stacks": {m.name: m.param for m in gate.modules if m.experts > 1},
            "training": train_meta,
            "version": QDYLORA_VERSION,
        }
        atomic_json(out / "extract.json", manifest)
        arms[arm] = {"dir": str(out), "rank": r, "params": manifest["params"], "sha256": manifest["adapter_sha256"]}
    index = {"version": QDYLORA_VERSION, "max_rank": gate.max_rank, "levels": list(levels), "arms": arms, **train_meta}
    atomic_json(out_root / "nested-export.json", index)
    return index


def load_exported_into_gate(adapter_dir: Path, gate: RankGate) -> dict[str, Any]:
    """Warm-start a ``RankGate`` from an exported full-rank ``adapter_dir`` (unfolding scaling from ``B``)."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if int(cfg.get("r", 0)) != gate.max_rank or int(cfg.get("lora_alpha", 0)) != gate.max_rank:
        raise ValueError(f"Expected full-rank export r=lora_alpha={gate.max_rank}, got r={cfg.get('r')}")
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    expected = gate.state_dict()
    if set(state) != set(expected):
        raise ValueError("Adapter tensor keys do not match destination RankGate")
    mapped: dict[str, torch.Tensor] = {}
    for mod in gate.modules:
        if not math.isfinite(mod.scaling) or mod.scaling == 0:
            raise ValueError(f"Invalid destination LoRA scaling {mod.scaling}")
        ka = f"{PEFT_PREFIX}{mod.name}.lora_A.weight"
        kb = f"{PEFT_PREFIX}{mod.name}.lora_B.weight"
        mapped[ka] = state[ka].float()
        mapped[kb] = state[kb].float() / mod.scaling
    gate.load_state_dict(mapped)
    return {"adapter_dir": str(adapter_dir), "sha256": sha256_file(adapter_dir / "adapter_model.safetensors")}
