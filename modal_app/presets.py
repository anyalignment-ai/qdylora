"""Model presets and arbitrary Hugging Face repository resolution for Modal runners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelPreset:
    key: str
    repo: str
    revision: str | None = None
    microbatch_tokens: int = 8192
    needs_gdn_kernels: bool = False
    supports_experts: bool = False


PRESETS: dict[str, ModelPreset] = {
    "qwen3.8-27b": ModelPreset("qwen3.8-27b", "Qwen/Qwen3.8-27B", None, 8192, needs_gdn_kernels=True),
    "qwen3.5-27b": ModelPreset("qwen3.5-27b", "Qwen/Qwen3.5-27B", None, 8192, needs_gdn_kernels=True),
    "gemma4-e2b": ModelPreset("gemma4-e2b", "google/gemma-4-E2B-it", None, 16384),
    "gemma4-e4b": ModelPreset("gemma4-e4b", "google/gemma-4-E4B-it", None, 16384),
    "gemma4-12b": ModelPreset("gemma4-12b", "google/gemma-4-12B-it", None, 8192),
    "gemma4-a4b": ModelPreset("gemma4-a4b", "google/gemma-4-26B-A4B-it", None, 8192, supports_experts=True),
    "gemma4-31b": ModelPreset("gemma4-31b", "google/gemma-4-31B-it", None, 8192),
    "llama3.3-70b": ModelPreset("llama3.3-70b", "meta-llama/Llama-3.3-70B-Instruct", None, 8192),
}


def resolve_model_spec(spec: str) -> ModelPreset:
    """Resolve a preset alias (e.g. ``gemma4-a4b``) or any ``org/repo[@revision]`` HF identifier."""
    key = spec.strip()
    if key in PRESETS:
        return PRESETS[key]
    if "/" not in key:
        raise ValueError(f"Unknown model preset {key!r}; choose from {tuple(PRESETS)} or pass an HF 'org/repo[@rev]'")
    repo, _, rev = key.partition("@")
    lower = repo.lower()
    needs_gdn = "qwen3.5" in lower or "qwen3.8" in lower or "qwen3_5" in lower
    supports_exp = "a4b" in lower or "moe" in lower
    slug = repo.replace("/", "--").lower()
    return ModelPreset(
        key=slug,
        repo=repo,
        revision=rev or None,
        microbatch_tokens=8192,
        needs_gdn_kernels=needs_gdn,
        supports_experts=supports_exp,
    )


def cached_snapshot_dir(preset: ModelPreset, hf_cache_root: str = "/root/.cache/huggingface") -> Path:
    """Locate the downloaded snapshot directory inside ``hf_cache_root/hub``."""
    hub_dir = Path(hf_cache_root) / "hub" / f"models--{preset.repo.replace('/', '--')}" / "snapshots"
    if preset.revision:
        cand = hub_dir / preset.revision
        if cand.exists():
            return cand
    if hub_dir.exists():
        snaps = sorted(p for p in hub_dir.iterdir() if p.is_dir())
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(
        f"Model {preset.repo!r} is not cached in {hub_dir}; run `--action fetch --model {preset.key}` first."
    )
