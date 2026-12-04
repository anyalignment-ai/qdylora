"""Modal runtime helpers: multi-GPU priority lists, cost estimation, kernel cache sync, and volume commits."""

from __future__ import annotations

import os
import re
import shutil
import threading
from collections.abc import Sequence
from typing import Any

SUPPORTED_GPUS = ("B300", "B200", "H200", "H100", "A100-80GB", "A100-40GB", "L40S", "A10", "L4")
DEFAULT_TRAIN_GPUS = ("B300", "B200", "H200", "H100")
BLACKWELL_GPUS = ("B300", "B200")
HOPPER_PLUS_GPUS = ("B300", "B200", "H200", "H100")

# Public Modal per-second list prices (for local estimate receipts only; not an invoice).
GPU_USD_PER_SEC: dict[str, float] = {
    "B300": 0.001972,
    "B200": 0.001736,
    "H200": 0.001261,
    "H100": 0.001097,
    "A100-80GB": 0.000694,
    "A100-40GB": 0.000583,
    "L40S": 0.000542,
    "A10": 0.000306,
    "L4": 0.000222,
    "cpu": 0.0,
}
CPU_USD_PER_SEC = 0.0000131
MEM_GIB_USD_PER_SEC = 0.00000222
KERNEL_CACHE_TAG = "qdylora-triton-fla-v1"


def resolve_gpu_preferences(
    gpu: str = "auto",
    *,
    precision: str = "auto",
    emulate_quantized: bool | None = None,
    available_gpus: str = "",
) -> list[str]:
    """Resolve ``--gpu`` into an ordered Modal GPU fallback list compatible with ``precision``.

    * ``gpu='auto'`` + ``precision='auto'`` -> ``['B300', 'B200', 'H200', 'H100']`` (runs NVFP4 if allocated
      Blackwell B300/B200, or FP8 if allocated Hopper H200/H100!).
    * ``gpu='auto'`` + ``precision='nvfp4'`` -> ``['B300', 'B200']`` (unless ``emulate_quantized=True``).
    * ``gpu='auto'`` + ``precision='fp8'`` -> ``['B300', 'B200', 'H200', 'H100']``.
    """
    raw = gpu.strip()
    if not raw or raw.lower() == "auto":
        if precision == "nvfp4" and not emulate_quantized:
            chosen = list(BLACKWELL_GPUS)
        elif precision == "fp8" and not emulate_quantized:
            chosen = list(HOPPER_PLUS_GPUS)
        else:
            chosen = list(DEFAULT_TRAIN_GPUS)
    else:
        chosen = [
            g.strip().upper() if g.strip().upper() != "A100-80GB" else "A100-80GB" for g in raw.split(",") if g.strip()
        ]
    bad = [g for g in chosen if g not in SUPPORTED_GPUS]
    if bad or len(set(chosen)) != len(chosen):
        raise ValueError(f"Unsupported or duplicate GPUs in {chosen}; supported: {SUPPORTED_GPUS}")
    if precision == "nvfp4" and not emulate_quantized and not set(chosen) <= set(BLACKWELL_GPUS):
        raise ValueError(f"precision='nvfp4' requires Blackwell GPUs {BLACKWELL_GPUS} (or --precision auto)")
    if precision == "fp8" and not emulate_quantized and not set(chosen) <= set(HOPPER_PLUS_GPUS):
        raise ValueError(f"precision='fp8' requires Hopper/Blackwell GPUs {HOPPER_PLUS_GPUS} (or --precision auto)")
    if available_gpus.strip():
        allow = {g.strip().upper() for g in available_gpus.split(",") if g.strip()}
        chosen = [g for g in chosen if g in allow]
        if not chosen:
            raise ValueError(f"None of the requested GPUs match allowlist {sorted(allow)}")
    return chosen


def modal_gpu_arg(preferences: Sequence[str]) -> str | list[str]:
    """Static ``@app.function(gpu=...)`` value (Modal supports ``str`` or ``list[str]`` at definition time)."""
    return preferences[0] if len(preferences) == 1 else list(preferences)


def with_options_gpu(preferences: Sequence[str]) -> str | None:
    """Dynamic ``Function.with_options(gpu=...)`` value (Modal requires ``str | None``, never ``list``)."""
    return preferences[0] if len(preferences) == 1 else None


def detect_allocated_gpu(device_name: str, total_gib: float = 80.0) -> str:
    upper = device_name.upper()
    m = re.search(r"\b(B300|B200|H200|H100|L40S|A10|L4)\b", upper)
    if m:
        return m.group(1)
    if "A100" in upper:
        return "A100-80GB" if total_gib > 60 else "A100-40GB"
    return "H100"


def usd_per_second(gpu: str, cpu: int = 4, memory_gib: int = 64) -> float:
    return GPU_USD_PER_SEC.get(gpu, 0.0) + cpu * CPU_USD_PER_SEC + memory_gib * MEM_GIB_USD_PER_SEC


def use_kernel_caches(
    gpu_tag: str,
    root: str = "/workspace/cache/kernels",
    local: str = "/tmp/qdylora-kernel-caches",
) -> tuple[str, str]:
    """Copy cached Triton & TileLang binaries from the Modal volume to local disk before importing torch/triton."""
    key = f"{KERNEL_CACHE_TAG}-{gpu_tag}"
    remote, here = os.path.join(root, key), os.path.join(local, key)
    if os.path.isdir(remote) and not os.path.isdir(here):
        shutil.copytree(remote, here)
    os.environ["TRITON_CACHE_DIR"] = os.path.join(here, "triton")
    os.environ["TILELANG_CACHE_DIR"] = os.path.join(here, "tilelang")
    for env_key in ("TRITON_CACHE_DIR", "TILELANG_CACHE_DIR"):
        os.makedirs(os.environ[env_key], exist_ok=True)
    return here, remote


def save_kernel_caches(here: str, remote: str) -> int:
    copied = 0
    if not os.path.isdir(here):
        return 0
    for folder, _, files in os.walk(here):
        dest = os.path.join(remote, os.path.relpath(folder, here))
        for name in files:
            target = os.path.join(dest, name)
            if not os.path.exists(target):
                os.makedirs(dest, exist_ok=True)
                shutil.copy2(os.path.join(folder, name), target)
                copied += 1
    return copied


class BackgroundCommit:
    """Asynchronous coalescing Modal volume committer so checkpoints never stall GPU execution."""

    def __init__(self, volume: Any) -> None:
        self.volume = volume
        self.lock = threading.Lock()
        self.pending = False
        self.thread: threading.Thread | None = None
        self.error: Exception | None = None

    def _run(self) -> None:
        while True:
            with self.lock:
                if not self.pending:
                    self.thread = None
                    return
                self.pending = False
            try:
                self.volume.commit()
            except Exception as exc:
                self.error = exc

    def request(self) -> None:
        with self.lock:
            self.pending = True
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
        if self.error is not None:
            err, self.error = self.error, None
            raise err
