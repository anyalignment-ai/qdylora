"""Optional Weights & Biases telemetry sink (zero hard dependency unless enabled)."""

from __future__ import annotations

import os
from typing import Any

DEFAULT_PROJECT = "qdylora"
MODES = ("off", "auto", "required")


class Telemetry:
    """No-op unless ``mode != 'off'`` and ``WANDB_API_KEY`` is present."""

    def __init__(self, mode: str = "auto", *, run_name: str, group: str | None = None, factory: Any = None) -> None:
        if mode not in MODES:
            raise ValueError(f"wandb mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.run_name = run_name
        self.group = group
        self._factory = factory
        self.run: Any = None
        self.url: str | None = None

    def start(self, config: dict[str, Any], *, resumed: bool) -> None:
        if self.mode == "off":
            return
        if not os.environ.get("WANDB_API_KEY", "").strip():
            if self.mode == "required":
                raise RuntimeError("WANDB_API_KEY is not set while wandb_mode='required'")
            return
        wandb = self._factory() if self._factory is not None else _import_wandb()
        entity = os.environ.get("WANDB_ENTITY") or None
        project = os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)
        self.run = wandb.init(
            entity=entity,
            project=project,
            id=self.run_name,
            name=self.run_name,
            group=self.group,
            config={**config, "resumed": resumed},
            resume="allow",
            reinit=True,
        )
        self.url = getattr(self.run, "url", None)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        if self.run is None:
            return
        for k, v in (summary or {}).items():
            self.run.summary[k] = v
        self.run.finish()
        self.run = None


def _import_wandb() -> Any:
    try:
        import wandb
    except ImportError as e:
        raise RuntimeError("wandb is not installed; install `qdylora[wandb]`") from e
    return wandb
