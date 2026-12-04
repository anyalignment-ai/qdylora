"""Pluggable architecture registry for custom fused forward/backward model backends."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .linear import LinearOptions
from .quant import AUTO, BF16, CONFIG_PRECISIONS, resolve_precision


@dataclass(frozen=True)
class FusedOptions:
    precision: str = BF16  # "auto" | "bf16" | "fp8" | "nvfp4"
    keep_base: bool = True
    emulate: bool | None = None
    nvfp4_headroom: float = 8.0
    loss_chunk: int = 4096
    recompute_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.precision not in CONFIG_PRECISIONS:
            raise ValueError(f"precision must be one of {CONFIG_PRECISIONS}, got {self.precision!r}")
        if self.recompute_tokens is not None and (type(self.recompute_tokens) is not int or self.recompute_tokens < 0):
            raise ValueError("recompute_tokens must be None or a nonnegative integer")

    def linear(self, device: Any = "cpu") -> LinearOptions:
        eff = resolve_precision(self.precision, device) if self.precision == AUTO else self.precision
        return LinearOptions(eff, self.keep_base, self.emulate, self.nvfp4_headroom)


@dataclass(frozen=True)
class _Entry:
    cls: type[Any]
    can_fuse: Callable[[Any], bool] | None = None


_REGISTRY: dict[str, _Entry] = {}


def register_fused_model(
    *model_types: str, can_fuse: Callable[[Any], bool] | None = None
) -> Callable[[type[Any]], type[Any]]:
    """Register a ``FusedModelBase`` subclass for one or more ``config.model_type`` identifiers."""

    def decorator(cls: type[Any]) -> type[Any]:
        for mt in model_types:
            _REGISTRY[mt] = _Entry(cls=cls, can_fuse=can_fuse)
        return cls

    return decorator


def _ensure_builtin_models_loaded() -> None:
    if not _REGISTRY:
        from . import models as _models  # noqa: F401


def model_type_of(lm: Any) -> str:
    cfg = getattr(lm, "config", None)
    return str(getattr(cfg, "model_type", ""))


def get_fused_model_cls(lm: Any) -> type[Any] | None:
    """Return the registered ``FusedModelBase`` subclass if ``lm`` is supported, else ``None``."""
    _ensure_builtin_models_loaded()
    entry = _REGISTRY.get(model_type_of(lm))
    if entry is None:
        return None
    if entry.can_fuse is not None and not entry.can_fuse(lm):
        return None
    return entry.cls


def registered_model_types() -> tuple[str, ...]:
    _ensure_builtin_models_loaded()
    return tuple(sorted(_REGISTRY))
