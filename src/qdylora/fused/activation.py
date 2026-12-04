"""Selective layer-boundary activation recomputation with RNG state preservation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LayerInput:
    x: torch.Tensor
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None

    @classmethod
    def capture(cls, x: torch.Tensor) -> LayerInput:
        return cls(
            x,
            torch.get_rng_state(),
            torch.cuda.get_rng_state(x.device) if x.is_cuda else None,
        )

    @contextmanager
    def replay_rng(self) -> Iterator[None]:
        devices = [self.x.device.index] if self.x.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_rng is not None:
                torch.cuda.set_rng_state(self.cuda_rng, self.x.device)
            yield
