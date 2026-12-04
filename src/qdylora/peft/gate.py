"""Prefix-invariant nested-rank LoRA ("qDyLoRA"): train one rank-``R`` adapter, export any prefix rank ``r <= R``.

At each optimizer step the trainer samples an active prefix rank ``b`` from a schedule (e.g. ``{1, 2, 4, 8, 16}``)
and masks every LoRA module to its first ``b`` rank components:

* **2D Linear LoRA (`nn.Linear`)**: ``RankGate`` registers a forward hook on ``lora_A`` that multiplies the
  ``R``-dimensional intermediate code by a cached 0/1 prefix mask ``arange(R) < b``.
* **3D MoE Expert Stacks (`target_parameters`)**: PEFT applies stacked expert LoRAs (``lora_A`` ``(E*R, in)``
  expert-major, ``lora_B`` ``(out, R*E)`` rank-major) via weight parametrization rather than calling ``lora_A``
  as a module, so ``RankGate`` registers a ``torch.nn.utils.parametrize`` row gate on ``lora_A.weight``.

**Why constant ``alpha / R`` scaling matters (vs. original DyLoRA)**:
Original DyLoRA (Valipour et al., 2022) rescales by ``alpha / b`` at active rank ``b`` and updates only single index
``b``. Rescaling by ``alpha / b`` makes the effective weight of prefix ``[0, r)`` depend on which rank ``b`` is active,
breaking standalone prefix equivalence unless layers are re-calibrated. Here, the training scale is held **constant at
``alpha / R``** across every truncation ``b``, while ``MaskedAdamW`` freezes inactive components' weights, moments,
and bias-correction clocks. Consequently, a forward pass with ``gate.set(r)`` is **mathematically identical** to a
standalone rank-``r`` PEFT adapter whose ``B`` has ``alpha / R`` folded in (with ``lora_alpha = r``).
"""

from __future__ import annotations

import contextlib
import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from torch.nn.utils import parametrize

from .targets import ALL_PROJ, target_parameters, target_regex

QDYLORA_VERSION = "qdylora-v1"
DEFAULT_LEVELS = (1, 2, 4, 8, 16)
PEFT_PREFIX = "base_model.model."


def default_levels(max_rank: int) -> tuple[int, ...]:
    """Powers of two ``1, 2, 4, ... <= max_rank`` plus ``max_rank`` itself (e.g. ``128 -> (1,2,4,8,16,32,64,128)``)."""
    if max_rank < 1:
        raise ValueError("max_rank must be positive")
    out: set[int] = {max_rank}
    r = 1
    while r <= max_rank:
        out.add(r)
        r *= 2
    return tuple(sorted(out))


def rank_levels(max_rank: int, levels: Sequence[int] | None = None) -> tuple[int, ...]:
    """Sorted unique positive schedule ranks ``<= max_rank``, always including ``max_rank``.

    When ``levels`` is ``None``, generates all power-of-two prefixes up to ``max_rank``. When explicit ``levels``
    are supplied, raises ``ValueError`` if any level exceeds ``max_rank`` so high ranks are never silently dropped.
    """
    if max_rank < 1:
        raise ValueError("max_rank must be positive")
    if levels is None:
        return default_levels(max_rank)
    if not levels:
        raise ValueError("levels must be non-empty")
    bad = [r for r in levels if r < 1]
    if bad:
        raise ValueError(f"ranks must be positive: {bad}")
    over = sorted({r for r in levels if r > max_rank})
    if over:
        raise ValueError(f"levels {over} exceed max_rank={max_rank}; increase rank or omit --rank to infer {max(over)}")
    return tuple(sorted(set(levels) | {max_rank}))


@dataclass(frozen=True)
class RankSampler:
    """Stateless truncation-rank sampler: a pure function of ``(seed, step)`` for exact resume replay."""

    levels: tuple[int, ...]
    weights: tuple[float, ...] | None = None
    seed: int = 0
    domain: str = QDYLORA_VERSION

    def __post_init__(self) -> None:
        if not self.levels or list(self.levels) != sorted(set(self.levels)):
            raise ValueError("levels must be non-empty, sorted, and unique")
        if self.weights is not None and (len(self.weights) != len(self.levels) or min(self.weights) < 0):
            raise ValueError("one non-negative weight per level required")
        if self.weights is not None and sum(self.weights) <= 0:
            raise ValueError("weights must not all be zero")

    def sample(self, step: int) -> int:
        rng = random.Random(f"{self.domain}/rank/{self.seed}/{step}")
        if self.weights is None:
            return rng.choice(self.levels)
        return rng.choices(self.levels, weights=self.weights, k=1)[0]

    def block(self, b: int) -> tuple[int, int]:
        """Half-open interval ``[lo, b)`` updated by the ``frozen_lower`` block-coordinate variant."""
        i = self.levels.index(b)
        return (self.levels[i - 1] if i else 0, b)


@dataclass(frozen=True)
class LoraModule:
    """Descriptor for one PEFT-adapted 2D linear module or 3D MoE expert stack."""

    name: str  # checkpoint stem (module name without ``base_model.model.``)
    a: torch.nn.Parameter  # (R, in) for 2D; (E * R, in) expert-major for 3D stack
    b: torch.nn.Parameter  # (out, R) for 2D; (out, R * E) rank-major for 3D stack
    scaling: float
    experts: int = 1
    param: str = ""  # parameter suffix on the experts module when ``experts > 1``

    def a_prefix(self, r: int) -> torch.Tensor:
        """First ``r`` rank components of ``A`` in PEFT's stored layout."""
        if self.experts == 1:
            return self.a.detach()[:r]
        e, cols = self.experts, self.a.shape[1]
        return self.a.detach().view(e, -1, cols)[:, :r].reshape(e * r, cols)

    def b_prefix(self, r: int) -> torch.Tensor:
        """First ``r`` rank components of ``B`` in PEFT's stored layout."""
        if self.experts == 1:
            return self.b.detach()[:, :r]
        e, rows = self.b.shape[1] // (self.a.shape[0] // self.experts), self.b.shape[0]
        return self.b.detach().view(rows, -1, e)[:, :r].reshape(rows, r * e)


class _RowGate(torch.nn.Module):
    """Parametrization on stacked 3D ``lora_A.weight`` zeroing rows at or beyond the active rank ``gate.b``."""

    def __init__(self, gate: RankGate) -> None:
        super().__init__()
        self._gate = [gate]  # avoid registering RankGate as an nn.Module child

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        gate = self._gate[0]
        if gate.b >= gate.max_rank:
            return weight
        keep = torch.arange(weight.shape[0], device=weight.device) % gate.max_rank < gate.b
        return weight * keep[:, None].to(weight.dtype)


class PrefixFactors(Protocol):
    max_rank: int
    modules: list[LoraModule]

    def prefix(self, r: int) -> dict[str, torch.Tensor]: ...


def prefix_tensors(modules: Sequence[LoraModule], max_rank: int, r: int) -> dict[str, torch.Tensor]:
    """Slice ``[:r]`` across all ``modules`` and fold ``m.scaling`` into ``B`` (so exported ``alpha = r``)."""
    if not 1 <= r <= max_rank:
        raise ValueError(f"prefix rank {r} outside [1, {max_rank}]")
    out: dict[str, torch.Tensor] = {}
    for m in modules:
        out[f"{PEFT_PREFIX}{m.name}.lora_A.weight"] = m.a_prefix(r).float().cpu().contiguous()
        out[f"{PEFT_PREFIX}{m.name}.lora_B.weight"] = (m.b_prefix(r).float() * m.scaling).cpu().contiguous()
    return out


class RankGate:
    """Dynamic prefix-rank gate over any PEFT LoRA model (both 2D ``nn.Linear`` and 3D ``target_parameters``)."""

    def __init__(self, model: torch.nn.Module, max_rank: int, *, adapter_name: str = "default") -> None:
        self.max_rank = max_rank
        self.b = max_rank
        self.adapter_name = adapter_name
        self._masks: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self.modules: list[LoraModule] = []
        self._handles: list[Any] = []
        self._gated: list[torch.nn.Module] = []
        for name, mod in model.named_modules():
            lora_a = getattr(mod, "lora_A", None)
            lora_b = getattr(mod, "lora_B", None)
            scaling_dict = getattr(mod, "scaling", None)
            if (
                not isinstance(lora_a, torch.nn.ModuleDict)
                or not isinstance(lora_b, torch.nn.ModuleDict)
                or not isinstance(scaling_dict, dict)
                or adapter_name not in lora_a
            ):
                continue
            a: Any = lora_a[adapter_name]
            b_mod: Any = lora_b[adapter_name]
            a_w = cast(torch.nn.Parameter, a.weight)
            b_w = cast(torch.nn.Parameter, b_mod.weight)
            experts = int(getattr(mod, "num_experts", 1)) if hasattr(mod, "parameter_name") else 1
            if a_w.shape[0] != max_rank * experts or b_w.shape[1] != max_rank * experts:
                raise ValueError(f"{name}: LoRA rank {a_w.shape[0]} != {max_rank} x {experts} experts")
            scaling = float(scaling_dict[adapter_name])
            stem = name.removeprefix(PEFT_PREFIX)
            if not hasattr(mod, "parameter_name"):
                self.modules.append(LoraModule(stem, a_w, b_w, scaling))
                self._handles.append(a.register_forward_hook(self._hook))
                continue
            parametrize.register_parametrization(a, "weight", _RowGate(self))
            self._gated.append(a)
            self.modules.append(LoraModule(stem, a_w, b_w, scaling, experts, str(mod.parameter_name)))
        if not self.modules:
            raise ValueError(f"model has no LoRA modules for adapter {adapter_name!r}")

    def _hook(self, _mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor | None:
        if self.b >= self.max_rank:
            return None
        key = (out.device, out.dtype)
        mask = self._masks.get(key)
        if mask is None:
            mask = (torch.arange(self.max_rank, device=out.device) < self.b).to(out.dtype)
            self._masks[key] = mask
        return out * mask

    def set(self, b: int) -> None:
        if not 1 <= b <= self.max_rank:
            raise ValueError(f"truncation rank {b} outside [1, {self.max_rank}]")
        if b != self.b:
            self._masks.clear()
        self.b = b

    @contextlib.contextmanager
    def at_rank(self, b: int) -> Iterator[None]:
        prev = self.b
        self.set(b)
        try:
            yield
        finally:
            self.set(prev)

    def active(self, lo: int, hi: int) -> torch.Tensor:
        """Boolean mask over the ``R`` rank components, true on ``[lo, hi)``."""
        idx = torch.arange(self.max_rank)
        return (idx >= lo) & (idx < hi)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for a in self._gated:
            parametrize.remove_parametrizations(a, "weight", leave_parametrized=False)
        self._gated.clear()

    def parameters(self) -> list[tuple[torch.nn.Parameter, int]]:
        """Every LoRA parameter paired with its rank axis (``0`` for ``A``, ``1`` for ``B``)."""
        out: list[tuple[torch.nn.Parameter, int]] = []
        for m in self.modules:
            out.append((m.a, 0))
            out.append((m.b, 1))
        return out

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Full-rank fp32 unscaled factors in standard PEFT key layout (for resumable checkpoints)."""
        out: dict[str, torch.Tensor] = {}
        for m in self.modules:
            out[f"{PEFT_PREFIX}{m.name}.lora_A.weight"] = m.a.detach().float().cpu().contiguous()
            out[f"{PEFT_PREFIX}{m.name}.lora_B.weight"] = m.b.detach().float().cpu().contiguous()
        return out

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        expected = set(self.state_dict())
        if set(state) != expected:
            raise ValueError(f"adapter keys differ: {sorted(set(state) ^ expected)[:3]}")
        with torch.no_grad():
            for m in self.modules:
                m.a.copy_(state[f"{PEFT_PREFIX}{m.name}.lora_A.weight"])
                m.b.copy_(state[f"{PEFT_PREFIX}{m.name}.lora_B.weight"])

    def prefix(self, r: int) -> dict[str, torch.Tensor]:
        """Rank-``r`` standalone PEFT tensor dict with ``m.scaling`` folded into ``B``."""
        return prefix_tensors(self.modules, self.max_rank, r)


def build_lora_config(
    rank: int,
    *,
    alpha: float | None = None,
    projections: Sequence[str] = ALL_PROJ,
    layers: tuple[int, int] | None = None,
    target_modules: str | Sequence[str] | None = None,
    extra_target_parameters: Sequence[str] | None = None,
    task_type: str | None = "CAUSAL_LM",
) -> Any:
    from peft import LoraConfig

    tm: str | list[str]
    if target_modules is not None:
        tm = target_modules if isinstance(target_modules, str) else list(target_modules)
    else:
        tm = target_regex(projections, layers)
    tp = (
        list(extra_target_parameters) if extra_target_parameters is not None else target_parameters(projections, layers)
    )
    eff_alpha: Any = float(alpha) if alpha is not None else rank
    return LoraConfig(
        r=rank,
        lora_alpha=eff_alpha,
        target_modules=tm,
        target_parameters=tp or None,
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
        use_dora=False,
        init_lora_weights=True,
        task_type=task_type,
    )


def wrap_model(
    model: torch.nn.Module,
    *,
    rank: int,
    alpha: float | None = None,
    projections: Sequence[str] = ALL_PROJ,
    layers: tuple[int, int] | None = None,
    target_modules: str | Sequence[str] | None = None,
    extra_target_parameters: Sequence[str] | None = None,
    task_type: str | None = "CAUSAL_LM",
    init_seed: int = 0,
    adapter_name: str = "default",
) -> tuple[Any, RankGate]:
    """PEFT-wrap ``model`` with fp32 LoRA factors, freeze base weights, and attach ``RankGate``."""
    from peft import get_peft_model

    torch.manual_seed(init_seed)
    cfg = build_lora_config(
        rank,
        alpha=alpha,
        projections=projections,
        layers=layers,
        target_modules=target_modules,
        extra_target_parameters=extra_target_parameters,
        task_type=task_type,
    )
    peft_model = get_peft_model(model, cfg, adapter_name=adapter_name, autocast_adapter_dtype=True)
    for n, p in peft_model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    gate = RankGate(peft_model, rank, adapter_name=adapter_name)
    if target_modules is None:
        bad_towers = ("visual", "vision_tower", "audio_tower", "mtp", "lm_head")
        stray = [m.name for m in gate.modules if any(tok in m.name.split(".") for tok in bad_towers)]
        if stray:
            raise ValueError(f"LoRA matched non-language-model modules: {stray[:3]}")
        expected_tp = target_parameters(projections, layers)
        stacks = sum(m.experts > 1 for m in gate.modules)
        if bool(stacks) != bool(expected_tp):
            raise ValueError(f"expert projections {expected_tp} matched {stacks} expert stacks")
    return peft_model, gate


def resolve_model_class(base_dir: Path) -> Any:
    """Resolve the ``transformers`` model class from ``config.json`` (or fall back to ``AutoModelForCausalLM``)."""
    import transformers

    cfg_path = Path(base_dir) / "config.json"
    if cfg_path.exists():
        archs = json.loads(cfg_path.read_text()).get("architectures") or []
        for arch in archs:
            if hasattr(transformers, arch):
                return getattr(transformers, arch)
    return transformers.AutoModelForCausalLM


def load_base_model(base_dir: Path | str, *, device: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> Any:
    """Load any Hugging Face CausalLM or ConditionalGeneration checkpoint ready for LoRA wrapping."""
    import transformers

    path = Path(base_dir)
    cls = resolve_model_class(path) if path.exists() else transformers.AutoModelForCausalLM
    # Multimodal Gemma 4 checkpoints include an audio tower without SDPA support; scope SDPA to text_config.
    attn: Any = {"text_config": "sdpa"} if "Gemma4" in cls.__name__ else "sdpa"
    try:
        model = cls.from_pretrained(
            str(base_dir),
            dtype=dtype,
            device_map=device if device != "cpu" else None,
            attn_implementation=attn,
        )
    except (ValueError, TypeError):
        model = cls.from_pretrained(
            str(base_dir),
            dtype=dtype,
            device_map=device if device != "cpu" else None,
        )
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model
