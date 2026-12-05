# `qdylora`: Nested-Rank LoRA with NVFP4 / FP8 / BF16 Kernels

Train one LoRA run at maximum rank $R$ (for example $R = 16$, or `--levels 4,8,16,32,64,128`), sampling prefix ranks across optimizer steps, and export standard Hugging Face `peft` adapters at each prefix rank from that run.

On Modal NVidia B300s, the NVFP4 fused engine runs a 27B/26B nested-rank SFT job in 34 minutes (`$4.39`), compared with 136 minutes (`$13.49`) using HF+PEFT forward hooks, and falls back to FP8 on H200/H100 or BF16/CPU elsewhere.

## Overview

- `qdylora.peft`: Constant $\alpha / R$ prefix gating (`RankGate`) for 2D `nn.Linear` layers and 3D MoE `target_parameters` expert stacks, paired with `MaskedAdamW` (isolated FP32 moments, per-rank bias-correction step counters, and a 2-kernel Triton CUDA implementation). Exports standard `peft` adapter directories (`adapter_config.json` + `adapter_model.safetensors`) for `PeftModel.from_pretrained`, vLLM, or SGLang.
- `qdylora.fused`: Manual-backward quantized engine where `--precision auto` selects `nvfp4` on B300/B200, `fp8` on H200/H100, or `bf16` elsewhere. Includes fused implementations for:
  - Qwen 3.5 / 3.8 (`qwen3_5`: hybrid gated GQA + Gated DeltaNet),
  - Gemma 4 (`gemma4`, `gemma4_unified`: E2B, E4B, 12B, 26B-A4B with 3D routed MoE `--experts`, and 31B, with Triton Flash attention for `head_dim=512`),
  - Llama 3 / Mistral / Qwen 3 (`llama`, `mistral`, `qwen3`: RoPE + optional QK-norm + GQA + SwiGLU).
  - Unregistered Hugging Face models run on GPU or CPU through `HfEngine` (`engine="auto"`), or can register a `FusedModelBase` subclass via `@register_fused_model`.
- `modal_app/`: Optional `[modal]` runners for `B300`, `B200`, `H200`, `H100`, or `--gpu auto` (allocating the first available GPU from the priority list and matching `nvfp4` or `fp8` to the card).
- `qdylora.tinker`: Wire protocol types, client datum/schedule helpers, and a reference worker runtime (`TinkerWorkerRuntime`) for supporting nested-rank LoRA in ThinkingMachines Tinker.

## Installation

```bash
# Core library + CLI (torch, transformers, peft, safetensors)
uv sync

# With optional Modal runners, W&B logging, or Qwen GDN kernels:
uv sync --extra modal --extra wandb
```

## Quickstart

### 1. Launch on Modal (`B300` / `B200` / `H200` / `H100`)

```bash
# End-to-end GPU smoke test (tiny Qwen 3.5 + Gemma 4 incl. 3D MoE experts + Triton kernel check)
uv run --extra modal modal run modal_app/train.py --action smoke --gpu L4

# Fetch weights into persistent Modal volume (`qdylora-hf-cache`)
uv run --extra modal modal run modal_app/train.py --action fetch --model gemma4-a4b
uv run --extra modal modal run modal_app/train.py --action fetch --model qwen3.8-27b

# Render local chat JSONL (`{"messages": [...]}`) with the model's chat template
uv run --extra modal modal run modal_app/train.py --action render \
  --model gemma4-a4b --local-source my_sft.jsonl --data sft_train.jsonl

# Train on whichever GPU is available (B300 -> B200 -> H200 -> H100), auto-selecting NVFP4 or FP8
uv run --extra modal modal run modal_app/train.py --action train \
  --model gemma4-a4b --experts --data sft_train.jsonl --run gemma-a4b-qdylora --gpu auto

# Pin B300 explicitly or run a throughput/cost ladder across precisions:
uv run --extra modal modal run modal_app/train.py --action ladder \
  --model qwen3.8-27b --data sft_train.jsonl --gpu B300 --precisions bf16,fp8,nvfp4
```

Built-in `--model` presets: `qwen3.8-27b`, `qwen3.5-27b`, `gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`, `gemma4-a4b`, `gemma4-31b`, `llama3.3-70b`, or any Hugging Face `org/repo[@revision]`.

### 2. Local CLI (Workstation GPU or CPU)

```bash
# Render chat JSONL
uv run qdylora render --source my_sft.jsonl --out rendered.jsonl --model google/gemma-4-E4B-it

# Preview deterministic split, token count, and WSD/cosine schedule
uv run qdylora plan --data rendered.jsonl --model /path/to/checkpoint

# Train and export PEFT adapters for each prefix rank (e.g. default 1,2,4,8,16 or custom --levels)
uv run qdylora train --run demo-r16 --data rendered.jsonl --model /path/to/checkpoint --precision auto

# Optional: merge a prefix adapter into a sharded HF checkpoint
uv run qdylora merge --base /path/to/checkpoint --adapter runs/demo-r16/exports/qdylora_r16_r4 --out ./merged-r4 --verify
```

### 3. Minimal Python API (`huggingface/peft`-compatible)

```python
from pathlib import Path
from qdylora.peft import MaskedAdamW, RankSampler, export_prefixes, load_base_model, wrap_model

base = load_base_model("Qwen/Qwen3-8B", device="cuda")
peft_model, gate = wrap_model(base, rank=16)  # or projections=(*ALL_PROJ, *EXPERT_PROJ) for MoE
opt = MaskedAdamW(gate.parameters(), max_rank=16)
sampler = RankSampler(levels=(1, 2, 4, 8, 16), seed=0)

for step, batch in enumerate(dataloader):
    b = sampler.sample(step)
    with gate.at_rank(b):
        loss = peft_model(**batch).loss
        loss.backward()
    opt.step(gate.active(0, b), lr=2e-4)
    opt.zero_grad()

export_prefixes(gate, Path("./exports"), levels=(1, 2, 4, 8, 16))
```

## Architecture & Integration Guides

- [`huggingface/peft` Upstream Mapping](docs/peft-pr-guide.md) — Module layout and design notes for porting `src/qdylora/peft/` into `huggingface/peft`.
- [ThinkingMachines / Tinker Integration Notes](docs/tinker-integration.md) — Three-field RPC extension and reference worker runtime (`src/qdylora/tinker/`).
- [Extending to New Model Types](docs/extending-models.md) — Generic `HfEngine` fallback vs. registering a `FusedModelBase` backend.

## References

`qdylora` was built for AnyAlignment's low-rank alignment experiments in [The Shoggoth's Mask](https://blog.anyalignment.ai/2026/11/28/the-shoggoths-mask.html) and builds on:

- Edward J. Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (`arXiv:2106.09685`).
- Mojtaba Valipour, Mehdi Rezagholizadeh, Ivan Kobyzev, and Ali Ghodsi (2022), [DyLoRA: Parameter-Efficient Tuning of Pre-trained Models using Dynamic Search-Free Low-Rank Adaptation](https://arxiv.org/abs/2210.07558) (`arXiv:2210.07558`).
- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (`arXiv:2305.14314`).
- Hossein Rajabzadeh et al. (2024), [QDyLoRA: Quantized Dynamic Low-Rank Adaptation for Efficient Large Language Model Tuning](https://arxiv.org/abs/2402.10462) (`arXiv:2402.10462`). Unlike Valipour et al. and Rajabzadeh et al., this implementation holds the scaling factor constant at $\alpha / R$ rather than $\alpha / b$, updates the active prefix $[0, b)$ with per-rank AdamW step counters (`MaskedAdamW`) so truncated prefixes export directly as standard `peft` adapters without recalibration, and runs frozen base linear layers in hardware NVFP4 or FP8 Tensor Core GEMMs across both forward and backward passes rather than NF4 weight-only dequantization.
- Aditya Kusupati et al. (2022), [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (`arXiv:2205.13147`).

## License

MIT — see [LICENSE](LICENSE).
