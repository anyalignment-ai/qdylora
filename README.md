# `qdylora`: Hardware-Adaptive NVFP4 / FP8 / BF16 Nested-Rank LoRA

Train **one** LoRA run at maximum rank $R$ (e.g. $R = 16$), dynamically sampling prefix ranks $b \in \{1, 2, 4, 8, 16\}$ across steps, and export **standalone, zero-overhead Hugging Face `peft` adapters at every prefix rank** from that single run.

On a Modal **NVIDIA Blackwell B300** with **NVFP4** (`BlockWise1x16` hardware Tensor Core GEMMs) and packed manual-backward Triton kernels, `qdylora` cuts a full 27B/26B nested-rank SFT run from **136 minutes (`$13.49`)** in naive HF+PEFT hooks down to **34 minutes (`$4.39`)**—while automatically adapting to **FP8** on Hopper (`H200` / `H100`) or **BF16** / **CPU** anywhere else.

---

## Key Capabilities

1. **Prefix-Invariant Nested LoRA (`qdylora.peft` — PR-ready for `huggingface/peft`):**
   - Constant $\alpha / R$ scaling via `RankGate` (forward code mask for 2D `nn.Linear` + weight parametrization for 3D MoE `target_parameters` expert stacks), paired with `MaskedAdamW` (isolated FP32 moments + per-rank bias-correction step clocks + 2-kernel Triton CUDA fusion).
   - Every exported prefix adapter (`qdylora_r16_r1`, `r2`, `r4`, `r8`, `r16`) is a **standard `peft` checkpoint** (`adapter_config.json` + `adapter_model.safetensors`) ready for `PeftModel.from_pretrained`, vLLM, or SGLang.
2. **Hardware-Adaptive Quantized Fused Engine (`qdylora.fused`):**
   - `--precision auto` selects **`nvfp4`** on Blackwell (`B300`/`B200`), **`fp8`** on Hopper (`H200`/`H100`), or **`bf16`** elsewhere.
   - Built-in fused forward/backward implementations for:
     - **Qwen 3.5 / 3.8** (`qwen3_5`: hybrid gated GQA + Gated DeltaNet),
     - **Gemma 4** (`gemma4`, `gemma4_unified`: E2B, E4B, 12B, **26B-A4B with 3D routed MoE `--experts`**, and 31B, including custom Triton Flash attention for `head_dim=512`),
     - **Llama 3 / Mistral / Qwen 3** (`llama`, `mistral`, `qwen3`: RoPE + optional QK-norm + GQA + SwiGLU).
   - **Universal Fallback (`engine="auto"`):** Any other Hugging Face model automatically trains on GPU or CPU via `HfEngine` (`peft` + `RankGate` + Triton `FusedMaskedAdamW`), or can register a custom `FusedModelBase` via `@register_fused_model`.
3. **One-Command Modal Cloud Launching (`modal_app/`):**
   - Optional `[modal]` extra launches runs across `B300`, `B200`, `H200`, `H100`, or `--gpu auto` (whichever card allocates first, automatically matching `nvfp4` or `fp8` to the allocated GPU!).
4. **ThinkingMachines / Tinker Stack Offer (`qdylora.tinker`):**
   - Clean protocol spec, client datum/schedule driver, and drop-in ~120-line worker runtime reference (`TinkerWorkerRuntime`) showing how Tinker can offer native nested-rank LoRA.

---

## Installation

```bash
# Core library + CLI (torch, transformers, peft, safetensors)
uv sync

# With optional Modal cloud runners, W&B logging, or Qwen GDN kernels:
uv sync --extra modal --extra wandb
```

---

## Quickstart

### 1. Launch on Modal (`B300` / `B200` / `H200` / `H100`)

```bash
# End-to-end GPU smoke test (tiny Qwen 3.5 + Gemma 4 incl. 3D MoE experts + Triton kernel check)
uv run --extra modal modal run modal_app/train.py --action smoke --gpu L4

# Fetch weights into persistent Modal volume (`qdylora-hf-cache`)
uv run --extra modal modal run modal_app/train.py --action fetch --model gemma4-a4b
uv run --extra modal modal run modal_app/train.py --action fetch --model qwen3.8-27b

# Render local chat JSONL (`{"messages": [...]}`) with the model's native chat template
uv run --extra modal modal run modal_app/train.py --action render \
  --model gemma4-a4b --local-source my_sft.jsonl --data sft_train.jsonl

# Train on whichever GPU is available (B300 -> B200 -> H200 -> H100), auto-selecting NVFP4 or FP8!
uv run --extra modal modal run modal_app/train.py --action train \
  --model gemma4-a4b --experts --data sft_train.jsonl --run gemma-a4b-qdylora --gpu auto

# Or pin Blackwell B300 explicitly with NVFP4, or run a throughput/cost ladder:
uv run --extra modal modal run modal_app/train.py --action ladder \
  --model qwen3.8-27b --data sft_train.jsonl --gpu B300 --precisions bf16,fp8,nvfp4
```

Built-in `--model` presets include `qwen3.8-27b`, `qwen3.5-27b`, `gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`, `gemma4-a4b`, `gemma4-31b`, `llama3.3-70b`, **or any Hugging Face `org/repo[@revision]`**.

### 2. Local CLI (Single Workstation GPU or CPU)

```bash
# Render chat JSONL
uv run qdylora render --source my_sft.jsonl --out rendered.jsonl --model google/gemma-4-E4B-it

# Preview deterministic split, token count, and WSD/cosine schedule
uv run qdylora plan --data rendered.jsonl --model /path/to/checkpoint

# Train and export standalone PEFT adapters for ranks 1, 2, 4, 8, 16
uv run qdylora train --run demo-r16 --data rendered.jsonl --model /path/to/checkpoint --precision auto

# Optional: merge a chosen prefix adapter into a standalone sharded HF checkpoint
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

---

## Architecture & Integration Guides

- [**HF / `peft` PR Extraction Guide**](docs/peft-pr-guide.md) — 1-to-1 file map for lifting `src/qdylora/peft/` into `huggingface/peft`.
- [**ThinkingMachines / Tinker Integration Spec**](docs/tinker-integration.md) — Exact 3-point RPC extension + reference worker runtime (`src/qdylora/tinker/`).
- [**Extending to New Model Types**](docs/extending-models.md) — Zero-code `HfEngine` support vs. ~100-line `@register_fused_model` custom backends.

---

## License

MIT — see [LICENSE](LICENSE).
