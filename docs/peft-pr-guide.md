# Extracting `qdylora.peft` into a `huggingface/peft` Pull Request

`src/qdylora/peft/` is intentionally isolated with **zero** dependencies on Triton custom model engines, dataset formats, or cloud runners—it imports only `torch`, `peft`, and `safetensors`.

## Why Prefix-Invariant Nested LoRA Belongs in `peft`

Stock `peft` currently requires training $K$ separate jobs to sweep or deploy adapters across ranks $r \in \{1, 2, 4, 8, 16\}$. Original DyLoRA (Valipour et al., 2022) rescaled by $\alpha / b$ at sampled rank $b$ and updated only index $b$, which makes the effective scale of prefix components $[0, r)$ depend on $b$ and leaves intermediate ranks untrained when sampling a sparse power-of-two grid.

`qdylora.peft` solves both issues cleanly on top of `PeftModel`:

1. **Constant $\alpha / R$ Scaling (`RankGate`):** Keep `lora_alpha / R` fixed across all sampled truncation ranks $b \in \mathcal{L} \subseteq [1, R]$.
   - For standard 2D `nn.Linear` LoRA layers, a lightweight forward hook on `lora_A[adapter_name]` masks components $[b, R)$ to zero.
   - For 3D Mixture-of-Experts `target_parameters` (`lora_A` `[E*R, in]` expert-major, `lora_B` `[out, R*E]` rank-major), a `torch.nn.utils.parametrize` row gate masks inactive rows of `lora_A.weight`.
2. **Per-Component Moment & Clock Isolation (`MaskedAdamW`):** Standard `torch.optim.AdamW` drifts inactive ranks via momentum carry-over, decoupled weight decay, and global bias-correction step counters. `MaskedAdamW` updates **only** the active slice along the rank axis (`rank_stride`), maintaining a length-$R$ step-counter vector `steps[r]` for bias correction (with an optional 2-kernel Triton CUDA fast path in `_optim_triton.py`).
3. **Zero-Friction Inference Export (`export_prefixes`):** Because inactive components receive zero forward signal and zero optimizer drift, slicing `A[:r]` and folding $\alpha / R$ into `B[:, :r]` with `lora_alpha = r` produces **standard, unmodified `peft` adapter directories** (`adapter_config.json` + `adapter_model.safetensors`) that `PeftModel.from_pretrained`, vLLM, SGLang, and TGI load with zero inference changes.

## 1-to-1 File Mapping into `huggingface/peft`

| `qdylora` Module | Target Location in `huggingface/peft` | Role |
| --- | --- | --- |
| `src/qdylora/peft/gate.py` | `src/peft/tuners/lora/nested.py` | `RankGate`, `RankSampler`, `_RowGate` (2D hook + 3D `target_parameters` parametrization), `prefix_tensors` |
| `src/qdylora/peft/optim.py` | `src/peft/optimizers/masked_adamw.py` | `MaskedAdamW` (PyTorch reference + `rank_stride` for 2D & 3D MoE stacks) |
| `src/qdylora/peft/_optim_triton.py` | `src/peft/optimizers/_masked_adamw_triton.py` | Optional CUDA 2-kernel Triton fused norm + masked update |
| `src/qdylora/peft/export.py` | `src/peft/tuners/lora/nested.py` (`save_nested_prefixes`) | Helper method `peft_model.save_nested_prefixes(save_directory, ranks=[1, 2, 4, 8, 16])` |
| `tests/test_peft_core.py` | `tests/test_lora_nested.py` | CPU tests verifying 2D & 3D prefix invariance (`< 1e-6`), moment isolation, and `PeftModel.from_pretrained` roundtrip |

## Minimal End-User UX Proposed for `peft`

```python
from peft import LoraConfig, get_peft_model
from qdylora.peft import MaskedAdamW, RankGate, RankSampler, export_prefixes

peft_model = get_peft_model(base_model, LoraConfig(r=16, lora_alpha=16, target_modules="all-linear"))
gate = RankGate(peft_model, max_rank=16)
opt = MaskedAdamW(gate.parameters(), max_rank=16)
sampler = RankSampler(levels=(1, 2, 4, 8, 16), seed=42)

for step, batch in enumerate(dataloader):
    b = sampler.sample(step)
    with gate.at_rank(b):
        loss = peft_model(**batch).loss
        loss.backward()
    opt.step(gate.active(0, b), lr=2e-4)
    opt.zero_grad()

# Export 5 standalone standard PEFT adapters from a single training run!
export_prefixes(gate, Path("./adapters"), levels=(1, 2, 4, 8, 16))
```
