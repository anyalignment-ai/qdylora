# Mapping `qdylora.peft` to `huggingface/peft`

`src/qdylora/peft/` is isolated from the custom model engines, dataset format, and Modal scripts; it imports only `torch`, `peft`, and `safetensors`.

## Design Summary

Sweeping or serving adapters across ranks $r \in \{1, 2, 4, 8, 16\}$ in stock `peft` normally requires $K$ separate training runs. Original DyLoRA ([Valipour et al., 2022](https://arxiv.org/abs/2210.07558)) rescaled by $\alpha / b$ at sampled rank $b$ and updated only index $b$, which makes the effective scale of prefix components $[0, r)$ depend on $b$ and leaves intermediate ranks untrained when sampling a sparse rank grid.

`qdylora.peft` makes every prefix a valid `peft` adapter without post-hoc recalibration:

1. Constant $\alpha / R$ scaling (`RankGate`): Keep `lora_alpha / R` fixed across all sampled truncation ranks $b \in \mathcal{L} \subseteq [1, R]$.
   - For 2D `nn.Linear` LoRA layers, a forward hook on `lora_A[adapter_name]` masks components $[b, R)$ to zero.
   - For 3D Mixture-of-Experts `target_parameters` (`lora_A` `[E*R, in]` expert-major, `lora_B` `[out, R*E]` rank-major), a `torch.nn.utils.parametrize` row gate masks inactive rows of `lora_A.weight`.
2. Per-component moment and step-clock masking (`MaskedAdamW`): Standard `torch.optim.AdamW` modifies inactive ranks via momentum carry-over, decoupled weight decay, and a shared bias-correction step counter. `MaskedAdamW` updates only the active slice along the rank axis (`rank_stride`), keeping a length-$R$ step-counter vector `steps[r]` for bias correction (with an optional 2-kernel Triton CUDA implementation in `_optim_triton.py`).
3. Prefix export (`export_prefixes`): Because inactive components contribute zero forward output and receive no optimizer updates, slicing `A[:r]` and folding $\alpha / R$ into `B[:, :r]` with `lora_alpha = r` writes standard `peft` adapter directories (`adapter_config.json` + `adapter_model.safetensors`) compatible with `PeftModel.from_pretrained`, vLLM, SGLang, and TGI.

## File Mapping

| `qdylora` Module | Candidate Location in `huggingface/peft` | Role |
| --- | --- | --- |
| `src/qdylora/peft/gate.py` | `src/peft/tuners/lora/nested.py` | `RankGate`, `RankSampler`, `_RowGate` (2D hook + 3D `target_parameters` parametrization), `prefix_tensors` |
| `src/qdylora/peft/optim.py` | `src/peft/optimizers/masked_adamw.py` | `MaskedAdamW` (PyTorch reference + `rank_stride` for 2D & 3D MoE stacks) |
| `src/qdylora/peft/_optim_triton.py` | `src/peft/optimizers/_masked_adamw_triton.py` | Optional CUDA 2-kernel Triton norm + masked update |
| `src/qdylora/peft/export.py` | `src/peft/tuners/lora/nested.py` (`save_nested_prefixes`) | Helper such as `peft_model.save_nested_prefixes(save_directory, ranks=[1, 2, 4, 8, 16])` |
| `tests/test_peft_core.py` | `tests/test_lora_nested.py` | CPU tests covering 2D & 3D prefix equivalence (`< 2e-5`), moment isolation, and `PeftModel.from_pretrained` loading |

## Usage Example

```python
from pathlib import Path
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

export_prefixes(gate, Path("./adapters"), levels=(1, 2, 4, 8, 16))
```
