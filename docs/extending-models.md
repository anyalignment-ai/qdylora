# Extending `qdylora` to New Model Architectures

`qdylora` supports new Hugging Face model families in two complementary tiers:

## Tier 1: Zero-Code Support (`engine="auto"` or `engine="hf"`)

Out of the box, **any** Hugging Face CausalLM or ConditionalGeneration model works immediately on GPU or CPU:

1. `qdylora.peft.targets.target_regex` automatically matches standard transformer projection names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `qkv_proj`, `gate_proj`, `up_proj`, `down_proj`, `fc1`, `fc2`, `w1`, `w2`, `w3`, `in_proj_*`, `out_proj`) across both `model.layers.*` and `model.language_model.layers.*` while skipping vision/audio towers and `lm_head`.
2. For non-standard layer names, pass `target_modules="all-linear"` or any regex/list on `NestedConfig(target_modules=...)` or `wrap_model(..., target_modules=...)`.
3. On CUDA GPUs, `HfEngine` automatically disables PEFT's redundant fp32 activation input copies (`disable_input_dtype_casting`), applies chunked logsumexp cross-entropy (`loss_chunk=2048` so 16k+ sequences never materialize `[T, vocab]` fp32 tensors), and uses the 2-kernel Triton `FusedMaskedAdamW`.

## Tier 2: Custom High-Throughput Quantized Fused Backend (`@register_fused_model`)

For maximum training throughput (3×–5× faster than PyTorch autograd + native Blackwell **NVFP4** and Hopper **FP8** base GEMMs), subclass `FusedModelBase` and register your `config.model_type`:

- **Already built-in (`qdylora.fused.registered_model_types()`):**
  - `qwen3_5`: Qwen 3.5 / 3.8 hybrid gated GQA + Gated DeltaNet (`src/qdylora/fused/models/qwen3_5.py`)
  - `gemma4`, `gemma4_unified`: Gemma 4 E2B, E4B, 12B, 26B-A4B (including 3D routed MoE `--experts`), and 31B with head-512 Triton Flash attention (`src/qdylora/fused/models/gemma4.py`)
  - `llama`, `mistral`, `qwen3`, `qwen2` (bias-free): Standard RoPE + optional QK-norm + GQA + SwiGLU (`src/qdylora/fused/models/llama_like.py`)

### Adding a New `FusedModelBase` in ~100 Lines

`FusedModelBase` (`src/qdylora/fused/base.py`) already handles:
- Token embedding lookup and chunked/softcapped Triton cross-entropy head (`_head`),
- Packed & padded microbatch accumulation (`accumulate`), selective layer-boundary activation recomputation (`recompute_tokens`), and `flush()`,
- `QuantSites` host-resident NVFP4 activation amax tracking across steps.

Your subclass only implements `_build(self, lm, text, loras)` to construct `self.w1_final` and `self.layers`, using `GroupLinear` (`NVFP4` / `FP8` / `bf16` stacked projections + active-rank LoRA) and `qdylora.fused.ops` (`rms_fwd`/`rms_bwd`, `swiglu_fwd`/`swiglu_bwd_`):

```python
from qdylora.fused import FusedModelBase, GroupLinear, check_bias_free, register_fused_model


@register_fused_model("my_custom_arch")
class MyCustomFusedModel(FusedModelBase):
    def _build(self, lm, text, loras):
        self.w1_final = text.norm.weight.detach().float().contiguous()
        self.layers = [MyFusedLayer(i, layer, loras, self) for i, layer in enumerate(text.layers)]
```

See [`llama_like.py`](../src/qdylora/fused/models/llama_like.py) for a complete, minimal ~120-line implementation, and verify numerical parity against Hugging Face autograd with:

```bash
qdylora check --model /path/to/checkpoint --data rendered.jsonl --exact
```
