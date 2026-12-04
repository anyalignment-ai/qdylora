# Offering Native Nested-Rank LoRA (`qDyLoRA`) to ThinkingMachines / Tinker

Tinker's hosted training API (`create_lora_training_client` -> `forward_backward` -> `optim_step` -> `save_weights_for_sampler`) keeps LoRA factor tensors and AdamW moments resident on ThinkingMachines' GPU workers. Because rank truncation and optimizer moment masking happen *inside* the worker's forward/backward and optimizer kernels, DyLoRA cannot be emulated purely from the client SDK without worker support—yet adding it natively to Tinker's worker takes **~120 lines of code** and gives Tinker users an entire Pareto frontier of standalone adapters (`r=1, 2, 4, 8, 16, 32`) from a **single** SFT or RLVR run!

`src/qdylora/tinker/` provides the complete wire specification, client schedule driver, and a tested drop-in worker reference implementation (`TinkerWorkerRuntime`).

## The Three Minimal Worker Changes

Assume a session is created at maximum rank $R$ (`create_lora_training_client(base_model=..., rank=R)`):

### 1. `forward_backward`: Constant-Scale Prefix Mask (`active_rank: int | None`)
- Keep the LoRA scaling factor **constant at $\alpha / R$** across all steps (never $\alpha / b$, which breaks prefix invariance across ranks!).
- When `active_rank = b < R` is passed on `ForwardBackwardRequest`:
  - **2D projections (`A: [R, in]`, `B: [out, R]`):** Either slice `A[:b]` and `B[:, :b]` for the microbatch's LoRA GEMMs (which also cuts LoRA FLOPs proportionally to $b / R$, as `qdylora.fused.GroupLinear.refresh(b)` does!) or mask the $R$-dim intermediate code `x @ A.T` by `(arange(R) < b)`.
  - **3D MoE expert stacks (`A: [E, R, in]`, `B: [E, out, R]`):** Slice `A[:, :b, :]` and `B[:, :, :b]` (padded to a multiple of 8 in `bf16` if using `grouped_mm` for 16-byte alignment; see `src/qdylora/fused/experts.py`).

### 2. `optim_step`: Per-Component `MaskedAdamW` (`active_mask: list[bool] | None`)
- Standard AdamW corrupts inactive components $[b, R)$ even when their gradient is zero because momentum $m$ is non-zero from prior full-rank steps, weight decay $\lambda W$ shrinks inactive weights, and a scalar step counter $t$ mis-scales bias correction $1 - \beta^t$.
- Replace the worker's LoRA AdamW step with `MaskedAdamW` (`src/qdylora/peft/optim.py` + 2-kernel Triton `src/qdylora/peft/_optim_triton.py`):
  - Maintain a vector `steps: int64[R]` (8 bytes × $R$ per session).
  - Compute FP64 gradient clipping norm strictly over `active_mask`.
  - Increment `steps[active_mask] += 1` and update `p`, `m`, `v` **only** where `active_mask[r]` is `True`.
  - Supports both prefix updates (`active_mask = [0..b)`) and the `frozen_lower` block-coordinate variant (`active_mask = [prev_level..b)`).

### 3. `save_weights_for_sampler`: Prefix Slicing (`prefix_rank: int | None`)
- When `prefix_rank = r` is requested (or `prefix_ranks = [1, 2, 4, 8, 16]` in batch):
  - Export `A_r = A[:r]` and `B_r = B[:, :r] * (alpha / R)` with `r = lora_alpha = r`.
  - Every exported sampler artifact is an **ordinary fixed-rank LoRA adapter**—Tinker's vLLM/sampling fleet requires **zero** changes to serve `r=1`, `r=4`, or `r=16`!

## Verifying Worker Parity Locally

`tests/test_tinker_stack.py` verifies that `TinkerWorkerRuntime` (`src/qdylora/tinker/worker_ref.py`) driven by `TinkerNestedDriver` (`src/qdylora/tinker/client.py`) reproduces `qdylora.peft` losses, per-rank step clocks, and exported prefix adapters to `< 1e-7` across both 2D linear layers and 3D MoE expert stacks.
