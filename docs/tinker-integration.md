# Nested-Rank LoRA (`qDyLoRA`) in ThinkingMachines / Tinker

Tinker's training lifecycle (`create_lora_training_client` -> `forward_backward` -> `optim_step` -> `save_weights_for_sampler`) keeps LoRA factor tensors and AdamW moments on the worker GPUs. Because rank truncation and moment masking happen inside the worker's forward/backward and optimizer steps, nested-rank LoRA cannot be implemented purely on the client side, but requires ~120 lines of worker changes to train and export multiple prefix ranks (`r=1, 2, 4, 8, 16, ...`) from one SFT or RLVR session.

`src/qdylora/tinker/` contains the wire types, client schedule driver, and a reference worker runtime (`TinkerWorkerRuntime`).

## Worker Changes

Assume a session is initialized at maximum rank $R$ (`create_lora_training_client(base_model=..., rank=R)`):

### 1. `forward_backward`: Constant-Scale Prefix Mask (`active_rank: int | None`)
- Keep the LoRA scaling factor constant at $\alpha / R$ across all steps (rather than $\alpha / b$, which makes prefix weights depend on the active rank).
- When `active_rank = b < R` is set on `ForwardBackwardRequest`:
  - 2D projections (`A: [R, in]`, `B: [out, R]`): Either slice `A[:b]` and `B[:, :b]` for the microbatch's LoRA GEMMs (reducing LoRA FLOPs proportionally to $b / R$, as in `qdylora.fused.GroupLinear.refresh(b)`) or mask `x @ A.T` by `(arange(R) < b)`.
  - 3D MoE expert stacks (`A: [E, R, in]`, `B: [E, out, R]`): Slice `A[:, :b, :]` and `B[:, :, :b]` (padded to a multiple of 8 in `bf16` when using `grouped_mm` for 16-byte alignment; see `src/qdylora/fused/experts.py`).

### 2. `optim_step`: Per-Component `MaskedAdamW` (`active_mask: list[bool] | None`)
- Unmasked AdamW perturbs inactive components $[b, R)$ even when their gradient is zero: momentum $m$ carries over from earlier steps, decoupled weight decay shrinks inactive weights, and a scalar step counter $t$ advances bias correction $1 - \beta^t$.
- Replace the worker's LoRA AdamW update with `MaskedAdamW` (`src/qdylora/peft/optim.py` + 2-kernel Triton `src/qdylora/peft/_optim_triton.py`):
  - Track a vector `steps: int64[R]` per session.
  - Compute FP64 gradient clipping norm over `active_mask` only.
  - Increment `steps[active_mask] += 1` and update `p`, `m`, `v` only where `active_mask[r]` is true.
  - Supports both prefix updates (`active_mask = [0..b)`) and the `frozen_lower` block-coordinate variant (`active_mask = [prev_level..b)`).

### 3. `save_weights_for_sampler`: Prefix Slicing (`prefix_rank: int | None`)
- When `prefix_rank = r` is requested:
  - Export `A_r = A[:r]` and `B_r = B[:, :r] * (alpha / R)` with `r = lora_alpha = r`.
  - Each exported sampler checkpoint has the same layout as a standard fixed-rank LoRA adapter, so no changes are needed in the inference/sampling fleet.

## Local Parity Check

`tests/test_tinker_stack.py` checks that `TinkerWorkerRuntime` (`src/qdylora/tinker/worker_ref.py`) driven by `TinkerNestedDriver` (`src/qdylora/tinker/client.py`) matches `qdylora.peft` losses, per-rank step clocks, and exported prefix tensors to `< 1e-7` across 2D linear layers and 3D MoE expert stacks.
