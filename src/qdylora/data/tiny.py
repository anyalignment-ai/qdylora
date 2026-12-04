"""Tiny synthetic Qwen 3.5, Gemma 4 (all 4 variants incl. MoE), and Llama checkpoints for fast CPU/GPU tests."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch

TINY_VOCAB = 300
TINY_QWEN_LAYERS = ["linear_attention"] * 3 + ["full_attention"]
GEMMA_VARIANTS = ("ple", "keqv", "moe", "unified")

_GEMMA_COMMON: dict[str, Any] = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "global_head_dim": 32,
    "vocab_size": TINY_VOCAB,
    "sliding_window": 8,
    "max_position_embeddings": 512,
    "final_logit_softcapping": 3.0,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
}

_GEMMA_TEXT: dict[str, dict[str, Any]] = {
    "ple": {
        "attention_k_eq_v": False,
        "num_hidden_layers": 8,
        "layer_types": ["sliding_attention"] * 2
        + ["full_attention"]
        + ["sliding_attention"] * 2
        + ["full_attention", "sliding_attention", "full_attention"],
        "num_kv_shared_layers": 3,
        "hidden_size_per_layer_input": 8,
        "vocab_size_per_layer_input": TINY_VOCAB,
    },
    "keqv": {
        "attention_k_eq_v": True,
        "num_global_key_value_heads": 1,
        "num_hidden_layers": 4,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
        "hidden_size_per_layer_input": 0,
    },
    "moe": {
        "attention_k_eq_v": True,
        "num_global_key_value_heads": 1,
        "num_hidden_layers": 4,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
        "hidden_size_per_layer_input": 0,
        "enable_moe_block": True,
        "num_experts": 6,
        "top_k_experts": 2,
        "moe_intermediate_size": 16,
    },
    "unified": {
        "attention_k_eq_v": True,
        "num_global_key_value_heads": 1,
        "num_hidden_layers": 4,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
    },
}


def save_byte_tokenizer(root: Path) -> None:
    """Save a deterministic single-byte BPE tokenizer with a minimal chat template under ``root``."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    template = (
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        chat_template=template,
        bos_token="!",
        eos_token='"',
        pad_token=" ",
    ).save_pretrained(str(root))


def tiny_qwen35_model(root: Path, *, seed: int = 0) -> Path:
    """Save a tiny ``Qwen3_5ForConditionalGeneration`` (3 Gated DeltaNet + 1 full GQA layer) under ``root``."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(seed)
    text = {
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_conv_kernel_dim": 4,
        "vocab_size": TINY_VOCAB,
        "layer_types": TINY_QWEN_LAYERS,
        "full_attention_interval": 4,
        "attn_output_gate": True,
        "mtp_num_hidden_layers": 0,
        "dtype": "float32",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": None,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
    }
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_heads": 2,
        "out_hidden_size": 32,
        "num_position_embeddings": 16,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "deepstack_visual_indexes": [],
    }
    cfg = Qwen3_5Config(
        text_config=text,
        vision_config=vision,
        image_token_id=290,
        video_token_id=291,
        vision_start_token_id=292,
        vision_end_token_id=293,
        tie_word_embeddings=False,
    )
    Qwen3_5ForConditionalGeneration(cfg).eval().save_pretrained(str(root))
    save_byte_tokenizer(root)
    return root


def tiny_gemma4_model(root: Path, variant: str = "ple", *, seed: int = 0) -> Path:
    """Save a tiny ``Gemma4ForConditionalGeneration`` (``ple``, ``keqv``, ``moe``, or ``unified``)."""
    import transformers as T

    if variant not in GEMMA_VARIANTS:
        raise ValueError(f"variant must be one of {GEMMA_VARIANTS}")
    torch.manual_seed(seed)
    text = {**_GEMMA_COMMON, **_GEMMA_TEXT[variant]}
    cfg: Any
    model: Any
    if variant == "unified":
        cfg = T.Gemma4UnifiedConfig(text_config=text, vision_config=None, audio_config=None)
        model = T.Gemma4UnifiedForConditionalGeneration(cfg).eval()
    else:
        cfg = T.Gemma4Config(text_config=text, vision_config=None, audio_config=None)
        model = T.Gemma4ForConditionalGeneration(cfg).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("q_norm.weight", "k_norm.weight")):
                p.copy_(0.5 + 0.1 * torch.randn(p.shape, generator=g))
            elif p.ndim == 1:
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("embed_tokens.weight"):
                p.mul_(8.0)
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_(0.6 + 0.8 * torch.rand(b.shape, generator=g))
    model.save_pretrained(str(root))
    save_byte_tokenizer(root)
    return root


def tiny_llama_model(root: Path, *, seed: int = 0) -> Path:
    """Save a tiny ``LlamaForCausalLM`` to test generic CausalLM support and standard RoPE/SwiGLU fused layers."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=TINY_VOCAB,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(seed + 2)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:
                p.copy_(1.0 + 0.25 * torch.randn(p.shape, generator=g))
    model.save_pretrained(str(root))
    save_byte_tokenizer(root)
    return root


def write_synthetic_rendered(path: Path, n: int = 24, *, seed: int = 0, min_len: int = 6, max_len: int = 40) -> Path:
    """Write ``n`` synthetic ``render-sft`` JSONL rows + ``.manifest.json`` for tests and GPU smoke probes."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = supervised = 0
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            length = rng.randint(min_len, max_len)
            k = rng.randint(2, length - 2)
            tokens = [rng.randrange(3, 256) for _ in range(length)]
            weights = [0] * k + [1] * (length - k)
            total += length
            supervised += length - k
            f.write(json.dumps({"id": f"syn-{i:05d}", "tokens": tokens, "weights": weights}) + "\n")
    manifest = {
        "version": "synthetic",
        "slice": {"fraction": 0.1, "seed": seed},
        "counts": {"rendered": n},
        "tokens": {"total": total, "supervised": supervised},
    }
    path.with_name(path.name.removesuffix(".jsonl") + ".manifest.json").write_text(json.dumps(manifest, indent=2))
    return path
