"""Dataset contracts, chat-template rendering, and tiny model fixtures."""

from .render import render_conversation, render_jsonl
from .rows import Batch, TrainRow, collate, load_rendered, microbatches, nll_sum, reference_nll_sum, split_rows
from .tiny import GEMMA_VARIANTS, tiny_gemma4_model, tiny_llama_model, tiny_qwen35_model, write_synthetic_rendered

__all__ = [
    "Batch",
    "GEMMA_VARIANTS",
    "TrainRow",
    "collate",
    "load_rendered",
    "microbatches",
    "nll_sum",
    "reference_nll_sum",
    "render_conversation",
    "render_jsonl",
    "split_rows",
    "tiny_gemma4_model",
    "tiny_llama_model",
    "tiny_qwen35_model",
    "write_synthetic_rendered",
]
