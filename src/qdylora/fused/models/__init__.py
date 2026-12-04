"""Built-in fused model architectures registered on import."""

from .gemma4 import Gemma4FusedModel
from .llama_like import LlamaLikeFusedModel
from .qwen3_5 import Qwen35FusedModel

__all__ = ["Gemma4FusedModel", "LlamaLikeFusedModel", "Qwen35FusedModel"]
