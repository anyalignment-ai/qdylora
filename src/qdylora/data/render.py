"""Generic chat-template JSONL renderer producing ``{"id", "tokens", "weights"}`` SFT training files.

Accepts input JSONL rows in either standard OpenAI/HF chat format::

    {"id": "001", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

or prompt/response format::

    {"id": "001", "prompt": "...", "response": "...", "system": "... (optional)", "reasoning": "... (optional)"}

Renders through ``tokenizer.apply_chat_template`` so Qwen 3.5/3.8, Gemma 4, Llama 3, Mistral, Qwen 2.5/3,
and custom tokenizers produce exact prompt-masked ``weights`` (0 on prompt, 1 on assistant completion).
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from ..peft.checkpoint_io import atomic_json, sha256_file

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def _normalize_messages(raw: dict[str, Any], idx: int, default_system: str | None) -> tuple[str, list[dict[str, str]]]:
    rid = str(raw.get("id", f"row-{idx:06d}"))
    if "messages" in raw:
        msgs = [
            {"role": str(m["role"]), "content": unicodedata.normalize("NFC", str(m["content"]))}
            for m in raw["messages"]
        ]
    elif "prompt" in raw and ("response" in raw or "answer" in raw):
        ans = unicodedata.normalize("NFC", str(raw.get("response", raw.get("answer"))))
        if raw.get("reasoning"):
            thought = unicodedata.normalize("NFC", str(raw["reasoning"])).strip()
            ans = f"<think>\n{thought}\n</think>\n\n{ans.strip()}"
        msgs = []
        sys_prompt = raw.get("system", default_system)
        if sys_prompt:
            msgs.append({"role": "system", "content": unicodedata.normalize("NFC", str(sys_prompt))})
        msgs.append({"role": "user", "content": unicodedata.normalize("NFC", str(raw["prompt"]))})
        msgs.append({"role": "assistant", "content": ans})
    else:
        raise ValueError(f"Row {rid}: expected 'messages' or ('prompt' + 'response'/'answer')")
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        raise ValueError(f"Row {rid}: conversation must end with an 'assistant' turn")
    if default_system and msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": default_system}, *msgs]
    return rid, msgs


def _apply_template(tokenizer: Any, msgs: list[dict[str, str]], add_gen: bool, thinking: bool | None) -> list[int]:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen}
    if thinking is not None:
        kwargs["enable_thinking"] = thinking
    try:
        text = str(tokenizer.apply_chat_template(msgs, **kwargs))
    except TypeError:
        kwargs.pop("enable_thinking", None)
        text = str(tokenizer.apply_chat_template(msgs, **kwargs))
    out = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [int(x) for x in out]


def render_conversation(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    thinking: bool | None = False,
) -> tuple[list[int], list[int]]:
    """Render ``messages`` to ``(tokens, weights)`` with weight 0 on the prompt prefix and 1 on the final turn."""
    prompt_ids = _apply_template(tokenizer, messages[:-1], add_gen=True, thinking=thinking)
    full_ids = _apply_template(tokenizer, messages, add_gen=False, thinking=thinking)
    # Handle templates whose generation prompt appends an empty thinking channel (e.g. Gemma 4 12B+ thinking=False)
    # that ``apply_chat_template(messages, add_generation_prompt=False)`` omits unless spliced onto the prompt.
    if full_ids[: len(prompt_ids)] == prompt_ids and len(full_ids) > len(prompt_ids):
        n_prompt = len(prompt_ids)
        tokens = full_ids
    else:
        # Render completion directly after the exact generation prompt so serving and training prefixes match.
        eos_text = getattr(tokenizer, "eos_token", None) or ""
        for cand in ("<|im_end|>", "<turn|>", "<|eot_id|>"):
            ids = tokenizer(cand, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                eos_text = cand
                break
        comp_ids = [
            int(x) for x in tokenizer(messages[-1]["content"].strip() + eos_text, add_special_tokens=False)["input_ids"]
        ]
        n_prompt = len(prompt_ids)
        tokens = prompt_ids + comp_ids
    weights = [0] * n_prompt + [1] * (len(tokens) - n_prompt)
    return tokens, weights


def render_jsonl(
    source_path: Path,
    out_path: Path,
    tokenizer: Any,
    *,
    max_tokens: int = 16384,
    thinking: bool | None = False,
    default_system: str | None = None,
) -> dict[str, Any]:
    """Render a raw chat JSONL into ``out_path`` + ``<stem>.manifest.json``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = dropped = total_tokens = supervised_tokens = 0
    with source_path.open(encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        for idx, line in enumerate(src):
            if not line.strip():
                continue
            raw = json.loads(line)
            rid, msgs = _normalize_messages(raw, idx, default_system)
            tokens, weights = render_conversation(tokenizer, msgs, thinking=thinking)
            if len(tokens) > max_tokens or sum(weights[1:]) == 0:
                dropped += 1
                continue
            dst.write(json.dumps({"id": rid, "tokens": tokens, "weights": weights}) + "\n")
            rendered += 1
            total_tokens += len(tokens)
            supervised_tokens += sum(weights[1:])
    manifest = {
        "version": "qdylora-render-v1",
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "thinking": thinking,
        "max_tokens": max_tokens,
        "counts": {"rendered": rendered, "dropped": dropped},
        "tokens": {"total": total_tokens, "supervised": supervised_tokens},
    }
    manifest_path = out_path.with_name(out_path.name.removesuffix(".jsonl") + ".manifest.json")
    atomic_json(manifest_path, manifest)
    return manifest
