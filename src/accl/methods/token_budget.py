"""Local-only token accounting for reviewed inputs."""
import os
from functools import lru_cache


@lru_cache(maxsize=3)
def tokenizer(path=None):
    from transformers import AutoTokenizer
    path = path or os.getenv("ACCL_LOCAL_TOKENIZER")
    if not path:
        raise ValueError("Supply a local tokenizer directory")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def chunks(text, tok, size=512, overlap=64):
    if not 0 <= overlap < size:
        raise ValueError("Invalid overlap")
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for start in range(0, len(offsets), size-overlap):
        end = min(len(offsets), start+size)
        yield text[offsets[start][0]:offsets[end-1][1]]
        if end == len(offsets):
            break


def prompt_length(tok, messages):
    """Transformers can return token IDs directly or wrap them in a BatchEncoding."""
    from collections.abc import Mapping
    encoded = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if not ids or isinstance(ids[0], (list, tuple)):
        raise ValueError("Expected a single nonempty token sequence")
    return len(ids)


def fit(parts, render, tok, limit):
    """Remove whole middle sections. Account for system, TOC and chat formatting."""
    if not parts or limit <= 0:
        raise ValueError("No context or token allowance")
    keep = list(range(len(parts)))
    while keep:
        msgs = render("".join(parts[i] for i in keep))
        count = prompt_length(tok, msgs)
        if count <= limit:
            return msgs, dict(prompt_tokens=count, retained_indices=keep, prompt_limit=limit,
                              tokenizer=tok.name_or_path)
        keep.pop(len(keep)//2)
    raise ValueError("No complete section fits within the prompt budget")
