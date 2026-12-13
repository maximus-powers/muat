"""Token-id normalization and the shared-tokenizer packet check.

Standard library only (tokenizers are duck-typed). Recent `transformers`
releases return a `BatchEncoding` mapping from
`apply_chat_template(..., tokenize=True)`; every caller goes through
`chat_token_ids`, which asks for plain ids and normalizes whatever comes back
to a non-empty flat `list[int]`.

Pool checkpoints are fed token ids produced by the anchor tokenizer, so each
checkpoint's own tokenizer must map the shared base vocabulary and the chat
delimiters to the same ids. `tokenizer_compatibility` checks that on a fixed
multi-domain packet before any weights are loaded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SHARED_BASE_VOCAB = 151643
CHAT_DELIMITERS = ("<|im_start|>", "<|im_end|>")
CHAT_KWARGS = {"enable_thinking": False}
TOKENIZER_PACKET: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "def add(a, b):\n    return a + b  # sum two numbers\n",
    "Solve for x: 3x^2 - 12 = 0, so x = \\pm 2 and \\frac{1}{2} + 0.75 = 1.25.",
    "Natalia sold 48 clips in April and half as many in May; total = 72.",
    "import numpy as np\nprint(np.arange(10).reshape(2, 5).sum(axis=1))",
    "Which gas do plants absorb? (A) oxygen (B) nitrogen (C) helium",
    "Write a haiku about autumn rain, then answer: yes or no?",
    "Translate 'bonjour le monde' to English; 中文测试，emoji 🙂 and tabs\tok.",
)


def normalize_token_ids(enc: Any) -> list[int]:
    """`BatchEncoding`, `.input_ids` objects, `[[...]]` or `[...]` -> `list[int]`."""
    ids = enc
    if isinstance(ids, Mapping):
        if "input_ids" not in ids:
            raise ValueError("token mapping has no 'input_ids'")
        ids = ids["input_ids"]
    elif hasattr(ids, "input_ids") and not isinstance(ids, list | tuple):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    ids = list(ids)
    if len(ids) == 1 and isinstance(ids[0], list | tuple):
        ids = list(ids[0])
    if not ids:
        raise ValueError("empty token id list")
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
        kinds = sorted({type(t).__name__ for t in ids})
        raise ValueError(f"token ids must be a flat list of int, got {kinds}")
    return ids


def chat_token_ids(tok: Any, messages: Sequence[Mapping[str, str]]) -> list[int]:
    """Generation-prompt ids from the tokenizer's own chat template."""
    kwargs = {"add_generation_prompt": True, "tokenize": True, "return_dict": False}
    try:
        enc = tok.apply_chat_template(list(messages), **kwargs, **CHAT_KWARGS)
    except TypeError:
        enc = tok.apply_chat_template(list(messages), **kwargs)
    return normalize_token_ids(enc)


def text_token_ids(tok: Any, text: str) -> list[int]:
    return normalize_token_ids(tok(text, add_special_tokens=False))


def tokenizer_compatibility(
    anchor_tok: Any, tok: Any, packet: Sequence[str] = TOKENIZER_PACKET
) -> dict[str, Any]:
    """Compare a checkpoint tokenizer with the anchor's on `packet`.

    Checks (a) identical ids for every packet string, (b) every base token
    (`id < SHARED_BASE_VOCAB`) used by the anchor maps to the same id in the
    checkpoint's vocabulary, (c) identical chat delimiter ids, and (d) the
    checkpoint's chat template yields a valid flat id list.
    """
    vocab = tok.get_vocab()
    mismatches: list[str] = []
    n_tokens = 0
    for k, text in enumerate(packet):
        a_ids, t_ids = text_token_ids(anchor_tok, text), text_token_ids(tok, text)
        if a_ids != t_ids:
            mismatches.append(f"packet[{k}]:ids")
        for tid, piece in zip(a_ids, anchor_tok.convert_ids_to_tokens(a_ids),
                              strict=True):
            if tid < SHARED_BASE_VOCAB:
                n_tokens += 1
                if vocab.get(piece) != tid:
                    mismatches.append(f"packet[{k}]:{piece!r}")
    for delim in CHAT_DELIMITERS:
        want = anchor_tok.convert_tokens_to_ids(delim)
        if want is None or vocab.get(delim) != want:
            mismatches.append(f"delimiter:{delim}")
    try:
        chat_ids = chat_token_ids(tok, [{"role": "user", "content": packet[0]}])
        known = set(vocab.values())
        template_ok = all(t in known for t in chat_ids)
    except (ValueError, TypeError, KeyError) as exc:
        template_ok = False
        mismatches.append(f"template:{type(exc).__name__}")
    if not template_ok and not any(m.startswith("template") for m in mismatches):
        mismatches.append("template:unknown_ids")
    return {
        "compatible": not mismatches,
        "n_mismatches": len(mismatches),
        "examples": mismatches[:8],
        "n_base_tokens_checked": n_tokens,
    }
