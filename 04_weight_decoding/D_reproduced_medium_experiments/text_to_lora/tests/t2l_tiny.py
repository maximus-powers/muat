"""Tiny word-level Llama fixtures shared by the end-to-end tests (CPU, seconds).

`build_tokenizer` makes a whitespace word-level fast tokenizer with a chat
template, `build_model` a randomly initialised 2-layer `LlamaForCausalLM`, and
`ForcedReplies` pins greedy decoding to a fixed word sequence followed by EOS
(via a pre-hook that reads the last input id and a logit bias on `lm_head`),
so graders see known outputs while every tensor still flows through the real
`generate`, PEFT, and hook code paths.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

import pytest

FULL_STACK = os.environ.get("MUAT_REQUIRE_FULL_STACK") == "1"
SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<s>", "</s>")
CHAT_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} </turn> "
    "{% endfor %}{% if add_generation_prompt %}assistant : {% endif %}"
)
BASE_WORDS: tuple[str, ...] = (
    ":",
    "</turn>",
    "A",
    "B",
    "assistant",
    "system",
    "user",
)
FORCE_LOGIT = 1.0e4
VENDORED_STACK: tuple[str, ...] = (
    "colorlog",
    "datasets",
    "evalplus",
    "huggingface_hub",
    "inflect",
    "matplotlib",
    "numpy",
    "pandas",
    "peft",
    "rouge_score",
    "safetensors",
    "termcolor",
    "tokenizers",
    "torch",
    "torchmetrics",
    "tqdm",
    "transformers",
    "wandb",
    "yaml",
)


def require(*modules: str) -> None:
    """Skip when a module is missing, unless the full stack is mandatory."""
    for name in modules:
        if FULL_STACK:
            __import__(name)
        else:
            pytest.importorskip(name)


def build_tokenizer(extra_words: Iterable[str] = ()) -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = sorted((set(BASE_WORDS) | set(extra_words)) - set(SPECIAL_TOKENS))
    vocab = {tok: i for i, tok in enumerate([*SPECIAL_TOKENS, *words])}
    core = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tok.chat_template = CHAT_TEMPLATE
    return tok


def build_model(tokenizer: Any, *, seed: int = 0, n_layers: int = 2) -> Any:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model


def random_lora_state(peft_model: Any, *, seed: int, std: float = 0.05) -> dict:
    """A random state dict with exactly the PEFT slot's keys and shapes."""
    import torch
    from peft import get_peft_model_state_dict

    gen = torch.Generator().manual_seed(seed)
    slot = get_peft_model_state_dict(peft_model)
    return {
        k: (torch.randn(v.shape, generator=gen) * std).contiguous()
        for k, v in slot.items()
    }


class ForcedReplies:
    """Greedy decoding emits `words` then EOS for every prompt in the batch."""

    def __init__(self, model: Any, tokenizer: Any, words: Sequence[str]) -> None:
        ids = [int(tokenizer.convert_tokens_to_ids(w)) for w in words]
        if not ids or tokenizer.unk_token_id in ids:
            raise ValueError(f"Forced words must be in the vocabulary: {words}")
        follow = [*ids[1:], int(tokenizer.eos_token_id)]
        self.next_id = dict(zip(ids, follow, strict=True))
        self.first_id = ids[0]
        self.model = model
        self._last: list[int] | None = None
        self._handles: list[Any] = []

    def _pre(self, _mod: Any, args: tuple[Any, ...], kwargs: dict) -> None:
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        self._last = None if ids is None else ids[:, -1].tolist()

    def _post(self, _mod: Any, _inputs: Any, logits: Any) -> Any:
        if self._last is None:
            return logits
        out = logits.clone()
        for row, tok in enumerate(self._last):
            out[row, -1, self.next_id.get(tok, self.first_id)] += FORCE_LOGIT
        return out

    def __enter__(self) -> ForcedReplies:
        inner = self.model.model
        self._handles = [
            inner.register_forward_pre_hook(self._pre, with_kwargs=True),
            self.model.lm_head.register_forward_hook(self._post),
        ]
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._last = None
