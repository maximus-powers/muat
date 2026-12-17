"""Explicitly disable model-repository code for every tokenizer load."""

from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


def load_tokenizer(
    source: Path | str, *, trust_remote_code: bool = False, **options: Any
) -> Any:
    if trust_remote_code:
        raise ValueError("Repository code is disabled")
    factory: Any = AutoTokenizer
    return factory.from_pretrained(source, trust_remote_code=False, **options)
