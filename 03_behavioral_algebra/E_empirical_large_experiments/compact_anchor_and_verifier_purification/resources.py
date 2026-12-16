"""Pinned resources, disk checks and shared device coordination."""

import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path("/Users/max/muat/.local_agent_state")
NIGHT = ROOT / "overnight"
CACHE = NIGHT / "hf_stream_cache"
HERE = Path(__file__).resolve().parent
STUDY = ROOT / "refinement_state" / HERE.name
STATE = STUDY / "content"
CLAIM = STUDY.parent / "unseal_claims" / f"{HERE.name}.lock"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "4"
os.environ["HF_HOME"] = str(CACHE)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PINS = {
    "small": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    "compact": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "coder": ("Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b"),
    "math": ("Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"),
    "base": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "instruct": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "31b70e2e869a7173562077fd711b654946d38674",
    ),
    "tiny": (
        "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        "59f6f375b26bde864a6ca194a9a3044570490064",
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def disk(reserve: int = 0) -> float:
    free = shutil.disk_usage("/Users/max").free
    if free < 25 * 1024**3 + reserve:
        raise OSError(f"Insufficient disk space: {free}")
    return free / 2**30


@contextmanager
def device_lock() -> Iterator[None]:
    with (NIGHT / "mps.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def tokenizer(key: str, local: bool = True) -> Any:
    from transformers import AutoTokenizer

    repo, revision = PINS[key]
    disk()
    return AutoTokenizer.from_pretrained(
        repo, revision=revision, trust_remote_code=False, local_files_only=local
    )


def vocabulary(tok: Any) -> dict[str, int]:
    # SentencePiece strips an initial space when decoding a token in isolation.
    prefix = tok.encode(":", add_special_tokens=False)
    special = set(tok.all_special_ids)
    ids = sorted(set(tok.get_vocab().values()) - special)
    strings = tok.batch_decode(
        [prefix + [i] for i in ids], clean_up_tokenization_spaces=False
    )
    return {
        s[1:]: i
        for i, s in zip(ids, strings, strict=True)
        if s.startswith(":")
        and len(s) > 1
        and "\ufffd" not in s
        and s[1:].isprintable()
    }


def lexicon() -> None:
    tables = {}
    for key in PINS:
        print("Tokenizer", key, disk(), flush=True)
        with device_lock():
            tok = tokenizer(key, False)
        tables[key] = vocabulary(tok)
    shared = set.intersection(*(set(t) for t in tables.values()))
    choices = list("0123")
    if not shared.issuperset(choices) or len(shared) < 4096:
        raise ValueError(len(shared))
    words = (
        choices
        + sorted(
            shared - set(choices), key=lambda s: (max(t[s] for t in tables.values()), s)
        )[:4092]
    )
    write(
        STATE / "lexicon.json",
        {"words": words, "ids": {k: [t[s] for s in words] for k, t in tables.items()}},
    )
    print("Shared", len(shared), "selected", len(words), flush=True)


if __name__ == "__main__":
    lexicon()
