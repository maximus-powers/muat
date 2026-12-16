"""Collect one pinned model at a time under the shared Metal lease."""

from __future__ import annotations

import fcntl
import gc
import json
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from panel import ANCHORS, LOCAL, STATE, commitments, development, digest

POOL = LOCAL / "overnight"
CACHE = POOL / "hf_stream_cache"
os.environ["HF_HOME"] = str(CACHE)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
PINS = {
    "smol": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "coder": ("Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b"),
    "math": ("Qwen/Qwen2.5-Math-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"),
    "instruct": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "31b70e2e869a7173562077fd711b654946d38674",
    ),
}
RECEIVERS = ("smol", "qwen")


def disk() -> float:
    free = shutil.disk_usage("/Users/max").free / 1024**3
    if free < 25:
        raise OSError(f"Only {free:.3f} GiB free")
    return free


@contextmanager
def metal(name: str) -> Iterator[None]:
    repo, rev = PINS[name]
    if not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError(rev)
    with (POOL / "mps.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print("Metal", name, disk(), flush=True)
        try:
            yield
        finally:
            directory = CACHE / "hub" / ("models--" + repo.replace("/", "--"))
            for path in (directory / "snapshots" / rev).glob("*.safetensors"):
                blob = path.resolve()
                path.unlink()
                if blob.parent == directory / "blobs":
                    blob.unlink(missing_ok=True)
            gc.collect()
            torch.mps.empty_cache()
            print("Released", name, disk(), flush=True)


def tokenizer(name: str) -> Any:
    repo, rev = PINS[name]
    disk()
    return AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=False)


def model(name: str) -> Any:
    repo, rev = PINS[name]
    # Reserve space before starting a cold download under the Metal lock.
    required = {"smol": 0.75, "qwen": 1.0}.get(name, 3.5)
    if disk() < 25 + required:
        raise OSError(f"Insufficient space for {name} and 25 GiB reserve")
    net: Any = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=rev,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    return net.eval().requires_grad_(False).to("mps:0")


def vocabulary() -> list[str]:
    shared: set[str] | None = None
    for name in PINS:
        with metal(name):
            tok = tokenizer(name)
            words = {
                s
                for s in tok.batch_decode(
                    [[i] for i in range(tok.vocab_size)],
                    clean_up_tokenization_spaces=False,
                )
                if s
                and "\ufffd" not in s
                and s.isprintable()
                and len(tok.encode(s, add_special_tokens=False)) == 1
                and s not in tok.all_special_tokens
            }
            shared = words if shared is None else shared & words
    assert shared is not None and len(shared) >= 4096 and set("0123") <= shared
    return (
        list("0123")
        + sorted(shared - set("0123"), key=lambda s: (len(s.encode()), digest(s)))[
            :4092
        ]
    )


@torch.inference_mode()
def capture(name: str, texts: list[str], words: list[str]) -> dict[str, Tensor]:
    tok = tokenizer(name)
    ids = [tok.encode(w, add_special_tokens=False) for w in words]
    assert (
        all(len(x) == 1 for x in ids)
        and tok.batch_decode(ids, clean_up_tokenization_spaces=False) == words
    )
    net = model(name)
    head = net.get_output_embeddings().weight[[x[0] for x in ids]]
    receiver = name in RECEIVERS
    layers = len(net.model.layers)
    taps = [layers // 2, 2 * layers // 3, 5 * layers // 6, layers]
    result: dict[str, Tensor] = {}
    if receiver:
        result["head"] = head.cpu()
        result["layers"] = torch.tensor(taps)
    for group, strings in [("task", texts), ("anchor", ANCHORS)]:
        if group == "anchor" and not receiver:
            continue
        chunks: list[Tensor] = []
        labels: list[int] = []
        for j in range(0, len(strings), 16):
            seq = [tok.encode(s, add_special_tokens=False) for s in strings[j : j + 16]]
            width = max(map(len, seq))
            x = torch.tensor(
                [row + [0] * (width - len(row)) for row in seq], device="mps:0"
            )
            h = net.model(x, use_cache=False, output_hidden_states=receiver)
            if group == "task":
                rows = list(range(len(seq)))
                pos = [len(s) - 1 for s in seq]
            else:
                rows = [k for k, s in enumerate(seq) for _ in s[1:]]
                pos = [k for s in seq for k in range(len(s) - 1)]
                labels.extend(v for s in seq for v in s[1:])
            if receiver:
                chunks.append(
                    torch.stack([h.hidden_states[t][rows, pos] for t in taps]).cpu()
                )
            else:
                chunks.append((h.last_hidden_state[rows, pos] @ head.T).float().cpu())
        result[group] = torch.cat(chunks, dim=1 if receiver else 0)
        if labels:
            result["labels"] = torch.tensor(labels)
    return result


def collect() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    commitments()
    texts = development()
    lex = STATE / "lexicon.json"
    if not lex.exists():
        lex.write_text(json.dumps(vocabulary(), ensure_ascii=False))
    words = json.loads(lex.read_text())
    for name in PINS:
        out = STATE / (name + ".safetensors")
        if out.exists():
            continue
        with metal(name):
            save_file(
                capture(name, texts, words),
                str(out),
                metadata={
                    "revision": PINS[name][1],
                    "prompts": digest(json.dumps(texts)),
                    "words": digest(lex.read_text()),
                },
            )
            print(out, out.stat().st_size, flush=True)


if __name__ == "__main__":
    collect()
