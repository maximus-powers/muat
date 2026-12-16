"""Cache development emissions only."""

from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from benchmark import Query, development, strip
from models import OPEN, PINS, STATE, anchor_nll, batches, emit, load, merge


def collect() -> None:
    from seal import check_seal

    check_seal()
    for name in OPEN:
        repo, revision = PINS[name]
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=["model.safetensors", "*.json", "*.txt", "tokenizer.model"],
        )
    STATE.mkdir(parents=True, exist_ok=True)
    queries = {s: strip(items) for s, items in development().items()}

    def record(key: str, tok: Any, net: Any, parts: dict[str, list[Query]]) -> None:
        scores = {s: emit(net, batches(tok, q)) for s, q in parts.items()}
        scores["anchor"] = torch.tensor(
            anchor_nll(net, batches(tok, None)), dtype=torch.float64
        )
        scores["params"] = torch.tensor(sum(p.numel() for p in net.parameters()))
        save_file(scores, str(STATE / f"{key}.safetensors"))
        print(key, {s: list(v.shape) for s, v in scores.items()}, flush=True)

    for key in (*OPEN, "linear", "ties"):
        if (STATE / f"{key}.safetensors").exists():
            continue
        tok, net = load("base" if key in ("linear", "ties") else key)
        if key in ("linear", "ties"):
            merge(net, load("coder")[1], load("math")[1], key == "ties")
        record(key, tok, net, queries)
        del net


if __name__ == "__main__":
    collect()
