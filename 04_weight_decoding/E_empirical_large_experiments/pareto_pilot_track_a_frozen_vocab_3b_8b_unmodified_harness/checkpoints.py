"""Materialize stock HF checkpoint directories with exactly two replaced matrices."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from score_frozen import digest

# Version 0.6.2 omits constructor annotations for safe_open.
open_shard: Callable[[Path, str], safe_open] = safe_open

PATCH = "attention.safetensors"


def reindex(folder: Path, names: list[str]) -> None:
    index = folder / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    mapping = data["weight_map"]
    for name in {mapping[k] for k in names}:
        tensors = load_file(folder / name)
        kept = {k: t for k, t in tensors.items() if k not in names}
        temp = folder / "rewrite.tmp"
        if kept:
            save_file(kept, temp, metadata={"format": "pt"})
            temp.replace(folder / name)
        else:
            (folder / name).unlink()
    for k in names:
        mapping[k] = PATCH
    index.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def verify(folder: Path, hashes: dict[str, str]) -> None:
    if set(hashes) != {p.name for p in folder.iterdir() if p.is_file()}:
        raise ValueError("Unexpected checkpoint entries")
    for name, sha in hashes.items():
        if name != Path(name).name or digest(folder / name) != sha:
            raise ValueError(name)


@torch.no_grad()
def guards(
    model: Any, tok: Any, passages: list[str], starters: list[str]
) -> dict[str, Any]:
    total = 0.0
    count = 0
    for p in passages:
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(
            model.device
        )
        logits = model(ids, use_cache=False).logits[:, :-1].float()
        total += float(
            torch.nn.functional.cross_entropy(logits[0], ids[0, 1:], reduction="sum")
        )
        count += ids.size(1) - 1
    tok.padding_side = "left"
    batch = tok(starters, return_tensors="pt", padding=True).to(model.device)
    output = model.generate(
        **batch,
        max_new_tokens=256,
        min_new_tokens=256,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    sequences = output[:, batch.input_ids.size(1) :].tolist()
    if any(len(s) != 256 for s in sequences):
        raise ValueError("Short rollout")
    repeated = [253 - len({tuple(s[i : i + 4]) for i in range(253)}) for s in sequences]
    return {"nll": total, "tokens": count, "repeats": repeated, "rollouts": sequences}


def load(folder: Path, device: str = "cuda") -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        str(folder),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map={"": device},
    ).eval()
    tok = AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def copy_checked(source: Path, target: Path, hashes: dict[str, str]) -> None:
    shutil.copytree(source, target)
    verify(target, hashes)
