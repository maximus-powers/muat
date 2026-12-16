"""Local-only loader and CPU checks for the ten pinned snapshots."""

from __future__ import annotations

import json
import os
import re
from importlib import import_module
from pathlib import Path
from typing import Any

from verify_recovery import HERE, ORIGINAL, check, freeze, sha

SAMPLES = (" 023 units", " 111 units")


def snapshot(name: str) -> Path:
    pins = json.loads((ORIGINAL / "pins.json").read_bytes())
    revision: str = pins[name]
    check(bool(re.fullmatch("[a-f0-9]{40}", revision)), "Invalid revision")
    root = freeze.ROOT / "hf/hub" / ("models--" + name.replace("/", "--"))
    path = root / "snapshots" / revision
    check(
        path.is_dir() and not path.is_symlink() and (path / "config.json").is_file(),
        "Missing snapshot",
    )
    index = path / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_bytes())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    check(
        bool(shards)
        and shards == {p.name for p in path.glob("*.safetensors")}
        and all(
            (path / f).is_file()
            and (path / f).stat().st_size > 0
            and (path / f).resolve().is_relative_to(root.resolve())
            for f in shards
        ),
        "Bad shard inventory",
    )
    return path


def tokenizer(name: str, path: Path) -> Any:
    check(os.environ.get("HF_HUB_OFFLINE") == "1", "Offline mode required")
    tok = import_module("transformers").AutoTokenizer.from_pretrained(
        str(path), trust_remote_code=False, local_files_only=True
    )
    tok.name_or_path = name
    if isinstance(getattr(tok, "init_kwargs", None), dict):
        tok.init_kwargs["name_or_path"] = name
    check(tok.name_or_path == name, "Wrong logical tokenizer name")
    return tok


def suffix(tok: Any, sample: str) -> list[int]:
    text = (
        sample.removeprefix(" ")
        if tok.name_or_path.startswith("TinyLlama/")
        else sample
    )
    ids: list[int] = tok.encode(text, add_special_tokens=False)
    return ids


def boundary(tok: Any) -> None:
    for sample in SAMPLES:
        prefix = tok.encode("Answer:", add_special_tokens=False)
        check(
            tok.decode(prefix + suffix(tok, sample)) == tok.decode(prefix) + sample,
            "Continuation boundary",
        )


def load(name: str) -> tuple[Any, Any]:
    path = snapshot(name)
    tok = tokenizer(name, path)
    model = import_module("transformers").AutoModelForCausalLM.from_pretrained(
        str(path),
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
        dtype=import_module("torch").bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    boundary(tok)
    return model.eval().requires_grad_(False), tok


def inspect_snapshots(pins: dict[str, str]) -> int:
    expected = json.loads((HERE / "tokenizers.json").read_bytes())
    check(
        len(pins) == 10
        and pins == json.loads((ORIGINAL / "pins.json").read_bytes())
        and set(pins) == set(expected),
        "Wrong pins",
    )
    for name in pins:
        path = snapshot(name)
        tok = tokenizer(name, path)
        config = import_module("transformers").AutoConfig.from_pretrained(
            str(path), trust_remote_code=False, local_files_only=True
        )
        boundary(tok)
        ids = [suffix(tok, f" {j:03d} units") for j in range(1000)]
        actual = {
            "special_ids": tok.all_special_ids,
            "suffix_sha256": sha(json.dumps(ids).encode()),
            "example_ids": [ids[23], ids[111]],
            "model_type": config.model_type,
            "shards": len(list(path.glob("*.safetensors"))),
        }
        check(actual == expected[name], f"Snapshot mismatch for {name}")
    return len(pins)
