"""Bind native checkpoint semantics and exact workspace files before inference."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from pools import digest, encode

FIELDS = (
    "rope_theta",
    "max_position_embeddings",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "rms_norm_eps",
    "eos_token_id",
    "bos_token_id",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
)


def read(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_bytes())
    if type(obj) is not dict:
        raise ValueError("Expected a JSON object")
    return obj


def require_native(stock: Path, destination: Path) -> None:
    base, moe = (read(root / "config.json") for root in (stock, destination))
    if base.get("rope_theta") != 1000000 or moe.get("architectures") != [
        "Qwen2MoeForCausalLM"
    ]:
        raise ValueError("Unexpected Qwen2.5 receiver or export")
    if any(key not in moe or moe[key] != base[key] for key in FIELDS):
        raise ValueError("Missing or mismatched native settings")
    rope = moe.get("rope_parameters") or {}
    if rope.get("rope_theta", 1000000) != 1000000 or moe.get("auto_map"):
        raise ValueError("Inconsistent rotary configuration or remote code")
    if (stock / "generation_config.json").read_bytes() != (
        destination / "generation_config.json"
    ).read_bytes():
        raise ValueError("Generation settings changed")
    if moe.get("norm_topk_prob") is not False or moe["num_experts_per_tok"] != 8:
        raise ValueError("Routing contract mismatch")


def preserve_settings(stock: Path, destination: Path) -> None:
    base = read(stock / "config.json")
    path = destination / "config.json"
    exported = read(path)
    if exported.get("rope_theta") != base["rope_theta"]:
        raise ValueError("Exporter omitted the native rotary scale")
    # The dense constructor normalizes disabled sliding windows to None.
    for field in FIELDS:
        if (
            field not in exported
            or field == "sliding_window"
            and not base["use_sliding_window"]
        ):
            exported[field] = base[field]
    path.write_bytes(encode(exported))
    for name in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
    ):
        shutil.copyfile(stock / name, destination / name)
    require_native(stock, destination)


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".cache" not in p.parts
    }


def workspace(root: Path) -> str:
    sources = {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.glob("0*/[a-z]*-*/src/**/*.py"))
    }
    if len(sources) != 108:
        raise ValueError("Unexpected package source count")
    return digest(encode(sources))
