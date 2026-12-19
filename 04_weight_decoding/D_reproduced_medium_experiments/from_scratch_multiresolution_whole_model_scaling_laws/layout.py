"""Derive the full expected bfloat16 state from the two export layouts."""

from __future__ import annotations

from pathlib import Path
import json
import math
from typing import Any


def shapes(depth: int, dense: bool) -> dict[str, list[int]]:
    vocab, d, h = 152064, 1024, 3072
    if dense:
        result = {
            "lm_head.weight": [vocab, d],
            "model.embed_tokens.weight": [vocab, d],
            "model.norm.weight": [d],
        }
        for i in range(depth):
            prefix = f"model.layers.{i}."
            for key in ("input_layernorm", "post_attention_layernorm"):
                result[prefix + key + ".weight"] = [d]
            for key in ("gate", "up", "down"):
                result[prefix + f"mlp.{key}_proj.weight"] = (
                    [d, h] if key == "down" else [h, d]
                )
            for key in "qkvo":
                n = d if key in "qo" else 256
                result[prefix + f"self_attn.{key}_proj.weight"] = [n, d]
                if key != "o":
                    result[prefix + f"self_attn.{key}_proj.bias"] = [n]
    else:
        result = {"embedding": [vocab, d], "unembedding": [vocab, d], "final_norm": [d]}
        for i in range(depth):
            fields = {
                "q": [16, 64, d],
                "k": [4, 64, d],
                "v": [4, 64, d],
                "o": [16, 64, d],
                "input_norm": [d],
                "post_norm": [d],
                "gate": [h, d],
                "up": [h, d],
                "down": [d, h],
            }
            if i % 2:
                fields.update(
                    {
                        "sinks": [2, d],
                        "atoms.left": [4, d],
                        "atoms.right": [4, d],
                        "atoms.gate": [16, 16, d],
                        "atoms.up": [16, 16, d],
                        "atoms.down": [16, d, 16],
                    }
                )
            result.update({f"{i}.{k}": v for k, v in fields.items()})
    return result


def inspect(folder: Path) -> dict[str, Any]:
    path = folder / "model.safetensors"
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size < 1000000:
            raise ValueError("Header size")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    layout = {}
    end = 0
    for name, value in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        lo, hi = value["data_offsets"]
        if (
            value["dtype"] != "BF16"
            or lo != end
            or hi - lo != 2 * math.prod(value["shape"])
        ):
            raise ValueError("Invalid storage")
        end = hi
        layout[name] = value["shape"]
    if end + size + 8 != path.stat().st_size:
        raise ValueError("Truncated tensor file")
    return dict(shapes=layout, config=json.loads((folder / "config.json").read_bytes()))
