"""Preserve the stock inference contract across Transformers serialization versions."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from weights import ROOT, digest

INFERENCE = (
    "rope_theta",
    "max_position_embeddings",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "rms_norm_eps",
    "eos_token_id",
    "bos_token_id",
)
GENERATION = "generation_config.json"


def verify_config(stock: Path, target: Path) -> None:
    expected = json.loads((stock / "config.json").read_text())
    result = json.loads((target / "config.json").read_text())
    if expected.get("rope_theta") != 1000000.0 or any(
        key not in expected or key not in result or result[key] != expected[key]
        for key in INFERENCE
    ):
        raise ValueError("Missing or altered receiver inference settings")
    if result.get("rope_parameters", {}).get("rope_theta", 1000000.0) != 1000000.0:
        raise ValueError("Conflicting RoPE configuration")
    if (stock / GENERATION).read_bytes() != (target / GENERATION).read_bytes():
        raise ValueError("Generation configuration drift")


def finish(size: str, arm: str, target: Path) -> None:
    stock = ROOT / "weights" / size
    cfg = target / "config.json"
    settings = json.loads(cfg.read_text())
    original = json.loads((stock / "config.json").read_text())
    for field in INFERENCE:
        settings[field] = original[field]
    if "rope_parameters" in settings:
        settings["rope_parameters"] = original.get(
            "rope_parameters",
            {"rope_type": "default", "rope_theta": original["rope_theta"]},
        )
    cfg.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    for name in (
        GENERATION,
        "vocab.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        if (stock / name).is_file():
            shutil.copyfile(stock / name, target / name)
    verify_config(stock, target)
    hashes = {p.name: digest(p) for p in sorted(target.iterdir()) if p.is_file()}
    if not any(k.endswith(".safetensors") for k in hashes):
        raise ValueError("No exported weights")
    with (ROOT / f"inventory-{arm}.json").open("x") as out:
        json.dump(hashes, out, sort_keys=True)
