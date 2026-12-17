"""Check native Qwen geometry before any inference, including CLI outputs."""

import json
from pathlib import Path

KEYS = (
    "rope_theta",
    "max_position_embeddings",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "rms_norm_eps",
    "eos_token_id",
)


def check(path: Path, stock: Path, *, restore: bool = False) -> None:
    reference = json.loads((stock / "config.json").read_text())
    config = path / "config.json"
    observed = json.loads(config.read_text())
    generation = (stock / "generation_config.json").read_bytes()
    if (
        reference["rope_theta"] != 1000000.0
        or observed.get("rope_theta") != reference["rope_theta"]
    ):
        raise ValueError("Missing or incompatible rotary frequency")
    if restore and path != stock:
        if (
            observed.get("sliding_window") is None
            and observed["use_sliding_window"] is False
        ):
            observed["sliding_window"] = reference["sliding_window"]
        config.write_text(json.dumps(observed, indent=2, sort_keys=True) + "\n")
        (path / "generation_config.json").write_bytes(generation)
    if (
        any(observed[key] != reference[key] for key in KEYS)
        or (path / "generation_config.json").read_bytes() != generation
    ):
        raise ValueError("Incompatible receiver metadata")
