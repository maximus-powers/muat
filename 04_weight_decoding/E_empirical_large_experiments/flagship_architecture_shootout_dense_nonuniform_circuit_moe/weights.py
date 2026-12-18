"""Stage immutable model revisions and verify all safetensor shards."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/cache/stage1")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(key: str) -> None:
    from huggingface_hub import snapshot_download

    spec = json.loads((ROOT / "models.json").read_text())[key]
    folder = ROOT / "weights" / key
    snapshot_download(
        spec["repo"],
        revision=spec["revision"],
        local_dir=folder,
        allow_patterns=[
            *spec["weights"],
            "*.json",
            "tokenizer.model",
            "*.txt",
            "*.jinja",
        ],
        max_workers=3,
    )
    inventory = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    if {k: v for k, v in inventory.items() if k.endswith(".safetensors")} != spec[
        "weights"
    ]:
        raise ValueError(f"Invalid weights for {key}")
    (ROOT / f"weights-{key}.json").write_text(json.dumps(inventory, sort_keys=True))
    print(key, spec["revision"], len(inventory))


if __name__ == "__main__":
    stage(sys.argv[1])
