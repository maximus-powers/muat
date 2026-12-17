"""Stage public artifacts in a dedicated development volume."""

import hashlib
import json
from pathlib import Path

import modal
from huggingface_hub import snapshot_download


def stage(config: Path, volume: modal.Volume) -> None:
    for key, revision in json.loads(config.read_text())["models"].items():
        root = Path("/tmp/weights") / key
        snapshot_download(
            "Qwen/Qwen2.5-" + key,
            revision=revision,
            local_dir=root,
            allow_patterns=["*.safetensors", "*.json", "*.txt"],
            max_workers=3,
        )
        files = {
            p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
            for p in root.iterdir()
            if p.is_file() and p.name != "checksums.json"
        }
        print(key, files, flush=True)
        (root / "checksums.json").write_text(json.dumps(files, sort_keys=True))
        with volume.batch_upload(force=True) as upload:
            for name in [*files, "checksums.json"]:
                upload.put_file(root / name, f"/sources/{key}/{name}")


if __name__ == "__main__":
    import sys

    stage(
        Path(sys.argv[1]),
        modal.Volume.from_name("muat-blueprint-development", create_if_missing=True),
    )
