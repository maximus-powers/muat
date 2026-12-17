"""Download only pinned data files. No model construction or inference."""

import json
import re
from pathlib import Path

import modal

app = modal.App("rosetta-snapshots")
volume = modal.Volume.from_name("muat-refinement-vol")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.36.0")
    .env({"HF_HUB_DISABLE_XET": "1"})
)
root = Path(__file__).resolve().parent
config = (
    root.parents[1]
    / "behavioral-fingerprinting/configs/multimodal_rosetta_atlas_ablation.json"
)


@app.function(
    image=image,
    volumes={"/vol": volume},
    timeout=1500,
    cpu=2,
    memory=4096,
    retries=0,
    serialized=True,
    include_source=False,
)
def fetch(models: list[dict[str, str]]) -> dict[str, object]:
    import hashlib
    import time

    from huggingface_hub import snapshot_download

    start = time.monotonic()
    hashes = {}
    for spec in models:
        rev = spec["revision"]
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise ValueError(rev)
        dest = (
            Path(
                "/vol/refinement_state/multimodal_rosetta_stone_and_relational_atlas/snapshots"
            )
            / rev
        )
        snapshot_download(
            spec["repo"],
            revision=rev,
            local_dir=dest,
            allow_patterns=[
                "config.json",
                "scheduler_config.json",
                "preprocessor_config.json",
                "tokenizer*.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
                "model.safetensors",
                "diffusion_pytorch_model.safetensors",
            ],
            ignore_patterns=["*/*"],
            max_workers=3,
        )
        if len(list(dest.glob("*.safetensors"))) != 1:
            raise ValueError(spec["repo"])
        for path in sorted(dest.glob("*")):
            if path.is_file():
                with path.open("rb") as f:
                    hashes[rev + "/" + path.name] = hashlib.file_digest(
                        f, "sha256"
                    ).hexdigest()
        volume.commit()
        print(spec["repo"], flush=True)
    return {
        "files": hashes,
        "seconds": time.monotonic() - start,
        "input_id": modal.current_input_id(),
    }


if __name__ == "__main__":
    with modal.enable_output(), app.run():
        receipt = fetch.remote(json.loads(config.read_text())["roster"])
        (root / "results/snapshots.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )
