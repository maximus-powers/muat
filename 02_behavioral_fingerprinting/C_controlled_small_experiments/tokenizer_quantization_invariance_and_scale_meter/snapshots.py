"""Materialize development revisions in the study's own volume directory."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import modal

from stage2_scorer.durability import BASE, VOL, app

ROOT = Path(__file__).resolve().parent


def roster(split: str) -> list[list[str]]:
    table: dict[str, list[list[str]]] = json.loads(
        (ROOT / "checkpoints.json").read_text()
    )
    return table[split]


def snapshot(sha: str) -> Path:
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("unpinned revision")
    return Path(BASE, "snapshots", sha)


def files(path: Path) -> dict[str, str]:
    result = {}
    for file in sorted(path.iterdir()):
        if file.is_file():
            with file.open("rb") as stream:
                result[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def download(repo: str, sha: str) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    path = snapshot(sha)
    info = HfApi().model_info(repo, revision=sha, files_metadata=True)
    if info.sha != sha:
        raise ValueError("revision mismatch")
    snapshot_download(
        repo,
        revision=sha,
        local_dir=path,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
        ignore_patterns=["*/*"],
    )
    hashes = files(path)
    weights = {
        item.rfilename: item.lfs.sha256
        for item in (info.siblings or [])
        if item.rfilename.endswith(".safetensors")
        and "/" not in item.rfilename
        and item.lfs
    }
    if not weights or any(
        hashes.get(name) != digest for name, digest in weights.items()
    ):
        raise ValueError("missing or invalid weights")
    return {"repo": repo, "revision": sha, "files": hashes}


FETCH = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.36.0")
    .env(
        {
            "PYTHONPATH": "/study",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }
    )
)
if modal.is_local():
    FETCH = FETCH.add_local_dir(
        ROOT, remote_path="/study", ignore=["**/__pycache__/**", ".*cache/**"]
    )


@app.function(
    image=FETCH,
    volumes={"/vol": VOL},
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    timeout=1800,
    max_containers=4,
)
def prepare(index: int) -> dict[str, Any]:
    repo, _, sha = json.loads(Path("/study/checkpoints.json").read_text())[
        "development"
    ][index]
    data = download(repo, sha)
    VOL.commit()
    return data


if __name__ == "__main__":
    import sys

    with modal.enable_output(), app.run():
        if "scratch" in sys.argv:
            from stage2_scorer.durability import proof

            (ROOT / "results/durability.json").write_text(
                json.dumps(proof(), indent=2) + "\n"
            )
        else:
            rows = list(prepare.map(range(len(roster("development")))))
            (ROOT / "results/snapshots.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
