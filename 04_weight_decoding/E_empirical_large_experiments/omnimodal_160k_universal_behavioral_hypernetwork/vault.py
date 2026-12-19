"""Private dataset writer. Only regenerated numeric sketch tensors can leave Modal."""

from __future__ import annotations
import os
import sys
from typing import Any
from pathlib import Path
import hashlib

VAULT = "maximuspowers/muat-behavioral-probe-vault"


def check(api: Any) -> None:
    if api.repo_info(VAULT, repo_type="dataset").private is not True:
        raise PermissionError("Dataset must be private")


def main(upload: bool) -> None:
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(VAULT, repo_type="dataset", private=True, exist_ok=True)
    check(api)
    if not upload:
        print("private", api.model_info("sentence-transformers/all-MiniLM-L6-v2").sha)
        return
    from safetensors.numpy import load_file, save
    import numpy as np

    root = Path("/out")
    import json

    jobs = json.loads((root / "jobs.json").read_text())
    ops = []
    hashes = {}
    for i, _ in enumerate(jobs):
        file = root / "sketches" / f"{i:03d}.safetensors"
        arrays = load_file(str(file))
        shapes = {
            "gram": (64, 64),
            "cross": (64, 1, 16),
            "summary": (128,),
            "quarter": (128,),
        }
        if set(arrays) != set(shapes) or any(
            arrays[k].shape != shape or not np.isfinite(arrays[k]).all()
            for k, shape in shapes.items()
        ):
            raise ValueError("Unexpected sketch payload")
        data = save({k: arrays[k] for k in sorted(shapes)})
        digest = hashlib.sha256(data).hexdigest()
        path = f"study49/tier2/{i:03d}-{digest}.safetensors"
        hashes[path] = digest
        ops.append(CommitOperationAdd(path_in_repo=path, path_or_fileobj=data))
    if len(ops) != 51:
        raise ValueError("Incomplete")
    check(api)
    commit = api.create_commit(
        repo_id=VAULT,
        repo_type="dataset",
        operations=ops,
        commit_message="Store non-benchmark Study 49 probe moments",
    )
    check(api)
    for entry in api.get_paths_info(
        VAULT, list(hashes), repo_type="dataset", revision=commit.oid
    ):
        remote = hf_hub_download(
            VAULT, entry.path, repo_type="dataset", revision=commit.oid
        )
        if hashlib.sha256(Path(remote).read_bytes()).hexdigest() != hashes.pop(
            entry.path
        ):
            raise ValueError("Hub digest mismatch")
    if hashes:
        raise ValueError("Missing shards")
    (root / "vault.json").write_text(
        json.dumps(
            dict(
                oid=commit.oid,
                private_before=True,
                private_after=True,
                shards=[op.path_in_repo for op in ops],
            ),
            sort_keys=True,
        )
    )
    print(commit.oid)


if __name__ == "__main__":
    main(sys.argv[1:] == ["upload"])
