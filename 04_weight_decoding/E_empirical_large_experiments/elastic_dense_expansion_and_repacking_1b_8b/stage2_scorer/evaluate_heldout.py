"""Native Modal scorer. Importing this module performs no remote operation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import modal

from freeze import PACKAGES
from score_frozen import BINDING, HERE, RESULTS, digest, require_authorization, verify
from stage2_scorer.persistence import STUDY, VOL, app

RELATIVE = Path("04_weight_decoding/E_empirical_large_experiments") / STUDY
REMOTE = Path("/opt/muat")
IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.8.0",
    "transformers==4.57.3",
    "accelerate==1.16.0",
    "numpy==2.4.6",
    "scipy==1.17.1",
    "sentencepiece",
)
if modal.is_local():
    for package in PACKAGES:
        IMAGE = IMAGE.add_local_dir(
            HERE.parents[2] / package,
            str(REMOTE / package),
            ignore=[
                "**/__pycache__/**",
                "**/*.egg-info/**",
                ".mypy_cache/**",
                ".ruff_cache/**",
                ".pytest_cache/**",
            ],
        )
    IMAGE = IMAGE.add_local_dir(
        HERE,
        str(REMOTE / RELATIVE),
        ignore=[
            "**/__pycache__/**",
            ".mypy_cache/**",
            ".ruff_cache/**",
            ".pytest_cache/**",
        ],
    )
IMAGE = IMAGE.env(
    {
        "PYTHONPATH": ":".join(
            [str(REMOTE / RELATIVE), *[str(REMOTE / p / "src") for p in PACKAGES]]
        ),
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
)


@app.function(
    image=IMAGE,
    gpu="L40S",
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    timeout=14400,
    memory=65536,
)
def evaluate_heldout(expected: str, human_authorization: str) -> str:
    from freeze import ROOT, packages
    from score_frozen import (
        BINDING,
        HERE,
        KEY,
        MANIFEST,
        RESULTS,
        digest,
        exported,
        require_authorization,
        verify,
    )

    require_authorization(human_authorization)
    from evaluate import collect

    VOL.reload()
    manifest = verify()
    if (
        expected != digest(BINDING)
        or packages() != manifest["packages"]
        or HERE != REMOTE / RELATIVE
    ):
        raise ValueError("Binding or packages changed")
    for name, sha in manifest["fitted"].items():
        if digest(ROOT / name) != sha:
            raise ValueError("Fitted state changed")
    lock = ROOT.parent / "unseal_claims" / (STUDY + ".lock")
    destination = ROOT / "results"
    if (
        list(destination.glob("heldout_*"))
        or lock.exists()
        or list(RESULTS.glob("heldout_*"))
    ):
        raise FileExistsError("Already scored")
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    task = os.environ["MODAL_TASK_ID"]
    if not claims.put(KEY, task, skip_if_exists=True):
        raise FileExistsError("Claim already reserved")
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x") as stream:
        stream.write(task)
    VOL.commit()
    VOL.reload()
    if lock.read_text() != task or claims.get(KEY) != task:
        raise RuntimeError("Non-durable claim")
    data = collect("heldout", claimed=True)
    files = exported(
        data, manifest["selected"], digest(MANIFEST), expected, human_authorization
    )
    destination.mkdir(exist_ok=True)
    for filename, content in files.items():
        with (destination / filename).open("x") as stream:
            stream.write(content)
    VOL.commit()
    return digest(destination / "heldout_receipt.json")


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
)
def fresh_reader(expected: str, human_authorization: str) -> dict[str, str]:
    import json

    from freeze import ROOT
    from score_frozen import (
        BINDING,
        MANIFEST,
        digest,
        replay,
        require_authorization,
        verify,
    )

    require_authorization(human_authorization)
    VOL.reload()
    manifest = verify()
    if expected != digest(BINDING):
        raise ValueError("Wrong binding")
    folder = ROOT / "results"
    if (
        json.loads((folder / "heldout_receipt.json").read_bytes())[
            "human_authorization"
        ]
        != human_authorization
    ):
        raise ValueError("Authorization mismatch")
    replay(folder, manifest["selected"], digest(MANIFEST), expected)
    return {p.name: p.read_text() for p in folder.glob("heldout_*")}


def run(
    approved_binding_sha256: str, human_authorization: str, read_only: bool = False
) -> None:
    import hashlib

    require_authorization(human_authorization)
    verify()
    if list(RESULTS.glob("heldout_*")) or approved_binding_sha256 != digest(BINDING):
        raise ValueError("Explicit binding required")
    with app.run():
        receipt = (
            None
            if read_only
            else evaluate_heldout.remote(approved_binding_sha256, human_authorization)
        )
        files = fresh_reader.remote(approved_binding_sha256, human_authorization)
    if (
        receipt
        and hashlib.sha256(files["heldout_receipt.json"].encode()).hexdigest()
        != receipt
    ):
        raise ValueError("Export changed during reload")
    for name, content in files.items():
        with (RESULTS / name).open("x") as stream:
            stream.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved-binding", required=True)
    parser.add_argument("--human-authorization", required=True)
    parser.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    run(args.approved_binding, args.human_authorization, args.read_only)
