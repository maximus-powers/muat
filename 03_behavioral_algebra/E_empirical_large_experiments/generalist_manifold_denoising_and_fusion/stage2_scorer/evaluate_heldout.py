"""Mounted single-use scoring. Run from the study directory."""

import argparse
import os
import re
import sys
from typing import Any
from pathlib import Path
import hashlib
import json
import uuid
import modal

NAME = "generalist_manifold_denoising_and_fusion"
STATE = Path("/vol/refinement_state")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
app = modal.App("muat-behavioral-refinement")
KEY = NAME + ":stage2_v1"
LOCK = STATE / "unseal_claims" / (NAME + ".lock")
CLAIMS = "muat-refinement-unseal-claims"


@app.function(
    volumes={"/vol": VOL}, retries=0, single_use_containers=True, serialized=True
)
def scratch_writer(nonce: str) -> str:
    path = STATE / "_scratch_commit_probes" / (str(uuid.UUID(nonce)) + ".json")
    data = json.dumps({"inert": True, "uuid": nonce}, sort_keys=True).encode()
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    VOL.commit()
    return hashlib.sha256(data).hexdigest()


@app.function(
    volumes={"/vol": VOL}, retries=0, single_use_containers=True, serialized=True
)
def fresh_reader(nonce: str, results: bool = False) -> dict[str, bytes]:
    VOL.reload()
    scratch = STATE / "_scratch_commit_probes" / (str(uuid.UUID(nonce)) + ".json")
    out = {"scratch": scratch.read_bytes()}
    if results:
        for f in (
            "heldout_paired_vectors.json",
            "heldout_summary.json",
            "heldout_receipt.json",
            "heldout_report.md",
        ):
            out[f] = (STATE / NAME / "results" / f).read_bytes()
    return out


def proof() -> dict[str, str]:
    nonce = str(uuid.uuid4())
    digest = scratch_writer.remote(nonce)
    data = fresh_reader.remote(nonce)["scratch"]
    if hashlib.sha256(data).hexdigest() != digest or json.loads(data) != {
        "inert": True,
        "uuid": nonce,
    }:
        raise RuntimeError("scratch durability failure")
    return {"uuid": nonce, "sha256": digest, "reload": "verified"}


def authorize(binding: str, human: str, expected: str) -> None:
    if not re.fullmatch("[0-9a-f]{64}", binding) or binding != expected:
        raise ValueError("binding mismatch")
    if not re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9._-]{5,127}", human):
        raise PermissionError("explicit human authorization required")


def reserve(claims: Any, lock: Path, record: dict[str, str]) -> None:
    if lock.exists() or not claims.put(KEY, record, skip_if_exists=True):
        raise FileExistsError("claim exists")
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x") as stream:
        json.dump(record, stream, sort_keys=True)


def input_image() -> modal.Image:
    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "safetensors==0.8.0",
        "numpy==2.2.6",
        "tokenizers==0.22.2",
        "huggingface-hub==0.36.0",
    )
    if modal.is_local():
        study = Path(__file__).resolve().parents[1]
        package = study.parents[1] / "behavioral-algebra" / "src" / "behavioral_algebra"
        image = image.add_local_dir(
            package, "/library/behavioral_algebra", ignore=["**/__pycache__/**"]
        ).add_local_dir(
            study,
            "/study",
            ignore=[
                "__pycache__/**",
                ".mypy_cache/**",
                ".pytest_cache/**",
                ".ruff_cache/**",
                "**/__pycache__/**",
                "**/.mypy_cache/**",
                "**/.pytest_cache/**",
                "**/.ruff_cache/**",
                "**/heldout_*",
            ],
        )
    return image


@app.function(
    image=input_image(),
    gpu="L40S",
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    timeout=7200,
)
def evaluate(binding: str, human: str, scratch: dict[str, str]) -> dict[str, str]:
    os.chdir("/study")
    sys.path[:0] = ["/study", "/library"]
    from score_frozen import BINDING, check, sha, verify_files, artifacts
    from bank import ROOT
    from panel import _panel
    from capture import capture
    from constructors import predict
    from development import fitted, grade
    import torch

    torch.set_num_threads(2)
    authorize(binding, human, sha(BINDING))
    manifest = check()
    VOL.reload()
    verify_files(ROOT, manifest["checkpoints"])
    verify_files(ROOT, manifest["state"])
    verify_files(Path("/library/behavioral_algebra"), manifest["library"])
    nonce = str(uuid.UUID(scratch["uuid"]))
    path = STATE / "_scratch_commit_probes" / (nonce + ".json")
    if (
        scratch["reload"] != "verified"
        or scratch["sha256"] != sha(path)
        or json.loads(path.read_bytes()) != {"uuid": nonce, "inert": True}
    ):
        raise ValueError("scratch mismatch")
    # Confirm from another container even when invoked directly.
    if fresh_reader.remote(nonce)["scratch"] != path.read_bytes():
        raise RuntimeError("fresh read failed")
    output = ROOT / "results"
    if any(output.glob("heldout_*")):
        raise FileExistsError("prior results")
    from bank import backbone

    tokenizer, base = backbone()
    del tokenizer, base
    args = fitted()
    auth_hash = hashlib.sha256(human.encode()).hexdigest()
    record = {"binding": binding, "authorization_sha256": auth_hash, "nonce": nonce}
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=False)
    reserve(claims, LOCK, record)
    VOL.commit()
    items = _panel("heldout", nonce)
    queries = [r.query for r in items]
    pred = predict(queries, capture(queries), *args)
    data = artifacts(
        grade(items, pred), manifest["choice"], binding, auth_hash, scratch
    )
    output.mkdir(exist_ok=True)
    for name, content in data.items():
        with (output / name).open("xb") as stream:
            stream.write(content)
    VOL.commit()
    return {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}


def main() -> None:
    sys.path.insert(0, str(Path.cwd()))
    from score_frozen import BINDING, RESULT, check, sha, replay, FILES

    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    binding = args.claim_binding_sha256
    human = args.human_authorization
    authorize(binding, human, sha(BINDING))
    manifest = check()
    if any(RESULT.glob("heldout_*")):
        raise FileExistsError("existing results")
    with app.run():
        scratch = proof()
        expected = evaluate.remote(binding, human, scratch)
        actual = fresh_reader.remote(scratch["uuid"], True)
    if set(expected) != set(FILES) or any(
        hashlib.sha256(actual[k]).hexdigest() != expected[k] for k in FILES
    ):
        raise RuntimeError("durability failure")
    for k in FILES:
        with (RESULT / k).open("xb") as stream:
            stream.write(actual[k])
    replay(RESULT, manifest["choice"], binding)
    print("Fresh-reader verification and held-out replay passed.")


if __name__ == "__main__":
    main()
