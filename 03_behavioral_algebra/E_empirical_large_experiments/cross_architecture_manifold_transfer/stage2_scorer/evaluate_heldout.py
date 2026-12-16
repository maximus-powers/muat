"""Mounted single-use scorer and independent CPU durability check."""

import hashlib
import json
import re
import uuid
from pathlib import Path

import modal

app = modal.App("muat-behavioral-refinement")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
NAME = "cross_architecture_manifold_transfer"
STATE = Path("/vol/refinement_state")
ROOT = STATE / NAME
KEY = NAME + ":stage2_v1"
LOCK = STATE / "unseal_claims" / (NAME + ".lock")
AUTH = r"human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}$"


@app.function(
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def scratch_writer(nonce: str, remove: bool = False) -> dict[str, str]:
    VOL.reload()
    path = ROOT / "scratch" / str(uuid.UUID(nonce))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("durability/" + nonce).encode()
    if remove:
        if path.read_bytes() != payload:
            raise ValueError("unexpected scratch data")
        path.unlink()
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    VOL.commit()
    return {
        "task": modal.current_input_id() or "",
        "commit": "removed" if remove else "created",
        "digest": hashlib.sha256(payload).hexdigest(),
    }


@app.function(
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def fresh_reader(nonce: str) -> dict[str, str]:
    VOL.reload()
    path = ROOT / "scratch" / str(uuid.UUID(nonce))
    return {
        "task": modal.current_input_id() or "",
        "reload": hashlib.sha256(path.read_bytes()).hexdigest()
        if path.exists()
        else "absent",
    }


def proof() -> dict[str, object]:
    nonce = str(uuid.uuid4())
    write = scratch_writer.remote(nonce)
    try:
        read = fresh_reader.remote(nonce)
    finally:
        cleanup = scratch_writer.remote(nonce, True)
    absence = fresh_reader.remote(nonce)
    tasks = [r["task"] for r in (write, read, cleanup, absence)]
    if (
        read["reload"] != write["digest"]
        or absence["reload"] != "absent"
        or not all(tasks)
        or len(set(tasks)) != 4
    ):
        raise RuntimeError("durability failure")
    return {
        "nonce": nonce,
        "writer": write,
        "reader": read,
        "cleanup": cleanup,
        "after": absence,
    }


def authorize(binding: str, human: str, expected: str) -> None:
    if binding != expected or not re.fullmatch("[a-f0-9]{64}", binding):
        raise ValueError("binding mismatch")
    if not re.fullmatch(AUTH, human):
        raise PermissionError("explicit human authorization required")


def image() -> modal.Image:
    result = (
        modal.Image.debian_slim(python_version="3.13")
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "numpy",
            "scipy",
            "safetensors==0.8.0",
        )
        .env({"PYTHONPATH": "/study:/algebra:/fingerprint"})
    )
    if modal.is_local():
        here = Path(__file__).resolve().parents[1]
        repo = here.parents[2]
        result = result.add_local_dir(
            repo / "03_behavioral_algebra/behavioral-algebra/src", "/algebra"
        ).add_local_dir(
            repo / "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
            "/fingerprint",
        )
        result = result.add_local_dir(
            here,
            "/study",
            ignore=[
                "**/__pycache__/**",
                "**/.mypy_cache/**",
                "**/.ruff_cache/**",
                "**/.pytest_cache/**",
                "**/heldout_*",
            ],
        )
    return result


@app.function(
    image=image(),
    gpu="L40S",
    volumes={"/vol": VOL},
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
    timeout=86400,
)
def evaluate_heldout(binding: str, human_authorization: str) -> dict[str, str]:
    import os

    os.chdir("/study")
    from freeze import verify_packages
    from score_frozen import BINDING, payload, replay, sha, verify

    authorize(binding, human_authorization, sha(BINDING))
    verify()
    verify_packages([Path("/algebra"), Path("/fingerprint")])
    VOL.reload()
    from study import FINAL, check_bank

    check_bank()
    dev = json.loads(Path("results/development.json").read_bytes())
    if sha(FINAL) != dev["weights"]:
        raise ValueError("frozen model drift")
    task = modal.current_input_id()
    dest = ROOT / "results"
    if not task or LOCK.exists() or any(dest.glob("heldout_*")):
        raise FileExistsError("unavailable")
    record = {
        "key": KEY,
        "input": task,
        "binding": binding,
        "human_authorization": human_authorization,
    }
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    if not claims.put(KEY, record, skip_if_exists=True):
        raise FileExistsError("already reserved")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("x") as stream:
        json.dump(record, stream, sort_keys=True)
    VOL.commit()
    VOL.reload()
    if json.loads(LOCK.read_bytes()) != record:
        raise RuntimeError("lock not durable")
    from confirm import evaluate

    rows, provenance = evaluate(dev)
    data = payload(rows, human_authorization, task, provenance)
    dest.mkdir(parents=True, exist_ok=True)
    for name, value in data.items():
        with (dest / name).open("xb") as output:
            output.write(value)
    VOL.commit()
    VOL.reload()
    replay(dest)
    return {k: sha(dest / k) for k in data}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    expected = hashlib.sha256(
        Path("stage2_scorer/scorer_binding.json").read_bytes()
    ).hexdigest()
    authorize(args.binding_sha256, args.human_authorization, expected)
    with app.run():
        print(evaluate_heldout.remote(args.binding_sha256, args.human_authorization))


if __name__ == "__main__":
    main()
