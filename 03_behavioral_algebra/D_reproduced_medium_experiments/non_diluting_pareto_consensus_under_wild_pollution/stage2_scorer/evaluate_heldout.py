"""Separate scratch, read-only preflight and explicitly authorized single use."""

import argparse
import json
import os
import re
import secrets
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import modal

NAME = "non_diluting_pareto_consensus_under_wild_pollution"
BASE = Path("/vol/refinement_state")
STATE = BASE / NAME
LOCK = BASE / "unseal_claims" / (NAME + ".lock")
KEY = NAME + ":stage2"
VOLUME = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)


def claim_store() -> modal.Dict:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


app = modal.App("muat-pareto-consensus")
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==2.2.6", "faiss-cpu==1.11.0")
    .env(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": "/study:/library",
        }
    )
)
if modal.is_local():
    home = Path(__file__).resolve().parents[1]
    package = home.parents[1] / "behavioral-algebra" / "src" / "behavioral_algebra"
    IMAGE = IMAGE.add_local_dir(
        package, "/library/behavioral_algebra", ignore=["**/__pycache__/**"]
    )
    IMAGE = IMAGE.add_local_dir(
        home,
        "/study",
        ignore=[
            "**/__pycache__/**",
            ".*",
            ".mypy_cache/**",
            ".ruff_cache/**",
            ".pytest_cache/**",
            "**/heldout_*",
            "**/*.pyc",
        ],
    )


def scratch(nonce: str) -> Path:
    return BASE / "_scratch_commit_probes" / (str(UUID(nonce)) + ".json")


@app.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    cpu=8,
    serialized=True,
    single_use_containers=True,
    retries=0,
)
def scratch_writer(nonce: str) -> str:
    data = json.dumps({"uuid": nonce, "inert": True}, sort_keys=True).encode()
    path = scratch(nonce)
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    VOLUME.commit()
    return sha256(data).hexdigest()


@app.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    cpu=8,
    serialized=True,
    single_use_containers=True,
    retries=0,
)
def fresh_reader(nonce: str) -> bytes:
    VOLUME.reload()
    return scratch(nonce).read_bytes()


def prove() -> dict[str, str]:
    nonce = str(uuid4())
    writer = scratch_writer.spawn(nonce)
    digest = writer.get()
    reader = fresh_reader.spawn(nonce)
    data = reader.get()
    if sha256(data).hexdigest() != digest or json.loads(data) != {
        "uuid": nonce,
        "inert": True,
    }:
        raise RuntimeError("scratch mismatch")
    return {
        "uuid": nonce,
        "sha256": digest,
        "writer": writer.object_id,
        "reader": reader.object_id,
        "reload": "verified",
    }


def authorize(binding: str, human: str, expected: str) -> None:
    if not re.fullmatch("[0-9a-f]{64}", binding) or binding != expected:
        raise ValueError("binding mismatch")
    if not re.fullmatch("human:[a-zA-Z0-9._-]{6,128}", human):
        raise PermissionError("explicit approval required")


def reserve(claims: Any, lock: Path, record: dict[str, str]) -> None:
    if lock.exists() or not claims.put(KEY, record, skip_if_exists=True):
        raise FileExistsError("reserved")
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x") as stream:
        json.dump(record, stream, sort_keys=True)


def mounted() -> dict[str, Any]:
    os.chdir("/study")
    sys.path[:0] = ["/study", "/library"]
    import faiss
    import numpy as np
    import torch

    from score_frozen import BINDING, check, sha

    if (sys.version_info[:2], faiss.__version__, torch.__version__, np.__version__) != (
        (3, 12),
        "1.11.0",
        "2.8.0+cpu",
        "2.2.6",
    ):
        raise RuntimeError("image mismatch")
    VOLUME.reload()
    manifest = check(package=True)
    if sha(Path("/library/behavioral_algebra/lcb_routing.py")) != manifest["library"]:
        raise ValueError("package mismatch")
    for name, digest in manifest["arrays"].items():
        if sha(STATE / "open" / name) != digest:
            raise ValueError("open atlas mismatch")
    proof = json.loads(Path("results/durability.json").read_bytes())
    if sha(scratch(proof["uuid"])) != proof["sha256"]:
        raise ValueError("scratch digest mismatch")
    counts = {
        "claims": int(claim_store().contains(KEY)),
        "locks": int(LOCK.exists()),
        "heldout_outputs": len(list((STATE / "results").glob("heldout_*"))),
    }
    if any(counts.values()):
        raise FileExistsError(str(counts))
    return dict(counts, binding=sha(BINDING), cpu=8, arrays=len(manifest["arrays"]))


@app.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    cpu=8,
    serialized=True,
    single_use_containers=True,
    retries=0,
    timeout=1800,
)
def preflight() -> dict[str, Any]:
    return mounted()


@app.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    cpu=8,
    serialized=True,
    single_use_containers=True,
    retries=0,
    timeout=7200,
)
def evaluate(binding: str, human: str, proof: dict[str, str]) -> dict[str, str]:
    status = mounted()
    authorize(binding, human, status["binding"])
    nonce = proof["uuid"]
    data = fresh_reader.remote(nonce)
    if (
        json.loads(data) != {"inert": True, "uuid": nonce}
        or sha256(data).hexdigest() != proof["sha256"]
    ):
        raise ValueError("scratch verification failed")
    from atlas import benchmark
    from score_frozen import artifacts
    from study import run

    record = {
        "binding": binding,
        "authorization_sha256": sha256(human.encode()).hexdigest(),
        "nonce": nonce,
    }
    reserve(claim_store(), LOCK, record)
    VOLUME.commit()
    seed = 100000 + secrets.randbelow(899999)
    rows = {k: run(seed, k) for k in "AB"}
    rows["C"] = benchmark(seed + 1000000, STATE / "reserved")
    output = artifacts(rows, seed, record)
    dest = STATE / "results"
    dest.mkdir(exist_ok=True)
    for name, payload in output.items():
        with (dest / name).open("xb") as stream:
            stream.write(payload)
    VOLUME.commit()
    return {k: sha256(v).hexdigest() for k, v in output.items()}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    cpu=8,
    serialized=True,
    single_use_containers=True,
    retries=0,
)
def export_reader() -> dict[str, bytes]:
    VOLUME.reload()
    return {p.name: p.read_bytes() for p in (STATE / "results").glob("heldout_*")}


def main() -> None:
    sys.path.insert(0, str(Path.cwd()))
    from score_frozen import BINDING, FILES, RESULT, check, encode, replay, sha

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["scratch", "preflight", "evaluate", "replay"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--claim-binding-sha256", default="")
    parser.add_argument("--human-authorization", default="")
    args = parser.parse_args()
    if args.mode == "replay":
        if not args.verify:
            parser.error("replay needs --verify")
        check()
        replay(RESULT)
        print("Held-out replay verified.")
        return
    if args.mode == "evaluate":
        authorize(args.claim_binding_sha256, args.human_authorization, sha(BINDING))
        check()
        if any(RESULT.glob("heldout_*")):
            raise FileExistsError("existing export")
    with app.run():
        if args.mode == "scratch":
            receipt = prove()
            (RESULT / "durability.json").write_bytes(encode(receipt))
            print(receipt)
        elif args.mode == "preflight":
            call = preflight.spawn()
            print(call.object_id, call.get())
        else:
            expected = evaluate.remote(
                args.claim_binding_sha256, args.human_authorization, prove()
            )
            actual = export_reader.remote()
            if (
                set(actual) != set(FILES)
                or {k: sha256(v).hexdigest() for k, v in actual.items()} != expected
            ):
                raise ValueError("durability mismatch")
            for name in FILES:
                with (RESULT / name).open("xb") as stream:
                    stream.write(actual[name])
            replay(RESULT)
            print("Held-out replay verified.")


if __name__ == "__main__":
    main()
