"""Mounted single-use scorer. No data access at import."""

import hashlib
import sys
import uuid
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/root/study")
sys.path.insert(0, str(ROOT))
from score_frozen import (
    CLAIM,
    OUTPUTS,
    RESULTS,
    authorize,
    digest,
    encode,
    replay,
    summarize,
)

app = modal.App("muat-behavioral-refinement")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
BASE = Path("/vol/refinement_state")
STATE = BASE / "unstarved_chunked_hypernetwork_bakeoff"
LOCK = BASE / "unseal_claims" / (STATE.name + ".lock")
DEST = STATE / "results"
IMAGE = (
    modal.Image.from_registry("pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime")
    .entrypoint([])
    .pip_install("scipy==1.17.1", "numpy==2.2.6")
)
MODULE = Path("/root/weight_decoding/rematerialized_sharding.py")
if modal.is_local():
    IMAGE = IMAGE.add_local_file(
        ROOT.parents[1]
        / "weight-decoding/src/weight_decoding/rematerialized_sharding.py",
        str(MODULE),
    )
IMAGE = IMAGE.add_local_dir(
    ROOT, "/root/study", ignore=["**/__pycache__/**", "**/.*/**", ".*/**"]
)


def scratch_path(nonce: str) -> Path:
    return BASE / "_scratch_commit_probes" / (str(uuid.UUID(nonce)) + ".json")


@app.function(image=IMAGE, volumes={"/vol": VOL}, retries=0, single_use_containers=True)
def scratch(nonce: str, remove: bool) -> None:
    VOL.reload()
    path = scratch_path(nonce)
    if remove:
        path.unlink()
    else:
        path.parent.mkdir(exist_ok=True)
        with path.open("x") as out:
            out.write(encode({"nonce": nonce}))
    VOL.commit()


@app.function(image=IMAGE, volumes={"/vol": VOL}, retries=0, single_use_containers=True)
def fresh_reader(nonce: str) -> dict[str, str]:
    VOL.reload()
    if nonce:
        path = scratch_path(nonce)
        return {path.name: path.read_text()} if path.is_file() else {}
    return {name: (DEST / name).read_text() for name in OUTPUTS}


def proof() -> str:
    key = str(uuid.uuid4())
    scratch.remote(key, False)
    try:
        if fresh_reader.remote(key) != {key + ".json": encode({"nonce": key})}:
            raise RuntimeError("Reload failed")
    finally:
        scratch.remote(key, True)
    if fresh_reader.remote(key):
        raise RuntimeError("Scratch cleanup failed")
    return key


def reserve(record: dict[str, str]) -> None:
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    if (
        LOCK.exists()
        or DEST.exists()
        or not claims.put(CLAIM, record, skip_if_exists=True)
    ):
        raise FileExistsError("Already claimed")
    with LOCK.open("x") as f:
        f.write(encode(record))
    VOL.commit()


def write_outputs(
    folder: Path, vectors: dict[str, Any], record: dict[str, str]
) -> dict[str, str]:
    data = {OUTPUTS[0]: encode(vectors), OUTPUTS[1]: encode(summarize(vectors))}
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in data.items()}
    data[OUTPUTS[2]] = encode({**record, "files": hashes})
    folder.mkdir(exist_ok=True)
    for name, body in data.items():
        with (folder / name).open("x") as f:
            f.write(body)
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in data.items()}


@app.function(
    image=IMAGE,
    gpu="L40S",
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    timeout=2400,
)
def evaluate(claim_binding_sha256: str, human_authorization: str) -> dict[str, str]:
    manifest = authorize(claim_binding_sha256, human_authorization)
    VOL.reload()
    if digest(MODULE) != manifest["sharding"]:
        raise ValueError("Package drift")
    import torch

    from bakeoff import construct
    from bakeoff import evaluate as grade
    from corpus import TRAIN, batch
    from teachers import fit, load

    if (0, 2) in TRAIN:
        raise ValueError("Combination leakage")
    if torch.__version__ != manifest["runtime"]["torch"]:
        raise ValueError("Runtime drift")
    trunk = manifest["trunk"]
    for name in ("base0.pt", "base1.pt", "base2.pt", "mean.pt", trunk + ".pt"):
        if digest(STATE / name) != manifest["checkpoints"][name]:
            raise ValueError("Checkpoint drift")
    net = construct(trunk)
    net.load_state_dict(torch.load(STATE / (trunk + ".pt"), weights_only=True))
    mean = torch.load(STATE / "mean.pt", weights_only=True)
    record = {
        "binding": claim_binding_sha256,
        "authorization": human_authorization,
        "claim": CLAIM,
        "scratch": proof(),
        "winner": manifest["winner"],
    }
    VOL.reload()
    reserve(record)
    models = [
        fit(load(STATE / f"base{i % 3}.pt"), 300 + i, (0, 2), 40)[0] for i in range(16)
    ]
    rows = torch.cat((batch(400, 0, 48), batch(400, 48, 48, (0, 2))))
    vectors = grade(
        net.eval(),
        models,
        mean,
        rows,
        manifest["winner"] == "HybridTrunk-AnalyticReadout",
    )
    hashes = write_outputs(DEST, vectors, record)
    VOL.commit()
    return hashes


@app.local_entrypoint()
def main(
    claim_binding_sha256: str = "",
    human_authorization: str = "",
    preflight: bool = False,
) -> None:
    if preflight:
        print("CPU scratch verified", proof())
        return
    authorize(claim_binding_sha256, human_authorization)
    hashes = evaluate.remote(claim_binding_sha256, human_authorization)
    data = fresh_reader.remote("")
    if set(data) != set(OUTPUTS) or hashes != {
        k: hashlib.sha256(v.encode()).hexdigest() for k, v in data.items()
    }:
        raise RuntimeError("Export verification failed")
    for name, body in data.items():
        with (RESULTS / name).open("x") as f:
            f.write(body)
    (RESULTS / "heldout_report.md").write_text(replay(RESULTS))
    print("Export and independent replay verified.")
