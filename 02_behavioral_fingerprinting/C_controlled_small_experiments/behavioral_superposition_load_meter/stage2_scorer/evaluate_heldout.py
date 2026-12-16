"""One human-authorized invocation. No local path to cohort construction."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import modal

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freeze import SOURCES, library_hashes, packages
from score_frozen import FILES, KEY, ROOT, artifacts, authorize, dump, require, verify
from stage2_scorer.durability import BASE, VOL, app

__all__ = ["app", "evaluate_heldout", "export_reader", "preflight"]

LOCK = Path(
    "/vol/refinement_state/unseal_claims/behavioral_superposition_load_meter.lock"
)
OUT = Path(BASE, "results")
CLAIMS = "muat-refinement-unseal-claims"

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==2.3.5", "scipy==1.18.1", "safetensors==0.8.0")
    .env({"PYTHONPATH": "/study:/libraries", "OMP_NUM_THREADS": "1"})
)
if modal.is_local():
    IMAGE = IMAGE.add_local_dir(
        ROOT,
        remote_path="/study",
        ignore=["**/__pycache__/**", ".*cache/**", "**/heldout_*"],
    )
    for name, path in packages().items():
        IMAGE = IMAGE.add_local_dir(
            path, remote_path="/libraries/" + name, ignore=["**/__pycache__/**"]
        )


def verified_inputs() -> dict[str, Any]:
    meta = verify()
    require(
        library_hashes({k: Path("/libraries", k) for k in SOURCES}) == meta["packages"],
        "package drift",
    )
    VOL.reload()
    require(not LOCK.exists() and not any(OUT.glob("heldout_*")), "previous attempt")
    return meta


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def preflight() -> dict[str, str | int]:
    """Check the mounted scorer and frozen prior without consuming the attempt."""
    meta = verified_inputs()
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=False)
    require(not claims.contains(KEY), "claim exists")

    import torch

    import planted
    from evaluate import measure, restore

    torch.set_num_threads(1)
    net = restore(meta)
    require(net.prior.device.type == "cpu" and not net.training, "invalid prior")
    return {
        "measure": f"{measure.__module__}.{measure.__name__}",
        "planted": planted.__name__,
        "prior": meta["prior"],
        "device": net.prior.device.type,
        "claims": 0,
        "locks": 0,
        "outputs": 0,
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def export_reader() -> dict[str, bytes]:
    """Read the committed exports in an independent container."""
    VOL.reload()
    return {name: (OUT / name).read_bytes() for name in FILES}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
    timeout=3600,
    cpu=2,
    memory=8192,
)
def evaluate_heldout(expected: str, ref: str) -> str:
    authorize(expected, ref)
    meta = verified_inputs()
    import torch

    from evaluate import measure, restore
    from planted import cohort

    torch.set_num_threads(1)
    net = restore(meta)
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=False)
    record = {"binding": expected, "human_authorization": ref, "retries": 0}
    require(claims.put(KEY, record, skip_if_exists=True), "claim exists")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("x") as stream:
        stream.write(dump(record))
    VOL.commit()
    rows = measure(cohort(830000, 8), meta["panel"], net)
    files = artifacts(rows, meta, ref)
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        with (OUT / filename).open("x") as stream:
            stream.write(content)
    VOL.commit()
    return str(OUT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    authorize(args.claim_binding_sha256, args.human_authorization)
    meta = verify()
    with app.run():
        path = evaluate_heldout.remote(
            args.claim_binding_sha256, args.human_authorization
        )
        exports = export_reader.remote()

    rows = json.loads(exports[FILES[0]])["rows"]
    expected = artifacts(rows, meta, args.human_authorization)
    for name, content in expected.items():
        require(exports[name] == content.encode(), "replay mismatch " + name)
    print(path)
    print(dump({k: hashlib.sha256(v).hexdigest() for k, v in exports.items()}))


if __name__ == "__main__":
    main()
