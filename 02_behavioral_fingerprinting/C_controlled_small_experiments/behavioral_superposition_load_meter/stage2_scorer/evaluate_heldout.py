"""One human-authorized invocation. No local path to cohort construction."""

import argparse
import sys
from pathlib import Path

import modal

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freeze import SOURCES, library_hashes, packages
from score_frozen import KEY, ROOT, artifacts, authorize, dump, require, verify
from stage2_scorer.durability import BASE, VOL, app

__all__ = ["app", "evaluate_heldout"]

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
    meta = verify()
    require(
        library_hashes({k: Path("/libraries", k) for k in SOURCES}) == meta["packages"],
        "package drift",
    )
    VOL.reload()
    lock = Path(
        "/vol/refinement_state/unseal_claims/behavioral_superposition_load_meter.lock"
    )
    out = Path(BASE, "results")
    require(not lock.exists() and not any(out.glob("heldout_*")), "previous attempt")
    import torch

    from evaluate import measure, restore
    from planted import cohort

    torch.set_num_threads(1)
    net = restore(meta)
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    record = {"binding": expected, "human_authorization": ref, "retries": 0}
    require(claims.put(KEY, record, skip_if_exists=True), "claim exists")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as stream:
        stream.write(dump(record))
    VOL.commit()
    rows = measure(cohort(830000, 8), meta["panel"], net)
    files = artifacts(rows, meta, ref)
    out.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        with (out / filename).open("x") as stream:
            stream.write(content)
    VOL.commit()
    return str(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    authorize(args.claim_binding_sha256, args.human_authorization)
    verify()
    with app.run():
        print(
            evaluate_heldout.remote(args.claim_binding_sha256, args.human_authorization)
        )


if __name__ == "__main__":
    main()
