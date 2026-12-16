"""Single-use referee. The CPU path cannot construct a confirmation model."""

import hashlib
import json
import sys
import uuid
from pathlib import Path

import modal

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1]) if modal.is_local() else "/root/study"
)
from runtime import IMAGE, PACKAGES, ROOT, VOL
from score_frozen import (
    CLAIM,
    authorize,
    check_input,
    digest,
    encode,
    inventory,
    receipt,
    replay,
    verify,
)

app = modal.App("muat-observability-referee")
BASE = Path("/vol/refinement_state")
STATE = BASE / CLAIM
LOCK = BASE / "unseal_claims" / (CLAIM + ".lock")
DEST = STATE / "results"
OUTPUTS = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_receipt.json",
)


def scratch_path(nonce: str) -> Path:
    return STATE / ("scratch_" + uuid.UUID(nonce).hex)


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def scratch(nonce: str, remove: bool) -> str:
    VOL.reload()
    path = scratch_path(nonce)
    if remove:
        path.unlink()
    else:
        with path.open("x") as f:
            f.write(nonce)
    VOL.commit()
    return str(modal.current_input_id())


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def fresh_reader(nonce: str) -> tuple[str, str]:
    VOL.reload()
    path = scratch_path(nonce)
    return str(modal.current_input_id()), digest(path) if path.exists() else "absent"


def roundtrip() -> dict[str, object]:
    nonce = str(uuid.uuid4())
    create = scratch.spawn(nonce, False)
    writer = create.get()
    read = fresh_reader.spawn(nonce)
    try:
        reader, value = read.get()
        if value != hashlib.sha256(nonce.encode()).hexdigest():
            raise ValueError("Volume read mismatch")
    finally:
        remove = scratch.spawn(nonce, True)
        cleanup = remove.get()
    final = fresh_reader.spawn(nonce)
    observer, absent = final.get()
    if absent != "absent":
        raise ValueError("Scratch file remains")
    return {
        "nonce": nonce,
        "sha256": value,
        "cleanup": absent,
        "calls": [c.object_id for c in (create, read, remove, final)],
        "inputs": [writer, reader, cleanup, observer],
    }


def inspect_state(binding: str) -> dict[str, object]:
    import importlib
    import platform

    VOL.reload()
    manifest = verify(binding)
    if platform.python_version_tuple()[:2] != ("3", "12"):
        raise ValueError("Runtime drift")
    for name in PACKAGES:
        module = importlib.import_module(name)
        if Path(str(module.__file__)).parent != Path("/root/packages") / name:
            raise ValueError("Unexpected import path")
    if inventory(Path("/root/packages"), PACKAGES) != manifest["packages"]:
        raise ValueError("Package drift")
    files = manifest["checkpoints"]
    if any(digest(STATE / path) != sha for path, sha in files.items()):
        raise ValueError("Checkpoint drift")
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    counts = {
        "claims": int(claims.contains(CLAIM)),
        "locks": int(LOCK.exists()),
        "heldout_outputs": int(DEST.exists()),
    }
    if any(counts.values()):
        raise FileExistsError(counts)
    worker = str(modal.current_input_id())
    check_input(worker)
    return {
        **counts,
        "input": worker,
        "verified_checkpoints": len(files),
        "packages": sorted(PACKAGES),
        "binding": binding,
        "stage2_teachers": 0,
        "stage2_structures": 0,
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    serialized=True,
    single_use_containers=True,
    timeout=1200,
)
def preflight(binding: str) -> dict[str, object]:
    return inspect_state(binding)


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    serialized=True,
    single_use_containers=True,
    gpu="L40S",
    timeout=7200,
)
def evaluate(binding: str, human_authorization: str) -> dict[str, str]:
    authorize(binding, human_authorization)
    checked = inspect_state(binding)
    import torch

    from canonicalize import Shape
    from corpus import POOL, SCARCE, Subject
    from inference import summarize
    from teachers import fit
    from validation import evaluate as score

    if (
        torch.cuda.get_device_name() != "NVIDIA L40S"
        or str(torch.__version__) != verify(binding)["torch"]
    ):
        raise ValueError("Runtime drift")
    record = {
        "binding": binding,
        "input": checked["input"],
        "claim": CLAIM,
        "authorization": human_authorization,
    }
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    if not claims.put(CLAIM, record, skip_if_exists=True):
        raise FileExistsError(CLAIM)
    LOCK.parent.mkdir(exist_ok=True)
    with LOCK.open("x") as f:
        f.write(encode(record))
    VOL.commit()
    # No reserved shapes, data or training above the irreversible claim.
    unseen = Shape(7, 144, 400, 6, 3, 576)
    users = [Subject(SCARCE, 7000 + i, i % 8) for i in range(32)]
    donors = [Subject(POOL[i % 5], 8000 + i, (i + 3) % 8) for i in range(32)]
    models = {s.seed: fit(s) for s in users + donors}
    vectors = score(users, donors, unseen, 20, models)
    output = {OUTPUTS[0]: encode(vectors), OUTPUTS[1]: encode(summarize(vectors))}
    output[OUTPUTS[2]] = encode(receipt(record, output))
    DEST.mkdir()
    for name, body in output.items():
        with (DEST / name).open("x") as f:
            f.write(body)
    VOL.commit()
    return {k: digest(DEST / k) for k in OUTPUTS}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def export_reader() -> dict[str, str]:
    VOL.reload()
    return {k: (DEST / k).read_text() for k in OUTPUTS}


@app.local_entrypoint()
def main(
    job: str = "preflight", binding: str = "", human_authorization: str = ""
) -> None:
    if job == "scratch":
        proof = roundtrip()
        with (ROOT / "results/durability.json").open("x") as file:
            file.write(encode(proof))
        print(encode(proof))
    elif job == "preflight":
        pin = digest(ROOT / "stage2_scorer/scorer_binding.json")
        verify(pin)
        call = preflight.spawn(pin)
        print(call.object_id, json.dumps(call.get(), sort_keys=True))
    elif job == "confirm":
        authorize(binding, human_authorization)
        hashes = evaluate.remote(binding, human_authorization)
        data = export_reader.remote()
        if hashes != {
            k: hashlib.sha256(v.encode()).hexdigest() for k, v in data.items()
        }:
            raise ValueError("Export mismatch")
        for k, v in data.items():
            with (ROOT / "results" / k).open("x") as file:
                file.write(v)
        replay(ROOT / "results")
    else:
        raise ValueError(job)
