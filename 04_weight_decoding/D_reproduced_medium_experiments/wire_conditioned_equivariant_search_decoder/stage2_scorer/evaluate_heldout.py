"""Read-only CPU inspection and a single-use, separately authorized referee."""

from __future__ import annotations

import hashlib
import importlib
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
    if modal.is_local()
    else "/root/experiment",
)
from audit import audit
from runtime import IMAGE, PACKAGES, VOL
from score_frozen import (
    BINDING,
    CLAIM,
    NAME,
    OUTPUTS,
    RESULTS,
    authorize,
    check_input,
    digest,
    encode,
    read,
    receipt,
    replay,
    verify,
)

app = modal.App("muat-wire-decoder-referee")
STATE = Path("/vol/refinement_state") / NAME
LOCK = STATE / "stage2_v1.lock"
DEST = STATE / "results"


def claims() -> modal.Dict:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


def inspect_open(run: dict[str, Any]) -> dict[str, Any]:
    VOL.reload()
    worker = str(modal.current_input_id())
    check_input(worker)
    state = {
        "claims": int(claims().contains(CLAIM)),
        "locks": int(LOCK.exists()),
        "outputs": int(DEST.exists()),
    }
    if any(state.values()):
        raise FileExistsError(state)
    check_input(run["input"])
    hashes = {
        key: digest(STATE / key)
        for key in run["checkpoints"]
        if key.startswith("open/" + run["input"] + "/")
        and Path(key).parent == Path("open") / run["input"]
    }
    if hashes != run["checkpoints"] or len(hashes) != 6:
        raise ValueError("Open checkpoint drift")
    return {
        "state": state,
        "reader": worker,
        "writer": run["input"],
        "checkpoints": hashes,
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def durability() -> dict[str, Any]:
    start = time.monotonic()
    proof = inspect_open(read(Path("/root/experiment/results/development.json")))
    return {**proof, "seconds": time.monotonic() - start}


def inspect_frozen(pin: str) -> dict[str, Any]:
    manifest = verify(pin)
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Python drift")
    checked = inspect_open(read(Path("/root/experiment/results/development.json")))
    for name in PACKAGES:
        module = importlib.import_module(name)
        if Path(str(module.__file__)).parent != Path("/root/packages") / name:
            raise ValueError("Unexpected package")
    for name, expected in manifest["dependencies"].items():
        if digest(Path("/root") / name) != expected:
            raise ValueError(name)
    from probes import banks

    banks()
    return {
        **checked["state"],
        "reader": checked["reader"],
        "binding": pin,
        "checkpoints": len(checked["checkpoints"]),
        "packages": sorted(PACKAGES),
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def preflight(pin: str) -> dict[str, Any]:
    start = time.monotonic()
    return {**inspect_frozen(pin), "seconds": time.monotonic() - start}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1,
    gpu="L4",
    timeout=3000,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def evaluate(pin: str, human_authorization: str) -> dict[str, str]:
    authorize(human_authorization)
    checked = inspect_frozen(pin)
    import torch

    run = read(Path("/root/experiment/results/development.json"))
    if (
        torch.cuda.get_device_name() != "NVIDIA L4"
        or str(torch.__version__) != run["torch"]
    ):
        raise ValueError("Device drift")
    call = modal.current_function_call_id()
    if not call or checked["reader"] != modal.current_input_id():
        raise ValueError("Missing or inconsistent claim owner")
    record = {
        "input": checked["reader"],
        "call": call,
        "authorization_sha256": hashlib.sha256(
            human_authorization.encode()
        ).hexdigest(),
        "binding": pin,
        "claim": CLAIM,
    }
    registry = claims()
    if not registry.put(CLAIM, record, skip_if_exists=True):
        raise FileExistsError(CLAIM)
    with LOCK.open("x") as f:
        f.write(encode(record))
    VOL.commit()
    VOL.reload()
    persisted = read(LOCK)
    if (
        persisted != record
        or persisted != registry.get(CLAIM)
        or persisted["input"] != modal.current_input_id()
        or persisted["call"] != modal.current_function_call_id()
    ):
        raise ValueError("Claim mismatch")
    panel = _score_reserved(run["input"])
    files = {OUTPUTS[0]: encode(panel), OUTPUTS[1]: encode(audit(panel, True))}
    files[OUTPUTS[2]] = encode(
        receipt(pin, human_authorization, checked["reader"], files)
    )
    DEST.mkdir()
    for name, body in files.items():
        with (DEST / name).open("x") as f:
            f.write(body)
    VOL.commit()
    return {name: digest(DEST / name) for name in files}


def _score_reserved(writer: str) -> dict[str, Any]:
    import torch

    # Never materialize a reserved prompt, teacher or graph above this barrier.
    from benchmark import evaluate as score

    prompts = {
        key: tuple(
            hashlib.sha256(f"wire-confirmation/{key}/{i}".encode()).hexdigest()
            for i in range(32)
        )
        for key in ("X_heldout", "G_heldout")
    }
    unseen = "ssaas"
    with torch.no_grad():
        return score(STATE / "open" / writer, "cuda", reserved=prompts, unseen=unseen)


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def export_reader(pin: str, human_authorization: str) -> dict[str, str]:
    authorize(human_authorization)
    verify(pin)
    VOL.reload()
    record = read(LOCK)
    if (
        record != claims().get(CLAIM)
        or record["binding"] != pin
        or record["authorization_sha256"]
        != hashlib.sha256(human_authorization.encode()).hexdigest()
    ):
        raise ValueError("Claim mismatch")
    replay(DEST, human_authorization)
    return {name: (DEST / name).read_text() for name in OUTPUTS}


@app.local_entrypoint()
def main(
    job: str = "preflight", binding: str = "", human_authorization: str = ""
) -> None:
    if modal.__version__ != "1.7.0":
        raise ValueError("Use Modal 1.7.0")
    if job == "durability":
        call = durability.spawn()
        proof = {**call.get(), "call": call.object_id}
        with (RESULTS / "durability.json").open("x") as f:
            f.write(encode(proof))
        print(encode(proof))
    elif job == "preflight":
        pin = digest(BINDING)
        verify(pin)
        pre = preflight.spawn(pin)
        report = {**pre.get(), "call": pre.object_id}
        print(encode(report))
        # This detached receipt references the final binding, never its own hash.
        path = RESULTS / "preflight.json"
        if not path.exists():
            with path.open("x") as f:
                f.write(encode(report))
    elif job == "confirm":
        authorize(human_authorization)
        verify(binding)
        hashes = evaluate.remote(binding, human_authorization)
        files = export_reader.remote(binding, human_authorization)
        if hashes != {
            k: hashlib.sha256(body.encode()).hexdigest() for k, body in files.items()
        }:
            raise ValueError("Export drift")
        for name, body in files.items():
            with (RESULTS / name).open("x") as f:
                f.write(body)
        replay(RESULTS, human_authorization)
    else:
        raise ValueError("Unknown job")
