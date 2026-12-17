"""Read-only CPU preflight by default. No retries after an atomic claim."""

from __future__ import annotations

import json
import sys
import time
from hashlib import sha256
from pathlib import Path

import modal

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1]) if modal.is_local() else "/root/study"
)
from reporting import Record, summarize
from runtime import IMAGE, STATE, VOL
from score_frozen import (
    BINDING,
    CLAIM,
    FILES,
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

app = modal.App("behavioral-flow-referee")
LOCK = STATE / "stage2.lock"
DEST = STATE / "results"
CLAIMS = modal.Dict.from_name("muat-refinement-unseal-claims", create_if_missing=False)


def inspect_state(pin: str) -> Record:
    VOL.reload()
    manifest = verify(pin)
    path = STATE / "development" / (manifest["checkpoint"] + ".safetensors")
    if digest(path) != manifest["checkpoint"]:
        raise ValueError("Checkpoint drift")
    worker = str(modal.current_input_id())
    check_input(worker)
    counts = {
        "claims": int(CLAIMS.contains(CLAIM)),
        "locks": int(LOCK.exists()),
        "outputs": int(DEST.exists()),
    }
    if any(counts.values()):
        raise FileExistsError(counts)
    return {
        **counts,
        "binding": pin,
        "input": worker,
        "checkpoint": manifest["checkpoint"],
        "torch": manifest["torch"],
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1.0,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def preflight(pin: str) -> Record:
    start = time.monotonic()
    result = inspect_state(pin)
    return {**result, "seconds": time.monotonic() - start}


def claim(pin: str, human_authorization: str) -> Record:
    authorize(pin, human_authorization)
    checked = inspect_state(pin)
    record = {
        "claim": CLAIM,
        "input": checked["input"],
        "binding": pin,
        "authorization": human_authorization,
        "authorization_sha256": sha256(human_authorization.encode()).hexdigest(),
    }
    if not CLAIMS.put(CLAIM, record, skip_if_exists=True):
        raise FileExistsError(CLAIM)
    with LOCK.open("x") as stream:
        stream.write(encode(record))
    VOL.commit()
    VOL.reload()
    persisted = read(LOCK)
    if (
        persisted != record
        or CLAIMS.get(CLAIM) != record
        or persisted["binding"] != digest(BINDING)
        or persisted["authorization_sha256"]
        != sha256(human_authorization.encode()).hexdigest()
        or persisted["input"] != modal.current_input_id()
    ):
        raise PermissionError("Confirmation lock mismatch")
    return record


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1.0,
    gpu="L4",
    retries=0,
    serialized=True,
    single_use_containers=True,
    timeout=900,
)
def evaluate(pin: str, human_authorization: str) -> dict[str, str]:
    record = claim(pin, human_authorization)
    # The only import of the confirmation constructor follows both durable barriers.
    from confirmation import score

    paired = score(STATE, verify(pin), record)
    payload = {FILES[0]: encode(paired), FILES[1]: encode(summarize(paired, True))}
    payload[FILES[2]] = encode(receipt(record, payload))
    DEST.mkdir()
    for key, body in payload.items():
        with (DEST / key).open("x") as stream:
            stream.write(body)
    VOL.commit()
    return {key: digest(DEST / key) for key in FILES}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1.0,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def export_reader() -> dict[str, str]:
    VOL.reload()
    return {key: (DEST / key).read_text() for key in FILES}


@app.local_entrypoint()
def main(
    job: str = "preflight", binding: str = "", human_authorization: str = ""
) -> None:
    if job == "preflight":
        pin = digest(BINDING)
        verify(pin)
        print(json.dumps(preflight.remote(pin), sort_keys=True))
        return
    if job != "confirm":
        raise ValueError("Unknown operation")
    authorize(binding, human_authorization)
    verify(binding)
    hashes = evaluate.remote(binding, human_authorization)
    data = export_reader.remote()
    if hashes != {key: sha256(body.encode()).hexdigest() for key, body in data.items()}:
        raise ValueError("Export drift")
    for key in FILES:
        with (RESULTS / key).open("x") as stream:
            stream.write(data[key])
    replay(RESULTS, binding)
