"""Single-use CPU functions with scratch-only write authority in this module."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from pathlib import Path
from typing import Any

import modal

STUDY = "trust_region_repacking_and_superposition_net2wider_1b_3b"
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
app = modal.App("muat-trust-region-scratch")


def scratch_path(nonce: str) -> Path:
    if not re.fullmatch("[a-f0-9]{32}", nonce):
        raise ValueError("Invalid nonce")
    return Path("/vol/refinement_state") / STUDY / ("scratch-" + nonce)


@app.function(
    image=modal.Image.debian_slim(python_version="3.11"),
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
)
def scratch_writer(nonce: str, remove: bool) -> dict[str, str]:
    VOL.reload()
    path = scratch_path(nonce)
    digest = hashlib.sha256(nonce.encode()).hexdigest()
    if remove:
        if path.read_text() != digest:
            raise ValueError("Scratch mismatch")
        path.unlink()
    else:
        with path.open("x") as stream:
            stream.write(digest)
    VOL.commit()
    return {
        "operation": "unlink+commit" if remove else "write+commit",
        "task": os.environ["MODAL_TASK_ID"],
        "sha256": digest,
    }


@app.function(
    image=modal.Image.debian_slim(python_version="3.11"),
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
)
def fresh_reader(nonce: str) -> dict[str, str]:
    VOL.reload()
    path = scratch_path(nonce)
    return {
        "operation": "reload",
        "task": os.environ["MODAL_TASK_ID"],
        "value": path.read_text() if path.exists() else "absent",
    }


def proof() -> dict[str, Any]:
    nonce = secrets.token_hex(16)
    write = scratch_writer.remote(nonce, False)
    try:
        read = fresh_reader.remote(nonce)
        if read["value"] != write["sha256"]:
            raise ValueError("Missing committed value")
    finally:
        erase = scratch_writer.remote(nonce, True)
    absent = fresh_reader.remote(nonce)
    events = [write, read, erase, absent]
    if absent["value"] != "absent" or len({e["task"] for e in events}) != 4:
        raise ValueError("No fresh cleanup proof")
    return {"nonce": nonce, "events": events}


if __name__ == "__main__":
    from storage import HERE, canonical

    with app.run(environment_name="main"):
        (HERE / "results/durability.json").write_text(canonical(proof()))
