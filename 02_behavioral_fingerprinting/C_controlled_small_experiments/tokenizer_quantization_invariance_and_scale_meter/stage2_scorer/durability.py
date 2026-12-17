"""Isolated CPU durability check. No scorer or claim dependencies."""

import hashlib
import re
import secrets
from pathlib import Path

import modal

app = modal.App("muat-tokenizer-scale-meter")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
BASE = "/vol/refinement_state/tokenizer_quantization_invariance_and_scale_meter"


@app.function(
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def scratch_writer(nonce: str, remove: bool) -> dict[str, str]:
    if not re.fullmatch("[0-9a-f]{32}", nonce):
        raise ValueError("invalid scratch id")
    VOL.reload()
    path = Path(BASE, "scratch-" + nonce)
    path.parent.mkdir(parents=True, exist_ok=True)
    if remove:
        path.unlink()
    else:
        with path.open("x") as stream:
            stream.write(nonce)
    VOL.commit()
    return {
        "input_id": modal.current_input_id() or "",
        "operation": "unlink+commit" if remove else "write+commit",
    }


@app.function(
    volumes={"/vol": VOL},
    retries=0,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def fresh_reader(nonce: str) -> dict[str, str]:
    if not re.fullmatch("[0-9a-f]{32}", nonce):
        raise ValueError("invalid scratch id")
    VOL.reload()
    path = Path(BASE, "scratch-" + nonce)
    return {
        "input_id": modal.current_input_id() or "",
        "operation": "reload",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        if path.exists()
        else "absent",
    }


def proof() -> dict[str, object]:
    nonce = secrets.token_hex(16)
    write = scratch_writer.remote(nonce, False)
    try:
        read = fresh_reader.remote(nonce)
    finally:
        remove = scratch_writer.remote(nonce, True)
    check = fresh_reader.remote(nonce)
    if (
        read["sha256"] != hashlib.sha256(nonce.encode()).hexdigest()
        or check["sha256"] != "absent"
    ):
        raise RuntimeError("durability mismatch")
    return {
        "nonce": nonce,
        "events": [write, read, remove, check],
        "volume": "muat-refinement-vol",
        "device": "cpu",
    }
