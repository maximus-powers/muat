"""Transfer artifacts without granting an untrusted code runner write access to study data."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path

import modal

from pilot.custody import canonical


def emit(payload: dict[str, bytes]) -> str:
    call = modal.current_function_call_id()
    if not call:
        raise RuntimeError("Detached worker required")
    data = canonical(
        {k: base64.b64encode(v).decode("ascii") for k, v in payload.items()}
    )
    with (Path("/spool") / call).open("xb") as out:
        out.write(data)
    return hashlib.sha256(data).hexdigest()


def retrieve(volume: modal.Volume, call: str, expected: str) -> dict[str, bytes]:
    # Single-use container exit commits the temporary volume asynchronously.
    for _ in range(40):
        try:
            data = b"".join(volume.read_file(call))
        except FileNotFoundError:
            time.sleep(3)
            continue
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Worker transfer mismatch")
        return {
            k: base64.b64decode(v, validate=True) for k, v in json.loads(data).items()
        }
    raise TimeoutError("Missing worker transfer")
