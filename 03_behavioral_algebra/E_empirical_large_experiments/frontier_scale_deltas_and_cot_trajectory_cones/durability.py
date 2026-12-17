"""Check real commit/reload with an inert nonce outside scoring paths."""

import hashlib
import uuid
from typing import Any

import modal
from runtime import APP, MOUNT, ROOT, VOL
from score_frozen import HERE, encode, require, task


@APP.function(volumes=MOUNT, single_use_containers=True, retries=0, serialized=True)
def scratch(nonce: str, op: str) -> dict[str, Any]:
    path = ROOT / "scratch" / str(uuid.UUID(nonce))
    VOL.reload()
    record: dict[str, Any] = {"task": modal.current_input_id()}
    if op == "writer":
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(nonce.encode())
        VOL.commit()
    if op in ("writer", "reader", "cleanup"):
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if op == "cleanup":
        path.unlink()
        VOL.commit()
    if op == "after":
        record["absent"] = not path.exists()
    return record


if __name__ == "__main__":
    nonce = str(uuid.uuid4())
    with modal.enable_output(), APP.run():
        proof = {
            op: scratch.remote(nonce, op)
            for op in ("writer", "reader", "cleanup", "after")
        }
    for record in proof.values():
        task(record["task"])
    require(
        len({r["task"] for r in proof.values()}) == 4
        and proof["after"]["absent"]
        and all(
            proof[k]["sha256"] == hashlib.sha256(nonce.encode()).hexdigest()
            for k in ("writer", "reader", "cleanup")
        ),
        "durability failed",
    )
    (HERE / "results/durability.json").write_bytes(encode({"nonce": nonce, **proof}))
