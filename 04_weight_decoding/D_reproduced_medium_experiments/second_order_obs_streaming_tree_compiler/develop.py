from __future__ import annotations

import time

import modal

from cloud import IMAGE, VOL
from common import RESULTS, STATE, Record, canonical, check, inventory

app = modal.App("muat-second-order-open")


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    gpu="L4",
    cpu=2,
    memory=12288,
    timeout=1800,
    retries=0,
    single_use_containers=True,
)
def run() -> Record:
    start = time.monotonic()
    from experiment import develop

    VOL.reload()
    path = STATE / "open"
    check(not path.exists(), "Existing freeze")
    try:
        result = develop()
    finally:
        print(
            "GPU elapsed",
            time.monotonic() - start,
            modal.current_function_call_id(),
            flush=True,
        )
    (STATE / "pending").rename(path)
    (path / "validation.json").write_text(canonical(result))
    VOL.commit()
    return {
        "seconds": time.monotonic() - start,
        "call": modal.current_function_call_id(),
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    cpu=2,
    memory=8192,
    timeout=600,
    retries=0,
    single_use_containers=True,
)
def reader() -> Record:
    start = time.monotonic()
    VOL.reload()
    import json

    result = json.loads((STATE / "open/validation.json").read_text())
    files = inventory()
    return {
        "files": files,
        "data": result,
        "seconds": time.monotonic() - start,
        "call": modal.current_function_call_id(),
    }


if __name__ == "__main__":
    with modal.enable_output(), app.run():
        run_info = run.remote()
        print(run_info, flush=True)
        proof = reader.remote()
        (RESULTS / "validation.json").write_text(canonical(proof.pop("data")))
        (RESULTS / "durability.json").write_text(
            canonical({"gpu": run_info, "reader": proof})
        )
        print(proof)
