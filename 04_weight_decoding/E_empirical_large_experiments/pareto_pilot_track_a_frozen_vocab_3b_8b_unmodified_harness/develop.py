"""Run open captures and validation on one L4 at a time."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

from runtime import NAME, image


def work(op: str, keys: list[str], settings: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    volume = modal.Volume.from_name("muat-frozen-vocabulary-track-a")
    volume.reload()
    root = Path("/vol/open/transfer")
    results = []
    for key in keys:
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            if op == "capture":
                from capture import capture

                row = capture(key, root, settings)
            elif op == "validate":
                from validate import validate

                row = validate(key, root, settings)
            else:
                raise ValueError(op)
            volume.commit()
            row.update(
                gpu=torch.cuda.get_device_name(), gpu_seconds=time.monotonic() - t
            )
            results.append(row)
            print("finished", key, row["gpu_seconds"], flush=True)
        except Exception:  # noqa: BLE001 - retain cost even for a failed input
            import traceback

            traceback.print_exc()
            results.append({"error": key, "gpu_seconds": time.monotonic() - t})
            break
    return results


if __name__ == "__main__":
    op, *keys = sys.argv[1:]
    here = Path(__file__).resolve().parent
    settings = json.loads(
        (
            here.parents[1]
            / "weight-decoding/configs/unmodified_harness_track_a_compiler.json"
        ).read_text()
    )
    vol = modal.Volume.from_name(NAME, create_if_missing=True)
    app = modal.App(NAME)
    fn = app.function(
        image=image(),
        gpu="L4",
        cpu=6,
        memory=49152,
        timeout=5400,
        retries=0,
        serialized=True,
        volumes={"/vol": vol},
    )(work)
    with modal.enable_output(), app.run():
        call = fn.spawn(op, keys, settings)
        print(call.object_id, flush=True)
        rows = call.get()
    folder = here / "results"
    folder.mkdir(exist_ok=True)
    for row in rows:
        row["call"] = call.object_id
        path = folder / (op + "_" + row.get("key", "error_" + call.object_id) + ".json")
        with path.open("x") as out:
            out.write(json.dumps(row, sort_keys=True, allow_nan=False, indent=2) + "\n")
        if "error" in row:
            raise RuntimeError(row["error"])
