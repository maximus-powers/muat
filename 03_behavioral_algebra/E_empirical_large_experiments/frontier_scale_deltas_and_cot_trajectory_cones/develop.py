"""Fit a fixed receiver intervention and export validation evidence."""

import json
import time
from pathlib import Path
from typing import Any

import modal
from contrasts import summarize
from runtime import APP, MOUNT, VOL, mounted


def train() -> dict[str, Any]:
    import torch
    from analysis import develop

    VOL.reload()
    start = time.monotonic()
    cpu = time.process_time()
    torch.cuda.reset_peak_memory_stats()
    report = develop()
    VOL.commit()
    return {
        "receivers": report,
        "gpu": torch.cuda.get_device_name(),
        "gpu_seconds": time.monotonic() - start,
        "cpu_seconds": time.process_time() - cpu,
        "peak_active_bytes": torch.cuda.memory_stats()["active_bytes.all.peak"],
    }


if __name__ == "__main__":
    VOL.hydrate()
    worker = APP.function(
        image=mounted(),
        volumes=MOUNT,
        gpu="L4",
        cpu=4,
        memory=32768,
        retries=0,
        timeout=1500,
        serialized=True,
    )(train)
    with modal.enable_output(), APP.run():
        results = worker.remote()
    results["contrasts"] = summarize(
        {k: v["validation"] for k, v in results["receivers"].items()}, 8
    )
    Path("results/development.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
