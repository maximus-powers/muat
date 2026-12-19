"""Isolated GPU subprocess. Only development jobs write to the evidence volume."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any
from grid import SEED, Row


def workload(panel: str, job: str, seed: int, data: Any) -> Row:
    """Identify the measured input sizes and ordered phases of a job."""
    fields: Row = dict(seed=seed)
    if job == "layout":
        phases = {
            model: [(m["phase"], m["tokens"]) for m in row["modes"]]
            for model, row in data.items()
        }
        prefill, decode = phases["ultra"]
        fields.update(context_length=prefill[1], decode_steps=decode[1])
    elif job == "serving":
        fields.update(
            context_length=len(data["prompt"]), decode_steps=len(data["generated"])
        )
        phases = {"generation": data["prompt"]}
    else:
        phases = {"kernels": [r["key"] for r in data]}
    identity = dict(panel=panel, job=job, phases=phases, **fields)
    raw = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(**fields, workload_sha256=hashlib.sha256(raw.encode()).hexdigest())


def main() -> None:
    panel, chip, job, destination = sys.argv[1:]
    start = time.time()
    import torch
    import triton
    import weight_decoding

    seed = SEED[panel]
    torch.manual_seed(seed)
    data: object
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if job == "layout":
            import layout

            data = layout.run(panel)
        elif job == "serving":
            import serving

            data = serving.run(panel)
        else:
            import kernels

            data = kernels.run(panel, int(job))
    root = Path(__file__).resolve().parent
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")
    }
    details = dict(
        panel=panel,
        chip=chip,
        job=job,
        started=start,
        finished=time.time(),
        device=torch.cuda.get_device_name(),
        count=torch.cuda.device_count(),
        image=os.environ["MODAL_IMAGE_ID"],
        task=os.environ["MODAL_TASK_ID"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        triton=triton.__version__,
        vllm=metadata.version("vllm"),
        distribution=weight_decoding.__version__,
        sources=sources,
        data=data,
    )
    if panel == "heldout":
        details.update(workload(panel, job, seed, data))
    Path(destination).write_text(
        json.dumps(details, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
