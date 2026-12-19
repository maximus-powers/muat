"""Isolated GPU subprocess. Only development jobs write to the evidence volume."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path


def main() -> None:
    panel, chip, job, destination = sys.argv[1:]
    start = time.time()
    import torch
    import triton
    import weight_decoding
    from grid import SEED

    torch.manual_seed(SEED[panel])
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
    Path(destination).write_text(
        json.dumps(details, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
