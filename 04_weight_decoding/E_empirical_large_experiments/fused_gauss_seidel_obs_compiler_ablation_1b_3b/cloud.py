from __future__ import annotations

from pathlib import Path
from typing import Any

import modal

VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
RO = VOL.with_mount_options(read_only=True)
APP = modal.App("muat-fused-compiler-development")


def build() -> modal.Image:
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    package = "04_weight_decoding/weight-decoding"
    names = {
        "weight_decoding": package,
        "weight_editing": package,
        "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
        "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    }
    remote = "/opt/muat/"
    paths = [str(here.relative_to(root))] + sorted({p + "/src" for p in names.values()})
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.8.0",
            "numpy==2.4.6",
            "scipy==1.17.1",
            "transformers==4.57.3",
            "modal==1.7.0",
        )
        .env(
            {
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": ":".join(remote + p for p in paths),
            }
        )
    )
    if modal.is_local():
        for name, p in names.items():
            sub = f"{p}/src/{name}"
            image = image.add_local_dir(
                root / sub, remote + sub, ignore=["**/__pycache__/**"]
            )
        cfg = package + "/configs/fused_gauss_seidel_obs_compiler.json"
        image = image.add_local_file(root / cfg, remote + cfg)
        image = image.add_local_dir(
            here, remote + paths[0], ignore=["**/__pycache__/**", ".*cache/**"]
        )
    return image


IMAGE = build()


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    gpu="L4",
    timeout=1800,
    memory=16384,
    retries=0,
    single_use_containers=True,
)
def develop(mode: str) -> dict[str, Any]:
    import time

    start = time.monotonic()
    import torch

    if "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("L4 required")
    with torch.inference_mode():
        if mode == "teachers":
            from teachers import collect

            result = collect()
        else:
            from experiment import run

            result = run(mode)
    result["seconds"] = time.monotonic() - start
    result["call"] = modal.current_function_call_id()
    return result


if __name__ == "__main__":
    import json
    import sys

    with modal.enable_output(), APP.run():
        output = develop.remote(sys.argv[1])
        Path(sys.argv[2]).write_text(
            json.dumps(output, sort_keys=True, allow_nan=False) + "\n"
        )
