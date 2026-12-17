"""Python 3.12 Modal workers for development and sealed scoring."""

from pathlib import Path

import modal

APP = modal.App("muat-procrustes-pinning")
VOLUME = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
PACKAGES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": "04_weight_decoding/weight-decoding",
    "weight_editing": "04_weight_decoding/weight-decoding",
}
HERE = Path(__file__).resolve().parent
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "scipy==1.16.3", "numpy==2.3.5")
    .env(
        {
            "PYTHONPATH": "/packages:/study",
            "OMP_NUM_THREADS": "3",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
)
if modal.is_local():
    for name, base in PACKAGES.items():
        IMAGE = IMAGE.add_local_dir(
            HERE.parents[2] / base / "src" / name,
            "/packages/" + name,
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
    IMAGE = IMAGE.add_local_dir(
        HERE, "/study", ignore=["**/__pycache__/**", "**/*.pyc", ".*", "**/.*/**"]
    )


@APP.function(
    image=IMAGE,
    gpu="L40S",
    cpu=6,
    memory=32768,
    volumes={"/vol": VOLUME},
    timeout=7200,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def develop(job: str, first: int, last: int) -> dict[str, str]:
    import os

    import behavioral_algebra
    import behavioral_fingerprinting
    import torch
    import weight_decoding
    import weight_editing

    os.chdir("/study")
    print(
        torch.cuda.get_device_name(),
        [
            x.__name__
            for x in (
                behavioral_fingerprinting,
                behavioral_algebra,
                weight_decoding,
                weight_editing,
            )
        ],
        flush=True,
    )
    VOLUME.reload()
    if job == "teachers" and 0 <= first < last <= 544:
        from teachers import train_open

        train_open(first, last)
        VOLUME.commit()
        return {}
    if job in ("fit", "ladder"):
        from study import fit

        fit()
        VOLUME.commit()
        if job == "fit":
            return {}
        job = "validate"
    if job == "validate":
        from study import validate

        return validate()
    raise ValueError(job)


if __name__ == "__main__":
    import sys

    with modal.enable_output(), APP.run():
        call = develop.spawn(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
        print(call.object_id, flush=True)
        for file, content in call.get().items():
            (HERE / "results" / file).write_text(content)
