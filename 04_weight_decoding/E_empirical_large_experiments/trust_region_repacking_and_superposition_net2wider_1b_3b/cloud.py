from __future__ import annotations

from pathlib import Path

import modal

from storage import HERE, PACKAGES

VOL = modal.Volume.from_name(
    "muat-refinement-vol", environment_name="main", create_if_missing=False
)
RO = VOL.with_mount_options(read_only=True)
REMOTE = Path("/study") / HERE.relative_to(HERE.parents[2])
IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.8.0",
    "transformers==4.57.3",
    "accelerate==1.16.0",
    "numpy==2.4.6",
    "scipy==1.17.1",
    "sentencepiece",
)
IMAGE = IMAGE.env(
    {
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ":".join(
            [str(REMOTE)]
            + ["/study/" + p + "/src" for p in sorted(set(PACKAGES.values()))]
        ),
    }
)
if modal.is_local():
    for name, path in PACKAGES.items():
        sub = path + "/src/" + name
        IMAGE = IMAGE.add_local_dir(
            HERE.parents[2] / sub, "/study/" + sub, ignore=["**/__pycache__/**"]
        )
    IMAGE = IMAGE.add_local_dir(
        HERE,
        str(REMOTE),
        ignore=[
            "**/__pycache__/**",
            ".pytest_cache/**",
            ".mypy_cache/**",
            ".ruff_cache/**",
        ],
    )
