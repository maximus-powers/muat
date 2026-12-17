from __future__ import annotations

import modal

from common import HERE, PACKAGES, PKG, REPO

VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
RO = VOL.with_mount_options(read_only=True)
REMOTE = "/study/" + str(HERE.relative_to(REPO))
IMAGE = (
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
            "PYTHONPATH": ":".join(
                [REMOTE]
                + ["/study/" + p + "/src" for p in sorted(set(PACKAGES.values()))]
            ),
        }
    )
)
if modal.is_local():
    for name, root in PACKAGES.items():
        sub = root + "/src/" + name
        IMAGE = IMAGE.add_local_dir(
            REPO / sub, "/study/" + sub, ignore=["**/__pycache__/**"]
        )
    IMAGE = IMAGE.add_local_dir(REPO / PKG / "configs", "/study/" + PKG + "/configs")
    IMAGE = IMAGE.add_local_dir(
        HERE,
        REMOTE,
        ignore=[
            "**/__pycache__/**",
            ".pytest_cache/**",
            ".ruff_cache/**",
            ".mypy_cache/**",
        ],
    )
