"""Identical package mounts for open fitting, inspection and scoring."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent if modal.is_local() else Path("/root/experiment")
PACKAGES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": "04_weight_decoding/weight-decoding",
    "weight_editing": "04_weight_decoding/weight-decoding",
}
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.8.0", "numpy==2.2.6", "scipy==1.16.3", "safetensors==0.6.2"
    )
    .env(
        {
            "PYTHONPATH": "/root/experiment:/root/experiment/stage2_scorer:/root/packages",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NVIDIA_TF32_OVERRIDE": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
)
if modal.is_local():
    ignore = ["**/__pycache__/**", "**/*.pyc", "**/.*/**", ".*/**"]
    for name, path in PACKAGES.items():
        IMAGE = IMAGE.add_local_dir(
            ROOT.parents[2] / path / "src" / name,
            "/root/packages/" + name,
            ignore=ignore,
        )
    for filename in (
        "decontamination_certificate.json",
        "wire_equivariant_decoder_ablation.json",
    ):
        IMAGE = IMAGE.add_local_file(
            ROOT.parents[2] / PACKAGES["weight_decoding"] / "configs" / filename,
            "/root/configs/" + filename,
        )
    IMAGE = IMAGE.add_local_dir(ROOT, "/root/experiment", ignore=ignore)
