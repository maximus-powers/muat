"""Shared offline image for CPU preflight and single L4 calls."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / "behavioral-fingerprinting"
VOLUME = "muat-refinement-vol"
VOL = modal.Volume.from_name(VOLUME)
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "numpy==2.2.6",
        "scipy==1.15.3",
        "transformers==4.57.3",
        "huggingface_hub==0.36.0",
        "diffusers==0.35.2",
        "pillow==11.3.0",
        "safetensors==0.6.2",
    )
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": "/opt/experiment/atlas:/opt/behavioral-fingerprinting/src",
        }
    )
)


def mounted_image() -> modal.Image:
    return (
        IMAGE.add_local_file(
            PACKAGE / "tests/test_multimodal_rosetta_atlas.py",
            "/opt/behavioral-fingerprinting/tests/test_multimodal_rosetta_atlas.py",
        )
        .add_local_dir(
            ROOT,
            "/opt/experiment/atlas",
            ignore=[
                "**/__pycache__/**",
                "**/.pytest_cache/**",
                "**/.mypy_cache/**",
                "**/.ruff_cache/**",
                "**/*.pyc",
            ],
        )
        .add_local_file(
            PACKAGE / "src/behavioral_fingerprinting/multimodal_rosetta_atlas.py",
            "/opt/behavioral-fingerprinting/src/behavioral_fingerprinting/multimodal_rosetta_atlas.py",
        )
        .add_local_file(
            PACKAGE / "configs/multimodal_rosetta_atlas_ablation.json",
            "/opt/behavioral-fingerprinting/configs/multimodal_rosetta_atlas_ablation.json",
        )
    )
