"""Shared, content-checked package mounts."""

import hashlib
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": "04_weight_decoding/weight-decoding",
    "weight_editing": "04_weight_decoding/weight-decoding",
}


def packages() -> dict[str, Path]:
    return {k: ROOT.parents[2] / v / "src" / k for k, v in SOURCES.items()}


def library_hashes(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, src in paths.items():
        hashes = {
            str(p.relative_to(src)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in src.rglob("*.py")
        }
        if not hashes:
            raise ValueError("missing library " + name)
        result[name] = hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest()
    return result


def image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.8.0",
            "numpy==2.3.5",
            "transformers==4.57.6",
            "safetensors==0.7.0",
            "scipy==1.16.3",
            "huggingface_hub==0.36.0",
            "accelerate==1.12.0",
            "sentencepiece==0.2.1",
        )
        .env(
            {
                "PYTHONPATH": "/study:/libraries",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_XET": "1",
            }
        )
    )
    if modal.is_local():
        img = img.add_local_dir(
            ROOT,
            remote_path="/study",
            ignore=[
                "**/__pycache__/**",
                ".*cache/**",
                "**/heldout_*",
                ".pytest_cache/**",
            ],
        )
        for name, path in packages().items():
            img = img.add_local_dir(
                path, remote_path="/libraries/" + name, ignore=["**/__pycache__/**"]
            )
    return img
