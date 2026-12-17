"""Use the same modules for development, preflight and confirmation."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent if modal.is_local() else Path("/root/study")
PACKAGE = "04_weight_decoding/weight-decoding"
PACKAGES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": PACKAGE,
    "weight_editing": "04_weight_decoding/weight-decoding",
}
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
STATE = Path("/vol/refinement_state/behavioral_flow_matching_and_tree_transport")
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.8.0", "numpy==2.2.6", "scipy==1.16.3", "safetensors==0.6.2"
    )
    .env(
        {
            "PYTHONPATH": "/root/study:/root/study/stage2_scorer:/root/packages",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NVIDIA_TF32_OVERRIDE": "0",
        }
    )
)
if modal.is_local():
    repo = ROOT.parents[2]
    for module, base in PACKAGES.items():
        IMAGE = IMAGE.add_local_dir(
            repo / base / "src" / module,
            f"/root/packages/{module}",
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
    IMAGE = IMAGE.add_local_dir(repo / PACKAGE / "configs", "/root/configs")
    IMAGE = IMAGE.add_local_dir(
        ROOT,
        "/root/study",
        ignore=["**/__pycache__/**", "**/.*/**", ".*/**", "**/*.pyc"],
    )
