"""Shared immutable runtime and narrowly scoped source mounts."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
APP = modal.App("muat-wild-hub-ingestion")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
CLAIMS = modal.Dict.from_name("muat-refinement-unseal-claims", create_if_missing=False)
STATE = Path("/vol/refinement_state") / ROOT.name / "template_aware_v1"
KEY = ROOT.name + ":template_aware_v1:stage2"
BASE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "safetensors==0.8.0",
        "numpy==2.3.5",
        "scipy==1.16.3",
        "requests==2.32.5",
        "modal==1.7.0",
        "scikit-learn",
    )
    .env(
        {
            "HF_HOME": "/dev/shm/hub",
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": "/code/04_weight_decoding/weight-decoding/src:/code:/code/03_behavioral_algebra/behavioral-algebra/src:/code/02_behavioral_fingerprinting/behavioral-fingerprinting/src:/code/"
            + str(ROOT.relative_to(REPO)),
        }
    )
)


def mounted() -> modal.Image:
    runner = "04_weight_decoding/weight-decoding/src/weight_decoding/detached_modal_runner.py"
    image = BASE.add_local_file(REPO / runner, remote_path="/code/" + runner)
    for folder in [
        ROOT,
        REPO / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra",
        REPO
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting",
    ]:
        image = image.add_local_dir(
            folder,
            remote_path="/code/" + str(folder.relative_to(REPO)),
            ignore=[
                "**/__pycache__/**",
                "**/.mypy_cache/**",
                "**/.pytest_cache/**",
                "**/.ruff_cache/**",
            ],
        )
    config = (
        REPO
        / "03_behavioral_algebra/behavioral-algebra/configs/wild_hub_ingestor_ablation.json"
    )
    return image.add_local_file(
        config, remote_path="/code/" + str(config.relative_to(REPO))
    )
