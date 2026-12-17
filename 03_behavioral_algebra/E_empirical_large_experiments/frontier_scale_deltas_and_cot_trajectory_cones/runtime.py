"""Shared Modal image and storage for the frontier probe."""

from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import modal

if TYPE_CHECKING:
    from typing import Protocol

    from transformers import PreTrainedTokenizerBase

    class TokenizerLoader(Protocol):
        def __call__(
            self, folder: Path, /, *, local_files_only: bool, trust_remote_code: bool
        ) -> PreTrainedTokenizerBase: ...


NAME = "frontier_scale_deltas_and_cot_trajectory_cones"
ROOT = Path("/vol/refinement_state") / NAME
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
MOUNT: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {"/vol": VOL}
APP = modal.App("muat-frontier-cones")
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "safetensors==0.6.2",
        "huggingface-hub==0.36.0",
        "numpy==2.2.6",
        "scipy==1.15.3",
    )
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": "/study:/package/src",
            "OMP_NUM_THREADS": "2",
        }
    )
)


def mounted() -> modal.Image:
    here = Path(__file__).resolve().parent
    return IMAGE.add_local_dir(
        here,
        remote_path="/study",
        ignore=["**/__pycache__/**", ".*", "**/.pytest_cache/**"],
    ).add_local_dir(
        here.parents[1] / "behavioral-algebra",
        remote_path="/package",
        ignore=["**/__pycache__/**", ".*"],
    )
