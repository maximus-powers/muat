"""Modal clients live on the driver. Resolve worker paths after dispatch."""

from __future__ import annotations

from pathlib import Path

import modal

NAME = "muat-frozen-vocabulary-track-a"
WHEEL = "5daaa1973bf874005f64f28d3834b875f6886f0d6475878e6a6c821994a5286a"


def image() -> modal.Image:
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "safetensors==0.6.2",
            "huggingface-hub==0.36.0",
            "numpy==2.2.6",
            "scipy==1.15.3",
        )
        .run_commands(
            "pip download --no-deps lm-eval==0.4.13 -d /tmp && echo '"
            + WHEEL
            + "  /tmp/lm_eval-0.4.13-py3-none-any.whl' | sha256sum -c - && pip install '/tmp/lm_eval-0.4.13-py3-none-any.whl[hf,ifeval]' datasets==3.6.0 peft==0.17.1 transformers==4.57.3 cma==4.4.0"
        )
        .env(
            {
                "PYTHONPATH": "/opt/study:/opt/packages",
                "OMP_NUM_THREADS": "3",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_DATASETS_TRUST_REMOTE_CODE": "0",
                "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            }
        )
    )
    ignore = ["**/__pycache__/**", ".*", "**/.pytest_cache/**"]
    for folder, package in (
        ("02_behavioral_fingerprinting", "behavioral-fingerprinting"),
        ("03_behavioral_algebra", "behavioral-algebra"),
        ("04_weight_decoding", "weight-decoding"),
    ):
        for name in (
            ["weight_decoding", "weight_editing"]
            if package == "weight-decoding"
            else [package.replace("-", "_")]
        ):
            img = img.add_local_dir(
                root / folder / package / "src" / name,
                remote_path="/opt/packages/" + name,
                ignore=ignore,
            )
    img = img.add_local_file(
        here.parents[1]
        / "weight-decoding/configs/unmodified_harness_track_a_compiler.json",
        remote_path="/opt/settings.json",
    )
    return img.add_local_dir(here, remote_path="/opt/study", ignore=ignore)
