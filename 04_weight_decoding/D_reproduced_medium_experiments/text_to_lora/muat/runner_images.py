"""Dependency pins and container images for the two Modal environments."""

from pathlib import Path
from typing import Any

EVALPLUS_PIN = (
    "evalplus @ git+https://github.com/evalplus/evalplus"
    "@1895d2f6aa8895044a7cf69defc24bd57695e885"
)
PYAIRPORTS_PIN = (
    "pyairports @ https://files.pythonhosted.org/packages/6e/75/"
    "b424aebc9f2fc5db319d5df5fff62fa19254c8ef974c254588d48c480df2/"
    "pyairports-2.1.1-py3-none-any.whl"
    "#sha256=3dfa0cc3e47696692ade92feccdc6b046968f2a75f5e30f65735d6db7251cb26"
)
PIP_PINS: tuple[str, ...] = (
    "accelerate>=1.0.0",
    "colorlog>=6.8.0",
    "datasets>=3.1.0,<4",
    "huggingface_hub>=0.26.0",
    "inflect>=7.0.0",
    "matplotlib>=3.8.0",
    "numpy>=1.26.4",
    "pandas>=2.2.0",
    "peft>=0.15.2",
    "pillow>=10.4.0",
    "pydantic>=2.6.0",
    "pytest>=8.2.0",
    "pyyaml>=6.0",
    "rouge-score>=0.1.2",
    "ruff>=0.14.9",
    "safetensors>=0.4.5",
    "scipy>=1.13.0",
    "termcolor>=2.4.0",
    "torch>=2.5.0",
    "torchmetrics>=1.4.0",
    "tqdm>=4.66.0",
    "transformers>=4.46.0,<5",
    "wandb>=0.18.0",
)

VLLM_PYTHON_VERSION = "3.11"
VLLM_PIP_PINS: tuple[str, ...] = (
    "vllm==0.5.4",
    "transformers==4.46.2",
    "peft==0.15.2",
    "accelerate==1.6.0",
    "datasets==3.5.1",
    "numpy==1.26.4",
    "pandas==2.2.3",
    "pyarrow==20.0.0",
    "setuptools==80.3.1",
    "colorlog>=6.8.0",
    "huggingface_hub>=0.26.0",
    "inflect>=7.0.0",
    "matplotlib>=3.8.0",
    "pytest>=8.2.0",
    "pyyaml>=6.0",
    "rouge-score>=0.1.2",
    "safetensors>=0.4.5",
    "scipy>=1.13.0",
    "termcolor>=2.4.0",
    "torchmetrics>=1.4.0",
    "tqdm>=4.66.0",
    "wandb>=0.18.0",
)

_IGNORE = ["**/__pycache__", "**/*.pyc", "**/runs/**", "**/train_outputs/**"]


def _mount_decoding(image: Any, experiment_root: Path, remote_root: Path) -> Any:
    package = experiment_root.parents[1] / "weight-decoding"
    remote = remote_root.parents[1] / "weight-decoding"
    for folder in ("configs", "tests"):
        image = image.add_local_dir(
            str(package / folder), remote_path=str(remote / folder), ignore=_IGNORE
        )
    return image.add_local_dir(
        str(package / "src/weight_decoding"),
        remote_path=str(remote_root / "weight_decoding"),
        ignore=_IGNORE,
    )


def build_modal_image(
    modal: Any, repo_root: Path, experiment_root: Path, remote_root: Path
) -> Any:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .uv_pip_install(*PIP_PINS, EVALPLUS_PIN)
        .env(
            {
                "PYTHONHASHSEED": "0",
                "TOKENIZERS_PARALLELISM": "false",
                "WANDB_MODE": "disabled",
            }
        )
        .add_local_dir(
            str(repo_root / "model_zoo"),
            remote_path=str(remote_root.parents[1] / "model_zoo"),
            ignore=_IGNORE,
        )
        .add_local_dir(
            str(experiment_root),
            remote_path=str(remote_root),
            ignore=_IGNORE,
        )
    )
    return _mount_decoding(image, experiment_root, remote_root)


def build_vllm_image(
    modal: Any, experiment_root: Path, remote_root: Path
) -> Any:
    """Upstream evaluation stack: `vllm==0.5.4` wheels exist for cp310/cp311."""
    image = (
        modal.Image.debian_slim(python_version=VLLM_PYTHON_VERSION)
        .apt_install("git")
        .uv_pip_install(*VLLM_PIP_PINS, PYAIRPORTS_PIN, EVALPLUS_PIN)
        .env(
            {
                "PYTHONHASHSEED": "0",
                "TOKENIZERS_PARALLELISM": "false",
                "WANDB_MODE": "disabled",
            }
        )
        .add_local_dir(
            str(experiment_root),
            remote_path=str(remote_root),
            ignore=_IGNORE,
        )
    )
    return _mount_decoding(image, experiment_root, remote_root)
