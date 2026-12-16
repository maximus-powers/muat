"""Shared machine limits and immutable model identities."""

import fcntl
import hashlib
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT / ".local_agent_state"
OVERNIGHT = LOCAL / "overnight"
STATE = LOCAL / "refinement_state" / HERE.name
CLAIM = STATE.parent / "unseal_claims" / (HERE.name + ".lock")
CACHE = OVERNIGHT / "hf_stream_cache"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "4"
os.environ.update(
    HF_HOME=str(CACHE),
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    HF_HUB_DISABLE_XET="1",
    TOKENIZERS_PARALLELISM="false",
)
import torch

__all__ = [
    "CACHE",
    "CLAIM",
    "HERE",
    "LOCAL",
    "MODELS",
    "OVERNIGHT",
    "ROOT",
    "STATE",
    "digest",
    "metal",
    "reserve",
    "torch",
]

torch.set_num_threads(4)
MODELS = {
    "large": (
        "state-spaces/mamba-1.4b-hf",
        "6e46eae61c27280517feef46f536d16b91076f08",
        5488766864,
    ),
    "coder": (
        "Qwen/Qwen2.5-Coder-1.5B",
        "df3ce67c0e24480f20468b6ef2894622d69eb73b",
        3087467144,
    ),
    "instruct": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "31b70e2e869a7173562077fd711b654946d38674",
        3422777952,
    ),
    "mamba": (
        "state-spaces/mamba-370m-hf",
        "b519127f5bfaaa1c27dd938dad051ec360972b23",
        1486118288,
    ),
    "smol": (
        "HuggingFaceTB/SmolLM2-360M",
        "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
        723674912,
    ),
}


def reserve(size: int = 0) -> None:
    free = shutil.disk_usage("/Users/max").free
    if free < 20 * 1024**3 + size:
        raise OSError(
            f"SSD reserve: {free / 1024**3:.3f} GiB free, need {size / 1024**3:.3f} above 20 GiB"
        )


@contextmanager
def metal() -> Iterator[None]:
    with (OVERNIGHT / "mps.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reserve()
        try:
            yield
        finally:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
