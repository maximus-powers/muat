"""Isolate the local CPU run, including model and tokenizer caches."""

import fcntl
import os
import shutil
import sys
from contextlib import contextmanager

from protocol import ROOT, V3, read

STATE = ROOT / ".local_agent_state/overnight"
CACHE = STATE / "track3b_v4_hf_cache"


def disk_check():
    if shutil.disk_usage("/Users/max").free < 25 * 1024**3:
        raise OSError("Insufficient disk space")


@contextmanager
def session():
    if not __debug__ or CACHE.resolve() != CACHE:
        raise RuntimeError("Require assertions and a private scratch directory")
    with (STATE / "track3b_v4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        disk_check()
        CACHE.mkdir(exist_ok=False)
        try:
            sys.dont_write_bytecode = True
            for var in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "OMP_THREAD_LIMIT",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                os.environ[var] = "4"
            for var in (
                "HF_HOME",
                "HF_HUB_CACHE",
                "HUGGINGFACE_HUB_CACHE",
                "HF_XET_CACHE",
                "TMPDIR",
                "TORCH_HOME",
            ):
                os.environ[var] = str(CACHE)
            os.environ.update(
                CUDA_VISIBLE_DEVICES="",
                TOKENIZERS_PARALLELISM="false",
                HF_HUB_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
            )
            import torch

            torch.set_num_threads(4)
            torch.set_num_interop_threads(1)
            yield
        finally:
            shutil.rmtree(CACHE)
            assert not CACHE.exists()


def load_model():
    import torch
    import transformers
    from cpu_model import CPUModel
    from study import PLAN
    from transformer import download

    old = read(V3 / "part1_v3_val_manifest.json")
    assert PLAN == old["teacher_config"] and PLAN["device"] == "cpu"
    assert PLAN["revision"] == "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
    assert (torch.__version__, transformers.__version__) == (
        old["torch"],
        old["transformers"],
    )
    assert torch.get_num_threads() == 4
    folder = CACHE / "pythia"
    files = download(folder)
    assert files == old["files"]
    disk_check()
    model = CPUModel(folder, PLAN)
    assert all(
        p.device.type == "cpu" and p.dtype == torch.float32
        for p in model.model.parameters()
    )
    return model, files
