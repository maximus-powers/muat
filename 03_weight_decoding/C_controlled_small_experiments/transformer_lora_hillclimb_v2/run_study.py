"""Run one CPU-only stage from the repository root."""

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("transformer_lora_synthesis")
STATE = Path.cwd() / ".local_agent_state"
SCRATCH = STATE / "overnight/track3b_v2/hf_scratch"


def headroom():
    used = sum(p.stat().st_size for p in STATE.rglob("*") if p.is_file())
    free = shutil.disk_usage("/Users/max").free
    # Free space already reflects resident files. Allow three pending 3 GiB jobs
    # and 1 GiB of additional space here, even if their caches have not started.
    if free < (25 + 3 * 3 + 1) * 1024**3:
        raise OSError("Aggregate scratch reserve would breach 25 GiB")
    return {"free_bytes": free, "local_state_bytes": used, "pending_gib": 10}


def main(mode: str):
    if mode not in ("emit", "score"):
        raise ValueError("Choose emit or score")
    if SCRATCH.resolve() != SCRATCH or (SCRATCH.exists() and any(SCRATCH.iterdir())):
        raise RuntimeError("Expected an empty private scratch directory")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    try:
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            os.environ[key] = "4"
        for key in (
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "HF_XET_CACHE",
            "TMPDIR",
        ):
            os.environ[key] = str(SCRATCH)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.append(str(OLD))
        import torch

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        from cpu_model import CPUModel
        from study import PLAN, check_files, emit, score
        from transformer import download

        reserve = headroom()
        print(reserve, flush=True)
        folder = SCRATCH / "pythia"
        files = download(folder)
        check_files(files)
        model = CPUModel(folder, PLAN)
        for name in ("part1", "compositional"):
            if mode == "emit":
                emit(name, model, files, reserve)
            else:
                score(name, model)
            print(headroom(), flush=True)
    finally:
        shutil.rmtree(SCRATCH)
        assert not SCRATCH.exists()


if __name__ == "__main__":
    main(sys.argv[1])
