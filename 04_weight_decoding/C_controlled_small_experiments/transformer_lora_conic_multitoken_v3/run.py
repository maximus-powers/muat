"""Run from the repository root with the pinned CPU environment."""

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path.cwd() / ".local_agent_state/overnight/track3b_v3_hf_cache"


def main(mode):
    if mode not in ("emit", "score") or not __debug__:
        raise ValueError("Use emit or score with assertions enabled")
    if CACHE.resolve() != CACHE:
        raise RuntimeError("Expected a private directory")
    CACHE.mkdir(exist_ok=False)
    try:
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OMP_THREAD_LIMIT",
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
            os.environ[key] = str(CACHE)
        os.environ.update(
            CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1"
        )
        sys.path.extend(
            str(HERE.with_name(p))
            for p in ("transformer_lora_hillclimb_v2", "transformer_lora_synthesis")
        )
        import torch

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        from cpu_model import CPUModel
        from experiment import emit, score
        from study import PLAN, check_files
        from transformer import download

        if shutil.disk_usage("/Users/max").free < 25 * 1024**3:
            raise OSError("Insufficient free disk space")
        folder = CACHE / "pythia"
        files = download(folder)
        check_files(files)
        free = shutil.disk_usage("/Users/max").free
        if free < 25 * 1024**3:
            raise OSError("Insufficient free disk space")
        print("Verified model files, free bytes", free, flush=True)
        model = CPUModel(folder, PLAN)
        assert all(
            p.dtype == torch.float32 and p.device.type == "cpu"
            for p in model.model.parameters()
        )
        if mode == "emit":
            emit(model, files)
        else:
            score(model)
    finally:
        shutil.rmtree(CACHE)
        assert not CACHE.exists()


if __name__ == "__main__":
    main(sys.argv[1])
