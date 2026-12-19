"""Shared CPU policy and pinned, disposable checkpoint downloads."""

import fcntl
import gc
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.with_name("causal_subject_routing_v3")
RESULTS = HERE / "results"
STATE = ROOT / ".local_agent_state/overnight"
CACHE = STATE / "track4d_hf_cache"
LOCK = STATE / "track4d.lock"
OLD_FREEZE = PRIOR / "results/dev_4c_freeze_manifest.json"
OLD_GRID = PRIOR / "results/dev_4c_grid_results.json"
HISTORY = "7357b3450b585b4b2c59931bb1040557c9e3d903"
PINS = {
    "EleutherAI/pythia-70m": (
        "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
        [3, 4],
        0.001,
    ),
    "HuggingFaceTB/SmolLM2-135M": (
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        list(range(5, 13)),
        0.1,
    ),
}
sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR))
import protocol_v3 as prior

prior.CACHE = CACHE
for key in (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_XET_CACHE",
    "HF_ASSETS_CACHE",
):
    os.environ[key] = str(CACHE)
os.environ.update(RAYON_NUM_THREADS="1", HF_HUB_DISABLE_XET="1")
sha, write = prior.sha, prior.write


def settings() -> dict:
    old = json.loads(OLD_FREEZE.read_text())
    assert old["optimization"]["steps"] == 20 and old["weight_cap"] == 0.25
    assert set(old["models"]) == set(PINS)
    for repo, (rev, route, damp) in PINS.items():
        spec = old["models"][repo]
        assert (
            spec["revision"],
            spec["EarlyMidRoute"],
            spec["lambda"],
            spec["rho"],
        ) == (rev, route, damp, 1.25)
    return old


def disk() -> int:
    free = shutil.disk_usage("/Users/max").free
    if free < 25 * 1024**3:
        raise RuntimeError("Less than 25 GiB free")
    return free


def run_models(callback):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Free bytes", disk(), flush=True)
        CACHE.mkdir(exist_ok=False)
        try:
            import checkpoints
            import torch

            torch.set_num_threads(4)
            torch.set_num_interop_threads(1)
            torch.set_default_device("cpu")
            assert torch.get_num_threads() == 4 and checkpoints.CACHE == CACHE
            from models import LM

            cfg = settings()
            for repo, spec in cfg["models"].items():
                path = checkpoints.fetch(repo, spec)
                disk()
                lm = LM(path)
                assert all(
                    p.device.type == "cpu" and p.dtype == torch.float32
                    for p in lm.model.parameters()
                )
                with torch.no_grad():
                    callback(lm, repo, spec, cfg)
                del lm
                gc.collect()
        finally:
            shutil.rmtree(CACHE)
            assert not CACHE.exists()
            print("Scratch removed", flush=True)
