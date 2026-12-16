"""Check space before fetching each pinned file and always evict scratch."""

import gc
import shutil
import time
import urllib.request
from contextlib import contextmanager

from protocol_v3 import CACHE, history, previous, sha


def fetch(repo, spec):
    folder = CACHE / repo
    folder.mkdir(parents=True)
    for name, expected in spec["sha256"].items():
        path = folder / name
        url = f"https://huggingface.co/{repo}/resolve/{spec['revision']}/{name}"
        for attempt in range(3):
            if shutil.disk_usage("/Users/max").free < 25 * 1024**3 + 2**30:
                raise RuntimeError("Insufficient disk space for scratch")
            try:
                with (
                    urllib.request.urlopen(url, timeout=90) as response,
                    path.open("wb") as out,
                ):
                    shutil.copyfileobj(response, out, 4 * 2**20)
                if sha(path) != expected:
                    raise OSError("Unexpected checkpoint digest")
                print(repo, name, expected, flush=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    return folder


@contextmanager
def scratch():
    CACHE.mkdir(parents=True, exist_ok=False)
    try:
        yield
    finally:
        shutil.rmtree(CACHE)
        if CACHE.exists():
            raise RuntimeError("Cache eviction failed")
        print("Scratch removed", flush=True)


def run_models(callback):
    history()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    from models import LM

    prior = previous()
    torch.manual_seed(prior["settings"]["seed"])
    with scratch():
        for repo, spec in prior["models"].items():
            lm = LM(fetch(repo, spec))
            assert all(
                p.device.type == "cpu" and p.dtype == torch.float32
                for p in lm.model.parameters()
            )
            with torch.no_grad():
                callback(lm, repo, spec, prior["settings"])
            del lm
            gc.collect()
