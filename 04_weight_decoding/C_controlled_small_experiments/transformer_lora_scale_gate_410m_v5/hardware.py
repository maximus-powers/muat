"""Local device lease and short-lived pinned weight cache."""

import fcntl
import shutil
import urllib.request
from contextlib import contextmanager

from design import CACHE, MODEL, REV, ROOT, SMALL, SMALL_REV, STATE, sha


def guard(minimum=28):
    free = shutil.disk_usage(ROOT.parent).free / 2**30
    if free < minimum:
        raise OSError(f"Only {free:.3f} GiB free")
    return free


@contextmanager
def session():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with (STATE.parent / "preflagship/mac_preflagship.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import torch

        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        assert torch.backends.mps.is_available() and torch.get_num_threads() == 3
        try:
            yield
        finally:
            torch.mps.synchronize()


def fetch(repo, revision, folder, names):
    folder.mkdir()
    files = {}
    for name in names:
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        target = folder / name
        limit = (1800 if name == "model.safetensors" else 8) * 2**20
        with urllib.request.urlopen(url, timeout=120) as src, target.open("xb") as dst:
            while chunk := src.read(2**20):
                guard()
                if dst.tell() + len(chunk) > limit:
                    raise ValueError("Unexpected download size")
                dst.write(chunk)
        files[name] = sha(target)
        print(repo, name, files[name], flush=True)
    return files


def load_model():
    from transformers import AutoTokenizer

    from backbone import Model

    with (STATE / "hf_weight_cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        guard(30)
        if CACHE.resolve() != CACHE:
            raise ValueError("Expected private scratch path")
        CACHE.mkdir()
        try:
            names = ["tokenizer.json", "tokenizer_config.json"]
            files = {
                SMALL: fetch(SMALL, SMALL_REV, CACHE / "small", names),
                MODEL: fetch(
                    MODEL,
                    REV,
                    CACHE / "large",
                    [*names, "config.json", "model.safetensors"],
                ),
            }
            model = Model(CACHE / "large")
            reference = AutoTokenizer.from_pretrained(
                CACHE / "small",
                config=model.model.config,
                local_files_only=True,
                trust_remote_code=False,
            )
        finally:
            shutil.rmtree(CACHE)
            assert not CACHE.exists()
    print("Cache removed, free GiB", guard(32.5), flush=True)
    return model, reference, files
