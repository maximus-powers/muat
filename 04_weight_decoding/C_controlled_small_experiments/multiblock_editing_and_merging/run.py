"""Bounded CPU replay. Run from the repository root."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1] / "weight-editing"
STATE = HERE.parents[2] / ".local_agent_state/overnight/track4"
CACHE = STATE / "hf_scratch"

for key in (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_XET_CACHE",
    "TMPDIR",
):
    os.environ[key] = str(CACHE)
for key in ("OMP", "MKL", "OPENBLAS"):
    os.environ[key + "_NUM_THREADS"] = "4"
os.environ.update(
    VECLIB_MAXIMUM_THREADS="4",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)

PINS = {
    "EleutherAI/pythia-70m": (
        "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
        "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15",
    ),
    "HuggingFaceTB/SmolLM2-135M": (
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    ),
}
PEAK = 0


def guard(used: int, free: int) -> None:
    if used > 3 * 2**29 or free < 25 * 2**30:
        raise RuntimeError("Scratch or free disk limit reached")


def check(extra: int = 0) -> None:
    import shutil

    global PEAK
    size = sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
    guard(size + extra, shutil.disk_usage("/Users/max").free - extra)
    PEAK = max(PEAK, size)


def sha(path: Path) -> str:
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_hash(path: Path) -> str:
    """Match the probe panel's ordered digest of tensor metadata and bytes."""
    import hashlib
    import json

    import torch
    from safetensors import safe_open

    digest = hashlib.sha256()
    with safe_open(path, framework="pt", device="cpu") as weights:
        for key in sorted(weights.keys()):
            tensor = weights.get_tensor(key)
            header = json.dumps(
                [key, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
            ).encode()
            digest.update(len(header).to_bytes(8, "big"))
            digest.update(header)
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def fetch(repo: str) -> dict:
    import time
    import urllib.request

    revision, expected = PINS[repo]
    directory = CACHE / repo
    directory.mkdir(parents=True)
    files = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        path = directory / name
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        for attempt in range(3):
            try:
                with (
                    urllib.request.urlopen(url, timeout=90) as source,
                    path.open("wb") as out,
                ):
                    while chunk := source.read(4 * 2**20):
                        check(len(chunk))
                        out.write(chunk)
                check()
                files[name] = sha(path)
                if name == "model.safetensors" and files[name] != expected:
                    raise OSError("Unexpected weights digest")
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        print(repo, name, path.stat().st_size, flush=True)
    tensor_sha = tensor_hash(directory / "model.safetensors")
    if repo == "HuggingFaceTB/SmolLM2-135M":
        expected_tensor = (
            "bd366c45105f19092957c97a997a5ce26b402f49cc7ef719437fd3df5d56d907"
        )
        if tensor_sha != expected_tensor:
            raise ValueError("Panel tensor digest mismatch")
    return {"revision": revision, "sha256": files, "tensor_sha256": tensor_sha}


def write(name: str, value: object) -> str:
    import json

    path = HERE / name
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return sha(path)


def execute() -> None:
    import gc
    import json

    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    import transformers
    from editing import test_edits, tune
    from models import LM
    from planted import benchmark
    from protocol import imports, protocol
    from specialists import select, test_merges

    config = PACKAGE / "configs/multiblock.json"
    settings = json.loads(config.read_text())
    torch.manual_seed(settings["seed"])
    write("planted.json", benchmark())
    sources = imports() + [Path(__file__).resolve(), config]
    if not all(p.is_relative_to(PACKAGE) or p.is_relative_to(HERE) for p in sources):
        raise RuntimeError("Unexpected import outside the shared checkout")
    manifest = {
        "settings": settings,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sources": {str(p.relative_to(HERE.parents[2])): sha(p) for p in sources},
        "protocol": protocol(),
        "models": {},
    }
    for repo in PINS:
        meta = fetch(repo)
        lm = LM(CACHE / repo)
        meta["editing"] = tune(lm, settings)
        meta["merging"] = select(lm, settings)
        manifest["models"][repo] = meta
        del lm
        gc.collect()
        check()
    digest = write("dev_freeze_manifest.json", manifest)
    (HERE / "dev_freeze_manifest.sha256").write_text(
        f"{digest}  dev_freeze_manifest.json\n"
    )
    assert write("frozen_track4_manifest.json", manifest) == digest
    (HERE / "frozen_track4_manifest.sha256").write_text(
        f"{digest}  frozen_track4_manifest.json\n"
    )
    print("Frozen", digest, flush=True)
    for repo in PINS:
        check()
        path = HERE / "dev_freeze_manifest.json"
        assert sha(path) == sha(HERE / "frozen_track4_manifest.json") == digest
        assert all(
            sha(HERE.parents[2] / p) == h for p, h in manifest["sources"].items()
        )
        meta = json.loads(path.read_text())["models"][repo]
        lm = LM(CACHE / repo)
        results = {
            "repo": repo,
            "freeze_sha256": digest,
            "edits": test_edits(lm, settings, meta["editing"]),
            "merges": test_merges(lm, settings, meta["merging"]),
        }
        write(repo.split("/")[1] + ".json", results)
        del lm
        gc.collect()
        check()


if __name__ == "__main__":
    import shutil

    CACHE.mkdir(parents=True, exist_ok=False)
    try:
        # Conservative reservation for this run plus concurrent pending transfers.
        check(3 * 2**29)
        guard(0, shutil.disk_usage("/Users/max").free - 20 * 2**30 - 3 * 2**29)
        (CACHE / "reservation").write_text("1.5 GiB local + 20 GiB peers")
        execute()
    finally:
        shutil.rmtree(CACHE)
        assert not CACHE.exists()
        assert not list(STATE.rglob("*.safetensors"))
        print("Peak scratch bytes", PEAK, "cache removed", flush=True)
