"""Run from the repository root. Both development searches precede any test fit."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.with_name("multiblock_editing_and_merging")
PACKAGE = HERE.parents[1] / "weight-editing"
STATE = ROOT / ".local_agent_state/overnight/track4b"
CACHE = STATE / "hf_scratch"
for key in (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_XET_CACHE",
    "TMPDIR",
):
    os.environ[key] = str(CACHE)
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[key] = "4"
os.environ.update(
    TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
)
PEAK = 0


def check(extra: int = 0) -> None:
    import shutil

    global PEAK
    used = sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
    PEAK = max(PEAK, used)
    if (
        used + extra > 2**30
        or shutil.disk_usage("/Users/max").free - extra < 45 * 2**30
    ):
        raise RuntimeError("Exceeded scratch budget or peer reservation")


def sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, value: dict) -> str:
    import json

    path = HERE / name
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise RuntimeError(
            f"Preserve {name}. Replay in a separate copy without generated JSON."
        )
    path.write_text(content)
    return sha(path)


def fetch(repo: str, model: dict) -> None:
    import time
    import urllib.request

    root = CACHE / repo
    root.mkdir(parents=True)
    for name, digest in model["sha256"].items():
        path = root / name
        url = f"https://huggingface.co/{repo}/resolve/{model['revision']}/{name}"
        for attempt in range(3):
            try:
                with (
                    urllib.request.urlopen(url, timeout=90) as response,
                    path.open("wb") as out,
                ):
                    while chunk := response.read(4 * 2**20):
                        check(len(chunk))
                        out.write(chunk)
                if sha(path) != digest:
                    raise OSError("Unexpected file digest")
                print(repo, name, digest, flush=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def execute() -> None:
    import gc
    import json
    import sys
    from importlib.metadata import version

    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    sys.path.insert(0, str(OLD))
    import edits
    import merges
    from hill_protocol import windows
    from models import LM
    from panels import anchors, associations

    config = PACKAGE / "configs/collateral_hillclimb_v050.yaml"
    settings = json.loads(config.read_text())
    torch.manual_seed(settings["seed"])
    prior = OLD / "frozen_track4_manifest.json"
    assert (
        sha(prior) == "2e91105f30330fbc7695492a6db06d8dc68ddbdbe367c699cb3a70ff58cd210e"
    )
    pinned = json.loads(prior.read_text())
    files = [ROOT / path for path in pinned["sources"]]
    assert all(sha(ROOT / p) == h for p, h in pinned["sources"].items())
    files += [
        prior,
        config,
        PACKAGE / "pyproject.toml",
        PACKAGE / "src/weight_editing/__init__.py",
    ]
    files += [
        PACKAGE / "src/weight_editing" / name
        for name in ("context_damped_multiblock.py", "hybrid_ties_nullspace.py")
    ]
    files += [
        HERE / name
        for name in (
            "contexts.py",
            "covariance.py",
            "edits.py",
            "hill_protocol.py",
            "merges.py",
            "run_study.py",
        )
    ]
    files += [OLD / (repo.split("/")[1] + ".json") for repo in pinned["models"]]
    for line in (OLD / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ")
        if (ROOT / path).parent == OLD and ROOT / path in files:
            assert sha(ROOT / path) == digest
    sources = {str(p.relative_to(ROOT)): sha(p) for p in files}

    def verify():
        assert all(sha(ROOT / p) == h for p, h in sources.items())
        for module in tuple(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if path and str(path).startswith(str(HERE.parents[1]) + "/"):
                assert Path(path).resolve() in files, path

    manifest = {
        "sources": sources,
        "settings": settings,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "dependencies": {
            p: version(p)
            for p in ("torch", "transformers", "safetensors", "tokenizers", "numpy")
        },
        "python": sys.version.split()[0],
        "models": {},
        "covariance_windows": windows(),
        "edit_arms": edits.ARMS,
        "merge_arms": merges.ARMS,
        "primary": "Base miss and full hit and omission miss. Refit retained contexts at every layer. Bootstrap paired edits with both paraphrases, and paired anchor texts separately.",
        "panel": "0.4.0 unchanged order. Dev only until freeze. Validation uses 32 anchors. Test uses 64 anchors and the first 48 for merge English PPL.",
    }
    verify()
    cache = {}
    for repo, model in pinned["models"].items():
        fetch(repo, model)
        lm = LM(CACHE / repo)
        assert all(p.device.type == "cpu" for p in lm.model.parameters())
        fixed = model["editing"]["chosen"]
        editing, metrics = edits.develop(lm, settings, fixed)
        merging, data = merges.develop_merges(lm, settings["merge"])
        cache[repo] = metrics, data
        manifest["models"][repo] = {
            "revision": model["revision"],
            "sha256": model["sha256"],
            "editing": editing,
            "merging": merging,
        }
        assert (
            settings["merge"]["density"][merging["chosen"][merges.ARMS[0]]]
            == model["merging"]["density"]
        )
        del lm
        gc.collect()
        check()
    verify()
    name = "frozen_track4b_manifest.json"
    digest = write(name, manifest)
    (HERE / "frozen_track4b_manifest.sha256").write_text(f"{digest}  {name}\n")
    print("Frozen", digest, flush=True)
    test = associations(False)
    corpus = set(windows())
    assert len(corpus) == 1024 and not corpus.intersection(
        anchors(True) + anchors(False)
    )
    assert not corpus.intersection(p for r in test for p in r.prompts())
    assert not {r.subject.lower() for r in test}.intersection(
        " ".join(corpus).lower().replace(".", "").replace(",", "").split()
    )
    for repo, (metrics, data) in cache.items():
        check()
        verify()
        assert sha(HERE / name) == digest
        model = json.loads((HERE / name).read_text())["models"][repo]
        filename = repo.split("/")[1] + ".json"
        previous = json.loads((OLD / filename).read_text())
        lm = LM(CACHE / repo)
        rows = edits.evaluate_panel(lm, settings, model["editing"], metrics, previous)
        merges_out = merges.evaluate_merges(
            lm, settings["merge"], model["merging"], data, previous
        )
        write(
            filename,
            {
                "repo": repo,
                "freeze_sha256": digest,
                "edits": rows,
                "merges": merges_out,
            },
        )
        del lm
        gc.collect()
        check()


if __name__ == "__main__":
    import shutil

    CACHE.mkdir(parents=True, exist_ok=False)
    try:
        check(2**30)
        print(
            "Aggregate local state bytes",
            sum(p.stat().st_size for p in STATE.parents[1].rglob("*") if p.is_file()),
            "reserving 20 GiB for peers",
            flush=True,
        )
        execute()
    finally:
        shutil.rmtree(CACHE)
        assert not CACHE.exists() and not list(STATE.rglob("*.safetensors"))
        print("Cache removed, peak bytes", PEAK, flush=True)
