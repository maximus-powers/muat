"""CPU verification and fresh export are isolated from the single-use scorer."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import modal

from recovery_core import PARENT, REMOTE, empty, export_local
from verify_recovery import (
    HERE,
    ORIGINAL,
    Record,
    authorization,
    check,
    freeze,
    frozen,
    replay,
    validate_identity,
    verify,
)

VOL = modal.Volume.from_name(
    "muat-refinement-vol", environment_name="main", create_if_missing=False
)
READ_ONLY = VOL.with_mount_options(read_only=True)
cpu = modal.App("muat-elastic-recovery-check")
scoring = modal.App("muat-elastic-recovery-score")
IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "accelerate==1.16.0",
        "numpy==2.4.6",
        "scipy==1.17.1",
        "sentencepiece",
    )
    .env(
        {
            "PYTHONPATH": ":".join(
                str(REMOTE / p)
                for p in [
                    PARENT / HERE.name,
                    PARENT / ORIGINAL.name,
                    *(Path(p) / "src" for p in freeze.PACKAGES),
                ]
            ),
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
)
if modal.is_local():
    for path in [
        *map(Path, freeze.PACKAGES),
        PARENT / ORIGINAL.name,
        PARENT / HERE.name,
    ]:
        IMAGE = IMAGE.add_local_dir(
            HERE.parents[2] / path,
            str(REMOTE / path),
            ignore=[
                "**/__pycache__/**",
                "**/*.egg-info/**",
                ".mypy_cache/**",
                ".ruff_cache/**",
                ".pytest_cache/**",
            ],
        )


@cpu.function(
    image=IMAGE,
    volumes={"/vol": READ_ONLY},
    cpu=2,
    serialized=True,
    single_use_containers=True,
    retries=0,
    timeout=1800,
)
def preflight(original: str, recovery: str) -> Record:
    from importlib import import_module

    from recovery_core import live, mounted, precheck

    identity = live()
    validate_identity(identity)
    info = precheck(mounted(READ_ONLY), original, recovery)[1]
    info["modal_version"] = modal.__version__
    info["live_identity"] = identity
    info["live_identity_valid"] = True
    info["gpu"] = import_module("torch").cuda.device_count()
    if info["gpu"]:
        raise RuntimeError("CPU preflight only")
    return info


@scoring.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L40S",
    memory=65536,
    serialized=True,
    single_use_containers=True,
    retries=0,
    timeout=14400,
)
def evaluate_recovery(original: str, recovery: str, human: str) -> str:
    from recovery_core import mounted, score

    return score(mounted(VOL), original, recovery, human)


@cpu.function(
    image=IMAGE,
    volumes={"/vol": READ_ONLY},
    cpu=2,
    serialized=True,
    single_use_containers=True,
    retries=0,
    timeout=1800,
)
def recovery_export_reader(
    original: str, recovery: str, human: str
) -> dict[str, bytes]:
    from recovery_core import mounted, read_export

    return read_export(mounted(READ_ONLY), original, recovery, human)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("preflight", "score", "read-only"))
    parser.add_argument("--approved-original-binding", required=True)
    parser.add_argument("--approved-recovery-binding", required=True)
    parser.add_argument("--human-authorization")
    args = parser.parse_args()
    original, recovery = args.approved_original_binding, args.approved_recovery_binding
    check(version("modal") == "1.7.0", "Expected Modal 1.7.0")
    manifest = verify(original, recovery)
    empty(HERE / "results")
    check(not list(frozen.RESULTS.glob("heldout_*")), "Already exported")
    if args.action == "preflight":
        with cpu.run(environment_name="main"):
            call = preflight.spawn(original, recovery)
            print(call.object_id, flush=True)
            print(json.dumps(call.get(), sort_keys=True))
        return
    human = args.human_authorization or ""
    authorization(human)
    expected = None
    if args.action == "score":
        with scoring.run(environment_name="main"):
            operation = evaluate_recovery.spawn(original, recovery, human)
            print(operation.object_id, flush=True)
            expected = operation.get()
    with cpu.run(environment_name="main"):
        files = recovery_export_reader.remote(original, recovery, human)
    export_local(files, recovery, human, expected)
    replay(frozen.RESULTS, HERE / "results", manifest, recovery, human)


if __name__ == "__main__":
    main()
