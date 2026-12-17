"""One isolated upstream evaluation per arm and task against a staged offline cache."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import modal
from weight_decoding.detached_modal_runner import run_detached

from .custody import RESOURCES, VERSION, preflight, verify_checkpoint
from .harness import LCB_COMMIT, PINS, SHOTS, TASKS, evaluate, stock_sanity
from .paired import sample_items
from .replay import read, screen_complete


def package(task: str) -> str:
    if task not in TASKS:
        raise ValueError(task)
    if task in SHOTS:
        return "lm_eval"
    if task in ("humaneval", "mbpp"):
        return "evalplus"
    if task in ("bigcodebench", "livecodebench"):
        return task
    return "lighteval"


def runtime(study: Path, task: str) -> modal.Image:
    name = package(task)
    requirements = {
        "lm_eval": [
            "lm-eval[hf,ifeval,math]==" + PINS["lm_eval"],
            "transformers==4.57.3",
            "datasets==3.6.0",
        ],
        "lighteval": [
            "lighteval==" + PINS["lighteval"],
            "transformers==4.57.3",
            "datasets==4.4.1",
            "xxhash==3.5.0",
            "torch==2.8.0",
        ],
        "evalplus": [
            "evalplus==" + PINS["evalplus"],
            "transformers==4.57.3",
            "accelerate==1.12.0",
            "torch==2.8.0",
        ],
        "bigcodebench": ["bigcodebench==" + PINS["bigcodebench"]],
        "livecodebench": [
            "git+https://github.com/LiveCodeBench/LiveCodeBench.git@" + LCB_COMMIT,
            "datasets==3.6.0",
        ],
    }[name]
    im = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential")
        .pip_install(*requirements, "scipy")
        .env(
            {
                "PYTHONPATH": "/opt/packages",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HOME": "/cache/" + VERSION + "/offline/" + name,
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
    )
    repo = study.parents[2]
    for section, dist in [
        ("02_behavioral_fingerprinting", "behavioral-fingerprinting"),
        ("03_behavioral_algebra", "behavioral-algebra"),
        ("04_weight_decoding", "weight-decoding"),
    ]:
        for src in (repo / section / dist / "src").iterdir():
            if (src / "__init__.py").is_file():
                im = im.add_local_dir(
                    src, "/opt/packages/" + src.name, ignore=["**/__pycache__/**"]
                )
    return im.add_local_dir(
        Path(__file__).parent, "/opt/packages/pilot", ignore=["**/__pycache__/**"]
    )


def score(
    arm: str, task: str, files: dict[str, str]
) -> tuple[dict[str, Any], bytes, bytes | None]:
    root = Path("/cache") / VERSION
    folder = root / ("sources" if "/" not in arm else "candidates") / arm
    verify_checkpoint(folder, files)
    started = datetime.now(UTC).isoformat()
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "upstream.log"
        if package(task) == "lighteval":
            import shutil

            folder = shutil.copytree(folder, Path(tmp) / "model")
            verify_checkpoint(folder, files)
        receipt = evaluate(folder, task, log)
        upstream = asdict(receipt)
        artifact = None
        if receipt.artifact_path is not None:
            artifact = receipt.artifact_path.read_bytes()
            upstream["artifact_path"] = receipt.artifact_path.name
        return (
            {
                "files": files,
                "started_utc": started,
                "finished_utc": datetime.now(UTC).isoformat(),
                "arm": arm,
                "task": task,
                "upstream": upstream,
                "gpu_seconds": time.monotonic() - start,
            },
            log.read_bytes(),
            artifact,
        )


def job_id(arm: str, task: str) -> str:
    return hashlib.sha256(json.dumps([arm, task]).encode()).hexdigest()


def require_stock(study: Path, staged: dict[str, Any]) -> None:
    """Admit edits only after every stock receipt and published floor agree."""
    scores = read(study / "results" / "stock.json")
    state = study.parents[2] / ".local_agent_state" / study.name / VERSION / "open"
    for size in ("1.5B", "3B", "7B"):
        rows = scores[size]
        stock_sanity(
            {k: v["score"] for k, v in rows.items()}, staged["stock_floors"][size]
        )
        for task, row in rows.items():
            folder = state / job_id(size, task)
            receipt = read(folder / "receipt.json")
            if (
                receipt["task"] != task
                or receipt["arm"] != size
                or receipt["upstream"]["raw_output_sha256"] != row["raw_output_sha256"]
                or hashlib.sha256((folder / "upstream.log").read_bytes()).hexdigest()
                != row["raw_output_sha256"]
                or receipt["files"] != staged["checkpoints"][size]
                or datetime.fromisoformat(receipt["finished_utc"]) >= datetime.now(UTC)
            ):
                raise ValueError("Invalid stock evidence")


def launch_score(study: Path, arm: str, task: str) -> None:
    report = read(study / "results" / "prompt_screen.json")
    screen_complete(report)
    package(task)
    if any(preflight(study.name).values()):
        raise PermissionError("Confirmation state changed")
    # This external inventory is the result of staging full checkpoints and
    # offline benchmark caches. The scoring worker never sees a download token.
    staged = read(study / "results" / "staged.json")
    if staged["screen"] != report or staged["sources"] != read(
        Path(__file__).with_name("sources.json")
    ):
        raise ValueError("Screen and staged sources differ")
    if (
        not arm
        or arm not in staged["checkpoints"]
        or any(p in ("", ".", "..") for p in arm.split("/"))
    ):
        raise ValueError("Unbound model")
    if arm not in ("1.5B", "3B", "7B"):
        require_stock(study, staged)
    files = staged["checkpoints"][arm]
    vol = modal.Volume.from_name(RESOURCES[study.name][0], create_if_missing=False)
    app = modal.App("pareto-open-evaluation")
    fn = app.function(
        image=runtime(study, task),
        volumes={"/cache": vol.read_only()},
        gpu="L4",
        block_network=True,
        restrict_modal_access=True,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        cpu=4,
        memory=65536,
        timeout=86400,
        serialized=True,
        include_source=False,
    )(score)
    name = job_id(arm, task)
    state = (
        study.parents[2] / ".local_agent_state" / study.name / VERSION / "open" / name
    )
    state.mkdir(parents=True, exist_ok=False)
    result: tuple[dict[str, Any], bytes, bytes | None] = run_detached(
        app, fn, state / "call.json", arm, task, files
    )
    record, raw, artifact = result
    if artifact is not None:
        if (
            hashlib.sha256(artifact).hexdigest()
            != record["upstream"]["artifact_sha256"]
        ):
            raise ValueError("Upstream artifact drift")
        (state / "upstream.json").write_bytes(artifact)
    if package(task) == "lm_eval":
        record["items"] = sample_items(task, read(state / "upstream.json"))
    if hashlib.sha256(raw).hexdigest() != record["upstream"]["raw_output_sha256"]:
        raise ValueError("Missing original upstream output")
    (state / "upstream.log").write_bytes(raw)
    (state / "receipt.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(state / "receipt.json")
