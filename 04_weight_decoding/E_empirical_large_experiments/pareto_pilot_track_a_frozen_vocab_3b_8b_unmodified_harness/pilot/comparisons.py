"""Execute whole-checkpoint merges separately from generation and scoring."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal
from weight_decoding.detached_modal_runner import run_detached
from weight_decoding.realistic_harness_contract import MERGE_METHODS

from .custody import RESOURCES, VERSION, A, canonical, preflight, sha
from .harness import PINS, merge
from .replay import read, screen_complete


def merge_worker(
    study: str, size: str, method: str, report: dict[str, Any]
) -> dict[str, Any]:
    from .harness import TASKS

    screen_complete(report)
    if any(preflight(study).values()):
        raise PermissionError("Nonempty custody namespace")
    volume = modal.Volume.from_name(RESOURCES[study][0], create_if_missing=False)
    volume.reload()
    root = Path("/cache") / VERSION
    specs = read(Path(__file__).with_name("models.json"))
    for name in (size, "code-" + size, ("reason-" if size == "3B" else "math-") + size):
        capture = read(root / "captures" / (name + ".json"))
        if (
            capture["screen"] != hashlib.sha256(canonical(report)).hexdigest()
            or capture["revision"] != specs[name]["revision"]
        ):
            raise ValueError("Unbound model")
        if name != size and (
            set(capture["mink"]) != TASKS
            or any(not -float("inf") < v <= 2 for v in capture["mink"].values())
        ):
            raise ValueError("Missing clean donor")
        for filename, digest in specs[name]["weights"].items():
            if sha(root / "sources" / name / filename) != digest:
                raise ValueError("Checkpoint changed")
    call = modal.current_function_call_id()
    if not call:
        raise RuntimeError("Expected a detached merge worker")
    work = root / "merges" / size / method / call
    work.mkdir(parents=True)
    receipt = merge(Path("/opt/study"), root, size, method, work)
    target = root / "candidates" / size / method
    files = {p.name: sha(p) for p in target.iterdir() if p.is_file()}
    if "config.json" not in files or not any(k.endswith(".safetensors") for k in files):
        raise ValueError("Missing full-model merge")
    result = {
        "upstream": asdict(receipt),
        "files": files,
        "call_id": modal.current_function_call_id(),
    }
    (work / "receipt.json").write_bytes(canonical(result))
    volume.commit()
    return result


def launch_merges(study: Path) -> None:
    report = read(study / "results" / "prompt_screen.json")
    screen_complete(report)
    if any(preflight(study.name).values()):
        raise PermissionError("Nonempty custody namespace")
    root = study.parents[2]
    app = modal.App("pareto-comparisons")
    volume = modal.Volume.from_name(RESOURCES[study.name][0], create_if_missing=False)
    im = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("mergekit==" + PINS["mergekit"])
        .env({"PYTHONPATH": "/opt/packages", "HF_HUB_OFFLINE": "1"})
    )
    for name, folder in {
        "behavioral_fingerprinting": root
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting",
        "behavioral_algebra": root
        / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra",
        "weight_decoding": root
        / "04_weight_decoding/weight-decoding/src/weight_decoding",
        "weight_editing": root
        / "04_weight_decoding/weight-decoding/src/weight_editing",
        "pilot": Path(__file__).parent,
    }.items():
        im = im.add_local_dir(
            folder, "/opt/packages/" + name, ignore=["**/__pycache__/**"]
        )
    im = im.add_local_dir(study / "mergekit", "/opt/study/mergekit")
    fn = app.function(
        image=im,
        cpu=4,
        memory=65536,
        gpu="L4",
        volumes={"/cache": volume},
        timeout=7200,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
        include_source=False,
    )(merge_worker)
    handles = root / ".local_agent_state" / study.name / VERSION
    for size in ("3B", "7B") if study.name == A else ("1.5B",):
        for method in sorted(MERGE_METHODS):
            handle = handles / ("merge_" + size + "_" + method + ".json")
            if handle.exists():
                raise FileExistsError("Resolve detached call before dispatch")
            result: dict[str, Any] = run_detached(
                app, fn, handle, study.name, size, method, report
            )
            print(json.dumps(result, sort_keys=True), flush=True)
