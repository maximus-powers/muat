"""Resume only missing development work, with an fsynced handle for every call."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import modal

from .custody import (
    RESOURCES,
    VERSION,
    A,
    B,
    canonical,
    entries,
    preflight,
    sha,
    verify_checkpoint,
)
from .dispatch import image
from .policy import FRONTIER, MUAT, SIZES, gap_table
from .replay import read, screen_complete


def verify_shared(name: str, report: dict[str, Any]) -> dict[str, Any]:
    screen_complete(report)
    if name not in FRONTIER or any(preflight(A).values()):
        raise PermissionError("Wrong donor or custody")
    modal.Volume.from_name(RESOURCES[B][0]).reload()
    root = Path("/giants") / VERSION
    path = root / "captures" / (name + ".json")
    pin = read(Path(__file__).with_name("frontier_hashes.json"))[name]
    if sha(path) != pin:
        raise ValueError("Frontier receipt changed")
    record = read(path)
    spec = read(Path(__file__).with_name("models.json"))[name]
    if (
        record["revision"] != spec["revision"]
        or record["screen"] != hashlib.sha256(canonical(report)).hexdigest()
        or record["mink"] != gap_table()[name]
        or len(record["likelihood"]) != 320
        or {k: v for k, v in record["files"].items() if k.endswith(".safetensors")}
        != spec["weights"]
    ):
        raise ValueError("Wrong donor")
    verify_checkpoint(root / "sources" / name, record["files"])
    return {
        "sha256": pin,
        "files": record["files"],
        "revision": record["revision"],
        "source_call": record["call_id"],
        "verification_call": modal.current_function_call_id(),
    }


def dispatch(
    study: Path, app: modal.App, fn: Any, jobs: dict[str, tuple[Any, ...]]
) -> dict[str, Any]:
    if study.name != A or any(preflight(A).values()):
        raise PermissionError("Expected empty Track A custody")
    state = study.parents[2] / ".local_agent_state" / study.name / VERSION / "jobs"
    state.mkdir(parents=True, exist_ok=True)
    calls = {}
    with app.run(detach=True):
        for label, args in jobs.items():
            handle = state / (label + ".json")
            if handle.exists():
                call = modal.FunctionCall.from_id(read(handle)["fc_id"])
            else:
                with handle.open("xb") as out:
                    call = fn.spawn(*args)
                    out.write(canonical({"fc_id": call.object_id}))
                    out.flush()
                    os.fsync(out.fileno())
            calls[label] = call
            print(label, read(handle)["fc_id"], flush=True)
        result = {}
        for label, call in calls.items():
            result[label] = call.get()
            print(label, "verified", flush=True)
    return result


def check_sources(study: Path) -> None:
    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    app = modal.App("track-a-shared-source-check")
    fn = app.function(
        image=image(study),
        cpu=4,
        memory=8192,
        volumes={"/giants": modal.Volume.from_name(RESOURCES[B][0]).read_only()},
        max_containers=3,
        timeout=7200,
        include_source=False,
        serialized=True,
    )(verify_shared)
    verified = dispatch(study, app, fn, {name: (name, report) for name in FRONTIER})
    (study / "results/frontier_sources.json").write_bytes(canonical(verified))


def compile_missing(study: Path, limit: int = 2) -> None:
    from .development import compile_worker

    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    if not 1 <= limit <= 8:
        raise ValueError("Invalid fan-out")
    pins = read(study / "pilot/frontier_hashes.json")
    if {
        k: v["sha256"] for k, v in read(study / "results/frontier_sources.json").items()
    } != pins:
        raise ValueError("Shared inventory drift")
    app = modal.App("track-a-compiled")
    volume = modal.Volume.from_name(RESOURCES[A][0])
    fn = app.function(
        image=image(study),
        cpu=4,
        memory=65536,
        gpu="L40S",
        volumes={
            "/cache": volume,
            "/giants": modal.Volume.from_name(RESOURCES[B][0]).read_only(),
        },
        retries=0,
        max_containers=limit,
        single_use_containers=True,
        timeout=7200,
        serialized=True,
        include_source=False,
    )(compile_worker)
    existing = {Path(p.path).stem for p in entries(volume, VERSION + "/builds")}
    jobs = {
        size + "-" + arm: (size, arm, report)
        for arm in (
            "compiled",
            "r1_only",
            *(m for m in MUAT if m not in ("compiled", "r1_only")),
        )
        for size in SIZES
        if size + "-" + arm not in existing
    }
    dispatch(study, app, fn, jobs)


def calibrate_merge(
    size: str, method: str, report: dict[str, Any], producer: str
) -> str:
    import time
    from dataclasses import asdict

    import torch
    from behavioral_algebra.pareto import NaturalStopMetrics

    from .capture import admitted, calibration
    from .development import MODELS, load
    from .policy import MERGES, inputs, matrix

    screen_complete(report)
    if any(preflight(A).values()) or size not in SIZES or method not in MERGES:
        raise PermissionError("Invalid merge or custody")
    vol = modal.Volume.from_name(RESOURCES[A][0])
    vol.reload()
    root = Path("/cache") / VERSION
    out = root / "builds" / f"{size}-{method}.json"
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    torch.manual_seed(41017)
    base = read(root / "captures" / (size + ".json"))
    fingerprint = hashlib.sha256(canonical(report)).hexdigest()
    if (
        base["screen"] != fingerprint
        or base["revision"] != read(MODELS)[size]["revision"]
    ):
        raise ValueError("Unexpected stock")
    path = root / "merges" / size / method / producer / "receipt.json"
    receipt = read(path)
    if (
        receipt["call_id"] != producer
        or receipt["eligibility"] != matrix()[size + "/" + method]
        or receipt["roster"] != inputs(size, method)
    ):
        raise ValueError("Unexpected merge")
    dest = root / "candidates" / size / method
    verify_checkpoint(dest, receipt["files"])
    model, tok = load(dest)
    if (
        hashlib.sha256(tok.chat_template.encode()).hexdigest()
        != read(MODELS.with_name("tokenizers.json"))[size]["chat_sha256"]
    ):
        raise ValueError("Chat template changed")
    ppl, metrics = calibration(model, tok)
    passed = admitted(
        (base["ppl"], NaturalStopMetrics(**base["rollouts"])), (ppl, metrics)
    )
    data = dict(
        receipt,
        call_id=modal.current_function_call_id(),
        merge_call_id=producer,
        merge_sha256=sha(path),
        screen=fingerprint,
        revision=base["revision"],
        guard_pass=passed,
        parameters=sum(p.numel() for p in model.parameters()),
        rollouts=asdict(metrics),
        ppl=ppl,
        gpu_seconds=time.monotonic() - start,
    )
    with out.open("xb") as f:
        f.write(canonical(data))
    vol.commit()
    return sha(out)


def calibrate_missing(study: Path, limit: int = 2) -> None:
    from .policy import MERGES

    if not 1 <= limit <= 8:
        raise ValueError("Invalid fan-out")
    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    vol = modal.Volume.from_name(RESOURCES[A][0])
    paths = [
        Path(e.path)
        for e in entries(vol, VERSION + "/merges", recursive=True)
        if e.path.endswith("/receipt.json")
    ]
    existing = {Path(p.path).stem for p in entries(vol, VERSION + "/builds")}
    jobs = {}
    for method in MERGES:
        for size in SIZES:
            name = size + "-" + method
            if name in existing:
                continue
            matching = [p for p in paths if p.parts[-4:-2] == (size, method)]
            if not matching:
                continue
            (path,) = matching
            jobs["calibrate-" + name] = (size, method, report, path.parent.name)
    if jobs:
        app = modal.App("track-a-merge-calibration")
        fn = app.function(
            image=image(study),
            cpu=4,
            memory=65536,
            gpu="L40S",
            volumes={"/cache": vol},
            max_containers=limit,
            single_use_containers=True,
            retries=0,
            timeout=7200,
            serialized=True,
            include_source=False,
        )(calibrate_merge)
        dispatch(study, app, fn, jobs)
