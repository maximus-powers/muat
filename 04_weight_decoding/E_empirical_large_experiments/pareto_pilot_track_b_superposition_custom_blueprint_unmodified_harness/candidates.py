"""Build only new blueprint variants and measure missing merge calibration."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal
from pilot.custody import (
    RESOURCES,
    VERSION,
    B,
    canonical,
    preflight,
    sha,
    verify_checkpoint,
)
from pilot.replay import read, screen_complete

from admission import DONORS, MERGES, eligibility, retention


def prepare(arm: str, report: dict[str, Any], runs: dict[str, Any]) -> str:
    import torch
    from pilot.capture import calibration
    from pilot.compiler import export, fit, target
    from pilot.development import MODELS, load

    from blueprint import grow

    screen_complete(report)
    if any(preflight(B).values()):
        raise PermissionError("Custody changed")
    volume = modal.Volume.from_name(RESOURCES[B][0])
    volume.reload()
    root = Path("/cache") / VERSION
    start = time.monotonic()
    torch.manual_seed(41017)
    out = root / "builds" / (arm.replace("/", "-") + ".json")
    if out.exists() or arm == "1.5B/same_size_champion" or not arm.startswith("1.5B/"):
        raise FileExistsError(out)
    fingerprint = hashlib.sha256(canonical(report)).hexdigest()
    specs = read(MODELS)
    base = read(root / "captures/1.5B.json")
    if (
        base["screen"] != fingerprint
        or base["revision"] != specs["1.5B"]["revision"]
        or base["call_id"] != runs["1.5B"]["call_id"]
    ):
        raise ValueError("Stock mismatch")
    method = arm.split("/")[1]
    dest = root / "candidates" / arm
    info: dict[str, Any] = {
        "roster": list(DONORS[arm]),
        "screen": fingerprint,
        "eligible": eligibility(runs)[arm],
        "call_id": modal.current_function_call_id(),
    }
    if method in MERGES:
        merge = runs["1.5B-" + method]
        receipt = read(root / "merges" / arm / merge["call_id"] / "receipt.json")
        if receipt["files"] != merge["files"] or receipt["call_id"] != merge["call_id"]:
            raise ValueError("Merge receipt mismatch")
        verify_checkpoint(dest, merge["files"])
        model, tok = load(dest)
        info.update(
            files=merge["files"],
            parameters=sum(p.numel() for p in model.parameters()),
            merge_call_id=merge["call_id"],
        )
    else:
        traces = []
        for name in DONORS[arm]:
            path = root / "captures" / (name + ".json")
            source = read(path)
            if (
                source["screen"] != fingerprint
                or source["revision"] != specs[name]["revision"]
                or source["mink"] != runs[name]["mink"]
                or source.get("mink_call_id", source["call_id"])
                != runs[name]["call_id"]
            ):
                raise ValueError("Donor drift")
            traces.append(torch.tensor(source["likelihood"]))
            info.setdefault("captures", {})[name] = sha(path)
        data = torch.stack(traces)
        if data.shape != (len(DONORS[arm]), 320) or not data.isfinite().all():
            raise ValueError("Invalid response panel")
        if method == "r1_only":
            wanted = data[0, :256]
        elif method == "compiled":
            wanted = target(data[:-2], data[-2], data[-1], method)
        elif method == "global_convex":
            wanted = data[:, :256].mean(0)
        elif method == "champion":
            best = int(data[:, 256:].mean(1).argmax())
            info["champion"] = DONORS[arm][best]
            wanted = data[best, :256]
        else:
            raise ValueError("Unknown blueprint")
        src = root / "sources/1.5B"
        verify_checkpoint(src, base["files"])
        model, tok = load(src)
        model, info["loads"] = grow(model, tok)
        info["active_intermediate_sizes"] = model.config.active_intermediate_sizes
        model = fit(model, tok, wanted, blueprint=True)
        info["parameters"] = export(model, tok, dest)
        info["files"] = {p.name: sha(p) for p in dest.iterdir()}
    info["chat_sha256"] = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    if (
        info["chat_sha256"]
        != read(MODELS.with_name("tokenizers.json"))["1.5B"]["chat_sha256"]
    ):
        raise ValueError("Chat template changed")
    ppl, metrics = calibration(model, tok)
    info.update(ppl=ppl, rollouts=asdict(metrics), gpu_seconds=time.monotonic() - start)
    info["calibration_retention_passed"] = retention(base, info)
    if any(preflight(B).values()):
        raise PermissionError("Custody changed")
    with out.open("xb") as stream:
        stream.write(canonical(info))
    volume.commit()
    return sha(out)


def launch(study: Path, arms: list[str], limit: int) -> None:
    from pilot.dispatch import image

    if not 1 <= limit <= 5 or any(preflight(B).values()):
        raise PermissionError("Invalid concurrency or custody")
    report = read(study / "results/prompt_screen.json")
    runs = read(study / "results/development_runs.json")["runs"]
    volume = modal.Volume.from_name(RESOURCES[B][0])
    im = image(study)
    for module in ("blueprint.py", "candidates.py", "admission.py"):
        im = im.add_local_file(study / module, "/opt/packages/" + module)
    app = modal.App("muat-blueprint-calibration")
    fn = app.function(
        image=im,
        gpu="L4",
        cpu=4,
        memory=65536,
        volumes={"/cache": volume},
        timeout=10800,
        retries=0,
        max_containers=limit,
        single_use_containers=True,
        serialized=True,
        include_source=False,
    )(prepare)
    state = study.parents[2] / ".local_agent_state" / B / VERSION / "builds"
    state.mkdir(parents=True, exist_ok=True)
    existing = {Path(e.path).stem for e in volume.listdir(VERSION + "/builds")}
    with app.run(detach=True):
        calls = {}
        for arm in arms:
            stem = arm.replace("/", "-")
            if stem in existing:
                continue
            with (state / (stem + ".json")).open("xb") as out:
                call = fn.spawn(arm, report, runs)
                out.write(canonical({"fc_id": call.object_id}))
                out.flush()
                os.fsync(out.fileno())
                calls[arm] = call
                print(arm, call.object_id, flush=True)
        for arm, call in calls.items():
            print(arm, call.get(), flush=True)
