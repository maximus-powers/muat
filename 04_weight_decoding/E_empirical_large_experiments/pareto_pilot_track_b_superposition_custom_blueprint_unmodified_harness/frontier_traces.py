"""Recover only the missing frontier trajectories from pinned volume shards."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import modal
from pilot.custody import RESOURCES, VERSION, B, canonical, preflight, sha
from pilot.replay import read, screen_complete

STUDY = Path(__file__).resolve().parent
FRONTIER = ("r1-32B", "32B", "72B")


def capture(name: str, report: dict[str, Any], prior: dict[str, Any]) -> str:
    import hashlib

    import torch
    from pilot.capture import batch
    from pilot.frontier import LIMIT, streamed
    from pilot.panel import SOURCES, trajectory
    from transformers import AutoConfig, AutoTokenizer

    screen_complete(report)
    if (
        name not in FRONTIER
        or prior != read(SOURCES.with_name("quarantine.json"))[name]
        or any(preflight(B).values())
    ):
        raise PermissionError("Unbound frontier or custody")
    volume = modal.Volume.from_name(RESOURCES[B][0])
    volume.reload()
    root = Path("/cache") / VERSION
    dest = root / "captures" / (name + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    spec = read(SOURCES.with_name("models.json"))[name]
    folder = root / "sources" / name
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    identity = read(SOURCES.with_name("tokenizers.json"))[name]
    if (
        sha(folder / "tokenizer.json") != identity["tokenizer_sha256"]
        or hashlib.sha256(tok.chat_template.encode()).hexdigest()
        != identity["chat_sha256"]
    ):
        raise ValueError("Changed tokenizer")
    ids, mask = batch(tok, [trajectory(i) for i in range(320)])
    torch.cuda.reset_peak_memory_stats()
    values = streamed(folder, spec["weights"], cfg, ids, mask)
    peak = torch.cuda.memory_stats()["active_bytes.all.peak"]
    if peak >= LIMIT or values.shape != (320,) or not values.isfinite().all():
        raise ValueError("Invalid frontier trace")
    record = {
        "revision": spec["revision"],
        "screen": hashlib.sha256(canonical(report)).hexdigest(),
        "call_id": modal.current_function_call_id(),
        "mink": prior["mink"],
        "mink_call_id": prior["call_id"],
        "likelihood": values.tolist(),
        "peak_bytes": peak,
        "gpu_seconds": time.monotonic() - start,
        "files": {
            p.name: spec["weights"][p.name] if p.name in spec["weights"] else sha(p)
            for p in folder.iterdir()
        },
    }
    if any(preflight(B).values()):
        raise PermissionError("Custody changed")
    with dest.open("xb") as out:
        out.write(canonical(record))
    volume.commit()
    return sha(dest)


def launch() -> None:
    from pilot.dispatch import image

    report = read(STUDY / "results/prompt_screen.json")
    screen_complete(report)
    prior = read(STUDY / "results/development_runs.json")["runs"]
    if any(preflight(B).values()):
        raise PermissionError("Custody changed")
    app = modal.App("muat-blueprint-frontier-traces")
    vol = modal.Volume.from_name(RESOURCES[B][0])
    fn = app.function(
        image=image(STUDY),
        gpu="L4",
        cpu=4,
        memory=65536,
        volumes={"/cache": vol},
        serialized=True,
        include_source=False,
        retries=0,
        max_containers=3,
        timeout=14400,
        single_use_containers=True,
    )(capture)
    state = STUDY.parents[2] / ".local_agent_state" / B / VERSION
    state.mkdir(parents=True, exist_ok=True)
    existing = {Path(e.path).stem for e in vol.listdir(VERSION + "/captures")}
    with app.run(detach=True):
        calls = {}
        for name in FRONTIER:
            if name in existing:
                continue
            with (state / (name + ".json")).open("xb") as out:
                call = fn.spawn(name, report, prior[name])
                out.write(canonical({"fc_id": call.object_id}))
                out.flush()
                os.fsync(out.fileno())
                calls[name] = call
                print(name, call.object_id, flush=True)
        for name, call in calls.items():
            print(name, call.get(), flush=True)


if __name__ == "__main__":
    launch()
