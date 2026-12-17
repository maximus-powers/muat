"""Detached confirmation after an independent human binds the scorer digest."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import modal

import bigcode_open
import live_open
from pilot.batch import runtime
from pilot.custody import RESOURCES, VERSION, A, canonical, key, preflight, sha
from pilot.dispatch import image
from pilot.replay import read, verify
from reserved_coordinator import APPROVALS, SCRATCH, STUDY, coordinate
from reserved_worker import measure


def sources(img: modal.Image, study: Path) -> modal.Image:
    for path in [*sorted(study.glob("reserved_*.py")), study / "spool.py"]:
        img = img.add_local_file(path, "/opt/packages/" + path.name)
    return img


def coordinator_image(study: Path) -> modal.Image:
    bound = read(study / "scorer_binding.json")
    img = (
        sources(image(study), study)
        .add_local_file(study / "bigcode_open.py", "/opt/packages/bigcode_open.py")
        .add_local_file(study / "evalplus_open.py", "/opt/packages/evalplus_open.py")
    )
    for name in [
        *bound["files"],
        "results/retention_screen.json",
        "scorer_binding.json",
        "dev_freeze_manifest.json",
    ]:
        img = img.add_local_file(study / name, str(STUDY / name))
    for name in bound["packages"]:
        img = img.add_local_file(study.parents[2] / name, str(STUDY.parents[2] / name))
    return img


def launch(study: Path, approval: str) -> str:
    from reserved_screen import verify_screen

    verify_screen(study)
    binding = sha(study / "scorer_binding.json")
    if (
        study.name != A
        or not re.fullmatch("[a-f0-9]{64}", approval)
        or modal.Dict.from_name(APPROVALS).get((key(A), binding)) != approval
        or any(preflight(A).values())
        or verify(study)
    ):
        raise PermissionError(
            "Missing independent human authorization or unsealed custody"
        )
    app = modal.App("track-a-reserved")
    volume = modal.Volume.from_name(RESOURCES[A][0])
    scratch = modal.Volume.from_name(SCRATCH, create_if_missing=True)
    workers: dict[str, Any] = {}
    for group, img in {
        "language": runtime(study, "lm_eval"),
        "math": runtime(study, "lighteval"),
        "code": bigcode_open.image().add_local_file(
            study / "evalplus_open.py", "/opt/packages/evalplus_open.py"
        ),
        "live": live_open.runtime(study, None),
        "guard": image(study),
    }.items():
        restricted = group in ("code", "live")
        workers[group] = app.function(
            name="reserved_" + group,
            image=sources(img, study),
            volumes={"/cache": volume.read_only(), "/spool": scratch},
            gpu="L40S",
            cpu=8,
            memory=65536,
            max_containers=2,
            block_network=restricted,
            restrict_modal_access=restricted,
            single_use_containers=True,
            retries=0,
            serialized=True,
            include_source=False,
            timeout=21600,
        )(measure)
    coordinator = app.function(
        image=coordinator_image(study),
        volumes={"/cache": volume},
        cpu=4,
        memory=32768,
        max_containers=1,
        single_use_containers=True,
        retries=0,
        serialized=True,
        include_source=False,
        timeout=86400,
    )(coordinate)
    state = study.parents[2] / ".local_agent_state" / A / VERSION
    state.mkdir(parents=True, exist_ok=True)
    with app.run(detach=True):
        call = coordinator.spawn(binding, approval, workers)
        with (state / (call.object_id + ".json")).open("xb") as stream:
            stream.write(canonical({"call_id": call.object_id, "binding": binding}))
            stream.flush()
            os.fsync(stream.fileno())
        print(call.object_id, flush=True)
        result: str = call.get()
        return result
