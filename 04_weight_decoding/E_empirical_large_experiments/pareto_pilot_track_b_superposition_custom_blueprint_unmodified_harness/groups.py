"""Group eligible upstream tasks per private checkpoint copy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal
import pilot
from pilot.batch import PINS, runtime
from pilot.batch_light import light_group
from pilot.custody import sha

from batch_lm import lm_group


def launch(
    study: Path, runner: str, arms: list[str], limit: int, data: dict[str, Any]
) -> None:
    import hashlib
    import os

    from pilot.custody import RESOURCES, VERSION, B, canonical, preflight

    from admission import OPEN_FLOORS, STOCK
    from collect import CODE, LIGHT, require_stock

    require_stock(data)
    shared = Path(pilot.__file__).resolve().parent
    for name in ("split.json", "light_ids.json"):
        if sha(study / name) != sha(shared / name):
            raise ValueError("Shared group selection differs")
    if not 1 <= limit <= 8 or any(preflight(B).values()) or runner not in PINS:
        raise PermissionError("Runner, custody or worker limit")
    group = LIGHT if runner == "lighteval" else set(OPEN_FLOORS) - CODE - LIGHT
    jobs = {}
    for arm in arms:
        if arm in STOCK or arm not in data["checkpoints"]:
            raise ValueError("Expected an edited checkpoint")
        tasks = sorted(
            t
            for t in group
            if data["eligibility"][arm][t] and t not in data["open"][arm]
        )
        if tasks:
            jobs[arm] = tasks
    if not jobs:
        return
    app = modal.App("muat-blueprint-" + runner)
    volume = modal.Volume.from_name(RESOURCES[B][0])
    fn = app.function(
        image=runtime(shared.parent, runner).add_local_file(
            study / "batch_lm.py", "/opt/packages/batch_lm.py"
        ),
        gpu="L40S" if runner == "lm_eval" else ["L40S", "L4"],
        cpu=4,
        memory=32768,
        timeout=7200,
        volumes={"/cache": volume},
        retries=0,
        single_use_containers=True,
        max_containers=limit,
        serialized=True,
        include_source=False,
    )(light_group if runner == "lighteval" else lm_group)
    state = study.parents[2] / ".local_agent_state" / B / VERSION / runner
    state.mkdir(parents=True, exist_ok=True)
    with app.run(detach=True):
        calls = {}
        for arm, tasks in jobs.items():
            name = (
                arm.replace("/", "-")
                + "-"
                + hashlib.sha256(canonical(tasks)).hexdigest()[:12]
                + ".json"
            )
            with (state / name).open("xb") as out:
                call = fn.spawn(B, arm, tasks, data["checkpoints"][arm])
                out.write(canonical({"fc_id": call.object_id, "tasks": tasks}))
                out.flush()
                os.fsync(out.fileno())
                calls[arm] = call
                print(arm, tasks, call.object_id, flush=True)
        failures = []
        for arm, call in calls.items():
            try:
                print(arm, call.get(), flush=True)
            except (
                RuntimeError,
                ValueError,
                KeyError,
                OSError,
                modal.exception.Error,
            ) as exc:
                failures.append(exc)
                print(arm, exc, flush=True)
        if failures:
            raise ExceptionGroup("Grouped scoring failed", failures)
