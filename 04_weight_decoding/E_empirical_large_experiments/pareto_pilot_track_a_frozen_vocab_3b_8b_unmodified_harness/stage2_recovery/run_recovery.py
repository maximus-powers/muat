"""Inspect sealed custody or assemble already authenticated workers on CPU once."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pilot.custody import RESOURCES, A, sha
from pilot.replay import package_hashes, read
from reserved_coordinator import SCRATCH
from reserved_coordinator import STUDY as REMOTE_STUDY
from reserved_data import STATE
from stage2_recovery.commit import export, finalize
from stage2_recovery.custody import (
    Registry,
    Store,
    preflight,
    remote_state,
)
from stage2_recovery.records import (
    BINDING,
    HERE,
    ORIGINAL,
    RECOVERY_KEY,
    STUDY,
    SUMS,
    Plan,
)


def approval_digest(token: str) -> str:
    from reserved_launch import authorization

    value = authorization(token)
    if value == ORIGINAL:
        raise PermissionError("Original approval is spent")
    return value


def cpu_job(pin: str, approval: str) -> str:
    plan = Plan.load(REMOTE_STUDY, pin)
    volume = modal.Volume.from_name(RESOURCES[A][0])
    return finalize(
        plan, Registry.live(), volume, STATE, Store(Path("/spool")), approval
    )


def cpu_image(study: Path) -> modal.Image:
    image = modal.Image.debian_slim(python_version="3.12").env(
        {"PYTHONPATH": str(REMOTE_STUDY), "PYTHONDONTWRITEBYTECODE": "1"}
    )
    frozen = read(study / "scorer_binding.json")["files"]
    recovery = read(study / "stage2_recovery" / BINDING)["files"]
    sources = [
        *frozen,
        "scorer_binding.json",
        "dev_freeze_manifest.json",
        *("stage2_recovery/" + name for name in (*recovery, BINDING, SUMS)),
    ]
    for name in sources:
        image = image.add_local_file(study / name, str(REMOTE_STUDY / name))
    for name in package_hashes(study.parents[2]):
        image = image.add_local_file(
            study.parents[2] / name, str(REMOTE_STUDY.parents[2] / name)
        )
    return image


def launch(plan: Plan, approval: str) -> str:
    registry = Registry.live()
    registry.authorize(plan.pin, approval)
    preflight(plan, registry)
    app = modal.App("track-a-cpu-assembly")
    job = app.function(
        image=cpu_image(plan.study),
        volumes={
            "/cache": modal.Volume.from_name(RESOURCES[A][0]),
            "/spool": modal.Volume.from_name(SCRATCH).read_only(),
        },
        gpu=None,
        cpu=2,
        memory=4096,
        retries=0,
        nonpreemptible=True,
        single_use_containers=True,
        max_containers=1,
        serialized=True,
        include_source=False,
        timeout=3600,
    )(cpu_job)
    with app.run(detach=True):
        return job.remote(plan.pin, approval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("preflight", "finalize", "export"))
    parser.add_argument(
        "--binding", help="Independently reviewed recovery binding SHA-256"
    )
    args = parser.parse_args()
    if args.action != "preflight" and not args.binding:
        parser.error("Supply --binding for an approved recovery")
    plan = Plan.load(STUDY, args.binding or sha(HERE / BINDING))
    if args.action == "preflight":
        status = preflight(plan, Registry.live())
        print(json.dumps(dict(status, recovery_key=RECOVERY_KEY), sort_keys=True))
        return
    approval = approval_digest(getpass.getpass("Recovery approval: "))
    if args.action == "finalize":
        print(launch(plan, approval))
    else:
        print(export(plan, Registry.live(), remote_state(), approval))


if __name__ == "__main__":
    main()
