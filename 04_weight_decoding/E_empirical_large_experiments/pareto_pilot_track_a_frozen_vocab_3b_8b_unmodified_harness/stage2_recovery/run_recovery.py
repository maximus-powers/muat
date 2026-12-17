"""Inspect sealed custody or assemble already authenticated workers on CPU once."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from hashlib import sha256
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pilot.custody import RESOURCES, A, sha
from pilot.replay import package_hashes, read
from reserved_coordinator import MOUNT, SCRATCH
from reserved_coordinator import STUDY as REMOTE_STUDY
from reserved_data import STATE
from stage2_recovery.commit import export, finalize
from stage2_recovery.custody import (
    Registry,
    Store,
    inspect_custody,
    preflight,
    remote_state,
)
from stage2_recovery.records import (
    BINDING,
    HERE,
    RECOVERY_KEY,
    SCOPE,
    SPENT_APPROVALS,
    STUDY,
    SUMS,
    V1_APPROVAL,
    Plan,
    Record,
)

SPOOL = Path("/spool")
VOLUMES = Path("/__modal/volumes")


def approval_digest(token: str) -> str:
    from reserved_launch import authorization

    suffix = ":" + SCOPE
    directive = token.removesuffix(suffix)
    value = authorization(directive)
    if directive != token:
        # Only the standing directive can be scoped after its bare use.
        if value in SPENT_APPROVALS and value != V1_APPROVAL:
            raise PermissionError("Approval is spent")
        value = sha256(token.encode("ascii")).hexdigest()
    if value in SPENT_APPROVALS:
        raise PermissionError("Approval is spent")
    return value


def mount_root(mount: Path, volume: modal.Volume) -> Path:
    """Accept only a direct Modal link to the named Volume or a real mount."""
    try:
        root = mount.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("Missing or invalid Volume mount") from exc
    if mount.is_symlink():
        expected = VOLUMES / volume.hydrate().object_id
        if mount.readlink() != expected or root != expected:
            raise ValueError("Unexpected Volume target")
    elif root != mount or not root.is_mount():
        raise ValueError("Expected a Volume mount")
    if not root.is_dir():
        raise ValueError("Volume mount is not a directory")
    return root


def mounted_sources(volume: modal.Volume) -> tuple[Store, Store]:
    cache = mount_root(MOUNT, volume)
    spool = mount_root(SPOOL, modal.Volume.from_name(SCRATCH))
    return Store(cache / STATE.relative_to(MOUNT)), Store(spool)


def preflight_job(pin: str) -> Record:
    plan = Plan.load(REMOTE_STUDY, pin)
    state, spool = mounted_sources(modal.Volume.from_name(RESOURCES[A][0]))
    status = inspect_custody(plan, Registry.live(), state, spool)
    status["call_id"] = modal.current_function_call_id()
    return status


def cpu_job(pin: str, approval: str) -> str:
    plan = Plan.load(REMOTE_STUDY, pin)
    volume = modal.Volume.from_name(RESOURCES[A][0])
    state, spool = mounted_sources(volume)
    return finalize(plan, Registry.live(), volume, state.root, spool, approval)


def cpu_image(study: Path, *, synthetic: bool = False) -> modal.Image:
    image = modal.Image.debian_slim(python_version="3.12").env(
        {"PYTHONPATH": str(REMOTE_STUDY), "PYTHONDONTWRITEBYTECODE": "1"}
    )
    if synthetic:
        image = image.pip_install("pytest")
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


def mounted_preflight(plan: Plan) -> Record:
    app = modal.App("track-a-cpu-preflight")
    job = app.function(
        image=cpu_image(plan.study),
        volumes={
            str(MOUNT): modal.Volume.from_name(RESOURCES[A][0]).read_only(),
            str(SPOOL): modal.Volume.from_name(SCRATCH).read_only(),
        },
        gpu=None,
        retries=0,
        serialized=True,
        include_source=False,
        timeout=900,
    )(preflight_job)
    with app.run():
        return job.remote(plan.pin)


def launch(plan: Plan, approval: str) -> str:
    registry = Registry.live()
    registry.authorize(plan.pin, approval)
    preflight(plan, registry)
    app = modal.App("track-a-cpu-assembly")
    job = app.function(
        image=cpu_image(plan.study),
        volumes={
            str(MOUNT): modal.Volume.from_name(RESOURCES[A][0]),
            str(SPOOL): modal.Volume.from_name(SCRATCH).read_only(),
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
        status = mounted_preflight(plan)
        print(json.dumps(dict(status, recovery_key=RECOVERY_KEY), sort_keys=True))
        return
    approval = approval_digest(getpass.getpass("Recovery approval: "))
    if args.action == "finalize":
        print(launch(plan, approval))
    else:
        print(export(plan, Registry.live(), remote_state(), approval))


if __name__ == "__main__":
    main()
