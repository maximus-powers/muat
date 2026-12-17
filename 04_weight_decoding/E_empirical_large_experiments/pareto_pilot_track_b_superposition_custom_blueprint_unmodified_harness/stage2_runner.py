"""Detached confirmation with separate images for the pinned upstream packages."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import modal
from pilot.custody import RESOURCES, VERSION, B, sha
from pilot.replay import read

STUDY = Path("/opt/frozen/04_weight_decoding/E_empirical_large_experiments") / B
ROOT = Path("/cache") / VERSION


def evaluate(
    arm: str, group: str, inputs: dict[str, Any], record: dict[str, str]
) -> str:
    sys.path.insert(0, str(STUDY))
    from worker import run

    return run(STUDY, arm, group, inputs, record)


def coordinate(
    token: str, workers: dict[str, Any], volume: modal.Volume, scratch: modal.Volume
) -> str:
    sys.path.insert(0, str(STUDY))
    import spool
    from confirmation import publish, score_reserved
    from evidence import Record, verify
    from execution import APPROVALS, PANEL, STATE, check_active, claim_once
    from reserved import GROUPS, Plan, prepare, reconstruct_task

    call = modal.current_function_call_id()
    owner = modal.current_input_id()
    if not call or not owner or verify(STUDY):
        raise PermissionError("Expected a detached, sealed run")
    claims = modal.Dict.from_name(RESOURCES[B][1])
    approvals = modal.Dict.from_name(APPROVALS)
    data = read(STUDY / "dev_freeze_manifest.json")
    claim, auth = claim_once(
        STUDY,
        ROOT,
        volume,
        claims,
        approvals,
        token,
        call,
        owner,
        data["checkpoints"]["1.5B"],
    )
    inputs: Record = {}

    def upstream(
        arm: str, path: Path, selection: Plan, record: dict[str, str]
    ) -> tuple[Record, Record]:
        if not inputs:
            inputs.update(prepare(STUDY, data["split"]))
        check_active(ROOT / STATE, volume, claims, approvals, claim, record)
        jobs = {}
        for group, fn in workers.items():
            tasks = GROUPS.get(group, set()) & selection.keys()
            if tasks or group == "retention":
                jobs[group] = fn.spawn(
                    arm, group, {t: inputs[t] for t in tasks if t in inputs}, record
                )
        rows: Record = {}
        traces: Record = {}
        for group, job in jobs.items():
            payload = spool.retrieve(scratch, job.object_id, job.get())
            dest = ROOT / PANEL / "confirmation_evidence" / call / arm / job.object_id
            dest.mkdir(parents=True, exist_ok=False)
            for name, blob in payload.items():
                file = Path(name)
                if (
                    file.is_absolute()
                    or ".." in file.parts
                    or (group == "retention" and name != "retention.json")
                    or (
                        group != "retention"
                        and (
                            len(file.parts) != 2
                            or file.parts[0] not in GROUPS[group] & selection.keys()
                        )
                    )
                ):
                    raise ValueError("Unexpected worker artifact")
                target = dest / file
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(blob)
            if group == "retention":
                traces = read(dest / "retention.json")
                traces["call_id"] = job.object_id
            else:
                for task in sorted(GROUPS[group] & selection.keys()):
                    rows[task] = reconstruct_task(
                        dest / task, data, arm, task, inputs, job.object_id
                    )
        volume.commit()
        return rows, traces

    result = score_reserved(
        STUDY,
        ROOT,
        volume,
        claims,
        approvals,
        claim,
        auth,
        upstream,
        token=token,
        call=call,
        owner=owner,
    )
    return publish(ROOT / STATE, volume, claims, approvals, claim, result)


def mounted(image: modal.Image, study: Path) -> modal.Image:
    import pilot

    image = image.add_local_file(
        Path(pilot.__file__).parents[1] / "reserved_panel.py",
        "/opt/packages/reserved_panel.py",
    )
    return image.add_local_dir(
        study, str(STUDY), ignore=["**/__pycache__/**", "**/.*", "**/.*/**"]
    ).add_local_file(study / "stage2_runner.py", "/opt/packages/stage2_runner.py")


def launch(study: Path, token: str) -> str:
    from uuid import uuid4

    import pilot
    from pilot.batch import runtime
    from pilot.dispatch import image

    import bigcode_open
    import live_open
    from evidence import verify
    from execution import APPROVALS, KEY, authorization, preflight

    approval = authorization(token)

    index = (
        KEY,
        sha(study / "dev_freeze_manifest.json"),
        sha(study / "scorer_binding.json"),
    )
    if (
        verify(study)
        or any(preflight().values())
        or modal.Dict.from_name(APPROVALS).get(index) != approval
    ):
        raise PermissionError("Sealed study and independent approval required")
    shared = Path(pilot.__file__).parent.parent
    base = image(study)
    images = {
        "lm_eval": runtime(shared, "lm_eval"),
        "lighteval": runtime(shared, "lighteval"),
        "code": bigcode_open.image(),
        "retention": base,
    }
    if any(
        row["reserved"] for row in read(study / "split.json")["livecodebench"].values()
    ):
        images["livecodebench"] = live_open.runtime(study, None).add_local_file(
            study / "spool.py", "/opt/packages/spool.py"
        )
    app = modal.App("muat-blueprint-confirmation")
    volume = modal.Volume.from_name(RESOURCES[B][0])
    # A run-specific Volume survives the launching client. Workers have no
    # writable mount of the study, and return only the digest of their archive.
    scratch = modal.Volume.from_name(
        "muat-confirmation-transfer-" + uuid4().hex, create_if_missing=True
    )
    workers = {}
    for group, im in images.items():
        isolated = group in ("code", "livecodebench")
        workers[group] = app.function(
            name="reserved_" + group,
            image=mounted(im, study),
            gpu="L40S",
            volumes={"/cache": volume.read_only(), "/spool": scratch},
            block_network=isolated,
            restrict_modal_access=isolated,
            timeout=21600,
            retries=0,
            single_use_containers=True,
            cpu=8,
            memory=49152,
            serialized=True,
            include_source=False,
        )(evaluate)
    for domain in (
        "02_behavioral_fingerprinting",
        "03_behavioral_algebra",
        "04_weight_decoding",
    ):
        for src in (study.parents[2] / domain).glob("*/src"):
            base = base.add_local_dir(
                src,
                str(STUDY.parents[2] / src.relative_to(study.parents[2])),
                ignore=["**/__pycache__/**"],
            )
    fn = app.function(
        image=mounted(base, study),
        volumes={"/cache": volume},
        timeout=86400,
        retries=0,
        cpu=4,
        memory=16384,
        serialized=True,
        include_source=False,
    )(coordinate)
    with app.run(detach=True):
        handle = fn.spawn(token, workers, volume, scratch)
        print(handle.object_id, flush=True)
        return str(handle.get())


def export(study: Path) -> None:
    """Copy the independent anchor and the four exact files, then replay."""
    import hashlib
    import json

    from evidence import digest, verify
    from execution import COMMITMENT, EXECUTION, EXPORT, KEY, STATE

    volume = modal.Volume.from_name(RESOURCES[B][0])
    claims = modal.Dict.from_name(RESOURCES[B][1])
    files = {
        name: b"".join(volume.read_file(f"{VERSION}/{STATE}/{name}")) for name in EXPORT
    }
    anchor = claims.get(COMMITMENT)
    if (
        digest({k: hashlib.sha256(v).hexdigest() for k, v in files.items()}) != anchor
        or claims.get(KEY) != json.loads(files["claim.json"])
        or claims.get(EXECUTION) != json.loads(files["execution.json"])
    ):
        raise PermissionError("External commitment mismatch")
    folder = study / "results/stage2"
    folder.mkdir()
    for name, blob in files.items():
        with (folder / name).open("xb") as out:
            out.write(blob)
    with (study / "heldout_commitment.sha256").open("x") as out:
        out.write(anchor + "\n")
    if not verify(study):
        raise ValueError("Missing confirmation")
