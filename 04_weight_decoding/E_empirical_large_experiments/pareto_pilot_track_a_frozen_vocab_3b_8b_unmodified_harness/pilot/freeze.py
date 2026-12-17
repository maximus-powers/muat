"""Bind complete open evidence only after a successful zero-claim screen."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .custody import canonical, key, preflight, sha
from .harness import PINS, stock_sanity
from .open_run import job_id, package
from .replay import check_measurements, read, screen_complete, source_hashes, verify


def freeze(study: Path) -> None:
    screen = study / "results" / "prompt_screen.json"
    report = read(screen)
    screen_complete(report)
    if any(preflight(study.name).values()):
        raise PermissionError("Confirmation already reserved")
    data = read(study / "results" / "open.json")
    if (
        data["screen"] != sha(screen)
        or data["key"] != key(study.name)
        or data["stage"] != 1
    ):
        raise ValueError("Wrong study or prompt screen")
    check_measurements(study, data, report)
    for size in ("1.5B", "3B", "7B"):
        stock_sanity(
            {k: v["score"] for k, v in data["open"][size].items()},
            data["stock_floors"][size],
        )
    root = study.parents[2]
    state = root / ".local_agent_state" / study.name / "modern_11suite_v1" / "open"
    for arm, rows in data["open"].items():
        for task, measurement in rows.items():
            folder = state / job_id(arm, task)
            receipt = read(folder / "receipt.json")
            upstream = receipt["upstream"]
            expected = package(task)
            if (
                expected in ("bigcodebench", "livecodebench", "evalplus")
                and sha(folder / "upstream.json") != upstream["artifact_sha256"]
            ):
                raise ValueError("Missing code evaluation artifact")
            if (
                receipt["arm"] != arm
                or receipt["task"] != task
                or upstream["upstream_package"] != expected
                or upstream["upstream_version"] != PINS[expected]
                or not re.fullmatch(
                    "fc-[A-Za-z0-9]+", read(folder / "call.json")["fc_id"]
                )
                or upstream["raw_output_sha256"] != measurement["raw_output_sha256"]
                or sha(folder / "upstream.log") != upstream["raw_output_sha256"]
            ):
                raise ValueError("Missing original upstream result")
    modules = {}
    for domain, dist in [
        ("02_behavioral_fingerprinting", "behavioral-fingerprinting"),
        ("03_behavioral_algebra", "behavioral-algebra"),
        ("04_weight_decoding", "weight-decoding"),
    ]:
        for path in (root / domain / dist / "src").rglob("*.py"):
            modules[str(path.relative_to(root))] = sha(path)
    manifest = canonical(data)
    binding = canonical(
        {
            "manifest": hashlib.sha256(manifest).hexdigest(),
            "files": source_hashes(study),
            "packages": modules,
        }
    )
    if any(preflight(study.name).values()):
        raise PermissionError("Custody changed")
    for filename, payload in (
        ("dev_freeze_manifest.json", manifest),
        ("scorer_binding.json", binding),
    ):
        with (study / filename).open("xb") as stream:
            stream.write(payload)
    verify(study)
