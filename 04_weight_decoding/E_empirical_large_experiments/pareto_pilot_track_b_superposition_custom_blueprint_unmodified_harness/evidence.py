"""Study-specific checks shared by development freeze and standard-library replay."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pilot.custody import B, canonical, key, sha
from pilot.paired import paired
from pilot.replay import package_hashes, read, screen_complete

from admission import (
    DONORS,
    FRONTIER,
    GAP_THRESHOLD,
    LOCAL,
    OPEN_FLOORS,
    REUSE,
    STOCK,
    eligibility,
    margin_floor,
    retention,
    stock_sanity,
)

Record = dict[str, Any]
# All 102 Python sources, independently hashed at 89232a7d.
PACKAGE_DIGEST = "dbd0d7d8d32f44f24ffcc424b152efa11fe9f73f19580ee20b52192b0c8b2675"
CHAT_DIGEST = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
VERSIONS = {
    "aime24": "0.13.0",
    "aime25": "0.13.0",
    "math_500": "0.13.0",
    "humaneval": "0.3.1",
    "mbpp": "0.3.1",
    "livecodebench": "0.1.0",
    "bigcodebench": "0.2.5",
}


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def source_hashes(study: Path) -> dict[str, str]:
    import pilot

    shared = Path(pilot.__file__).parent
    files = {
        str(p.relative_to(study)): p
        for pattern in (
            "*.py",
            "*.json",
            "mergekit/*/*.yaml",
            "results/*.json",
            "PROTOCOL.md",
        )
        for p in study.glob(pattern)
        if p.name not in ("dev_freeze_manifest.json", "scorer_binding.json")
    }
    for name in (
        "__init__.py",
        "custody.py",
        "replay.py",
        "paired.py",
        "policy.py",
        "batch.py",
        "batch_light.py",
        "light_slice.py",
        "light_ids.json",
        "split.json",
        "canaries.py",
        "audit_split.py",
        "instances.py",
        "legacy.py",
        "similarity.py",
        "split.py",
        "confirmation.py",
        "panel.py",
        "capture.py",
        "compiler.py",
        "frontier.py",
        "open_run.py",
        "dispatch.py",
        "harness.py",
        "generate.py",
        "development.py",
        "models.json",
        "sources.json",
        "tokenizers.json",
        "quarantine.json",
        "canary_hashes.json",
    ):
        files["pilot/" + name] = shared / name
    if any(p.resolve() != p.absolute() for p in files.values()):
        raise ValueError("Linked input")
    return {name: sha(path) for name, path in files.items()}


def partition(study: Path) -> Record:
    import pilot

    shared = Path(pilot.__file__).parent
    if any(
        sha(shared / name) != sha(study / name)
        for name in ("split.json", "light_ids.json")
    ):
        raise ValueError("Shared selection mismatch")
    split = read(study / "split.json")
    audit = read(study / "results/split_audit.json")
    if (
        split.keys() != OPEN_FLOORS.keys()
        or audit["split_sha256"] != sha(study / "split.json")
        or audit["screened"] != 25471
        or audit["tokenizers"] != 3
        or audit["worked_bank_token8"] != 0
    ):
        raise ValueError("Unbound split")
    for name, counts in [("cross_split", (336, 330)), ("cross_version", (584, 666))]:
        row = audit[name]
        if (
            (row["left"], row["right"]) != counts
            or not -1 <= row["max_cosine"] < 0.85
            or any(
                row[k] != 0 for k in ("word8", "token8", "exact", "ast", "verbatim50")
            )
        ):
            raise ValueError("Overlap detected")
    for task, groups in split.items():
        if groups.keys() != audit["counts"][task].keys():
            raise ValueError("Unexpected subtask inventory")
        for group, parts in groups.items():
            ids = parts["open"] + parts["reserved"]
            if (
                set(parts) != {"open", "reserved"}
                or len(set(ids)) != len(ids)
                or any(type(i) is not int or i < 0 for i in ids)
                or {s: len(x) for s, x in parts.items()} != audit["counts"][task][group]
            ):
                raise ValueError("Overlapping or incomplete partition")
    return split


def identifiers(split: Record, task: str, side: str) -> set[str]:
    return {f"{sub}/{i}" for sub, row in split[task].items() for i in row[side]}


def floors(panel: Record, split: Record) -> Record:
    return {
        arm: {
            task: margin_floor(
                task,
                int(sum(r["items"].values())),
                len(r["items"]),
                len(identifiers(split, task, "reserved")),
            )
            for task, r in panel[arm].items()
        }
        for arm in STOCK
    }


def check_panel(data: Record, rows: Record, side: str) -> None:
    if rows.keys() != DONORS.keys():
        raise ValueError("Incomplete model panel")
    stock_end = max(
        datetime.fromisoformat(row["finished_utc"])
        for arm in STOCK
        for row in rows[arm].values()
    )
    for arm, tasks in rows.items():
        expected = {task for task, ok in data["eligibility"][arm].items() if ok}
        if tasks.keys() != expected:
            raise ValueError("Missing or excluded measurement for " + arm)
        for task, row in tasks.items():
            if (
                row.get("calibration_retention_passed")
                is not data["guards"][arm]["calibration_retention_passed"]
            ):
                raise ValueError("Measurement retention drift")
            if (
                task in {"humaneval", "mbpp", "bigcodebench"}
                and "vocab.json" not in data["checkpoints"][arm]
            ):
                native = data["checkpoints"]["1.5B"]["vocab.json"]
                if row.get("native_vocab_sha256") != native:
                    raise ValueError("Wrong private vocabulary")
            if side == "reserved" and (
                not re.fullmatch("[a-f0-9]{64}", row["input_subset_sha256"])
                or row["input_subset_sha256"]
                != rows["1.5B"][task]["input_subset_sha256"]
            ):
                raise ValueError("Reserved input mismatch")
            if row.get("reused_from") != REUSE.get(arm):
                raise ValueError("Unexpected reuse")
            if arm in REUSE:
                original = REUSE[arm]
                if data["checkpoints"][original] != data["checkpoints"][arm] or row != {
                    **rows[original][task],
                    "reused_from": original,
                }:
                    raise ValueError("Invalid shared score")
            start, end = map(
                datetime.fromisoformat, (row["started_utc"], row["finished_utc"])
            )
            if (
                start.utcoffset() != timedelta()
                or end.utcoffset() != timedelta()
                or end < start
                or (arm not in STOCK and start <= stock_end)
            ):
                raise ValueError("Invalid stock-first chronology")
            values = row["items"]
            if (
                not values
                or values.keys() != identifiers(data["split"], task, side)
                or any(
                    type(x) not in (int, float) or x not in (0, 1)
                    for x in values.values()
                )
            ):
                raise ValueError("Invalid or reused item")
            if task == "minerva_math" and (
                row["metric"] != data["minerva_metric"]
                or row["exact_match"].keys() != values.keys()
                or any(
                    type(x) not in (float, int) or x not in (0, 1)
                    for x in row["exact_match"].values()
                )
            ):
                raise ValueError("Minerva metric drift")
            score = sum(values.values()) / len(values)
            if (
                type(row["score"]) not in (int, float)
                or score != row["score"]
                or row["accuracy_per_billion"]
                != score * 1e9 / data["guards"][arm]["parameters"]
            ):
                raise ValueError("Score or efficiency drift")
            if (
                not re.fullmatch(r"fc-[a-zA-Z0-9]+", row["call_id"])
                or row["version"] != VERSIONS.get(task, "0.4.13")
                or not re.fullmatch("[a-f0-9]{64}", row["receipt_sha256"])
                or not re.fullmatch("[a-f0-9]{64}", row["raw_output_sha256"])
                or row["checkpoint_sha256"] != digest(data["checkpoints"][arm])
            ):
                raise ValueError("Unbound measurement")
            if arm not in STOCK and row["paired"] != paired(
                rows["1.5B"][task]["items"], values
            ):
                raise ValueError("Paired inference drift")
        if arm in STOCK:
            stock_sanity(
                {task: r["score"] for task, r in tasks.items()},
                OPEN_FLOORS if side == "open" else data["heldout_floors"][arm],
            )


def validate(study: Path, data: Record) -> None:
    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    runs = read(study / "results/development_runs.json")["runs"]
    if (
        data["confirmation_sources"] != source_hashes(study)
        or data["stage"] != 1
        or data["minerva_metric"] != "math_verify"
        or data["key"] != key(B)
        or data["screen"] != sha(study / "results/prompt_screen.json")
        or data["split"] != partition(study)
        or data["split_audit"] != read(study / "results/split_audit.json")
        or data["gap_threshold"] != GAP_THRESHOLD
        or data["eligibility"] != eligibility(runs)
        or data["stock_floors"] != OPEN_FLOORS
    ):
        raise ValueError("Study identity or eligibility drift")
    if (
        data["guards"].keys() != DONORS.keys()
        or data["checkpoints"].keys() != DONORS.keys()
    ):
        raise ValueError("Incomplete model inventory")
    donors = read(study / "results/donor_captures.json")
    if data["donor_captures"] != donors or donors.keys() != set(LOCAL + FRONTIER):
        raise ValueError("Donor inventory mismatch")
    for name, capture in donors.items():
        if (
            capture["count"] != 320
            or capture["mink_call_id"] != runs[name]["call_id"]
            or any(
                not re.fullmatch("[0-9a-f]{64}", capture[k])
                for k in ("files_sha256", "capture_sha256", "likelihood_sha256")
            )
        ):
            raise ValueError("Invalid donor trace")
    for arm, files in data["checkpoints"].items():
        if (
            not {"config.json", "tokenizer.json", "tokenizer_config.json"}
            <= files.keys()
            or not any(n.endswith(".safetensors") for n in files)
            or any(
                Path(n).name != n or not re.fullmatch("[a-f0-9]{64}", v)
                for n, v in files.items()
            )
        ):
            raise ValueError("Invalid checkpoint inventory")
        guard = data["guards"][arm]
        ref = data["guards"][arm if arm in STOCK else "1.5B"]
        if (
            type(guard["parameters"]) is not int
            or guard["parameters"] <= 0
            or guard["chat_sha256"] != CHAT_DIGEST
            or guard["input_donors"] != list(DONORS[arm])
            or not re.fullmatch("[a-f0-9]{64}", guard["receipt_sha256"])
            or guard["calibration_retention_passed"] is not retention(ref, guard)
        ):
            raise ValueError("Calibration drift")
        previous = runs.get(arm.replace("/", "-"), {})
        for field in ("parameters", "rollouts", "ppl"):
            if field in previous and guard[field] != previous[field]:
                raise ValueError("Changed cached calibration")
        if "files" in previous and previous["files"] != files:
            raise ValueError("Changed cached checkpoint")
    check_panel(data, data["open"], "open")
    if data["heldout_floors"] != floors(data["open"], data["split"]):
        raise ValueError("Invalid sampling margins")


def binding(study: Path, manifest: Path) -> Record:
    files = package_hashes(study.parents[2])
    if len(files) != 102 or digest(files) != PACKAGE_DIGEST:
        raise ValueError("Workspace package drift")
    return {
        "manifest": sha(manifest),
        "files": source_hashes(study),
        "packages": files,
    }


def verify_export(study: Path, bound: str, data: Record) -> bool:
    import os

    from pilot.custody import commitment

    folder = study / "results/stage2"
    anchor = study / "heldout_commitment.sha256"
    external = os.environ.get("MUAT_CLAIM_COMMITMENT_SHA256")
    if (
        not any(p.exists() or p.is_symlink() for p in (folder, anchor))
        and external is None
    ):
        return False
    from execution import EXPORT, marker
    from heldout import summarize

    files = set(EXPORT)
    if (
        folder.resolve() != folder.absolute()
        or not folder.is_dir()
        or anchor.is_symlink()
        or not anchor.is_file()
        or {p.name for p in folder.iterdir()} != files
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise PermissionError("Incomplete confirmation export")
    if anchor.read_text(encoding="ascii").strip() != digest(
        {f: sha(folder / f) for f in files}
    ):
        raise PermissionError("Wrong export commitment")
    claim = read(folder / "claim.json")
    authenticated = digest(claim)
    commitment(B, claim, bound, authenticated)
    if external is not None and external != authenticated:
        raise PermissionError("External claim mismatch")
    if (folder / "lock.json").read_bytes() != canonical(
        {**claim, "claim_sha256": authenticated}
    ):
        raise PermissionError("Persisted lock mismatch")
    if (folder / "execution.json").read_bytes() != canonical(
        marker(study, claim, authenticated)
    ):
        raise PermissionError("Execution marker mismatch")
    result = read(folder / "measurements.json")
    if (
        result["stage"] != 2
        or result["claim_sha256"] != authenticated
        or result["checkpoints"] != data["checkpoints"]
        or result.get("guards") != data["guards"]
        or result.get("eligibility") != data["eligibility"]
    ):
        raise ValueError("Confirmation identity or calibration changed")
    if result["retention"] != summarize(result["G_heldout"], data):
        raise ValueError("Held-out retention drift")
    check_panel(data, result["heldout"], "reserved")
    return True


def verify(study: Path) -> bool:
    manifest = study / "dev_freeze_manifest.json"
    bound = study / "scorer_binding.json"
    if study.name != B or read(bound) != binding(study, manifest):
        raise ValueError("Scorer drift")
    data = read(manifest)
    validate(study, data)
    return verify_export(study, sha(bound), data)
