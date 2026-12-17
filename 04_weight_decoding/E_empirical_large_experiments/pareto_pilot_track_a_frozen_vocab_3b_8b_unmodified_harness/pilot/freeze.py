"""Bind open scores only after verifying the independent runner and custody records."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

from .confirmation import floors
from .custody import RESOURCES, VERSION, A, canonical, entries, key, preflight, sha
from .evidence import digest, extract
from .observations import verify_runs
from .paired import paired
from .policy import (
    FLOORS,
    FRONTIER,
    GAP_THRESHOLD,
    MERGES,
    SIZES,
    gap_table,
    inputs,
    matrix,
    per_benchmark_mink_eligibility_matrix,
    stock_sanity,
)
from .replay import (
    check_measurements,
    counts,
    package_hashes,
    read,
    screen_complete,
    source_hashes,
    split_audit,
    verify,
)


def snapshot(study: Path) -> Path:
    """Read only complete jobs. Never transfer weights or development outputs to Git."""
    screen_complete(read(study / "results/prompt_screen.json"))
    if study.name != A or any(preflight(A).values()):
        raise PermissionError("Custody drift")
    volume = modal.Volume.from_name(RESOURCES[A][0])
    cache = study.parents[2] / ".local_agent_state" / A / VERSION / "evidence"

    def fetch(entry: Any) -> None:
        target = cache / Path(entry.path).relative_to(VERSION)
        if (
            target.is_file()
            and target.stat().st_size == entry.size
            and entry.path.endswith((".log", ".jsonl", ".parquet"))
        ):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        data = b"".join(volume.read_file(entry.path))
        if len(data) != entry.size:
            raise ValueError("Truncated volume read")
        if target.exists() and target.read_bytes() != data:
            raise ValueError("Immutable evidence changed")
        target.write_bytes(data)

    for name in ("captures", "builds", "open", "merges"):
        files = [
            e
            for e in entries(volume, VERSION + "/" + name, recursive=True)
            if e.path.endswith((".json", ".jsonl", ".parquet", ".log"))
        ]
        complete = {
            Path(e.path).parent for e in files if e.path.endswith("/receipt.json")
        }
        complete_files = [
            p
            for p in files
            if name in ("captures", "builds")
            or complete.intersection(Path(p.path).parents)
        ]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch, complete_files))
    return cache


def model_record(
    study: Path, cache: Path, arm: str, history: dict[str, Any]
) -> dict[str, Any]:
    size, _, method = arm.partition("/")
    path = (
        cache / ("builds" if method else "captures") / (arm.replace("/", "-") + ".json")
    )
    record = read(path)
    specs = read(study / "pilot/models.json")
    expected = history.get(path.stem, {})
    if (
        record["screen"] != digest(read(study / "results/prompt_screen.json"))
        or record["revision"] != specs[size]["revision"]
        or any(record[k] != v for k, v in expected.items())
    ):
        raise ValueError("Checkpoint provenance mismatch " + arm)
    if not method:
        if {
            k: v for k, v in record["files"].items() if k.endswith(".safetensors")
        } != specs[size]["weights"]:
            raise ValueError("Stock weight drift")
        return record
    if record["roster"] != inputs(size, method) or (
        method != "same_size_champion" and record["eligibility"] != matrix()[arm]
    ):
        raise ValueError("Wrong donor roster")
    if method in MERGES:
        folder = cache / "merges" / arm / record["merge_call_id"]
        receipt = read(folder / "receipt.json")
        upstream = receipt["upstream"]
        if (
            receipt["files"] != record["files"]
            or receipt["call_id"] != folder.name
            or sha(folder / "receipt.json") != record["merge_sha256"]
            or upstream["upstream_version"] != "0.1.5"
            or upstream["cli_argv"][0] != "mergekit-yaml"
            or sha(folder / (method + ".log")) != upstream["raw_output_sha256"]
        ):
            raise ValueError("Merge receipt mismatch")
    elif method != "same_size_champion":
        shared = read(study / "pilot/frontier_hashes.json")
        if record["captures"] != {
            name: shared[name]
            if name in FRONTIER
            else sha(cache / "captures" / (name + ".json"))
            for name in record["roster"]
        }:
            raise ValueError("Donor identity mismatch")
    return record


def stock_panel(study: Path, cache: Path) -> dict[str, Any]:
    report = read(study / "results/prompt_screen.json")
    history = verify_runs(study)
    stock = {}
    for size in SIZES:
        model = model_record(study, cache, size, history)
        scores = {
            task: extract(cache, size, task, model["files"], report, history)
            for task in FLOORS
        }
        stock_sanity({k: v["score"] for k, v in scores.items()}, FLOORS)
        stock[size] = scores
    for task in FLOORS:
        if stock["3B"][task]["items"].keys() != stock["7B"][task]["items"].keys():
            raise ValueError("Unmatched stock")
    return stock


def assemble(study: Path, cache: Path) -> dict[str, Any]:
    history = verify_runs(study)
    report = read(study / "results/prompt_screen.json")
    rows = stock_panel(study, cache)
    eligibility = matrix()
    builds = {
        arm: model_record(study, cache, arm, history) for arm in (*SIZES, *eligibility)
    }
    guards = {
        arm: dict(r["rollouts"], ppl=r["ppl"], guard_pass=r.get("guard_pass", True))
        for arm, r in builds.items()
    }
    files = {arm: r["files"] for arm, r in builds.items()}
    for arm, tasks in eligibility.items():
        rows[arm] = {}
        for task, status in tasks.items():
            if status != "eligible":
                if list((cache / "open" / arm / task).glob("*/receipt.json")):
                    raise ValueError("Unexpected quarantined measurement")
                rows[arm][task] = {"status": status}
                continue
            row = extract(cache, arm, task, files[arm], report, history)
            row["paired"] = paired(rows[arm.split("/")[0]][task]["items"], row["items"])
            rows[arm][task] = row
    captures = {}
    for name, gap in gap_table().items():
        if name in FRONTIER:
            continue
        path = cache / "captures" / (name + ".json")
        r = read(path)
        if (
            r["mink"] != gap
            or len(r["likelihood"]) != 320
            or r["screen"] != digest(report)
            or r["revision"] != read(study / "pilot/models.json")[name]["revision"]
        ):
            raise ValueError("Donor trace drift")
        captures[name] = {
            "sha256": sha(path),
            "files": r["files"],
            "call_id": r["call_id"],
        }
    return {
        "stage": 1,
        "key": key(A),
        "screen": sha(study / "results/prompt_screen.json"),
        "audit": split_audit(study),
        "minerva_metric": "math_verify",
        "minerva_diagnostic": "exact_match",
        "metric_binding": "After stock format check and before edited scoring",
        "eligibility": eligibility,
        "donors": {a: inputs(*a.split("/", 1)) for a in eligibility},
        "mink_gap": gap_table(),
        "gap_threshold": GAP_THRESHOLD,
        "per_benchmark_mink_eligibility_matrix": per_benchmark_mink_eligibility_matrix(),
        "frontier": read(study / "results/frontier_sources.json"),
        "captures": captures,
        "checkpoints": files,
        "producers": builds,
        "guards": guards,
        "stock_floors": {s: FLOORS for s in SIZES},
        "heldout_floors": floors(rows, counts("reserved")),
        "open_counts": counts("open"),
        "heldout_counts": counts("reserved"),
        "open": rows,
    }


def freeze(study: Path) -> None:
    report = read(study / "results/prompt_screen.json")
    screen_complete(report)
    cache = snapshot(study)
    data = assemble(study, cache)
    check_measurements(study, data, report)
    if any(preflight(A).values()):
        raise PermissionError("Nonempty custody")
    manifest = study / "dev_freeze_manifest.json"
    binding = study / "scorer_binding.json"
    if manifest.exists() or binding.exists():
        raise FileExistsError("Existing development freeze")
    bound = {
        "manifest": hashlib.sha256(canonical(data)).hexdigest(),
        "packages": package_hashes(study.parents[2]),
        "files": source_hashes(study),
    }
    with manifest.open("xb") as out:
        out.write(canonical(data))
    with binding.open("xb") as out:
        out.write(canonical(bound))
    if verify(study):
        raise PermissionError("Unexpected confirmation")
