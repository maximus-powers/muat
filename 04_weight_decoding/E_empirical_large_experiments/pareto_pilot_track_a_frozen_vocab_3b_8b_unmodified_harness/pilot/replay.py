"""Offline admission checks. Refuse historical or incomplete development records."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .confirmation import floors, verify_export
from .custody import A, key, sha
from .paired import paired
from .policy import (
    FLOORS,
    GAP_THRESHOLD,
    SIZES,
    gap_table,
    inputs,
    matrix,
    per_benchmark_mink_eligibility_matrix,
)

BANK_SHA256 = "8e2a68cf4f5efab45c4e9926e6a6b94727d401577023f3569e47b9eec58c0354"


def counts(which: str) -> dict[str, int]:
    split = read(Path(__file__).with_name("split.json"))
    if split.keys() != FLOORS.keys() or which not in ("open", "reserved"):
        raise ValueError("Split mismatch")
    return {
        task: sum(len(row[which]) for row in subs.values())
        for task, subs in split.items()
    }


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Ambiguous record")
    return obj


def read(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError("Linked evidence")
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise TypeError("Expected a record")
    return obj


def screen_complete(report: dict[str, Any]) -> None:
    sources = read(Path(__file__).with_name("sources.json"))
    if report.keys() != sources.keys():
        raise ValueError("Incomplete benchmark matrix")
    for task, row in report.items():
        if "error" in row:
            raise ValueError(f"{task} screening failed ({row['error']})")
    for task, row in report.items():
        if (
            type(row["count"]) is not int
            or row["count"] <= 0
            or row.get("bank_sha256") != BANK_SHA256
            or type(row["claims"]) is not int
            or row["claims"] != 0
            or not -1 <= row["max_sim"] < 0.5
            or not -1 <= row.get("dense_max_sim", 1) < 0.5
            or row.get("token_overlap_count") != 0
            or row.get("tokenizers") != 3
            or row.get("encoder") != "sentence-transformers/all-MiniLM-L6-v2"
            or row.get("revision") != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
            or not re.fullmatch("[a-f0-9]{64}", row["input_sha256"])
            or row["overlaps"]
            != {
                name + "_overlap_count": 0
                for name in ("exact", "ngram", "ast", "verbatim50")
            }
        ):
            raise ValueError("Invalid screen for " + task)


def verify(study: Path) -> bool:
    screen = study / "results" / "prompt_screen.json"
    report = read(screen)
    screen_complete(report)
    manifest = study / "dev_freeze_manifest.json"
    bound = study / "scorer_binding.json"
    binding = read(bound)
    data = read(manifest)
    if (
        binding["manifest"] != sha(manifest)
        or data["screen"] != sha(screen)
        or data["key"] != key(study.name)
        or data["stage"] != 1
    ):
        raise ValueError("Mismatched development identity")
    if binding["packages"] != package_hashes(study.parents[2]):
        raise ValueError("Package drift")
    if binding["files"] != source_hashes(study):
        raise ValueError("Scorer drift")
    if (
        data["audit"] != split_audit(study)
        or data["mink_gap"] != gap_table()
        or data["gap_threshold"] != GAP_THRESHOLD
        or data["per_benchmark_mink_eligibility_matrix"]
        != per_benchmark_mink_eligibility_matrix()
        or data["minerva_metric"] != "math_verify"
        or data["minerva_diagnostic"] != "exact_match"
    ):
        raise ValueError("Audit or scoring drift")
    frontier = read(study / "results/frontier_sources.json")
    if data["frontier"] != frontier or {
        k: v["sha256"] for k, v in frontier.items()
    } != read(study / "pilot/frontier_hashes.json"):
        raise ValueError("Frontier drift")
    for arm, model in data["producers"].items():
        if data["checkpoints"][arm] != model["files"] or data["guards"][arm] != dict(
            model["rollouts"],
            ppl=model["ppl"],
            guard_pass=model.get("guard_pass", True),
        ):
            raise ValueError("Producer drift")
    if data["producers"].keys() != data["open"].keys():
        raise ValueError("Missing producer")
    check_measurements(study, data, report)
    if data["heldout_floors"] != floors(data["open"], counts("reserved")):
        raise ValueError("Confirmation floor drift")
    held = verify_export(study, sha(bound), data)
    if held is None:
        return False
    check_measurements(
        study,
        {**data, "open": held, "stock_floors": data["heldout_floors"]},
        report,
        confirmation=True,
    )
    return True


def source_hashes(study: Path) -> dict[str, str]:
    files = {
        **{p.name: p for p in study.glob("*.py")},
        "PROTOCOL.md": study / "PROTOCOL.md",
        **{
            "results/" + n: study / "results" / n
            for n in (
                "prompt_screen.json",
                "development_runs.json",
                "split_audit.json",
                "frontier_sources.json",
            )
        },
        **{
            "pilot/" + p.name: p
            for p in Path(__file__).parent.iterdir()
            if p.suffix in (".py", ".json")
        },
        **{str(p.relative_to(study)): p for p in study.glob("mergekit/*/*.yaml")},
    }
    return {k: sha(p) for k, p in files.items()}


def check_measurements(
    study: Path,
    data: dict[str, Any],
    report: dict[str, Any],
    *,
    confirmation: bool = False,
) -> None:
    eligibility = matrix()
    expected = set(SIZES) | set(eligibility)
    if study.name != A or any(
        set(data.get(k, {})) != expected for k in ("open", "checkpoints", "guards")
    ):
        raise ValueError("Incomplete model panel")
    if data["eligibility"] != eligibility or data["donors"] != {
        arm: inputs(*arm.split("/", 1)) for arm in eligibility
    }:
        raise ValueError("Min-K eligibility drift")
    open_counts = counts("open")
    heldout_counts = counts("reserved")
    if data["open_counts"] != open_counts or data["heldout_counts"] != heldout_counts:
        raise ValueError("Split count drift")
    expected_counts = heldout_counts if confirmation else open_counts
    if not confirmation and data["stock_floors"] != {s: FLOORS for s in SIZES}:
        raise ValueError("Unregistered stock floors")
    if set(data["stock_floors"]) != set(SIZES):
        raise ValueError("Missing stock floors")
    for size in SIZES:
        if data["open"][size].keys() != report.keys():
            raise ValueError("Incomplete stock tasks")
    stock_end = max(
        datetime.fromisoformat(row["finished_utc"])
        for size in SIZES
        for row in data["open"][size].values()
    )
    for arm, rows in data["open"].items():
        if rows.keys() != report.keys():
            raise ValueError("Incomplete task coverage")
        checkpoint = data["checkpoints"][arm]
        if (
            not {"config.json", "tokenizer.json"} <= checkpoint.keys()
            or not any(n.endswith(".safetensors") for n in checkpoint)
            or any(
                Path(n).name != n or not re.fullmatch("[a-f0-9]{64}", v)
                for n, v in checkpoint.items()
            )
        ):
            raise ValueError("Incomplete checkpoint hashes")
        for task, row in rows.items():
            if arm in eligibility and eligibility[arm][task] == "quarantined_mink":
                if row != {"status": "quarantined_mink"}:
                    raise ValueError("Scored quarantined cell")
                continue
            start = datetime.fromisoformat(row["started_utc"])
            end = datetime.fromisoformat(row["finished_utc"])
            if (
                start.utcoffset() != timedelta()
                or end.utcoffset() != timedelta()
                or end < start
                or ("/" in arm and start <= stock_end)
            ):
                raise ValueError("Invalid stock-first chronology")
            values = row["items"]
            if (
                not values
                or len(values) != expected_counts[task]
                or values.keys() != data["open"][SIZES[0]][task]["items"].keys()
                or any(
                    type(v) not in (int, float) or not 0 <= v <= 1
                    for v in values.values()
                )
                or not math.isclose(
                    math.fsum(values.values()) / len(values), row["score"], abs_tol=1e-9
                )
            ):
                raise ValueError("Item scores do not reproduce the mean")
            if task == "minerva_math":
                diag = row["exact_match"]
                if diag.keys() != values.keys() or any(
                    v not in (0, 1) for v in diag.values()
                ):
                    raise ValueError("Missing native exact match diagnostic")
            if not confirmation:
                import hashlib

                from .custody import canonical

                if (
                    row["checkpoint_sha256"]
                    != hashlib.sha256(canonical(checkpoint)).hexdigest()
                    or not re.fullmatch("fc-[a-zA-Z0-9]+", row["call_id"])
                    or not re.fullmatch("[a-f0-9]{64}", row["receipt_sha256"])
                ):
                    raise ValueError("Invalid score provenance")
            if "/" in arm:
                stock = data["open"][arm.split("/")[0]][task]
                if row["paired"] != paired(stock["items"], row["items"]):
                    raise ValueError("Paired inference drift")
            if (
                type(row["score"]) not in (int, float)
                or not 0 <= row["score"] <= 1
                or not re.fullmatch("[a-f0-9]{64}", row["raw_output_sha256"])
                or row["input_sha256"] != report[task]["input_sha256"]
            ):
                raise ValueError("Invalid upstream measurement")
            if arm in SIZES and not (
                0 <= data["stock_floors"][arm][task] <= row["score"]
            ):
                raise ValueError("Stock sanity floor")
        guard = data["guards"][arm]
        if (
            type(guard["count"]) is not int
            or guard["count"] != 64
            or not 0 <= guard["eos_rate"] <= 1
            or not 0 < guard["ppl"] < math.inf
            or not 0 <= guard["repetition_rate"] <= 1
        ):
            raise ValueError("Incomplete calibration")

        if "/" in arm:
            base = data["guards"][arm.split("/")[0]]
            passed = (
                base["count"] == guard["count"]
                and guard["ppl"] / base["ppl"] <= 1.005
                and guard["repetition_rate"] <= base["repetition_rate"]
                and base["eos_rate"] >= 0.5
                and guard["eos_rate"] >= max(0.5, base["eos_rate"] - 0.01)
            )
            if guard["guard_pass"] is not passed:
                raise ValueError("Inconsistent calibration decision")


def package_hashes(root: Path) -> dict[str, str]:
    modules = {}
    for domain, dist in [
        ("02_behavioral_fingerprinting", "behavioral-fingerprinting"),
        ("03_behavioral_algebra", "behavioral-algebra"),
        ("04_weight_decoding", "weight-decoding"),
    ]:
        for path in (root / domain / dist / "src").rglob("*.py"):
            if path.is_symlink() or path.resolve() != path.absolute():
                raise ValueError("Linked package source")
            modules[str(path.relative_to(root))] = sha(path)
    if not modules:
        raise ValueError("Empty package inventory")
    return modules


def split_audit(study: Path) -> dict[str, Any]:
    audit = read(study / "results/split_audit.json")
    path = study / "pilot/split.json"
    split = read(path)
    if (
        audit["split_sha256"] != sha(path)
        or audit["screened"] != 25471
        or audit["tokenizers"] != 3
        or audit["worked_bank_token8"] != 0
    ):
        raise ValueError("Prompt audit drift")
    for task, groups in split.items():
        for name, sub in groups.items():
            if set(sub) != {"open", "reserved"} or audit["counts"][task][name] != {
                key: len(ids) for key, ids in sub.items()
            }:
                raise ValueError("Subtask drift")
            joined = sub["open"] + sub["reserved"]
            if len(set(joined)) != len(joined) or any(
                type(i) is not int or i < 0 for i in joined
            ):
                raise ValueError("Overlapping or invalid items")
    for k, left, right in [
        ("cross_split", sum(counts("open").values()), sum(counts("reserved").values())),
        (
            "cross_version",
            sum(audit["legacy_counts"].values()),
            sum(counts("reserved").values()) + sum(counts("open").values()),
        ),
    ]:
        check = audit[k]
        if (
            check["left"] != left
            or check["right"] != right
            or not -1 <= check["max_cosine"] < 0.85
            or any(
                check[key] != 0
                for key in ("exact", "token8", "word8", "ast", "verbatim50")
            )
        ):
            raise ValueError("Cross-split or historical leakage")
    return audit
