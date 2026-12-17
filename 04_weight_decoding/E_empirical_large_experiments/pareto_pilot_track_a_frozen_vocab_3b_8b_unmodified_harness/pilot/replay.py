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

BANK_SHA256 = "8e2a68cf4f5efab45c4e9926e6a6b94727d401577023f3569e47b9eec58c0354"
BASELINES = {
    "ties",
    "dare_ties",
    "della",
    "model_stock",
    "task_arithmetic",
    "linear",
    "slerp",
    "global_convex",
    "champion",
    "evomerge",
    "fusellm",
    "loreft",
    "svf",
    "compiled",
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
    check_measurements(study, data, report)
    if data["heldout_floors"] != floors(data["open"]):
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
    exclusions = read(Path(__file__).with_name("quarantine.json"))
    if {"32B", "72B", "r1-32B"} & exclusions.keys():
        raise ValueError("The registered frontier contrast requires quarantined donors")
    sizes = ("3B", "7B") if study.name == A else ("1.5B",)
    expected = {"1.5B", "3B", "7B"} | {
        size + "/" + arm for size in sizes for arm in BASELINES
    }
    if set(data["open"]) != expected or set(data["checkpoints"]) != expected:
        raise ValueError("Incomplete model panel")
    stock_end = max(
        datetime.fromisoformat(row["finished_utc"])
        for size in ("1.5B", "3B", "7B")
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
                or any(
                    type(v) not in (int, float) or not 0 <= v <= 1
                    for v in values.values()
                )
                or not math.isclose(
                    math.fsum(values.values()) / len(values), row["score"], abs_tol=1e-9
                )
            ):
                raise ValueError("Item scores do not reproduce the mean")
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
            if arm in ("1.5B", "3B", "7B") and not (
                0 <= data["stock_floors"][arm][task] <= row["score"]
                and (confirmation or data["stock_floors"][arm][task] > 0)
            ):
                raise ValueError("Stock sanity floor")
        guard = data["guards"][arm]
        if (
            type(guard["count"]) is not int
            or guard["count"] < 64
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
