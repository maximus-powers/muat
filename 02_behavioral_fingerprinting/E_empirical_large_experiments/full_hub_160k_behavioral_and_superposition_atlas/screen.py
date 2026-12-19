"""Use blinded likelihood pairs only. Missing evidence always denies admission."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from behavioral_fingerprinting import (
    CheckpointLineage,
    FifteenSuiteCleanEligibilityMatrix,
    SuiteEvidence,
)
from behavioral_fingerprinting.decontamination import scan_overlap

from catalog import ROOT, Row
from headers import digest
from metrics import require
from panel import panel

SUITES = FifteenSuiteCleanEligibilityMatrix.suites


def inventory() -> tuple[dict[str, Path], dict[str, list[str]], Row]:
    files = {}
    views = {}
    receipts = {}
    register = digest(json.loads((ROOT / "prompts.json").read_text()))
    paths = [p for d in ("live", "paired") for p in (ROOT / d).glob("*.npz")]
    for path in sorted(paths, key=lambda p: p.name):
        row = json.loads((ROOT / "pins" / (path.stem + ".json")).read_bytes())
        if row["group"] == 5 and path.parent.name == "live":
            require((ROOT / "paired" / path.name).is_file(), "missing paired encoder")
            continue
        require(
            (row["group"] == 5) == (path.parent.name == "paired"),
            "unexpected response directory",
        )
        key = row["repo"].lower()
        with np.load(path, allow_pickle=False) as data:
            item = json.loads(str(data["meta"]))
            require(
                item["pin"] == digest(row)
                and item["revision"] == row["revision"]
                and item["repo"] == row["repo"]
                and item["register"] == register
                and item["trust_remote_code"] is False
                and item["weights_retained"] == 0
                and item["shards"] == len(row["files"])
                and item["gpu"].startswith("NVIDIA ")
                and set(data.files) == {"meta", "diagnostic", *item["charts"]}
                and row["family"] in item["charts"]
                and (row["group"] != 5 or len(item["charts"]) == 2)
                and key not in files,
                "invalid live evidence",
            )
        files[key] = path
        views[key] = item["charts"]
        receipts[key] = item
    return files, views, receipts


def screen(
    lines: list[CheckpointLineage], files: dict[str, Path], split: dict[str, str]
) -> tuple[Row, Row, Row]:
    prompts = json.loads((ROOT / "prompts.json").read_text())
    require(set(prompts) == set(SUITES), "incomplete prompt register")
    bank = {
        "panel": [
            s
            for p in panel()
            for s in (*p.ocr_latex_or_code_text, *p.deductive_reasoning_prompt)
        ]
    }
    reports = {s: scan_overlap(bank, {s: prompts[s]["texts"]}) for s in SUITES}
    evidence: dict[str, dict[str, SuiteEvidence]] = {}
    utility: Row = {}
    methods: dict[str, str] = {}
    raw: Row = {}
    for name, path in files.items():
        with np.load(path, allow_pickle=False) as data:
            pairs = json.loads(str(data["diagnostic"]))
        method = "next_token"
        if not pairs:
            aux = ROOT / "masked" / (path.stem + ".json")
            if not aux.exists():
                continue
            record = json.loads(aux.read_bytes())
            pin = json.loads((ROOT / "pins" / (path.stem + ".json")).read_bytes())
            require(
                record["repo"] == pin["repo"]
                and record["revision"] == pin["revision"]
                and record["register"] == digest(prompts)
                and record["method"] == "masked_pseudolikelihood",
                "mask mismatch",
            )
            pairs = record["pairs"]
            method = "masked_pseudolikelihood"
        methods[name] = method
        raw[name] = {s: pairs[s][:2] for s in SUITES}
        require(set(pairs) == set(SUITES), "partial evidence")
        evidence[name] = {
            s: SuiteEvidence.measure(pairs[s][0], pairs[s][1], reports[s], k=20)
            for s in SUITES
        }
        if split[name] == "fit" and method == "next_token":
            utility[name] = {
                s: [
                    math.fsum(pairs[s][i]) / len(prompts[s]["texts"][i].encode())
                    for i in (2, 3)
                ]
                for s in SUITES
            }
    matrix = FifteenSuiteCleanEligibilityMatrix(lines, evidence)
    audit = {
        "methods": methods,
        "token_scores": raw,
        "reports": {k: asdict(v) for k, v in reports.items()},
        "evidence": {
            k: {s: asdict(e) for s, e in v.items()} for k, v in evidence.items()
        },
    }
    admitted = {
        k: {s: pair for s, pair in v.items() if matrix.mask[k][s]}
        for k, v in utility.items()
        if any(matrix.mask[k].values())
    }
    return matrix.mask, admitted, audit
