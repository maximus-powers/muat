"""Shared protocol and production-only bridge to the pinned study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name("probe_hillclimb_v2")
sys.path.insert(0, str(PREVIOUS))
import extract_multichannel_mps as extractor
import study_data

PACKAGE = HERE.parents[1] / "behavioral-fingerprinting"
FIRST = PREVIOUS / "dev_2a_freeze_manifest.json"
PIN = "62a307f2208daa80c77170101b6650a362019f810e3df0c3399e759ae596c6ce"
AMENDMENT_PIN = "8716f0c477e9414fd434fd4e79410ebed125191007a386c7587b0340b85d75ba"
FREEZE = "dev_2b_freeze_manifest.json"
START = "joint_unseal_start_receipt.json"
COHORTS = {"full": (163, 122, 37), "parent_deduplicated": (100, 100, 20)}
T1 = "T1_accuracy_8d"
T2 = "T2_relative_domain_nll_8d"
T3 = "T3_item_contrasts_768d"
LEVEL = "uncentered_domain_nll_8d"
TARGETS = {
    T1: T1,
    T2: T2,
    T3: T3,
    LEVEL: LEVEL,
    "open_relative": T2,
    "open_domain": LEVEL,
    "open_items": T3,
}
BASE = "raw/ridge"
CAP = 80_530_636_800
DRAWS = 1000
PINS = {
    "multichannel.json": (
        "7d815e93dd930927be78126b877b2e16a9013c4bf39e1709a62cdf32902144af"
    ),
    "open_texts.json": (
        "dc40b484de506309f66f9f3e483a105dbed9508dca41179e6184768b4be112ef"
    ),
}


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def guard() -> None:
    if shutil.disk_usage(HERE).free < 25 * 2**30 + 2**20:
        raise OSError("Require 25 GiB free plus write reserve")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def digest(path: Path) -> str:
    return sha(path.read_bytes())


def checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    require(sha(raw) == expected, f"Wrong digest for {path.name}")
    return raw


def save(path: Path, data: dict) -> str:
    guard()
    raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return sha(raw)


def first_freeze() -> dict:
    first = json.loads(checked(FIRST, PIN))
    for key, (n, r, _) in COHORTS.items():
        cohort = first["cohorts"][key]
        require(len(set(cohort["allowed_indices"])) == n, "Wrong development size")
        require(len(set(cohort["representatives"])) == r, "Wrong parent count")
        for name in set(TARGETS.values()):
            choice = cohort["targets"][name]
            require(choice["winner"] in choice["ladder"], "Invalid first choice")
    return first


@dataclass
class Study:
    root: Path
    output: Path
    rows: dict[int, dict]
    orders: dict[str, list[int]]
    bank: dict
    load: Callable[[list[dict]], np.ndarray]
    spec: dict
    amendment_sha256: str

    @property
    def sources(self):
        return self.spec["epochs"]

    def protocol(self, first: dict, proof_sha: str) -> dict:
        original = first["protocol"]
        analysis = {p.name: digest(p) for p in HERE.glob("*.py")}
        return {
            **{
                k: original[k]
                for k in (
                    "development",
                    "lockbox",
                    "responses_sha256",
                    "panel_sha256",
                    "summary_sha256",
                    "seed",
                )
            },
            "phase": "dev_only",
            "draws": DRAWS,
            "wave2a_sha256": PIN,
            "complete_sha256": proof_sha,
            "sources": self.sources,
            "amendment_sha256": self.amendment_sha256,
            "config_sha256": PINS["multichannel.json"],
            "schema": {
                str(v): {
                    k: [list(s), np.dtype(t).name]
                    for k, (s, t) in extractor.schema(i).items()
                }
                for v, i in [(1, 0), (2, 30)]
            },
            "analysis": analysis,
            "analysis_sha256": extractor.canonical(analysis),
            "wave2a_transfer": TARGETS,
            "criterion": "max pooled development LOFO R2, first arm on ties",
        }


def production(*, development: bool = False, verify_only: bool = False) -> Study:
    """Resolve the original panel metadata. Only load_rows reads selected outcomes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("extraction", type=Path)
    if verify_only:
        parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    guard()
    torch.set_num_threads(2)
    torch.set_default_device("cpu")
    sys.dont_write_bytecode = True
    first = first_freeze()
    protocol = first["protocol"]
    src = PACKAGE / "src/behavioral_fingerprinting"
    for name, expected in (protocol["sources"] | PINS).items():
        if name.endswith(".json") and name != "open_texts.json":
            folder = PACKAGE / "configs"
        elif name in ("study_data.py", "diagnostic.py", "extract_multichannel_mps.py"):
            folder = PREVIOUS
        else:
            folder = src
        checked(folder / name, expected)
    checked(extractor.AMENDMENT, AMENDMENT_PIN)
    spec = extractor.amendment()
    manifest = study_data.verified(
        study_data.SOURCE / "panel.json", study_data.PANEL_SHA
    )
    bank = study_data.verified(
        study_data.STATE / "prompt_bank.json", manifest["prompt_bank_sha256"]
    )
    summary = study_data.verified(
        study_data.SOURCE / "study_summary.json", study_data.SUMMARY_SHA
    )
    roster = study_data.verified(
        study_data.STATE / "roster_prelock.json", manifest["roster_sha256"]
    )
    rows = [r for r in manifest["records"] if r["status"] == "accepted"]
    if not development:
        rows = extractor.pinned_rows()
    for name in ("panel", "summary", "responses"):
        constant = "RESPONSE_SHA" if name == "responses" else name.upper() + "_SHA"
        require(
            getattr(study_data, constant) == protocol[name + "_sha256"],
            "Study identity mismatch",
        )
    if development:
        allowed = set(first["cohorts"]["full"]["allowed_indices"])
        rows = [row for row in rows if row["index"] in allowed]
        for row in rows:
            entry = roster["entries"][row["index"]]
            require(extractor.canonical(entry) == row["entry_sha256"], "Wrong roster")
            row["files"] = entry["files"]
        orders = {}
    else:
        orders = {
            k: [rows[i]["index"] for i in summary[k]["orders"][0]] for k in COHORTS
        }
    return Study(
        args.extraction.resolve(),
        HERE,
        {r["index"]: r for r in rows},
        orders,
        bank,
        study_data.load_rows,
        spec,
        digest(extractor.AMENDMENT),
    )
