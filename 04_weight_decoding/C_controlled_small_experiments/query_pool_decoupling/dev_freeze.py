"""Run the preregistered development protocol without scoring held-out data."""

import json
import platform
import time
from pathlib import Path

import behavioral_refinement as br
import torch

from .data import (
    CFG,
    CONFIG,
    RESULTS,
    ROOT,
    STATE,
    Record,
    development_reservation,
    digest,
    save,
)
from .experiments import Evaluation, evaluate, select
from .report import validation_markdown
from .specialists import develop
from .training import cells, name, train_pair

MANIFEST = RESULTS / "dev_freeze_manifest.json"
RECEIPT = RESULTS / "unseal_start_receipt.json"
SUMMARY = RESULTS / "heldout_summary.json"


def code_hashes() -> Record:
    source = Path(br.__file__).parent
    return {
        "study": {p.name: digest(p) for p in sorted(ROOT.glob("*.py"))},
        "package": {p.name: digest(p) for p in sorted(source.glob("*.py"))},
        "config": digest(CONFIG),
    }


def check_budget(stats: Record) -> None:
    if set(stats) != {name(*cell) for cell in cells()}:
        raise ValueError("Incomplete grid")
    for p, q, reuse in cells():
        row = stats[name(p, q, reuse)]
        if (
            row["steps"],
            row["draws"],
            row["distinct_drawn"],
            row["alias_fit_to_probes"],
        ) != (3072, 393216, q, reuse):
            raise ValueError("Wrong training budget")
        if (
            row["task_slot_sha256"] != stats[name(64, 256, False)]["task_slot_sha256"]
            or row["draw_sha256"] != stats[name(64, q, False)]["draw_sha256"]
        ):
            raise ValueError("Inconsistent training schedules")
        if (
            row["capacity"]["shared_frozen"]
            or row["capacity"] != stats[name(64, 256, False)]["capacity"]
        ):
            raise ValueError("Capacity changed across cells")


def main() -> None:
    start = time.monotonic()
    if br.__version__ != "0.1.1" or any(p.exists() for p in (RECEIPT, SUMMARY)):
        raise RuntimeError("Check package version and existing receipts")
    if (
        MANIFEST.exists()
        and digest(MANIFEST)
        != "4da66388467470a3cdc4d78d1b23488710eab0d88cc9fd758f47b7df7f8a3451"
    ):
        raise RuntimeError("A new freeze already exists")
    STATE.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True)
    plan, raw, labels = development_reservation()
    split = STATE / "partition.json"
    if split.exists() and json.loads(split.read_text()) != plan:
        raise RuntimeError("Reservation changed")
    save(split, plan)
    print("Reserved before fitting", digest(split), flush=True)
    dev = develop(plan, raw, labels)
    dev["partition"] = digest(split)
    dev["config"] = digest(CONFIG)
    torch.save(dev, STATE / "development.pt")
    stats = {name(*cell): train_pair(dev, *cell) for cell in cells()}
    check_budget(stats)
    save(STATE / "training.json", stats)
    count = CFG["tasks"]["train"]
    validation = Evaluation(
        dev["features"]["candidate"],
        dev["responses"]["candidate"][: CFG["part_b"]["committee_size"]],
        dev["responses"]["candidate"][count:],
        dev["features"]["validation"],
        dev["responses"]["validation"],
        dev["labels"].cuda(),
        plan["slot_to_class"]["validation"],
    )
    report = evaluate(validation)
    kl, depth, p, q = select(report["part_a"])
    files = [
        "partition.json",
        "development.pt",
        "training.json",
        *(key + ".pt" for key in stats),
    ]
    manifest = {
        "protocol": CFG,
        "code": code_hashes(),
        "external": {f: digest(STATE / f) for f in files},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "package": br.__version__,
        },
        "split": {
            k: v
            for k, v in plan.items()
            if k not in ("train_ids", "sha256_by_global_id")
        },
        "competence": dev["accuracy"],
        "cells": stats,
        "validation": report,
        "selection": {"depth": depth, "probes": p, "fit": q, "validation_all_kl": kl},
        "seal": {
            "official_access": "none, reused original hash binding",
            "official_predictions": 0,
            "heldout_teachers": 0,
        },
    }
    (RESULTS / "validation.md").write_text(validation_markdown(report))
    save(MANIFEST, manifest)
    MANIFEST.with_suffix(".sha256").write_text(
        f"{digest(MANIFEST)}  results/{MANIFEST.name}\n"
    )
    print(
        "Frozen",
        digest(MANIFEST),
        manifest["selection"],
        report["primary"],
        time.monotonic() - start,
        flush=True,
    )


if __name__ == "__main__":
    main()
