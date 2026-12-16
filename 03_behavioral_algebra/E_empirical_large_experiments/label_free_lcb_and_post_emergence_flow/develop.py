"""Predeclare the open calibration proxy and save inference state without pickle."""

from __future__ import annotations

import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from analysis_rows import (
    LADDERS,
    Record,
    Scores,
    domains,
    prompts,
    restore,
    scale_rows,
    specialist_rows,
    summarize,
    tune,
)
from collect import NAMES, OPEN, PINS, ROOT, STATE, sealed
from panel import commitments, development, digest, verify_content

RESULTS = ROOT / "results"


def compute() -> tuple[Record, Scores]:
    sealed()
    torch.set_num_threads(2)
    parts = development()
    content = verify_content(parts)
    queries = [x.query for rows in parts.values() for x in rows]
    train = parts["screen"] + parts["probe"]
    val = parts["val"]
    pooled: Scores = {}
    validation: Scores = {}
    for name in OPEN:
        with safe_open(str(STATE / (name + ".safetensors")), framework="pt") as cache:
            if cache.metadata() != {
                "queries": digest(repr(queries)),
                "revision": PINS[NAMES[name]],
            }:
                raise ValueError("Development cache mismatch")
            q = cache.get_tensor("q")
            if (
                q.shape != (750, 4)
                or not (q > 0).all()
                or not torch.allclose(q.sum(1), q.new_ones(750))
            ):
                raise ValueError("Invalid probabilities")
            pooled[name] = q[:300]
            validation[name] = q[-250:]
    params, state = tune(pooled, train, validation, val)
    router = restore(params, state)
    ids = router.clusters.assign(prompts(val))
    report: Record = {
        "splits": commitments(),
        "content": content,
        "parameters": params,
        "screen_probe": summarize(pooled, train),
        "validation": summarize(validation, val),
        "routing": summarize(specialist_rows(validation, val, params, state), val),
        "forecast_task_only": summarize(
            scale_rows(validation, prompts(val), params, state, forecast=True), val
        ),
        "switch_count": int((router.winners[ids] != router.default).sum()),
        "clusters_by_domain": [
            torch.bincount(ids[domains(val) == d], minlength=params["k"]).tolist()
            for d in range(5)
        ],
    }
    for family, (names, _) in LADDERS.items():
        gate = torch.tensor(params[family]["pass"])[ids]
        report[family] = {
            "eligible": int(gate.sum()),
            "rows": summarize(
                scale_rows(validation, prompts(val), params, state, family=family),
                val,
                validation[names[-1]],
            ),
        }
    sealed()
    return report, state


def main() -> None:
    report, state = compute()
    RESULTS.mkdir(exist_ok=True)
    save_file(state, str(STATE / "routing.safetensors"))
    (RESULTS / "development.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(report["parameters"]["validation_grid"])
    for label in ("validation", "routing", "forecast_task_only", "qwen", "pythia"):
        print(label)
        for name, row in report[label].get("rows", report[label]).items():
            print(
                name,
                row["correct"],
                list(row["by_domain"].values()),
                round(row["nll"], 6),
                row.get("kl"),
            )
    print("switched", report["switch_count"])
    for family in LADDERS:
        print(family, report[family]["eligible"], report["parameters"][family]["flow"])


if __name__ == "__main__":
    main()
