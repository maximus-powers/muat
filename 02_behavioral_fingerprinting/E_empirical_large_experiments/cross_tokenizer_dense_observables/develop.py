"""Select edit scale by probe KL, then a single candidate by validation."""

from __future__ import annotations

import json
from typing import Any

import torch

from bank import development
from evaluation import anchor_ppl, components, kl, merge, metrics, receiver, score
from runtime import (
    ARMS,
    BASE,
    CHOICE,
    RECEIVER,
    ROOT,
    SHUFFLE,
    TEACHER,
    model,
    tokenizer,
)

SCALES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def select(table: dict[str, Any]) -> str:
    eligible = [
        k
        for k in ARMS
        if k not in (BASE, CHOICE, SHUFFLE) and table[k]["ratio"] <= 1.01
    ]
    return min(
        eligible, key=lambda k: (-table[k]["correct"], table[k]["forward_kl"], k)
    )


@torch.inference_mode()
def main() -> None:
    if (ROOT / "dev_freeze_manifest.json").exists():
        raise FileExistsError("Development is frozen")
    screen, probe, val = (development(k) for k in ("screen", "probe", "val"))
    donor = model(TEACHER)
    dt = tokenizer(TEACHER)
    ds, dp, dv = (score(donor, dt, items) for items in (screen, probe, val))
    del donor
    m = receiver()
    tok = tokenizer(RECEIVER)
    base = m.get_output_embeddings().weight.clone()
    reference = anchor_ppl(m)
    report: dict[str, Any] = {
        "screen": {
            TEACHER: metrics(components(screen, ds, ds)),
            RECEIVER: metrics(components(screen, ds, score(m, tok, screen))),
        },
        "donor": metrics(components(val, dv, dv)),
        "anchor_ppl": reference,
    }
    table: dict[str, Any] = {}
    search: dict[str, Any] = {}
    details = {}
    for arm in ARMS:
        trials = []
        for scale in (0.0,) if arm == BASE else SCALES:
            merge(m, base, arm, scale)
            ratio = anchor_ppl(m) / reference
            gap = float(kl(dp, score(m, tok, probe)).mean()) if ratio <= 1.01 else None
            trials.append({"scale": scale, "ratio": ratio, "probe_kl": gap})
        search[arm] = trials
        best = min(
            (t for t in trials if t["probe_kl"] is not None),
            key=lambda t: (float(t["probe_kl"] or 0), float(t["scale"] or 0)),
        )
        merge(m, base, arm, float(best["scale"] or 0))
        rows = components(val, dv, score(m, tok, val))
        details[arm] = rows
        table[arm] = {**best, **metrics(rows)}
        print(arm, table[arm], flush=True)
    report.update(table=table, search=search, selected=select(table))
    for name, data in (("validation", report), ("components", details)):
        (ROOT / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
