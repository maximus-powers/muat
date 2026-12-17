"""Draw prompt-only panels from unused task indices before evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any

from score_frozen import KEY, ROOT, read, require
from stage2_cli import configure


def draw(cache: Path) -> None:
    import modal
    import numpy as np
    from behavioral_fingerprinting import decontamination as dc

    configure()
    screen = import_module("screen")
    ledger = modal.Dict.from_name("muat-refinement-unseal-claims")
    require(not ledger.contains(KEY), "Already claimed")
    spec = read(ROOT / "splits_v1.json")
    if not cache.exists():
        screen.cache_questions(cache)
    source = screen.texts(cache)
    tk = screen.AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    previous = spec["splits"]
    used = {
        k: set(v) for k, v in read(ROOT / "other_panel_ids.json")["reserved"].items()
    }
    for panel in previous.values():
        for task, indices in panel["ids"].items():
            used[task].update(indices)

    panels = {k: previous[k] for k in ("fit", "cal")}
    banks = {
        k: [source["dialogue"][i] for i in v["ids"]["dialogue"]]
        for k, v in panels.items()
    }
    require(
        all(
            screen.digest(bank) == panels[k]["text_sha256"] for k, bank in banks.items()
        ),
        "Fit or calibration drift",
    )

    def features(text: str) -> set[Any]:
        u = dc._normalize(text)
        return {
            (k, v)
            for k, values in enumerate(
                (
                    [u],
                    dc._grams(u),
                    dc._syntax(text),
                    dc._windows(u),
                    screen.grams(tk, text),
                )
            )
            for v in values
        }

    seen = set().union(*(features(s) for bank in banks.values() for s in bank))
    for phase in ("reserved", "open"):
        vectors = np.stack(
            [
                dc.dense_projection(dc._normalize(s))
                for bank in banks.values()
                for s in bank
            ]
        )
        ids: dict[str, list[int]] = {}
        docs: list[str] = []
        for task, old in previous[phase]["ids"].items():
            rows = source[task]
            selected: list[int] = []
            pool = rows.keys() - used[task]
            if phase == "reserved":
                pool.difference_update(read(ROOT / "other_panel_ids.json")["all"][task])
            for i in sorted(
                pool,
                key=lambda j: screen.digest([ROOT.name, "upstream_v2", phase, task, j]),
            ):
                s = rows[i]
                f = features(s)
                if (
                    not seen.isdisjoint(f)
                    or np.max(vectors @ dc.dense_projection(dc._normalize(s)))
                    >= dc.TAU_DECONTAM
                ):
                    continue
                selected.append(i)
                used[task].add(i)
                if len(selected) == len(old):
                    break
            require(
                len(selected) == len(old), f"Short panel {phase} {task} {len(selected)}"
            )
            ids[task] = sorted(selected)
            docs.extend(rows[i] for i in ids[task])
        seen.update(*(features(s) for s in docs))
        banks[phase] = docs
        panels[phase] = {"ids": ids, "text_sha256": screen.digest(docs)}
    reserved = banks.pop("reserved")
    claims = int(ledger.contains(KEY))
    report = dc.blinded_preclaim_cpu_decontamination_check(
        banks, {"reserved": reserved}, claims=claims
    )
    left = set().union(*(screen.grams(tk, s) for bank in banks.values() for s in bank))
    overlap = sum(len(screen.grams(tk, s) & left) for s in reserved)
    require(overlap == 0, "Tokenizer overlap")
    spec.update(
        splits=panels, claims=claims, screen=asdict(report), token_8gram_overlap=overlap
    )

    print(report)
    (ROOT / "splits.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    import sys

    draw(Path(sys.argv[1]))
