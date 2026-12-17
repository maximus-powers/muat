"""Draw prompt-only panels from unused task indices before evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any

from score_frozen import KEY, ROOT, SIZES, check_panels, read, require
from stage2_cli import configure


def draw(cache: Path) -> None:
    import modal
    import numpy as np

    configure()
    from behavioral_fingerprinting import decontamination as dc

    screen = import_module("screen")
    ledger = modal.Dict.from_name("muat-refinement-unseal-claims")
    require(not ledger.contains(KEY), "Already claimed")
    spec = read(ROOT / "splits_v1.json")
    if not cache.exists():
        screen.cache_questions(cache)
    source = screen.texts(cache)
    tk = screen.AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    previous = spec["splits"]
    other = read(ROOT / "other_panel_ids.json")
    used = {k: set(v) for k, v in other["reserved"].items()}
    for panel in previous.values():
        for task, indices in panel["ids"].items():
            used[task].update(indices)

    panels = {k: previous[k] for k in ("fit", "cal")}
    banks: dict[str, list[str]] = {}
    for phase in ("fit", "cal", "open", "reserved"):
        panel = previous[phase]
        # The original text digests use the draw order, before JSON key sorting.
        docs = [
            source[task][i]
            for task in ("arc_easy", "arc_challenge", "dialogue")
            for i in panel["ids"].get(task, [])
        ]
        require(screen.digest(docs) == panel["text_sha256"], f"Prior {phase} drift")
        banks["v1_" + phase] = docs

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

    references = banks.copy()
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
        docs = []
        for task, n in SIZES[phase].items():
            rows = source[task]
            selected: list[int] = []
            pool = rows.keys() - used[task]
            if phase == "reserved":
                pool.difference_update(other["all"][task])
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
                if len(selected) == n:
                    break
            require(len(selected) == n, f"Short panel {phase} {task} {len(selected)}")
            ids[task] = sorted(selected)
            docs.extend(rows[i] for i in ids[task])
        seen.update(*(features(s) for s in docs))
        banks[phase] = docs
        panels[phase] = {"ids": ids, "text_sha256": screen.digest(docs)}
    for phase in ("open", "reserved"):
        docs = banks[phase]
        claims = int(ledger.contains(KEY))
        report = dc.blinded_preclaim_cpu_decontamination_check(
            references, {phase: docs}, claims=claims
        )
        left = set().union(
            *(screen.grams(tk, s) for bank in references.values() for s in bank)
        )
        overlap = sum(len(screen.grams(tk, s) & left) for s in docs)
        require(overlap == 0, f"{phase} tokenizer overlap")
        prefix = "open_" if phase == "open" else ""
        spec[prefix + "screen"] = asdict(report)
        spec[prefix + "token_8gram_overlap"] = overlap
        references[phase] = docs
        print(phase, report, flush=True)
    spec.update(splits=panels, claims=claims)
    check_panels(spec)
    (ROOT / "splits.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    import sys

    draw(Path(sys.argv[1]))
