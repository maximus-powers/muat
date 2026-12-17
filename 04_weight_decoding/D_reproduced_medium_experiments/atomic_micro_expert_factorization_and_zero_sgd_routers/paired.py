"""Confirmatory contrasts from paired binary outcomes, with no package imports."""

from __future__ import annotations

import math
from typing import Any


def contrast(
    first: dict[str, Any], second: dict[str, Any], suites: tuple[str, ...]
) -> dict[str, Any]:
    differences = {
        s: [a - b for a, b in zip(first[s]["scores"], second[s]["scores"], strict=True)]
        for s in suites
    }
    effects = {s: sum(d) / len(d) for s, d in differences.items()}
    wins = sum(d.count(1) for d in differences.values())
    losses = sum(d.count(-1) for d in differences.values())
    discordant = wins + losses
    probability = min(
        1.0,
        2
        * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
        / 2**discordant,
    )
    return dict(
        wins=wins,
        losses=losses,
        delta=sum(effects.values()) / len(effects),
        by_suite=effects,
        p=probability,
    )


def analyze(
    m: dict[str, Any], outcomes: dict[str, Any], suites: tuple[str, ...]
) -> dict[str, Any]:
    lead = m["primary"]
    _, r, e, *_ = lead.split("_")
    ref = f"aligned_{r}_{e}_cosine_1"
    tests = [(lead, "stock"), (lead, "mergekit"), (lead, "static")]
    tests.append(("full_width", "mergekit"))
    tests.extend((f"aligned_{r}_{e}_{k}_1", ref) for k in ("lda", "ridge", "peer"))
    tests.extend([(ref, f"raw_{r}_{e}_cosine_1"), (ref, f"aligned_{r}_{e}_shuffled_1")])
    for family, track in m["adaptive"].items():
        if family.split("_")[1:3] == [r, e]:
            tests.extend((track["selected"], family + "_" + str(k)) for k in (1, 4, 8))
    summaries = []
    for left, right in tests:
        rows = [{s: outcomes[n + "/" + s] for s in suites} for n in (left, right)]
        summaries.append(
            dict(first=left, second=right, **contrast(rows[0], rows[1], suites))
        )
    adjusted = 0.0
    secondary = sorted(summaries[1:], key=lambda x: x["p"])
    for j, test in enumerate(secondary):
        adjusted = max(adjusted, min(1.0, (len(secondary) - j) * test["p"]))
        test["holm"] = adjusted
    return dict(primary=summaries[0], secondary=summaries[1:])
