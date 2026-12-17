"""Paired counts, fluency limits and digit assignment diagnostics."""

from __future__ import annotations

from dataclasses import asdict

from weight_decoding.decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    exact_integer_paired_family_lower_bound,
    unique_integer_hungarian_gap,
)

from common import Record, check


def summary(
    row: Record, base: Record, manifest: BakeoffSplitManifest | None = None
) -> Record:
    labels = row["labels"]
    logits = row["choice_logits"]
    check(
        labels == base["labels"] and set(labels) == set(range(4)) and len(labels) == 32,
        "Choice labels",
    )

    def counts(data: Record) -> list[int]:
        values: list[int] = data["correct"]
        check(
            len(values) == 32 and all(type(n) is int and n in (0, 1) for n in values),
            "Counts",
        )
        return [sum(values[i : i + 4]) for i in range(0, 32, 4)]

    diffs = [a - b for a, b in zip(counts(row), counts(base), strict=True)]
    lower = exact_integer_paired_family_lower_bound(diffs)
    cost = [
        [
            -sum(s[j] for y, s in zip(labels, logits, strict=True) if y == i)
            / labels.count(i)
            for j in range(4)
        ]
        for i in range(4)
    ]
    alignment = unique_integer_hungarian_gap(cost, domain_ids=[0, 1, 0, 1])
    ratio = row["ppl"] / base["ppl"]
    retained = 0 < ratio <= (1.010 if manifest else 1.007)
    if retained:
        if manifest:
            manifest.verify_retention(ratio)
        else:
            BakeoffSplitManifest.verify_search(ratio)
    drift = (sum(base["unique_fourgrams"]) - sum(row["unique_fourgrams"])) / (8 * 253)
    return {
        "correct": sum(row["correct"]),
        "lower_count": lower,
        "ppl_ratio": ratio,
        "repeat_delta": drift,
        "assignment": asdict(alignment),
        "passes": retained
        and drift <= 0.01
        and lower > 0
        and alignment.unique_global
        and alignment.unique_within_domain
        and alignment.assignment == tuple(range(4)),
    }


def report(data: Record, manifest: BakeoffSplitManifest | None = None) -> Record:
    return {
        m: {
            a: summary(v, data["base"], manifest)
            for a, v in rows.items()
            if isinstance(v, dict)
        }
        for m, rows in data["modes"].items()
    }
