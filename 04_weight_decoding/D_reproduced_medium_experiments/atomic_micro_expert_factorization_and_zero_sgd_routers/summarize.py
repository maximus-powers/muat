"""Reduce upstream item decisions. Each suite contributes the same weight."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean
from typing import Any

from score_frozen import (
    REFERENCE,
    SUITES,
    digest,
    read,
    require,
    separate_transcripts,
    validate,
)

VOLUME = Path("/cache/stage1")


def stock_sanity(results: dict[str, Any]) -> dict[str, float]:
    gaps = {}
    for suite, p in REFERENCE.items():
        values = results[suite]["scores"]
        z = (mean(values) - p) / math.sqrt(p * (1 - p) / len(values))
        require(z >= -3.5, "Stock alarm: " + suite)
        gaps[suite] = z
    return gaps


def compute(name: str, fit: dict[str, Any]) -> dict[str, int]:
    h, ff, n = 1536, 8960, 28
    dense = 2 * (n * (2 * h * h + 2 * h * 256 + 3 * h * ff) + h * 151936)
    if name == "mergekit":
        experts, k, depth, width = 4, 1, n, ff
    elif name == "full_width":
        experts, k, depth, width = 99, 35, n, 256
    elif fit:
        experts, k, depth, width = fit["experts"] + 8, 8, 1, fit["width"]
    else:
        experts, k, depth, width = 0, 0, 0, 0
    return dict(
        active_expert_bytes=2 * 3 * h * width * k * depth,
        resident_expert_bytes=2 * 3 * h * width * experts * depth,
        linear_flops=dense + 2 * h * (3 * width * k + experts + 1) * depth,
    )


def collect(name: str, panels: dict[str, Any]) -> dict[str, Any]:
    folder = VOLUME / "open" / name
    row: dict[str, Any] = {}
    for s in SUITES:
        code = s in ("humaneval", "mbpp")
        source = VOLUME / "v2/open" / name if s == "gsm8k" else folder
        item = read(source / (s + ("_outcomes" if code else "") + ".json"))
        if s == "gsm8k":
            separate_transcripts(item, s, len(panels[s]))
        validate(item, s, panels[s], 128)
        if code:
            item["samples_sha256"] = digest(folder / (s + ".json"))
        row[s] = item
    row["guard"] = read(folder / "guard.json")
    validate(row["guard"], "guard", [], 128)
    row["macro"] = mean(mean(row[s]["scores"]) for s in SUITES)
    meta = VOLUME / "inventory" / (name + ".fit.json")
    row["fit"] = read(meta) if meta.exists() else {}
    row["cost"] = compute(name, row["fit"])
    return row


def complete() -> list[str]:
    return sorted(
        d.name
        for d in (VOLUME / "open").iterdir()
        if all(
            (
                (VOLUME / "v2/open" / d.name if s == "gsm8k" else d) / (s + ".json")
            ).is_file()
            for s in (*SUITES, "guard", "humaneval_outcomes", "mbpp_outcomes")
        )
    )


def winner(results: dict[str, Any], names: list[str]) -> str:
    require(bool(names), "Empty candidate set")
    return min(
        names,
        key=lambda n: (
            -results[n]["macro"],
            results[n]["guard"]["ppl"],
            results[n]["cost"]["resident_expert_bytes"],
            n,
        ),
    )


def table(results: dict[str, Any]) -> str:
    rows = [
        "| Checkpoint | Math | GSM | ARC | IF | HE+ | MB+ | Mean % | EOS % | Rep % | PPL | Active MiB | Resident MiB | Linear GFLOP |",
        "|:--|" + "--:|" * 13,
    ]
    for name, r in results.items():
        g, c = r["guard"], r["cost"]
        values = [str(sum(r[s]["scores"])) for s in SUITES]
        values += [
            f"{100 * r['macro']:.2f}",
            f"{100 * g['eos_rate']:.2f}",
            f"{100 * g['repetition_rate']:.2f}",
            f"{g['ppl']:.3f}",
            f"{c['active_expert_bytes'] / 2**20:.2f}",
            f"{c['resident_expert_bytes'] / 2**20:.1f}",
            f"{c['linear_flops'] / 1e9:.4f}",
        ]
        rows.append("| " + name + " | " + " | ".join(values) + " |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    panels = read(Path("panels.json"))["panels"]["open"]
    results = {n: collect(n, panels) for n in complete()}
    print(table(results))
    print(stock_sanity(results["stock"]))
