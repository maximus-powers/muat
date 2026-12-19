"""Render unrounded counts and descriptive summaries from verified measurements."""

from __future__ import annotations

import json
from pathlib import Path

from metrics import ARMS, SUITES, Row


def table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def results(board: Row) -> str:
    models = board["models"]

    def score(name: str, suite: str) -> str:
        item = models[name].get(suite)
        return f"{item['correct']}/{item['n']}" if item else "-"

    native = table(
        [
            "Print",
            "MMLU-Pro",
            "BBH",
            "Minerva",
            "GSM8K",
            "IFEval",
            "MATH-500",
            "HumanEval+",
            "MBPP+",
        ],
        [[a, *[score(a, t) for t in SUITES]] for a in ARMS if a in models],
    )
    fluency = []
    for name in ARMS:
        m = models.get(name, {})
        if "retention" not in m:
            continue
        r = m["retention"]
        hits = sum(m["induction"].values()) if "induction" in m else None
        fluency.append(
            [
                name,
                f"{m['parameters']:,}",
                f"{r['ppl']:,.3f}",
                str(r["eos_count"]) + "/128",
                f"{r['repetition']:.6f}",
                "-" if hits is None else f"{hits}/32",
            ]
        )
    rows = table(
        ["Print", "Parameters", "Prose PPL", "Natural stops", "Repetition", "Recall"],
        fluency,
    )
    entropy = table(
        [
            "Target size",
            "Mean target entropy",
            "Mean print entropy",
            "Mean absolute error",
        ],
        [
            [
                name.split("-")[1],
                *[
                    f"{m[k]:.6f}"
                    for k in ("target_entropy", "print_entropy", "entropy_mae")
                ],
            ]
            for name, m in sorted(models.items())
            if name.startswith("mamba-")
        ],
    )
    lex = table(
        ["Draws", "Distinct IDs", "Participation ratio", "Peak RSS in KiB"],
        [
            [
                f"{r['tokens']:,}",
                f"{r['distinct']:,}",
                f"{r['participation_ratio']:.5f}",
                f"{r['peak_rss_kib']:,}",
            ]
            for r in board["lexical"]
        ],
    )
    return f"""# Open development measurements

The untrained controls below use zero copied base checkpoint tensors.
A dash means no measurement. An absent task contributes neither a success
nor a failure. The panels are small and have no confirmatory status.

## Upstream tasks

Entries are correct items over scored items. Code scores require both
the base and additional tests. Each contrast uses the same task IDs.
The condition rows compare a code target, math target, midpoint and
constant mean. The Mamba rows score the generated Transformers.

{native}

## Generation

Each retention record uses 128 passages and 13,854 suffix tokens.
Repetition is the mean fraction of repeated token four-grams.
Recall counts successful next-token retrievals at eight offsets.
See [scoreboard.json](scoreboard.json) for unrounded values and
offset-specific results.

{rows}

## Recurrent targets

Entropy is in nats. Both models see the same 128 prompt strings through
their own tokenizers. The printed weights were measured before conversion.

{entropy}

## Lexical sketch

One fixed dense print supplies all embedding and output rows. The
accumulator holds 8,396,800 bytes of sufficient statistics.

{lex}

## Coverage

The maximum overlap of completed jobs was {board["peak_overlapping_jobs"]}.
Counts are based on the logged process start and finish times.
Checkpoint digests and per-suite eligible lineage counts are in the
machine-readable scoreboard.
"""


if __name__ == "__main__":
    print(results(json.loads(Path("scoreboard.json").read_bytes())), end="")
