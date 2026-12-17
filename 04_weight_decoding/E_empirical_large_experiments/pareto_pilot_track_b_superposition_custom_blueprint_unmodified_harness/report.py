"""Render the development tables from the verified item vectors."""

from __future__ import annotations

import sys
from pathlib import Path

from score_frozen import STUDY

sys.path.insert(0, str(STUDY))
from pilot.replay import read

from admission import DONORS, STOCK
from evidence import Record, verify

LABELS = {
    "leaderboard_bbh": "BBH",
    "leaderboard_musr": "MuSR",
    "ifeval": "IFEval",
    "mmlu_pro": "MMLU-Pro",
    "minerva_math": "Minerva",
    "math_500": "MATH-500",
    "aime24": "AIME 24",
    "aime25": "AIME 25",
    "humaneval": "HumanEval+",
    "mbpp": "MBPP+",
    "livecodebench": "LCB",
    "bigcodebench": "BCB-Hard",
}


def name(arm: str) -> str:
    return arm + " stock" if arm in STOCK else arm.split("/")[1].replace("_", " ")


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] + ["---:"] * (len(headers) - 1), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def tables(data: Record) -> str:
    result = []
    for normalized in (False, True):
        rows = []
        for arm in DONORS:
            scores = data["open"][arm]
            row = [name(arm)]
            for task in LABELS:
                if task not in scores:
                    row.append("excluded")
                    continue
                score = scores[task]
                items = score["items"]
                row.append(
                    f"{100 * score['accuracy_per_billion']:.2f}"
                    if normalized
                    else f"{sum(items.values()):.0f}/{len(items)}"
                )
            rows.append(row)
        result.append(
            "### Accuracy in percentage points per billion parameters"
            if normalized
            else "### Correct answers on the open split"
        )
        result.append(table(["Checkpoint", *LABELS.values()], rows))
    result.append("### Calibration and diagnostic scores")
    rows = []
    for arm in DONORS:
        guard = data["guards"][arm]
        rolls = guard["rollouts"]
        m = data["open"][arm].get("minerva_math")
        rows.append(
            [
                name(arm),
                f"{guard['parameters']:,}",
                f"{guard['ppl']:,.3f}",
                f"{rolls['eos_rate'] * 64:.0f}/64",
                f"{rolls['repetition_rate']:.2%}",
                "pass" if guard["calibration_retention_passed"] else "fail",
                f"{sum(m['exact_match'].values()):.0f}/{len(m['items'])}"
                if m
                else "excluded",
            ]
        )
    result.append(
        table(
            [
                "Checkpoint",
                "Parameters",
                "Perplexity",
                "Natural EOS",
                "Repeated 4-grams",
                "Retention",
                "Minerva literal match",
            ],
            rows,
        )
    )
    return "\n\n".join(result)


if __name__ == "__main__":
    verify(STUDY)
    print(tables(read(Path(STUDY / "dev_freeze_manifest.json"))))
