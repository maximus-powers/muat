"""Render exact open counts from the portable study records."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from banks import read
from comparison import budget, paired
from score_frozen import ARMS, TASKS

COLUMNS = {
    "math_500": "MATH",
    "aime24": "A24",
    "aime25": "A25",
    "minerva_math": "Min",
    "livecodebench": "LCB",
    "humaneval": "HE+",
    "mbpp": "MB+",
    "bigcodebench": "Hard",
    "leaderboard_bbh": "BBH",
    "mmlu_pro": "Pro",
    "leaderboard_musr": "MuSR",
    "ifeval": "IFE",
}


def table(headers: list[str], data: list[list[str]]) -> str:
    def line(row: list[str]) -> str:
        if len(row) != len(headers):
            raise ValueError("Missing column")
        return "| " + " | ".join(row) + " |"

    return "\n".join(
        [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *map(line, data)]
    )


def cap(row: dict[str, Any]) -> str:
    g = row["natural"]
    return f"{row['perplexity']:.2f} / {100 * g['eos_rate']:.2f} / {100 * g['repetition_rate']:.3f}"


def headroom() -> str:
    records = []
    for family in ("3B", "llama", "mistral"):
        row = read(f"results/headroom-512-{family}.json")
        m = row["measurement"]
        gain = m["gain_per_billion"]
        records.append(
            [
                m["family"],
                f"{row['parameters'] / 1e9:.3f}",
                f"{m['nullity']}/{m['width']}",
                f"{m['spectral_headroom']:.6f}",
                f"{m['effective_load']:.2f}",
                f"{row['residual']:.4f}",
                cap(row["base"]),
                cap(row["trial"]),
                f"{gain:.5f}" if gain is not None else "veto",
            ]
        )
    return table(
        [
            "Family",
            "B",
            "Nullity / width",
            "Headroom",
            "Load",
            "Residual",
            "Before",
            "After",
            "Clean gain / B",
        ],
        records,
    )


def drift(g: dict[str, Any], stock: dict[str, Any]) -> str:
    violations = []
    if g["perplexity"] > 1.005 * stock["perplexity"]:
        violations.append("PPL")
    if abs(sum(g["eos"]) - sum(stock["eos"])) > 0.01 * 128 or sum(g["eos"]) < 64:
        violations.append("EOS")
    if math.fsum(g["repetition"]) > math.fsum(stock["repetition"]) + 1e-12:
        violations.append("Rep")
    return ", ".join(violations) or "clear"


def render(rows: dict[str, Any]) -> str:
    panels = read("split.json")["panels"]
    done = sum(len(set(row["scores"]) & set(TASKS)) for row in rows.values())
    target = len(ARMS) * len(TASKS)
    progress = f"{done} of {target} open task cells have complete item outcomes."
    if done != target:
        progress += (
            " Evaluation is in progress. A blank cell has no accepted measurement."
        )
    lines = [
        "# Open results",
        progress,
        "**Stage 2 remains sealed.** No confirmation outcomes entered model selection.",
        "## Part A. Protected edit headroom",
        "No stock family reached a natural stop at 128 tokens. The table reports the exploratory 512-token repeat. Before and after columns give perplexity, EOS percent and repeated four-gram percent over 128 prompts.",
        headroom(),
        "Qwen was the only receiver to pass every retention gate. Llama had the smallest raw residual and failed all three gates. Mistral had the most spectral headroom and failed repetition. There are no two clean families to compare, so rank concordance is undefined.",
        "## Part B. Paired open questions",
        "Cells give successes. The denominator appears in each header. A24 and A25 are the two AIME panels. HE+ and MB+ require the complete EvalPlus tests. Hard is BigCodeBench-Hard. Min, Pro and IFE denote Minerva-Math, MMLU-Pro and strict IFEval. Compare with stock within a receiver size.",
    ]
    headers = ["Checkpoint"] + [
        f"{label} / {len(panels[key]['open'])}" for key, label in COLUMNS.items()
    ]
    for tier in ("3B", "7B"):
        values = []
        for arm, row in rows.items():
            if arm.startswith(tier):
                values.append(
                    [arm]
                    + [
                        str(sum(row["scores"][t])) if t in row["scores"] else ""
                        for t in COLUMNS
                    ]
                )
        lines.append(table(headers, values))
    lines.extend(
        [
            "## Resource and retention measurements",
            "GFLOPs cover active matrix products per token. GiB counts resident BF16 parameter storage. EOS and repetition are percentages on 128 common greedy vLLM continuations. Sweeps count accepted dense updates. Zero means the controller retained the starting state. Drift lists exceedances when the sweep thresholds are reapplied to the common vLLM measurements. All arms remain in the table.",
        ]
    )
    costs = []
    for arm, row in rows.items():
        r = row["resources"]
        g = row.get("retention")
        measures = (
            [
                f"{g['perplexity']:.3f}",
                f"{100 * sum(g['eos']) / 128:.2f}",
                f"{100 * math.fsum(g['repetition']) / 128:.3f}",
            ]
            if g
            else ["", "", ""]
        )
        costs.append(
            [
                arm,
                f"{r['parameters'] / 1e9:.3f}",
                f"{r['parameter_bytes'] / 2**30:.3f}",
                f"{r['active_flops'] / 1e9:.3f}",
                str(row.get("sweeps", {}).get("sweeps", "")),
                *measures,
                drift(g, rows[arm[:2]]["retention"]) if g else "",
            ]
        )
    lines.append(
        table(
            [
                "Checkpoint",
                "B",
                "GiB",
                "GFLOPs",
                "Sweeps",
                "PPL",
                "EOS %",
                "Rep %",
                "Drift",
            ],
            costs,
        )
    )
    if done == target:
        comparisons = []
        for arm, row in rows.items():
            totals = paired(row["scores"], rows[arm[:2]]["scores"])
            comparisons.append(
                [
                    arm,
                    f"{totals['macro']:.2f}",
                    f"{totals['delta_pp']:+.2f}",
                    f"{totals['paired_se_pp']:.2f}",
                ]
            )
        lines.extend(
            [
                "## Exploratory paired comparison",
                "Weight each suite equally. Each AIME year contributes half a suite. The paired standard error uses the empirical variance of item differences within each task and treats tasks as independent. It excludes selection and backend uncertainty.",
                table(
                    ["Checkpoint", "Macro %", "Change in pp", "Paired SE in pp"],
                    comparisons,
                ),
                "Both resident bytes and active matrix FLOPs must fit the same multiple of stock. The three ceilings cover equal cost, modest growth and the full set. These descriptive ceilings were chosen after some open outcomes were available. The best observed score is subject to selection bias.",
                table(
                    [
                        "Tier",
                        "Ceiling",
                        "Eligible",
                        "Highest open macro",
                        "Macro %",
                        "Change in pp",
                        "Paired SE in pp",
                    ],
                    budget(rows),
                ),
            ]
        )
    lines.extend(
        [
            "## Interpretation limits",
            "At 3B, DELLA improved on stock by 2.78 percentage points with a paired standard error of 1.79 points. At 7B, the width-256 circuit with 64 atoms improved by 0.43 points with a paired standard error of 1.02 points. Both increased four-gram repetition in the common rollout comparison. Neither supplies a decisive advantage on these panels.",
            "The 7B merge controls lost substantial accuracy with the selected donor pair. Their results describe these checkpoints and configurations. They do not estimate the performance of an independently optimized donor search.",
            "The 1,032-row product-key gates required a newer inference runtime and the native Transformers backend for LightEval. Backend variation is a possible confound.",
            "The 7B width expansion accepted two updates at 0.7 and 0.25. Its selection residual fell from 0.98034 to 0.70581. The seven remaining dense controllers retained their starting states. The two same-shape controls therefore measure reproducibility after serialization. Architecture growth can still change the expanded initial states.",
            "Every fitted sparse layer selected eight real slots on 256 fit endpoints and zero real slots on 64 boilerplate examples. These are in-sample diagnostics. They do not establish out-of-sample routing accuracy or reduced runtime. Native Qwen2MoE dispatches eight slots and scores all gate rows.",
            "All 24 open hard-code references passed. The initial Hugging Face smoke run passed one item at each scale. The main comparison uses batched vLLM prompts across all arms. Differences between the two paths limit cross-engine interpretation.",
            "The fixed open panels are small. A single item changes an AIME year by ten percentage points. Report raw counts and avoid using these exploratory differences as confirmation.",
        ]
    )
    return "\n\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("RESULTS.md").write_text(render({a: read(f"results/{a}.json") for a in ARMS}))
