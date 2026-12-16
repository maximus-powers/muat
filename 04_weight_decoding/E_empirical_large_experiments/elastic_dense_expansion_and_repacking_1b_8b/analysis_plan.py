"""One-sided paired percentile lower bounds with five Bonferroni tests."""

from __future__ import annotations

import math
import random
from typing import Any

from panel import PIPES

DRAWS = 10000
SEED = 329501
MATCHED_SINGLE = tuple(8 * PIPES[j // 8][0] + j % 8 for j in range(40))
RETRIES = 0
ALPHA = 0.05 / 5
ARMS = ("base", "repack", "wide", "deep", "contrastive", "cosine")
DONORS = tuple(f"donor{i}" for i in range(10))
BIG = DONORS[7:]
METHODS = (*ARMS, *DONORS, "lcb", "handoff", "shuffled")


def lower_bound(values: list[float]) -> float:
    return round(sorted(values)[math.ceil(ALPHA * DRAWS) - 1], 12)


def mean(nums: list[int]) -> float:
    return math.fsum(nums) / len(nums)


def summarize(
    data: dict[str, Any],
    n: int,
    selected: str | None = None,
    *,
    bootstrap: bool = False,
) -> dict[str, Any]:
    vectors = data["correct"]
    mids = data["mid"]
    fluency = data["prose"]
    if (
        set(vectors) != set(METHODS)
        or set(mids) != set(METHODS)
        or set(fluency) != set(ARMS)
    ):
        raise ValueError("Unpaired methods")
    acc = {}
    counts = {}
    for name in METHODS:
        only_composite = name in ("handoff", "shuffled")
        v = vectors[name]
        m = mids[name]
        if (
            len(v) != (40 if only_composite else 80) * n
            or len(m) != 40 * n
            or any(type(x) is not int or x not in (0, 1) for x in v + m)
        ):
            raise ValueError("Invalid paired vector")
        if only_composite:
            v = [0] * (40 * n) + v
        counts[name] = [sum(v[i : i + n]) for i in range(0, len(v), n)]
        acc[name] = {
            "all": mean(v),
            "single": mean(v[: 40 * n]),
            "composite": mean(v[40 * n :]),
            "both": sum(a * b for a, b in zip(v[40 * n :], m, strict=True)),
        }
        if only_composite:
            del acc[name]["all"], acc[name]["single"]
    ratios = {}
    for name in ARMS:
        p = fluency[name]
        if any(not math.isfinite(x) or x < 1 for x in [p["general"], p["technical"]]):
            raise ValueError("Invalid perplexity")
        if any(
            not 0 <= p[k] <= 128 or not float(p[k]).is_integer()
            for k in ("technical_fires", "general_fires")
        ):
            raise ValueError("Invalid firing count")
        ratios[name] = {
            key: p[key] / fluency["base"][key] for key in ("general", "technical")
        }
        ratios[name]["technical_fire_rate"] = p["technical_fires"] / 128
        if name in ("contrastive", "cosine"):
            if (
                p["task_total"] != 240 * n
                or len(p["expert_counts"]) != 6
                or sum(p["expert_counts"]) != p["task_fires"]
                or not 0 <= p["task_fires"] <= p["task_total"]
            ):
                raise ValueError("Invalid expert counts")
            ratios[name]["task_fire_rate"] = p["task_fires"] / p["task_total"]

    def eligible(*names: str) -> bool:
        return all(
            max(ratios[name][k] for k in ("general", "technical")) <= 1.01
            for name in names
        )

    if selected is None:
        selected = max(("wide", "deep"), key=lambda k: (eligible(k), acc[k]["all"]))
    if selected not in ("wide", "deep"):
        raise ValueError("Invalid selection")
    rescue = sum(
        vectors["handoff"][i] * mids["handoff"][i]
        for i in range(40 * n)
        if not any(vectors[k][40 * n + i] * mids[k][i] for k in DONORS)
    )
    comparisons = {
        "A": (selected, ("base", "repack"), False, eligible(selected, "repack")),
        "B_width": ("deep", ("wide",), True, eligible("wide", "deep")),
        "B_route": (
            "deep",
            ("contrastive",),
            True,
            eligible("deep", "contrastive")
            and ratios["contrastive"]["technical_fire_rate"] < 0.05,
        ),
        "C": ("lcb", BIG, False, True),
        "D": ("handoff", (*DONORS, "shuffled"), True, True),
    }

    def differences(sample: list[int]) -> dict[str, float]:
        full = {
            k: math.fsum(row[i] for i in sample) / (80 * n) for k, row in counts.items()
        }
        half = {
            k: math.fsum(row[i] for i in sample[40:]) / (40 * n)
            for k, row in counts.items()
        }
        out = {}
        for key, (arm, controls, composite, gate) in comparisons.items():
            means = half if composite else full
            out[key] = means[arm] - max(means[k] for k in controls)
        return out

    observed = differences(list(range(80)))
    stats: dict[str, Any] = {
        k: {"delta": round(v, 12), "gate": comparisons[k][3]}
        for k, v in observed.items()
    }
    if bootstrap:
        rng = random.Random(SEED)
        samples = {k: [] for k in comparisons}  # type: dict[str,list[float]]
        for _ in range(DRAWS):
            delta = differences(
                [rng.randrange(40) for _ in range(40)]
                + [rng.randrange(40, 80) for _ in range(40)]
            )
            for k, val in delta.items():
                samples[k].append(val)
        for k, values in samples.items():
            lower = lower_bound(values)
            stats[k].update(lower=lower, passes=lower > 0 and stats[k]["gate"])

        # Restart the stream so the supplemental draws do not depend on the
        # number of random calls made by the original stratified analysis.
        rng = random.Random(SEED)
        paired: dict[str, list[float]] = {"A": [], "C": []}
        units = {
            name: [row[single] + row[40 + j] for j, single in enumerate(MATCHED_SINGLE)]
            for name, row in counts.items()
            if name in (selected, "base", "repack", "lcb", *BIG)
        }
        for _ in range(DRAWS):
            indices = [rng.randrange(40) for _ in range(40)]
            totals = {name: sum(row[i] for i in indices) for name, row in units.items()}
            for key, margins in paired.items():
                arm, controls, _, _ = comparisons[key]
                margin = totals[arm] - max(totals[c] for c in controls)
                margins.append(margin / (80 * n))
        for key, values in paired.items():
            lower = lower_bound(values)
            passes = lower > 0 and stats[key]["gate"]
            stats[key]["paired_supplement"] = {
                "units": 40,
                "seed": SEED,
                "draws": DRAWS,
                "lower": lower,
                "passes": passes,
            }
            stats[key]["robust_pass"] = stats[key]["passes"] and passes
    return {
        "selected": selected,
        "accuracy": acc,
        "prose_ratios": ratios,
        "rescue": rescue,
        "contrasts": stats,
        "both_hops_denominator": 40 * n,
        "draws": DRAWS if bootstrap else 0,
        "changed_donors": data["changed_donors"],
        "domain": data["domain"],
    }


def report(summary: dict[str, Any], *, validation: bool = False) -> str:
    lines = [
        "# Paired family results",
        "",
        (
            "This panel tests new full items in known templates with shared primitives and distractor patterns. "
            "On two-hop composites, downstream donor routing is template-based while the predicted hop-1 branch determines which hop-2 question is scored."
        ),
        "",
        "All and composite columns give final-answer accuracy. Both counts require both predictions to be correct.",
        "",
        "|Method|All|Single|Composite|Both|General PPL ratio|Technical PPL ratio|Technical fires / 128|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in METHODS:
        scores = summary["accuracy"][key]
        name = key
        all_score = f"{scores.get('all', 0):.2%}"
        single = f"{scores.get('single', 0):.2%}"
        if key in ("handoff", "shuffled"):
            all_score = single = "-"
        line = (
            f"|{name}|{all_score}|{single}|{scores['composite']:.2%}|{scores['both']}|"
        )
        if key in ARMS:
            p = summary["prose_ratios"][key]
            line += f"{p['general']:.7f}|{p['technical']:.7f}|{int(p['technical_fire_rate'] * 128)}|"
        else:
            line += "-|-|-|"
        lines.append(line)
    lines.extend(
        [
            "",
            f"Selected dense arm is {summary['selected']}. Chaining switched donors on {summary['changed_donors']} cases and rescued {summary['rescue']} cases where no donor got both hops right.",
            "",
        ]
    )
    for arm in ("contrastive", "cosine"):
        lines.append(
            f"The {arm} router fired on {summary['prose_ratios'][arm]['task_fire_rate']:.2%} of task prompts including all counterfactual branches."
        )
    lines.append("")
    if validation:
        lines.extend(
            ["Validation results are descriptive. They cannot confirm a claim.", ""]
        )
    lines.extend(
        [
            (
                "Differences and one-sided lower bounds are in percentage points. "
                "A and C require positive bounds under both the 80-family analysis and the 40 matched pairs, plus applicable gates. "
                "B and D use only the 40 composite families."
            ),
            "",
        ]
    )
    for key, row in summary["contrasts"].items():
        line = f"- {key} difference {100 * row['delta']:+.3f} pp. Gate passed = {row['gate']}."
        if "lower" in row:
            line += f" Original lower bound {100 * row['lower']:+.3f} pp."
            if "paired_supplement" in row:
                lower = row["paired_supplement"]["lower"]
                line += f" Paired lower bound {100 * lower:+.3f} pp. Robust pass = {row['robust_pass']}."
            else:
                line += f" Pass = {row['passes']}."
        lines.append(line)
    lines.extend(
        [
            "",
            "## Single-hop accuracy by donor",
            "",
            "|Checkpoint|Python|SQL|Math|Clinical|Logic|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, values in sorted(summary["domain"].items()):
        lines.append(
            "|"
            + name
            + "|"
            + "|".join(
                f"{values[k]:.2%}"
                for k in ("Python", "SQL", "Math", "Clinical", "Logic")
            )
            + "|"
        )
    return "\n".join(lines) + "\n"
