"""Derive the open comparison table and paired changes from bound inputs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from score_frozen import SUITES, verify

Row = dict[str, Any]


def counts(row: Row) -> list[int]:
    return [row["items"][key]["count"] for key in SUITES]


def line(arm: str, row: Row) -> str:
    keep = row["retention"]
    columns = [
        arm,
        *map(str, counts(row)),
        str(round(128 * keep["eos_rate"])),
        f"{100 * keep['repetition_rate']:.3f}",
        f"{keep['ppl']:.3f}",
    ]
    if "routing" in row:
        r = row["routing"]
        columns.extend(
            [
                f"{max(0.0, r['mi_nats']):.5f}",
                f"{100 * r['churn']:.3f}",
                f"{r['active_expert_flops'] / 1e6:.3f}",
                f"{r['dialogue_active_flops'] / 1e6:.3f}",
            ]
        )
    else:
        columns.extend(["n/a", "n/a", "0", "0"])
    return "| " + " | ".join(columns) + " |"


def paired(results: dict[str, Row]) -> list[str]:
    """Average within receiver and width, over all levels of the other factors."""
    pairs = [
        ("high", "uniform", 2),
        ("high", "low", 2),
        ("high", "4401", 2),
        ("high", "4402", 2),
        ("high", "4403", 2),
        ("live", "independent", 3),
        ("momentum", "live", 3),
        ("sink", "fixed", 4),
        ("sink", "random", 4),
    ]
    output = [
        "## Paired open differences",
        "",
        "Each entry is the mean change in the number correct out of 24,",
        "computed as the first level minus the second. Average across every",
        "combination of the two remaining factors within receiver and width.",
        "Cells reuse the same prompts. They are dependent observations.",
        "",
        "| Receiver | Width | Contrast | Pairs | MATH | GSM | ARC | IF | HE+ | MB+ |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b, index in pairs:
        grouped: dict[tuple[str, str], list[list[int]]] = defaultdict(list)
        for key, row in results.items():
            parts = key.split("-")
            if len(parts) != 5 or parts[index] != a:
                continue
            parts[index] = b
            other = results["-".join(parts)]
            grouped[(parts[0], parts[1])].append(
                [x - y for x, y in zip(counts(row), counts(other), strict=True)]
            )
        for (size, width), deltas in sorted(grouped.items()):
            cells = [
                size,
                width,
                f"{a} - {b}",
                str(len(deltas)),
                *(f"{mean(x):+.2f}" for x in zip(*deltas, strict=True)),
            ]
            output.append("| " + " | ".join(cells) + " |")
    return output


def summary(results: dict[str, Row]) -> list[str]:
    rows = {key: v for key, v in results.items() if "routing" in v}
    sink = [v["routing"] for key, v in rows.items() if key.endswith("-sink")]
    ordered = sum(v["active_expert_flops"] > v["dialogue_active_flops"] for v in sink)
    passed = sum(v["selection"]["state"] for v in rows.values())
    output = [
        "## Aggregate open measurements",
        "",
        "The two-class router spent more nonzero expert FLOPs on selection",
        f"tokens than on calibration dialogue in {ordered} of {len(sink)} checkpoints.",
        f"The development controller retained the full update in {passed} of {len(rows)}",
        "conditions. The table includes every condition, including vetoes.",
        "",
        "Each row averages over the other two factors and both widths at the",
        "same receiver size. Accuracy pools six equally sized suites. It is",
        "descriptive and gives no correction for multiple comparisons.",
        "Select and chat count millions of nonzero expert FLOPs per token.",
        "",
        "| Receiver | Factor | Level | Rows | Accuracy % | MI (nats) | Churn % | Select | Chat |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for receiver in ("1.5B", "3B"):
        for axis, factor in enumerate(("Placement", "Router", "Compute"), 2):
            grouped: dict[str, list[Row]] = defaultdict(list)
            for key, row in rows.items():
                parts = key.split("-")
                if parts[0] == receiver:
                    grouped[parts[axis]].append(row)
            for level, group in sorted(grouped.items()):
                route = [v["routing"] for v in group]
                acc = 100 * mean(sum(counts(v)) for v in group) / 144
                mi = mean(v["mi_nats"] for v in route)
                churn = 100 * mean(v["churn"] for v in route)
                sel = mean(v["active_expert_flops"] for v in route) / 1e6
                chat = mean(v["dialogue_active_flops"] for v in route) / 1e6
                output.append(
                    f"| {receiver} | {factor} | {level} | {len(group)} | {acc:.2f} | {mi:.5f} | {churn:.2f} | {sel:.2f} | {chat:.2f} |"
                )
    return [*output, ""]


def report(root: Path) -> str:
    dev, freeze, binding = verify(root)
    results = dev["results"]
    ready = dev["status"] == "frozen"
    output = [
        "# Placement and routing on the open panels",
        "",
        f"{'Complete' if ready else 'Incomplete'} development comparison with {len(results) - 2} of 216 circuit conditions",
        "and two stock receivers. **Stage 2 remains sealed.** No reserved",
        "scores or worker outputs enter this report.",
        "",
        "## Stock check",
        "",
        "The initial 1.5B IFEval result is 8/24 (33.33%). Its 3.5 standard",
        "error floor is 33.68%. This fails the prespecified check. The other",
        "11 reference cells pass. In a separate 64-prompt diagnostic, the",
        "1.5B and 3B models score 23/64 and 33/64. The original panel stays",
        "in every comparison. Treat all differences as exploratory.",
        "",
        "## Checkpoints and activity",
        "",
        "CPU tensor inspection covered all 72 exports. All receiver tensors",
        "matched the prescribed dense or shared path, every sink was zero,",
        "and every real expert had nonzero gate, up and down projections.",
        "Every recorded fit token activated eight real experts. The same",
        "pattern did not carry over to the selection bank. For example, the",
        "1.5B, width 256, high-placement live sink router used 0.83 million",
        "nonzero expert FLOPs per selection token and 11.75 million per",
        "calibration dialogue token. This reverses the intended ordering.",
        "",
        "| Receiver | Atom width | Expert bytes per checkpoint | Checkpoints |",
        "|---|---:|---:|---:|",
        "| 1.5B | 256 | 1,585,446,912 | 18 |",
        "| 1.5B | 512 | 3,170,893,824 | 18 |",
        "| 3B | 256 | 2,717,908,992 | 18 |",
        "| 3B | 512 | 5,435,817,984 | 18 |",
        "",
        *(summary(results) if ready else []),
        "## Item counts and routing",
        "",
        "Read each circuit name as receiver, atom width, placement, routing",
        "and compute policy. Numeric placements are seeded random masks.",
        "MATH-500, GSM8K, ARC-Challenge, strict IFEval, HumanEval+ and MBPP+",
        "each have 24 items. Code successes require both base and extended",
        "passes for the same task. EOS counts natural stops out of 128.",
        "Rep is duplicate token four-grams in percent. PPL uses prose.",
        "MI is adjacent-depth mutual information in nats. Churn is a percent.",
        "Values slightly below zero due to entropy subtraction display as zero.",
        "The manifest keeps unrounded values.",
        "Select and chat are millions of incremental nonzero expert FLOPs",
        "per token on selection trajectories and calibration prompts.",
        "",
        "| Arm | MATH | GSM | ARC | IF | HE+ | MB+ | EOS | Rep | PPL | MI | Churn | Select | Chat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(line(key, results[key]) for key in ("1.5B", "3B")),
        *(
            line(k, row)
            for k, row in sorted(results.items())
            if k not in ("1.5B", "3B")
        ),
        "",
    ]
    if ready:
        output.extend([*paired(results), ""])
    output.extend(
        [
            "## Limitations",
            "",
            "One canary pair per suite can miss memorization. Rare-template",
            "sampling limits generalization. Non-benchmark reasoning traces are",
            "short, and the fitted gates can send most unseen reasoning tokens to",
            "sinks. Stored expert capacity does not measure actual use. Matching",
            "expected dialogue activity does not ensure matched activity on every",
            "suite. No timing or general capability claim follows from these data.",
            "",
            "Under Transformers 4.57.6 and CPU PyTorch 2.8.0 the package's two",
            "small native export tests passed the 1e-6 logit tolerance and failed",
            "the additional exact equality assertion. Maximum absolute FP32",
            "errors were 1.4901161193847656e-08 and 1.6763806343078613e-08.",
            "The workspace checks passed under Transformers 5.27.1. Tensor",
            "checks and successful native inference do not establish bitwise",
            "logit equality across runtimes.",
            "",
            "## Verification",
            "",
            f"- Development manifest SHA-256 `{freeze}`",
            f"- Scorer binding SHA-256 `{binding}`",
            "",
        ]
    )
    return "\n".join(output)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    (folder / "RESULTS.md").write_text(report(folder))
