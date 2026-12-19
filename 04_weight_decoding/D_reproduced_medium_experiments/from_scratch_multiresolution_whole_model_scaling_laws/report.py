"""Render unrounded counts and descriptive summaries from verified measurements."""

from __future__ import annotations

import json
from pathlib import Path

from metrics import ARMS, SUITES, Row
from design import ROSTER
from validation import PEAKS


def table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def full_report(data: Row) -> str:
    rows = []
    for key in ("smollm", "falcon", "qwen", "phi"):
        item = data["teachers"][key]
        rows.append(
            [
                item["repo"],
                str(item["source_width"]),
                str(item["layers"]),
                f"{item['native_ppl']:.2f}",
                f"{item['energy']:.2%}",
                f"{item['transformers_ppl']:,.2f}",
                f"{item['projected_ppl']:,.2f}",
            ]
        )
    teachers = table(
        [
            "Fit checkpoint",
            "Width",
            "Layers",
            "Native PPL",
            "Energy retained",
            "Projected PPL (Transformers)",
            "Projected PPL (vLLM)",
        ],
        rows,
    )
    blank = data["models"]["full1536-blank"]
    prose = blank["retention"]

    def score(task: str) -> str:
        return f"{blank[task]['correct']}/{blank[task]['n']}"

    tasks = table(
        [
            "MMLU-Pro",
            "BBH",
            "Minerva",
            "GSM8K",
            "IFEval",
            "MATH-500",
            "HumanEval+",
            "MBPP+",
        ],
        [[score(k) for k in SUITES]],
    )
    return f"""## Width 1,536 before mixing

**None of the four projected teachers passed the required PPL below 25.**
All four source checkpoints passed on the same 128 WikiText-2 suffixes.
Each source used its own tokenizer. The projected checkpoints used the
same 13,854 scored tokens as the original development panel.

{teachers}

Energy measures the fraction of squared length retained on normalized
calibration activations. It did not predict whether the projected model
could continue prose. Even Qwen, which shared the evaluation tokenizer,
lost fluency. The projection also changed the attention layout and rotary
frequencies. These results do not isolate the cause of the loss.

### Independent blank

The 16-layer random control has {blank["parameters"]:,} parameters. It scored
**{prose["ppl"]:,.2f} PPL**, stopped naturally on {prose["eos_count"]}/128 prompts and recovered
{sum(blank["induction"].values())}/32 induction tokens across eight offsets. It answered {score("primary")} primary items.

{tasks}

### What remains unmeasured

The teacher prerequisite stopped the naive average, static transport,
four-sweep compiler, code, math, mean and two blind transfers before
mixing. There are no sweep residuals, specialization scores, similarity
peaks, deletion shares or certificates for those candidates. The
experiment cannot establish whether transport or the compiler works.

The two Validation fingerprints share one component outside Fit. The
math input is a reasoning proxy. Both recurrent fingerprints are held
out. All eight masks assigned zero weight to excluded addresses. This
checks routing only. The four teacher checkpoints do not cover the
20 operator lineages. GSM8K admits no retrieved donor and MBPP+ admits
one lineage. Confirmation remains closed.

## Earlier width-64 and width-1,024 cohorts

"""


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
        [[a, *[score(a, t) for t in SUITES]] for a in [*ROSTER, *ARMS] if a in models],
    )
    fluency = []
    for name in [*ROSTER, *ARMS]:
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
    diagnostics = table(
        [
            "Print",
            "Primary",
            "Variance at output",
            "CUDA peak (MiB)",
            "Raw",
            "Aligned",
            "Gauge",
            "All below 0.9999",
        ],
        [
            [
                name,
                score(name, "primary"),
                f"{m['variance'][-1]:.6g}",
                f"{m['peak_cuda'] / 2**20:.1f}" if "peak_cuda" in m else "-",
                *[f"{m['audit'][k]:.9f}" for k in PEAKS],
                "yes" if m["audit"]["below_limit"] else "no",
            ]
            for name in ROSTER
            for m in (models[name],)
        ],
    )
    slopes = table(
        ["Axis", "Points", "Slope", "R squared"],
        [
            [
                key,
                str(len(row["x"])),
                f"{row['slope']:.7f}",
                f"{row['r_squared']:.5f}" if row["r_squared"] is not None else "-",
            ]
            for key, row in sorted(board["scaling"].items())
        ],
    )
    flip = table(
        ["Target", "Code", "Math"],
        [
            [key, f"{r['code']}/24", f"{r['math']}/26"]
            for key, r in sorted(board["contrasts"].items())
        ],
    )
    closed = models["closed"]
    stops = sum(models[n]["retention"]["eos_count"] for n in ROSTER)
    hits = sum(sum(models[n]["induction"].values()) for n in ROSTER)
    lineages = closed["audit"]["shares"]
    series = [models[a]["retention"]["ppl"] for a in board["scaling"]["probes"]["arms"]]
    repeated = sum(models[n].get("distinct_summaries") == 1 for n in ROSTER)
    below = sum(models[n]["audit"]["below_limit"] for n in ROSTER)
    totals = {
        t: sum(models[n][t]["correct"] for n in ROSTER if t in models[n])
        for t in SUITES
    }
    return f"""# Whole-model development results

**Development measurements frozen. Certification failed. Confirmation closed.**

{full_report(board["full1536"]) if "full1536" in board else ""}The full-probe 16-layer circuit answered {score("closed", "primary")} primary items.
Its perplexity was {closed["retention"]["ppl"]:,.2f}, compared with
{models["matched-blank"]["retention"]["ppl"]:,.2f} for the width-matched blank.
Across {len(ROSTER)} new prints, {stops} of {128 * len(ROSTER)} continuations stopped naturally
and {hits} of {32 * len(ROSTER)} induction trials recovered the next token.
These panels give no evidence of fluent whole-model synthesis.

All correct answers across the new prints came from BBH ({totals["leaderboard_bbh"]})
and IFEval ({totals["ifeval"]}). Neither the uniformity of the other scores nor
the small differences on these two tasks support a claim of transfer.
Development questions recur across prints, so the pooled counts are
descriptive. The two Mamba fingerprints yielded {score("blind-1.4b", "primary")} and {score("blind-2.8b", "primary")}.
The constant mean scored {score("neural-mean", "primary")} and the matched blank scored
{score("matched-blank", "primary")}.

## Scaling on the open panel

Each slope fits log prose perplexity to log axis value by ordinary least
squares. Every series includes the same full-probe, 16-layer, 115,060-Fit
anchor. Single-seed coefficients describe these points only. No exponent
is extrapolated.

The five probe budgets span only {max(series) - min(series):.2f} perplexity points.
For {repeated} closed-loop prints, the four recorded sweeps had identical
layer second moments and EOS norms within each print. The extra
passes provide no evidence of further improvement. The 80-layer
print reached {models["depth-80"]["retention"]["ppl"]:,.2f} perplexity. At depth 96 it was
{models["depth-96"]["retention"]["ppl"]:,.2f}. Output variance grew from
{closed["variance"][-1]:.2f} at depth 16 to {models["depth-96"]["variance"][-1]:.2f} at depth 96.
The larger Fit cohorts did not consistently reduce perplexity.

{slopes}

## Fingerprint contrasts

The code total pools HumanEval+ and auxiliary MBPP+. Math pools
MATH-500 and Minerva. A flip requires both strict directional wins.
The recorded outcome is {"a flip" if board["flip"] else "no flip"}.

{flip}

## Audits and residuals

The primary column pools MMLU-Pro, BBH, Minerva, IFEval, MATH-500 and
HumanEval+. CUDA peak covers the streaming print, including resident
tensors. Variance averages the last residual across coordinates after
taking sample variance across 128 token positions, before bfloat16 export.
Similarity compares exported weights with four projected Fit teachers.
Each column gives the largest observed score. The strict threshold also
applies to normalization gains. An above-threshold gain is a gate failure
and does not by itself identify a copied trunk. Of the {len(ROSTER)} new prints,
{below} passed all three projected similarity thresholds.

{diagnostics}

The full-probe print used {len(lineages)} operator lineages. Their direct
block-deletion shares ranged from {min(lineages.values()):.3%} to {max(lineages.values()):.3%}.
The package rejected the retrieved prints because the projected teacher
inventory does not contain all operator ancestors. The three peaks for
those prints use the same package comparisons against the available
teachers only. Deletion shares measure changes to weights. They cannot
establish benchmark benefit. See [scoreboard.json](scoreboard.json)
for per-lineage values and [development.json.gz](development.json.gz)
for the corresponding deletion hashes.

The initial screen used a synthetic target label for the non-Mamba
prints. Repeating the package audit with the actual Atlas component
of the code and math fingerprints rejected all {len(board["target_conflicts"])} affected prints,
including the neural contrasts. This component occurs among the
projected teachers and in every retrieved operator bank. No synthetic
label establishes target independence. The two blind Mamba components
were absent from both sets.

## Upstream tasks

Entries are correct items over scored items. A dash indicates an unscored
cell. Retrieval arms exclude GSM8K. Code scores require both
the base and additional tests. Each contrast uses the same task IDs.
The first 24 rows use width 64. The final 20 rows are the original
width-1024 controls. The blind and Mamba rows score the printed Transformers.
GHN-3 and P-Diff are language-model adaptations of upstream modules.

{native}

## Generation

Each retention record uses 128 passages and 13,854 suffix tokens.
Repetition is the mean fraction of repeated token four-grams.
Recall counts successful next-token retrievals at eight offsets.
See [scoreboard.json](scoreboard.json) for unrounded values and
offset-specific results.

{rows}

## Original recurrent controls

Entropy is in nats. Both models see the same 128 prompt strings through
their own tokenizers. The printed weights were measured before conversion.

{entropy}

## Original lexical diagnostic

One fixed dense print supplies all embedding and output rows. The
accumulator holds 8,396,800 bytes of sufficient statistics.

{lex}

## Coverage

The maximum observed process overlap was {board["development_peak"]} for the new GPU work
and {board["peak_overlapping_jobs"]} for the original controls.
Counts are based on the logged process start and finish times.
Checkpoint digests and per-suite eligible lineage counts are in the
machine-readable scoreboard.
"""


if __name__ == "__main__":
    print(results(json.loads(Path("scoreboard.json").read_bytes())), end="")
