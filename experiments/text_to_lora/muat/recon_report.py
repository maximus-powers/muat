"""Benchmark tables and the prespecified benchmark-opening rule for recon runs.

Reference scores keep three sources apart: the authors' retrained GitHub
README release, the paper's SFT Table 2, and the paper's reconstruction
Table 6. The comparison table never puts adapted runs next to the reference
under one label: column 1 is the `r=8, [q_proj, v_proj]` SFT reference,
column 2 the official released-checkpoint reproduction (labelled with how it
was produced), and the remaining columns are the adapted `r=16,
[k_proj, q_proj, v_proj]` Lots-of-LoRAs reconstruction roster.

`benchmark_gate_decision` and `run_gated_benchmarks` enforce the
prespecified rule: held-out downstream benchmarks open only when the active
medium (`muat_probes`) passes its `dev` gate, and then the entire matched
roster is scored, controls whose own gates failed included.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .eval import BENCHMARK_LABELS, BENCHMARK_ORDER
from .probes import (
    MEDIUM_CONSTANT,
    MEDIUM_GTE,
    MEDIUM_MUAT_PROBES,
    MEDIUM_ORIGIN,
    MEDIUM_PASSIVE_BACKBONE,
    MEDIUM_SHUFFLED,
    TRAINED_MEDIA,
)

LABEL_EXACT_UPSTREAM = "Exact Upstream Repro"
LABEL_HF_PEFT_PORT = "HF/PEFT Port"
LABEL_HF_PEFT_SUBSAMPLE = "HF/PEFT Port (Subsample)"
ACTIVE_MEDIUM = MEDIUM_MUAT_PROBES
STATUS_OPENED = "opened_full_roster"
STATUS_SKIPPED_GATE = "skipped_active_medium_failed_dev_gate"
STATUS_SKIPPED_NOT_TRAINED = "skipped_active_medium_not_trained"
STATUS_NOT_REQUESTED = "not_requested"
MISSING_CELL = "n/a"

# Reference attribution map explicitly separating:
# 1. Authors' retrained GitHub README release (UPSTREAM_README.md lines 166-190,
#    checkpoint `trained_t2l/mistral_7b_t2l/hypermod.pt`).
# 2. Original paper SFT Table 2 (arXiv:2506.06105).
# 3. Original paper Reconstruction Table 6 (arXiv:2506.06105).
REFERENCE_SOURCE_NOTES: dict[str, str] = {
    "github_readme_retrained": (
        "Retrained Mistral-7B-Instruct-v0.2 release table from SakanaAI/"
        "text-to-lora README.md:166-190 (commit 8ba77493, checkpoint "
        "trained_t2l/mistral_7b_t2l/hypermod.pt, r=8 [q_proj, v_proj])."
    ),
    "paper_sft_table2": (
        "Original arXiv:2506.06105 Table 2 SFT-trained T2L results (distinct "
        "package versions from the retrained GitHub release)."
    ),
    "paper_recon_table6": (
        "Original arXiv:2506.06105 Table 6 reconstruction-trained T2L results "
        "(evaluated on seen/unseen oracle LoRAs and zero-shot benchmarks)."
    ),
}

# Published Mistral-7B-Instruct-v0.2 retrained GitHub release scores
# (UPSTREAM_README.md lines 166-190, commit 8ba77493).
PUBLISHED_MISTRAL_7B_METRICS: dict[str, dict[str, float]] = {
    "Mistral-7B": {
        "arc_challenge": 65.79,
        "arc_easy": 77.74,
        "boolq": 71.56,
        "gsm8k": 41.02,
        "hellaswag": 49.64,
        "openbookqa": 54.20,
        "piqa": 72.96,
        "winogrande": 45.07,
        "humaneval": 39.02,
        "mbpp": 42.61,
        "avg": 55.96,
    },
    "Mistral-7B w/ ICL": {
        "arc_challenge": 72.01,
        "arc_easy": 86.03,
        "boolq": 71.80,
        "gsm8k": 41.02,
        "hellaswag": 59.15,
        "openbookqa": 65.60,
        "piqa": 76.33,
        "winogrande": 58.09,
        "humaneval": 39.02,
        "mbpp": 41.35,
        "avg": 61.04,
    },
    "MT LoRA (eval #1)": {
        "arc_challenge": 76.54,
        "arc_easy": 89.27,
        "boolq": 85.23,
        "gsm8k": 46.47,
        "hellaswag": 67.11,
        "openbookqa": 72.40,
        "piqa": 82.81,
        "winogrande": 62.51,
        "humaneval": 39.02,
        "mbpp": 45.36,
        "avg": 66.67,
    },
    "T2L (eval #1)": {
        "arc_challenge": 77.42,
        "arc_easy": 89.20,
        "boolq": 84.62,
        "gsm8k": 44.02,
        "hellaswag": 67.08,
        "openbookqa": 75.07,
        "piqa": 82.32,
        "winogrande": 63.14,
        "humaneval": 38.62,
        "mbpp": 48.71,
        "avg": 67.02,
    },
    "T2L (eval #2)": {
        "arc_challenge": 77.42,
        "arc_easy": 89.20,
        "boolq": 84.62,
        "gsm8k": 44.20,
        "hellaswag": 67.07,
        "openbookqa": 75.07,
        "piqa": 82.32,
        "winogrande": 63.14,
        "humaneval": 38.62,
        "mbpp": 48.87,
        "avg": 67.05,
    },
}

TABLE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (
        "paper_readme_reference",
        "Paper / README Reference (r=8 SFT / T2L)",
        "reference_r8_sft",
    ),
    (
        "official_checkpoint_repro",
        "Official Released Checkpoint Repro",
        "official_r8_release",
    ),
    (MEDIUM_GTE, "Adapted T2L-Recon (GTE, A)", "adapted_r16_lol_recon"),
    (
        MEDIUM_PASSIVE_BACKBONE,
        "FLOP-Matched Passive Backbone (C)",
        "adapted_r16_lol_recon",
    ),
    (MEDIUM_MUAT_PROBES, "MUAT Behavioral Probes (B)", "adapted_r16_lol_recon"),
    (MEDIUM_SHUFFLED, "Task-Shuffled Null", "adapted_r16_lol_recon"),
    (MEDIUM_CONSTANT, "Constant Null", "adapted_r16_lol_recon"),
    (MEDIUM_ORIGIN, "Adapter-Disabled Origin", "adapted_r16_lol_recon"),
)
FULL_ROSTER: tuple[str, ...] = (*TRAINED_MEDIA, MEDIUM_ORIGIN)


def reproduction_label(backend: str, eval_limit: int) -> str:
    """`Exact Upstream Repro` only for the official vLLM path on full splits."""
    if backend == "vllm" and int(eval_limit) <= 0:
        return LABEL_EXACT_UPSTREAM
    if int(eval_limit) > 0:
        return LABEL_HF_PEFT_SUBSAMPLE
    return LABEL_HF_PEFT_PORT


def build_recon_comparison_table(
    *,
    official_repro: Mapping[str, float] | None = None,
    official_label: str | None = None,
    adapted: Mapping[str, Mapping[str, float]] | None = None,
    split_role: str | None = None,
    published_row: str = "T2L (eval #1)",
    benchmarks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Reference, official repro, and adapted roster in separate columns.

    When `benchmarks` is a proper subset of the 10-task suite, only those
    benchmark rows are rendered and the 10-task `AVG` row is omitted so a
    single-benchmark score is never juxtaposed with a 10-task average.
    """
    adapted = adapted or {}
    if benchmarks is None:
        active = BENCHMARK_ORDER
    else:
        wanted = set(benchmarks)
        active = tuple(b for b in BENCHMARK_ORDER if b in wanted)
    include_avg = set(active) == set(BENCHMARK_ORDER)
    row_keys: tuple[str, ...] = (*active, "avg") if include_avg else active

    values: dict[str, Mapping[str, float]] = {
        "paper_readme_reference": PUBLISHED_MISTRAL_7B_METRICS[published_row],
        "official_checkpoint_repro": official_repro or {},
        **{m: adapted.get(m) or {} for m in FULL_ROSTER},
    }

    def _fmt(mapping: Mapping[str, float], key: str) -> str:
        val = mapping.get(key)
        return f"{val:.2f}" if isinstance(val, (int, float)) else MISSING_CELL

    header = "| Benchmark | " + " | ".join(t for _, t, _ in TABLE_COLUMNS) + " |"
    lines = [header, "|---|" + "---:|" * len(TABLE_COLUMNS)]
    rows: list[dict[str, Any]] = []
    for bench in row_keys:
        label = "AVG" if bench == "avg" else BENCHMARK_LABELS[bench]
        row: dict[str, Any] = {"benchmark": bench, "label": label}
        for key, _, _ in TABLE_COLUMNS:
            val = values[key].get(bench)
            row[key] = float(val) if isinstance(val, (int, float)) else None
        rows.append(row)
        cells = [_fmt(values[key], bench) for key, _, _ in TABLE_COLUMNS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return {
        "published_reference_row": published_row,
        "reference_sources": REFERENCE_SOURCE_NOTES,
        "benchmarks": list(active),
        "includes_full_suite_avg": include_avg,
        "columns": [
            {"key": k, "title": t, "group": g} for k, t, g in TABLE_COLUMNS
        ],
        "official_repro_label": official_label if official_repro else None,
        "adapted_split_role": split_role,
        "rows": rows,
        "markdown": "\n".join(lines),
    }


def load_official_repro_receipt(path: Path | None) -> tuple[dict | None, str | None]:
    """`(scores, label)` from an `eval_published_summary.json`, if present."""
    if path is None or not Path(path).is_file():
        return None, None
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    scores = doc.get("released_t2l")
    label = doc.get("reproduction_label")
    if not isinstance(scores, Mapping) or not label:
        raise ValueError(f"{path} is not an eval-published summary receipt.")
    return dict(scores), str(label)


def benchmark_gate_decision(
    gate_passed: Mapping[str, bool], *, requested: bool
) -> dict[str, Any]:
    """Prespecified rule: open benchmarks only if the active medium passed dev."""
    if not requested:
        return {"open": False, "status": STATUS_NOT_REQUESTED}
    if ACTIVE_MEDIUM not in gate_passed:
        return {"open": False, "status": STATUS_SKIPPED_NOT_TRAINED}
    if not bool(gate_passed[ACTIVE_MEDIUM]):
        return {"open": False, "status": STATUS_SKIPPED_GATE}
    missing = [m for m in TRAINED_MEDIA if m not in gate_passed]
    if missing:
        raise ValueError(f"Benchmarks need the full matched roster; missing {missing}")
    return {"open": True, "status": STATUS_OPENED}


def run_gated_benchmarks(
    gate_passed: Mapping[str, bool],
    *,
    requested: bool,
    score_medium: Callable[[str], Mapping[str, Any]],
    persist: Callable[[str, Mapping[str, Any]], None],
    media: Sequence[str] = FULL_ROSTER,
) -> dict[str, Any]:
    """Apply the rule, then score every roster member (origin included)."""
    decision = benchmark_gate_decision(gate_passed, requested=requested)
    out: dict[str, Any] = {
        "benchmark_status": decision["status"],
        "benchmarks_opened": decision["open"],
        "gate_passed": dict(gate_passed),
        "benchmark_scores": {},
    }
    persist("benchmark_decision", out)
    if not decision["open"]:
        return out
    for medium in media:
        suite = score_medium(medium)
        persist(medium, suite)
        out["benchmark_scores"][medium] = dict(suite["scores"])
    persist("benchmark_decision", out)
    return out
