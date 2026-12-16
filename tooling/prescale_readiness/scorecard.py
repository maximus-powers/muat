"""Read sealed results without rerunning selection, scoring or training."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from .paths import study_path
from .resource_extrapolator import Receipt, project

Record = dict[str, Any]
REVISION = "2f55e32047bd8a7cd679f78378daa5ca8f84c63b"
B1 = (
    "02_behavioral_fingerprinting/E_empirical_large_experiments/"
    "probe_saturation/study_summary.json"
)
A1 = (
    "03_weight_decoding/E_empirical_large_experiments/"
    "from_scratch_bakeoff/study_summary.json"
)
INPUTS = {
    B1: "f981a779dafc677395b104c1f3fda02709c06da5ebab72187f0c87cb2c11637b",
    A1: "1df7f767705f2452e78d96721551ff08fdc9d9203ad257eecbebc5dda7c5634a",
}
REFERENCES = {
    "separation": "Paper 1 (6676e5fe), Proposition 1",
    "ball": "Paper 1 (6676e5fe), Section 6, Theorem 2",
}
FUNCTIONAL = (
    "SANE-ChunkParallel",
    "RPG-LayerAutoregressive",
    "RPG-RecurrentStateOnly",
    "GHN3-GraphConditioned",
    "OperatorBasis-Parallel",
    "PDiff-FunctionalFlow",
)


def assess(b1: Record, a1: Record) -> list[Record]:
    """Apply retrospective gates to the frozen endpoint and validation selection."""
    rows = []
    for cohort in ("full", "parent_deduplicated"):
        data = b1[cohort]
        cv = data["cv"]
        r2, p = cv["grouped_r2"][data["ks"].index(512)], cv["p"]
        rows.append(
            {
                "study": "B1",
                "cohort": cohort,
                "probes": 512,
                "r2": r2,
                "p": p,
                "permutations": cv["permutation_count"],
                "representative_r2": cv["representative_r2"],
                "original_verdict": data["verdict"],
                "status": "PASS" if r2 > 0 and p < 0.01 else "BLOCK",
            }
        )
    methods = a1["methods"]
    selected = min(FUNCTIONAL, key=lambda m: methods[m]["selection"]["validation_kl"])

    def kl(name: str, split: str = "residual_unseen") -> float:
        return float(methods[name]["metrics"][split]["kl"])

    zero = kl("Origin-ZeroBase")
    functional = {m: kl(m) for m in FUNCTIONAL}
    rows.append(
        {
            "study": "A1",
            "split": "Split 2, residual unseen",
            "selected": selected,
            "split1_kl": kl(selected, "split1"),
            "split1_zero_kl": kl("Origin-ZeroBase", "split1"),
            "selected_kl": kl(selected),
            "zero_kl": zero,
            "excess_kl": kl(selected) - zero,
            "functional_kl": functional,
            "functional_wins": sum(value < zero for value in functional.values()),
            "weight_mse_kl": kl("PDiff-WeightMSEFlow"),
            "status": "PASS" if kl(selected) < zero else "BLOCK",
        }
    )
    return rows


def _resource_backtest(a1: Record) -> Record:
    receipts = sorted(
        (
            Receipt(r["capacity"], r["rss_peak"], 1 / r["median_seconds"])
            for r in a1["synthetic_memory"]
        ),
        key=lambda r: r.scale,
    )
    held = receipts[-1]
    fit = project(receipts[:-1], held.scale, None, None)
    return {
        "target_capacity": held.scale,
        "fit_count": len(receipts) - 1,
        "predicted_rss_mib": round(fit.peak_bytes / 2**20, 2),
        "observed_rss_mib": round(held.peak_bytes / 2**20, 2),
        "predicted_steps_per_second": round(fit.throughput, 4),
        "observed_steps_per_second": round(held.throughput, 4),
    }


def wave0(root: Path) -> Record:
    """Fail closed if either source differs from the sealed Wave-0 snapshot."""
    studies = []
    for path, digest in INPUTS.items():
        content = (root / study_path(path)).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Wave-0 input digest mismatch for {path}")
        studies.append(json.loads(content))
    b1, a1 = studies
    return {
        "revision": REVISION,
        "inputs": INPUTS,
        "references": REFERENCES,
        "checks": assess(b1, a1),
        "resource_backtest": _resource_backtest(a1),
    }


def markdown(card: Record) -> str:
    """Render decisions separately from descriptive controls and projections."""
    full, dedup, a = card["checks"]
    resource = card["resource_backtest"]
    lines = [
        "# Wave-0 retrospective scorecard",
        "",
        f"Source revision `{card['revision']}`.",
        "These retrospective checks leave the original study decisions unchanged.",
        "",
        "| Study | Gate | Evidence | Decision |",
        "| --- | --- | --- | --- |",
    ]
    for cohort, row in (("full", full), ("deduplicated", dedup)):
        lines.append(
            f"| B1 {cohort} | LOFO transfer | R² {row['r2']:.5f}, "
            f"p {row['p']:.5f} | {row['status']} |"
        )
    lines.extend(
        [
            (
                f"| A1 | Split 2 calibration | KL {a['selected_kl']:.5f} vs "
                f"{a['zero_kl']:.5f} | {a['status']} |"
            ),
            "",
            "## Transfer at 512 probes",
            "",
            "Leave-one-family-out (LOFO) requires grouped R² > 0 and p < 0.01.",
            "Both cohorts lost to the training-fold mean. The study's saturation",
            f"verdict was {full['original_verdict']} in both cohorts. The reported p",
            "values use one representative per parent and 1,000 within-tercile",
            (
                "permutations. The full cohort's representative R² was "
                f"{full['representative_r2']:.5f}."
            ),
            "",
            "## Calibration on the unseen residual layout",
            "",
            f"Validation selected {a['selected']}. On Split 1 its KL was",
            f"{a['split1_kl']:.5f} against {a['split1_zero_kl']:.5f} for zero weights.",
            "On Split 2 with unseen classes, the selected decoder had to beat",
            f"zero weights. Its excess KL was {a['excess_kl']:+.5f} nats per image.",
            f"Of the six functional arms, {a['functional_wins']} beat zero weights.",
            f"The separate weight-regression arm scored {a['weight_mse_kl']:.5f}.",
            "KL measures distribution mismatch. It does not isolate its cause.",
            "",
            "## Resource backtest",
            "",
            "Five synthetic runs predicted the sixth at 256 million parameters.",
            (
                f"Predicted RSS was {resource['predicted_rss_mib']:.2f} MiB against "
                f"{resource['observed_rss_mib']:.2f} MiB observed."
            ),
            (
                f"Throughput {resource['predicted_steps_per_second']:.4f} predicted "
                f"and {resource['observed_steps_per_second']:.4f} observed steps/s."
            ),
            "No hardware budget was specified for this comparison.",
            "",
            "## Scope",
            "",
            "The finite diagnostics draw on Paper 1 (6676e5fe), Proposition 1 and",
            "Section 6, Theorem 2. Neither result certifies these empirical checks.",
            "Unscored gates remain open. The JSON report records input hashes.",
        ]
    )
    return "\n".join(lines) + "\n"
