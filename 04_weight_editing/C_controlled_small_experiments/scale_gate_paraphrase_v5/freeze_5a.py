"""Create a content-addressed development freeze without reading external outcomes."""

import json
import os
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from design import (
    CLOSED,
    COMPARISONS,
    HERE,
    LAMBDAS,
    MANIFEST,
    MODELS,
    PREFIXES,
    PRIOR,
    RECEIPT,
    RHOS,
    ROOT,
    candidates,
    closed,
    save,
    select,
    sha,
)
from inference import DRAWS, SEED, SIZES

PRIOR_SUMS = "8b0259078b51629cc819e1b5c4eb91f62d1f73104b645daa6766774351d2040f"
PRIOR_REVISION = "7357b3450b585b4b2c59931bb1040557c9e3d903"


def inventory(root: Path):
    return {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and (
            p.suffix == ".py"
            or p.name
            in {
                ".gitignore",
                "ruff.toml",
                "dev_5a_grid_results.json",
                "dev_5a_sensitivity_profile.json",
            }
        )
    }


def environment():
    return {
        "python": sys.version.split()[0],
        "threads": 6,
        "device": "cpu",
        "dtype": "float32",
        "packages": {
            p: version(p)
            for p in ("torch", "numpy", "transformers", "tokenizers", "safetensors")
        },
    }


def prior_pins():
    path = PRIOR / "SHA256SUMS"
    if sha(path) != PRIOR_SUMS:
        raise ValueError("Historical checksum inventory changed")
    return {
        name: h
        for h, name in (line.split("  ") for line in path.read_text().splitlines())
    }


def check_prior(path: Path):
    if sha(path) != prior_pins()[str(path.relative_to(ROOT))]:
        raise ValueError("Historical artifact mismatch")


def validate_evidence(arm):
    from math import exp

    labels = arm["labels"]
    assert len(labels) == 12 and len(arm["omitted_hits"]) == 12
    flips = [
        b != y and a == y
        for b, a, y in zip(arm["base_top1"], arm["full_top1"], labels, strict=True)
    ]
    assert flips == arm["flips"]
    assert [
        f and not h for f, h in zip(flips, arm["omitted_hits"], strict=True)
    ] == arm["causal"]
    assert arm["anchor_ppl"] == exp(sum(arm["nll"]) / sum(arm["tokens"]))
    c = arm["controls"]
    preserved = sum(a == b for a, b in zip(c["base"], c["edited"], strict=True))
    intrusions = sum(
        a not in labels and b in labels
        for a, b in zip(c["base"], c["edited"], strict=True)
    )
    assert (
        len(c["base"]) == 16
        and c["preservation"] == preserved / 16
        and c["rate"] == intrusions / 16
    )
    bleed = arm["cross"]
    new = total = 0
    for i, pair in zip(range(12), bleed["pairs"], strict=True):
        assert pair["i"] == i and pair["target"] == labels[i]
        assert pair["j"] == [j for j, y in enumerate(labels) if y != labels[i]]
        assert pair["full"]["top1"] == [arm["full_top1"][j] for j in pair["j"]]
        for a, b in zip(pair["full"]["top1"], pair["omit"]["top1"], strict=True):
            total += 1
            new += a == labels[i] and b != labels[i]
    assert (
        bleed["n"] == total and bleed["count"] == new and bleed["rate"] == new / total
    )


def check_grid(key, record, data, profile):
    from develop_5a import summarize

    def validate(row, route, rho, damp):
        arm = row["evidence"]
        validate_evidence(arm)
        assert len(arm["causal"]) == 12 and len(arm["relative_steps"]) == 13
        assert max(map(max, arm["relative_steps"])) <= 0.25
        assert arm["controls"]["n"] == 16 and len(arm["tokens"]) == 32
        assert arm["loeo"] == sum(arm["causal"]) / 12
        assert row == summarize(
            arm, route, rho, damp, profile["sensitivity"], data["base_dev_anchor_ppl"]
        )

    grid = record["grid"]
    for row, params in zip(grid, candidates(key), strict=True):
        validate(row, *params)
    winner = select(grid)
    if winner != record["selected"]:
        raise ValueError("Selection changed")
    if not winner["feasible"]:
        assert "late" not in record
        return winner
    row = grid[winner["grid_index"]]
    late = COMPARISONS[key]["late"]
    validate(record["late"], late, row["rho"], row["lambda"])
    return {
        **winner,
        "early": row["route"],
        "late": late,
        "rho": row["rho"],
        "lambda": row["lambda"],
        "ridge": {
            str(i): data["ridge"][str(row["lambda"])][str(i)]
            for i in sorted(set(row["route"] + late))
        },
        "development": {k: v for k, v in row.items() if k != "evidence"},
        "late_development": {
            k: v for k, v in record["late"].items() if k != "evidence"
        },
    }


def build():
    from develop_5a import GRID, PROFILE, sources

    closed()
    grid = json.loads(GRID.read_text())
    profiles = json.loads(PROFILE.read_text())
    for obj in (grid, profiles):
        assert (
            all(obj[k] == v for k, v in CLOSED.items())
            and obj["models"].keys() == MODELS.keys()
        )
    assert grid["sources"] == sources() and grid["cache_bytes"] == 0
    base_path = PRIOR / "results/dev_4c_freeze_manifest.json"
    check_prior(base_path)
    prior = json.loads(base_path.read_text())
    assert prior["prefixes"] == PREFIXES
    models = {}
    selected = {}
    for repo, cfg in MODELS.items():
        data = grid["models"][repo]
        profile = profiles["models"][repo]
        assert profile["A_terminal_subject_max_abs"] == 0
        assert (
            min(profile["terminal_last_l2"]) > 0
            and min(map(min, profile["subject_grad_l2"][:-1])) > 0
        )
        assert (
            len(profile["sensitivity"]) == cfg["depth"]
            and profile["sensitivity"][-1] == 0
        )
        baseline = prior["models"][cfg["baseline"]]
        assert (
            baseline["revision"] == cfg["small_revision"]
            and baseline["ridge_multiplier"] == cfg["ridge"]
        )
        assert (
            data["small_sha256"]["tokenizer.json"]
            == baseline["sha256"]["tokenizer.json"]
        )
        assert data["tokenizer"]["exact"] and data["covariance_tokens"] == 11520
        models[repo] = {
            **cfg,
            **{
                k: data[k]
                for k in (
                    "sha256",
                    "small_sha256",
                    "parameters",
                    "tokenizer",
                    "base_dev_anchor_ppl",
                )
            },
            "baseline_early": baseline["EarlyMidRoute"],
            "baseline_late": baseline["LateRoute"],
        }
        for key, record in data["comparisons"].items():
            assert COMPARISONS[key]["repo"] == repo
            selected[key] = check_grid(key, record, data, profile)
    assert selected.keys() == COMPARISONS.keys()
    return {
        **CLOSED,
        "cache_bytes": 0,
        "files": inventory(HERE),
        "environment": environment(),
        "sources": grid["sources"],
        "prior_commit": PRIOR_REVISION,
        "prior_checksums_sha256": PRIOR_SUMS,
        "prior_freeze_sha256": sha(base_path),
        "models": models,
        "comparisons": COMPARISONS,
        "selected": selected,
        "rho_grid": RHOS,
        "lambda_grid": LAMBDAS,
        "dev_subjects": 12,
        "dev_anchors": 32,
        "dev_controls": 16,
        "sensitivity": "Mean per-item product of subject MLP output norm and CE gradient norm. The terminal zero is for subject-only injection. A shared weight change also acts at the final token.",
        "selection": "Early candidates only. Require strict LOEO >= 0.50, anchor PPL / Base <= 1.20, control preservation >= 0.85, control intrusion and LOEO bleed each <= 0.10. Prefer new prompt flips, both-hit subjects, strict LOEO, mean sensitivity, lower PPL ratio, earlier first block, then listed order. HOLD without fallback. Late receives the same rho and lambda.",
        "prefixes": PREFIXES,
        "solver": "BoundedSubjectOptimization",
        "steps": 20,
        "relative_step": 0.15,
        "weight_cap": 0.25,
        "covariance_windows": 1024,
        "covariance_tokens": 11520,
        "refit": "Recompute live keys sequentially for full fit and every omitted subject. Keep item-local activation targets fixed.",
        "statistics": {
            "primary_size": 32,
            "separate_sizes": list(SIZES),
            "eligible_bleed_pairs": {str(k): v for k, v in SIZES.items()},
            "anchors": 64,
            "controls": 32,
            "draws": DRAWS,
            "seed_plus_size": SEED,
            "contrasts": [
                "early minus late",
                "early minus same-lineage 4C early_opt",
                "late minus same-lineage 4C late_opt",
            ],
            "alignment": "Fixed ordered subjects and two prompts each. Report retained, gained and lost hits on all and common Base misses. Also report common both-Base-miss subjects.",
            "endpoints": [
                "any_hit_subjects / n",
                "both_hit_subjects / n",
                "both_new_flip_subjects / n (both Base misses to both hits)",
                "both_new_flip_subjects on common both-Base misses",
                "new prompt flips / (2n)",
                "strict LOEO",
                "eligible bleed",
                "control preservation and intrusion",
                "anchor PPL / own Base",
            ],
            "primary_denominators": {
                "any_hit_subjects": 32,
                "both_hit_subjects": 32,
                "both_new_flip_subjects": 32,
                "new_prompt_flips": 64,
            },
            "conditional_bootstrap": "Use common Base misses only. Resample whole subjects, omit draws with zero eligible denominator and report the defined draw count. Empty support yields null.",
            "tests": "Exact two-sided McNemar for raw binary any and both hits. Paired subject-cluster percentile 95% intervals, keeping both prompts together.",
            "interpretation": "A few new hits alone do not establish general transfer.",
        },
    }


def verify(path: Path, expected: str):
    if not __debug__ or sha(path) != expected:
        raise ValueError("Require approved manifest digest and enabled assertions")
    data = json.loads(path.read_text())
    if (
        not all(data.get(k) == v for k, v in CLOSED.items())
        or data["files"] != inventory(path.parents[1])
        or data["environment"] != environment()
        or any(sha(ROOT / k) != v for k, v in data["sources"].items())
        or data["prior_checksums_sha256"] != PRIOR_SUMS
    ):
        raise ValueError("Freeze mismatch")
    prior_pins()
    return data


def authorize(confirmed: bool, expected: str, path: Path = MANIFEST):
    if not confirmed:
        raise PermissionError("Require explicit human approval")
    data = verify(path, expected)
    if not any(r["feasible"] for r in data["selected"].values()):
        raise PermissionError("All comparisons on HOLD")
    if any(path.parent.glob("eval_*")):
        raise FileExistsError("Existing evaluation output")
    fd = os.open(
        path.parent / RECEIPT.name, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600
    )
    with os.fdopen(fd, "w") as stream:
        json.dump(
            {"manifest_sha256": expected, "started_utc": datetime.now(UTC).isoformat()},
            stream,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return data


if __name__ == "__main__":
    from runtime import lock

    with lock("wave5a.lock"):
        freeze = build()
        closed()
        save(MANIFEST, freeze)
        assert verify(MANIFEST, sha(MANIFEST)) == freeze
        print(sha(MANIFEST))
