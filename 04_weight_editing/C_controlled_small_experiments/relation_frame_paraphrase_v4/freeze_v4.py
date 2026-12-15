"""Bind development evidence, the scoring program and the comparison protocol."""

import json
import os
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from develop import CHECKS, DEV, sources
from experiment import ARMS, DIVERSE, PREFIX, feasible
from frame_screen import screen
from runtime_v4 import (
    HERE,
    HISTORY,
    OLD_FREEZE,
    OLD_GRID,
    PRIOR,
    RESULTS,
    ROOT,
    prior,
    settings,
    sha,
    write,
)

MANIFEST = RESULTS / "dev_4d_freeze_manifest.json"
RECEIPT = RESULTS / "unseal_4d_start_receipt.json"
SIZES = {8: 56, 16: 224, 32: 896}
SEED = 119
DRAWS = 10_000
PACKAGE = ROOT / "04_weight_editing/weight-editing/src/weight_editing"


def inputs() -> dict:
    paths = [OLD_FREEZE, OLD_GRID, CHECKS, DEV, HERE / ".gitignore"]
    paths.extend(HERE.rglob("*.py"))
    for folder, modules in (
        (PRIOR, "protocol_v3 routing checkpoints measure stats_v3"),
        (prior.PRIOR, "contexts covariance edits hill_protocol"),
        (prior.OLD, "models editing scoring"),
        (
            PACKAGE,
            "__init__ context_damped_multiblock multiblock_allocator loeo_attribution",
        ),
    ):
        paths.extend(folder / f"{name}.py" for name in modules.split())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def build() -> dict:
    old = settings()
    dev = json.loads(DEV.read_text())
    checks = json.loads(CHECKS.read_text())
    history = json.loads(OLD_GRID.read_text())["models"]
    if (
        dev["development_code"] != sources()
        or checks["screen"] != screen()
        or dev["models"].keys() != checks["models"].keys()
        or dev["models"].keys() != old["models"].keys()
    ):
        raise ValueError("Inconsistent development inputs")
    models = {}
    for repo, cfg in old["models"].items():
        data = dev["models"][repo]
        arms = data["arms"]
        ref = history[repo]["arms"]["early_opt"]
        check = checks["models"][repo]
        if (
            any(arms[PREFIX][key] != value for key, value in ref.items())
            or set(arms) != set(ARMS)
            or len(check["items"]) != 12
            or max(check["max_key_difference"], check["max_budget_difference"]) > 1e-6
        ):
            raise ValueError("Control replay or invariance failure")
        route = cfg["EarlyMidRoute"]
        gates = {key: feasible(row, data["base_ppl"]) for key, row in arms.items()}
        for key, row in arms.items():
            if (
                row["feasible"] != gates[key]
                or row["cross"]["n"] != 124
                or row["controls"]["n"] != 16
                or len(row["causal"]) != 12
                or len(row["tokens"]) != 32
                or len(row["relative_steps"]) != 13
            ):
                raise ValueError("Development gate or panel mismatch")
        models[repo] = {
            **{
                k: cfg[k]
                for k in (
                    "revision",
                    "sha256",
                    "EarlyMidRoute",
                    "rho",
                    "lambda",
                    "ridge_multiplier",
                )
            },
            "ridge": {str(i): cfg["ridge"][str(i)] for i in route},
            "feasible": gates[DIVERSE],
            "feasible_by_arm": gates,
            "costs": check["costs"],
        }
    return {
        "study_version": "0.5.2",
        "evaluation_subjects_opened": False,
        "evaluation_anchors_opened": False,
        "evaluation_controls_opened": False,
        "scope_of_opened_flags": "The development program did not construct or score evaluation panels. These flags do not certify source blindness.",
        "source_level_seal_intact": False,
        "source_exposure": {
            "subject_names_partially_visible": True,
            "control_names_visible": 32,
            "details": "Source inspection displayed the first line of subject names and the control name definitions. No evaluation outcomes were read. No evaluation examples were used for fitting or screening.",
        },
        "evaluation_scored": False,
        "inputs_sha256": inputs(),
        "models": models,
        "environment": {
            "device": "cpu",
            "dtype": "float32",
            "threads": 4,
            "python": sys.version.split()[0],
            "packages": {
                name: version(name)
                for name in (
                    "torch",
                    "numpy",
                    "safetensors",
                    "transformers",
                    "tokenizers",
                )
            },
        },
        "prefixes": old["prefixes"],
        "frames": checks["screen"],
        "arms": {
            PREFIX: [" is"] * 6,
            DIVERSE: [" is", *checks["screen"]["new_endings"]],
        },
        "optimization": old["optimization"],
        "context_count": 6,
        "solver": "4C bounded subject optimization, mean Base subject norm budget, sequential live keys and rounded weight replay. Full fit and all single omissions.",
        "covariance_windows": 1024,
        "covariance_tokens": 11520,
        "weight_cap": 0.25,
        "gates": {
            "strict_loeo_min": 0.50,
            "anchor_ppl_ratio_max": 1.20,
            "preservation_min": 0.85,
            "control_intrusion_max": 0.10,
            "cross_intrusion_max": 0.10,
        },
        "statistics": {
            "lead": "Per model at 32 edits, SuffixDiverse-6Frame minus PrefixOnly-1Frame in Base-miss to target top-1 paraphrase flip rate.",
            "primary_size": 32,
            "separate_sizes": list(SIZES),
            "cross_pairs": {str(k): n for k, n in SIZES.items()},
            "cross_metric": "Incremental top-1 intrusions for distinct target pairs, full versus omission. Also log probability and rank shifts.",
            "controls": "32 unedited prompts, KL(Base || edited), top-1 preservation and new edited-color intrusions.",
            "bootstrap": "Paired subject clusters with both paraphrases. Independently resample 64 paired anchors for token-weighted PPL ratio and difference. Percentile 95% intervals.",
            "draws": DRAWS,
            "seed_plus_size": SEED,
            "mcnemar": "Two-sided exact, any and both raw paraphrase hits per subject.",
            "external": {
                "commit": HISTORY,
                "arm": "early_opt",
                "paired_against": list(ARMS),
            },
        },
    }


def verify(path: Path, expected: str) -> dict:
    if not __debug__ or sha(path) != expected:
        raise ValueError("Enabled assertions and exact freeze digest required")
    frozen = json.loads(path.read_text())
    if frozen != build():
        raise ValueError("Changed protocol, environment, inputs or evidence")
    return frozen


def authorize(confirmed: bool, expected: str, path: Path = MANIFEST) -> dict:
    if not confirmed:
        raise PermissionError("Explicit confirmation required")
    frozen = verify(path, expected)
    if any(path.parent.glob("eval_*")):
        raise FileExistsError("Prior evaluation output")
    fd = os.open(
        path.with_name(RECEIPT.name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(fd, "w") as stream:
        json.dump(
            {"manifest_sha256": expected, "started_utc": datetime.now(UTC).isoformat()},
            stream,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return frozen


if __name__ == "__main__":
    if RECEIPT.exists() or any(RESULTS.glob("eval_*")):
        raise RuntimeError("Already unsealed")
    write(MANIFEST, build())
    print(sha(MANIFEST))
