"""Seal an audited development run. Never instantiate the reserved items."""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import load_file

from algebra import distribution, screen
from benchmark import development, length_only_baseline
from fit_receivers import MODELS, RUNS, methods, prepare
from models import OPEN, PINS, STATE
from reporting import Record, markdown, measure, observed, realization
from seal import (
    BINDING,
    HUB,
    MANIFEST,
    PACKAGE,
    RESULTS,
    ROOT,
    SCORER,
    check_seal,
    check_splits,
    checksums,
    save_json,
    sha,
)
from subspace_decoder import ALPHAS, CYCLIC, PPL_LIMIT, SCALES

CONTRASTS = {
    "A": {
        "left": "super",
        "right": "best_single_specialist",
        "outcome": "overall executable accuracy difference",
    },
    "B": {
        "left": f"small_combined_{CYCLIC}",
        "right": "small",
        "outcome": "overall executable accuracy difference with anchor ratio <= 1.01",
    },
    "C": {
        "left": "large",
        "right": "large_temperature",
        "outcome": "temperature KL minus directional KL from observed Pythia 1.4B",
    },
}


def digests(paths: list[Path], root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha(path) for path in paths}


def freeze() -> None:
    check_seal()
    torch.set_num_threads(4)
    dev = development()
    splits = check_splits(dev)
    cfg, raw, targets = prepare(dev)
    val = {k: v["val"] for k, v in raw.items()}
    report: Record = {
        "observed": observed(dev["val"], val, targets["val"], cfg["best"]),
        "realization": {},
        "observable_check": {},
        "settings": cfg,
    }
    for i, metric in enumerate(("total", "byte")):
        report["observable_check"][metric] = {
            "screen": screen(
                {k: v["screen"] for k, v in raw.items()}, dev["screen"], i
            ),
            "val": {
                k: measure(distribution(v, i), dev["val"], distribution(v, i), v)
                for k, v in val.items()
            },
        }
    receivers: dict[str, dict[str, str]] = {}
    expected = set(MODELS)
    for receiver, tasks in RUNS.items():
        receivers[receiver] = {}
        expected.add(receiver + "_basis")
        for task in tasks:
            group = f"{receiver}_{task}"
            report["realization"][group] = {}
            for method in methods(task):
                key = f"{group}_{method}"
                receivers[receiver][key] = task
                expected.add(key)
                fitted = load_file(str(STATE / f"{key}.safetensors"))
                result = realization(
                    dev["val"],
                    targets["val"][task],
                    val[receiver],
                    float(raw[receiver]["anchor"]),
                    fitted,
                )
                if not all(
                    row["collateral_pass"] for row in result["prefixes"].values()
                ):
                    raise ValueError(f"Anchor budget exceeded for {key}")
                result["accepted_steps"] = int((fitted["steps"] > 0).sum())
                result["attempted_steps"] = len(fitted["steps"])
                report["realization"][group][method] = result
    report["length_only_baseline"] = length_only_baseline(dev["screen"] + dev["val"])
    if report["length_only_baseline"] > 0.30:
        raise ValueError("Length baseline exceeds threshold")
    save_json(RESULTS / "validation_summary.json", report)
    (RESULTS / "validation.md").write_text(markdown(report))
    files = [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        RESULTS / "validation_summary.json",
        RESULTS / "validation.md",
        *ROOT.glob("tests/*.py"),
        ROOT / "pytest.ini",
    ]
    weights: list[Path] = []
    for key in OPEN:
        repo, revision = PINS[key]
        snapshot = HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if not (snapshot / "model.safetensors").is_file():
            raise FileNotFoundError(key)
        weights.extend(p for p in snapshot.iterdir() if p.is_file())
    manifest = {
        "stage": 1,
        "heldout_access": False,
        "sealed_models": ["billion", "large"],
        "models": PINS,
        "splits": splits,
        "settings": cfg,
        "contrasts": CONTRASTS,
        "receivers": receivers,
        "protocol": {
            "atoms": 8,
            "rank": 4,
            "width": 64,
            "seed": 571,
            "probe_kl_steps": list(ALPHAS),
            "anchor_scales": list(SCALES),
            "anchor_ppl_limit": PPL_LIMIT,
            "routing": "screen plus probe accuracy backbone, pooled NLL challengers, validation accuracy cutoffs by domain",
            "analogy_anchor": "compact",
            "diagnostic_anchor": "base",
            "bootstrap_draws": 10000,
            "family_alpha": 0.05,
            "selection": "frozen byte observable and best positive secant with zero retained as control",
        },
        "environment": {
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0),
            **{
                k: version(k)
                for k in (
                    "torch",
                    "transformers",
                    "safetensors",
                    "behavioral-refinement",
                    "huggingface_hub",
                    "accelerate",
                )
            },
        },
        "cache": digests(
            [STATE / f"{key}.safetensors" for key in sorted(expected)], STATE
        ),
        "weights": digests(weights, HUB),
        "sources": digests(files, ROOT),
        "package": digests(list(PACKAGE.rglob("*.py")), PACKAGE),
    }
    check_seal()
    save_json(MANIFEST, manifest)
    MANIFEST.with_suffix(".sha256").write_text(sha(MANIFEST) + "\n")
    scorer_files = [*SCORER.glob("*.py"), SCORER / "README.md"]
    save_json(
        BINDING,
        {
            "manifest": sha(MANIFEST),
            "contrasts": CONTRASTS,
            "scorer": digests(scorer_files, SCORER),
            "single_use": True,
        },
    )
    checksums(SCORER, [*scorer_files, BINDING], "SHA256SUMS_STAGE2")
    checksums(
        ROOT,
        [
            *files,
            MANIFEST,
            MANIFEST.with_suffix(".sha256"),
            SCORER / "SHA256SUMS_STAGE2",
        ],
        "SHA256SUMS",
    )
    print("Development freeze", sha(MANIFEST))
    print("Scorer binding", sha(BINDING))


if __name__ == "__main__":
    freeze()
