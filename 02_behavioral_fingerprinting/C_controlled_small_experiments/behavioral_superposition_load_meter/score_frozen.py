"""Portable verification and deterministic statistics. Requires only Python."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from analysis_load import (
    LOADS,
    METHODS,
    Row,
    Rows,
    bootstrap,
    mean,
    paired,
    predict,
    select,
    slack_metrics,
    summarize,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = ROOT / "stage2_scorer/scorer_binding.json"
KEY = "behavioral_superposition_load_meter:stage2_v1"
FILES = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_report.md",
    "heldout_receipt.json",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n"


def authorize(expected: str, ref: str) -> None:
    require(
        re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}", ref) is not None,
        "human authorization required",
    )
    require(expected == digest(BINDING), "wrong scorer binding")


def validate(rows: Rows, n: int) -> None:
    require(
        [(r["load"], r["pair"]) for r in rows]
        == [(lval, i) for lval in LOADS for i in range(n)],
        "cohort mismatch",
    )
    for r in rows:
        require(r["scar"] == (r["load"] <= 1 and r["pair"] % 2 == 0), "regime mismatch")
        require(
            r["active"] == 16 * r["load"]
            and r["profile_error"] <= 1e-6
            and r["gauge_error"] <= 1e-9,
            "invalid teacher",
        )
        require(
            r["slack"]["cap"] <= 1.01
            and (r["slack"]["audit"] <= 1.01 or r["slack"]["kl"] == 0),
            "loss cap",
        )
        for side in ("original", "twin"):
            w = r[side]["white"]
            require(w["pr"] <= 1 + 1e-10 and len(w["grid"]) == 24, "white-box coverage")
        if r["scar"]:
            require(
                r["ablated"]["output_error"] <= 1e-9
                and r["original"]["white"]["rank"] == 1,
                "scar control",
            )


def grid_spread(white: Row) -> Row:
    result = {}
    for family in ("relu", "topk"):
        counts = [v["active"] for k, v in white["grid"].items() if k.startswith(family)]
        center = mean(counts)
        result[family] = {
            "cv": mean((v - center) ** 2 for v in counts) ** 0.5 / center
            if center
            else None,
            "span": max(counts) - min(counts),
        }
    return result


def diagnostics(rows: Rows, models: Row) -> Row:
    vectors = paired(rows, models)
    metrics = summarize(vectors)
    metrics["by_load"] = []
    for load in LOADS:
        g = [v for v in vectors if v["load"] == load]
        raw = [r for r in rows if r["load"] == load]
        metrics["by_load"].append(
            {
                "load": load,
                "log_predictions": {k: mean(v["pred"][k] for v in g) for k in METHODS},
                "kl": mean(v["kl"] for v in g),
                "cv": mean(r["original"]["white"]["cv"] for r in raw),
                "pr": mean(r["original"]["white"]["pr"] for r in raw),
                "rank": mean(r["original"]["white"]["rank"] for r in raw),
            }
        )
    controls = []
    for r in rows:
        if r["scar"] and r["load"] == 0.5:
            high = next(v for v in rows if v["load"] == 4 and v["pair"] == r["pair"])
            controls.append(
                {
                    name: {
                        "pred": {k: predict(models[k], item) for k in METHODS},
                        "pr": item["white"]["pr"],
                        "rank": item["white"]["rank"],
                        "variance": item["variance"],
                        "gaps": item["black"]["gaps"],
                        "compression": item["black"]["compression"],
                    }
                    for name, item in (
                        ("bloated", r["original"]),
                        ("removed", r["ablated"]),
                        ("high", high["original"]),
                    )
                }
            )
    metrics["controls"] = controls
    metrics["grid_spread"] = [grid_spread(r["original"]["white"]) for r in rows]
    metrics["grid_mse"] = {
        k: mean(
            (v["pred"][k] - float(LOADS.index(v["load"]) - 1)) ** 2 for v in vectors
        )
        for k in rows[0]["original"]["white"]["grid"]
    }
    metrics["mean_sensitivity"] = mean(v["sae_sensitivity"] for v in vectors)
    metrics["mean_A"] = mean(v["A"] for v in vectors)
    metrics["mean_B"] = mean(v["B"] for v in vectors)
    metrics["delta_auc"] = metrics["combined"]["auc"] - metrics["pr"]["auc"]
    metrics["max_gauge_error"] = max(r["gauge_error"] for r in rows)
    metrics["max_scale_error"] = max(r["profile_error"] for r in rows)
    return metrics


def development(data: Row) -> Row:
    validate(data["fit"], 8)
    validate(data["validation"], 4)
    models = select(data)
    profiles = []
    for r in data["open"]:
        w = r["white"]
        profiles.append(
            {
                "repo": r["repo"],
                "step": r["step"],
                "pred": {k: predict(m, r) for k, m in models.items()},
                "pr": w["pr"],
                "rank": w["rank"],
                "cv": w["cv"],
                "span": w["span"],
                "grid_spread": grid_spread(w),
                "sae_active": w["grid"][models["sae"]["key"]]["active"],
                "kl": r["slack"]["kl"],
                "audit": r["slack"]["audit"],
            }
        )
    return {
        "models": models,
        "validation": diagnostics(data["validation"], models),
        "open": profiles,
        "open_slack_rho": slack_metrics(profiles),
    }


def binding() -> Row:
    return {
        "manifest": digest(MANIFEST),
        "scorer": digest(ROOT / "stage2_scorer/evaluate_heldout.py"),
        "key": KEY,
        "retries": 0,
        "teachers": 40,
        "draws": 10000,
        "alpha": 0.05,
        "contrasts": 3,
    }


def verify() -> Row:
    require(BINDING.read_text() == dump(binding()), "binding drift")
    manifest = json.loads(MANIFEST.read_text())
    for name, sha in manifest["files"].items():
        require(digest(ROOT / name) == sha, "digest mismatch " + name)
    data = json.loads((RESULTS / "measurements.json").read_text())
    require(
        (RESULTS / "development.json").read_text() == dump(development(data)),
        "selection drift",
    )
    require(data["prior"] == manifest["prior"], "state mismatch")
    return {
        "prior": data["prior"],
        "panel": data["panel"],
        "models": select(data),
        "packages": manifest["packages"],
    }


def artifacts(rows: Rows, meta: Row, ref: str) -> dict[str, str]:
    validate(rows, 8)
    pairs = paired(rows, meta["models"])
    stats = diagnostics(rows, meta["models"])
    stats["contrasts"] = bootstrap(pairs)
    report = [
        "# Behavioral load confirmation",
        "",
        "One-sided Bonferroni bounds across three tests.",
        "",
        "|Contrast|Estimate|Tail|Bound|Pass|",
        "|---|---:|---|---:|---|",
    ]
    for key, v in stats["contrasts"].items():
        report.append(f"|{key}|{v['estimate']}|{v['tail']}|{v['bound']}|{v['passes']}|")
    files = {
        FILES[0]: dump({"rows": rows, "pairs": pairs}),
        FILES[1]: dump(stats),
        FILES[2]: "\n".join(report) + "\n",
    }
    files[FILES[3]] = dump(
        {
            "key": KEY,
            "binding": digest(BINDING),
            "human_authorization": ref,
            "retries": 0,
            "sha256": {
                k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()
            },
        }
    )
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=["replay"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    meta = verify()
    if args.command == "replay" and args.verify:
        receipt = json.loads((RESULTS / FILES[3]).read_text())
        ref = receipt["human_authorization"]
        authorize(receipt["binding"], ref)
        rows = json.loads((RESULTS / FILES[0]).read_text())["rows"]
        for name, content in artifacts(rows, meta, ref).items():
            require(
                (RESULTS / name).read_bytes() == content.encode(),
                "replay mismatch " + name,
            )
        print("Held-out replay verified.")
    elif args.command or args.verify:
        parser.error("use replay --verify")
    else:
        require(not any(RESULTS.glob("heldout_*")), "results already present")
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
