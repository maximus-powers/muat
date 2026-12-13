import json
import math
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(x) for key, x in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(x) for x in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def markdown(report):
    columns = {
        "batch": "Batch", "cases": "Cases",
        "preference_score": "S (NLL preference)",
        "efficacy_success": "Efficacy success",
        "generalization_success": "Generalization success",
        "specificity_success": "Specificity success",
        "harmonic_score": "Harmonic greedy accuracy",
        "efficacy_acc": "Efficacy accuracy",
        "generalization_acc": "Generalization accuracy",
        "specificity_acc": "Specificity accuracy",
        "early_retention": "Retention", "anchor_ppl": "PPL",
    }
    lines = [
        "# AlphaEdit sequential evaluation",
        "",
        f"Run `{report['run_id']}` · {report['status']}",
        "",
        "| Arm | " + " | ".join(columns.values()) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, output in report.get("trajectories", {}).items():
        for row in output["checkpoints"]:
            values = [str(row[key]) for key in columns]
            lines.append("| " + " | ".join([name, *values]) + " |")
    if "timing" in report:
        lines.extend(["", "## Development timing", "", "```json",
                      json.dumps(report["timing"], indent=2), "```"])
    lines.extend(["", "## Development scores", ""])
    for trial in report.get("development", []):
        lines.append(
            f"- {trial['arm']} `{trial['setting']}` "
            f"({trial.get('objective', 'pending')})"
        )
    lines.extend(["", "## Frozen settings", "", json.dumps(report.get("frozen"))])
    return "\n".join(lines) + "\n"


def persist(root, report):
    root.mkdir(parents=True, exist_ok=True)
    report = sanitize(report)
    data = json.dumps(report, indent=2, allow_nan=False)
    stem = f"alphaedit-{report['config']['mode']}"
    files = {stem + ".json": data, stem + ".md": markdown(report)}
    if report.get("trajectories") and "pool_sha256" in report:
        from .summary import space_summary

        summary = space_summary(report)
        if summary:
            files["yoneda_edit_summary.json"] = json.dumps(summary, allow_nan=False)
    for name, text in files.items():
        path = root / name
        with NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            f.write(text)
        os.replace(Path(f.name), path)
    return report


BASELINES = ("Origin", "MEMIT_seq", "NSE", "AlphaEdit", "AlphaEdit-StaticAnchor")
ADAPTIVE = "Yoneda-AdaptiveCascade"
CASCADE = "AlphaEdit-CascadeCov"
SPECTRAL = "AlphaEdit-SpectralCascade"
INTER = "AlphaEdit-InterBatchCov"
RANDOM = "AlphaEdit-RandomNullControl"
ROSTERS = {
    "reproduce": BASELINES,
    "hillclimb": BASELINES + (INTER, CASCADE, SPECTRAL, ADAPTIVE, RANDOM),
    "dev-timing": ("AlphaEdit", CASCADE),
}


class PauseRun(Exception):
    """A new batch would exceed the remaining worker budget."""


def selected_arms(config):
    allowed = ROSTERS[config["mode"]]
    if not config.get("arms"):
        return allowed
    names = [name.strip() for name in config["arms"].split(",")]
    if set(names) - set(allowed) or len(set(names)) != len(names):
        raise ValueError(f"Choose a subset of {allowed}")
    return tuple(name for name in allowed if name in names)


def validate(config):
    if config["mode"] not in ROSTERS:
        raise ValueError(f"Choose one of {tuple(ROSTERS)}")
    selected_arms(config)
    if config["mode"] == "dev-timing" and config["mom2_samples"] not in (0, 100000):
        raise ValueError("Timing requires 100,000 Wikipedia articles")
    if config["model"] not in ("gpt2-xl", "gpt-j-6b"):
        raise ValueError("Unknown model")
    if config["stop_before_test"] and config["mode"] != "hillclimb":
        raise ValueError("Development requires hillclimb")
    for key in ("num_edits", "num_batches", "dev_batches", "anchor_count"):
        if config[key] <= 0:
            raise ValueError(key)
    if min(config["generation_cases"], config["mom2_samples"]) < 0:
        raise ValueError("Negative sample count")


def load_run(base, run_id, config, tree):
    if not re.fullmatch("[a-f0-9]{32}", run_id):
        raise ValueError("Invalid run identifier")
    path = base / run_id / f"alphaedit-{config['mode']}.json"
    report = json.loads(path.read_text())
    previous = dict(report["config"])
    previous.pop("skip_dev", None)
    if "arms" in config:
        previous["arms"] = config["arms"]
    if previous["stop_before_test"] and not config["stop_before_test"]:
        previous["stop_before_test"] = False
    expected = dict(config)
    expected.pop("skip_dev", None)
    if previous != expected or tree != report["tree"] or report["run_id"] != run_id:
        raise ValueError("Incompatible checkpoint")
    report.update(config=config, status="running")
    return report


def fork_run(base: Path, source: str, run_id: str, config: dict, tree: str) -> dict:
    """Copy immutable receipts and tensor snapshots into a fresh run directory."""
    if not re.fullmatch("[a-f0-9]{32}", run_id) or run_id == source:
        raise ValueError("Expected a fresh run identifier")
    if config["mode"] != "hillclimb" or config["stop_before_test"]:
        raise ValueError("Fork requires hillclimb confirmation")
    if not re.fullmatch("[a-f0-9]{32}", source):
        raise ValueError("Invalid source identifier")
    src, dst = base / source, base / run_id
    raw = (src / "alphaedit-hillclimb.json").read_bytes()
    previous = json.loads(raw)["config"]
    prior = dict(config, num_batches=previous["num_batches"])
    report = load_run(base, source, prior, tree)
    if config["num_batches"] < prior["num_batches"] or not report.get("frozen"):
        raise ValueError("Fork requires frozen settings and a compatible horizon")
    report.update(run_id=run_id, config=config, fork_from_run=source)
    factor = 16 if prior["num_batches"] > 10 else 8
    if "pool_sha256" in report:
        report["source_pool"] = {
            "sha256": report.pop("pool_sha256"),
            "total": max(prior["anchor_count"] + 512, prior["anchor_count"] * factor),
        }
    dst.mkdir(exist_ok=False)
    for folder, pattern in (("state", "test_*.pt"), ("clean_anchor_moments", "*.pt")):
        (dst / folder).mkdir()
        for path in (src / folder).glob(pattern):
            shutil.copyfile(path, dst / folder / path.name)
    return report
