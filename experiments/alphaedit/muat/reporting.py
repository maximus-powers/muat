import json
import math
import os
import re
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
    for ext, text in (("json", data), ("md", markdown(report))):
        path = root / f"alphaedit-{report['config']['mode']}.{ext}"
        with NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            f.write(text)
        os.replace(Path(f.name), path)
    return report


BASELINES = ("Origin", "MEMIT_seq", "NSE", "AlphaEdit", "AlphaEdit-StaticAnchor")
CASCADE = "AlphaEdit-CascadeCov"
SPECTRAL = "AlphaEdit-SpectralCascade"
INTER = "AlphaEdit-InterBatchCov"
RANDOM = "AlphaEdit-RandomNullControl"
ROSTERS = {
    "reproduce": BASELINES,
    "hillclimb": BASELINES + (INTER, CASCADE, SPECTRAL, RANDOM),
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
    if "arms" in config:
        previous["arms"] = config["arms"]
    if previous["stop_before_test"] and not config["stop_before_test"]:
        previous["stop_before_test"] = False
    if previous != config or tree != report["tree"] or report["run_id"] != run_id:
        raise ValueError("Incompatible checkpoint")
    report.update(config=config, status="running")
    return report
