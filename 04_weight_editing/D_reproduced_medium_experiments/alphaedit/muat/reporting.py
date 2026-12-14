import json
import math
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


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
    if report["config"]["mode"] == "micro-gate":
        gate = report.get("micro_gate") if report["status"] == "complete" else None
        gate = gate or dict(
            passed=False, run_id=report["run_id"], status=report["status"],
            confirmation_cases_opened=report["confirmation_cases_opened"],
        )
        files["micro_gate.json"] = json.dumps(gate, allow_nan=False)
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
    "micro-gate": ("AlphaEdit",),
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
    if config["mode"] == "micro-gate":
        fixed = dict(model="gpt2-xl", dev_batches=4, num_edits=100, anchor_count=1024)
        if (any(config[k] != v for k, v in fixed.items())
                or config["mom2_samples"] not in (0, 100000)):
            raise ValueError("Micro-gate requires the pinned GPT-2 XL study")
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
    if config["num_batches"] > 10:
        if prior["num_batches"] != 10:
            raise ValueError("Extension requires a ten-batch source")
        verify_extension_ready(report, config)
        report["extension_arms"] = list(selected_arms(config))
        report.pop("test_ids_sha256", None)
    report.update(run_id=run_id, config=config, fork_from_run=source)
    factor = 16 if prior["num_batches"] > 10 else 8
    if "pool_sha256" in report:
        report["source_pool"] = {
            "sha256": report.pop("pool_sha256"),
            "total": max(prior["anchor_count"] + 512, prior["anchor_count"] * factor),
        }
    if dst.exists():
        raise FileExistsError(dst)
    # Publish the copied state and its resume receipt together.
    with TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp) / run_id
        stage.mkdir()
        for folder, pattern in (
            ("state", "test_*.pt"), ("clean_anchor_moments", "*.pt")
        ):
            (stage / folder).mkdir()
            for path in (src / folder).glob(pattern):
                shutil.copyfile(path, stage / folder / path.name)
        (stage / "alphaedit-hillclimb.json").write_text(json.dumps(report))
        stage.rename(dst)
    return report


def finite(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def parity_max(trace: list, count: int) -> float:
    """Require one finite, nonnegative sketch error per batch in order."""
    if not isinstance(trace, list) or len(trace) != count:
        raise ValueError("Incomplete Woodbury trace")
    errors = []
    for batch, step in enumerate(trace, 1):
        if not isinstance(step, dict) or step.get("batch") != batch:
            raise ValueError("Unordered Woodbury trace")
        error = step.get("woodbury_max_rel_diff")
        if not finite(error) or not 0 <= error < 1e-6:
            raise ValueError("Woodbury parity gate failed")
        errors.append(error)
    return max(errors)


def verify_extension_ready(report: dict, config: dict) -> None:
    """Validate the completed ten-batch observations before allocating a fork."""
    results = report.get("trajectories", {})
    metrics = ("preference_score", "harmonic_score", "early_retention", "anchor_ppl")
    required = set(selected_arms(config)) - {"Origin"}
    if ADAPTIVE in results:
        required.add(ADAPTIVE)
    for name in sorted(required):
        arm = results.get(name, {})
        if (arm.get("completed_batch") != 10
                or len(arm.get("anchor_digests") or []) != 10):
            raise ValueError(f"Missing ten completed batches for {name}")
        points = arm.get("checkpoints") or []
        if [p.get("batch") for p in points] != [1, 2, 5, 10]:
            raise ValueError(f"Invalid checkpoint sequence for {name}")
        if any(not finite(p.get(k)) for p in points for k in metrics):
            raise ValueError(f"Missing or nonfinite score for {name}")
        trace = arm.get("trace", [])
        if name in (SPECTRAL, ADAPTIVE) or any(
            "woodbury_max_rel_diff" in step for step in trace
        ):
            parity_max(trace, 10)
        if name == ADAPTIVE:
            events = [s.get("refresh_triggered") for s in trace[1:10]]
            if (any(type(v) is not bool for v in events)
                    or not any(events) or all(events)):
                raise ValueError("Batches 2–10 require both refresh and reuse")


def begin_run(
    base: Path, target: str, config: dict, tree: str, fork_from_run: str = "",
    resume: bool = False, calibration_run: str = "",
) -> dict:
    """Deduplicate worker deliveries after refreshing the volume snapshot."""
    for value in (target, fork_from_run or target, calibration_run or target):
        if not re.fullmatch("[a-f0-9]{32}", value):
            raise ValueError("Invalid run identifier")
    if fork_from_run and (fork_from_run == target or resume):
        raise ValueError("Fork requires a fresh target")
    path = base / target / f"alphaedit-{config['mode']}.json"
    if path.is_file() or resume:
        report = load_run(base, target, config, tree)
        if fork_from_run and report.get("fork_from_run") != fork_from_run:
            raise ValueError("Different fork source")
    elif fork_from_run:
        report = fork_run(base, fork_from_run, target, config, tree)
    else:
        if (base / target).exists():
            raise FileExistsError("Run directory has no matching receipt")
        report = dict(run_id=target, tree=tree, config=config, status="running")
    if config["num_batches"] > 10 and config["mode"] in ("hillclimb", "reproduce"):
        approved = set(report.get("extension_arms", []))
        if not set(selected_arms(config)) <= approved:
            raise ValueError("Extension requires a verified ten-batch fork")
    if calibration_run:
        if report.get("calibration_run", calibration_run) != calibration_run:
            raise ValueError("Different calibration source")
        report["calibration_run"] = calibration_run
    if config["mode"] == "micro-gate":
        if report.get("trajectories") or report.get("confirmation_cases_opened", 0):
            raise ValueError("Micro-gate cannot contain confirmation data")
        report.update(confirmation_cases_opened=0, trajectories={})
    return report


def gate_receipt(report: dict, threshold: float) -> dict:
    """Emit a passing gate only after development checkpoint parity is proven."""
    trial = report["calibration"]
    sensor = report["yoneda_sensor"]
    drifts = trial["dev_drifts"]
    if (report.get("confirmation_cases_opened") != 0 or report["trajectories"]
            or trial["completed_batch"] != 4 or len(drifts) != 4
            or not all(finite(d) and d >= 0 for d in drifts)
            or [s.get("yoneda_encoded_drift") for s in trial["trace"]] != drifts
            or threshold != 1.5 * sum(drifts) / 4
            or trial.get("yoneda_sensor") != sensor
            or not trial.get("reload_verified")):
        raise ValueError("Incomplete or incompatible development calibration")
    return dict(
        passed=True, run_id=report["run_id"], trunk_sha256=sensor["trunk_sha256"],
        panel_anchor_ids=sensor["panel_anchor_ids"], drift_threshold=threshold,
        dev_drifts=drifts, confirmation_cases_opened=0,
        max_dev_woodbury_rel_diff=parity_max(trial["trace"], 4),
    )


def import_calibration(base: Path, report: dict) -> float:
    """Reuse only a passed gate with identical inputs, model and shared sensor."""
    source = report["calibration_run"]
    root = base / source
    gate = json.loads((root / "micro_gate.json").read_text())
    saved = json.loads((root / "alphaedit-micro-gate.json").read_text())
    keys = (
        "tree", "dev_hash", "model_revision", "wiki_revision", "banks",
        "statistics_file", "layers", "yoneda_sensor",
    )
    if (saved["run_id"] != source or saved["config"]["mode"] != "micro-gate"
            or saved["status"] != "complete"
            or any(saved[k] != report[k] for k in keys)
            or gate.get("passed") is not True
            or gate != gate_receipt(saved, gate["drift_threshold"])):
        raise ValueError("Incompatible development gate")
    report["calibration"] = saved["calibration"]
    return gate["drift_threshold"]
