"""Standalone input and receipt validation shared with the experiment exporter."""

import json
import math
import re
from pathlib import Path

MODELS = ("gpt2", "gpt2-medium")
ADAPTIVE = "Yoneda-AdaptiveCascade"
ARMS = (
    "Origin", "AlphaEdit", "AlphaEdit-StaticAnchor", "AlphaEdit-CascadeCov",
    "AlphaEdit-SpectralCascade", ADAPTIVE,
)
METRICS = {
    "preference_score": "Preference Score (S)",
    "harmonic_score": "Harmonic Accuracy",
    "early_retention": "Early-Edit Retention",
    "anchor_ppl": "Anchor Perplexity",
    "nullspace_leakage": "Nullspace Leakage",
}
PARITY = {"woodbury_max_rel_diff", "woodbury_frobenius_rel_diff"}
FEEDBACK = {
    "raw_heuristic_drift", "yoneda_clean_drift",
    "refresh_triggered", "refresh_count", "yoneda_encoded_drift", "yoneda_probe_sec",
}


def validate_inputs(model: str, prompt: str, target: str) -> None:
    """Validate on the server even when the UI is bypassed."""
    if type(model) is not str or model not in MODELS:
        raise ValueError("Choose a supported GPT-2 model")
    for text in (prompt, target):
        if type(text) is not str or not 1 <= len(text) <= 256 or not text.strip():
            raise ValueError("Enter 1–256 characters per field")
        text.encode("utf-8")


def _number(value: object, maximum: float = math.inf) -> None:
    if (type(value) not in (float, int) or not 0 <= value <= maximum
            or value > 1e100 or not math.isfinite(value)):
        raise ValueError("Invalid metric")


def _fields(row: dict, expected: set[str]) -> None:
    if not isinstance(row, dict) or set(row) != expected:
        raise ValueError("Unexpected summary fields")


def _series(rows: list) -> list:
    if not isinstance(rows, list):
        raise ValueError("Expected an ordered series")
    last = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a batch record")
        batch = row.get("batch")
        if type(batch) is not int or batch <= last:
            raise ValueError("Expected increasing positive batches")
        last = batch
    return rows


def _validate_arm(name: str, arm: dict) -> None:
    adaptive = name == ADAPTIVE
    extras = {"drift_threshold", "refresh_count"} if adaptive else set()
    _fields(arm, {"curve", "trace"} | extras)
    previous = 0
    for point in _series(arm["curve"]):
        _fields(point, {"batch", "edits", *METRICS})
        if type(point["edits"]) is not int or point["edits"] <= previous:
            raise ValueError("Expected increasing edit counts")
        previous = point["edits"]
        for key in METRICS:
            _number(point[key], math.inf if key == "anchor_ppl" else 1.0)
    if adaptive:
        _number(arm["drift_threshold"])
    count = 0
    for index, step in enumerate(_series(arm["trace"]), 1):
        fields = {"batch", "cov_refresh_sec", "svd_sec"}
        if name != "Origin":
            fields |= PARITY
            if "woodbury_cache_rel_diff" in step:
                fields.add("woodbury_cache_rel_diff")
        if adaptive:
            fields |= FEEDBACK
        _fields(step, fields)
        for key in fields - {"batch", "refresh_triggered"}:
            _number(step[key])
        if adaptive:
            drift = step["yoneda_encoded_drift"]
            fired = step["refresh_triggered"]
            initial = (drift, step["yoneda_clean_drift"], step["raw_heuristic_drift"])
            if index != step["batch"] or (index == 1 and any(initial)):
                raise ValueError("Incomplete sensor history")
            if fired is not (drift > arm["drift_threshold"]):
                raise ValueError("Inconsistent refresh")
            if not fired and (step["cov_refresh_sec"] or step["svd_sec"]):
                raise ValueError("Unexpected cost for projector reuse")
            count += int(fired)
            if step["refresh_count"] != count:
                raise ValueError("Inconsistent refresh count")
    if adaptive and (type(arm["refresh_count"]) is not int
                     or arm["refresh_count"] != count):
        raise ValueError("Invalid cumulative refresh count")


def validate_summary(data: dict) -> dict:
    """Allow partial measured runs while rejecting invalid or mixed records."""
    _fields(data, {"schema_version", "sample", "arms", "provenance"})
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported schema")
    if type(data["sample"]) is not bool:
        raise ValueError("Missing sample label")
    provenance = data["provenance"]
    required = {"tree", "dev_hash", "pool_sha256", "anchors", "general", "test_hash"}
    if isinstance(data["arms"], dict) and ADAPTIVE in data["arms"]:
        required.update(("trunk_sha256", "panel_sha256"))
    _fields(provenance, set() if data["sample"] else required)
    for value in provenance.values():
        if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
            raise ValueError("Invalid provenance digest")
    if not isinstance(data["arms"], dict) or not data["arms"]:
        raise ValueError("Missing trajectories")
    for name, arm in data["arms"].items():
        if name not in ARMS:
            raise ValueError("Unknown trajectory")
        _validate_arm(name, arm)
    return data


def load_summary(root: Path) -> dict:
    """Never silently replace a malformed measured file with sample curves."""
    measured = root / "yoneda_edit_summary.json"
    sample = not measured.exists()
    path = root / "sample_edit_data.json" if sample else measured
    if path.stat().st_size > 4_000_000:
        raise ValueError("Oversized summary")
    data = validate_summary(json.loads(path.read_text(encoding="utf-8")))
    if data["sample"] != sample:
        raise ValueError("Summary label conflicts with file name")
    return data
