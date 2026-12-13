"""Export only public aggregate curves, timings and provenance hashes."""

import hashlib
import json
from statistics import mean

from spaces.surgical_editor.security import ADAPTIVE, ARMS, METRICS, validate_summary


def curve_point(checkpoint: dict) -> dict:
    """Average last-used projector leakage, using P0 for the unedited model."""
    leaks = [
        layer["used_leakage"] if layer["used_leakage"] is not None
        else layer["stale_leakage"]
        for layer in checkpoint["layers"]
    ]
    return {
        "batch": checkpoint["batch"], "edits": checkpoint["cases"],
        "nullspace_leakage": mean(leaks),
        **{key: checkpoint[key] for key in METRICS if key != "nullspace_leakage"},
    }


def space_summary(report: dict) -> dict | None:
    """Leave gaps for historical batches without measured diagnostic traces."""
    arms = {}
    for name, output in report["trajectories"].items():
        if name not in ARMS or not output.get("completed_batch"):
            continue
        arm = dict(
            curve=[curve_point(row) for row in output["checkpoints"]],
            trace=output.get("trace", []),
        )
        if name == ADAPTIVE:
            arm.update(
                drift_threshold=output["drift_threshold"],
                refresh_count=output["refresh_count"],
            )
        arms[name] = arm
    if not arms:
        return None
    ids = json.dumps(report["test_ids"], separators=(",", ":")).encode()
    provenance = dict(
        tree=report["tree"], dev_hash=report["dev_hash"],
        pool_sha256=report["pool_sha256"], test_hash=hashlib.sha256(ids).hexdigest(),
        **report["banks"],
    )
    return validate_summary(dict(
        schema_version=1, sample=False, provenance=provenance, arms=arms
    ))
