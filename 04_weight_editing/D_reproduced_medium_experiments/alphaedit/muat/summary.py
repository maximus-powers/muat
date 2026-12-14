"""Export only public aggregate curves, timings and provenance hashes."""

from statistics import mean

from spaces.surgical_editor.security import ADAPTIVE, ARMS, METRICS, validate_summary

from .data_splits import ordered_digest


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
    provenance = dict(
        tree=report["tree"], dev_hash=report["dev_hash"],
        pool_sha256=report["pool_sha256"], test_hash=ordered_digest(report["test_ids"]),
        **report["banks"],
    )
    if ADAPTIVE in arms:
        sensor = report["yoneda_sensor"]
        provenance.update(
            trunk_sha256=sensor["trunk_sha256"],
            panel_sha256=ordered_digest(sensor["panel_anchor_ids"]),
        )
    return validate_summary(dict(
        schema_version=1, sample=False, provenance=provenance, arms=arms
    ))
