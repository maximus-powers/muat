"""Frozen development choices, panel identity and data boundaries."""

from typing import Any

from weight_editing.behavioral_sensor import YonedaSharedTrunkSensor

from .data_splits import (
    Setting, calibrate_threshold, objective, partition, screen_panel,
    select, validate_probes,
)
from .reporting import (
    ADAPTIVE, BASELINES, CASCADE, INTER, RANDOM, SPECTRAL, gate_receipt,
    import_calibration, selected_arms,
)


def study_inputs(data: list, config: dict, report: dict, trunk_path: str) -> tuple:
    """Discard all screening-only records before constructing the causal LM."""
    size = config["num_edits"]
    count = size * config["num_batches"]
    gate = config["mode"] == "micro-gate"
    dev_only = gate or config["stop_before_test"] or config["mode"] == "dev-timing"
    metadata = {}
    dev, test_3000 = partition(data, 400, 3000)
    panel = screen_panel(dev, test_3000)
    validate_probes(dev, test_3000)
    del test_3000
    sensor = YonedaSharedTrunkSensor(trunk_path, panel)
    pinned = report.get("yoneda_sensor")
    if pinned is None and (
        report.get("calibration") or ADAPTIVE in report.get("frozen", {})
        or ADAPTIVE in report.get("trajectories", {})
    ):
        raise ValueError("Unpinned adaptive history")
    if pinned is not None and pinned != sensor.provenance:
        raise ValueError("Shared sensor provenance changed")
    report["yoneda_sensor"] = sensor.provenance
    if gate:
        return dev, [], sensor
    dev, test = partition(data, size * config["dev_batches"], count, metadata=metadata)
    if dev_only:
        test = []
    else:
        if any(report.get(k, v) != v for k, v in metadata.items()):
            raise ValueError("Confirmation stream changed")
        report.update(metadata)
    validate_probes(dev, test)
    return dev, test, sensor


def micro_gate(experiment: Any, dev: list, report: dict, persist: Any) -> None:
    """Certify development-only calibration, live key parity and tensor reload."""
    trial = report.setdefault("calibration", {})
    threshold = calibrate_threshold(
        dev, 100, experiment.trajectory, Setting(0), trial, persist,
    )
    report["micro_gate"] = gate_receipt(report, threshold)


def freeze(experiment: Any, dev: list, report: dict, persist: Any) -> tuple:
    """Reuse only compatible frozen choices. Never accept confirmation rows."""
    from dataclasses import asdict

    config = experiment.config
    roster = dict.fromkeys(BASELINES, Setting(0))
    if config["mode"] != "hillclimb":
        return roster, None
    if config.get("skip_dev") and not report.get("frozen"):
        raise ValueError("Skipping selection requires frozen development settings")
    if not report.get("frozen"):
        for arm in (CASCADE, SPECTRAL):
            def trial(rows, setting, name=arm):
                trials = report["development"]
                for output in trials:
                    if output["arm"] == name and output["setting"] == asdict(setting):
                        if output["checkpoints"]:
                            result = output["checkpoints"][-1]
                            output["objective"] = objective(result)
                            return result
                        break
                else:
                    output = dict(arm=name, setting=asdict(setting), checkpoints=[])
                    trials.append(output)
                result = experiment.trajectory(
                    rows, name, setting, output, persist, dev=True
                )
                output["objective"] = objective(result)
                return result

            roster[arm] = select(dev, trial, arm == SPECTRAL)
        roster["AlphaEdit-StaticAnchor"] = roster[CASCADE]
        roster[INTER] = Setting(0)
        roster[RANDOM] = roster[CASCADE]
        report["frozen"] = {k: asdict(s) for k, s in roster.items()}
        persist()
    frozen = report["frozen"]
    roster = {k: Setting(**v) for k, v in frozen.items() if k != ADAPTIVE}
    if ADAPTIVE not in selected_arms(config):
        return roster, None
    if ADAPTIVE not in frozen:
        if report.get("calibration_run"):
            threshold = import_calibration(experiment.root.parent, report)
        else:
            threshold = calibrate_threshold(
                dev, config["num_edits"], experiment.trajectory, roster["AlphaEdit"],
                report.setdefault("calibration", {}), persist,
            )
        frozen[ADAPTIVE] = dict(frozen[SPECTRAL], drift_threshold=threshold)
        persist()
    adaptive = dict(frozen[ADAPTIVE])
    threshold = adaptive.pop("drift_threshold")
    calibration = report["calibration"]
    if (adaptive != frozen[SPECTRAL]
            or calibration.get("yoneda_sensor") != report["yoneda_sensor"]
            or len(calibration["dev_drifts"]) != 4
            or threshold != 1.5 * sum(calibration["dev_drifts"]) / 4):
        raise ValueError("Inconsistent frozen adaptive settings")
    roster[ADAPTIVE] = roster[SPECTRAL]
    return roster, threshold
