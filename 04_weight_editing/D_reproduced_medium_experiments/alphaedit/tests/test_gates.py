"""Exercise admission, inherited calibration and repeated worker delivery."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from muat.reporting import (
    ADAPTIVE, SPECTRAL, begin_run, fork_run, gate_receipt, import_calibration,
    persist, verify_extension_ready,
)


def config(batches=10, arms=ADAPTIVE):
    return dict(
        mode="hillclimb", num_batches=batches, anchor_count=1024, arms=arms,
        stop_before_test=False, num_edits=100,
    )


def history():
    return dict(
        completed_batch=10, anchor_digests=["d" * 64] * 10,
        checkpoints=[
            dict(batch=b, preference_score=0.8, harmonic_score=0.7,
                 early_retention=0.6, anchor_ppl=12)
            for b in (1, 2, 5, 10)
        ],
        trace=[
            dict(batch=b, woodbury_max_rel_diff=1e-9, refresh_triggered=b == 3,
                 yoneda_encoded_drift=0.5)
            for b in range(1, 11)
        ],
    )


class Admission(unittest.TestCase):
    def test_missing_and_partial(self):
        verify_extension_ready({"trajectories": {}}, config(30, "Origin"))
        for arm in ({}, dict(history(), completed_batch=9),
                    dict(history(), anchor_digests=["a"] * 9),
                    dict(history(), checkpoints=history()["checkpoints"][:-1])):
            with self.assertRaises(ValueError):
                verify_extension_ready({"trajectories": {"AlphaEdit": arm}},
                                       config(30, "AlphaEdit"))
        with self.assertRaises(ValueError):
            verify_extension_ready({}, config(30))

    def test_invalid_scores(self):
        for key in ("preference_score", "harmonic_score", "early_retention",
                    "anchor_ppl"):
            for value in (None, True, "1", float("inf"), float("nan")):
                arm = history()
                arm["checkpoints"][2][key] = value
                with self.assertRaises(ValueError):
                    verify_extension_ready({"trajectories": {ADAPTIVE: arm}}, config())

    def test_parity(self):
        for name in (SPECTRAL, ADAPTIVE):
            arm = history()
            report = {"trajectories": {name: arm}}
            verify_extension_ready(report, config(30, name))
            for value in (1e-6, -1, float("nan"), None):
                arm["trace"][1]["woodbury_max_rel_diff"] = value
                with self.assertRaises(ValueError):
                    verify_extension_ready(report, config(30, name))
            arm["trace"] = history()["trace"][:-1]
            with self.assertRaises(ValueError):
                verify_extension_ready(report, config(30, name))

    def test_forced_reuse_excluded_even_when_arm_omitted(self):
        for fired in (True, False):
            arm = history()
            for step in arm["trace"][1:]:
                step["refresh_triggered"] = fired
            with self.assertRaisesRegex(ValueError, "refresh and reuse"):
                verify_extension_ready(
                    {"trajectories": {ADAPTIVE: arm}}, config(30, "Origin")
                )

    def test_fork_and_repeat_delivery(self):
        old, new = "a" * 32, "b" * 32
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / old
            src.mkdir()
            report = dict(
                config=config(), run_id=old, tree="tree", frozen={"AlphaEdit": {}},
                trajectories={},
            )
            path = src / "alphaedit-hillclimb.json"
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                fork_run(root, old, new, config(30), "tree")
            self.assertFalse((root / new).exists())
            report["trajectories"][ADAPTIVE] = history()
            path.write_text(json.dumps(report))
            args = root, new, config(30), "tree", old
            first = begin_run(*args)
            first.update(marker="persisted", trajectories={})
            persist(root / new, first)
            with patch("muat.reporting.fork_run") as copy:
                resumed = begin_run(*args)
                copy.assert_not_called()
            self.assertEqual(resumed["marker"], "persisted")
            with self.assertRaises(ValueError):
                begin_run(root, new, config(30, SPECTRAL), "tree", old)
            with self.assertRaises(ValueError):
                begin_run(root, "c" * 32, config(30), "tree")

    def test_micro_gate_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = "a" * 32
            sensor = dict(trunk_sha256="b" * 64, panel_anchor_ids=list(range(128, 160)))
            shared = dict(
                yoneda_sensor=sensor, dev_hash="dev", tree="tree",
                model_revision="revision", banks={}, wiki_revision="wiki",
                statistics_file="stats", layers=["layer"],
            )
            trial = dict(
                completed_batch=4, trace=history()["trace"][:4], reload_verified=True,
                yoneda_sensor=sensor, dev_drifts=[0.5] * 4,
            )
            saved = dict(
                shared, calibration=trial, confirmation_cases_opened=0,
                trajectories={}, run_id=source, status="complete",
                config={"mode": "micro-gate"},
            )
            saved["micro_gate"] = gate_receipt(saved, 0.75)
            persist(root / source, saved)
            dest = dict(shared, calibration_run=source)
            self.assertEqual(import_calibration(root, dest), 0.75)
            self.assertEqual(dest["calibration"], trial)
            dest["yoneda_sensor"] = dict(sensor, trunk_sha256="c" * 64)
            with self.assertRaises(ValueError):
                import_calibration(root, dest)
            for key, value in (("confirmation_cases_opened", 1),
                               ("trajectories", {"Origin": {}})):
                with self.assertRaises(ValueError):
                    gate_receipt(dict(saved, **{key: value}), 0.75)

    def test_gate_sees_only_screened_development(self):
        from muat.study import study_inputs

        rows = [
            dict(case_id=i, requested_rewrite=dict(
                subject=str(i), target_new={"str": "Rome"},
                target_true={"str": "Paris"},
            ))
            for i in range(3500)
        ]
        # Only a future case rules out the arithmetic panel.
        rows[3474]["requested_rewrite"]["target_new"]["str"] = "subtract"
        settings = dict(config(), mode="micro-gate")
        report = {}
        with patch("muat.study.YonedaSharedTrunkSensor") as sensor:
            sensor.return_value.provenance = dict(trunk_sha256="abc")
            dev, test, _ = study_inputs(rows, settings, report, "trunk")
            sensor.assert_called_once_with("trunk", tuple(range(160, 256)))
            self.assertEqual(dev, rows[1000:1400])
            self.assertEqual(test, [])
            self.assertNotIn("test_ids", report)
            sensor.return_value.provenance = dict(trunk_sha256="changed")
            with self.assertRaisesRegex(ValueError, "provenance"):
                study_inputs(rows, settings, report, "trunk")
