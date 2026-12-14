"""Compatibility and provenance checks that run without model dependencies."""

import json
import tempfile
import unittest
from pathlib import Path

from muat.data_splits import partition, validate, validate_probes
from muat.integrity import TREE
from muat.reporting import ADAPTIVE, fork_run, persist, selected_arms


def row(i: int) -> dict:
    return dict(case_id=i, requested_rewrite=dict(
        subject=f"Subject {i}", target_true={"str": "Rome"},
        target_new={"str": "Venice"},
    ))


class Extension(unittest.TestCase):
    def test_long_stream(self):
        rows = list(map(row, range(3500)))
        rows[1001]["requested_rewrite"]["subject"] = "Subject 1"
        rows[1475]["requested_rewrite"]["subject"] = "Ｓubject  1000"
        rows[1476]["case_id"] = "1"
        rows[1477]["case_id"] = "1000"
        dev, short = partition(rows, 400, 1000)
        longer_dev, long = partition(rows, 400, 3000)
        self.assertEqual(longer_dev, dev)
        self.assertEqual(long[:1000], short)
        self.assertEqual(dev[-1]["case_id"], 1400)
        self.assertEqual(long[1000:], rows[1478:3478])
        validate(dev, long)
        validate_probes(dev, long)
        long[-1]["requested_rewrite"]["target_new"]["str"] = "sleepy"
        with self.assertRaises(ValueError):
            validate_probes(dev, long)

    def test_fork_is_independent(self):
        config = dict(
            mode="hillclimb", num_batches=10, anchor_count=1024,
            stop_before_test=False, num_edits=100,
        )
        old, new = "a" * 32, "b" * 32
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / old
            report = dict(
                run_id=old, tree=TREE, status="complete", config=config,
                frozen={"AlphaEdit": {"beta": 0}}, development=[], dev_hash="c" * 64,
                pool_sha256="d" * 64, banks={}, trajectories={},
            )
            persist(source, report)
            paths = ("state/test_example.pt", "clean_anchor_moments/data.pt")
            for rel in paths:
                (source / rel).parent.mkdir()
                (source / rel).write_bytes(b"original")
            config = dict(config, num_batches=10, skip_dev=True, arms="AlphaEdit")
            fork = fork_run(base, old, new, config, TREE)
            self.assertEqual(fork["source_pool"]["total"], 8192)
            self.assertEqual(fork["frozen"], report["frozen"])
            for rel in paths:
                self.assertEqual((base / new / rel).read_bytes(), b"original")
                (base / new / rel).write_bytes(b"changed")
                self.assertEqual((source / rel).read_bytes(), b"original")
            for change in (dict(num_edits=99), dict(num_batches=1)):
                with self.assertRaises(ValueError):
                    fork_run(base, old, "c" * 32, dict(config, **change), TREE)
            with self.assertRaises(ValueError):
                fork_run(base, old, old, config, TREE)

    def test_export_preserves_historical_gaps(self):
        from muat.summary import space_summary

        self.assertIn(ADAPTIVE, selected_arms({"mode": "hillclimb"}))
        point = dict(
            batch=10, cases=1000, anchor_ppl=15, preference_score=0.8,
            harmonic_score=0.7, early_retention=0.6,
            layers=[dict(used_leakage=0.1, stale_leakage=0.2)],
        )
        output = dict(completed_batch=10, checkpoints=[point])
        report = dict(
            trajectories={"AlphaEdit": output}, test_ids=list(range(1000)),
            banks=dict(anchors="a" * 64, general="b" * 64),
            tree=TREE, dev_hash="c" * 64, pool_sha256="d" * 64,
        )
        summary = space_summary(report)
        self.assertFalse(summary["sample"])
        arm = summary["arms"]["AlphaEdit"]
        self.assertEqual(arm["trace"], [])
        self.assertEqual(arm["curve"][0]["nullspace_leakage"], 0.1)
        self.assertNotIn("test_ids", json.dumps(summary))

    def test_calibration_uses_only_development(self):
        from muat.data_splits import Setting, calibrate_threshold

        rows = list(map(row, range(3500)))
        dev, test = partition(rows, 400, 3000, reserved_prefix=3000)
        self.assertEqual(dev, rows[1000:1400])
        self.assertEqual(test[:1000], rows[:1000])

        def trajectory(records, name, setting, output, save, **options):
            self.assertIs(records, dev)
            self.assertEqual(name, "AlphaEdit")
            self.assertEqual(options, {"dev": True, "calibrate": True})
            output["dev_drifts"] = [0.1, 0.2, 0.3, 0.4]

        threshold = calibrate_threshold(
            dev, 100, trajectory, Setting(0), {}, lambda: None
        )
        self.assertAlmostEqual(threshold, 0.375)
        with self.assertRaises(ValueError):
            calibrate_threshold(test, 100, trajectory, Setting(0), {}, lambda: None)

    def test_gapped_ids_and_floor(self):
        from muat.data_splits import ordered_digest

        rows = list(map(row, range(3550)))
        for index, item in enumerate(rows):
            item["case_id"] = index + (55 if index < 1409 else 65)
        for i in range(10):
            rows[1001 + i]["requested_rewrite"]["subject"] = "Subject 0"
        metadata = {}
        dev, test = partition(rows, 400, 3000, metadata=metadata)
        self.assertEqual(rows[999]["case_id"], 1054)
        self.assertEqual(dev[0]["case_id"], 1055)
        self.assertIs(dev[-1], rows[1409])
        self.assertEqual(dev[-1]["case_id"], 1474)
        self.assertIs(test[1000], rows[1475])
        self.assertEqual(metadata["extension_start_index"], 1475)
        self.assertEqual(metadata["extension_first_case_id"], 1540)
        self.assertEqual(
            metadata["test_ids_sha256"], ordered_digest([r["case_id"] for r in test])
        )
        rows[1475]["case_id"] = 1473
        self.assertIs(partition(rows, 400, 3000)[1][1000], rows[1476])

    def test_screen_panel(self):
        from muat.data_splits import screen_panel

        banned = row(1)
        banned["requested_rewrite"]["target_new"]["str"] = "subtract"
        ids = screen_panel([], [banned])
        self.assertEqual(ids, tuple(range(160, 256)))
        banned["requested_rewrite"]["target_true"]["str"] = "the"
        with self.assertRaises(ValueError):
            extra = row(2)
            extra["requested_rewrite"]["target_true"]["str"] = "box"
            screen_panel([banned, extra], [])
