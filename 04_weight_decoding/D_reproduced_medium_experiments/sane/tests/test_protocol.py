"""Dependency-free checks for comparison settings and progress receipts."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.sane.muat.protocol import FUNCTIONAL_ARMS, atomic_json, settings


class FunctionalProtocolTest(unittest.TestCase):
    def test_pinned_cohorts_and_capacity(self):
        expected = {
            "cnn": (
                202539421,
                "3cd2cea28183cf848ed6daf3c4853f04471fb263608511ef9c8cee7acce67052",
            ),
            "resnet": (
                865050012,
                "bd1f5106224313751982d34e2cfd8619e8747bcea0e758b2e313acee07fcdb5b",
            ),
        }
        for name, (count, digest) in expected.items():
            config = settings(name)
            self.assertEqual(config["parameters"], count)
            self.assertEqual(config["split_sha256"], digest)
            self.assertEqual(config["per_class"] * config["num_classes"], 100)
        with self.assertRaises(ValueError):
            settings("sample")

    def test_arm_order(self):
        self.assertEqual(FUNCTIONAL_ARMS[:2], ("SANE", "MUAT-Functional"))
        self.assertEqual(len(set(FUNCTIONAL_ARMS)), 7)

    def test_partial_receipt_survives_invalid_update(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.json"
            scores = {}
            for i, arm in enumerate(FUNCTIONAL_ARMS):
                scores[arm] = i
                atomic_json(path, scores)
                self.assertEqual(json.loads(path.read_text()), scores)
            with self.assertRaises(ValueError):
                atomic_json(path, {"score": float("nan")})
            self.assertEqual(json.loads(path.read_text()), scores)
            self.assertEqual(list(path.parent.iterdir()), [path])
