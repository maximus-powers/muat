import ast
import importlib.util
import unittest
from collections import Counter
from pathlib import Path

from analysis import fold, tier
from modal_app import BUDGETS, route
from reporting import aggregate
from roster import REFERENCES, roster


class AtlasTests(unittest.TestCase):
    def test_design(self):
        items = roster()
        self.assertEqual(len(items), len({c.slug for c in items}))
        self.assertGreaterEqual(len(items), 120)
        self.assertEqual(len({c.family for c in items if c.modality == "llm"}), 6)
        self.assertFalse(REFERENCES - {c.repo for c in items})
        sample = [c for c in items if c.micro]
        self.assertEqual(
            Counter(c.modality for c in sample),
            {"vision": 2, "audio": 1, "llm": 4, "text": 1},
        )
        self.assertEqual(len({c.family for c in sample if c.modality == "llm"}), 2)

    def test_guards(self):
        for mode, shard in (("micro-gate", ""), ("probe-shard", "llm_b")):
            with self.assertRaises(PermissionError):
                route(mode, shard, False)
            self.assertIsNotNone(route(mode, shard, True))
        with self.assertRaises(ValueError):
            route("probe-shard", "preflight", True)
        self.assertLess(BUDGETS["micro-gate"].bound, 0.60)
        self.assertLessEqual(BUDGETS["analyze-atlas"].bound, 0.02)

    def test_folds(self):
        row = {"family": "phi3_olmo", "architecture": "llama"}
        self.assertEqual(fold(row), "llama")
        self.assertEqual(fold({"architecture": "olmoe"}), "phi3_olmo")
        self.assertEqual(fold({"architecture": "qwen2_moe"}), "qwen2")
        self.assertEqual(tier(7_500_000_000), "7B–9B")
        self.assertEqual(tier(950_000_000), "<1B")

    def test_selection_uncertainty(self):
        rows = [
            dict(strategy="random", mode="dual", k=8, tier="all", seed=i, rho=i / 10)
            for i in range(10)
        ]
        summary = aggregate(rows)
        self.assertEqual(len(summary), 1)
        self.assertAlmostEqual(summary[0]["rho"], 0.45)
        self.assertGreater(summary[0]["rho_sd"], 0.0)

    def test_no_remote_code(self):
        for path in Path(__file__).parents[1].glob("*.py"):
            for call in ast.walk(ast.parse(path.read_text())):
                if isinstance(call, ast.Call) and getattr(
                    call.func, "attr", None
                ) == "from_pretrained":
                    opts = {k.arg: ast.unparse(k.value) for k in call.keywords}
                    self.assertEqual(opts["trust_remote_code"], "False")

    def test_resume_requires_consistent_revision_and_code(self):
        import json
        import tempfile

        from extractors import ready

        item = next(c for c in roster() if c.repo not in REFERENCES)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            record = models / f"{item.slug}.json"
            record.write_text(json.dumps({
                "bank": "yoneda_rosetta_v1", "stamp": "one", "revision_sha": "a"
            }))
            self.assertFalse(ready(root, item, "a", "one"))
            (models / f"{item.slug}.safetensors").touch()
            self.assertTrue(ready(root, item, "a", "one"))
            self.assertFalse(ready(root, item, "b", "one"))
            self.assertFalse(ready(root, item, "a", "two"))

    def test_gate_required(self):
        import tempfile
        from unittest.mock import patch

        import pipeline

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "roster.json").write_text("{}")
            (root / "rosetta_meta.json").write_text("{}")
            with (
                patch.object(pipeline, "ROOT", root),
                self.assertRaises(PermissionError),
            ):
                pipeline.execute("probe-shard", "llm_a", lambda: None, 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires tensor stack")
    def test_synthetic_fold_reporting(self):
        import numpy as np
        import torch

        from analysis import YonedaBehavioralAtlas
        from reporting import classify

        scores = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
        metrics = classify(["a", "a", "b", "b"], scores, ("a", "b"))
        self.assertEqual(metrics["macro_auc"], 1)
        rows = []
        for i, arch in enumerate((
            "llama", "qwen2", "mistral", "gemma2", "phi3", "gpt_neox"
        )):
            for precision in ("bf16", "nf4"):
                rows.append({
                    "architecture": arch, "repo": arch, "slug": arch + precision,
                    "quantization": precision, "param_count": 7_000_000_000 + i,
                    "specialist_tag": "base", "y_acc": i / 10,
                })
        tensors = [{
            "raw": torch.ones(256, 8), "byte_nll": torch.zeros(256, 4),
            "tokens": torch.zeros(256, 64),
        } for _ in rows]
        study = YonedaBehavioralAtlas(rows, tensors)
        key = ("stratified", 0, 256)
        study.panels[key] = {}
        run = study._empty()
        study.predictions[(*key, "dual")] = run
        for family in sorted(set(study.families)):
            test = study.families == family
            study._forensics(np.eye(len(rows)), ~test, test, run)
            study.panels[key][family] = {"max_concept_to_panel_distance": 0.0}
        result, runs = study._report()
        self.assertEqual(len(result["pairs"]), 6)
        self.assertEqual(len(runs[0]["panel_coverage_by_fold"]), 6)
        self.assertEqual(runs[0]["max_concept_to_panel_distance"], 0.0)
