"""Static checks and untrusted input boundaries without UI dependencies."""

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import security  # noqa: E402
import app  # noqa: E402


class Security(unittest.TestCase):
    def test_no_dynamic_code_or_unsafe_loading(self):
        loaders = 0
        for path in ROOT.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ("pickle", "subprocess"))
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, ("pickle", "subprocess"))
                if not isinstance(node, ast.Call):
                    continue
                fn = ast.unparse(node.func)
                self.assertNotIn(fn.split(".")[-1], {"eval", "exec", "compile"})
                kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
                self.assertEqual(kw.get("shell", "False"), "False")
                self.assertEqual(kw.get("trust_remote_code", "False"), "False")
                if fn.endswith(".from_pretrained"):
                    loaders += 1
                    self.assertEqual(kw["trust_remote_code"], "False")
                    if "Model" in fn:
                        self.assertEqual(kw["use_safetensors"], "True")
                if fn == "torch.load":
                    self.assertEqual(kw["weights_only"], "True")
        self.assertEqual(loaders, 2)

    def test_allowlist_and_bounds_before_loading(self):
        for model in ("gpt2", "gpt2-medium"):
            security.validate_inputs(model, "a" * 256, "b" * 256)
        for model in ("gpt2-xl", "other/gpt2", "./gpt2", "gpt2 ", None):
            with self.assertRaises(ValueError):
                app.surgical_step(model, "prompt", " next")
        for text in ("", " ", "x" * 257, None, 1):
            with self.assertRaises(ValueError):
                app.surgical_step("gpt2", text, "target")
            with self.assertRaises(ValueError):
                app.surgical_step("gpt2", "prompt", text)

    def sample(self):
        return json.loads((ROOT / "sample_edit_data.json").read_text())

    def test_sample_only_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = self.sample()
            (root / "sample_edit_data.json").write_text(json.dumps(sample))
            self.assertTrue(security.load_summary(root)["sample"])
            self.assertEqual(set(sample["arms"]), set(security.ARMS))
            self.assertEqual(
                app.BANNER, "Illustrative sample only. No measured results loaded."
            )
            path = root / "yoneda_edit_summary.json"
            path.write_text(json.dumps(sample))
            with self.assertRaises(ValueError):
                security.load_summary(root)
            sample.update(sample=False, provenance=dict.fromkeys(
                ("tree", "dev_hash", "pool_sha256", "test_hash", "anchors", "general",
                 "trunk_sha256", "panel_sha256"),
                "f" * 64,
            ))
            path.write_text(json.dumps(sample))
            self.assertFalse(security.load_summary(root)["sample"])

    def test_reject_invalid_metrics_and_history(self):
        for key, value in (
            ("batch", 0), ("early_retention", 2), ("preference_score", -1),
            ("anchor_ppl", float("nan")), ("harmonic_score", True),
            ("unexpected", "text"),
        ):
            sample = self.sample()
            sample["arms"]["Origin"]["curve"][0][key] = value
            with self.assertRaises(ValueError):
                security.validate_summary(sample)
        for key, value in (
            ("yoneda_encoded_drift", -1), ("raw_heuristic_drift", -1),
            ("yoneda_clean_drift", float("inf")),
            ("refresh_triggered", True), ("refresh_count", 1), ("svd_sec", 1),
            ("woodbury_max_rel_diff", -1), ("yoneda_probe_sec", float("inf")),
        ):
            sample = self.sample()
            sample["arms"][security.ADAPTIVE]["trace"][0][key] = value
            with self.assertRaises(ValueError):
                security.validate_summary(sample)


    def test_only_encoded_drift_triggers(self):
        sample = self.sample()
        arm = sample["arms"][security.ADAPTIVE]
        step = arm["trace"][1]
        step.update(raw_heuristic_drift=100, yoneda_clean_drift=100)
        security.validate_summary(sample)
        step["yoneda_encoded_drift"] = 100
        with self.assertRaises(ValueError):
            security.validate_summary(sample)
