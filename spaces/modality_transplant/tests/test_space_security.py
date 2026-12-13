"""The input boundary and result selection are testable without the UI stack."""

import ast
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import app
import security

ROOT = Path(__file__).resolve().parents[1]


class MatrixTests(unittest.TestCase):
    def test_formats_agree(self) -> None:
        left = security.parse('{"A":[[1],[2]],"B":[[3,4],[5,6]]}', "JSON")
        right = security.parse("A0,B0,B1\n1,3,4\n2,5,6", "CSV")
        self.assertEqual(left, right)

    def test_bad_json(self) -> None:
        for text in (
            "null", "[]", "{}", '{"A":[],"B":[]}', '{"A":[[1]],"B":[[1]]}',
            '{"A":[[1],[2]],"B":[[1],[2]],"B":[[1],[2]]}',
            '{"A":[[1],[2]],"B":[[1],[2]],"C":0}',
            '{"A":[[1],[2]],"B":[[1],[2],[3]]}',
            '{"A":[[1],[2,3]],"B":[[1],[2]]}',
            "[" * 2000 + "]" * 2000,
            "é" * (security.LIMIT // 2 + 1),
        ):
            with self.subTest(text=text[:60]), self.assertRaises(ValueError):
                security.parse(text, "JSON")

    def test_numbers_and_limits(self) -> None:
        for value in (True, None, "1", "x", math.nan, math.inf, -1e7, 10**350):
            data = {"A": [[value], [2]], "B": [[1], [2]]}
            with self.assertRaises(ValueError):
                security.parse(json.dumps(data), "JSON")
        for rows, width in ((257, 1), (2, 129), (2, 0)):
            matrix = [[0] * width] * rows
            with self.assertRaises(ValueError):
                security.parse(json.dumps({"A": matrix, "B": matrix}), "JSON")
        with self.assertRaises(ValueError):
            security.parse("x", "YAML")

    def test_bad_csv(self) -> None:
        for text in (
            "A0,B0\n1,2\n3,=1+2", "A0,B0\n1,2\n3,Infinity",
            "A0,B0\n1,2\n3,1e500", "A0,B0\n1,2\n3,4,5",
            "A0,A0,B0\n1,2,3\n4,5,6", "B0\n1\n2", "A0,B1\n1,2\n3,4",
            "A0,B0\n1,2\n3,4" + " " * security.LIMIT,
        ):
            with self.assertRaises(ValueError):
                security.parse(text, "CSV")

    def test_only_local_numeric_processing(self) -> None:
        for name in ("app.py", "security.py"):
            tree = ast.parse((ROOT / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import | ast.ImportFrom):
                    modules = (
                        [node.module] if isinstance(node, ast.ImportFrom)
                        else [alias.name for alias in node.names]
                    )
                    for module in modules:
                        self.assertNotIn(module.split(".")[0], {
                            "pickle", "subprocess", "transformers", "torch", "os",
                        })
                if isinstance(node, ast.Call):
                    func = ast.unparse(node.func)
                    forbidden = {"eval", "exec", "compile", "from_pretrained"}
                    if func != "re.compile":
                        self.assertNotIn(func.split(".")[-1], forbidden)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Numerical preflight")
    def test_ridge(self) -> None:
        data = security.inspect_pair("A0,B0\n1,2\n2,4\n3,6", "CSV")
        self.assertEqual(data["operator_shape"], [1, 1])
        self.assertLess(data["centered_support_residual"], 0.01)


class ReportTests(unittest.TestCase):
    def test_source_selection(self) -> None:
        sample = ROOT / "sample_graft_data.json"
        data = json.loads(sample.read_text())
        self.assertTrue(data["sample"])
        self.assertEqual(len({r["arm"] for r in data["results"]}), 7)
        self.assertEqual({r["tier"] for r in data["geometry"]}, {1, 2, 3, 4})
        self.assertIn("Illustrative sample only", app.BANNER)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / sample.name).write_text(sample.read_text())
            self.assertEqual(app.load(root), data)
            measured = root / "yoneda_graft_summary.json"
            measured.write_text('{"sample":false}')
            self.assertFalse(app.load(root)["sample"])
            measured.write_text("{}")
            with self.assertRaises(ValueError):
                app.load(root)

    @unittest.skipUnless(importlib.util.find_spec("gradio"), "UI preflight")
    def test_ui(self) -> None:
        self.assertIsNotNone(app.build())
        data = app.load()
        for k in (16, 32, 64, 96):
            _, _, table = app.geometry(data, k, "cosine")
            self.assertEqual(len(table), 7)
            self.assertEqual(sum(row[-1] != "—" for row in table), 1)
