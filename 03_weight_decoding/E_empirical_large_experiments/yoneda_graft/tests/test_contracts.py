"""Offline data and worker contracts, requiring only the standard library."""

import ast
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from yoneda_graft.anchors import (
    COMMANDS,
    CORE,
    MINDS,
    SEED,
    balanced,
    bank,
    check_disjoint,
    command_groups,
    concepts,
    select_commands,
    vocabularies,
)
from yoneda_graft.revisions import PINNED_REVISIONS, fingerprint
from yoneda_graft.splits import assignments, partitions

ROOT = Path(__file__).resolve().parents[1]


class RosettaTests(unittest.TestCase):
    def test_pairing(self) -> None:
        rows = list(concepts())
        self.assertEqual(len(rows), 128)
        counts = Counter(r["audio_repo"] for r in rows)
        self.assertEqual(counts, {MINDS: 64, COMMANDS: 64})
        self.assertEqual([r["audio_index"] for r in rows[::2]], list(range(64)))
        self.assertIn("crab", {r["label"] for r in rows})
        self.assertNotIn("test", {r["audio_split"] for r in rows})

    def test_global_bijections(self) -> None:
        folds = list(partitions())
        indices = list(range(128))
        self.assertEqual(sorted(i for _, test in folds for i in test), indices)
        for train, test in folds:
            self.assertEqual(len(test), 32)
            self.assertEqual(sum(i % 2 for i in test), 16)
            self.assertEqual(sorted(train + test), indices)
            for k in (16, 32, 64, 96):
                self.assertEqual(sum(i % 2 for i in train[:k]), k // 2)
        observed, *draws = assignments(999)
        self.assertEqual(observed, indices)
        self.assertEqual(len(draws), 999)
        self.assertNotEqual(observed, draws[0])
        self.assertEqual(list(assignments(1))[1], draws[0])
        for perm in (observed, *draws):
            self.assertEqual(sorted(perm), indices)
            self.assertTrue(all(i % 2 == perm[i] % 2 for i in indices))
            for train, test in folds:
                self.assertEqual({perm[i] for i in train}, set(train))
                self.assertEqual({perm[i] for i in test}, set(test))

    def test_missing_or_modified_atlas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            volume = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                bank(volume)
            atlas = volume / "atlas_v1"
            (atlas / "media").mkdir(parents=True)
            (atlas / "rosetta_meta.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                bank(volume)
            self.assertFalse((volume / "graft_v1").exists())

    def test_stamp(self) -> None:
        self.assertEqual(len(PINNED_REVISIONS), 13)
        stamp = fingerprint("media")
        self.assertNotEqual(stamp, fingerprint("other"))
        for name, sha in PINNED_REVISIONS.copy().items():
            self.assertRegex(sha, "^[0-9a-f]{40}$")
            with patch.dict(PINNED_REVISIONS, {name: "changed"}):
                self.assertNotEqual(stamp, fingerprint("media"))
        for name in ("WIKITEXT_REVISION", "ATLAS_ROSETTA_META_SHA256"):
            with patch("yoneda_graft.revisions." + name, "changed"):
                self.assertNotEqual(stamp, fingerprint("media"))

    def test_schema_order(self) -> None:
        names = SimpleNamespace(names=["z_label", "a_label"])
        speech = SimpleNamespace(features={"intent_class": names})
        images = SimpleNamespace(features={"coarse_label": names})
        labels = vocabularies(speech, images)
        self.assertEqual(labels[MINDS], ["z label", "a label"])
        self.assertEqual(labels["speech_commands"], sorted(CORE))
        words = sorted(set(CORE) - {"left", "off"})
        rows = [{"audio_cue": words[(j // 2) % 8]} for j in range(128)]
        self.assertEqual(command_groups(rows), (words, ["left", "off"]))

    def test_commands(self) -> None:
        files = {f"{c}/{i}_nohash_0.wav" for c in CORE for i in range(50)}
        test = {p for p in files if int(p.split("/")[1].split("_")[0]) < 25}
        valid = set(sorted(files - test)[:60])
        splits = select_commands(files, valid, test)
        self.assertEqual(len(splits["train"]), 32)
        self.assertEqual(len(splits["validation"]), 32)
        self.assertTrue(set(splits["test"]) <= test)
        self.assertFalse(test.intersection(splits["train"] + splits["validation"]))
        counts = Counter(p.split("/")[0] for p in splits["test"])
        self.assertEqual(counts, dict.fromkeys(CORE, 20))

    def test_balance(self) -> None:
        for classes, n in ((14, 10), (20, 10)):
            labels = list(range(classes)) * 60
            exclude = set(random.Random(SEED).sample(range(len(labels)), 64))
            ids = balanced(labels, classes, n, exclude)
            self.assertFalse(exclude.intersection(ids))
            self.assertEqual(len(set(ids)), classes * n)
            self.assertEqual(Counter(labels[j] for j in ids), dict.fromkeys(
                range(classes), n
            ))

    def test_disjoint(self) -> None:
        rows = [{"index": "x", "sha256": "abc"}]
        check_disjoint(rows, {"a"}, {"def"})
        with self.assertRaises(ValueError):
            check_disjoint(rows, {"x"}, {"def"})
        with self.assertRaises(ValueError):
            check_disjoint(rows, {"a"}, {"abc"})


class WorkerTests(unittest.TestCase):
    def test_loading(self) -> None:
        found = 0
        for path in ROOT.glob("*.py"):
            tree = ast.parse(path.read_text())
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call):
                    continue
                name = ast.unparse(call.func).split(".")[-1]
                flags = {arg.arg: arg.value for arg in call.keywords}
                if name in ("from_pretrained", "load_dataset"):
                    self.assertIs(ast.literal_eval(flags["trust_remote_code"]), False)
                if name == "from_pretrained":
                    found += 1
                    if ast.unparse(call.func).split(".")[0] != "processor":
                        self.assertIs(ast.literal_eval(flags["use_safetensors"]), True)
        self.assertEqual(found, 2)

    def test_resources(self) -> None:
        tree = ast.parse((ROOT / "modal_app.py").read_text())
        expected = {
            "preflight": (2, 8192, 600, 180),
            "micro_gate": (2, 16384, 840, 120),
            "run_graft": (4, 24576, 7200, 300),
        }
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name not in expected:
                continue
            cpu, mb, timeout, startup = expected.pop(fn.name)
            decorator, = fn.decorator_list
            args = {arg.arg: arg.value for arg in decorator.keywords}
            self.assertEqual(ast.literal_eval(args["cpu"]), (cpu, cpu))
            self.assertEqual(ast.literal_eval(args["memory"]), (mb, mb))
            self.assertEqual(ast.literal_eval(args["timeout"]), timeout)
            self.assertEqual(ast.literal_eval(args["startup_timeout"]), startup)
            self.assertEqual(ast.literal_eval(args["retries"]), 0)
            self.assertNotIn("serialized", args)
        self.assertFalse(expected)
