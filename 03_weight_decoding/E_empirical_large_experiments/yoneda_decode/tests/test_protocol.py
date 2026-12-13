"""Split, scoring and resource contracts without remote services."""

import importlib
import math
import sys
import unittest
from collections import Counter
from unittest.mock import MagicMock, patch

from yoneda_decode.protocol import (
    assignments,
    paired_family_assignments,
    scaling_table,
    vision_plan,
)
from yoneda_decode.reasoning import (
    CHOICES,
    PROBE_TRIPLES,
    RULES,
    TEST_TRIPLES,
    TRAIN_TRIPLES,
    examples,
)


class ProtocolTests(unittest.TestCase):
    def test_unseen_partition(self):
        fine = list(range(100)) * 10
        coarse = [v // 5 for v in fine]
        plan = vision_plan(fine, coarse)
        self.assertEqual(plan, vision_plan(fine, coarse))
        self.assertEqual(set(plan.seen).intersection(plan.unseen), set())
        self.assertEqual({v // 5 for v in plan.unseen}, set(range(20)))
        self.assertEqual(len(set(plan.probes)), 256)
        self.assertTrue(all(fine[i] in plan.seen for i in plan.probes))
        counts = Counter(coarse[i] for i in plan.probes)
        self.assertEqual(set(counts.values()), {12, 13})
        self.assertEqual(len({frozenset(t) for t in plan.tasks}), 48)
        for i, task in enumerate(plan.tasks):
            self.assertEqual(len(set(task)), 10)
            self.assertTrue(set(task) <= set(plan.seen if i < 40 else plan.unseen))

    def test_choice_families(self):
        self.assertEqual(len(RULES), 32)
        self.assertEqual(len(PROBE_TRIPLES), 64)
        self.assertEqual(len(TRAIN_TRIPLES), 320)
        self.assertEqual(len(TEST_TRIPLES), 128)
        all_triples = set(PROBE_TRIPLES) | set(TRAIN_TRIPLES) | set(TEST_TRIPLES)
        self.assertEqual(len(all_triples), 512)
        probes = examples(None)
        self.assertEqual(len(probes), 64)
        self.assertTrue(all(e.label == -1 and e.choices == CHOICES for e in probes))
        probe_prompts = {e.prompt for e in probes}
        signatures = set()
        for name, rule in RULES.items():
            data = examples(name)
            self.assertEqual(data, examples(name))
            self.assertEqual(len({e.prompt for e in data}), 448)
            self.assertTrue(probe_prompts.isdisjoint({e.prompt for e in data}))
            for e in data:
                self.assertEqual(e.choices, CHOICES)
                digits = tuple(map(int, e.prompt.split(": ")[1].split()[:3]))
                self.assertEqual(e.label, rule(*digits))
            cube_vals = [
                rule(i, j, k) for i in range(8) for j in range(8) for k in range(8)
            ]
            self.assertEqual(dict(Counter(cube_vals)), dict.fromkeys(range(4), 128))
            signatures.add(tuple(cube_vals))
        self.assertEqual(len(signatures), 32)

    def test_exact_randomization(self):
        for n in (6, 8):
            table = [[float(i == j) for i in range(n)] for j in range(n)]
            result = assignments(table)
            self.assertEqual(result["exact_p"], 1 / math.factorial(n))
            self.assertEqual(result["cyclic"], 0)
        self.assertEqual(assignments([[1, 1], [1, 1]])["exact_p"], 1)
        paired = [
            [float(i // 2 == j // 2 and i % 2 == j % 2) for j in range(6)]
            for i in range(6)
        ]
        whole = paired_family_assignments(paired)
        self.assertEqual(whole["assignments"], 6)
        self.assertEqual(whole["exact_p"], 1 / 6)
        self.assertEqual(whole["matched"], 1.0)

    def test_reservations(self):
        modal = MagicMock()
        modal.is_local.return_value = False
        modal.App.return_value.local_entrypoint.return_value = lambda f: f
        with patch.dict(sys.modules, {"modal": modal}):
            app = importlib.import_module("yoneda_decode.modal_app")
            for mode, (cpu, mem, timeout, startup) in app.LIMITS.items():
                worker = app.resources(mode)
                self.assertEqual(worker["cpu"], (cpu, cpu))
                self.assertEqual(worker["memory"], (mem, mem))
                self.assertEqual(worker["retries"], 0)
                seconds = worker["timeout"] + worker["startup_timeout"]
                self.assertEqual(seconds, timeout + startup)
                if mode == "micro-gate":
                    self.assertEqual(round(seconds * app.rate(mode), 6), 0.590131)
                if mode != "preflight":
                    self.assertEqual(worker["gpu"], "L40S")
                    with self.assertRaises(ValueError):
                        app.main(mode)

    def test_scaling_rows(self):
        vision = {"scaling": {"target": "ResNet-18"}}
        language = {"ranks": {str(r): {"scaling": {"rank": r}} for r in (16, 64, 512)}}
        rows = scaling_table(vision, language)
        self.assertEqual(rows[0]["decoded"], 10853)
        self.assertIsNone(rows[0]["peak_mb"])
        self.assertEqual(rows[1], vision["scaling"])
        self.assertEqual([row["rank"] for row in rows[2:]], [16, 64, 512])
