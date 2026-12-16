import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from muat import data_splits as splits
from muat import metrics
from muat.corpus import download, prefix_indices
from muat.integrity import ROOT, TREE, verify
from muat.reporting import (
    load_run, markdown, persist, sanitize, selected_arms, validate,
)


def row(i, subject=None):
    return {
        "case_id": i,
        "requested_rewrite": {
            "subject": subject or str(i),
            "target_new": {"str": "Paris"},
            "target_true": {"str": "New York"},
        },
    }


class Integrity(unittest.TestCase):
    def test_tree(self):
        self.assertEqual(verify(), TREE)

    def test_manifest(self):
        files = json.loads((ROOT / "manifest.json").read_text())
        self.assertEqual(len(files), 141)
        self.assertEqual(sum((ROOT / f).stat().st_size for f in files), 522388)

    def test_license(self):
        self.assertTrue((ROOT / "LICENSE").read_text().startswith("MIT License"))

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "manifest.json").write_text("{}")
            with self.assertRaises(ValueError):
                verify(Path(tmp))

    def test_cache_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x").write_bytes(b"xyz")
            digest = hashlib.sha256(b"xyz").hexdigest()
            self.assertEqual(download(Path(tmp), "x"), digest)

    def test_cache_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x").write_bytes(b"xyz")
            with self.assertRaises(ValueError):
                download(Path(tmp), "x", 2)


class Splits(unittest.TestCase):
    def test_paper_order(self):
        rows = list(map(row, range(1400)))
        dev, test = splits.partition(rows, 400, 1000)
        self.assertEqual(test, rows[:1000])
        self.assertEqual(dev, rows[1000:])

    def test_unicode(self):
        self.assertEqual(splits.normalize("  ＰＡＲＩＳ\tVille "), "paris ville")

    def test_empty(self):
        with self.assertRaises(ValueError):
            splits.normalize("  ")

    def test_duplicate_case(self):
        with self.assertRaises(ValueError):
            splits.validate([row(5)], [row("5", "other")])

    def test_duplicate_subject(self):
        with self.assertRaises(ValueError):
            splits.validate([row(1, "A B")], [row(2, " a  b ")])

    def test_skip_overlap(self):
        rows = list(map(row, range(1000))) + [row(1000, "999"), row(1001)]
        dev, _ = splits.partition(rows, 1, 1)
        self.assertEqual(dev, [row(1001)])

    def test_timing_reservation(self):
        rows = list(map(row, range(1600)))
        for size in (1, 100, 1000, 1100):
            dev, test = splits.partition(rows, 400, size)
            self.assertEqual(dev, rows[1000:1400])
            self.assertEqual(test, rows[:min(size, 1000)] + rows[1475:475 + size])

    def test_causal_indices(self):
        rows = list(map(row, range(10)))
        pool = ["Paris", "Rome", "Italy", "Spare", "Another"]
        before = prefix_indices(pool, rows, 1, 2)
        for r in rows[1:]:
            r["requested_rewrite"].update(
                target_new={"str": "Rome"}, target_true={"str": "Italy"}
            )
        self.assertEqual(before, [1, 2])
        self.assertEqual(prefix_indices(pool, rows, 1, 2), before)
        self.assertEqual(prefix_indices(pool, rows, 10, 2), [3, 4])
        with self.assertRaises(ValueError):
            prefix_indices(pool, rows, 10, 3)


    def test_exhaustion(self):
        with self.assertRaises(ValueError):
            splits.partition([row(1)], 1, 1)

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            splits.partition([], 0, 0)

    def test_banned_targets(self):
        self.assertEqual(splits.exclusions([row(1)]), {"paris", "new york"})

    def test_target_in_anchor(self):
        for phrase in ("Paris!", "NEW   YORK city"):
            with self.assertRaises(ValueError):
                splits.check_anchor(phrase, splits.exclusions([row(1)]))

    def test_short_targets(self):
        banned = {"no", "us", "rome", "pop", "man", "art"}
        splits.check_anchor("Not because Parisian romances chart popularity.", banned)
        for text in ("No!", "the US.", "in Rome", "POP", "a man", "fine art"):
            with self.assertRaises(ValueError):
                splits.check_anchor(text, banned)

    def test_dev_targets_only(self):
        sealed = {"case_id": 0, "requested_rewrite": {"subject": "sealed"}}
        rows = [sealed] + list(map(row, range(1, 1001)))
        dev, _ = splits.partition(rows, 1, 1)
        self.assertEqual(splits.exclusions(dev), {"paris", "new york"})

    def test_clean_anchor(self):
        splits.check_anchor("An unrelated passage", splits.exclusions([row(1)]))

    def test_only_dev(self):
        dev = [row(1)]
        seen = []

        def evaluate(rows, setting):
            self.assertIs(rows, dev)
            seen.append(setting)
            return dict(preference_score=setting.beta, anchor_ppl_ratio=1)

        self.assertEqual(splits.select(dev, evaluate, False).beta, 0.25)
        self.assertEqual(len(seen), 2)
        splits.select(dev, evaluate, True)
        self.assertEqual(len(seen), 6)

    def test_penalty(self):
        value = splits.objective(dict(preference_score=0.8, anchor_ppl_ratio=1.25))
        self.assertAlmostEqual(value, 0.6)

    def test_no_bonus(self):
        value = splits.objective(dict(preference_score=0.8, anchor_ppl_ratio=0.8))
        self.assertEqual(value, 0.8)


class Metrics(unittest.TestCase):
    def test_harmonic(self):
        self.assertAlmostEqual(metrics.harmonic(1, 0.5, 0.25), 3 / 7)

    def test_zero(self):
        self.assertEqual(metrics.harmonic(1, 0, 1), 0)

    def test_negative(self):
        with self.assertRaises(ValueError):
            metrics.harmonic(-1)

    def test_sample(self):
        self.assertEqual(metrics.sample(list(range(10)), 2), [2, 7])

    def test_sample_cap(self):
        self.assertEqual(metrics.sample([1], 200), [1])

    def test_disabled(self):
        self.assertEqual(metrics.sample([1], 0), [])

    def test_retention(self):
        cases = [
            dict(efficacy=[(1, 2, i > 1)], generalization=[(0, 1, True)],
                 specificity=[(1, 0, False)])
            for i in range(10)
        ]
        result = metrics.summarize(cases, 1)
        self.assertEqual(result["early_retention"], 0)
        self.assertEqual(result["efficacy_acc"], 0.8)
        self.assertEqual(result["efficacy_success"], 1)
        self.assertLess(result["specificity_diff"], 0)
        self.assertEqual(result["harmonic_score"], 0)

    def test_preference_and_accuracy(self):
        case = {k: [(1, 2, False)] for k in (
            "efficacy", "generalization", "specificity"
        )}
        result = metrics.summarize([case], 1)
        self.assertEqual(result["preference_score"], 1)
        self.assertEqual(result["harmonic_score"], 0)
        self.assertEqual(splits.objective(dict(result, anchor_ppl_ratio=1)), 1)
        output = {"checkpoints": [dict(result, batch=1, anchor_ppl=10)]}
        text = markdown(dict(run_id="a", status="ok", trajectories={"arm": output}))
        self.assertIn("S (NLL preference)", text)
        self.assertIn("Harmonic greedy accuracy", text)

    def test_sanitize(self):
        self.assertEqual(sanitize({"x": [float("nan")]}), {"x": [None]})

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = dict(run_id="abc", config={"mode": "hillclimb"}, status="frozen")
            persist(root, report)
            self.assertEqual(json.loads((root / "alphaedit-hillclimb.json")
                                        .read_text()), report)
            self.assertIn("frozen", (root / "alphaedit-hillclimb.md").read_text())

    def test_stop_guard(self):
        with self.assertRaises(ValueError):
            validate(dict(mode="reproduce", model="gpt2-xl", stop_before_test=True))


class Checkpoints(unittest.TestCase):
    def test_resume_frozen(self):
        config = dict(mode="hillclimb", stop_before_test=True)
        run_id = "a" * 32
        with tempfile.TemporaryDirectory() as tmp:
            report = dict(run_id=run_id, config=config, tree=TREE, status="frozen")
            persist(Path(tmp) / run_id, report)
            config["stop_before_test"] = False
            resumed = load_run(Path(tmp), run_id, config, TREE)
            self.assertEqual(resumed["status"], "running")
            with self.assertRaises(ValueError):
                load_run(Path(tmp), run_id, config, "changed")

    def test_arm_subset(self):
        self.assertEqual(
            selected_arms(dict(mode="reproduce", arms="NSE,Origin")),
            ("Origin", "NSE"),
        )
        for names in ("NSE,NSE", "unknown", "AlphaEdit-CascadeCov"):
            with self.assertRaises(ValueError):
                selected_arms(dict(mode="reproduce", arms=names))

    def test_static_anchor_roster(self):
        for mode in ("reproduce", "hillclimb"):
            roster = selected_arms(dict(mode=mode))
            self.assertEqual(roster[roster.index("AlphaEdit") + 1],
                             "AlphaEdit-StaticAnchor")

    def test_surviving_pool(self):
        pool = ["Paris", "Rome", "Milan", "Lyon", "New York"]
        records = [row(1), row(2)]
        records[1]["requested_rewrite"]["target_new"]["str"] = "Rome"
        self.assertEqual(prefix_indices(pool, records, 0), list(range(5)))
        self.assertEqual(prefix_indices(pool, records, 1), [1, 2, 3])
        self.assertEqual(prefix_indices(pool, records, 2), [2, 3])
        self.assertEqual(prefix_indices(pool, records, 1, 2), [1, 2])

    def test_timing(self):
        config = dict(
            mode="dev-timing", model="gpt2-xl", num_edits=100, num_batches=10,
            dev_batches=4, mom2_samples=0, anchor_count=1024, generation_cases=0,
            stop_before_test=False,
        )
        validate(config)
        self.assertEqual(selected_arms(config), ("AlphaEdit", "AlphaEdit-CascadeCov"))
        with self.assertRaises(ValueError):
            validate(dict(config, mom2_samples=1))

    def test_change_arm_shard(self):
        config = dict(mode="reproduce", stop_before_test=False, arms="NSE")
        run_id = "b" * 32
        with tempfile.TemporaryDirectory() as tmp:
            report = dict(run_id=run_id, config=config, tree=TREE, status="paused")
            persist(Path(tmp) / run_id, report)
            changed = dict(config, arms="AlphaEdit")
            resumed = load_run(Path(tmp), run_id, changed, TREE)
            self.assertEqual(resumed["config"]["arms"], "AlphaEdit")

    def test_invalid_run(self):
        with self.assertRaises(ValueError):
            load_run(Path("."), "../cache", {}, TREE)
