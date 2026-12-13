"""Read-only continuation, strict checkpoint verification and benchmark custody."""

from __future__ import annotations

import json
import math
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from muat import modal_runner, sft_gate
from muat import sft_resume as resume
from muat.data import load_lots_of_loras_split
from muat.probes import SFT_TRAINED_MEDIA
from muat.recon_training import resolve_split
from muat.runtime import sha256_file, write_json_atomic

try:
    import torch
except ImportError:
    torch = None

ACTIVE = "muat_probes_concat"
RESTORED = ("gte", ACTIVE, "muat_probes", "passive_backbone_concat")
CONTROLS = ["shuffled", "constant"]
PRE = "sft_resumed_prebranch_dev.json"
GATE = "sft_dev_gate_receipts.json"
SUMMARY = "train_sft_summary.json"
LOCK = "dataset_revisions.json"


def snapshot(root):
    return {
        p.relative_to(root): (
            p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None
        )
        for p in [root, *root.rglob("*")]
    }


class ResumeTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.source = root / "old" / "sft"
        self.output = root / "new" / "sft"
        self.official = root / "official.json"
        write_json_atomic(self.official, {
            "released_t2l": {"openbookqa": 0.74},
            "reproduction_label": "Exact Upstream Repro",
        })
        write_json_atomic(self.source / LOCK, {"dataset": "a" * 40})
        for name in RESTORED:
            path = self.source / "hypermods" / name
            path.mkdir(parents=True)
            (path / "hypermod.pt").write_text(name)
            if name != "gte":
                (path / "projector.pt").write_text(name)
        self.before = snapshot(self.source)
        self.split = resolve_split(load_lots_of_loras_split(), "clean_family_disjoint")
        self.groups = [self.split["groups"][t] for t in self.split["dev"]]
        self.commits = []
        self.scored = []
        self.trained = []
        self.score = Mock(side_effect=self.benchmark)
        self.matched = {ACTIVE: 1.0}
        self.stats = {"min_norm": 0.1, "mean_cosine": 0.5}
        state = {
            "heads.q_proj.weight": 0, "heads.v_proj.weight": 0,
            "AB_offset.A.v_proj": 0, "AB_offset.A.q_proj": 0,
        }
        self.load = stack.enter_context(patch.object(resume, "_load_state"))
        self.load.return_value = state
        self.hypermod = Mock(module_to_int={"q_proj": 0, "v_proj": 1})
        self.hypermod.eval.return_value = self.hypermod
        param = Mock(requires_grad=True)
        param.numel.return_value = 100
        self.hypermod.parameters.return_value = [param]
        stack.enter_context(
            patch.object(resume, "create_model", return_value=self.hypermod)
        )
        stack.enter_context(patch.object(resume, "free_cuda"))
        stack.enter_context(patch.object(resume, "dev_scores", self.dev_scores))
        self.train = stack.enter_context(
            patch.object(resume, "train_medium", side_effect=self.train_control)
        )

    def read(self, name):
        return json.loads((self.output / name).read_text())

    def commit(self):
        self.assertEqual(snapshot(self.source), self.before)
        if not self.commits:
            self.assertFalse((self.output / GATE).exists())
            self.assertFalse((self.output / SUMMARY).exists())
            self.assertEqual(self.trained, [])
            self.assertEqual(self.scored, ["origin", *RESTORED])
            self.assertEqual(self.read(PRE)["groups"], self.groups)
            self.commits.append("prebranch")
        else:
            self.assertFalse(self.read(GATE)["benchmarks_opened"])
            self.commits.append(self.read(SUMMARY)["benchmarks_opened"])

    def dev_scores(self, model, dev, examples, hypermod=None, embeddings="origin"):
        self.scored.append(embeddings)
        self.assertEqual(dev, self.split["dev"])
        diag = self.matched.get(embeddings, 2.0)
        other = 3.0 if embeddings == ACTIVE else diag
        matrix = [
            [diag if a == b else other for b in self.groups] for a in self.groups
        ]
        return matrix, self.stats.copy() if hypermod else {}

    def train_control(self, model, train, examples, name, *, steps, seed, path):
        self.assertEqual(self.commits, ["prebranch"])
        self.assertEqual((steps, seed), (2500, 42))
        self.assertEqual(path, self.output / "hypermods" / name / "hypermod.pt")
        self.assertFalse(path.exists())
        self.trained.append(name)
        path.parent.mkdir(parents=True)
        path.write_text(name)
        return self.hypermod, {"trainable_params": 100}

    def benchmark(self, *, checkpoint_paths):
        self.assertEqual(self.commits, ["prebranch", False, True])
        self.assertTrue(self.read(SUMMARY)["benchmarks_opened"])
        self.assertEqual(set(checkpoint_paths), set(SFT_TRAINED_MEDIA))
        for name, path in checkpoint_paths.items():
            root = self.source if name in RESTORED else self.output
            self.assertEqual(path, root / "hypermods" / name / "hypermod.pt")
            self.assertEqual(path.read_text(), name)
        return {ACTIVE: {"openbookqa": 0.6}}

    def execute(self, **kwargs):
        resume.prepare_resume(self.output, self.source)
        (self.output / LOCK).write_bytes((self.source / LOCK).read_bytes())
        digest = resume.verify_revisions(self.source, self.output)
        result = resume.run_resume_sft_core(
            self.output, self.source, model=Mock(), split=self.split, examples={},
            conditioning={name: name for name in SFT_TRAINED_MEDIA},
            provenance={
                "hypermods": {}, "dataset_revisions_sha256": digest,
                "projectors": {
                    name: {"projector_sha256": sha256_file(
                        self.source / "hypermods" / name / "projector.pt"
                    )}
                    for name in RESTORED[1:]
                },
            },
            score=self.score, official_repro_receipt=self.official,
            on_commit=self.commit, **kwargs,
        )
        self.assertEqual(result, self.read(SUMMARY))
        self.assertEqual(result["receipts_sha256"], sha256_file(self.output / GATE))
        self.assertEqual(
            result["prebranch_receipt_sha256"], sha256_file(self.output / PRE)
        )
        pre = self.read(PRE)
        self.assertEqual(pre["source_run_id"], "old")
        self.assertEqual(pre["dev_tasks"], self.split["dev"])
        self.assertEqual(pre["families"], list(dict.fromkeys(self.groups)))
        self.assertEqual(set(pre["task_nll"]), {"origin", *RESTORED})
        self.assertEqual(pre["trainable_params"], dict.fromkeys(RESTORED, 100))
        for name in RESTORED:
            meta = pre["provenance"]["hypermods"][name]
            path = self.source / "hypermods" / name / "hypermod.pt"
            self.assertEqual(meta["sha256"], sha256_file(path))
            self.assertEqual(meta["bytes"], path.stat().st_size)
            self.assertEqual(result["task_nll"][name], pre["task_nll"][name])
        self.assertEqual(snapshot(self.source), self.before)
        return result

    def test_ties_stop_before_controls(self):
        self.matched[ACTIVE] = 2.0

        def tie(matrix, seed):
            return {**sft_gate.specificity(matrix, seed), "p_value": 0.05}

        with patch.object(resume, "specificity", tie):
            result = self.execute()
        self.assertEqual(self.commits, ["prebranch", False])
        self.train.assert_not_called()
        self.score.assert_not_called()
        for doc in (result, self.read(GATE)):
            self.assertEqual(doc["status"], "early_dev_stop_necessary_condition_failed")
            self.assertFalse(doc["benchmarks_opened"])
            self.assertFalse(doc["completed_seven_arm_comparison"])
            self.assertEqual(doc["unevaluated_controls"], CONTROLS)
            self.assertEqual(doc["gate_passed"], {ACTIVE: False})
            self.assertEqual(doc["failed_predicates"], [
                "matched_nll_lt_origin", "p_value_lt_0_05",
            ])
            self.assertEqual(set(doc["media"]), {"origin", *RESTORED})

    def test_other_thresholds_are_strict(self):
        predicates = resume.necessary_predicates({
            "origin": {"matched_nll": 2.0},
            ACTIVE: {
                "matched_nll": 1.0, "margin": 0, "p_value": 0.01,
                "mean_cosine": 0.995, "min_norm": 1e-6,
            },
        })
        self.assertEqual([k for k, v in predicates.items() if not v], [
            "margin_gt_zero", "mean_cosine_lt_0_995", "min_norm_gt_1e_6",
        ])

    def test_eligible_but_shuffled_wins(self):
        self.matched["shuffled"] = 0.9
        result = self.execute()
        self.assertTrue(all(result["necessary_predicates"].values()))
        self.assertEqual(self.trained, CONTROLS)
        self.assertEqual(self.scored, ["origin", *RESTORED, *CONTROLS])
        self.assertTrue(result["completed_seven_arm_comparison"])
        self.assertFalse(result["gate_passed"][ACTIVE])
        self.assertFalse(result["benchmarks_opened"])
        self.assertEqual(result["unevaluated_controls"], [])
        self.score.assert_not_called()

    def test_open_only_after_full_gate(self):
        result = self.execute()
        self.assertEqual(result["status"], "completed_seven_arm_gate")
        self.assertEqual(self.trained, CONTROLS)
        self.assertEqual(self.scored, ["origin", *RESTORED, *CONTROLS])
        self.assertEqual(self.commits, ["prebranch", False, True, True])
        self.assertTrue(result["gate_passed"][ACTIVE])
        self.assertEqual(result["failed_predicates"], [])
        self.assertEqual(result["benchmark_scores"][ACTIVE]["openbookqa"], 0.6)
        test = result["media"][ACTIVE]["permutation"]
        self.assertEqual(test["n_permutations"], 10000)
        self.score.assert_called_once()

    def test_explicit_stop_after_pass(self):
        self.official.unlink()
        result = self.execute(stop_before_benchmarks=True)
        self.assertTrue(result["gate_passed"][ACTIVE])
        self.assertFalse(result["benchmarks_opened"])
        self.score.assert_not_called()

    def test_checkpoint_changed_during_control_training(self):
        def changed(*args, **kwargs):
            result = self.train_control(*args, **kwargs)
            (self.source / "hypermods" / ACTIVE / "hypermod.pt").write_text("changed")
            return result

        self.train.side_effect = changed
        with self.assertRaisesRegex(ValueError, "Source hypermod changed"):
            self.execute()
        self.assertFalse((self.output / GATE).exists())
        self.score.assert_not_called()

    def test_wrong_reproduction_label(self):
        write_json_atomic(self.official, {
            "released_t2l": {"openbookqa": 1}, "reproduction_label": "port",
        })
        with self.assertRaisesRegex(ValueError, "official"):
            self.execute()
        self.assertEqual(self.commits, ["prebranch", False])
        self.score.assert_not_called()

    def test_missing_files_and_alias(self):
        for path in (
            self.source / LOCK,
            self.source / "hypermods" / ACTIVE / "projector.pt",
            self.source / "hypermods" / "gte" / "hypermod.pt",
        ):
            data = path.read_bytes()
            path.unlink()
            with self.assertRaises(ValueError):
                resume.prepare_resume(self.output, self.source)
            path.write_bytes(data)
        self.output.parent.symlink_to(self.source.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            resume.prepare_resume(self.output, self.source)
        self.assertFalse((self.source / SUMMARY).exists())

    def test_revisions_differ(self):
        write_json_atomic(self.output / LOCK, {"dataset": "b" * 40})
        with self.assertRaises(ValueError):
            resume.verify_revisions(self.source, self.output)

    def test_wrong_head_order(self):
        self.hypermod.module_to_int = {"v_proj": 0, "q_proj": 1}
        with self.assertRaisesRegex(ValueError, "head order"):
            self.execute()
        self.hypermod.load_state_dict.assert_not_called()
        self.assertFalse((self.output / SUMMARY).exists())

    def test_auxiliary_modules_incomplete(self):
        del self.load.return_value["AB_offset.A.v_proj"]
        with self.assertRaisesRegex(ValueError, "Module set"):
            self.execute()
        self.assertFalse((self.output / SUMMARY).exists())

    def test_nonfinite_nll(self):
        self.matched[ACTIVE] = math.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.execute()
        self.assertFalse((self.output / PRE).exists())
        self.assertFalse((self.output / SUMMARY).exists())

    def test_nonfinite_diversity(self):
        self.stats["mean_cosine"] = math.inf
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(self.commits, [])
        self.assertFalse((self.output / GATE).exists())

    def test_resume_dispatch(self):
        runner = modal_runner
        metadata = runner.verify_runner_ast()
        billing = Mock()
        billing.reserve_run.return_value = (None, "")
        with (
            patch.object(runner, "run_resume_sft_remote") as worker,
            patch.object(runner, "_load_sibling", return_value=billing),
            patch.object(runner, "verify_runner_ast", return_value=metadata),
            patch("builtins.print"),
        ):
            worker.remote.return_value = {}
            runner.main(
                mode="resume-sft", run_id="new", source_run_id="old", approve_7b=True,
                eval_benchmarks=True, benchmarks="openbookqa",
            )
        self.assertEqual(billing.reserve_run.call_args.args[4:6], (7800, 7800))
        worker.remote.assert_called_once()
        self.assertEqual(worker.remote.call_args.args, ("new",))
        settings = worker.remote.call_args.kwargs
        self.assertEqual(settings["source_run_id"], "old")
        self.assertEqual(settings["gate_medium"], ACTIVE)
        self.assertEqual(settings["sft_steps"], 2500)
        self.assertTrue(settings["eval_benchmarks"])
        self.assertEqual(settings["benchmarks"], "openbookqa")

    def test_worker_uses_distinct_directories(self):
        runner = modal_runner
        worker = runner.run_resume_sft_remote
        if runner.modal is not None:
            worker = worker.get_raw_f()
        with (
            patch.object(runner, "_setup_remote_paths"),
            patch("muat.remote_jobs.train_sft_job", return_value={}) as job,
        ):
            worker(
                "new", source_run_id="old", approve_7b=True,
                official_repro_receipt="runs/released/summary.json",
                split_mode="clean_family_disjoint", backend="vllm", eval_limit=0,
                gate_medium=ACTIVE, seed=42, sft_steps=2500, benchmarks="all",
            )
        self.assertEqual(job.call_args.args[0], Path("/vol/runs/new/sft"))
        self.assertEqual(job.call_args.kwargs["source_dir"], Path("/vol/runs/old/sft"))
        self.assertEqual(job.call_args.kwargs["benchmarks"], "openbookqa")

    def test_invalid_runner_settings(self):
        runner = modal_runner
        timeouts = runner.verify_runner_ast()["timeouts"]
        self.assertEqual(timeouts["run_resume_sft_remote"], 7800)
        args = dict(
            mode="resume-sft", run_id="new", source_run_id="old", approve_7b=True
        )
        for key, value in (
            ("run_id", "local_run"), ("run_id", "old"), ("source_run_id", ""),
            ("source_run_id", "../src"), ("split_mode", "published"),
            ("backend", "hf_peft"), ("eval_limit", 2), ("gate_medium", "gte"),
            ("sft_steps", 1), ("seed", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.main(**{**args, key: value})
        with self.assertRaises(PermissionError):
            runner.main(**{**args, "approve_7b": False})


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class TensorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "old" / "sft"
        self.output = Path(tmp.name) / "new" / "sft"
        self.raw = {}
        self.projectors = {}
        for name in RESTORED[1:]:
            self.raw[name] = {"task": torch.ones(1, 2)}
            projector = torch.nn.Linear(2, 1, bias=False).requires_grad_(False)
            projector.weight.zero_()
            self.projectors[name] = projector
            path = self.source / "hypermods" / name
            path.mkdir(parents=True)
            torch.save({"weight": torch.full((1, 2), 4e-7)}, path / "projector.pt")

    def restore(self):
        fitted = {name: {} for name in SFT_TRAINED_MEDIA}, self.projectors
        with patch.object(resume, "fit_conditioning", return_value=fitted):
            return resume.restore_conditioning(
                self.source, self.output, {}, {}, self.raw, 42, "digest"
            )

    def test_projectors_recomputed_with_saved_values(self):
        before = snapshot(self.source)
        inputs, projectors, provenance = self.restore()
        for name, projector in projectors.items():
            relative = Path("hypermods") / name / "projector.pt"
            digest = sha256_file(self.source / relative)
            record = provenance["projectors"][name]
            self.assertEqual(sha256_file(self.output / relative), digest)
            self.assertEqual(record["projector_sha256"], digest)
            self.assertAlmostEqual(record["recomputed_max_abs_diff"], 4e-7)
            self.assertAlmostEqual(inputs[name]["task"].item(), 8e-7)
            expected = projector(self.raw[name]["task"])
            self.assertTrue(torch.equal(inputs[name]["task"], expected))
        self.assertEqual(snapshot(self.source), before)

    def test_bad_projectors(self):
        path = self.source / "hypermods" / ACTIVE / "projector.pt"
        for state in (
            {"weight": torch.full((1, 2), 2e-6)}, {"weight": torch.zeros(1)},
            {"wrong": torch.zeros(1, 2)}, {"weight": torch.full((1, 2), math.nan)},
        ):
            torch.save(state, path)
            with self.assertRaises(ValueError):
                self.restore()
        self.assertFalse((self.output / SUMMARY).exists())

    def test_strict_hypermod_restore(self):
        path = self.source / "hypermod.pt"
        model = torch.nn.Module()
        model.module_to_int = {"q_proj": 0, "v_proj": 1}
        model.heads = torch.nn.ModuleDict({
            m: torch.nn.Linear(2, 1) for m in model.module_to_int
        })
        with patch.object(resume, "create_model", return_value=model):
            state = model.state_dict()
            torch.save(state, path)
            self.assertIs(resume.restore_hypermod(None, 42, path), model)
            self.assertFalse(model.training)
            torch.save(dict(reversed(list(state.items()))), path)
            with self.assertRaisesRegex(ValueError, "head order"):
                resume.restore_hypermod(None, 42, path)
            torch.save({**state, "extra": torch.ones(1)}, path)
            with self.assertRaises(RuntimeError):
                resume.restore_hypermod(None, 42, path)
            state["heads.q_proj.bias"].fill_(math.inf)
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                resume.restore_hypermod(None, 42, path)
