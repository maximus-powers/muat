"""Read-only training bank inspection and order-preserving SFT restoration."""

from __future__ import annotations

import ast
import dataclasses
import io
import json
import random
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from muat import modal_runner
from muat.probes import SFT_V03_TRAINED_MEDIA
from muat.runner_ast import verify_runner_hygiene
from muat.sft_bank import digest
from muat.sft_bank_diagnostic import TrainKeys, _audit_arm, replay_schedule
from muat.sft_bank_metrics import (
    centroid_basis,
    energy_decomposition,
    evaluate_transform,
    unwhiten,
)
from muat.sft_resume import restore_hypermod
from muat.sft_steps import StepCheckpoint, checkpoint_audit, family_tasks, sample_batch
from muat.sft_training import create_model

try:
    import torch
except ImportError:
    torch = None


class DiagnosticTests(unittest.TestCase):
    def test_read_only_worker(self):
        info = verify_runner_hygiene()
        name = "run_diagnose_sft_bank_remote"
        self.assertEqual(info["timeouts"][name], modal_runner.PREFLIGHT_TIMEOUT_SEC)
        tree = ast.parse(Path(modal_runner.__file__).read_text())
        worker = next(n for n in tree.body if getattr(n, "name", "") == name)
        opts = {kw.arg: kw.value for kw in worker.decorator_list[0].keywords}
        self.assertIsNone(ast.literal_eval(opts["gpu"]))
        self.assertEqual(ast.literal_eval(opts["secrets"]), [])
        self.assertEqual(ast.literal_eval(opts["retries"]), 0)
        self.assertEqual(
            ast.unparse(opts["volumes"].body), "{'/vol': run_volume.read_only()}"
        )
        for key, value in (("cpu", "PREFLIGHT_CPU"), ("memory", "PREFLIGHT_MEM_MB")):
            self.assertEqual(ast.unparse(opts[key]), f"({value}, {value})")

    def test_dispatch_without_reservation(self):
        output = io.StringIO()
        with (
            patch.object(modal_runner, "run_diagnose_sft_bank_remote") as worker,
            patch.object(modal_runner, "verify_runner_ast"),
            patch.object(modal_runner, "_load_sibling") as loader,
            redirect_stdout(output),
        ):
            for invalid in ("", " ", "../other"):
                with self.assertRaises(ValueError):
                    modal_runner.main(mode="diagnose-sft-bank", source_run_id=invalid)
            worker.remote.return_value = {"arms": {}}
            modal_runner.main(mode="diagnose-sft-bank", source_run_id="run")
            worker.remote.assert_called_once_with(source_run_id="run")
            loader.assert_not_called()
        self.assertEqual(json.loads(output.getvalue()), {"arms": {}})

    def test_only_training_keys(self):
        split = {"train": ["a", "b"], "dev": ["c"]}
        keys = TrainKeys(split)
        lookup = Mock()
        rows = type("Rows", (), {"__getitem__": lookup})()
        for name in (*SFT_V03_TRAINED_MEDIA, "examples"):
            for task in split["train"]:
                keys.read(name, rows, task)
        with self.assertRaisesRegex(ValueError, "non-training"):
            keys.read("gte", rows, "c")
        self.assertEqual(lookup.call_count, 14)
        report = keys.report()
        self.assertTrue(report["train_keys_exact_match"])
        self.assertEqual(report["accessed_dev_keys_count"], 0)
        self.assertTrue(report["packed_file_contains_dev_bytes"])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            TrainKeys({**split, "dev": ["b"]})

    def test_replay_includes_example_draws(self):
        tasks = list("abcdefghi")
        split = {"train": tasks, "groups": {t: t for t in tasks}}
        examples = {t: range(1 + i) for i, t in enumerate(tasks)}
        counts = dict.fromkeys(tasks, 4)
        rows = {t: [(t, d) for d in range(4)] for t in tasks}
        rng = random.Random(42)
        batches = []
        for _ in range(3):
            batch, _ = sample_batch(rng, family_tasks(split), rows, examples)
            batches.append(batch)
        checkpoint = {"step": 3, "py_rng_state": rng.getstate()}
        report = replay_schedule(split, counts, examples, 42, 3, checkpoint)
        self.assertEqual(report["sampling_schedule_sha256"], digest(batches))
        self.assertTrue(report["checkpoint_py_rng_matches_replay"])
        changed = replay_schedule(split, counts, examples, 17, 3, checkpoint)
        self.assertFalse(changed["checkpoint_py_rng_matches_replay"])

    def test_checkpoint_reports_all_mismatches_before_loading(self):
        order = {"v_proj": 0, "q_proj": 1}
        saved = {
            "identity": "old",
            "step": 4,
            "losses": [0],
            "norms": [],
            "module_order": order,
        }
        loader = Mock(return_value=saved)
        checkpoint = StepCheckpoint(Path("arm"), "new", 1, Mock())
        model = Mock(module_to_int={"v_proj": 1, "q_proj": 0})
        optimizer = Mock()
        with (
            patch.dict("sys.modules", {"torch": SimpleNamespace(load=loader)}),
            patch.object(Path, "exists", return_value=True),
        ):
            self.assertEqual(checkpoint.peek_module_order(), order)
            with self.assertRaises(ValueError) as error:
                checkpoint.restore(model, optimizer, Mock(), random.Random(), 3)
        for part in (
            "identity='old' expected 'new'",
            "step=4 expected 1..3",
            "losses_len=1 expected 4",
            "norms_len=0 expected 4",
            "module_order={'v_proj': 0",
        ):
            self.assertIn(part, str(error.exception))
        model.load_state_dict.assert_not_called()
        optimizer.load_state_dict.assert_not_called()
        loader.assert_called_with(
            checkpoint.path, map_location="cpu", weights_only=True
        )
        saved.update(step=1, norms=[0])
        audit = checkpoint_audit(saved, "old", 3, model.module_to_int)
        self.assertEqual(audit["failed_predicates"], ["module_order_matches"])

    def test_final_checkpoint_binding_is_explicit(self):
        order = {"v_proj": 0, "q_proj": 1}
        state = {f"heads.{name}.weight": object() for name in order}
        model = Mock(module_to_int=order)
        with (
            patch("muat.sft_resume._load_state", return_value=state),
            patch("muat.sft_resume.create_model", return_value=model) as create,
        ):
            restore_hypermod(None, 42, Path("hypermod.pt"), bind_head_order=True)
            create.assert_called_once_with(None, 42, module_order=order)
            model.load_state_dict.assert_called_once_with(state, strict=True)

    def test_order_bound_at_construction_and_scoped_to_one_arm(self):
        original = SimpleNamespace(target_modules={"q_proj", "v_proj"})
        backbone = SimpleNamespace(
            peft_config={"default": original},
            device="meta",
            config=SimpleNamespace(num_hidden_layers=32),
        )

        def construct(args, kind, device, model, layers, width):
            return model.peft_config["default"]

        modules = {
            "hyper_llm_modulator.configs": SimpleNamespace(
                TrainingArguments=dataclasses.make_dataclass("Arguments", [])
            ),
            "hyper_llm_modulator.hyper_modulator": SimpleNamespace(
                create_hypermod=construct
            ),
        }
        with (
            patch.dict("sys.modules", modules),
            patch("muat.sft_training.set_deterministic"),
        ):
            order = {"q_proj": 1, "v_proj": 0}
            result = create_model(backbone, 42, module_order=order)
            self.assertEqual(result.target_modules, ["v_proj", "q_proj"])
            self.assertIs(create_model(backbone, 42), original)
            for bad in ({"q_proj": 0}, {"q_proj": 1, "v_proj": 1}):
                with self.assertRaisesRegex(ValueError, "module_order"):
                    create_model(backbone, 42, module_order=bad)


@unittest.skipIf(torch is None, "requires PyTorch")
class MetricTests(unittest.TestCase):
    def setUp(self):
        self.families = [[0, 1], [2], [3, 4]]
        self.x = torch.randn(
            5, 4, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(8)
        )

    def test_arm_audit_compares_the_final_state_without_opening_dev(self):
        names = list("abcdefgh")
        split = {"train": names, "groups": {t: t for t in names}}
        order = {"v_proj": 0, "q_proj": 1}
        state = {
            "heads.v_proj.weight": self.x[0],
            "heads.q_proj.weight": self.x[1],
            "layer_type_encoder.0.weight": self.x[2, :2],
        }
        rng = random.Random(42)
        examples = {t: range(5) for t in names}
        sample_batch(rng, family_tasks(split), dict.fromkeys(names, range(4)), examples)
        checkpoint = {
            "identity": "bank",
            "step": 1,
            "losses": [0],
            "norms": [0],
            "module_order": order,
            "hypermod_state": state,
            "py_rng_state": rng.getstate(),
        }
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save(checkpoint, folder / "step_ckpt.pt")
            torch.save(state, folder / "hypermod.pt")
            (folder / "dev_eval.json").write_bytes(b"invalid")
            before = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
            report = _audit_arm(
                folder,
                "bank",
                {"seed": 42, "sft_steps": 1},
                {"q_proj": 0, "v_proj": 1},
                split,
                torch.zeros(8, 4, 8),
                examples,
            )
            after = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
            self.assertEqual(before, after)
        self.assertEqual(report["failed_predicates"], ["module_order_matches"])
        self.assertTrue(report["saved_order_matches_heads"])
        self.assertTrue(report["checkpoint_py_rng_matches_replay"])
        self.assertEqual(report["max_abs_tensor_diff"], 0.0)
        self.assertEqual(report["step_heads"], report["final_heads"])
        json.dumps(report, allow_nan=False)

    def test_energy_and_weights(self):
        report = energy_decomposition(self.x, self.families)
        fractions = [v for k, v in report.items() if k.endswith("_frac")]
        self.assertEqual(len(fractions), 3)
        self.assertAlmostEqual(sum(fractions), 1.0, delta=1e-9)
        weights = torch.arange(1, 9, dtype=torch.float32)
        state = {"effective_rank": torch.tensor(8), "singular_weights": weights}
        scores, spectrum = unwhiten(self.x * weights, state, 8)
        torch.testing.assert_close(scores, self.x)
        self.assertEqual(spectrum["theoretical_weight_ratio_ceiling"], 8)
        weights[1] = 0
        with self.assertRaisesRegex(ValueError, "rank"):
            unwhiten(self.x, state, 8)

    def test_centroid_fit_excludes_every_held_task(self):
        masks = []

        def inspect(scores, fit):
            masks.append(fit.clone())
            mean, basis, centered = centroid_basis(scores, fit)
            altered = scores.clone()
            altered[~fit] += 1000
            other_mean, other_basis, _ = centroid_basis(altered, fit)
            torch.testing.assert_close(mean, other_mean)
            torch.testing.assert_close(basis.T @ basis, other_basis.T @ other_basis)
            return mean, basis, centered

        with patch("muat.sft_bank_metrics.centroid_basis", side_effect=inspect):
            results = evaluate_transform(
                self.x, self.x, self.families, centroid_rank=8
            )
        for held, fit in zip(self.families, masks, strict=True):
            self.assertEqual((~fit).nonzero().flatten().tolist(), held)
        self.assertLessEqual(results["fold_rank_max"], 3)
        json.dumps(results, allow_nan=False)

    def test_retrieval_with_distinct_task_axes(self):
        x = torch.eye(5, dtype=torch.float64)[:, None, :].expand(-1, 4, -1)
        result = evaluate_transform(x, x, self.families)
        for key in (
            "task_top1_acc_equal_family",
            "task_top1_acc_equal_task",
            "within_family_top1_acc",
            "lodo_family_cosine_margin",
            "half_split_margin",
        ):
            self.assertAlmostEqual(result[key], 1.0)
