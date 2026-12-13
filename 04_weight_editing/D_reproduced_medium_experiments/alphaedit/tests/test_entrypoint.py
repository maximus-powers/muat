import importlib.util
import sys
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from muat.corpus import clean_batches
from muat.integrity import ROOT


class Batching(unittest.TestCase):
    def test_exact_chunks_and_reserved_prefix(self):
        budgets = []

        def collate(budget):
            budgets.append(budget)
            return lambda rows: [rows]

        def dataset(docs, tok, maxlen):
            return [{"input_ids": array("i", docs)}]

        module = SimpleNamespace(TokenizedDataset=dataset, length_collation=collate)
        source = iter(range(270))
        with patch.dict(sys.modules, {"rome.tok_dataset": module}):
            chunks = list(clean_batches(source, None, 260, 1024, {(3,)}))
        self.assertEqual(budgets, [16384])
        self.assertEqual(list(map(len, chunks)), [256, 4])
        self.assertEqual(next(source), 261)


def worker_module():
    modal = MagicMock()
    app = modal.App.return_value
    app.function.side_effect = lambda **kwargs: lambda fn: fn
    app.local_entrypoint.side_effect = lambda: lambda fn: fn
    spec = importlib.util.spec_from_file_location(
        "alphaedit_app", ROOT / "modal_app.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": modal}):
        spec.loader.exec_module(module)
    module.function_calls = [call.kwargs for call in app.function.call_args_list]
    module.preflight = MagicMock()
    module.extend_pool_worker = MagicMock()
    module.extend_pool_worker.remote.return_value = {}
    module.evaluate = MagicMock()
    module.preflight.remote.return_value = {}
    module.evaluate.remote.return_value = {}
    return module


class Entrypoint(unittest.TestCase):
    def setUp(self):
        self.module = worker_module()
        self.guard = MagicMock()
        self.guard.load_registry.return_value = {"study_subcaps_usd": {"study": 10}}
        billing = SimpleNamespace(
            BatchReservationSpec=SimpleNamespace,
            ProjectBillingGuard=MagicMock(return_value=self.guard),
        )
        modules = {"model_zoo.muat_lib.harness.billing_guard": billing}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch("pathlib.Path.is_file", return_value=True))
        self.enterContext(patch("builtins.print"))

    def test_default_cpu(self):
        self.module.main(study_id="study")
        self.module.preflight.remote.assert_called_once_with()
        spec = self.guard.reserve_batch.call_args.args[0]
        self.assertEqual(spec.decorated_timeout_sec, 1800)
        self.assertEqual(spec.rate_usd_per_hr, 0.4)
        self.assertEqual(spec.container_overhead_sec, 30.0)
        self.assertTrue(self.guard.finalize_batch.call_args.kwargs["succeeded"])

    def test_gpu_failure(self):
        self.module.evaluate.remote.side_effect = RuntimeError("worker failed")
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            self.module.main(
                mode="reproduce", study_id="study", confirm_gpu_approved=True
            )
        spec = self.guard.reserve_batch.call_args.args[0]
        self.assertEqual(spec.decorated_timeout_sec, 7200)
        self.assertEqual(spec.rate_usd_per_hr, 2.752)
        self.assertEqual(spec.container_overhead_sec, 300.0)
        self.assertNotIn("study_id", self.module.evaluate.remote.call_args.args[0])
        self.assertFalse(self.guard.finalize_batch.call_args.kwargs["succeeded"])

    def test_no_approval(self):
        with self.assertRaises(ValueError):
            self.module.main(mode="hillclimb", study_id="study")
        self.guard.reserve_batch.assert_not_called()
        self.module.evaluate.remote.assert_not_called()

    def test_unknown_study(self):
        with self.assertRaises(ValueError):
            self.module.main(study_id="unknown")
        self.module.preflight.remote.assert_not_called()

    def test_missing_registry(self):
        with patch("pathlib.Path.is_file", return_value=False):
            self.module.main()
        self.module.preflight.remote.assert_called_once_with()
        self.guard.reserve_batch.assert_not_called()

    def test_hard_resource_caps(self):
        preflight_cfg, pool, evaluate_cfg = self.module.function_calls
        self.assertNotIn("gpu", pool)
        self.assertEqual(pool["timeout"], 1800)
        self.assertEqual(pool["startup_timeout"], 300)
        self.assertEqual(pool["retries"], 0)
        self.assertEqual(pool["cpu"], (4, 4))
        self.assertEqual(pool["memory"], (16384, 16384))
        self.assertEqual(preflight_cfg["cpu"], (4, 4))
        self.assertEqual(preflight_cfg["memory"], (16384, 16384))
        self.assertEqual(preflight_cfg["startup_timeout"], 300)
        self.assertEqual(preflight_cfg["retries"], 0)
        self.assertEqual(evaluate_cfg["cpu"], (8, 8))
        self.assertEqual(evaluate_cfg["memory"], (49152, 49152))
        self.assertEqual(evaluate_cfg["timeout"], 7200)
        self.assertEqual(evaluate_cfg["startup_timeout"], 300)
        self.assertEqual(evaluate_cfg["retries"], 0)

    def test_pool_cpu(self):
        self.module.main(mode="extend-anchor-pool", study_id="study")
        self.module.extend_pool_worker.remote.assert_called_once_with()
        self.module.evaluate.remote.assert_not_called()
        spec = self.guard.reserve_batch.call_args.args[0]
        self.assertEqual(spec.decorated_timeout_sec, 1800)
        self.assertEqual(spec.rate_usd_per_hr, 0.40)
        self.assertEqual(spec.container_overhead_sec, 30.0)

    def test_fork_and_resume_are_exclusive(self):
        with self.assertRaises(ValueError):
            self.module.main(
                mode="hillclimb", study_id="study", confirm_gpu_approved=True,
                resume_run="a" * 32, fork_from_run="b" * 32,
            )
        self.guard.reserve_batch.assert_not_called()
