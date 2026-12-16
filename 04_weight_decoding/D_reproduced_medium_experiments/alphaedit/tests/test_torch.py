"""Exercise the original optimization and solver using CPU device adapters."""

import importlib
import tempfile
import unittest
from pathlib import Path
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from transformers import GPT2Config, GPT2LMHeadModel

    from experiments.py.eval_utils_counterfact import test_batch_prediction as oracle
    from muat import corpus, metrics
    from muat import nullspace as ns
    from muat import sequential_runner as runner
    from muat.data_splits import Setting
    from muat.reporting import PauseRun


class Encoding(dict):
    def to(self, device):
        return self


class ByteTokenizer:
    bos_token_id = unk_token_id = 255

    def encode(self, text, truncation=False, max_length=None):
        ids = list(text.encode())
        return ids[:max_length] if truncation else ids

    def decode(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return bytes([ids] if isinstance(ids, int) else ids).decode()

    def __call__(self, texts, padding=False, return_tensors=None):
        single = isinstance(texts, str)
        rows = [self.encode(s) for s in ([texts] if single else texts)]
        if return_tensors is None:
            return Encoding(input_ids=rows[0] if single else rows)
        width = max(map(len, rows))
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        return Encoding(input_ids=ids, attention_mask=ids.ne(0).long())


class CpuTorch:
    def __getattr__(self, name):
        attr = getattr(torch, name)
        if name not in ("zeros", "tensor", "eye"):
            return attr

        def create(*args, **kwargs):
            kwargs.pop("device", None)
            return attr(*args, **kwargs)

        return create


@contextmanager
def cpu_solver():
    original_to = torch.Tensor.to

    def cpu_to(tensor, *args, **kwargs):
        if args and isinstance(args[0], str) and args[0] == "cuda":
            args = ("cpu", *args[1:])
        return original_to(tensor, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.Tensor, "to", cpu_to))
        stack.enter_context(patch.object(torch.Tensor, "cuda", lambda self: self))
        for module in (runner.alpha, runner.memit, runner.nse):
            z = importlib.import_module(module.__package__ + ".compute_z")
            stack.enter_context(patch.object(z, "torch", CpuTorch()))
            stack.enter_context(patch.object(module, "torch", CpuTorch()))
            stack.enter_context(
                patch.object(module, "CONTEXT_TEMPLATES_CACHE", [["{}"], ["A {}"]])
            )
        yield


@unittest.skipIf(torch is None, "PyTorch unavailable")
class TinyModel(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = GPT2Config(
            n_embd=64, n_layer=4, n_head=4, vocab_size=256, n_positions=64
        )
        self.model = GPT2LMHeadModel(config).eval().requires_grad_(False)
        self.tok = ByteTokenizer()
        self.bank = torch.randint(1, 150, (8, 16))
        self.names = [f"transformer.h.{i}.mlp.c_proj" for i in (1, 2)]
        self.params = runner.parameters("gpt2-xl")
        for hp in self.params.values():
            hp.layers = [1, 2]
            hp.v_num_grad_steps = 2
            hp.v_loss_layer = 3

    def test_prediction_parity(self):
        prefixes = ["A is", "We saw", "Near the river"]
        choices = [0, 0, 1]
        probs, correct = oracle(
            self.model, self.tok, prefixes, choices, "cat", "ox"
        )
        items = [(p, "ox", "cat") if c else (p, "cat", "ox")
                 for p, c in zip(prefixes, choices)]
        result = metrics.predictions(self.model, self.tok, items)
        for i, (a, b, ok) in enumerate(result):
            if choices[i]:
                a, b = b, a
            self.assertAlmostEqual(a, probs[i]["target_new"], delta=1e-5)
            self.assertAlmostEqual(b, probs[i]["target_true"], delta=1e-5)
            self.assertEqual(ok, correct[i])

    def test_nll(self):
        expected = self.model(self.bank, labels=self.bank).loss.item()
        self.assertAlmostEqual(metrics.nll(self.model, self.bank), expected, places=5)

    def test_drift(self):
        clean = ns.refresh(self.model, self.names, self.bank)
        self.model.get_submodule(self.names[0]).weight.mul_(10)
        live = ns.refresh(self.model, self.names, self.bank)
        self.assertTrue(torch.equal(clean[0], live[0]))
        self.assertFalse(torch.allclose(clean[1], live[1]))
        stale, rank = ns.project(clean[1], 0.02)
        u, _, _ = torch.linalg.svd(live[1])
        basis = u[:, len(u) - rank:]
        self.assertGreater(rank, 0)
        self.assertLess(rank, len(u))
        self.assertLessEqual(
            ns.leakage(basis @ basis.T, live[1]),
            ns.leakage(stale, live[1]) + 1e-6,
        )

    def test_threshold_rotation(self):
        clean = torch.diag(torch.tensor([0.01, 0.02, 0.5]))
        live = clean.flip((0, 1))
        old, rank = ns.project(clean, 0.02)
        new, _ = ns.project(live, 0.02)
        self.assertEqual(rank, 1)
        self.assertLess(ns.leakage(new, live), ns.leakage(old, live))

    def test_spectral(self):
        cov = torch.diag(torch.tensor([0.0, 0.02, 0.04]))
        p, _ = ns.project(cov, 0.02, Setting(0, 0.02, 2))
        torch.testing.assert_close(p.diag(), torch.tensor([1.0, 0.5, 0.2]))

    def test_random_spectrum(self):
        p = ns.random_project(8, 3, 42, "cpu")
        torch.testing.assert_close(p @ p, p)
        self.assertEqual(torch.linalg.matrix_rank(p).item(), 3)

    def test_sequential_arms(self):
        clean = ns.refresh(self.model, self.names, self.bank)
        static = [ns.project(c, 0.02)[0] for c in clean]
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        ranks = []
        for arm in (ns.STATIC, ns.INTER, ns.CASCADE, ns.SPECTRAL, ns.RANDOM,
                    "MEMIT_seq", "NSE"):
            with self.subTest(arm=arm), cpu_solver():
                self.model.load_state_dict(original)
                cache = torch.zeros(2, 256, 256)
                for module in (runner.memit, runner.nse):
                    module.COV_CACHE = {
                        (self.model.config._name_or_path, name): c
                        for name, c in zip(self.names, clean)
                    }
                self.params["NSE"].alpha = 0
                setting = Setting(0, 0.02, 2) if arm == ns.SPECTRAL else Setting(0)
                calls = []

                def measure(names):
                    calls.append(names)
                    return ns.refresh(self.model, names, self.bank)

                for batch, subject in enumerate(("Cat", "Dog"), 1):
                    req = dict(subject=subject, prompt="{} is", target_new={"str": "x"})
                    row = dict(case_id=batch, requested_rewrite=req)
                    proj = ns.Projectors(
                        arm, self.names, clean, static, 0.02, setting, measure,
                        batch, "cpu", ranks[batch - 1] if arm == ns.RANDOM else None,
                    )
                    before = cache.diagonal(dim1=1, dim2=2).sum()
                    cache = runner.apply(
                        self.model, self.tok, [row], self.params, arm, cache, proj
                    )
                    self.assertGreater(cache.diagonal(dim1=1, dim2=2).sum(), before)
                    if arm == ns.CASCADE:
                        ranks.append(proj.ranks)
                    if arm == ns.RANDOM:
                        self.assertEqual(proj.ranks, ranks[batch - 1])
                key = self.names[-1] + ".weight"
                edited = self.model.state_dict()[key]
                self.assertTrue(torch.isfinite(edited).all())
                self.assertFalse(torch.equal(edited, original[key]))
                if arm in (ns.CASCADE, ns.SPECTRAL):
                    self.assertEqual(calls, [[n] for n in self.names] * 2)
                elif arm == ns.INTER:
                    self.assertEqual(calls, [self.names])
                else:
                    self.assertEqual(calls, [])

    def experiment(self, root):
        clean = ns.refresh(self.model, self.names, self.bank)
        pool = torch.tensor([
            list(text.encode()) for text in (
                "A quiet village.", "A winding river.", "A silver bridge.",
                "A little meadow.",
            )
        ])
        with patch.object(runner.alpha, "get_context_templates",
                          return_value=[["{}"], ["A {}"]]):
            return runner.Experiment(
                self.model, self.tok, self.params, self.names,
                (self.bank, pool, clean), None, dict(num_edits=1, anchor_count=2),
                Path(root), float("inf"), {"anchors": runner.digest(pool)},
            )

    def requests(self):
        return [
            dict(case_id=i, requested_rewrite=dict(
                prompt="{} is", subject=subject, target_new={"str": "x"},
                target_true={"str": "y"},
            ))
            for i, subject in enumerate(("Cat", "Dog", "Pig", "Hen", "Cow",
                                         "Fox", "Ant", "Bee", "Elk", "Yak"))
        ]

    def test_nse_cache(self):
        self.params["NSE"].alpha = 0
        with tempfile.TemporaryDirectory() as tmp, cpu_solver():
            exp = self.experiment(tmp)
            original = exp.original[0]
            calls = []
            batch_calls = []
            compute = runner.nse.compute_z

            def spy(*args, **kwargs):
                calls.append(torch.equal(original, exp.weights[0]))
                return compute(*args, **kwargs)

            with patch.object(runner.nse, "compute_z", side_effect=spy) as observed:
                def record():
                    batch_calls.append(observed.call_count)

                with patch.object(exp, "evaluate", return_value={}):
                    exp.trajectory(self.requests()[:2], "NSE", Setting(0), {}, record)
                self.assertEqual(batch_calls, [2, 2, 2])
                self.assertEqual(observed.call_count, 2)
                self.assertEqual(calls, [True, True])
                self.assertFalse(torch.equal(exp.weights[0], original))
                self.assertEqual(len(list(Path(tmp, "nse_cache").glob("*.npz"))), 2)

    def test_prefix_and_continuation(self):
        rows = self.requests()
        with tempfile.TemporaryDirectory() as tmp, cpu_solver():
            exp = self.experiment(tmp)

            def first_batch(root):
                exp.root = root
                output = {}

                def stop():
                    raise PauseRun()

                with self.assertRaises(PauseRun):
                    exp.trajectory(rows, ns.CASCADE, Setting(0), output, stop)
                self.assertEqual(output["completed_batch"], 1)
                return [exp.anchors.clone(), *(w.clone() for w in exp.weights)]

            with patch.object(exp, "evaluate", return_value={}):
                first = first_batch(Path(tmp, "original"))
                for row in rows[1:]:
                    row["requested_rewrite"].update(
                        target_new={"str": "quiet"}, target_true={"str": "river"}
                    )
                changed = first_batch(Path(tmp, "changed"))
                for a, b in zip(first, changed, strict=True):
                    self.assertTrue(torch.equal(a, b))
                self.assertFalse(torch.equal(first[1], exp.original[0]))
                with patch.object(runner, "apply", wraps=runner.apply) as applied:
                    exp.trajectory(rows[:2], ns.CASCADE, Setting(0), {}, lambda: None)
                    self.assertEqual(applied.call_count, 1)
                    self.assertEqual(applied.call_args.args[2], rows[1:2])
                resumed = [w.clone() for w in exp.weights]
                exp.root = Path(tmp, "uninterrupted")
                exp.trajectory(rows[:2], ns.CASCADE, Setting(0), {}, lambda: None)
                for w, saved in zip(exp.weights, resumed, strict=True):
                    self.assertTrue(torch.equal(w, saved))

    def test_paired_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = self.experiment(tmp)
            exp.set_anchors(self.requests(), 1)
            paired = exp.clean_anchor_moments()
            result = ns.diagnostics(
                exp.weights, exp.original, exp.clean, exp.measure(exp.names),
                exp.static, None, exp.threshold, paired,
            )
            for layer in result:
                self.assertEqual(layer["paired_cov_drift"], 0.0)
                self.assertGreater(layer["cross_bank_cov_drift"], 0.0)


    def test_extended_pool(self):
        docs = [{"text": str(i).zfill(128)} for i in range(512)]
        docs.append({"text": "B" * 256})
        banned = {"rome"}
        general, base = corpus.banks(iter(docs), self.tok, banned, 2)
        # The reserved duplicate consumes an article but does not count as clean.
        windows = [
            "B" * 128, "K" * 128, "L" * 128, "Z" * 128, docs[0]["text"],
            "B" * 128, "Rome " + "R" * 123, "C" * 128, "C" * 128, "D" * 128,
        ]
        docs.extend({"text": text} for text in windows)
        with tempfile.TemporaryDirectory() as tmp:
            args = (Path(tmp), "rev", self.tok, banned, general, base, 5)
            with patch.object(corpus, "articles", return_value=iter(docs)) as stream:
                pool = runner.extend_anchor_pool(*args, samples=2)
                again = runner.extend_anchor_pool(*args, samples=2)
                stream.assert_called_once_with("rev")
            self.assertTrue(torch.equal(pool[:len(base)], base))
            self.assertTrue(torch.equal(pool, again))
            self.assertEqual(pool.shape, (5, 128))
            self.assertEqual(len(set(map(tuple, pool.tolist()))), 5)
            self.assertTrue(self.tok.decode(pool[2]).endswith("Z" * 32))
            self.assertEqual(self.tok.decode(pool[3]), "C" * 128)
            self.assertEqual(self.tok.decode(pool[4]), "D" * 128)
            self.assertEqual(len(list(Path(tmp).glob("anchor_pool_*.pt"))), 1)

    def test_static_anchor_matches_each_prefix_at_clean_weights(self):
        rows = self.requests()[:2]
        rows[0]["requested_rewrite"]["target_true"]["str"] = "quiet"
        rows[1]["requested_rewrite"]["target_true"]["str"] = "river"
        with tempfile.TemporaryDirectory() as tmp, cpu_solver():
            exp = self.experiment(tmp)
            output = {}
            expected = []
            for end in (1, 2):
                exp.set_anchors(rows, end)
                clean = exp.measure(exp.names)
                expected.extend(c.lerp(b, 0.25) for c, b in zip(clean, exp.clean))
            observed = []
            measure = exp.measure
            after = []
            apply = runner.apply

            def clean_measure(names):
                for weight, initial in zip(exp.weights, exp.original, strict=True):
                    self.assertTrue(torch.equal(weight, initial))
                observed.append(runner.digest(exp.anchors))
                return measure(names)

            def capture(*args):
                if after:
                    for weight, saved in zip(exp.weights, after[-1], strict=True):
                        self.assertTrue(torch.equal(weight, saved))
                result = apply(*args)
                after.append([w.clone() for w in exp.weights])
                return result

            with (
                patch.object(exp, "measure", side_effect=clean_measure),
                patch.object(exp, "evaluate", return_value={}),
                patch.object(runner, "apply", side_effect=capture),
                patch.object(runner, "project", wraps=runner.project) as project,
            ):
                exp.trajectory(rows, ns.STATIC_ANCHOR, Setting(0.25), output,
                               lambda: None)
                exp.static_anchor_projectors(Setting(0.25), observed[-1])
                for call, cov in zip(project.call_args_list, expected, strict=True):
                    torch.testing.assert_close(call.args[0], cov)
                    self.assertEqual(call.args[1], exp.threshold)
            self.assertEqual(observed, output["anchor_digests"])
            self.assertEqual(len(set(observed)), 2)
            self.assertFalse(torch.equal(after[0][0], exp.original[0]))
            self.assertEqual(output["pool_total"], 4)
            self.assertEqual(output["pool_surviving_min"], 2)

    def test_adaptive_resume(self):
        rows = self.requests()[:3]
        setting = Setting(0.25, 0.01, 2)

        with tempfile.TemporaryDirectory() as tmp, cpu_solver():
            exp = self.experiment(tmp)
            output = {}

            def stop():
                if output["completed_batch"] == 2:
                    raise PauseRun()

            def run_arm():
                exp.trajectory(
                    rows, ns.ADAPTIVE, setting, output, stop, drift_threshold=threshold
                )

            from behavioral_fingerprinting import YonedaEncoder, save_yoneda_trunk
            from weight_editing.behavioral_sensor import YonedaSharedTrunkSensor

            path = Path(tmp) / "trunk.safetensors"
            save_yoneda_trunk(YonedaEncoder(), path)
            exp.sensor = YonedaSharedTrunkSensor(path, tuple(range(128, 192)))
            hidden = torch.randn(64, 12)
            clean, shifted = observation(0), observation(2)
            clean["z"] = exp.sensor.encode(hidden, torch.zeros(64, 4))
            shifted["z"] = exp.sensor.encode(hidden, torch.ones(64, 4))
            threshold = (clean["z"] - shifted["z"]).norm().item() / 2
            self.assertGreater(threshold, 0)
            states = [clean, shifted, shifted] * 2
            with (
                patch.object(exp, "evaluate", return_value={}),
                patch.object(exp, "observe", side_effect=states),
            ):
                with self.assertRaises(PauseRun):
                    run_arm()
                state_path = next((Path(tmp) / "state").glob("test_*.pt"))
                state = torch.load(state_path, weights_only=True)
                self.assertEqual(len(state["cached_projectors"]), 2)
                self.assertEqual(state["refresh_count"], 1)
                # Enlarging a pool preserves the saved prefix and last build.
                exp.pool = torch.cat([exp.pool, exp.pool])
                exp.texts *= 2
                exp.selections.clear()
                run_arm()
                self.assertEqual(output["pool_total"], 8)
                self.assertEqual(output["refresh_count"], 1)
                for step, triggered in zip(output["trace"], [False, True, False]):
                    self.assertIs(step["refresh_triggered"], triggered)
                    self.assertLess(step["woodbury_max_rel_diff"], 1e-9)
                    if not triggered:
                        self.assertEqual(step["cov_refresh_sec"], 0)
                        self.assertEqual(step["svd_sec"], 0)
                resumed = [w.clone() for w in exp.weights]
                exp.root = Path(tmp) / "full"
                full = {}
                exp.trajectory(
                    rows, ns.ADAPTIVE, setting, full, lambda: None,
                    drift_threshold=threshold
                )
                for w, expected in zip(exp.weights, resumed, strict=True):
                    self.assertTrue(torch.equal(w, expected))
                for left, right in zip(output["trace"], full["trace"], strict=True):
                    for k, value in left.items():
                        if not k.endswith("_sec"):
                            self.assertEqual(value, right[k])
                exp.root = Path(tmp)
                for key in ("trunk_sha256", "panel_anchor_ids", "bank_version"):
                    bad = dict(state["yoneda_sensor"], **{key: "changed"})
                    torch.save(dict(state, yoneda_sensor=bad), state_path)
                    with self.assertRaisesRegex(ValueError, "Incompatible batch"):
                        run_arm()
                state["anchor_digests"][0] = "changed"
                torch.save(state, state_path)
                with self.assertRaisesRegex(ValueError, "anchor selection"):
                    exp.trajectory(
                        rows, ns.ADAPTIVE, setting, {}, lambda: None,
                        drift_threshold=threshold,
                    )

    def test_calibration_resume(self):
        rows = self.requests()[:4]
        output = {}
        states = [observation(level) for level in (0, 1, 3, 6, 10, 10)]

        def pause():
            if output["completed_batch"] == 2:
                raise PauseRun()

        with tempfile.TemporaryDirectory() as tmp, cpu_solver():
            exp = self.experiment(tmp)
            exp.config["mode"] = "micro-gate"
            with (
                patch.object(exp, "evaluate", side_effect=AssertionError),
                patch.object(exp, "observe", side_effect=states) as observe,
            ):
                with self.assertRaises(PauseRun):
                    exp.trajectory(
                        rows, ns.STATIC, Setting(0), output, pause,
                        dev=True, calibrate=True,
                    )
                exp.trajectory(
                    rows, ns.STATIC, Setting(0), output, pause, dev=True, calibrate=True
                )
                self.assertEqual(observe.call_count, 6)
                self.assertTrue(output["reload_verified"])
                self.assertEqual(output["dev_drifts"], [1, 2, 3, 4])


def observation(level):
    raw = dict(gram=torch.eye(2), byte_nll=torch.zeros(2, 4), effective_rank=2)
    return dict(z=torch.tensor([float(level)]), raw=raw)
