import importlib.util
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

from behavioral_fingerprinting import (
    DualChannelAnchorExtractor,
    RosettaProbeBank,
    compute_double_centered_cka_kernel,
    masked_non_silence_pool,
    nats_per_byte,
    select_d_optimal_leverage_anchors,
    select_random_anchors,
    select_stratified_anchors,
)
from behavioral_fingerprinting.capability_panel import CAPABILITY_PANEL, panel_accuracy
from behavioral_fingerprinting.probing_strategies import COUNTS


class BankTests(unittest.TestCase):
    def test_classes_and_sources(self) -> None:
        bank = RosettaProbeBank()
        self.assertEqual([a.anchor_id for a in bank.concepts], list(range(128)))
        self.assertEqual(len({a.coarse for a in bank.concepts}), 20)
        self.assertEqual(len({a.label for a in bank.concepts}), 100)
        keys = {(a.audio_repo, a.audio_split, a.audio_index) for a in bank.concepts}
        self.assertEqual(len(keys), 128)
        self.assertEqual({k[1] for k in keys}, {"train", "validation"})
        labels = [a.label for a in bank.concepts]
        groups = [a.coarse for a in bank.concepts]
        self.assertEqual(len(set(bank.image_indices(labels, groups))), 128)
        with self.assertRaises(ValueError):
            bank.image_indices(labels, groups, "test")

    def test_targets_disjoint(self) -> None:
        bank = RosettaProbeBank()
        diag = bank.diagnostics
        self.assertEqual([p.anchor_id for p in diag], list(range(128, 256)))
        self.assertEqual(list(Counter(p.stratum for p in diag).values()), [32] * 4)
        self.assertEqual(
            list(Counter(p.stratum for p in CAPABILITY_PANEL).values()), [24] * 4
        )
        all_items = diag + CAPABILITY_PANEL
        self.assertEqual(len({p.prompt for p in all_items}), 224)
        self.assertTrue(all(len(set(p.choices)) == 4 for p in all_items))
        scores = [[float(j != p.target) for j in range(4)] for p in CAPABILITY_PANEL]
        self.assertEqual(panel_accuracy(scores), 1)
        self.assertEqual(panel_accuracy([[0.0] * 4] * 96), 0.25)

    def test_byte_normalization(self) -> None:
        self.assertEqual(nats_per_byte([1, 2], "é!"), 1)
        self.assertEqual(nats_per_byte([3], "é!"), 1)
        self.assertEqual(nats_per_byte([], ""), 0)

    def test_covering_radius(self) -> None:
        from behavioral_fingerprinting import max_concept_to_panel_distance

        distances = [[abs(a - b) for a in (0, 3, 7, 8)] for b in (0, 3, 7, 8)]
        self.assertEqual(max_concept_to_panel_distance(distances, [0, 3]), 3)
        self.assertEqual(max_concept_to_panel_distance(distances, [0]), 8)
        self.assertEqual(max_concept_to_panel_distance(distances, range(4)), 0.0)
        with self.assertRaises(ValueError):
            max_concept_to_panel_distance(distances, [])

    def test_designs(self) -> None:
        for k in COUNTS:
            order = select_stratified_anchors(k)
            self.assertEqual(len(set(order)), k)
            self.assertEqual(sum(i < 128 for i in order), k // 2)
            self.assertEqual(select_random_anchors(k, 17), select_random_anchors(k, 17))
            self.assertEqual(len(set(select_random_anchors(k, 17))), k)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch")
class TensorTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        self.torch = torch
        torch.manual_seed(12)

    def test_invariance_and_health(self) -> None:
        torch = self.torch
        x = torch.randn(16, 11, dtype=torch.double)
        q, _ = torch.linalg.qr(torch.randn(11, 11, dtype=torch.double))
        kernel = compute_double_centered_cka_kernel(x)
        for h in (x @ q, x + 4, torch.cat((x, torch.zeros_like(x)), 1)):
            torch.testing.assert_close(kernel, compute_double_centered_cka_kernel(h))
        torch.testing.assert_close(kernel.sum(1), x.new_zeros(16))
        ids = torch.arange(16)
        tokens = DualChannelAnchorExtractor()(x, ids)
        self.assertEqual(tuple(tokens.shape), (16, 64))
        self.assertFalse(tokens[:, 55:].any())
        perm = torch.randperm(16)
        torch.testing.assert_close(
            tokens[perm],
            DualChannelAnchorExtractor()(x[perm], ids[perm]),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_audio(self) -> None:
        torch = self.torch
        h = torch.full((1, 1500, 4), math.nan)
        h[:, :17] = 2
        mask = torch.arange(1500)[None] < 17
        pooled = masked_non_silence_pool(h, mask)
        torch.testing.assert_close(pooled, torch.full((1, 4), 2.0))
        with self.assertRaises(ValueError):
            masked_non_silence_pool(h, mask & False)

    def test_train_only(self) -> None:
        from behavioral_fingerprinting import fit_yoneda_trunk_train_only

        torch = self.torch
        tokens = torch.randn(3, 8, 64)
        tokens[2] = math.nan
        ids = torch.arange(8).expand(3, -1)
        with self.assertRaises(AssertionError):
            fit_yoneda_trunk_train_only(tokens, ids, ["x", "y", "z"], ["z"])
        model = fit_yoneda_trunk_train_only(
            tokens[:2], ids[:2], ["x", "y"], ["z"], torch.rand(2), steps=1
        )
        self.assertTrue(model(tokens[:2], ids[:2])[0].isfinite().all())

    def test_frozen_designs(self) -> None:
        from behavioral_fingerprinting import freeze_training_panels

        x = self.torch.randn(3, 256, 64)
        x[2] = math.nan
        with self.assertRaises(AssertionError):
            freeze_training_panels(x, ["a", "b", "c"], "c")
        panels = freeze_training_panels(x[:2], ["a", "b"], "c")
        self.assertEqual(len(panels), 72)
        self.assertEqual(sum(p.max_concept_to_panel_distance == 0 for p in panels), 12)
        x[2] = 1000
        self.assertEqual(panels, freeze_training_panels(x[:2], ["a", "b"], "c"))

    def test_determinant(self) -> None:
        torch = self.torch
        x = torch.eye(256)
        x[:8] *= 10
        chosen = select_d_optimal_leverage_anchors(x, 8)

        def score(ids: list[int]) -> Any:
            return torch.logdet(x[ids] @ x[ids].T + 0.01 * torch.eye(8))

        self.assertGreater(score(chosen), score(select_random_anchors(8)))
        x[18] = math.nan
        with self.assertRaises(ValueError):
            select_d_optimal_leverage_anchors(x, 8)

    def test_exact_teacher_forcing(self) -> None:
        from types import SimpleNamespace

        from behavioral_fingerprinting.rosetta_probes import Probe
        from behavioral_fingerprinting.scoring import score_sequences

        torch = self.torch

        class Tokens:
            bos_token_id = None

            def encode(self, text: str, add_special_tokens: bool) -> list[int]:
                return [0] * len(text)

        class Model:
            device = "cpu"

            def __call__(self, ids: Any, **kwargs: Any) -> SimpleNamespace:
                return SimpleNamespace(logits=torch.zeros(*ids.shape, 2))

        probe = Probe(128, "math", "ignored", ("é", "abc", "!", "éé"))
        result = score_sequences(Model(), Tokens(), [probe])
        expected = torch.tensor([[0.5, 1, 1, 0.5]]) * math.log(2)
        torch.testing.assert_close(expected, result)

    def test_set_and_checkpoint(self) -> None:
        from behavioral_fingerprinting import (
            YonedaEncoder,
            load_yoneda_trunk,
            save_yoneda_trunk,
        )

        torch = self.torch
        model = YonedaEncoder().eval()
        ids = torch.arange(8).expand(2, -1)
        tokens = torch.randn(2, 8, 64)
        z, states = model(tokens, ids)
        v, s = model(tokens.flip(1), ids.flip(1))
        torch.testing.assert_close(z, v)
        torch.testing.assert_close(states, s.flip(1))
        torch.testing.assert_close(z.norm(dim=1), torch.full((2,), math.sqrt(128)))
        before = model(tokens, ids, "relational_only")[0]
        poison = tokens.clone()
        poison[..., 48:] = math.nan
        torch.testing.assert_close(before, model(poison, ids, "relational_only")[0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trunk.safetensors"
            save_yoneda_trunk(model, path)
            torch.testing.assert_close(z, load_yoneda_trunk(path)(tokens, ids)[0])
