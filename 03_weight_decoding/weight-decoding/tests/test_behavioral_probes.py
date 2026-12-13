"""Numerical invariants for frozen probes and the train-only transform."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from weight_decoding import (
    SubspaceConsistentProjector,
    clip_condition,
    conditioning_text,
    extract_behavioral_probe_features,
    extract_matched_passive_features,
)

try:
    import torch
except ImportError:
    torch = None


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1] * add_special_tokens + [ord(c) % 97 + 2 for c in text]


class ConfigTests(unittest.TestCase):
    def test_ablation(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        a, b = [
            json.loads((root / f"t2l_sft_v03_{name}.json").read_text())
            for name in ("descriptions", "support")
        ]
        self.assertEqual(a.pop("regime"), "descriptions_only")
        self.assertEqual(b.pop("regime"), "support_examples")
        self.assertEqual(a, b)

    def test_shared_budget(self):
        tok = Tokenizer()
        desc, demo = clip_condition(
            "a" * 600, [tok], ("b" * 600, "c" * 600), budget=100
        )
        self.assertTrue(desc and all(demo))
        self.assertLessEqual(len(tok.encode(conditioning_text(desc, demo), True)), 100)


@unittest.skipIf(torch is None, "requires PyTorch")
class TensorTests(unittest.TestCase):
    def test_rank_deficiency_and_dead_dimensions(self):
        x = torch.tensor(
            [[1.0, 2.0, 3.0, 0.0], [2.0, 4.0, 3.0, 1e-8], [3.0, 6.0, 3.0, 0.0]]
        )
        proj = SubspaceConsistentProjector.fit_train_only(x, out_dim=8)
        self.assertEqual(proj.effective_rank.item(), 1)
        self.assertFalse(proj.basis[:, 1:].any())
        self.assertEqual(list(proj.parameters()), [])
        test = torch.tensor([[3.0, 20.0, 3.0, 0.0], [3.0, 20.0, 1e35, -1e35]])
        y = proj(test)
        self.assertTrue(y.isfinite().all())
        self.assertTrue(torch.equal(y[0], y[1]))
        self.assertFalse(y[:, 1:].any())
        self.assertAlmostEqual(proj(x)[:, 0].square().mean().item(), 1 / 1.001, 5)
        zero = SubspaceConsistentProjector.fit_train_only(torch.ones_like(x))
        self.assertFalse(zero(test).any())

    def test_full_width(self):
        gen = torch.Generator().manual_seed(10)
        x = torch.randn(1025, 1024, generator=gen)
        proj = SubspaceConsistentProjector.fit_train_only(x)
        self.assertEqual(proj.effective_rank.item(), 1024)
        self.assertTrue((proj.singular_weights > 0).all())

    def test_padded_batches_and_support(self):
        calls = []

        def model(input_ids, attention_mask, **kwargs):
            calls.append(attention_mask.sum(1).tolist())
            h = input_ids.double().cumsum(1).unsqueeze(-1) / 1000
            states = torch.cat([h, h.sin(), h.cos()], -1)
            return SimpleNamespace(
                hidden_states=[states] * 16,
                logits=h * torch.linspace(-1, 1, 100),
            )

        args = model, Tokenizer(), ["a", "longer", "third test"]
        for mode, width in (("v03_multilayer", 73), ("v02_lastlayer", 3)):
            for support in (None, [("question", "answer")] * 3):
                opts = dict(probe_mode=mode, support_examples=support)
                calls.clear()
                a, active = extract_behavioral_probe_features(*args, **opts)
                batches = calls.copy()
                self.assertEqual(len(batches[0]), 16)
                self.assertEqual(active, sum(calls, []))
                calls.clear()
                _, passive = extract_matched_passive_features(*args, **opts)
                self.assertEqual(passive, active)
                self.assertEqual(calls, batches)
                self.assertEqual(len(active), 30 if support else 24)
                b, single = extract_behavioral_probe_features(
                    *args, batch_pairs=1, **opts
                )
                self.assertEqual(active, single)
                self.assertEqual(a.shape, (3, 4 * width + (7 if support else 0)))
                torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
                if support:
                    self.assertTrue(a[:, -4:].abs().max() > 0)
