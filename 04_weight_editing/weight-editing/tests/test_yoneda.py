import importlib.util
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from weight_editing.behavioral_sensor import (
    AdaptiveRefreshPolicy, YonedaBehavioralSensor, behavioral_drift,
)

if importlib.util.find_spec("torch"):
    import torch
    from weight_editing.woodbury import WoodburyGramAccumulator


class Probes(unittest.TestCase):
    def test_fixed_bank(self):
        bank = YonedaBehavioralSensor.probes
        self.assertEqual(len(bank), 64)
        self.assertEqual(len({p for p, _ in bank}), 64)
        for prompt, choices in bank:
            self.assertTrue(prompt)
            self.assertEqual(len(set(choices)), 4)
            self.assertTrue(all(s.strip() for s in choices))

    def test_strict_refresh_and_reset(self):
        policy = AdaptiveRefreshPolicy(0.5, 2)
        states = [{} for _ in range(5)]
        self.assertFalse(policy.should_refresh(1, states[0]))
        with patch("weight_editing.behavioral_sensor.behavioral_drift") as drift:
            drift.return_value = {"composite_drift": 0.6}
            self.assertFalse(policy.should_refresh(2, states[1]))
            self.assertTrue(policy.should_refresh(3, states[2]))
            self.assertIs(policy.reference, states[2])
            self.assertFalse(policy.should_refresh(4, states[3]))
            drift.return_value = {"composite_drift": 0.5}
            self.assertFalse(policy.should_refresh(5, states[4]))
            self.assertIs(drift.call_args.args[0], states[2])
            self.assertEqual(policy.refresh_count, 1)

    def test_threshold(self):
        for value in (-1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                AdaptiveRefreshPolicy(value)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class Numerics(unittest.TestCase):
    def test_stream_and_fork(self):
        torch.manual_seed(13)
        base = torch.eye(12, dtype=torch.float64)
        acc = WoodburyGramAccumulator(base)
        summed = torch.zeros_like(base)
        for n in (1, 3, 5, 1):
            k = torch.randn(12, n, dtype=base.dtype)
            acc.update(k[:, 0] if n == 1 else k)
            summed += k @ k.T
            fork = WoodburyGramAccumulator(base, summed)
            torch.testing.assert_close(acc.inverse, fork.inverse)
            for metric in acc.verify_against_direct_solve(k).values():
                self.assertLess(metric, 1e-12)

    def test_clean_zero_and_full_continuations(self):
        class Uniform(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, ids, **kwargs):
                hidden = torch.nn.functional.one_hot(ids, 256).float()
                return SimpleNamespace(
                    logits=torch.zeros_like(hidden), hidden_states=[hidden]
                )

        tok = SimpleNamespace(encode=lambda s, **kw: list(s.encode()))
        sensor = YonedaBehavioralSensor(Uniform().eval(), tok)
        state = sensor.measure()
        self.assertEqual(state["gram"].shape, (64, 64))
        self.assertLess(state["gram"].sum(0).abs().max().item(), 1e-12)
        self.assertEqual(state["byte_nll"].shape, (64, 4))
        self.assertEqual(state["margins"].shape, (64,))
        expected = torch.full_like(state["byte_nll"], math.log(256))
        torch.testing.assert_close(state["byte_nll"], expected)
        self.assertEqual(behavioral_drift(state, state)["composite_drift"], 0.0)
        live = dict(state, byte_nll=state["byte_nll"] + 2)
        self.assertAlmostEqual(behavioral_drift(state, live)["composite_drift"], 1.0)
