"""Intervene on the saved encoder while holding model responses fixed."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from weight_editing.behavioral_sensor import YonedaSharedTrunkSensor


class SharedTrunk(unittest.TestCase):
    def test_missing_checkpoint_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            YonedaSharedTrunkSensor(Path(tmp) / "missing", tuple(range(128, 192)))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_checkpoint_intervention(self):
        import torch
        from behavioral_fingerprinting import YonedaEncoder, save_yoneda_trunk
        from weight_editing.behavioral_sensor import encoded_drift, health

        from muat.monitor import Feedback

        torch.manual_seed(11)
        ids = tuple(range(128, 256, 2))
        hidden = torch.randn(64, 20)
        scores = torch.rand(64, 4)
        changed = scores.clone()
        changed[:, 0] += 3
        responses = [scores, changed]
        observations = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (13, 23):
                torch.manual_seed(seed)
                path = Path(tmp) / f"{seed}.safetensors"
                save_yoneda_trunk(YonedaEncoder(), path)
                sensor = YonedaSharedTrunkSensor(path, ids)
                params = sensor.trunk.parameters()
                self.assertFalse(any(p.requires_grad for p in params))
                states = [
                    dict(z=sensor.encode(hidden, nll), raw=health(hidden, nll))
                    for nll in responses
                ]
                observations.append(states)
            distances = [encoded_drift(*states) for states in observations]
            self.assertNotAlmostEqual(*distances)
            threshold = sum(distances) / 2
            traces = []
            for states in observations:
                exp = SimpleNamespace(
                    observe=iter(states).__next__, static=[], device="cpu"
                )
                feedback = Feedback(exp, threshold, {}, {"completed_batch": 0})
                self.assertFalse(feedback.before(1)["refresh_triggered"])
                traces.append(feedback.before(2))
            first, second = traces
            self.assertEqual(
                first["raw_heuristic_drift"], second["raw_heuristic_drift"]
            )
            self.assertNotEqual(first["yoneda_encoded_drift"],
                                second["yoneda_encoded_drift"])
            self.assertNotEqual(first["refresh_triggered"], second["refresh_triggered"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_active_tokens_and_last_nonpadding_position(self):
        import torch
        from behavioral_fingerprinting import (
            DualChannelAnchorExtractor, YonedaEncoder, save_yoneda_trunk,
        )
        from behavioral_fingerprinting.scoring import score_sequences

        class Batch(dict):
            def to(self, device):
                return self

        class Tokenizer:
            bos_token_id = None
            padding_side = "left"

            def encode(self, text, **kwargs):
                return list(text.encode())

            def __call__(self, prompts, **kwargs):
                if self.padding_side != "right":
                    raise AssertionError("Expected right padding")
                ids = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(self.encode(p)) for p in prompts], batch_first=True
                )
                return Batch(input_ids=ids, attention_mask=ids.ne(0).long())

        class Model(torch.nn.Module):
            device = "cpu"

            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def base_model(self, input_ids, **kwargs):
                positions = torch.arange(1, input_ids.shape[1] + 1)
                hidden = torch.stack((input_ids, positions.expand_as(input_ids)), -1)
                return SimpleNamespace(last_hidden_state=hidden.float())

            def forward(self, ids, **kwargs):
                hidden = self.base_model(ids).last_hidden_state
                return SimpleNamespace(
                    logits=torch.zeros(*ids.shape, 256), hidden_states=(hidden,)
                )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.safetensors"
            save_yoneda_trunk(YonedaEncoder(), path)
            ids = torch.arange(128, 256, 4)
            sensor = YonedaSharedTrunkSensor(path, tuple(ids.tolist()))
            model, tokenizer = Model().eval(), Tokenizer()
            state = sensor.measure(model, tokenizer)
            self.assertEqual(tokenizer.padding_side, "left")
            encoded = [tokenizer.encode(p.prompt) for p in sensor.active_probes]
            raw = torch.tensor([[row[-1], len(row)] for row in encoded]).float()
            losses = score_sequences(model, tokenizer, sensor.active_probes)
            tokens = DualChannelAnchorExtractor().from_gram(raw @ raw.T, ids, losses)
            with torch.inference_mode():
                expected, _ = sensor.trunk(tokens[None], ids[None])
            self.assertTrue(torch.equal(state["z"], expected[0].double()))
            self.assertEqual(state["raw"]["byte_nll"].shape, (64, 4))
