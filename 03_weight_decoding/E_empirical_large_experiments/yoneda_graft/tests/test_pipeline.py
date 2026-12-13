"""Small synthetic fixtures, no Hub access or accelerator required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import torch

from yoneda_graft.anchors import save_json
from yoneda_graft.extractors import pool
from yoneda_graft.inverter import TextOnlySelfPrefixInverter, likelihood
from yoneda_graft.pipeline import require_gate


class Tokens(dict):
    def to(self, device: str) -> Self:
        return self

    def __getattr__(self, key: str) -> torch.Tensor:
        return self[key]


class TinyModel:
    device = "cpu"

    def get_input_embeddings(self) -> torch.nn.Module:
        return torch.nn.Embedding(5, 5)

    def get_output_embeddings(self) -> torch.nn.Module:
        return torch.nn.Identity()

    def base_model(self, inputs_embeds: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        hidden = inputs_embeds * 0
        return SimpleNamespace(last_hidden_state=hidden, hidden_states=[hidden] * 4)


class PipelineTests(unittest.TestCase):
    def test_teacher_forcing(self) -> None:
        def proc(text: str | list[str], **kwargs: Any) -> Tokens:
            if isinstance(text, str):
                return Tokens(input_ids=torch.tensor([[2, 3]]))
            return Tokens(
                input_ids=torch.tensor([[1, 2], [1, 0]]),
                attention_mask=torch.tensor([[1, 1], [1, 0]]),
            )

        prefix = torch.zeros(2, 8, 5)
        scores, semantic = likelihood(
            TinyModel(), proc, prefix, ["two tokens", "one"], align=True
        )
        expected = -torch.tensor([2, 1]) * torch.log(torch.tensor(5.0))
        torch.testing.assert_close(scores, expected)
        self.assertEqual(semantic.shape, (2, 5))

    def test_energy(self) -> None:
        h = torch.arange(8).float().view(4, 2)
        wave = torch.tensor([0.05, 0.05, 1.0, -1.0, 0.0, 0.0])
        result, counts = pool(h, wave, 2, 2)
        self.assertEqual(counts, (1, 4))
        torch.testing.assert_close(result, h[1])
        with self.assertRaises(ValueError):
            pool(h, torch.zeros(8), 2, 2)

    def test_prefix(self) -> None:
        net = TextOnlySelfPrefixInverter(0.04, width=12)
        prefix = net(torch.randn(2, 12))
        self.assertEqual(prefix.shape, (2, 8, 12))
        torch.testing.assert_close(prefix.square().mean(-1).sqrt(),
                                   torch.full((2, 8), 0.04))
        prefix.sum().backward()
        self.assertTrue(all(p.grad is not None for p in net.parameters()))

    def test_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.json"
            with self.assertRaises(PermissionError):
                require_gate(path, "valid")
            data = {
                "passed": True, "stamp": "valid", "equivariance": 1e-12,
                "frames": [[1, 3]] * 128, "cosine": 0.8, "cosine_control": 0.75,
                "cosine_p": 0.007, "r1": 0.29, "r1_control": 0.04, "r1_p": 0.001,
            }
            save_json(path, data)
            self.assertEqual(require_gate(path, "valid"), data)
            with self.assertRaises(PermissionError):
                require_gate(path, "stale")
            for key, value in (("r1_p", 0.01), ("frames", [[3, 3]] * 128),
                               ("passed", False), ("cosine_control", 0.9)):
                save_json(path, {**data, key: value})
                with self.assertRaises(PermissionError):
                    require_gate(path, "valid")
