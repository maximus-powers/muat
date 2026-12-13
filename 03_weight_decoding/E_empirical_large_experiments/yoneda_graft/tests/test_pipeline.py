"""Small synthetic fixtures, no Hub access or accelerator required."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import MagicMock, patch

import torch

from yoneda_graft import pipeline
from yoneda_graft.anchors import CORE, save_json
from yoneda_graft.evaluation import command_scores
from yoneda_graft.extractors import pool
from yoneda_graft.geometry_ladder import SPEECH_TARGET, WHISPER
from yoneda_graft.inverter import TextOnlySelfPrefixInverter, generate, likelihood
from yoneda_graft.pipeline import micro_report, require_gate
from yoneda_graft.revisions import PINNED_REVISIONS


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
        empty = prefix[:, :0]
        scores, _ = likelihood(TinyModel(), proc, empty, ["two tokens", "one"])
        torch.testing.assert_close(scores, expected)

    def test_prompt_only_generation(self) -> None:
        model = MagicMock(device="cpu")
        proc = MagicMock(pad_token_id=0)
        proc.return_value = Tokens(input_ids=torch.tensor([[2, 3]]))
        model.generate.return_value = torch.tensor([[2, 3, 4]])
        generate(model, proc, torch.empty(1, 0, 5), "What command?")
        model.get_input_embeddings.assert_not_called()
        self.assertNotIn("inputs_embeds", model.generate.call_args.kwargs)
        self.assertEqual(proc.batch_decode.call_args.args[0].tolist(), [[4]])

    def test_command_groups(self) -> None:
        labels = sorted(CORE)
        seen = sorted(set(labels) - {"left", "off"})
        truth = torch.arange(10).repeat_interleave(20)
        scores = torch.eye(10)[truth]
        for word in ("left", "off"):
            scores[truth == labels.index(word)] = torch.eye(10)[0]
        row = command_scores(scores, truth, labels, (seen, ["left", "off"]))
        self.assertEqual(row["seen_commands_accuracy"], 1)
        self.assertEqual(row["unseen_commands_accuracy"], 0)
        self.assertEqual(row["seen_commands_n"], 160)
        self.assertEqual(row["unseen_commands_n"], 40)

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

    def test_failure_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "micro_gate.json"
            x = torch.zeros(128, 4, dtype=torch.float64)
            x[::2, 0], x[1::2, 0] = 1, -1
            support = {WHISPER: x, SPEECH_TARGET: x.clone()}
            committed = []

            def commit() -> None:
                committed.append(json.loads(path.read_text()))

            with self.assertRaisesRegex(ValueError, "Invalid Whisper"):
                micro_report(path, "stamp", [[2, 2]] * 128, support, commit)
            self.assertFalse(path.exists())
            with self.assertRaisesRegex(ValueError, "Micro-gate failed:"):
                micro_report(path, "stamp", [[1, 2]] * 128, support, commit)
            receipt, = committed
            self.assertFalse(receipt["passed"])
            self.assertEqual(receipt["stamp"], "stamp")
            self.assertTrue(receipt["failed_conditions"])
            for key in ("cosine", "r1"):
                self.assertEqual(receipt[key + "_hits"], 1000)
                self.assertEqual(receipt[key + "_p"], 1.0)
            with self.assertRaises(PermissionError):
                require_gate(path, "stamp")

    def test_resume_after_ladder_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            volume = Path(tmp)
            root = volume / "graft_v1"
            root.mkdir()
            (root / "micro_gate.json").write_text("{}")
            saved = {"stamp": "s", "results": [], "qa": [], "predictions": []}
            media = (volume, {"anchors": [], "revisions": {}}, "hash")
            data = {k: MagicMock() for k in ("vectors", "speech", "frames")}
            commits = []

            def commit() -> None:
                path = root / "downstream_checkpoint.json"
                commits.append(json.loads(path.read_text()))

            with (
                patch.object(pipeline, "bank", return_value=media),
                patch.object(pipeline, "fingerprint", return_value="s"),
                patch.object(pipeline, "require_gate", return_value={}),
                patch.object(pipeline, "extract", return_value=data) as extract,
                patch.object(pipeline, "downstream", return_value=saved) as evaluate,
                patch.object(pipeline, "ladder", side_effect=[RuntimeError, []]),
            ):
                with self.assertRaises(RuntimeError):
                    pipeline.run(volume, False, commit)
                self.assertEqual(len(commits), 1)
                self.assertIn("predictions", commits[0])
                result = pipeline.run(volume, False, commit)
                extract.reset_mock()
                self.assertEqual(pipeline.run(volume, False, commit), result)
                extract.assert_not_called()
                evaluate.assert_called_once()

    def test_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.json"
            with self.assertRaises(PermissionError):
                require_gate(path, "valid")
            data = {
                "passed": True, "stamp": "valid", "equivariance": 1e-12,
                "revisions": PINNED_REVISIONS, "draws": 999, "failed_conditions": [],
                "cosine_hits": 7, "r1_hits": 1,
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
