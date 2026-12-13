"""Small CPU models exercise the study code without downloading checkpoints."""

import unittest
from types import SimpleNamespace

try:
    import torch
    from torch import nn

    from weight_decoding import uncoupled_layerwise_surrogate_backward
    from yoneda_decode.pythia_scaling import ChoiceScorer, tokenize
    from yoneda_decode.reasoning import Example
    from yoneda_decode.training import Task, parameter_blocks, window_references
    from yoneda_decode.vision_models import CIFARResNet18, CIFARViT, permute_hidden
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "PyTorch required")
class ScoringTests(unittest.TestCase):
    def test_token_alignment_and_bytes(self):
        def encode(s, **kwargs):
            return [ord(x) % 5 for x in s]

        row = Example("Q", ("a", "é", "bb", "def"), 0)
        batch = tokenize(SimpleNamespace(encode=encode), [row], "cpu")
        tokens, mask, positions, labels, sizes = batch
        self.assertEqual(sizes.flatten().tolist(), [1, 2, 2, 3])
        self.assertEqual(tokens[0, 3].tolist(), encode("Qde"))
        self.assertEqual(mask[0, 3].tolist(), [1, 1, 1])
        self.assertEqual(labels[0, 3].tolist(), encode("def"))
        self.assertEqual(positions[0, 3].tolist(), [0, 1, 2])
        net = nn.Module()
        net.gpt_neox = lambda x, **kwargs: (torch.zeros(*x.shape, 5),)
        net.embed_out = nn.Identity()
        score = ChoiceScorer(net)(*batch)
        torch.testing.assert_close(
            score, -torch.tensor(5.0).log() * torch.tensor([[1.0, 0.5, 1.0, 1.0]])
        )

    def test_hidden_gauge(self):
        torch.manual_seed(9)
        x = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            for build in (CIFARResNet18, CIFARViT):
                net = build(10).eval()
                before = net(x)
                permute_hidden(net)
                torch.testing.assert_close(net(x), before, atol=1e-4, rtol=1e-4)

    def test_independent_window_reaches_hidden_layer(self):
        net = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 2)).eval()
        nn.init.zeros_(net[1].weight)
        x, target = torch.randn(5, 2), torch.randn(5, 2)
        task = Task(target, target, (x,), target.argmax(1))
        reference = window_references(net, (x,), [task], "1")[0]
        weight = nn.Parameter(net[0].weight.detach().clone())
        uncoupled_layerwise_surrogate_backward(
            net, lambda _: weight, x, target, names=["0.weight"], reference=reference
        )
        self.assertGreater(weight.grad.norm().item(), 0)
        self.assertIsNone(net[1].weight.grad)

    def test_block_partition_updates_every_parameter_on_every_step(self):
        resnet = CIFARResNet18(10).eval()
        r_names = [k for k, _ in resnet.named_parameters()]
        r_blocks = parameter_blocks(r_names, "fc")
        self.assertEqual(len(r_blocks), 5)
        self.assertEqual([k for b in r_blocks for k in b], list(r_blocks[0]) + [
            k for b in r_blocks[1:] for k in b
        ])
        self.assertEqual(set(r_names), {k for b in r_blocks for k in b})
        self.assertEqual(sum(len(b) for b in r_blocks), len(r_names))
        net = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 2)).eval()
        x, target = torch.randn(4, 2), torch.randn(4, 2)
        params = {
            k: nn.Parameter(w.detach().clone()) for k, w in net.named_parameters()
        }
        blocks = parameter_blocks(list(params), "1")
        uncoupled_layerwise_surrogate_backward(
            net, params.__getitem__, x, target, blocks=blocks
        )
        self.assertTrue(all(p.grad is not None for p in params.values()))

    def test_stale_scaling_rows_excluded(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from yoneda_decode.protocol import write_json
        from yoneda_decode.training import summarize

        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "vision_metrics.json", {"stamp": "old", "scaling": {}})
            write_json(root / "pythia_metrics.json", {"stamp": "new", "ranks": {}})
            summarize(root, "new", lambda: None)
            summary = json.loads((root / "yoneda_decode_summary.json").read_text())
            self.assertFalse(summary["complete"])
            self.assertNotIn("vision", summary)
