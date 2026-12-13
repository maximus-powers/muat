"""Small CPU models exercise the study code without downloading checkpoints."""

import unittest
from types import SimpleNamespace

try:
    import torch
    from torch import nn
    from torch.func import functional_call

    from weight_decoding import uncoupled_layerwise_surrogate_backward
    from weight_decoding.coupled_vjp import functional_kl
    from yoneda_decode.pythia_scaling import ChoiceScorer, label_histograms, tokenize
    from yoneda_decode.reasoning import Example
    from yoneda_decode.training import (
        Task,
        Translator,
        parameter_blocks,
        translator_step_backward,
        window_references,
    )
    from yoneda_decode.vision_models import CIFARResNet18, CIFARViT, permute_hidden
    from yoneda_decode.vision_specialists import (
        MICRO_INDICES,
        materialize_vision_splits,
    )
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
            net, params.__getitem__, x, target, blocks=blocks, normalize_blocks=True
        )
        self.assertTrue(all(p.grad is not None for p in params.values()))
        for p in params.values():
            p.grad = None
        expected_mean = sum(
            functional_kl(
                functional_call(net, {**dict(net.named_parameters()), **{
                    k: params[k] for k in b
                }}, x),
                target,
            )
            for b in blocks
        ) / len(blocks)
        expected_mean.backward()
        expected_grads = {k: p.grad.clone() for k, p in params.items()}
        for p in params.values():
            p.grad = None
        actual_mean = uncoupled_layerwise_surrogate_backward(
            net, params.__getitem__, x, target, blocks=blocks, normalize_blocks=True
        )
        torch.testing.assert_close(actual_mean, expected_mean.detach())
        for k, p in params.items():
            torch.testing.assert_close(p.grad, expected_grads[k])

    def test_translator_step_matches_monolithic_autograd_both_paths(self):
        torch.manual_seed(17)
        for head in ("2", None):
            net = nn.Sequential(
                nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 4)
            ).double().eval()
            if head is not None:
                with torch.no_grad():
                    net[2].weight.zero_()
                    net[2].bias.zero_()
            model = Translator(net, probes=5, rank=3, head=head).double()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.05 * torch.randn_like(p))
            response = torch.randn(5, 4, dtype=torch.double)
            x = torch.randn(7, 6, dtype=torch.double)
            target = torch.randn(7, 4, dtype=torch.double)
            mono = functional_kl(
                functional_call(net, model(response), x), target, 2.0
            )
            mono.backward()
            params = list(model.parameters())
            expected = [None if p.grad is None else p.grad.clone() for p in params]
            if head is not None:
                self.assertTrue(all(g is not None for g in expected))
            else:
                self.assertIsNotNone(model.choice_pool.weight.grad)
            for p in params:
                p.grad = None
            step_loss = translator_step_backward(
                model, net, (x,), response, target, coupled=True, temperature=2.0
            )
            torch.testing.assert_close(step_loss, mono.detach())
            for p, g in zip(params, expected, strict=True):
                if g is None:
                    self.assertIsNone(p.grad)
                else:
                    self.assertLess((p.grad - g).abs().max().item(), 1e-6)

    def test_dataset_spy_isolates_probes_and_forbids_unseen_decoding(self):
        class SpySplit:
            def __init__(self, fine: list[int], forbidden_fn):
                self._fine = fine
                self._coarse = [v // 5 for v in fine]
                self._forbidden_fn = forbidden_fn
                self.selected_batches: list[list[int]] = []

            def __getitem__(self, key: str):
                if key == "img":
                    raise AssertionError("Direct full-split image decode is forbidden")
                if key == "fine_label":
                    return self._fine
                if key == "coarse_label":
                    return self._coarse
                raise KeyError(key)

            def select(self, indices: list[int]):
                bad = [i for i in indices if self._forbidden_fn(self._fine[i])]
                if bad:
                    raise AssertionError(f"Decoded excluded class rows: {bad[:5]}")
                self.selected_batches.append(list(indices))
                labels = torch.tensor([self._fine[i] for i in indices])
                imgs = torch.zeros((len(indices), 2, 2, 3), dtype=torch.uint8)

                class _View:
                    def __getitem__(self, _slice):
                        return {"img": imgs, "fine_label": labels}

                return SimpleNamespace(with_format=lambda *a, **kw: _View())

        train_fine = [c for c in range(100) for _ in range(500)]
        test_fine = [c for c in range(100) for _ in range(100)]
        plan_holder: dict[str, set[int]] = {}
        train_spy = SpySplit(
            train_fine, lambda lbl: lbl in plan_holder.get("unseen", set())
        )
        test_spy = SpySplit(
            test_fine, lambda lbl: lbl not in plan_holder.get("allowed_test", set())
        )
        from yoneda_decode.protocol import vision_plan

        preview = vision_plan(train_fine, [v // 5 for v in train_fine])
        plan_holder["unseen"] = set(preview.unseen)
        plan_holder["allowed_test"] = {
            lbl for i in MICRO_INDICES for lbl in preview.tasks[i]
        }
        plan, probes, _, fit_split, _, _, iso = materialize_vision_splits(
            {"train": train_spy, "test": test_spy}, micro=True, device="cpu"
        )
        self.assertEqual(plan, preview)
        self.assertEqual(len(probes), 256)
        self.assertEqual(len(fit_split[0]), 39744)
        self.assertEqual(iso["fit_probe_overlap"], 0)
        self.assertEqual(set(train_spy.selected_batches[0]) & set(
            train_spy.selected_batches[1]
        ), set())
        hists = label_histograms()
        self.assertEqual(len(hists), 32)
        for row in hists.values():
            self.assertEqual(row["full_cube"], {"0": 128, "1": 128, "2": 128, "3": 128})
            self.assertEqual(sum(row["fit"].values()), 320)
            self.assertEqual(sum(row["test"].values()), 128)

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
