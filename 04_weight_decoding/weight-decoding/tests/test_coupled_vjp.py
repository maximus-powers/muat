"""Compare every decoder gradient, including shared code generation."""

import unittest

try:
    import torch
    from torch import nn
    from torch.func import functional_call

    from weight_decoding import (
        CoupledOperatorDecoder,
        YonedaBehavioralProbeEncoder,
        coupled_layerwise_vjp_backward,
        uncoupled_layerwise_surrogate_backward,
    )
    from weight_decoding.coupled_vjp import functional_kl
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def causal_block():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = nn.MultiheadAttention(8, 2, batch_first=True)
            self.mlp = nn.Sequential(
                nn.LayerNorm(8), nn.Linear(8, 12), nn.GELU(), nn.Linear(12, 8)
            )

        def forward(self, x):
            mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1)
            y = self.attention(x, x, x, attn_mask=mask)[0]
            return x + self.mlp(x + y)

    return Block()


@unittest.skipIf(torch is None, "PyTorch required")
class GradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def compare(self, net, inputs, head_name=None):
        net = net.double().eval()
        if head_name is not None:
            with torch.no_grad():
                sub = net.get_submodule(head_name)
                sub.weight.zero_()
                sub.bias.zero_()
        x = inputs.double()
        teacher = torch.randn_like(net(x))
        decoder = CoupledOperatorDecoder(net, 8, 4, head_name=head_name).double()
        encoder = YonedaBehavioralProbeEncoder(6, 8).double()
        probes = torch.randn(6, 4, dtype=torch.double)
        params = [*encoder.parameters(), *decoder.parameters()]
        with torch.no_grad():
            for p in params:
                p.add_(torch.randn_like(p) * 0.03)
        state = decoder(*encoder(probes))
        logits = functional_call(net, state, x)
        loss = functional_kl(logits, teacher, 2.0)
        loss.backward()
        expected = [None if p.grad is None else p.grad.clone() for p in params]
        if head_name is not None:
            self.assertTrue(all(g is not None for g in expected))
        for p in params:
            p.grad = None

        def emit(name):
            return decoder.emit_param(name, *encoder(probes))

        actual = coupled_layerwise_vjp_backward(net, emit, x, teacher, temperature=2)
        torch.testing.assert_close(actual, loss.detach())
        for p, grad in zip(params, expected, strict=True):
            if grad is None:
                self.assertIsNone(p.grad)
                continue
            error = (p.grad - grad).abs()
            self.assertLess(error.max().item(), 1e-6)
            self.assertLess((error / grad.abs().clamp_min(1e-10)).max().item(), 1e-5)

    def test_conv(self):
        net = nn.Sequential(
            nn.Conv2d(2, 3, 3),
            nn.BatchNorm2d(3),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(27, 4),
        )
        self.compare(net, torch.randn(4, 2, 5, 5), head_name="4")

    def test_attention(self):
        self.compare(causal_block(), torch.randn(3, 5, 8))

    def test_correlated_windows_overshoot(self):
        net = (
            nn.Sequential(nn.Linear(1, 2, bias=False), nn.Linear(2, 2, bias=False))
            .double()
            .eval()
        )
        with torch.no_grad():
            net[0].weight.fill_(0.5)
            net[1].weight.copy_(torch.tensor([[0.5, 0.5], [-0.5, -0.5]]))
        x = torch.tensor([[1.0], [2.0]], dtype=torch.double)
        teacher = x @ torch.tensor([[1.8, -1.8]], dtype=torch.double)

        def step(backward):
            values = {
                k: nn.Parameter(2 * w.detach()) for k, w in net.named_parameters()
            }
            backward(net, values.__getitem__, x, teacher)
            grad = torch.cat([v.grad.flatten() for v in values.values()])
            updated = {k: v - 0.1 * v.grad for k, v in values.items()}
            return grad, functional_kl(functional_call(net, updated, x), teacher)

        exact, after = step(coupled_layerwise_vjp_backward)
        local, other = step(uncoupled_layerwise_surrogate_backward)
        self.assertGreater(((exact - local).norm() / exact.norm()).item(), 0.01)
        self.assertLess(after.item(), other.item())

    def test_equivariance_and_initial_state(self):
        net = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4), nn.Linear(4, 3))
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.zero_()
        decoder = CoupledOperatorDecoder(net, 8, 512, head_name="2").double()
        encoder = YonedaBehavioralProbeEncoder(7, 8).double()
        x = torch.randn(7, 3, dtype=torch.double)
        initial = decoder(*encoder(x))
        for k, v in net.named_parameters():
            self.assertTrue(torch.equal(initial[k], v.double()))
        self.assertEqual(decoder.layers[0].rank, 4)
        with torch.no_grad():
            for p in decoder.parameters():
                p.normal_(0, 0.2)
        order = [1, 2, 0]
        original = decoder(*encoder(x))
        permuted = decoder(*encoder(x[:, order]))
        for k, v in original.items():
            target = v[order] if k.startswith("2") else v
            torch.testing.assert_close(permuted[k], target)
        self.assertFalse(torch.equal(original["2.weight"], permuted["2.weight"]))

    def test_regularized_subset_replays_one_tensor_at_a_time(self):
        net = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)).eval()
        x = torch.randn(8, 3)
        y = torch.randn(8, 2)
        names = ("0.weight", "2.bias")
        offset = nn.Parameter(torch.tensor(0.12))
        base = dict(net.named_parameters())
        state = {k: base[k].detach() + offset for k in names}
        loss = functional_kl(functional_call(net, state, x), y)
        loss = loss + 0.3 * len(names) * offset.square()
        expected = torch.autograd.grad(loss, offset)[0]
        events = []

        def emit(name):
            weight = base[name].detach() + offset
            if torch.is_grad_enabled():
                events.append(("emit", name))
                weight.register_hook(lambda _: events.append(("backward", name)))
            else:
                events.append(("detached", name))
            return weight

        actual = coupled_layerwise_vjp_backward(
            net, emit, x, y, names=names, alpha_reg=0.3
        )
        torch.testing.assert_close(actual, loss.detach())
        torch.testing.assert_close(offset.grad, expected)
        self.assertEqual(
            events,
            [("detached", k) for k in names]
            + [(event, k) for k in names for event in ("emit", "backward")],
        )
        self.assertTrue(all(p.grad is None for p in net.parameters()))
