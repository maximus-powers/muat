import torch
from weight_decoding.lora_shared_chart import FreeCore, SharedChart, ridge, safe_step
from weight_decoding.lora_synthesis import AdapterBank


def panel():
    torch.random.default_generator.manual_seed(41)
    return [{"q": (torch.randn(3, 11), torch.randn(9, 3))} for _ in range(16)]


def test_full_span_same_mixture_and_invertible_gauges():
    teachers = panel()
    bank = AdapterBank(teachers, 6)
    w = torch.randn(16).softmax(0)
    chart = SharedChart(bank, None)
    expected = bank.operators(w)["q"]
    assert (expected - chart.mix(w)["q"]).abs().max() <= 1e-5
    gauged = []
    for teacher in teachers:
        a, b = (x.double() for x in teacher["q"])
        r = torch.randn(3, 3, dtype=a.dtype) + 4 * torch.eye(3)
        gauged.append({"q": (torch.linalg.solve(r, a), b @ r)})
    original = AdapterBank(
        [{"q": tuple(x.double() for x in t["q"])} for t in teachers], 6
    )
    rotated = AdapterBank(gauged, 6)
    torch.testing.assert_close(original.op_q, rotated.op_q, atol=1e-12, rtol=0)
    for k in (None, 5):
        torch.testing.assert_close(
            SharedChart(original, k).mix(w.double())["q"],
            SharedChart(rotated, k).mix(w.double())["q"],
            atol=1e-11,
            rtol=0,
        )


def test_zero_step_is_exact_base_with_nonzero_first_gradient():
    chart = SharedChart(AdapterBank(panel(), 6), 4)
    z = torch.randn(16, 20)
    decoder = FreeCore(z, chart)
    x, base = torch.randn(7, 11), torch.randn(7, 9)
    cores, gates = decoder(z[0])
    assert gates.count_nonzero() == 0
    logits = base + x @ chart.decode(cores)["q"].T
    assert torch.equal(base, logits)
    logits.square().sum().backward()
    assert decoder.gate.weight.grad.norm() > 0


def test_ridge_and_nonlinear_rejection():
    j = torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    w = ridge(j, torch.ones(3), 1.0)
    torch.testing.assert_close(w, torch.tensor([0.5, 0.4]))
    assert safe_step([0.0, 0.5, 1.0], [1.0, 2.0, 3.0]) == 0
    assert safe_step([0.0, 0.5, 1.0], [1.0, 0.5, 0.5]) == 0.5
