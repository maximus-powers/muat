import pytest
import torch
from weight_decoding.from_scratch_heads import GRAPHS, student
from weight_decoding.hillclimb_v2 import ARMS, Decoder, ridge_head


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_permutation_equivariance(arm):
    torch.manual_seed(47)
    model = Decoder(arm).eval()
    probes = torch.randn(1, 256, 3, 16, 16)
    p = torch.randn(1, 256, 10).log_softmax(-1)
    order = torch.randperm(10)
    query = probes[:, :7]
    for graph in GRAPHS:
        expected = model(probes, p, graph, query)
        actual = model(probes, p[:, :, order], graph, query)
        assert expected.std() > 0
        torch.testing.assert_close(actual, expected[:, :, order], atol=2e-5, rtol=0)
        if arm != ARMS[0]:
            weights = model.emit(probes, p, graph)
            torch.testing.assert_close(student(query, graph, weights), expected)


def test_ridge_normal_equations_and_gradient():
    h = torch.randn(2, 256, 64, dtype=torch.double, requires_grad=True)
    p = torch.randn(2, 256, 10, dtype=torch.double).log_softmax(-1)
    w = ridge_head(h, p, 0.2)
    err = h @ w[:, :, :-1].mT + w[:, None, :, -1] - 2 * (p - p.mean(-1, True))
    assert err.mean(1).abs().max() < 1e-10
    assert (h.mT @ err + 0.2 * w[:, :, :-1].mT).abs().max() < 1e-9
    w.square().sum().backward()
    assert h.grad.isfinite().all() and h.grad.norm() > 0
    with pytest.raises(ValueError):
        ridge_head(h, p, 0)


@pytest.mark.parametrize("mechanism", ARMS[1:4])
def test_virtual_edges_update_gate_only_with_augmentation(mechanism):
    torch.manual_seed(8)
    model = Decoder(ARMS[4], mechanism=mechanism)
    p = torch.randn(1, 256, 10).log_softmax(-1)
    seen = model.filters(p, "Conv4-Plain", False)
    virtual = model.filters(p, "Conv4-Plain", True)
    assert "skip" not in seen and torch.count_nonzero(virtual["skip"]) == 0
    assert (
        torch.count_nonzero(model.filters(p, "Conv5-ResidualSkip", False)["skip"]) == 0
    )
    virtual["skip"].sum().backward()
    assert model.alpha.grad.abs() > 0
    with torch.no_grad():
        model.alpha.fill_(0.25)
        order = torch.randperm(10)
        actual = model.filters(p[:, :, order], "Conv5-ResidualSkip", False)
        expected = model.filters(p, "Conv5-ResidualSkip", False)
        torch.testing.assert_close(actual["skip"], expected["skip"])
        assert actual["skip"].abs().sum() > 0
