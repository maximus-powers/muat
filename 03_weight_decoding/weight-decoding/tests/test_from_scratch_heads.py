import pytest
import torch
from weight_decoding.from_scratch_heads import ARMS, GRAPHS, FromScratchDecoder, student


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_slots_follow_the_same_permutation_through_every_graph(arm):
    torch.manual_seed(20261215)
    model = FromScratchDecoder(arm)
    assert 3800000 <= sum(p.numel() for p in model.parameters()) <= 4200000
    logp = (torch.randn(2, 256, 10) / 2).log_softmax(-1)
    x = torch.randn(2, 64, 3, 16, 16)
    order = torch.randperm(10)
    for graph in GRAPHS:
        weights = model.emit(x, logp, graph)
        expected = student(x, graph, weights)
        actual = model(x, logp[:, :, order], graph)
        assert torch.isfinite(actual).all() and actual.std() > 0
        torch.testing.assert_close(actual, expected[:, :, order], rtol=0, atol=1e-5)


def test_live_handoff_only_changes_later_weights():
    torch.manual_seed(124)
    a = FromScratchDecoder(ARMS[1], 250000)
    b = FromScratchDecoder(ARMS[2], 250000)
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, 80, 3, 16, 16)
    p = torch.randn(1, 256, 10).log_softmax(-1)
    graph = "Conv5-ResidualSkip"
    first = a.emit(x, p, graph)
    changed = x.clone()
    changed[:, 64:] += 1
    assert all(torch.equal(v, a.emit(changed, p, graph)[k]) for k, v in first.items())
    assert not torch.equal(first["1"], a.emit(x + 1, p, graph)["1"])
    assert torch.equal(b.emit(x, p, graph)["1"], b.emit(x + 1, p, graph)["1"])


def test_slot_tied_flow_and_weight_gradients():
    torch.manual_seed(31)
    x = torch.randn(1, 5, 3, 16, 16)
    logp = torch.randn(1, 256, 10).log_softmax(-1)
    model = FromScratchDecoder(ARMS[6])
    w = model.emit(x, logp, "Conv4-Plain")
    assert w["head"].shape == (1, 10, 65)
    assert not torch.equal(w["head"][0, 0], w["head"][0, 1])
