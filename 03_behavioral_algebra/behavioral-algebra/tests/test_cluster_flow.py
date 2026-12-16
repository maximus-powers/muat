from inspect import signature
from itertools import permutations

import pytest
import torch
from behavioral_algebra import ScaleFlow, calibrate_flow, competent, fit_lcb_router


def test_tag_free_permutation_and_dominance() -> None:
    words = ["alpha"] * 8 + ["beta"] * 6 + ["charlie"] * 4
    scores = torch.tensor(
        [[1, 0, 0]] * 8 + [[0, 1, 0]] * 6 + [[0, 0, 1]] + [[0, 0, 0]] * 3
    )
    router = fit_lcb_router(words, scores, k=3, z=1.64)
    assert tuple(signature(router.route).parameters) == ("unlabeled_queries",)
    assert router.default == 0
    queries = ["alpha", "beta", "charlie", "beta"]
    expected = torch.tensor([0, 1, 0, 1])
    for ix in permutations(range(4)):
        result = router.route([queries[i] for i in ix])
        assert torch.equal(result, expected[list(ix)])
    assert torch.equal(
        router.bounds.max(1).values > 0, router.winners != router.default
    )
    with pytest.raises(TypeError):
        router.route([{"domain": "arbitrary"}])  # type: ignore[list-item]
    mask = torch.tensor([True, False, True])
    assert (
        fit_lcb_router(words, scores, k=3, z=1.64, admitted=mask).route(["beta"]).item()
        == 0
    )


def test_singleton_and_exact_tie() -> None:
    router = fit_lcb_router(
        ["one", "one", "two"], torch.tensor([[1, 0], [1, 0], [0, 1]]), k=2, z=1.0
    )
    assert router.route(["two"]).item() == 0
    with pytest.raises(ValueError):
        fit_lcb_router(["one", "one"], torch.ones((2, 2)), k=2, z=1.0)
    with pytest.raises(ValueError):
        fit_lcb_router(["one", "two"], torch.ones((2, 2)), k=2, z=0.5)


def test_each_rung_can_veto() -> None:
    losses = torch.tensor([0.2, 0.3, 0.4])
    assert competent(losses, 2, 0.05)
    for index in range(3):
        bad = losses.clone()
        bad[index] = 0.66
        assert not competent(bad, 2, 0.05)
    with pytest.raises(ValueError):
        competent(losses[:2], 2, 0.05)


def test_regularized_log_flow_and_abstention() -> None:
    x = torch.tensor([[1.0, -1.0], [0.5, -0.5]], dtype=torch.double)
    a, b, c, d = [(x * j).softmax(1) for j in range(1, 5)]
    flow = calibrate_flow(a, b, c, (1.0, 2.0, 4.0))
    gate = torch.tensor([True, False])
    out = flow.forecast(a, b, c, 8.0, gate)
    assert torch.allclose(out[0], d[0])
    assert torch.equal(out[1], c[1])
    assert torch.allclose(flow.forecast(a, b, c, 8.0, gate, reverse=True)[0], b[0])
    sharp = ScaleFlow((1.0, 2.0, 4.0), 1.0, 1.0, 0.0)
    assert (
        flow.forecast(a, a, c, 8.0, gate)[0, 0]
        < sharp.forecast(a, a, c, 8.0, gate)[0, 0]
    )
    assert torch.equal(flow.forecast(a, c, c, 8.0, gate), c)
    with pytest.raises(ValueError):
        calibrate_flow(a, b, c, (1.0, 1.0, 4.0))
