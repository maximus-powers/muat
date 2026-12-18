import json
from pathlib import Path

import pytest
import torch
from torch.nn.functional import normalize
from weight_decoding.zero_sgd_routers import (
    CosinePromptGate,
    PEERProductKeyRouter,
    RidgeMixtureTargetRouter,
    Router,
    ShrinkageMahalanobisLDARouter,
    ShuffledCentroidRouter,
)


def test_centroid_and_hostile_control() -> None:
    x = torch.eye(4).repeat(2, 1)
    labels = torch.arange(4).repeat(2)
    normal: Router = CosinePromptGate.fit(x, labels)
    shuffle = ShuffledCentroidRouter.fit(x, labels, seed=13)
    assert torch.equal(normal.route(x * 4, 1).indices[:, 0], labels)
    assert (shuffle.route(x, 1).indices[:, 0] != labels).all()
    assert torch.equal(
        shuffle.weight, ShuffledCentroidRouter.fit(x, labels, seed=13).weight
    )


def test_lda_matches_shrunk_mahalanobis() -> None:
    x = torch.randn(60, 3, dtype=torch.double) * torch.tensor([3.0, 0.1, 1.0])
    y = torch.arange(60) % 3
    router = ShrinkageMahalanobisLDARouter.fit(x, y)
    means = torch.stack([x[y == i].mean(0) for i in range(3)])
    centered = x - means[y]
    samples = centered[:, :, None] * centered[:, None, :]
    cov = samples.mean(0)
    target = torch.eye(3, dtype=x.dtype) * cov.diagonal().mean()
    beta = (samples - cov).square().sum() / len(x) ** 2
    shrink = (beta / (cov - target).square().sum()).clamp(max=1.0)
    precision = torch.linalg.inv(cov.lerp(target, shrink) + torch.eye(3) * 1e-8)
    diff = x[:, None, :] - means
    expected = (-0.5 * ((diff @ precision) * diff).sum(-1)).softmax(-1)
    torch.testing.assert_close(router.logits(x).softmax(-1), expected)


@pytest.mark.parametrize("n", [3, 12])
def test_ridge(n: int) -> None:
    x = torch.randn(n, 5, dtype=torch.double)
    z = torch.randn(n, 3, dtype=torch.double)
    router = RidgeMixtureTargetRouter.fit(x, z, ridge=0.5, beta=5.0)
    torch.testing.assert_close(
        (x.T @ x + 0.5 * torch.eye(5)) @ router.weight.T, 5.0 * (x.T @ z)
    )


@pytest.mark.parametrize(("m", "k"), [(2, 3), (32, 4)])
def test_product_keys_match_exhaustive_softmax(m: int, k: int) -> None:
    x = normalize(torch.randn(m * m, 7, dtype=torch.double))
    router = PEERProductKeyRouter.fit(x, torch.arange(len(x)))
    assert router.left.numel() + router.right.numel() == 7 * m
    query = torch.randn(5, 7, dtype=torch.double)
    dense = torch.cat(
        (router.left.repeat_interleave(m, 0), router.right.repeat(m, 1)), 1
    )
    p, i = (query @ dense.T).softmax(1).topk(k)
    route = router.route(query, k)
    assert torch.equal(route.indices, i)
    torch.testing.assert_close(route.probabilities, p)
    with pytest.raises(ValueError):
        router.route(query, m * m + 1)


@pytest.mark.parametrize("count", [64, 256])
def test_full_partition_calibration(count: int) -> None:
    labels = torch.arange(count)
    x = torch.eye(count) * count**0.5
    for router in (
        CosinePromptGate.fit(x, labels),
        RidgeMixtureTargetRouter.fit(x, torch.eye(count)),
    ):
        scores = router.logits(x)
        torch.testing.assert_close(scores, x @ router.weight.T)
        full = torch.cat((scores, x.new_zeros(count, 8)), dim=1).softmax(-1)
        assert (full.diagonal() > 0.85).all()
        assert torch.equal(full.argmax(-1), labels)
    m = int(count**0.5)
    pairs = torch.cat((torch.eye(m)[labels // m], torch.eye(m)[labels % m]), dim=1)
    product = PEERProductKeyRouter.fit(pairs, labels).route(pairs, 1)
    assert (product.probabilities > 0.85).all()
    assert torch.equal(product.indices[:, 0], labels)


def test_temperature_accounts_for_sink_rows() -> None:
    x = torch.eye(4)
    for beta in (2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="beta"):
            CosinePromptGate.fit(x, torch.arange(4), beta=beta, k_max=8)
        with pytest.raises(ValueError, match="beta"):
            RidgeMixtureTargetRouter.fit(x, x, beta=beta, k_max=8)


def test_router_config_on_product_grid() -> None:
    path = Path(__file__).parents[1] / "configs/zero_sgd_routers.json"
    config = json.loads(path.read_text())
    labels = torch.arange(16)
    grid = torch.eye(4)
    x = torch.cat((grid[labels // 4], grid[labels % 4]), dim=1)
    beta = config["beta"]
    routers: dict[str, Router] = {
        "cosine": CosinePromptGate.fit(x, labels, beta=beta),
        "shuffled": ShuffledCentroidRouter.fit(
            x, labels, beta=beta, seed=config["seed"]
        ),
        "peer": PEERProductKeyRouter.fit(x, labels, beta=beta),
    }
    assert config["routers"] == list(routers)
    for key in config["routers"]:
        for k in config["ablate_k"]:
            route = routers[key].route(x, k)
            assert route.indices.shape == (16, k)
            assert torch.equal(route.indices[:, 0], labels) == (key != "shuffled")
            assert torch.all(route.probabilities.sum(1) <= 1.0 + 1e-6)
