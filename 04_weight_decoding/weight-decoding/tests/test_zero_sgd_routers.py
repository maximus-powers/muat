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
    router = RidgeMixtureTargetRouter.fit(x, z, ridge=0.5)
    torch.testing.assert_close(
        (x.T @ x + 0.5 * torch.eye(5)) @ router.weight.T, x.T @ z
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
