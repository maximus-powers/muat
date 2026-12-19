"""Interchange and changes of hidden coordinates."""

import pytest
import torch
from torch import Tensor

from behavioral_fingerprinting import CounterfactualJacobianFeaturizer, intervene


def pairs(device: str = "cpu") -> tuple[Tensor, Tensor, Tensor]:
    g = torch.Generator().manual_seed(17)
    base, source = torch.randn(2, 60, 7, dtype=torch.double, generator=g).to(device)
    return base, source, (source - base)[:, :2]


@pytest.mark.parametrize("method", ["iwasawa_qr", "obs_whitened", "haar", "permuted"])
def test_interchange(method: str) -> None:
    base, source, y = pairs()
    f = CounterfactualJacobianFeaturizer(2, method=method, seed=5).fit(
        base, source, y, split="train"
    )
    u = f.basis
    torch.testing.assert_close(u.T @ u, torch.eye(2, dtype=u.dtype))
    assert torch.equal(f.intervene(base, base), base)
    features, error = f.featurize(base)
    torch.testing.assert_close(f.inverse_featurize(features, error), base)
    swapped = f.intervene(base, source)
    torch.testing.assert_close(
        f.inverse_featurize(f.featurize(source)[0], error), swapped
    )
    torch.testing.assert_close(swapped @ u, source @ u)
    torch.testing.assert_close(intervene(base, source, -u), swapped)
    assert torch.equal(u, f.fit(base, source, y, split="train").basis)
    if method in ("permuted", "haar"):
        assert float((u[:2] ** 2).sum()) < 1.9


@pytest.mark.parametrize("method", ["iwasawa_qr", "obs_whitened", "permuted"])
def test_orthogonal_gauge(method: str) -> None:
    base, source, y = pairs()
    q = torch.linalg.qr(base[:7]).Q
    f = CounterfactualJacobianFeaturizer(2, method=method).fit(
        base, source, y, split="train"
    )
    g = CounterfactualJacobianFeaturizer(2, method=method).fit(
        base @ q, source @ q, y, split="train"
    )
    torch.testing.assert_close(g.basis, q.T @ f.basis)
    torch.testing.assert_close(
        g.intervene(base @ q, source @ q), f.intervene(base, source) @ q
    )


def test_bad_pairs() -> None:
    f = CounterfactualJacobianFeaturizer(2)
    base, source, y = pairs()
    for split in ["validation", "test"]:
        with pytest.raises(ValueError, match="train"):
            f.fit(base, source, y, split=split)
    for target in (y[:-1], y * torch.nan, y * 0):
        with pytest.raises(ValueError):
            f.fit(base, source, target, split="train")
    with pytest.raises(RuntimeError):
        f.intervene(base, source)
    with pytest.raises(ValueError):
        intervene(base, source[:2], y)
    with pytest.raises(ValueError):
        CounterfactualJacobianFeaturizer(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_interchange() -> None:
    base, source, y = pairs("cuda")
    f = CounterfactualJacobianFeaturizer(2, method="obs_whitened").fit(
        base, source, y, split="train"
    )
    torch.testing.assert_close(f.intervene(base, source) @ f.basis, source @ f.basis)
