import numpy as np
import pytest
from behavioral_fingerprinting.isotropic_rosetta_whitening import (
    apply_zca_all_but_top,
    effective_ranks,
    fit_zca_all_but_top,
    is_parent_surrogate_precision_eligible,
    unique_hungarian_min_gap,
    whitened_quantile_kernel_similarity,
    zca_all_but_top_whiten,
)


def test_heldout_transform_uses_only_bridge_statistics() -> None:
    bridge = np.vstack([np.diag([10.0, 3, 1]), -np.diag([10.0, 3, 1])]) + 7
    state = fit_zca_all_but_top(bridge)
    x = np.array([[123.0, 10.0, 6.0]])
    expected = [[0, 3 / np.sqrt(18 / 5 + 1e-6), -1 / np.sqrt(2 / 5 + 1e-6)]]
    np.testing.assert_allclose(state.transform(x), expected, atol=1e-12)
    batch = np.vstack([x, [[1e9, -2e9, 4e8]], x + 12])
    np.testing.assert_allclose(
        apply_zca_all_but_top(state, batch)[:1], expected, atol=1e-12
    )
    with pytest.raises(ValueError):
        state.transform([[1.0]])


def test_effective_ranks_agree_across_anisotropic_charts() -> None:
    rng = np.random.default_rng(45)
    for scale in ([300, 10, 1, 1], [12, 3, 2, 1]):
        bridge = rng.normal(size=(120, 4)) * scale
        assert effective_ranks(bridge)[0] < 2
        np.testing.assert_allclose(
            effective_ranks(zca_all_but_top_whiten(bridge)), (3, 3), atol=1e-8
        )
    with pytest.raises(ValueError):
        fit_zca_all_but_top(np.ones((3, 2)))


def test_continuous_assignment_and_real_ties() -> None:
    x = np.random.default_rng(81).normal(size=(15, 5))
    state = fit_zca_all_but_top(x[:10])
    y = state.transform(x[10:])
    scores = whitened_quantile_kernel_similarity(y, y[::-1] + 0.0001)
    assert unique_hungarian_min_gap(scores) > 0
    assert np.array_equal(scores.argmax(1), np.arange(4, -1, -1))
    assert unique_hungarian_min_gap([[1.0, 1.0], [1 - 1e-9, 1.0]]) == pytest.approx(
        1e-9
    )
    with pytest.raises(ValueError, match="ambiguous"):
        unique_hungarian_min_gap([[1, 2], [2, 3]])


def test_precision_allowlist() -> None:
    assert all(
        map(is_parent_surrogate_precision_eligible, ["bf16", "FP16", "FP8", "int8"])
    )
    assert not any(
        map(
            is_parent_surrogate_precision_eligible,
            ["NF4", "fp4", "AWQ-4bit", "int4", "BF16-NF4", "unknown"],
        )
    )
