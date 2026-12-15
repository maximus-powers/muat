import numpy as np
import pytest
from behavioral_fingerprinting.probe_saturation import grouped_r2


def test_ridge_nested_refit_matches_original_each_draw():
    from behavioral_fingerprinting.readout_hillclimb import evaluate

    rng = np.random.default_rng(34)
    x = rng.normal(size=(20, 8))
    y = rng.normal(size=(20, 4))
    groups = np.repeat(np.arange(5), 4)
    draws = np.stack([np.arange(20)] + [rng.permutation(20) for _ in range(10)])
    actual = evaluate(lambda train: x, "ridge", y, groups, draws)
    expected = grouped_r2(x, y[draws], groups, np.arange(20))
    np.testing.assert_allclose(actual.scores, expected, atol=1e-8)
    np.testing.assert_allclose(actual.predicted.shape, y.shape)


def test_lockbox_does_not_change_fit():
    from behavioral_fingerprinting.readout_hillclimb import evaluate

    rng = np.random.default_rng(99)
    x = rng.normal(size=(40, 11))
    y = rng.normal(size=(40, 4))
    groups = np.repeat(np.arange(5), 8)
    held = groups == 4

    def features(train):
        assert not np.intersect1d(train, np.flatnonzero(held)).size
        return x

    for kernel in ("ridge", "cosine", "rbf", "svd", "pls"):
        a = evaluate(features, kernel, y, groups, held=held)
        y[held] *= -2
        b = evaluate(features, kernel, y, groups, held=held)
        np.testing.assert_allclose(a.predicted[held], b.predicted[held])
        assert a.parameters == b.parameters


def test_restricted_permutations():
    from behavioral_fingerprinting.readout_hillclimb import blocked_draws

    parents = np.repeat(np.arange(24), 2)
    split = parents >= 12
    draws = blocked_draws(parents, parents, split, 11, 60)
    assert draws.shape == (61, 48)
    assert not np.array_equal(draws[0], draws[1])
    for order in draws:
        np.testing.assert_array_equal(np.sort(order), np.arange(48))
        np.testing.assert_array_equal(split[order], split)
        np.testing.assert_array_equal(order[::2] + 1, order[1::2])


def test_targets_and_blind_features():
    from behavioral_fingerprinting.readout_hillclimb import features, targets

    rng = np.random.default_rng(0)
    a = rng.uniform(1, 2, (7, 768, 4))
    key = np.zeros(768, dtype=int)
    a[..., 0] = 0.125
    y, halves = targets(a, key)
    assert y["T3_item_contrasts_768d"].shape == (7, 768)
    assert np.all(y["T1_accuracy_8d"] == 1) and np.all(halves == 1)
    np.testing.assert_allclose(y["T2_relative_domain_nll_8d"].mean(1), 0, atol=1e-13)
    assert np.all(y["uncentered_domain_nll_8d"] == 0.125)
    x = a[:, :64]
    blind = features(x)
    assert blind.shape == (7, 6 * 64 + 7)
    assert features(x, key[:64]).shape[1] == blind.shape[1] + 16
    residuals = blind[:, :256].reshape(7, 64, 4)
    np.testing.assert_allclose(residuals.sum(2), 0, atol=1e-12)
    np.testing.assert_allclose(residuals.sum(1), 0, atol=1e-12)
    with pytest.raises(ValueError):
        targets(a[:, :-1], key)


def test_split_and_retrieval():
    from diagnostic import partition, retrieval

    families = np.repeat(np.arange(16).astype(str), 5)
    dev, held = partition(families)
    assert len(dev) == 12 and len(held) == 4 and set(dev).isdisjoint(held)
    assert (dev, held) == partition(families)
    y = np.eye(80)
    assert set(retrieval(y, y, families, families, None).values()) == {1.0}


def test_large_output_permutations_and_panel_order():
    from behavioral_fingerprinting.readout_hillclimb import evaluate, panel_order

    rng = np.random.default_rng(66)
    x = rng.normal(size=(15, 8, 3))
    groups = np.repeat(np.arange(5), 3)
    for method in ("leverage", "separation"):
        np.testing.assert_array_equal(np.sort(panel_order(x, method)), np.arange(8))
    y = rng.normal(size=(15, 90))
    draws = np.stack([np.arange(15), rng.permutation(15)])
    flat = x.reshape(15, -1)
    a = evaluate(lambda train: flat, "ridge", y, groups, draws)
    np.testing.assert_allclose(
        a.scores, grouped_r2(flat, y[draws], groups, np.arange(15)), atol=1e-7
    )


def test_permuted_pls_matches_individual_refits():
    from behavioral_fingerprinting.readout_hillclimb import evaluate

    rng = np.random.default_rng(777)
    x = rng.normal(size=(24, 18))
    y = rng.normal(size=(24, 100))
    families = np.repeat(np.arange(4), 6)
    draws = np.stack([np.arange(24), rng.permutation(24), rng.permutation(24)])
    many = evaluate(lambda train: x, "pls", y, families, draws)
    for i, order in enumerate(draws):
        one = evaluate(lambda train: x, "pls", y[order], families)
        assert many.scores[i] == pytest.approx(one.scores[0], abs=1e-7)


def test_unseal_requires_matching_second_freeze(tmp_path):
    from diagnostic import check_second_freeze

    with pytest.raises(FileNotFoundError):
        check_second_freeze(tmp_path, ["a"], ["b"])
    (tmp_path / "dev_2b_freeze_manifest.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        check_second_freeze(tmp_path, ["a"], ["b"])
    from study_data import sha

    path = tmp_path / "dev_2b_freeze_manifest.json"
    path.with_suffix(".sha256").write_text(sha(path))
    with pytest.raises(ValueError):
        check_second_freeze(tmp_path, ["a"], ["b"])


def test_nested_panel_choice_uses_inner_errors_for_every_fold_and_draw():
    from behavioral_fingerprinting.readout_hillclimb import evaluate, nested_search

    rng = np.random.default_rng(271)
    x = rng.normal(size=(30, 6))
    y = x[:, :1] + 0.01 * rng.normal(size=(30, 1))
    groups = np.repeat(np.arange(5), 6)
    draws = np.stack([np.arange(30)] + [rng.permutation(30) for _ in range(8)])
    designs = [x[:, :1], x[:, 1:], x]

    def fit(target, orders):
        fits = {
            str(i): evaluate(lambda train, x=design: x, "ridge", target, groups, orders)
            for i, design in enumerate(designs)
        }
        return nested_search(fits, groups)

    combined, choices = fit(y, draws)
    assert np.unique(choices).size > 1
    for j, order in enumerate(draws):
        single, individual = fit(y[order], None)
        assert combined.scores[j] == pytest.approx(single.scores[0], abs=1e-8)
        np.testing.assert_array_equal(choices[:, j], individual[:, 0])
    changed = y.copy()
    changed[groups == 0] = 1000
    other, other_choices = fit(changed, None)
    assert choices[0, 0] == other_choices[0, 0]
    np.testing.assert_allclose(
        other.predicted[groups == 0], combined.predicted[groups == 0]
    )
