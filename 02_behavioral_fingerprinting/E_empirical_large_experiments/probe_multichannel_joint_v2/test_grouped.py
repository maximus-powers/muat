"""Independent checks against direct refits of the pinned study readout."""

import numpy as np
from behavioral_fingerprinting import readout_hillclimb as readout
from channels import ARMS, Panel
from grouped import evaluate, permutations, summarize
from protocol import TARGETS, first_freeze
from score_reserved_families import report


def test_per_draw_refit():
    n = 24
    ids = list(range(n))
    groups = np.repeat(np.arange(4), 6)
    rng = np.random.default_rng(34)
    blocks = ("open", "internal", "greedy", "fixed", "replay", "raw", "blind")
    x = {key: rng.normal(size=(n, 6)) for key in blocks}
    x.update(valid=np.ones((n, 1)), drift=rng.normal(size=(n, 64)))
    y = {key: rng.normal(size=(n, 8)) for key in TARGETS}
    panel = Panel(ids, groups, x, y)
    strata = [ids[i : i + 8] for i in range(0, n, 8)]
    draws = permutations(ids, strata, 123, 5)
    for cell in strata:
        assert (np.sort(draws[:, cell], axis=1) == cell).all()
    first = first_freeze()["cohorts"]["full"]
    fits = evaluate(panel, first, draws)["open_items"]
    reference = []
    for i, draw in enumerate(draws):
        direct = {}
        for arm in ARMS:
            result = readout.evaluate(
                lambda train, key=arm: panel.design(key, train),
                "ridge",
                y["open_items"][draw],
                groups,
            )
            np.testing.assert_allclose(fits[arm].scores()[i], result.scores[0])
            direct[arm] = result
        nested, _ = readout.nested_search(direct, groups)
        reference.append(nested.scores[0])
    summary = summarize(fits, np.unique(groups))
    assert summary["permutations"]["nested"]["exceed"] == sum(
        s >= reference[0] for s in reference[1:]
    )


def test_reference_mean_and_family_weight():
    y = np.array([[1.0], [1.0], [3.0]])
    pred = np.array([[1.0], [1.0], [1.5]])
    result = report(
        y,
        pred,
        np.zeros(1),
        np.array([1, 1, 2]),
        [0, 1, 2],
        np.array([[0, 1, 2], [2, 1, 0]]),
    )
    np.testing.assert_allclose(result["pooled"]["r2"], 1 - 2.25 / 11)
    assert result["macro_family"]["r2"] == 0.875
    assert result["permutation"]["p"] == 0.5


def test_masked_values_use_training_mean():
    x = {
        "internal": np.ones((4, 1)),
        "drift": np.repeat([[1.0], [3.0], [500.0], [0.0]], 64, axis=1),
        "valid": np.array([[1], [1], [1], [0]]),
    }
    panel = Panel(list(range(4)), np.arange(4), x, {})
    design = panel.design("internal/ridge", np.array([0, 1]))
    np.testing.assert_array_equal(design[3, -64:], np.full(64, 2.0))
