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
    x.update(availability=np.ones((n, 1)))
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
    x = {"internal": np.repeat([[1.0], [3.0], [500.0], [np.nan]], 64, axis=1)}
    panel = Panel(list(range(4)), np.arange(4), x, {})
    design = panel.design("internal/ridge", np.array([0, 1]))
    np.testing.assert_array_equal(design[3], np.full(64, 2.0))


def test_held_out_changes_cannot_affect_inner_choice():
    from channels import CONTROL

    rng = np.random.default_rng(98)
    groups = np.repeat(np.arange(4), 4)
    train = np.flatnonzero(groups != 3)
    y = {"open_items": rng.normal(size=(16, 5))}
    x = {
        k: rng.normal(size=(16, 5))
        for k in ("raw", "blind", "internal", "open", "greedy", "fixed", "replay")
    }
    x["open"][:12, 0] = np.nan
    x["open"][1:5, 1] = np.nan
    x["availability"] = np.isfinite(x["open"])
    panel = Panel(list(range(16)), groups, x, y)
    first = first_freeze()["cohorts"]["full"]

    def snapshot():
        folds = [train] + [train[groups[train] != g] for g in range(3)]
        designs = [panel.design(a, f)[f] for a in [*ARMS, CONTROL] for f in folds]
        fits = evaluate(panel, first, np.arange(16)[None, :])["open_items"]
        risks = [f.inner[-1, 0] for f in fits.values()]
        return designs, risks

    designs, risks = snapshot()
    assert panel.design("open/ridge", train).shape[1] == 5
    np.testing.assert_allclose(
        panel.design("open/ridge", train)[1, 0], np.nanmean(x["open"][train, 1])
    )
    for key, value in x.items():
        if key == "availability":
            value[12:] = ~value[12:]
        else:
            value[12:] = 1e6
    x["open"][12:, 2] = np.nan
    after, other = snapshot()
    for a, b in zip(designs, after, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(risks, other)

    def first_fold_risks():
        fits = evaluate(panel, first, np.arange(16)[None, :])["open_items"]
        return [f.inner[0, 0] for f in fits.values()]

    before = first_fold_risks()
    y["open_items"][0] = 1e8
    np.testing.assert_array_equal(first_fold_risks(), before)


def test_masked_archive_placeholders_are_inert(tmp_path):
    from channels import CONTROL, features, responses
    from grouped import operators
    from protocol import extractor

    rng = np.random.default_rng(123)
    first = first_freeze()["cohorts"]["full"]
    n = 12
    groups = np.repeat(np.arange(4), 3)
    ids = list(range(n))
    draws = permutations(ids, [ids], 7, 6)
    x = {key: rng.normal(size=(n, 5)) for key in ("raw", "blind")}
    y = {k: rng.normal(size=(n, 5)) for k in TARGETS if not k.startswith("open_")}
    rows = []
    for i in ids:
        row = {
            k: np.asarray(rng.random(shape), dtype=dtype)
            for k, (shape, dtype) in extractor.SCHEMA.items()
        }
        for k in ("observation", "greedy", "fixed", "replay"):
            row[k + "_valid"][i] = False
        row["relational_valid"] = np.asarray(i % 2 == 0)
        row["last_drift_valid"][1] = False
        rows.append(row)

    def run(sentinel):
        parts = []
        for row in rows:
            for key in ("observation", "greedy", "fixed", "replay"):
                row[key][~row[key + "_valid"]] = sentinel
            for pool in ("last", "mean"):
                if not row["relational_valid"]:
                    for suffix in ("_rank", "_gram"):
                        row[pool + suffix][:] = sentinel
                row[pool + "_drift"][
                    ~(row[pool + "_drift_valid"] & row["relational_valid"])
                ] = sentinel
            path = tmp_path / "masked.npz"
            np.savez(path, **row)
            with np.load(path) as archive:
                part = features(archive)
            altered = row | {
                "target_valid": ~row["target_valid"],
                "prefix_mode": "none",
                "schema_version": 1,
                "reasons": {},
                "repo_id": "hidden",
                "target": row["target"] + 1,
            }
            for k, v in features(altered).items():
                np.testing.assert_array_equal(v, part[k])
            parts.append(part)
        z = x | {k: np.stack([r[k] for r in parts]) for k in parts[0]}
        outcomes = y | responses(np.stack([r["target"] for r in rows]))
        panel = Panel(ids, groups, z, outcomes)
        fits = evaluate(panel, first, draws)
        summary = {k: summarize(f, np.unique(groups)) for k, f in fits.items()}
        predictions = {}
        for a in [*ARMS, CONTROL, *{arm for fit in fits.values() for arm in fit}]:
            h = operators(panel, a, np.arange(9), np.arange(9, 12))
            for k, target in outcomes.items():
                predictions[a, k] = (h @ target[:9]).tobytes()
        return summary, predictions

    assert run(0.0) == run(1e6) == run(-999.0)


def test_filtered_dev_and_reserved_support(monkeypatch):
    from types import SimpleNamespace

    import protocol
    from channels import CONTROL, OPEN, PRIMARY, SENSITIVITY
    from dev_2b_analyzer import report as develop_cohort
    from score_reserved_families import cohort
    from synthetic import metadata

    monkeypatch.setattr(protocol, "DRAWS", 7)
    ids = [0, 1, *range(30, 52)]
    dev, held = ids[:16], ids[16:]
    groups = np.repeat(np.arange(6), 4)
    rng = np.random.default_rng(34)
    rows = {
        i: {"parent_lineage_id": i, "parameters": i, "model_type": int(g)}
        for i, g in zip(ids, groups, strict=True)
    }
    meta = {i: metadata() for i in ids}
    meta[0]["legacy_verified"] = False
    meta[0]["target_valid"] = [False] * 32
    meta[1]["legacy_verified"] = True
    for i in [30, held[0]]:
        meta[i]["target_valid"][0] = False
        meta[i]["reasons"]["target"][0] = "roundtrip_utf8_mismatch"
    # No response exists for an ineligible row, even as a numeric placeholder.
    outcomes = {i: rng.random((32, 3)) for i in ids if i not in (30, held[0])}
    blocks = ("raw", "blind", "open", "internal", "greedy", "fixed", "replay")
    x = {k: rng.normal(size=(24, 5)) for k in blocks}
    x["open"][0] = np.nan
    x["availability"] = np.isfinite(x["open"])
    y = {k: rng.normal(size=(24, 8)) for k in TARGETS if k not in OPEN}
    panel = Panel(ids, groups, x, y, meta, outcomes)
    first = first_freeze()["cohorts"]["full"] | {
        "allowed_indices": dev,
        "representatives": dev,
        "strata": [dev[:5], dev[5:10], dev[10:]],
    }
    frozen = develop_cohort(panel, rows, first, 1)
    assert frozen["open_support"][PRIMARY]["N_eligible"] == 14
    assert frozen["open_support"][SENSITIVITY]["N_eligible"] == 15
    assert frozen["allowed_indices"] == dev
    result = cohort(SimpleNamespace(rows=rows), panel, first, frozen, held, 1)
    assert result["reserved_indices"] == held
    for mode in (PRIMARY, SENSITIVITY):
        assert result["open_support"][mode]["N_eligible"] == 7
        scores = result["targets" if mode == PRIMARY else mode]
        for name in OPEN:
            assert set(scores[name]) == {"col0", "wave2a", "wave2b", CONTROL}


def test_single_undefined_family_keeps_pooled_and_partial_coverage():
    result = report(
        np.array([[0.25], [0.25], [0.5]]),
        np.full((3, 1), 0.375),
        np.array([0.25]),
        np.array(["A", "A", "B"]),
        [0, 1, 2],
        np.array([[0, 1, 2], [2, 1, 0]]),
    )
    a, b = result["by_family"].values()
    assert a["r2"] is None and a["r2_reason"] == "zero_reference_sse"
    assert a["mae"] == b["mae"] == a["rmse"] == 0.125
    assert a["n_rows"] == 2 and a["cosine"] == 1.0
    assert result["pooled"]["r2"] == 0.25
    macro = result["macro_family"]
    assert macro["r2"] is macro["macro_r2"] is None
    assert macro["macro_r2_available"] is False
    assert macro["macro_r2_reason"] == "undefined_family_slice"
    assert (macro["defined_family_count"], macro["total_family_count"]) == (1, 2)
    assert macro["partial_defined_family_mean_r2"] == b["r2"] == 0.75


def test_undefined_representatives_leave_full_cohort_estimable():
    result = report(
        np.array([[0.25], [0.25], [0.5]]),
        np.full((3, 1), 0.375),
        np.array([0.25]),
        np.array(["A", "B", "B"]),
        [0, 1],
        np.array([[0, 1], [1, 0]]),
    )
    test = result["permutation"]
    assert test["r2"] is None and test["r2_reason"] == "zero_reference_sse"
    assert test["p_value"] is test["p"] is None
    assert test["p_value_reason"] == "undefined_statistic"
    assert test["mae"] == result["pooled"]["mae"] == 0.125
    assert result["pooled"]["r2"] == 0.25
    assert result["pooled"]["p_value"] == 1.0


def test_equal_predictions_count_every_tie():
    y = np.array([[1e8], [0.1], [1.0], [1.0], [1.0], [1.0]])
    ids = list(range(len(y)))
    result = report(
        y,
        np.full_like(y, 0.1),
        np.zeros(1),
        np.arange(len(y)),
        ids,
        permutations(ids, [ids], 12, 100),
    )
    assert result["permutation"]["p_value"] == 1.0
    assert result["permutation"]["exceed"] == 100


def test_empty_zero_norm_and_nonfinite_metrics():
    import pytest
    from grouped import pvalue
    from score_reserved_families import metrics

    y = np.ones((2, 1))
    empty = metrics(y[:0], y[:0], np.ones(1))
    assert empty["n_rows"] == 0 and empty["r2_reason"] == "empty_slice"
    assert empty["mae"] is empty["rmse"] is empty["cosine"] is None
    zero = metrics(y, np.zeros_like(y), np.zeros(1))
    assert zero["cosine"] is None and zero["cosine_reason"] == "zero_norm"
    assert zero["mae"] == 1.0 and zero["r2"] == 0.0
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            pvalue(np.array([0.5, bad]))
        with pytest.raises(ValueError):
            pvalue(np.array([None, bad]))
        for pos in range(3):
            args = [y, y, np.ones(1)]
            args[pos] = np.full_like(args[pos], bad)
            with pytest.raises(ValueError):
                metrics(*args)


def test_grouped_zero_family_and_constant_representatives():
    from channels import CONTROL

    ids = list(range(6))
    groups = np.repeat(["A", "B", "C"], 2)
    x = {
        k: np.ones((6, 1))
        for k in (
            "open",
            "internal",
            "greedy",
            "fixed",
            "replay",
            "raw",
            "blind",
            "availability",
        )
    }
    y = np.array([[0.25], [0.25], [0.0], [0.0], [0.5], [0.5]])
    panel = Panel(
        ids, groups, x, {"open_items": y, "open_domain": np.full_like(y, 0.1)}
    )
    first = first_freeze()["cohorts"]["full"]
    fits = evaluate(panel, first, permutations(ids, [ids], 123, 4))
    fit = summarize(fits["open_items"], np.unique(groups))["ladder"][CONTROL]
    assert fit["by_family"]["A"] is None
    assert fit["by_family_metrics"]["A"]["r2_reason"] == "zero_reference_sse"
    assert fit["macro_family_r2"] is None and fit["defined_family_count"] == 2
    assert np.isfinite(fit["pooled_grouped_r2"])
    constant = summarize(fits["open_domain"], np.unique(groups))
    assert constant["winner"] is None
    assert constant["permutations"]["nested"]["p_value"] is None


def test_tolerance_counts_near_ties():
    from grouped import pvalue

    test = pvalue(np.array([0.5, 0.5 - 5e-16, 0.5 - 2e-15]))
    assert test["exceed"] == 1
    assert test["p_value"] == 2 / 3
