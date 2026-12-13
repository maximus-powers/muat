"""Prompt hygiene, lineage splits and statistics (standard library only)."""

from __future__ import annotations

import random

from llm_weight_decoding import splits, stats


def test_assert_disjoint_catches_normalized_overlap() -> None:
    try:
        splits.assert_disjoint({"fit": ["Hello   World!"], "test": ["hello world"]})
    except ValueError as exc:
        assert "normalized" in str(exc)
    else:
        raise AssertionError("normalized overlap not detected")


def test_assert_disjoint_accepts_clean_sets() -> None:
    sizes = splits.assert_disjoint({"a": ["one", "two"], "b": ["three"], "c": ["four"]})
    assert sizes == {"a": 2, "b": 1, "c": 1}


def test_lineage_splits_keep_groups_whole() -> None:
    repos = [
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "Qwen/Qwen2.5-Math-1.5B-Instruct",
        *[f"ns{i}/m{j}" for i in range(8) for j in range(2)],
    ]
    out = splits.assign_lineage_splits(repos, anchor=repos[0], seed=3)
    assert repos[0] not in out
    assert out["Qwen/Qwen2.5-Coder-1.5B-Instruct"] == "train"
    assert out["Qwen/Qwen2.5-Math-1.5B-Instruct"] == "train"
    for i in range(8):
        assert out[f"ns{i}/m0"] == out[f"ns{i}/m1"]
    assert {"train", "val", "test"} <= set(out.values())


def test_largest_remainder_allocation() -> None:
    counts = splits.allocate_largest_remainder({"a": 1, "b": 1, "c": 1}, 10)
    vals = list(counts.values())
    assert sum(vals) == 10 and max(vals) - min(vals) <= 1


def test_stratified_sample_draws_every_domain() -> None:
    pools = {"code": list(range(100)), "math": list(range(100, 200)),
             "chat": list(range(200, 300))}
    got = splits.stratified_sample(pools, {"code": 2, "math": 1, "chat": 1}, 40, seed=1)
    by_dom = {d: sum(1 for dd, _ in got if dd == d) for d in pools}
    assert by_dom == {"code": 20, "math": 10, "chat": 10}
    assert all(x in pools[d] for d, x in got)


def test_dedup_against_exposed_by_id_and_digest() -> None:
    items = [
        {"item_id": "gsm8k:1", "prompt": "A"},
        {"item_id": "gsm8k:2", "prompt": "B "},
        {"item_id": "gsm8k:3", "prompt": "C"},
    ]
    kept, removed = splits.dedup_against_exposed(
        items, {"gsm8k:1"}, {splits.prompt_digest("b")})
    assert [k["item_id"] for k in kept] == ["gsm8k:3"] and removed == 2


def test_regression_metrics() -> None:
    y = [1.0, 2.0, 3.0, 4.0]
    assert stats.r2(y, y) == 1.0 and stats.mae(y, [2, 3, 4, 5]) == 1.0
    assert abs(stats.spearman(y, [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(stats.spearman(y, [4, 3, 2, 1]) + 1.0) < 1e-12


def test_iut_passes_only_when_all_comparators_lose() -> None:
    rng = random.Random(0)
    ids = [f"b{i % 4}:{i}" for i in range(200)]
    clusters = {i: i for i in ids}
    cand = {i: 1.0 if rng.random() < 0.8 else 0.0 for i in ids}
    weak = {i: 1.0 if rng.random() < 0.3 else 0.0 for i in ids}
    rep = stats.paired_bootstrap_iut(cand, {"weak": weak}, clusters, n_boot=2000)
    assert rep["passed"] and rep["p_iut"] < 0.01
    both = {"weak": weak, "same": dict(cand)}
    rep2 = stats.paired_bootstrap_iut(cand, both, clusters, n_boot=2000)
    assert not rep2["passed"]


def test_iut_rejects_unpaired_items() -> None:
    try:
        stats.paired_bootstrap_iut(
            {"a": 1.0, "b": 0.0}, {"c": {"a": 0.0}}, {"a": "a", "b": "b"}
        )
    except ValueError as exc:
        assert "not paired" in str(exc)
    else:
        raise AssertionError("unpaired comparator accepted")


def test_permutation_test_detects_strong_diagonal() -> None:
    n = 10
    m = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    groups = [f"g{i // 2}" for i in range(n)]
    rep = stats.diagonal_permutation_test(m, groups, n_perm=2000)
    assert rep["p_row"] < 0.01 and rep["p_col"] < 0.01


def test_permutations_are_cross_group_and_enough() -> None:
    groups = ["a", "a", "b", "b", "c", "c"]
    rng = random.Random(0)
    for _ in range(50):
        pi = stats.cross_group_permutation(groups, rng)
        assert sorted(pi) == list(range(6))
        assert all(groups[pi[i]] != groups[i] for i in range(6))
    try:
        stats.diagonal_permutation_test([[1.0]], ["a"], n_perm=100)
    except ValueError:
        pass
    else:
        raise AssertionError("fewer than 2000 permutations accepted")
