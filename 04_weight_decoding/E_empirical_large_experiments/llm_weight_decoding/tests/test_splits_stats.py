"""Prompt hygiene, lineage splits and statistics (standard library only)."""

from __future__ import annotations

import json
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
        *[f"big/m{j}" for j in range(4)],
        *[f"ns{i}/m" for i in range(22)],
    ]
    out = splits.assign_lineage_splits(repos, anchor=repos[0], seed=3)
    assert repos[0] not in out
    assert out["Qwen/Qwen2.5-Coder-1.5B-Instruct"] == "train"
    assert out["Qwen/Qwen2.5-Math-1.5B-Instruct"] == "train"
    assert {out[f"big/m{j}"] for j in range(4)} == {"train"}
    counts = splits.split_group_counts(out)
    assert counts == {"train": 12, "val": 7, "test": 6}


def test_committed_census_split_has_enough_groups() -> None:
    from llm_weight_decoding.census import ANCHOR_REPO
    from llm_weight_decoding.tests.test_census import CENSUS_PATH

    doc = json.loads(CENSUS_PATH.read_text())
    pool = [r["repo_id"] for r in doc["admitted"]
            if r["interface_format"] == "chat_instruct_compatible"]
    out = splits.assign_lineage_splits(pool, anchor=ANCHOR_REPO, seed=0)
    counts = splits.split_group_counts(out)
    assert counts["val"] >= 7 and counts["test"] >= 6 and counts["train"] >= 10
    val_groups = [splits.lineage_group(r) for r, s in out.items() if s == "val"]
    assert len(val_groups) == len(set(val_groups))  # one checkpoint per group
    assert all(out[r] == "train" for r in pool if r.startswith("lugman/"))


def test_group_floors_fail_closed() -> None:
    splits.require_group_floors({"train": 10, "val": 6, "test": 5})
    for bad in ({"train": 10, "val": 5, "test": 5}, {"train": 10, "val": 6, "test": 4}):
        try:
            splits.require_group_floors(bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")
    out = {"a/x": "val", "b/x": "val", "c/x": "test"}
    assert splits.split_group_counts(out, keep=["a/x", "c/x"]) == {
        "train": 0, "val": 1, "test": 1}


def test_too_few_singleton_groups_raise() -> None:
    repos = ["Qwen/Qwen2.5-1.5B-Instruct", *[f"ns{i}/m" for i in range(12)]]
    try:
        splits.assign_lineage_splits(repos, anchor=repos[0])
    except ValueError:
        pass
    else:
        raise AssertionError("13 groups cannot hold 7 val + 6 test + 10 train")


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


def test_stem_digest_ignores_wrappers() -> None:
    raw = "Janet has 3 apples; she eats one. How many remain?"
    wrapped = f"Solve this math problem and end with #### <number>.\n\n{raw}\nAnswer:"
    assert splits.stem_digest(raw) == splits.stem_digest(f"  {raw.upper()}!! ")
    assert splits.stem_digest(raw) != splits.stem_digest(wrapped)
    items = [{"item_id": "other:9", "prompt": wrapped, "stem": raw}]
    kept, removed = splits.dedup_against_exposed(items, set(),
                                                 {splits.stem_digest(raw)})
    assert kept == [] and removed == 1


def test_clean_pool_blocks_mbpp_and_arc_wrapped_stems() -> None:
    from llm_weight_decoding.panel_data import _choice_prompt, mbpp_item

    stem = "Return the absolute value of x."
    mbpp_eval = mbpp_item({
        "task_id": 1, "prompt": stem,
        "test_list": ["assert f(-1) == 1", "assert f(2) == 2", "assert f(0) == 0"],
    })
    arc_stem = "Which planet is closest to the Sun?"
    arc_eval = {"item_id": "arc_challenge:1",
                "prompt": _choice_prompt(arc_stem, ["Mercury", "Venus"]),
                "stem": arc_stem}
    blocked_p = {splits.prompt_digest(mbpp_eval["prompt"]),
                 splits.prompt_digest(arc_eval["prompt"])}
    blocked_s = {splits.stem_digest(splits.item_stem(mbpp_eval)),
                 splits.stem_digest(splits.item_stem(arc_eval))}
    train_rows = [
        {"prompt": stem, "stem": stem, "response": "def f(x): return abs(x)"},
        {"prompt": _choice_prompt(arc_stem, ["Venus", "Mercury"]),
         "stem": arc_stem, "response": "The answer is (B)."},
        {"prompt": "Fresh prompt.", "stem": "Fresh prompt.", "response": "ok"},
    ]
    kept = splits.clean_pool(train_rows, blocked_p, blocked_s)
    assert [r["prompt"] for r in kept] == ["Fresh prompt."]
    try:
        splits.assert_stem_disjoint({"fit": [train_rows[0]], "test": [mbpp_eval]})
    except ValueError:
        pass
    else:
        raise AssertionError("wrapped MBPP stem overlap accepted")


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
    rep = stats.paired_discordance_iut(cand, {"weak": weak}, clusters, n_boot=2000)
    assert rep["passed"] and rep["p_iut"] < 0.01
    lo, hi = rep["per_comparator"]["weak"]["ci99"]
    assert lo <= rep["per_comparator"]["weak"]["mean_diff"] <= hi
    both = {"weak": weak, "same": dict(cand)}
    rep2 = stats.paired_discordance_iut(cand, both, clusters, n_boot=2000)
    assert not rep2["passed"] and rep2["per_comparator"]["same"]["p_value"] == 1.0


def test_iut_rejects_unpaired_and_non_binary_items() -> None:
    for cand, comp in (({"a": 1.0, "b": 0.0}, {"a": 0.0}),
                       ({"a": 0.5, "b": 0.0}, {"a": 0.0, "b": 0.0})):
        try:
            stats.paired_discordance_iut(cand, {"c": comp}, {"a": "a", "b": "b"})
        except ValueError:
            pass
        else:
            raise AssertionError("bad IUT input accepted")


def test_exact_discordance_witness_five_wins_635_ties() -> None:
    cand = [1.0] * 5 + [0.0] * 300 + [1.0] * 335
    comp = [0.0] * 5 + [0.0] * 300 + [1.0] * 335
    rep = stats.exact_paired_discordance_pvalue(cand, comp)
    assert (rep["wins"], rep["losses"], rep["ties"]) == (5, 0, 635)
    assert rep["p_one_sided"] == 0.03125  # 0.5 ** 5 > 0.01: not significant
    ids = [f"x:{i}" for i in range(640)]
    clusters = {i: i for i in ids}
    iut = stats.paired_discordance_iut(dict(zip(ids, cand, strict=True)),
                                       {"c": dict(zip(ids, comp, strict=True))},
                                       clusters, n_boot=2000)
    assert iut["p_iut"] == 0.03125 and not iut["passed"]
    assert stats.exact_paired_discordance_pvalue([1, 0], [1, 0])["p_one_sided"] == 1.0
    seven = stats.exact_paired_discordance_pvalue([1] * 8 + [0], [0] * 8 + [1])
    assert abs(seven["p_one_sided"] - 10 / 512) < 1e-15  # P(X >= 8 | n = 9)


def test_group_permutation_witness_singleton_plus_five_identical() -> None:
    types = ["x"] + ["y"] * 5
    m = [[1.0 if a == b else 0.0 for b in types] for a in types]
    rep = stats.group_permutation_test(m, [f"g{i}" for i in range(6)])
    assert rep["method"] == "exact" and rep["n_permutations"] == 720
    assert abs(rep["p_value"] - 120 / 720) < 1e-12  # exact 1/6, not ~1/2001
    assert rep["descriptive_derangement_contrast"] > 0


def test_group_permutation_exact_and_monte_carlo_detect_diagonal() -> None:
    for g, method in ((7, "exact"), (10, "monte_carlo")):
        m = [[1.0 if i == j else 0.0 for j in range(g)] for i in range(g)]
        rep = stats.group_permutation_test(m, [f"g{i}" for i in range(g)])
        assert rep["method"] == method and rep["p_value"] < 0.01
        assert rep["group_contrast"] > 0
    m4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    assert stats.group_permutation_test(m4, list("abcd"))["p_value"] == 1 / 24


def test_group_matrix_weights_groups_equally() -> None:
    m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    labels, mg = stats.group_matrix(m, ["a", "a", "b"])
    assert labels == ["a", "b"]
    assert mg == [[3.0, 4.5], [7.5, 9.0]]
    rep = stats.group_permutation_test(m, ["a", "a", "b"])
    assert rep["n_groups"] == 2 and rep["n_permutations"] == 2
