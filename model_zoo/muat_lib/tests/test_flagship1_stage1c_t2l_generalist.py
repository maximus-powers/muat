"""Unit tests for Flagship 1 Stage-1C (T2L medium swap + static generalist)."""
from __future__ import annotations

import copy
import itertools
import json
import math
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch

from model_zoo.muat_lib import flagship1_stage1c_t2l_generalist as s1c
from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
    ARM_A_GTE_TEXT,
    ARM_B_MUAT_ACTIVE_PROBE,
    ARM_C_PASSIVE_PARENT,
    ARM_N1_TASK_SHUFFLED,
    ARM_N2_CONSTANT_MEAN_CODE,
    BLIND_STATE_KIND,
    GENERATION_TOKEN_CAPS,
    LOSS_EFFECTIVE_BA_MSE_FIT_COV,
    LOSS_EFFECTIVE_BA_MSE_IDENTITY,
    LOSS_RAW_ZSCORE_FACTOR_L1,
    PINNED_TASK_EMB_DIM,
    PRIMARY_TRAINED_ARMS,
    STRATUM_1A,
    STRATUM_1A_SUPP,
    STRATUM_1B,
    AdapterCodeBottleneck,
    BehavioralKernelRidgeDecoder,
    FrozenTrainOnlyProjection,
    GenerationRecord,
    LowRankDelta,
    ProbePanel,
    ScoredItem,
    SealedDownstreamBenchmarkVault,
    SourceFamily,
    T2LHyperModulator,
    TaskRecord,
    TinyCausalTransformer,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _local_executor(
    candidate_code: str,
    test_harness_code: str = "",
    *,
    stdin_text: str | None = None,
    expected_stdout: str | None = None,
    timeout_sec: float = 1.5,
) -> dict[str, Any]:
    """Minimal subprocess executor mirroring the sandbox contract."""
    script = f"{candidate_code}\n\n{test_harness_code}\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                input=stdin_text if stdin_text is not None else "",
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmp,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "timed_out": True}
    if proc.returncode != 0:
        return {"passed": False, "timed_out": False}
    if expected_stdout is not None:
        got = "\n".join(x.rstrip() for x in proc.stdout.strip().splitlines())
        exp = "\n".join(x.rstrip() for x in expected_stdout.strip().splitlines())
        return {"passed": got == exp, "timed_out": False}
    return {"passed": True, "timed_out": False}


def _rand_delta(d_out: int, d_in: int, r: int, seed: int, scale: float = 1.0):
    gen = torch.Generator().manual_seed(seed)
    return LowRankDelta(
        b=torch.randn(d_out, r, generator=gen, dtype=torch.float64),
        a=torch.randn(r, d_in, generator=gen, dtype=torch.float64),
        scale=scale,
    )


def _spd(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(d, d, generator=gen, dtype=torch.float64)
    return g @ g.T / d + 0.1 * torch.eye(d, dtype=torch.float64)


def _aligned_gate_inputs(n: int = 10) -> dict[str, Any]:
    m = [[0.9 if i == j else 0.1 for j in range(n)] for i in range(n)]
    o = [[1.0 if i == j else 0.2 for j in range(n)] for i in range(n)]
    return {
        "m": m,
        "o": o,
        "pi": s1c.deterministic_derangement(n, 3),
        "err": [0.4] * n,
        "tm": [0.8] * n,
    }


# ---------------------------------------------------------------------------
# Locked constants, recipes, labels and access gates
# ---------------------------------------------------------------------------


def test_pinned_constants_recipes_and_caps() -> None:
    assert PINNED_TASK_EMB_DIM == 1024
    assert s1c.QWEN_SAME_RECIPE.parent_repo_id == "Qwen/Qwen2.5-1.5B-Instruct"
    lol = s1c.MISTRAL_LOL_ADAPTED_RECIPE
    assert (lol.rank, lol.alpha, lol.target_modules) == (
        16,
        32.0,
        ("q_proj", "k_proj", "v_proj"),
    )
    assert lol.label == "adapted_public_lol_trial"
    for ext in s1c.EXTERNAL_CHALLENGER_REPO_IDS:
        assert ext != s1c.QWEN_SAME_RECIPE.parent_repo_id
    assert GENERATION_TOKEN_CAPS["LiveCodeBench"] == 512
    assert GENERATION_TOKEN_CAPS["IFEval"] == 384
    assert GENERATION_TOKEN_CAPS["BBH"] == 192
    assert set(s1c.SUBBENCHMARK_PILLAR) == set(GENERATION_TOKEN_CAPS)


def test_stratum_1b_is_never_labeled_zero_shot() -> None:
    rec = s1c.build_stratum_record(STRATUM_1B, {"encoder": "blackbox"})
    assert rec["access_regime"] == "adapter_in_hand_reconstruction_compression"
    with pytest.raises(ValueError, match="zero-shot"):
        s1c.build_stratum_record(STRATUM_1B, {"claim": "Zero-shot generalization"})
    with pytest.raises(ValueError, match="mismatch"):
        s1c.build_stratum_record(STRATUM_1A, {"access_regime": "other"})


def test_compose_stratum_condition_text_1a_vs_1a_supp() -> None:
    assert s1c.compose_stratum_condition_text("desc", STRATUM_1A) == "desc"
    with pytest.raises(ValueError):
        s1c.compose_stratum_condition_text("d", STRATUM_1A, support_prompts=["x"])
    sup = [f"support prompt {i}" for i in range(8)]
    txt = s1c.compose_stratum_condition_text(
        "desc", STRATUM_1A_SUPP, support_prompts=sup
    )
    assert txt.startswith("desc") and all(sp in txt for sp in sup)
    with pytest.raises(ValueError, match="exactly 8"):
        s1c.compose_stratum_condition_text(
            "d", STRATUM_1A_SUPP, support_prompts=sup[:7]
        )
    banned = [s1c.fingerprint_text(sup[3]).norm_sha256]
    with pytest.raises(ValueError, match="test prompt"):
        s1c.compose_stratum_condition_text(
            "d", STRATUM_1A_SUPP, support_prompts=sup, test_prompt_fingerprints=banned
        )


def test_no_automatic_full_eval_and_gpu_over_2b_gate() -> None:
    s1c.assert_no_automatic_full_eval({"steps": 10})
    with pytest.raises(ValueError, match="full_eval"):
        s1c.assert_no_automatic_full_eval({"full_eval": True})
    ok = s1c.assert_gpu_model_authorized(
        "Qwen/Qwen2.5-1.5B-Instruct", 1_543_714_304, confirm_over_2b=False
    )
    assert ok["over_2b"] is False
    with pytest.raises(PermissionError):
        s1c.assert_gpu_model_authorized(
            s1c.MISTRAL_LOL_PARENT_REPO_ID, 7_241_732_096, confirm_over_2b=False
        )
    big = s1c.assert_gpu_model_authorized(
        s1c.MISTRAL_LOL_PARENT_REPO_ID, 7_241_732_096, confirm_over_2b=True
    )
    assert big["over_2b"] is True


def test_lol_qkv_preserved_and_silent_k_proj_drop_detected() -> None:
    keys = [
        f"base_model.model.model.layers.{i}.self_attn.{m}_proj.lora_{f}.weight"
        for i in range(2)
        for m in "qkv"
        for f in "AB"
    ]
    assert s1c.verify_lol_qkv_modules_preserved(keys, n_layers=2)["n_factors"] == 12
    dropped = [k for k in keys if "layers.1.self_attn.k_proj" not in k]
    with pytest.raises(ValueError, match="SILENT_K_PROJ_DROP"):
        s1c.verify_lol_qkv_modules_preserved(dropped, n_layers=2)
    s1c.verify_arm_module_sets_identical({"A": ["q", "v"], "B": ["v", "q"]})
    with pytest.raises(ValueError):
        s1c.verify_arm_module_sets_identical({"A": ["q", "v"], "B": ["q"]})


# ---------------------------------------------------------------------------
# Split hygiene and deduplication
# ---------------------------------------------------------------------------


def _bank() -> list[TaskRecord]:
    return [
        TaskRecord("t1", "g1", ("classify sentiment of movie reviews", "judge tone")),
        TaskRecord("t2", "g2", ("translate english to german sentences",)),
        TaskRecord("t3", "g3", ("answer commonsense pronoun questions",)),
        TaskRecord("t4", "wino", ("winograd style schema resolution of pronouns",)),
        TaskRecord("t5", "g5", ("summarize news articles briefly",)),
        TaskRecord("t6", "g2", ("translate english to french sentences",)),
    ]


def test_eval_buckets_derivative_closure_and_family_overlap() -> None:
    b = s1c.assign_exp1_eval_buckets(
        _bank(),
        task_disjoint_val_ids=["t6"],
        heldout_source_groups=["g3"],
        derivative_links={"g3": ["wino"]},
        sealed_downstream_benchmarks=["GSM8K"],
    )
    assert set(b.source_group_disjoint_heldout) == {"t3", "t4"}
    assert set(b.heldout_source_groups) == {"g3", "wino"}
    assert set(b.train_task_ids) == {"t1", "t2", "t5"}
    assert b.task_disjoint_val == ("t6",)
    assert b.task_disjoint_val_family_overlaps == ("g2",)
    assert b.seen_tasks_unseen_descriptions == (("t1", 1),)
    assert b.sealed_downstream_benchmarks == ("GSM8K",)


def test_eval_buckets_content_overlap_fails_closed() -> None:
    shared = "one two three four five six seven eight nine ten eleven twelve thirteen"
    bank = [
        TaskRecord("t1", "g1", ("first task description",), (shared,)),
        TaskRecord("t2", "g2", ("second task description",), (shared + " extra",)),
        TaskRecord("t3", "g3", ("third task description",)),
    ]
    with pytest.raises(ValueError, match="Content overlap"):
        s1c.assign_exp1_eval_buckets(
            bank,
            task_disjoint_val_ids=[],
            heldout_source_groups=["g2"],
            derivative_links={},
            sealed_downstream_benchmarks=[],
        )


def test_dedup_d_test_1c_hash_ngram_and_intra_panel() -> None:
    long_txt = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"
    code_txt = "def solve(): return sorted(values)[::-1] if values else none at all"
    idx = {
        "stage1b_one_way": s1c.build_one_way_digest_index(["Exact Stage1B Item"]),
        "p_probe": s1c.build_one_way_digest_index([long_txt + " xi omicron"]),
        "d_fit": s1c.build_one_way_digest_index([code_txt]),
        "d_val": s1c.build_one_way_digest_index([]),
    }
    cands = [
        {"item_id": "a", "sub_benchmark": "GSM8K", "text": "Exact Stage1B Item"},
        {"item_id": "b", "sub_benchmark": "GSM8K", "text": "exact   stage1b ITEM!"},
        {"item_id": "c", "sub_benchmark": "ARC", "text": "pre " + long_txt},
        {"item_id": "d", "sub_benchmark": "MBPP", "text": code_txt[:60] + " zz"},
        {"item_id": "e", "sub_benchmark": "BBH", "text": "fresh clean item one"},
        {"item_id": "f", "sub_benchmark": "BBH", "text": "Fresh clean item ONE"},
        {"item_id": "g", "sub_benchmark": "IFEval", "text": "another fresh item"},
    ]
    res = s1c.deduplicate_d_test_1c(cands, idx)
    assert res["kept_item_ids"] == ["e", "g"]
    reasons = {d["item_id"]: d["reasons"] for d in res["dropped"]}
    assert "raw_sha256:stage1b_one_way" in reasons["a"]
    assert "norm_sha256:stage1b_one_way" in reasons["b"]
    assert "ngram13:p_probe" in reasons["c"]
    assert "ngram8_coding:d_fit" in reasons["d"]
    assert reasons["f"][0].startswith("intra_panel_duplicate_of:e")
    with pytest.raises(ValueError, match="Missing mandatory"):
        s1c.deduplicate_d_test_1c(cands, {"p_probe": idx["p_probe"]})


def test_pinned_stage1b_exclusion_index_rejects_wrong_bytes() -> None:
    raw = json.dumps(s1c.build_one_way_digest_index(["x"])).encode()
    with pytest.raises(ValueError, match="pinned"):
        s1c.verify_pinned_stage1b_exclusion_index(raw)
    assert s1c.STAGE1B_ONE_WAY_EXCLUSION_INDEX_SHA256.startswith("e6a1cb9f")


def test_safe_unpickle_admits_primitives_only() -> None:
    assert s1c.safe_unpickle_primitive(pickle.dumps('[{"input": "1"}]')) == (
        '[{"input": "1"}]'
    )
    with pytest.raises(pickle.UnpicklingError):
        s1c.safe_unpickle_primitive(pickle.dumps(Path("/tmp")))


# ---------------------------------------------------------------------------
# Permutation statistics and the anti-collapse gate
# ---------------------------------------------------------------------------


def test_deterministic_derangement_has_no_fixed_points() -> None:
    for n in range(2, 40):
        pi = s1c.deterministic_derangement(n, seed=n)
        assert sorted(pi) == list(range(n))
        assert all(pi[i] != i for i in range(n))
    assert s1c.deterministic_derangement(9, 1) == s1c.deterministic_derangement(9, 1)
    with pytest.raises(ValueError):
        s1c.deterministic_derangement(1, 0)


def test_exact_permutation_pvalue_matches_bruteforce() -> None:
    diffs = [0.3, -0.1, 0.25, 0.05, -0.2, 0.4, 0.15]
    obs = sum(diffs)
    hits = sum(
        1
        for signs in itertools.product((1, -1), repeat=len(diffs))
        if sum(s * d for s, d in zip(signs, diffs, strict=True)) >= obs - 1e-12
    )
    res = s1c.exact_paired_permutation_pvalue(diffs)
    assert res["method"] == "exact_sign_flip"
    assert res["p_one_sided"] == pytest.approx(hits / 2 ** len(diffs))
    pos = s1c.exact_paired_permutation_pvalue([0.1 * (i + 1) for i in range(10)])
    assert pos["p_one_sided"] == pytest.approx(1 / 1024)
    mc = s1c.exact_paired_permutation_pvalue(
        [0.1] * 25, max_exact_n=20, n_monte_carlo=2000, seed=1
    )
    assert mc["method"] == "monte_carlo_sign_flip" and mc["p_one_sided"] < 0.01


def test_anti_collapse_gate_passes_aligned_and_unlocks() -> None:
    g = _aligned_gate_inputs()
    res = s1c.evaluate_anti_collapse_alignment_gate(
        g["m"],
        g["o"],
        action_errors=g["err"],
        train_mean_action_errors=g["tm"],
        functional_recovery={"kl_recovery": 0.3, "accuracy_recovery": 0.2},
        derangement=g["pi"],
    )
    assert res["passed"] and res["benchmark_scoring_unlocked"]
    assert res["own_vs_deranged_target"]["p_one_sided"] < 0.01
    assert res["own_vs_shuffled_condition"]["p_one_sided"] < 0.01


def test_anti_collapse_gate_detects_constant_collapse() -> None:
    n = 10
    col = [0.001 * j for j in range(n)]
    m = [list(col) for _ in range(n)]
    o = [[1.0] * n for _ in range(n)]
    res = s1c.evaluate_anti_collapse_alignment_gate(
        m,
        o,
        action_errors=[0.99] * n,
        train_mean_action_errors=[0.98] * n,
        functional_recovery={"kl_recovery": 0.0, "accuracy_recovery": 0.0},
        derangement=s1c.deterministic_derangement(n, 5),
    )
    assert res["collapse_flag"] is True
    assert not res["checks"]["own_vs_shuffled_condition"]
    assert not res["benchmark_scoring_unlocked"]


def test_anti_collapse_gate_fails_closed_on_missing_or_weak_evidence() -> None:
    g = _aligned_gate_inputs()
    no_func = s1c.evaluate_anti_collapse_alignment_gate(
        g["m"], g["o"], action_errors=g["err"], train_mean_action_errors=g["tm"],
        functional_recovery=None, derangement=g["pi"],
    )
    assert no_func["functional_recovery_status"] == "NOT_EVALUATED"
    assert not no_func["passed"]
    worse = s1c.evaluate_anti_collapse_alignment_gate(
        g["m"], g["o"], action_errors=[0.9] * 10, train_mean_action_errors=[0.8] * 10,
        functional_recovery={"kl_recovery": 0.5, "accuracy_recovery": 0.1},
        derangement=g["pi"],
    )
    assert not worse["checks"]["action_error_below_train_mean"]
    with pytest.raises(ValueError, match="fixed points"):
        s1c.evaluate_anti_collapse_alignment_gate(
            g["m"], g["o"], action_errors=g["err"], train_mean_action_errors=g["tm"],
            functional_recovery=None, derangement=list(range(10)),
        )


# ---------------------------------------------------------------------------
# Hierarchical bootstrap IUT and power
# ---------------------------------------------------------------------------


def _panel(delta_spec: dict[str, float], n_per: int = 12) -> list[ScoredItem]:
    items = []
    for p in s1c.PILLARS:
        for k in range(n_per):
            base = 0.4 + 0.02 * (k % 5)
            scores = {"cand": min(1.0, base + 0.35)}
            for arm, d in delta_spec.items():
                scores[arm] = min(1.0, max(0.0, base + 0.35 - d + 0.01 * (k % 3)))
            items.append(ScoredItem(f"{p}-{k}", p, f"{p}-c{k // 3}", scores))
    return items


def test_iut_rejects_only_when_all_comparators_beaten() -> None:
    items = _panel({"origin": 0.3, "spec_code": 0.25})
    res = s1c.hierarchical_paired_bootstrap_iut(items, "cand", ["origin", "spec_code"])
    assert res["n_boot"] == 4000 and res["confirmatory"]
    assert res["iut_rejects_all_nulls"]
    assert res["iut_max_p"] < 0.01 and res["iut_min_lcb"] > 0
    assert res["composite_claim_status"] == "CONFIRMED"
    tie = _panel({"origin": 0.3, "spec_math": 0.0})
    res2 = s1c.hierarchical_paired_bootstrap_iut(tie, "cand", ["origin", "spec_math"])
    assert not res2["iut_rejects_all_nulls"]
    assert res2["per_comparator"]["spec_math"]["p_one_sided"] >= 0.01


def test_iut_claim_threshold_needs_lower_bound_and_draws() -> None:
    items = _panel({"origin": 0.2})
    for it in items:
        it.scores["cand"] = 0.31
        it.scores["origin"] = 0.11
    res = s1c.hierarchical_paired_bootstrap_iut(
        items, "cand", ["origin"], claim_threshold=0.30
    )
    assert res["candidate_composite_observed"] > 0.30
    assert res["composite_claim_status"] == "CONFIRMED"
    hi = s1c.hierarchical_paired_bootstrap_iut(
        items, "cand", ["origin"], claim_threshold=0.311
    )
    assert hi["composite_claim_status"] == "NOT_CONFIRMED"
    with pytest.raises(ValueError, match="4000"):
        s1c.hierarchical_paired_bootstrap_iut(items, "cand", ["origin"], n_boot=500)
    smoke = s1c.hierarchical_paired_bootstrap_iut(
        items, "cand", ["origin"], n_boot=200, allow_smoke_draws=True
    )
    assert smoke["confirmatory"] is False


def test_power_mde_and_discordance() -> None:
    sd = s1c.paired_binary_sd_from_discordance(0.2, 0.1)
    assert sd == pytest.approx(math.sqrt(0.3 - 0.01))
    p = s1c.compute_cluster_aware_power_and_mde(
        n_items=400, mean_cluster_size=4, icc=0.1, sd_paired_diff=sd
    )
    assert p["design_effect"] == pytest.approx(1.3)
    no_cl = s1c.compute_cluster_aware_power_and_mde(
        n_items=400, mean_cluster_size=1, icc=0.1, sd_paired_diff=sd
    )
    assert p["mde"] > no_cl["mde"] > 0


def test_render_iut_markdown_table_is_json_bound() -> None:
    res = s1c.hierarchical_paired_bootstrap_iut(
        _panel({"origin": 0.3}), "cand", ["origin"]
    )
    table, audit = s1c.render_iut_markdown_table(res)
    assert audit["rows_verified"] == 1 and "file:///" not in table


# ---------------------------------------------------------------------------
# 8-pack x 8-state design and locked folds
# ---------------------------------------------------------------------------


def test_eight_pack_design_states_and_weights() -> None:
    design = s1c.build_eight_pack_design(s1c.make_synthetic_source_families())
    assert design.fully_powered and design.n_families_effective == 32
    assert len(design.states) == 64
    for s in design.states:
        assert math.isclose(sum(s.weights), 1.0)
        assert s.is_blind_reference == (s.kind == BLIND_STATE_KIND)
    skews = {s.pack: s.weights for s in design.states if s.kind == "skewed_4skill"}
    assert skews[0] == (0.45, 0.35, 0.10, 0.10)
    assert skews[1] == (0.10, 0.45, 0.35, 0.10)
    groups = [f.source_group_id for pack in design.packs for f in pack]
    assert len(set(groups)) == 32


def test_eight_pack_design_fails_honestly_without_duplication() -> None:
    fams = [
        f for f in s1c.make_synthetic_source_families()
        if not (f.pillar == "coding" and f.family_id.endswith(("6", "7")))
    ]
    design = s1c.build_eight_pack_design(fams)
    assert not design.fully_powered
    assert design.n_packs_effective == 6 and design.n_families_effective == 24
    assert "effective 6 packs" in design.shortfall_reason
    dup = [*fams, SourceFamily("dup", "coding", fams[0].source_group_id)]
    with pytest.raises(ValueError, match="disjoint"):
        s1c.build_eight_pack_design(dup)


def test_locked_eight_fold_protocol_counts_and_blind_quarantine() -> None:
    design = s1c.build_eight_pack_design(s1c.make_synthetic_source_families())
    folds = s1c.build_locked_eight_fold_protocol(design)
    assert len(folds) == 8
    blinds = {s.state_id for s in design.states if s.is_blind_reference}
    assert len(blinds) == 8
    tests = set()
    for f in folds:
        assert len(f.train_state_ids) == 42
        assert len(f.dev_state_ids) == 7 and len(f.test_state_ids) == 7
        assert f.dev_pack != f.test_pack and f.test_pack not in f.train_packs
        assert not (set(f.train_state_ids) | set(f.dev_state_ids)) & blinds
        assert f.blind_test_state_id == f"p{f.test_pack}:{BLIND_STATE_KIND}"
        tests.add(f.test_pack)
    assert tests == set(range(8))


def test_verify_fold_isolation_rejects_every_leak() -> None:
    design = s1c.build_eight_pack_design(s1c.make_synthetic_source_families())
    f = s1c.build_locked_eight_fold_protocol(design)[2]
    ok = dict(
        basis_state_ids=f.train_state_ids,
        decoder_state_ids=f.train_state_ids,
        standardizer_state_ids=f.train_state_ids,
        dev_selection_state_ids=f.dev_state_ids,
    )
    assert s1c.verify_fold_isolation(f, **ok)["isolated"]
    leak = [*f.train_state_ids, f.all_blind_state_ids[0]]
    bad_blind = dict(ok, decoder_state_ids=leak)
    with pytest.raises(ValueError, match="BLIND_REFERENCE_LEAK"):
        s1c.verify_fold_isolation(f, **bad_blind)
    bad_dev = dict(ok, standardizer_state_ids=[*f.train_state_ids, f.dev_state_ids[0]])
    with pytest.raises(ValueError, match="NON_TRAIN_STATE_LEAK"):
        s1c.verify_fold_isolation(f, **bad_dev)
    bad_sel = dict(ok, dev_selection_state_ids=[f.test_state_ids[0]])
    with pytest.raises(ValueError, match="non-dev"):
        s1c.verify_fold_isolation(f, **bad_sel)


def test_siblings_add_zero_independent_n_and_recovery_regimes() -> None:
    design = s1c.build_eight_pack_design(s1c.make_synthetic_source_families())
    f = s1c.build_locked_eight_fold_protocol(design)[0]
    st = {s.state_id: s for s in design.states}
    parent = st[f.train_state_ids[0]]
    sibs = [s1c.make_sibling_state(parent, f"tau{t}") for t in range(3)]
    n = s1c.count_independent_n([parent, *sibs])
    assert n["n_independent_states"] == 1 and n["n_rows"] == 4
    assert s1c.classify_recovery_regime(st[f.test_state_ids[0]], f) == (
        "unseen_source_pack"
    )
    mix = next(st[s] for s in f.train_state_ids if st[s].kind == "pair_gk_if")
    assert s1c.classify_recovery_regime(mix, f) == "within_span_mixture"


def test_gate0_basis_retention_rules() -> None:
    raw = {"s1": {"coding": 0.2, "science_math": 0.01}}
    ok = s1c.evaluate_gate0_basis_retention(
        raw, {"s1": {"coding": 0.191, "science_math": -0.009}}
    )
    assert ok["passed"]
    bad = s1c.evaluate_gate0_basis_retention(
        raw, {"s1": {"coding": 0.189, "science_math": 0.01}}
    )
    assert not bad["passed"]
    bad2 = s1c.evaluate_gate0_basis_retention(
        raw, {"s1": {"coding": 0.2, "science_math": -0.011}}
    )
    assert not bad2["passed"]


# ---------------------------------------------------------------------------
# Convex hull target, Static-Hull-Sum parity, eta selection, ridge
# ---------------------------------------------------------------------------


def test_simplex_and_convex_hull_projection() -> None:
    w = s1c.project_simplex([0.5, 2.0, -1.0])
    assert sum(w) == pytest.approx(1.0) and min(w) >= 0 and w[1] > w[0]
    verts = [[1.0, 0.0], [0.0, 1.0]]
    inside = s1c.project_onto_convex_hull_with_origin(verts, [0.2, 0.3])
    assert inside["sq_dist"] < 1e-10
    out = s1c.project_onto_convex_hull_with_origin(verts, [1.0, 1.0])
    assert out["point"] == pytest.approx([0.5, 0.5], abs=1e-5)
    assert out["sq_dist"] == pytest.approx(0.5, abs=1e-6)
    assert out["fw_duality_gap"] < 1e-6
    neg = s1c.project_onto_convex_hull_with_origin(verts, [-1.0, -2.0])
    assert neg["origin_weight"] == pytest.approx(1.0, abs=1e-6)


def test_hull_plan_and_static_hull_sum_parity() -> None:
    train = {"s1": [0.4, 0.0, 0.1, 0.0], "s2": [0.0, 0.5, 0.0, 0.1],
             "s3": [0.1, 0.1, 0.3, 0.3]}
    plan = s1c.plan_convex_hull_target(train, eta=0.75)
    coeffs = plan.coefficients()
    assert sum(plan.weights) + plan.origin_weight == pytest.approx(1.0)
    assert all(c >= 0 for c in coeffs.values())
    assert s1c.verify_static_hull_sum_parity(plan, coeffs, dict(coeffs))["parity"]
    tampered = dict(coeffs)
    tampered["s1"] += 1e-9
    with pytest.raises(ValueError, match="differ"):
        s1c.verify_static_hull_sum_parity(plan, tampered, coeffs)
    with pytest.raises(ValueError, match="grid"):
        s1c.plan_convex_hull_target(train, eta=0.6)


def test_select_trust_region_eta_on_dev_only() -> None:
    res = s1c.select_trust_region_eta_on_dev(
        {
            0.5: {"dev_composite": 0.40, "retention_ok": True},
            0.75: {"dev_composite": 0.45, "retention_ok": True},
            1.0: {"dev_composite": 0.50, "retention_ok": False},
        }
    )
    assert res["eta"] == 0.75
    none = s1c.select_trust_region_eta_on_dev(
        {e: {"dev_composite": 1.0, "retention_ok": False} for e in (0.5, 0.75, 1.0)}
    )
    assert none["eta"] is None
    with pytest.raises(ValueError):
        s1c.select_trust_region_eta_on_dev(
            {0.5: {"dev_composite": 0, "retention_ok": 1}}
        )


def test_ridge_dual_matches_closed_form_and_capability_prediction() -> None:
    x = [[0.0], [1.0], [2.0], [3.0]]
    y = [1.0, 3.0, 5.0, 7.0]
    pred = s1c.ridge_fit_predict_dual(x, y, [[4.0]], 1e-9)
    assert pred[0] == pytest.approx(9.0, abs=1e-5)
    design = s1c.build_eight_pack_design(s1c.make_synthetic_source_families())
    folds = s1c.build_locked_eight_fold_protocol(design)
    tgt = {s.state_id: 0.2 + 0.5 * s.weights[0] for s in design.states}
    fams = {
        "behavioral_shift": {s.state_id: list(s.weights) for s in design.states},
        "training_metadata": {s.state_id: [float(s.pack)] for s in design.states},
    }
    res = s1c.pack_heldout_capability_prediction(fams, tgt, folds)
    assert res["behavioral_shift"]["r2_vs_mean"] > 0.9
    assert res["behavioral_shift"]["test_mse"] < res["training_fold_mean"]["test_mse"]
    assert len(res["training_metadata"]["selected_lambdas"]) == 8


# ---------------------------------------------------------------------------
# LiveCodeBench dual interface, generation accounting, matched comparators
# ---------------------------------------------------------------------------


def test_lcb_interface_routing_from_metadata() -> None:
    fn = s1c.LCB_CANARY_FUNCTION_ITEM
    assert s1c.classify_livecodebench_interface(fn) == s1c.LCB_INTERFACE_FUNCTION
    assert s1c.lcb_function_name(fn) == "addTwo"
    stdin = s1c.LCB_CANARY_STDIN_ITEM
    assert s1c.classify_livecodebench_interface(stdin) == s1c.LCB_INTERFACE_STDIN
    meta_only = dict(stdin, metadata={"func_name": "f"}, tests=fn["tests"])
    assert s1c.classify_livecodebench_interface(meta_only) == "function_interface"
    with pytest.raises(ValueError):
        s1c.classify_livecodebench_interface(dict(stdin, tests=fn["tests"]))
    with pytest.raises(ValueError):
        s1c.classify_livecodebench_interface(dict(fn, metadata="{}"))


def test_lcb_prompts_keep_full_text_and_starter_code() -> None:
    long_item = dict(s1c.LCB_CANARY_STDIN_ITEM, question_content="q" * 3000 + "TAIL")
    p = s1c.build_livecodebench_prompt(long_item)
    assert p.count("q") >= 3000 and "TAIL" in p and "standard input" in p
    pf = s1c.build_livecodebench_prompt(s1c.LCB_CANARY_FUNCTION_ITEM)
    assert "def addTwo" in pf and "Do not read standard input" in pf


def test_lcb_dual_interface_canaries_local_executor() -> None:
    res = s1c.verify_livecodebench_dual_interface_canaries(_local_executor)
    assert res["all_passed"]
    assert res["scores"]["stdin_stdout:good"] == 1.0
    assert res["scores"]["function_interface:good"] == 1.0
    for k, v in res["scores"].items():
        if not k.endswith(":good"):
            assert v == 0.0, k


def test_lcb_dual_interface_canaries_flagship1_sandbox() -> None:
    res = s1c.verify_livecodebench_dual_interface_canaries()
    assert res["all_passed"] and res["no_clipping_verified"]


def test_extract_python_code_block() -> None:
    text = "x\n```python\nprint(1)\n```\n```\nb=2\n```"
    code, ok = s1c.extract_python_code_block(text)
    assert ok and code == "b=2"
    assert s1c.extract_python_code_block("no code here") == ("", False)


def test_generation_accounting_cap_hit_and_extraction_rates() -> None:
    recs = [
        GenerationRecord("base", "GSM8K", "i1", 512, 512, False),
        GenerationRecord("base", "GSM8K", "i2", 100, 512, True),
        GenerationRecord("base", "GSM8K", "i3", 511, 512, True),
        GenerationRecord("hull", "ARC", "i1", 192, 192, True),
    ]
    out = s1c.summarize_generation_accounting(recs)
    assert out["base::GSM8K"]["cap_hit_rate"] == pytest.approx(1 / 3)
    assert out["base::GSM8K"]["answer_extraction_rate"] == pytest.approx(2 / 3)
    assert out["hull::ARC"]["cap_hit_rate"] == 1.0
    with pytest.raises(ValueError, match="locked cap"):
        s1c.summarize_generation_accounting(
            [GenerationRecord("base", "GSM8K", "i", 10, 256, True)]
        )


def test_mt_lora_data_matched_and_compute_matched() -> None:
    bank = {f: f"v_{f}" for f in s1c.MT_LORA_MATCH_FIELDS}
    assert s1c.verify_data_matched_mt_lora(bank, dict(bank))["data_matched"]
    with pytest.raises(ValueError, match="token_exposure"):
        s1c.verify_data_matched_mt_lora(bank, dict(bank, token_exposure="other"))
    cm = s1c.compute_compute_matched_mt_lora_steps(
        bank_gpu_seconds=1000.0,
        probing_gpu_seconds=200.0,
        dev_search_gpu_seconds=100.0,
        mt_lora_seconds_per_step=0.5,
        data_matched_steps=1000,
    )
    assert cm["compute_matched_steps"] == 2600


# ---------------------------------------------------------------------------
# Exact low-rank algebra, projections and HyperModulator parity (torch)
# ---------------------------------------------------------------------------


def test_lowrank_inner_cosine_and_action_error_match_dense() -> None:
    x = _rand_delta(7, 6, 2, 1, scale=0.5)
    y = _rand_delta(7, 6, 3, 2, scale=2.0)
    sig = _spd(6, 3)
    dense = float(torch.trace(x.dense() @ sig @ y.dense().T))
    assert s1c.lowrank_inner(x, y, sig) == pytest.approx(dense, rel=1e-10)
    ax, ay = {"m.q": x}, {"m.q": y}
    err = float(((x.dense() - y.dense()) @ sig @ (x.dense() - y.dense()).T).trace())
    tt = float((y.dense() @ sig @ y.dense().T).trace())
    sigmas = {"m": sig}
    assert s1c.normalized_action_error(ax, ay, sigmas) == pytest.approx(err / tt)
    noop = s1c.zero_adapter_like(ay)
    assert s1c.normalized_action_error(noop, ay, sigmas) == 1.0
    comb = s1c.combine_adapters([ax, ay], [0.25, -1.5])["m.q"].dense()
    assert torch.allclose(comb, 0.25 * x.dense() - 1.5 * y.dense())


def test_cross_cosine_matrix_matches_dense() -> None:
    preds = [{"m.q": _rand_delta(5, 4, 2, i)} for i in range(3)]
    trues = [{"m.q": _rand_delta(5, 4, 2, 10 + i)} for i in range(3)]
    mat = s1c.compute_cross_cosine_matrix(preds, trues)
    for i in range(3):
        for j in range(3):
            a = preds[i]["m.q"].dense().reshape(-1)
            b = trues[j]["m.q"].dense().reshape(-1)
            ref = float(a @ b / (a.norm() * b.norm()))
            assert mat[i][j] == pytest.approx(ref, rel=1e-9)


def test_frozen_projection_regimes_are_orthonormal_and_param_free() -> None:
    gen = torch.Generator().manual_seed(0)
    native = FrozenTrainOnlyProjection.fit(torch.randn(5, 1024, generator=gen))
    assert native.method == "identity_native_width"
    wide = FrozenTrainOnlyProjection.fit(torch.randn(20, 1500, generator=gen), seed=1)
    narrow = FrozenTrainOnlyProjection.fit(torch.randn(20, 96, generator=gen), seed=2)
    assert wide.method.startswith("train_pca") and narrow.method.startswith("seeded")
    for proj in (native, wide, narrow):
        assert s1c.count_trainable_params(proj) == 0
        assert proj.out_dim == PINNED_TASK_EMB_DIM
        assert not any(b.requires_grad for b in proj.buffers())
    x = torch.randn(3, 96, generator=gen)
    assert torch.allclose(
        narrow(x).norm(dim=1), (x - narrow.mean).norm(dim=1), rtol=1e-4
    )
    again = FrozenTrainOnlyProjection.fit(torch.randn(20, 1500, generator=gen), seed=1)
    assert again.basis.shape == wide.basis.shape


def _hyper_kwargs() -> dict[str, Any]:
    return {
        "layer_indices": [0, 1],
        "module_shapes": {"q_proj": (16, 16), "v_proj": (16, 16)},
        "rank": 2,
        "encoded_task_emb_size": 16,
        "latent_size": 32,
        "module_path_template": "layers.{layer}.self_attn.{module}",
    }


def test_hypermod_param_count_bit_identical_across_arms() -> None:
    raw_dims = {ARM_A_GTE_TEXT: 1024, ARM_C_PASSIVE_PARENT: 3072,
                ARM_B_MUAT_ACTIVE_PROBE: 98_368}
    gen = torch.Generator().manual_seed(0)
    projections = {
        arm: FrozenTrainOnlyProjection.fit(torch.randn(4, d, generator=gen))
        for arm, d in raw_dims.items()
        if d < 20_000
    }
    hypers = {}
    for arm in PRIMARY_TRAINED_ARMS:
        torch.manual_seed(0)
        hypers[arm] = T2LHyperModulator(**_hyper_kwargs())
    res = s1c.verify_hypermod_trainable_param_parity(hypers, projections)
    assert len(set(res["trainable_params_by_arm"].values())) == 1
    assert all(v == 0 for v in res["projection_trainable_params"].values())
    first = hypers[ARM_A_GTE_TEXT].task_encoder.linear.weight.shape
    assert tuple(first) == (16, PINNED_TASK_EMB_DIM)
    odd = T2LHyperModulator(**dict(_hyper_kwargs(), latent_size=33))
    with pytest.raises(ValueError, match="mismatch"):
        s1c.verify_hypermod_trainable_param_parity(
            {"A": hypers[ARM_A_GTE_TEXT], "X": odd}
        )


def test_hypermod_refuses_unpinned_flags_and_width() -> None:
    with pytest.raises(ValueError, match="factorized=True"):
        T2LHyperModulator(**dict(_hyper_kwargs(), factorized=False))
    with pytest.raises(ValueError, match="factorized=True"):
        T2LHyperModulator(**dict(_hyper_kwargs(), pred_z_score=False))
    with pytest.raises(ValueError, match="1024"):
        T2LHyperModulator(**dict(_hyper_kwargs(), task_emb_size=768))
    h = T2LHyperModulator(**_hyper_kwargs())
    out = h(torch.randn(3, PINNED_TASK_EMB_DIM))
    a, b = out["layers.1.self_attn.v_proj"]
    assert tuple(a.shape) == (3, 2, 16) and tuple(b.shape) == (3, 16, 2)
    with pytest.raises(ValueError):
        h(torch.randn(3, 512))


def test_zscore_stats_train_only_and_losses() -> None:
    adapters = [
        {"layers.0.self_attn.q_proj": _rand_delta(4, 3, 2, i, scale=2.0)}
        for i in range(6)
    ]
    ids = [f"t{i}" for i in range(4)]
    stats = s1c.compute_train_only_zscore_stats(adapters[:4], fit_ids=ids)
    assert stats.n_train == 4 and stats.scale == 2.0
    norm = s1c.normalize_adapter_targets(adapters[:4], stats)
    an, bn = norm["layers.0.self_attn.q_proj"]
    assert torch.allclose(an.mean(0), torch.zeros_like(an[0]), atol=1e-5)
    zero = s1c.stage1c_training_loss(LOSS_RAW_ZSCORE_FACTOR_L1, norm, norm, stats)
    assert float(zero) == 0.0
    other = s1c.normalize_adapter_targets(adapters[4:5] * 4, stats)
    k = "layers.0.self_attn.q_proj"
    ident = s1c.stage1c_training_loss(
        LOSS_EFFECTIVE_BA_MSE_IDENTITY, other, norm, stats
    )
    dense = torch.stack(
        [
            ((adapters[4][k].dense() - adapters[i][k].dense()) ** 2).sum()
            for i in range(4)
        ]
    ).mean()
    assert float(ident) == pytest.approx(float(dense), rel=1e-4)
    sig = _spd(3, 9)
    fit = s1c.stage1c_training_loss(
        LOSS_EFFECTIVE_BA_MSE_FIT_COV, other, norm, stats,
        sigmas={"layers.0.self_attn": sig},
    )
    dfit = torch.stack(
        [
            torch.trace(
                (adapters[4][k].dense() - adapters[i][k].dense())
                @ sig
                @ (adapters[4][k].dense() - adapters[i][k].dense()).T
            )
            for i in range(4)
        ]
    ).mean()
    assert float(fit) == pytest.approx(float(dfit), rel=1e-4)
    with pytest.raises(ValueError, match="Sigma_fit"):
        s1c.stage1c_training_loss(LOSS_EFFECTIVE_BA_MSE_FIT_COV, other, norm, stats)
    with pytest.raises(ValueError, match="fit_ids"):
        s1c.compute_train_only_zscore_stats(adapters[:4], fit_ids=ids[:3])


# ---------------------------------------------------------------------------
# PEFT export, guard sealing, tiny-transformer media
# ---------------------------------------------------------------------------


def test_peft_export_reload_exact_forward_parity(tmp_path: Path) -> None:
    res = s1c.run_peft_export_roundtrip_smoke(tmp_path / "adapter")
    assert res["exact_forward_parity"]
    cfg = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert cfg["peft_type"] == "LORA" and cfg["r"] == 2 and not cfg["use_rslora"]
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()


def test_peft_library_reload_matches_merged_forward(tmp_path: Path) -> None:
    peft = pytest.importorskip("peft")
    model = TinyCausalTransformer(seed=3)
    adapter = {
        p: _rand_delta(16, 16, 2, i, scale=1.0)
        for i, p in enumerate(s1c.tiny_model_lora_paths(model, ("q_proj", "v_proj")))
    }
    adapter32 = {
        k: LowRankDelta(b=d.b.float() * 0.1, a=d.a.float() * 0.1, scale=1.0)
        for k, d in adapter.items()
    }
    recipe = s1c.LoraRecipe("tiny", 2, 2.0, ("q_proj", "v_proj"), "tiny")
    s1c.export_peft_adapter_dir(adapter32, tmp_path, recipe=recipe)
    reloaded, _cfg = s1c.load_peft_adapter_dir(tmp_path)
    cfg = peft.LoraConfig(
        r=2, lora_alpha=2.0, target_modules=["q_proj", "v_proj"], lora_dropout=0.0
    )
    pm = peft.get_peft_model(copy.deepcopy(model), cfg)
    st = pytest.importorskip("safetensors.torch")
    sd = st.load_file(str(tmp_path / "adapter_model.safetensors"))
    peft.set_peft_model_state_dict(pm, sd)
    merged = copy.deepcopy(model)
    s1c.merge_adapter_into_model_weights_(merged, reloaded)
    ids = torch.randint(0, 61, (2, 6), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = pm(input_ids=ids).logits
        b = merged(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-5)


def test_eval_split_guard_seals_downstream_vault() -> None:
    vault = SealedDownstreamBenchmarkVault({"GSM8K": lambda: ["item"]})
    with pytest.raises(RuntimeError, match="SEALED_BEFORE_FREEZE"):
        vault.open_once("GSM8K")
    vault.freeze("a" * 64)
    with s1c.stage1c_fit_guard(), pytest.raises(RuntimeError, match="BEFORE_FREEZE"):
        vault.open_once("GSM8K")
    assert vault.open_once("GSM8K") == ["item"]
    with pytest.raises(RuntimeError, match="ALREADY_TOUCHED"):
        vault.open_once("GSM8K")
    assert vault.access_log["opened"] == ["GSM8K"]


def test_training_runs_inside_eval_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    orig = s1c.stage1c_training_loss

    def _spy(*args: Any, **kwargs: Any) -> torch.Tensor:
        with pytest.raises(RuntimeError, match="EVAL_ACCESSED_BEFORE_FREEZE"):
            s1c.assert_sealed_access_allowed("probe")
        seen.append(True)
        return orig(*args, **kwargs)

    monkeypatch.setattr(s1c, "stage1c_training_loss", _spy)
    adapters = [
        {"layers.0.self_attn.q_proj": _rand_delta(16, 16, 2, i)} for i in range(4)
    ]
    stats = s1c.compute_train_only_zscore_stats(adapters, fit_ids=list("abcd"))
    h = T2LHyperModulator(**dict(_hyper_kwargs(), layer_indices=[0],
                                 module_shapes={"q_proj": (16, 16)}))
    s1c.train_t2l_hypermodulator(
        h, torch.randn(4, 1024), adapters, stats, s1c.HyperTrainConfig(steps=2)
    )
    assert seen == [True, True]
    s1c.assert_sealed_access_allowed("after training")


def test_temporarily_merged_adapter_restores_exact_weights() -> None:
    model = TinyCausalTransformer(seed=1)
    path = "layers.0.self_attn.q_proj"
    before = model.get_submodule(path).weight.detach().clone()
    with s1c.temporarily_merged_adapter(model, {path: _rand_delta(16, 16, 2, 4)}):
        assert not torch.equal(model.get_submodule(path).weight, before)
    assert torch.equal(model.get_submodule(path).weight, before)


def test_functional_teacher_recovery_endpoints() -> None:
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(6, 11, generator=gen)
    teacher = torch.randn(6, 11, generator=gen)
    full = s1c.compute_functional_teacher_recovery(base, teacher, teacher)
    none = s1c.compute_functional_teacher_recovery(base, teacher, base)
    assert full["kl_recovery"] == pytest.approx(1.0)
    assert none["kl_recovery"] == pytest.approx(0.0, abs=1e-12)
    assert full["agree_pred"] == 1.0


def test_active_probe_and_passive_media_are_flop_matched() -> None:
    model = TinyCausalTransformer(seed=2)
    desc = [3, 9, 14, 20, 7]
    base = s1c.build_length_matched_neutral_ids(desc, [1, 2])
    assert base == [1, 2, 1, 2, 1]
    probes = [[5, 6, 7, 8, 9], [10, 11, 12, 13]]
    raw_b, acct_b = s1c.extract_active_probe_contrast_features(
        model, desc, base, probes, tap_layers=(1, 2), positions_per_probe=4
    )
    raw_c, acct_c = s1c.extract_passive_parent_features_flop_matched(
        model, desc, probes, tap_layers=(1, 2), pad_token_id=0
    )
    assert s1c.verify_matched_parent_flop_schedule(acct_b, acct_c)["matched"]
    assert acct_b["structure"] == [2, 4, 2 * 16 + 2]
    assert raw_b.numel() == 2 * 4 * 34 and raw_c.numel() == 2 * 16
    same, _ = s1c.extract_active_probe_contrast_features(
        model, desc, desc, probes, tap_layers=(1, 2), positions_per_probe=4
    )
    assert float(same.abs().max()) < 1e-5
    bad = dict(acct_c, tap_layers=[2])
    with pytest.raises(ValueError, match="mismatch"):
        s1c.verify_matched_parent_flop_schedule(acct_b, bad)


# ---------------------------------------------------------------------------
# Stratum 1B bottleneck
# ---------------------------------------------------------------------------


def _panel_1b() -> ProbePanel:
    return ProbePanel(((1, 2, 3), (4, 5, 6, 7), (8, 9)), (0, 5, 10, 15), (1, 2))


def test_bottleneck_matched_budget_and_no_raw_bypass() -> None:
    model = TinyCausalTransformer(seed=4)
    paths = s1c.tiny_model_lora_paths(model, ("q_proj", "v_proj"))
    adapters = [
        {p: _rand_delta(16, 16, 2, 10 * i + j, scale=0.05) for j, p in enumerate(paths)}
        for i in range(6)
    ]
    panel = _panel_1b()
    encs = [
        AdapterCodeBottleneck("blackbox", s1c.blackbox_logprob_shift_features,
                              code_dim=8, requires_internal_activations=False),
        AdapterCodeBottleneck("internal", s1c.internal_hidden_logit_shift_features,
                              code_dim=8, requires_internal_activations=True),
        AdapterCodeBottleneck("whitebox", s1c.whitebox_factor_probe_features,
                              code_dim=8, requires_internal_activations=True),
        AdapterCodeBottleneck("sketch", s1c.make_effective_delta_w_sketch_fn(),
                              code_dim=8, requires_internal_activations=True),
    ]
    budget = s1c.verify_matched_bottleneck_budgets(encs)
    assert budget["side_information_bits"] == 8 * 32
    for enc in encs:
        enc.fit_projection(model, adapters[:5], panel, fit_ids=list("abcde"))
        code = enc.encode(model, adapters[5], panel)
        assert code.values.numel() == 8 and code.panel_sha256 == panel.sha256()
        assert s1c.require_bottleneck_code(code).shape == (8,)
    assert encs[0].requires_internal_activations is False
    with pytest.raises(TypeError, match="raw adapter tensors are forbidden"):
        s1c.require_bottleneck_code(adapters[0][paths[0]].a)
    big = AdapterCodeBottleneck("leak", s1c.whitebox_factor_probe_features,
                                code_dim=10_000, requires_internal_activations=True)
    with pytest.raises(ValueError):
        big.encode(model, adapters[0], panel)
    odd = AdapterCodeBottleneck("bf16", s1c.whitebox_factor_probe_features,
                                code_dim=8, requires_internal_activations=True,
                                dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="differ"):
        s1c.verify_matched_bottleneck_budgets([encs[0], odd])


def test_sketch_and_singular_values_are_gauge_invariant() -> None:
    d = _rand_delta(9, 7, 3, 5, scale=0.7)
    g = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0] * 2.0
    d2 = LowRankDelta(b=d.b @ g, a=torch.linalg.inv(g) @ d.a, scale=0.7)
    sv1 = s1c.lowrank_singular_values(d)
    sv_ref = torch.linalg.svdvals(d.dense())[:3]
    assert torch.allclose(sv1, sv_ref, atol=1e-10)
    fn = s1c.make_effective_delta_w_sketch_fn(seed=3)
    assert torch.allclose(fn(None, {"m.q": d}, _panel_1b()),
                          fn(None, {"m.q": d2}, _panel_1b()), atol=1e-10)


# ---------------------------------------------------------------------------
# Protected operator, covariances, merges, static export
# ---------------------------------------------------------------------------


def test_protected_operator_matches_closed_form_and_rank() -> None:
    d = _rand_delta(8, 6, 2, 7, scale=1.5)
    sd, sp = _spd(6, 1), _spd(6, 2)
    tau, lam = 0.8, 0.1
    out = s1c.protected_lowrank_operator(d, sd, sp, tau=tau, ridge_lambda=lam)
    h = sd + tau * sp + lam * torch.eye(6, dtype=torch.float64)
    ref = d.dense() @ sd @ torch.linalg.inv(h)
    assert torch.allclose(out.dense(), ref, atol=1e-10)
    assert out.rank == 2 and int(torch.linalg.matrix_rank(out.dense())) <= 2
    zero_tau = s1c.protected_lowrank_operator(d, sd, sp, tau=0.0, ridge_lambda=lam)
    assert not torch.allclose(zero_tau.dense(), d.dense())
    with pytest.raises(ValueError):
        s1c.protected_lowrank_operator(d, sd, sp, tau=0.1, ridge_lambda=0.0)


def test_isotropic_protection_equals_norm_matched_shrinkage() -> None:
    d = _rand_delta(8, 6, 2, 8, scale=0.5)
    eye = torch.eye(6, dtype=torch.float64)
    prot = s1c.protected_lowrank_operator(d, eye, eye, tau=0.5, ridge_lambda=0.2)
    shrink = s1c.norm_matched_shrinkage_control(d, prot)
    assert torch.allclose(prot.dense(), d.dense() / 1.7, atol=1e-12)
    assert torch.allclose(shrink.dense(), prot.dense(), atol=1e-12)
    smoke = s1c.run_operator_algebra_smoke()
    assert smoke["protected_relative_leak"] < smoke["shrinkage_relative_leak"]
    assert s1c.lowrank_fro_norm(shrink) == pytest.approx(s1c.lowrank_fro_norm(prot))


def test_stream_protected_dictionary_one_layer_at_a_time() -> None:
    loaded: list[str] = []

    def _load(path: str):
        loaded.append(path)
        return _rand_delta(5, 4, 2, len(loaded)), _spd(4, 1), _spd(4, 2)

    gen = s1c.stream_protected_operator_dictionary(
        ["l0.q", "l1.q"], _load, taus=(0.0, 1.0), ridge_lambda=0.1
    )
    first = next(gen)
    assert loaded == ["l0.q"] and set(first["protected"]) == {0.0, 1.0}
    assert s1c.lowrank_fro_norm(first["norm_matched"][1.0]) == pytest.approx(
        s1c.lowrank_fro_norm(first["protected"][1.0])
    )
    assert [r["path"] for r in gen] == ["l1.q"]


def test_streaming_input_second_moment_matches_manual() -> None:
    model = TinyCausalTransformer(seed=5)
    paths = s1c.tiny_model_lora_paths(model, ("q_proj", "v_proj"))
    ids = torch.randint(0, 61, (2, 5), generator=torch.Generator().manual_seed(1))
    captured: list[torch.Tensor] = []
    hook = model.layers[0].self_attn.q_proj.register_forward_pre_hook(
        lambda _m, inp: captured.append(inp[0].detach().reshape(-1, 16).double())
    )
    with torch.no_grad(), s1c.StreamingInputSecondMoment(model, paths) as acc:
        model(input_ids=ids)
    hook.remove()
    sig = acc.sigmas()
    assert set(sig) == {"layers.0.self_attn", "layers.1.self_attn"}
    x = captured[0]
    assert torch.allclose(sig["layers.0.self_attn"], x.T @ x / x.shape[0])
    s1c.assert_zero_peft_hooks(model)


def test_knots_task_arithmetic_is_exact_and_merges_behave() -> None:
    tasks = [_rand_delta(10, 9, 2, i, scale=1.3) for i in range(3)]
    ta = s1c.knots_align_and_merge(tasks, merge="ta", lam=1.0)
    assert torch.allclose(ta.dense(), sum(t.dense() for t in tasks), atol=1e-9)
    assert ta.rank <= 6
    ties = s1c.knots_align_and_merge(tasks, merge="ties", density=0.5, lam=1.0)
    dare = s1c.knots_align_and_merge(
        tasks, merge="dare_ties", density=0.5, drop_p=0.3, seed=1
    )
    assert ties.shape == dare.shape == (10, 9)
    t1 = torch.tensor([[1.0, -2.0], [0.5, 0.0]])
    t2 = torch.tensor([[3.0, 2.0], [-0.5, 0.0]])
    m = s1c.ties_merge_tensors([t1, t2], density=1.0)
    assert torch.equal(m, torch.tensor([[2.0, 0.0], [0.0, 0.0]], dtype=m.dtype))
    with pytest.raises(ValueError):
        s1c.knots_align_and_merge(tasks, merge="bogus")


def test_static_bf16_export_and_standalone_reload(tmp_path: Path) -> None:
    model = TinyCausalTransformer(seed=6)
    paths = s1c.tiny_model_lora_paths(model, ("q_proj",))
    adapter = {p: _rand_delta(16, 16, 2, i, scale=0.05) for i, p in enumerate(paths)}
    meta = s1c.export_static_bf16_checkpoint(model, adapter, tmp_path)
    assert meta["n_files_safetensors"] == 1 and meta["routing"] == "none_static"
    ids = torch.randint(0, 61, (2, 6), generator=torch.Generator().manual_seed(2))
    res = s1c.verify_standalone_static_reload(
        tmp_path, TinyCausalTransformer(seed=99), model, ids
    )
    assert res["exact_logit_parity"] and res["lora_params"] == 0


# ---------------------------------------------------------------------------
# End-to-end synthetic smokes
# ---------------------------------------------------------------------------


def test_exp1_synthetic_suite_gate_parity_and_nulls() -> None:
    rep = s1c.run_exp1_synthetic_smoke(steps=400)
    assert rep["pinned"] == {
        "factorized": True, "pred_z_score": True, "task_emb_dim": 1024
    }
    counts = set(rep["param_parity"]["trainable_params_by_arm"].values())
    assert len(counts) == 1
    assert rep["arms"][ARM_C_PASSIVE_PARENT]["raw_dim"] == 96
    assert rep["arms"][ARM_B_MUAT_ACTIVE_PROBE]["raw_dim"] == 1536
    a_gate = rep["arms"][ARM_A_GTE_TEXT]["gates"]["identity"]
    assert a_gate["passed"], a_gate["checks"]
    n2 = rep["arms"][ARM_N2_CONSTANT_MEAN_CODE]["gates"]["identity"]
    assert not n2["passed"] and not n2["checks"]["own_vs_shuffled_condition"]
    assert ARM_N1_TASK_SHUFFLED in rep["arms"]
    assert rep["n0_origin_noop"]["action_error_mean"] == 1.0


def test_exp2_synthetic_fold_hull_and_deconfounder() -> None:
    rep = s1c.run_exp2_synthetic_smoke()
    assert rep["n_folds"] == 8 and rep["n_train_states"] == 42
    assert rep["blind_leak_rejected"] and rep["parity"]["parity"]
    assert rep["independent_n"]["n_independent_states"] == 42
    assert rep["hull_fw_gap"] < 1e-6


def test_behavioral_decoder_recovers_training_points() -> None:
    train = {f"s{i}": [float(i == k) + 0.1 * i for k in range(4)] for i in range(4)}
    dec = BehavioralKernelRidgeDecoder(ridge_lambda=1e-8).fit(train)
    co = dec.coefficients(train["s2"])
    assert co["s2"] == pytest.approx(1.0, abs=1e-4)
    assert abs(co["s0"]) < 1e-4
    rbf = BehavioralKernelRidgeDecoder(ridge_lambda=1e-6, kernel="rbf").fit(train)
    assert rbf.coefficients(train["s1"])["s1"] == pytest.approx(1.0, abs=1e-3)


def test_select_winning_medium_requires_unlocked_gate() -> None:
    def _arm(unlocked: bool, err: float) -> dict[str, Any]:
        return {
            "benchmark_scoring_unlocked": unlocked,
            "gates": {"identity": {"action_error_mean": err}},
        }

    suite = {
        "arms": {
            ARM_A_GTE_TEXT: _arm(True, 0.40),
            ARM_C_PASSIVE_PARENT: _arm(False, 0.10),
            ARM_B_MUAT_ACTIVE_PROBE: _arm(True, 0.30),
            ARM_N2_CONSTANT_MEAN_CODE: _arm(True, 0.01),
        }
    }
    sel = s1c.select_winning_medium(suite)
    assert sel["status"] == "SELECTED"
    assert sel["winner"] == ARM_B_MUAT_ACTIVE_PROBE
    assert sel["eligible"] == [ARM_B_MUAT_ACTIVE_PROBE, ARM_A_GTE_TEXT]
    for arm in (ARM_A_GTE_TEXT, ARM_B_MUAT_ACTIVE_PROBE):
        suite["arms"][arm]["benchmark_scoring_unlocked"] = False
    none = s1c.select_winning_medium(suite)
    assert none["status"] == "NO_MEDIUM_UNLOCKED" and none["winner"] is None


def test_exp1_loss_followup_trains_each_pinned_loss() -> None:
    model = TinyCausalTransformer(seed=0)
    bank = s1c.make_synthetic_t2l_bank(model, n_tasks=14, seed=0)
    ids = bank["task_ids"][:10]
    raw = bank["raw_features"][ARM_A_GTE_TEXT]
    inputs = s1c.project_arm_features(raw[:10], raw[10:], fit_ids=ids, seed=0)
    kwargs = {
        "encoded_task_emb_size": 16,
        "latent_size": 32,
        "layer_indices": list(range(model.n_layers)),
        "module_path_template": "layers.{layer}.self_attn.{module}",
        "module_shapes": bank["module_shapes"],
        "rank": 2,
    }
    rep = s1c.run_exp1_loss_followup(
        winner_inputs=inputs,
        train_adapters=bank["adapters"][:10],
        eval_adapters=bank["adapters"][10:],
        train_ids=ids,
        hyper_kwargs=kwargs,
        train_config=s1c.HyperTrainConfig(steps=5, batch_size=10, seed=0),
    )
    losses = rep["losses"]
    assert losses[LOSS_RAW_ZSCORE_FACTOR_L1]["status"] == "TRAINED"
    assert losses[LOSS_EFFECTIVE_BA_MSE_IDENTITY]["status"] == "TRAINED"
    fit_cov = losses[LOSS_EFFECTIVE_BA_MSE_FIT_COV]["status"]
    assert fit_cov == "SKIPPED_NO_FIT_COVARIANCE"
    assert "gate" in losses[LOSS_EFFECTIVE_BA_MSE_IDENTITY]
