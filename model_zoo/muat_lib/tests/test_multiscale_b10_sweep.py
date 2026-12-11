"""Unit tests & <1s deterministic falsifiers for Lane-B Multi-Scale `B=1..10` Complexity Sweep."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from model_zoo.muat_lib.multiscale_b10_sweep import (
    B10_HADAMARD12_SIGN_STRINGS,
    B_COMPLEXITY_GRID,
    FIXED_ROOT_DSUB_GRID,
    PRINCIPLE7_DZ_GRID,
    PRINCIPLE7_KNN_K_GRID,
    SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS,
    SCALE1_HARD_PARAM_CEILING,
    SCALE2_MAX_INCLUSIVE_PARAMS,
    SCALE2_MIN_EXCLUSIVE_PARAMS,
    SCALE3_MAX_INCLUSIVE_PARAMS,
    SCALE3_MIN_EXCLUSIVE_PARAMS,
    Scale1ControlledTransformer101,
    audit_scale1_architecture_and_exclusions,
    build_scale1_patch_conflict_sequences,
    compute_self_alias_removed_behavioral_knn_purity,
    fit_multiscale_b10_phase_a,
    generate_scale1_synthetic_101class_dataset,
    load_lane_b_subject_specs_from_sidecar,
    score_multiscale_b10_phase_b,
    verify_pre_forward_p2_bank_isolation,
)
from model_zoo.muat_lib.real_hf_pilot import (
    FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS,
    QUARANTINED_STAGE2_CHILD_REPOS,
    QUARANTINED_STAGE2_PARENT_REPOS,
    assert_repo_allowed_in_stage2,
    audit_head_hook_parity_on_2_public_examples,
    count_unique_params_by_data_ptr,
)
from model_zoo.muat_lib.real_hf_prescore import (
    build_p2_combination_rows,
    compute_ytrue_routed_convex_target_distribution,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SIDECAR_PATH = (
    REPO_ROOT
    / "milestones"
    / "06_empirical_and_open_llms"
    / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
)


def test_scale1_architecture_unique_params_le_34k_and_exclusions() -> None:
    audit = audit_scale1_architecture_and_exclusions()
    assert audit["strictly_within_34k_ceiling"] is True
    assert audit["anchor_unique_params_by_data_ptr"] == SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS
    assert audit["anchor_unique_params_by_data_ptr"] <= SCALE1_HARD_PARAM_CEILING
    assert audit["anchor_tied_groups"] == []
    assert audit["d_act_exceeds_max_dsub_32"] is True

    totals = audit["anchor_component_totals"]
    assert totals["token_and_positional_embedding_params"] == 1920
    assert totals["LayerNorm_params"] == 400
    assert totals["output_readout_101class_head_params"] == 4141
    assert (
        totals["token_and_positional_embedding_params"]
        + totals["LayerNorm_params"]
        + totals["attention_and_ffn_params"]
        + totals["output_readout_101class_head_params"]
        == SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS
    )

    excl = {row["arch_id"]: row for row in audit["excluded_s1_comparison_cells"]}
    assert excl["s1_gru_35k"]["unique_params_8class_head"] == 35_608 > SCALE1_HARD_PARAM_CEILING
    assert excl["s1_gru_35k"]["unique_params_101class_head"] == 40_909 > SCALE1_HARD_PARAM_CEILING
    assert (
        excl["s1_tf_34k_unadjusted_d44"]["unique_params_101class_head"]
        == 38_161
        > SCALE1_HARD_PARAM_CEILING
    )

    mod = Scale1ControlledTransformer101()
    ptr_info = count_unique_params_by_data_ptr(mod)
    assert ptr_info["unique_params_by_data_ptr"] == 33_917
    sample_x = torch.randint(0, 32, (2, 16), dtype=torch.long)
    head_name, _head_mod, _tr_name, _tr_mod, d_act, parity = (
        audit_head_hook_parity_on_2_public_examples(mod, sample_x)
    )
    assert head_name == "head"
    assert d_act == 40
    assert parity["hook_vs_model_output_max_abs_diff"] <= 1e-6


def test_shared_target_law_b10_hadamard_and_ytrue_collisions() -> None:
    combos = build_p2_combination_rows()
    assert len(combos) == 50
    assert len(B10_HADAMARD12_SIGN_STRINGS) == 6

    b10_rows = [r for r in combos if r["B"] == 10]
    assert len(b10_rows) == 6
    assert len({tuple(r["active_groups"]) for r in b10_rows}) == 1
    assert len({(tuple(r["active_groups"]), tuple(r["signs"])) for r in b10_rows}) == 6

    # Changed-case vector: y_true = 6 (group 1, offset 0), sign = -1 -> cyclic +2 -> target 8
    p_base = [0.002] * 101
    p_base[6] = 0.802
    p_base = [v / sum(p_base) for v in p_base]
    res_chg = compute_ytrue_routed_convex_target_distribution(
        p_base, y_true=6, active_group_to_sign={1: -1}
    )
    assert res_chg["in_active_slice"] is True
    assert res_chg["is_changed_case"] is True
    assert res_chg["is_collision"] is False
    assert res_chg["target_class"] == 8
    assert max(range(101), key=lambda i: res_chg["p_star"][i]) == 8
    assert (res_chg["p_star"][8] - p_base[8]) >= 0.375 - 1e-6

    # Collision vector: y_true = 6, sign = -1 -> target 8, and argmax(p0) is ALREADY 8
    p_coll = [0.001] * 101
    p_coll[8] = 0.901
    p_coll = [v / sum(p_coll) for v in p_coll]
    res_coll = compute_ytrue_routed_convex_target_distribution(
        p_coll, y_true=6, active_group_to_sign={1: -1}
    )
    assert res_coll["in_active_slice"] is True
    assert res_coll["is_changed_case"] is False
    assert res_coll["is_collision"] is True
    assert res_coll["target_class"] == 8

    # External protected class 88 (in 60..100): untouched even when all 10 groups are active
    res_ext = compute_ytrue_routed_convex_target_distribution(
        p_base, y_true=88, active_group_to_sign={g: 1 for g in range(10)}
    )
    assert res_ext["in_active_slice"] is False
    assert res_ext["is_external_protected"] is True
    assert res_ext["p_star"] == pytest.approx(p_base, abs=1e-12)


def test_four_role_disjoint_bank_isolation_and_fail_closed_guards() -> None:
    ds = generate_scale1_synthetic_101class_dataset(
        base_train_per_class=8, p2_pool_per_class=36
    )
    p2_banks = ds["p2_banks"]
    iso = verify_pre_forward_p2_bank_isolation(
        p2_banks,
        num_classes=101,
        expected_bank_digests=p2_banks["contract_summary"]["bank_digests"],
    )
    assert iso["all_6_banks_pairwise_disjoint"] is True
    assert iso["p_probe_labels_physically_stripped"] is True

    conf_x, conf_meta = build_scale1_patch_conflict_sequences(
        p2_banks["rows_patch_parents"]
    )
    assert tuple(conf_x.shape) == (48, 16)
    assert any(m["left_group"] != m["right_group"] for m in conf_meta)

    # Guard 1: Re-injecting "label" into unlabeled P_probe must fail closed!
    leaked_banks = dict(p2_banks)
    leaked_banks["rows_probe_unlabeled"] = [
        {**p2_banks["rows_probe_unlabeled"][0], "label": 0},
        *p2_banks["rows_probe_unlabeled"][1:],
    ]
    with pytest.raises(RuntimeError, match="unlabeled P_probe contains ground-truth"):
        verify_pre_forward_p2_bank_isolation(leaked_banks, num_classes=101)

    # Guard 2: Tampering with pre-forward bank SHA-256 must fail closed!
    bad_digests = dict(p2_banks["contract_summary"]["bank_digests"])
    bad_digests["D_eval_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="Pre-forward bank SHA-256 guard mismatch"):
        verify_pre_forward_p2_bank_isolation(
            p2_banks, num_classes=101, expected_bank_digests=bad_digests
        )


def test_phase_a_phase_b_invariance_unassessable_and_principle7_readouts() -> None:
    # Build well-separated synthetic 101-class representations in d_act = 40
    rng = np.random.default_rng(20261211)
    d_act = 40
    num_classes = 101
    centroids_np = rng.standard_normal(size=(num_classes, d_act))
    centroids_np /= np.linalg.norm(centroids_np, axis=1, keepdims=True)
    centroids = torch.tensor(centroids_np, dtype=torch.float32)
    w_true = centroids * 14.0
    b_true = torch.zeros((num_classes,), dtype=torch.float32)

    def _make_bank(labels_list: list[int], noise_sd: float = 0.03) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_t = torch.tensor(labels_list, dtype=torch.long)
        noise = torch.tensor(
            rng.normal(0.0, noise_sd, size=(len(labels_list), d_act)),
            dtype=torch.float32,
        )
        h_t = centroids[y_t] + noise
        z_t = h_t @ w_true.transpose(0, 1) + b_true
        return h_t, z_t, y_t

    y_con = [c for _ in range(4) for c in range(60)] + [
        60 + (i % 41) for i in range(120)
    ]
    y_qul = [6 * g + (i % 6) for g in range(10) for i in range(15)] + [
        60 + (i % 41) for i in range(42)
    ]
    y_evl = [6 * g + (i % 6) for g in range(10) for i in range(30)] + [
        60 + (i % 41) for i in range(84)
    ]
    y_prb = [i % num_classes for i in range(320)]
    y_prot = [60 + (i % 41) for i in range(64)]

    h_con, z0_con, yt_con = _make_bank(y_con)
    h_qul, z0_qul, yt_qul = _make_bank(y_qul)
    h_evl_a, z0_evl_a, yt_evl = _make_bank(y_evl)
    h_prb, z0_prb, _ = _make_bank(y_prb)
    h_prot, _, _ = _make_bank(y_prot)

    # 50/50 conflict features averaging pairs of distinct active groups
    h_conf = 0.5 * (centroids[:48] + centroids[12:60])
    z0_conf = h_conf @ w_true.transpose(0, 1) + b_true

    phase_a = fit_multiscale_b10_phase_a(
        subject_id="unit_test_d40_101way",
        scale_rung="Scale_1_LE_34K_Controlled_Anchor",
        d_act=d_act,
        num_classes=num_classes,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=yt_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul,
        z0_qul=z0_qul,
        y_true_qul=yt_qul,
    )
    assert phase_a["identity_changed_agree"] == 0.0
    sha_pre = phase_a["fitted_packet_sha256"]
    assert len(sha_pre) == 64
    assert all(c["d_qual"]["passed_d_qual"] for c in phase_a["constructed_ckpts"])

    # Score Phase B on real D_eval_dev (A) vs heavily perturbed D_eval_dev (B)
    scored_a = score_multiscale_b10_phase_b(
        phase_a,
        h_evl=h_evl_a,
        z0_evl=z0_evl_a,
        y_true_evl=yt_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )
    h_evl_b = h_evl_a * 0.35 + torch.flip(h_evl_a, dims=[0]) * 0.65
    z0_evl_b = h_evl_b @ w_true.transpose(0, 1) + b_true
    scored_b = score_multiscale_b10_phase_b(
        phase_a,
        h_evl=h_evl_b,
        z0_evl=z0_evl_b,
        y_true_evl=yt_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )
    assert scored_a["fitted_packet_sha256"] == sha_pre
    assert scored_b["fitted_packet_sha256"] == sha_pre
    assert scored_a["post_eval_fitted_packet_sha256_invariant"] is True
    assert (
        scored_a["by_B_rows"][2]["dz_curve_scaled_P32xB_tv"]["dz_16"]
        != scored_b["by_B_rows"][2]["dz_curve_scaled_P32xB_tv"]["dz_16"]
    )

    # Verify all 4 Principle-7 Latent-Geometry Atlas Readouts exist & obey invariants
    assert [r["B"] for r in scored_a["by_B_rows"]] == list(B_COMPLEXITY_GRID)
    b10_row = scored_a["by_B_rows"][-1]
    assert b10_row["B"] == 10
    assert b10_row["distinct_active_subsets"] == 1
    assert b10_row["distinct_target_functions"] == 6
    for dz in PRINCIPLE7_DZ_GRID:
        assert f"dz_{dz}" in b10_row["dz_curve_crowded_P160_tv"]
        assert f"dz_{dz}" in b10_row["dz_curve_scaled_P32xB_tv"]
        assert b10_row["theorem_74_orthonormal_b_minus_r_by_dz"][f"dz_{dz}"] == max(
            0, 10 - dz
        )
    for d_sub in FIXED_ROOT_DSUB_GRID:
        assert f"fixed_root_dsub_{d_sub}_tv" in b10_row

    ang = scored_a["principle7_parent_centered_principal_angles_deg"]
    assert ang["distinct_group_pairs"] == 180
    assert ang["same_group_opposite_sign_pairs"] == 10
    assert len(ang["distinct_group_ci95_deg"]) == 2

    knn = scored_a["principle7_behavioral_knn_purity"]
    for k in PRINCIPLE7_KNN_K_GRID:
        assert f"k_{k}" in knn["overall_by_k"]
    assert knn["self_removed"] is True

    # Explicit exact-alias removal check in k-NN helper
    dup_dz = torch.randn((4, 8), dtype=torch.float64)
    dup_dz[1] = dup_dz[0].clone()
    dup_theta = torch.randn((4, 12), dtype=torch.float64)
    dup_theta[1] = dup_theta[0].clone()
    dup_sigs = torch.randn((4, 16), dtype=torch.float64)
    dup_sigs[1] = dup_sigs[0].clone()
    dup_meta = [
        {"B": 1, "active_groups": [0], "signs": [1]},
        {"B": 1, "active_groups": [0], "signs": [1]},
        {"B": 1, "active_groups": [1], "signs": [1]},
        {"B": 1, "active_groups": [2], "signs": [-1]},
    ]
    knn_alias = compute_self_alias_removed_behavioral_knn_purity(
        dup_dz, dup_theta, dup_sigs, dup_meta, k_values=(1,)
    )
    assert knn_alias["exact_alias_ordered_pairs_removed"] == 2
    assert knn_alias["overall_by_k"]["k_1"]["group_subset_jaccard_purity"] == 0.0

    # Falsifier: Missing active group g=3 in D_qual must trigger UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP
    keep_no_g3 = [i for i, y in enumerate(y_qul) if not (18 <= y < 24)]
    phase_a_missing = fit_multiscale_b10_phase_a(
        subject_id="unit_test_missing_g3",
        scale_rung="Scale_1_LE_34K_Controlled_Anchor",
        d_act=d_act,
        num_classes=num_classes,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=yt_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul[keep_no_g3],
        z0_qul=z0_qul[keep_no_g3],
        y_true_qul=yt_qul[keep_no_g3],
    )
    g3_ckpts = [
        c for c in phase_a_missing["constructed_ckpts"] if 3 in c["active_groups"]
    ]
    assert len(g3_ckpts) > 0
    for ck in g3_ckpts:
        assert (
            ck["d_qual"]["d_qual_status"]
            == "UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP"
        )
        assert ck["d_qual"]["unassessable"] is True
        assert ck["d_qual"]["passed_d_qual"] is False


def test_lane_b_sidecar_scale2_scale3_registry_and_escrow_firewall() -> None:
    specs, audit_5m_10m = load_lane_b_subject_specs_from_sidecar(SIDECAR_PATH)
    assert len(specs) == 9
    assert len(audit_5m_10m) == 41  # All 41 `5M_to_10M` rows in sidecar accounted for

    s1 = [s for s in specs if s.scale_rung == "Scale_1_LE_34K_Controlled_Anchor"]
    s2 = [s for s in specs if s.scale_rung == "Scale_2_1M_to_5M_Real_HF"]
    s3 = [s for s in specs if s.scale_rung == "Scale_3_5M_to_10M_Real_HF"]
    assert len(s1) == 1
    assert len(s2) == 3
    assert len(s3) == 5

    for sp in s2:
        assert SCALE2_MIN_EXCLUSIVE_PARAMS < sp.expected_unique_params <= SCALE2_MAX_INCLUSIVE_PARAMS
    for sp in s3:
        assert SCALE3_MIN_EXCLUSIVE_PARAMS < sp.expected_unique_params <= SCALE3_MAX_INCLUSIVE_PARAMS
        assert sp.root_repo_id not in FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS
        assert sp.parent_repo_id not in FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS
        assert sp.root_repo_id not in QUARANTINED_STAGE2_CHILD_REPOS
        assert sp.parent_repo_id not in QUARANTINED_STAGE2_PARENT_REPOS

    for forbidden_repo in (
        "gokuls/bert_uncased_L-12_H-128_A-2_massive",
        "google/bert_uncased_L-12_H-128_A-2",
        "facebook/convnextv2-pico-1k-224",
        "matthieulel/convnextv2-pico-1k-224-galaxy10-decals-full-v2",
        "apple/mobilevit-xx-small",
    ):
        with pytest.raises(RuntimeError, match="Escrow/Option-A3 violation"):
            assert_repo_allowed_in_stage2(forbidden_repo)
