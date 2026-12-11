"""Unit tests & <1s deterministic falsifiers for Lane-B Multi-Scale `B=1..10` Complexity Sweep."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
from model_zoo.muat_lib.multiscale_b10_sweep import (
    B10_HADAMARD12_SIGN_STRINGS,
    B_COMPLEXITY_GRID,
    DSUB8_ZERO_NULLSPACE_CONTROL_LABEL,
    DZ32_CLAMP_STATUS,
    FIXED_ROOT_DSUB_GRID,
    MAX_B1_BASIS_RANK,
    PRESERVED_CPU_RECEIPT_V1_SHA256,
    PRESERVED_MANIFEST_V1_SHA256,
    PRINCIPLE7_DZ_GRID,
    PRINCIPLE7_KNN_K_GRID,
    SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS,
    SCALE1_HARD_PARAM_CEILING,
    SCALE2_MAX_INCLUSIVE_PARAMS,
    SCALE2_MIN_EXCLUSIVE_PARAMS,
    SCALE3_MAX_INCLUSIVE_PARAMS,
    SCALE3_MIN_EXCLUSIVE_PARAMS,
    Scale1ControlledTransformer101,
    aggregate_multiscale_b10_worker_payloads,
    audit_non_eval_d_construct64_alignment,
    audit_scale1_architecture_and_exclusions,
    build_scale1_patch_conflict_sequences,
    compute_self_alias_removed_behavioral_knn_purity,
    fit_multiscale_b10_phase_a,
    generate_scale1_synthetic_101class_dataset,
    load_lane_b_subject_specs_from_sidecar,
    render_and_verify_multiscale_b10_report_v1_1,
    score_multiscale_b10_phase_b,
    train_scale1_controlled_anchor_w0,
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
    assert audit["anchor_floating_point_buffers_count"] == 0
    assert audit["anchor_total_buffers_count"] == 0
    assert audit["d_act_exceeds_max_dsub_32"] is True
    assert FIXED_ROOT_DSUB_GRID == (8, 12, 16, 24, 32)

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
        anchor_val_rows=ds["anchor_val_rows"],
        base_train_rows=ds["base_train_rows"],
    )
    assert iso["all_6_banks_pairwise_disjoint"] is True
    assert iso["p_probe_labels_physically_stripped"] is True
    assert iso["d_anchor_val_202_disjoint_from_all_6_p2_banks"] is True
    assert len(ds["anchor_val_rows"]) == 202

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


def test_scale1_two_run_bit_identical_deterministic_anchor_and_thread_restore() -> None:
    ds = generate_scale1_synthetic_101class_dataset(
        base_train_per_class=4,
        anchor_val_per_class=2,
        p2_pool_per_class=36,
    )
    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        m1, aud1 = train_scale1_controlled_anchor_w0(
            ds["base_train_rows"],
            val_check_rows=ds["anchor_val_rows"],
            epochs=2,
            batch_size=128,
            min_required_acc=0.0,
        )
        assert torch.get_num_threads() == 2

        torch.set_num_threads(3)
        m2, aud2 = train_scale1_controlled_anchor_w0(
            ds["base_train_rows"],
            val_check_rows=ds["anchor_val_rows"],
            epochs=2,
            batch_size=128,
            min_required_acc=0.0,
        )
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(orig_threads)

    assert aud1["w0_state_sha256"] == aud2["w0_state_sha256"]
    assert aud1["heldout_101class_acc"] == aud2["heldout_101class_acc"]
    for (n1, p1), (n2, p2) in zip(
        m1.named_parameters(), m2.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_phase_a_full_tamper_coverage_all_4_uncovered_fields_raise_value_error() -> None:
    rng = np.random.default_rng(20261277)
    d_act = 40
    num_classes = 101
    centroids_np = rng.standard_normal(size=(num_classes, d_act))
    centroids_np /= np.linalg.norm(centroids_np, axis=1, keepdims=True)
    centroids = torch.tensor(centroids_np, dtype=torch.float32)
    w_true = centroids * 14.0
    b_true = torch.linspace(-0.25, 0.25, steps=num_classes, dtype=torch.float32)

    def _mk(lbls: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        yt = torch.tensor(lbls, dtype=torch.long)
        noise = torch.tensor(
            rng.normal(0.0, 0.025, size=(len(lbls), d_act)), dtype=torch.float32
        )
        ht = centroids[yt] + noise
        zt = ht @ w_true.transpose(0, 1) + b_true
        return ht, zt, yt

    y_con = [c for _ in range(4) for c in range(60)] + [
        60 + (i % 41) for i in range(120)
    ]
    y_qul = [6 * g + (i % 6) for g in range(10) for i in range(15)] + [
        60 + (i % 41) for i in range(42)
    ]
    y_evl = [6 * g + (i % 6) for g in range(10) for i in range(30)] + [
        60 + (i % 41) for i in range(84)
    ]
    h_con, z0_con, yt_con = _mk(y_con)
    h_qul, z0_qul, yt_qul = _mk(y_qul)
    h_evl, z0_evl, yt_evl = _mk(y_evl)
    h_prb, z0_prb, _ = _mk([i % num_classes for i in range(320)])
    h_prot, _, _ = _mk([60 + (i % 41) for i in range(64)])
    h_conf = 0.5 * (centroids[:48] + centroids[12:60])
    z0_conf = h_conf @ w_true.transpose(0, 1) + b_true

    phase_a = fit_multiscale_b10_phase_a(
        subject_id="tamper_and_dsub_test",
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
        w0_head_weight=w_true,
        w0_head_bias=b_true,
    )
    scored = score_multiscale_b10_phase_b(
        phase_a,
        h_evl=h_evl,
        z0_evl=z0_evl,
        y_true_evl=yt_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )

    # Blocking #4 assertions: d_sub = 8 == r_prot = 8 boundary control + 4 positive-capacity rungs (12, 16, 24, 32)
    for b_row in scored["by_B_rows"]:
        assert b_row["fixed_root_dsub_8_role"] == DSUB8_ZERO_NULLSPACE_CONTROL_LABEL
        assert b_row["fixed_root_dsub_effective_nullspace_dims"] == {
            "dsub_8": 0,
            "dsub_12": 4,
            "dsub_16": 8,
            "dsub_24": 16,
            "dsub_32": 24,
        }
        assert b_row["fixed_root_dsub_fro_norms_mean"]["dsub_8"] == 0.0
        assert b_row["fixed_root_dsub_edit_shift_tv_vs_root_mean"]["dsub_8"] == 0.0
        for pos_dsub in (12, 16, 24, 32):
            assert b_row["fixed_root_dsub_fro_norms_mean"][f"dsub_{pos_dsub}"] > 0.0
            assert (
                b_row["fixed_root_dsub_edit_shift_tv_vs_root_mean"][
                    f"dsub_{pos_dsub}"
                ]
                > 0.0
            )
        exp_combos = 20 if b_row["B"] == 1 else 6
        assert b_row["fixed_root_dsub_n_combos_evaluated"] == exp_combos
        assert b_row["max_b1_basis_rank"] == MAX_B1_BASIS_RANK
        assert b_row["dz_32_basis_rank_status"] == DZ32_CLAMP_STATUS
        assert b_row["d_qual_pass_count"] == exp_combos

    assert scored["patch_conflict_50_50"]["total_dense_combos_evaluated"] == 30
    for b_v in (2, 4, 6, 8, 10):
        assert (
            scored["patch_conflict_50_50"]["by_B"][f"B_{b_v:02d}"]["n_combos_evaluated"]
            == 6
        )

    # Non-Blocking #3: Both unsigned principal angles acos(|cos|) AND signed cosine means reported
    ang = scored["principle7_parent_centered_principal_angles_deg"]
    assert 0.0 <= ang["distinct_group_unsigned_principal_angle_mean_deg"] <= 90.0
    assert -1.0 <= ang["same_group_opposite_sign_signed_cosine_mean"] <= 1.0
    assert 0.0 <= ang["same_group_opposite_sign_signed_angle_mean_deg"] <= 180.0

    # Blocking #3: Mutating EACH of the 4 previously uncovered Phase-A fields in-place MUST raise ValueError!
    # Field 1: `theta_b1`
    pa_1 = copy.deepcopy(phase_a)
    pa_1["theta_b1"][0, 0] += 1e-4
    with pytest.raises(ValueError, match="Phase-A fitted packet mutated"):
        score_multiscale_b10_phase_b(
            pa_1, h_evl=h_evl, z0_evl=z0_evl, y_true_evl=yt_evl
        )

    # Field 2: `u_sub_by_dsub`
    pa_2 = copy.deepcopy(phase_a)
    pa_2["u_sub_by_dsub"][12][0, 0] += 1e-4
    with pytest.raises(ValueError, match="Phase-A fitted packet mutated"):
        score_multiscale_b10_phase_b(
            pa_2, h_evl=h_evl, z0_evl=z0_evl, y_true_evl=yt_evl
        )

    # Field 3: `(h_prb64, z0_prb64, p0_prb)` (test every single tensor!)
    for prb_key in ("h_prb64", "z0_prb64", "p0_prb"):
        pa_3 = copy.deepcopy(phase_a)
        pa_3[prb_key][0, 0] += 1e-4
        with pytest.raises(ValueError, match="Phase-A fitted packet mutated"):
            score_multiscale_b10_phase_b(
                pa_3, h_evl=h_evl, z0_evl=z0_evl, y_true_evl=yt_evl
            )

    # Field 4: Checkpoint `(passed_d_qual, unassessable, d_qual_status)` (test all 3 sub-fields!)
    pa_4a = copy.deepcopy(phase_a)
    pa_4a["constructed_ckpts"][0]["d_qual"]["passed_d_qual"] = not pa_4a[
        "constructed_ckpts"
    ][0]["d_qual"]["passed_d_qual"]
    with pytest.raises(ValueError, match="Phase-A fitted packet mutated"):
        score_multiscale_b10_phase_b(
            pa_4a, h_evl=h_evl, z0_evl=z0_evl, y_true_evl=yt_evl
        )

    pa_4b = copy.deepcopy(phase_a)
    pa_4b["constructed_ckpts"][0]["d_qual"]["unassessable"] = not pa_4b[
        "constructed_ckpts"
    ][0]["d_qual"]["unassessable"]
    with pytest.raises(ValueError, match="Phase-A fitted packet mutated"):
        score_multiscale_b10_phase_b(
            pa_4b, h_evl=h_evl, z0_evl=z0_evl, y_true_evl=yt_evl
        )

    pa_4c = copy.deepcopy(phase_a)
    pa_4c["constructed_ckpts"][0]["d_qual"]["d_qual_status"] = "TAMPERED_DQUAL_STATUS"
    with pytest.raises(ValueError, match="Phase-A fitted packet mutated"):
        score_multiscale_b10_phase_b(
            pa_4c, h_evl=h_evl, z0_evl=z0_evl, y_true_evl=yt_evl
        )


def test_fp64_knn_1e8_tie_and_programmatic_report_gen_verification(
    tmp_path: Path,
) -> None:
    # Non-Blocking #1: Explicit FP64 casting + 1e-8 alias boundary & deterministic tie test
    dz_f32 = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],  # 0.5e-8 alias in FP64 -> removed!
            [0.8, 0.6, 0.0, 0.0],  # tied cosine 0.8, index 2 (active_groups=[0])
            [0.8, -0.6, 0.0, 0.0],  # tied cosine 0.8, index 3 (active_groups=[1])
        ],
        dtype=torch.float32,
    )
    theta_64 = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [1.0 + 0.5e-8, 2.0, 3.0],  # <= 1e-8 -> removed as exact alias
            [1.0 + 2.5e-8, 2.0, 3.0],  # > 1e-8 -> retained in FP64!
            [1.0, 2.0 + 2.5e-8, 3.0],  # > 1e-8 -> retained in FP64!
        ],
        dtype=torch.float64,
    )
    sigs_64 = theta_64.clone()
    meta = [
        {"B": 1, "active_groups": [0], "signs": [1]},
        {"B": 1, "active_groups": [0], "signs": [1]},
        {"B": 1, "active_groups": [0], "signs": [1]},
        {"B": 1, "active_groups": [1], "signs": [-1]},
    ]
    res_knn = compute_self_alias_removed_behavioral_knn_purity(
        dz_f32, theta_64, sigs_64, meta, k_values=(1,), alias_linf_tol=1e-8
    )
    assert res_knn["computation_dtype"] == "torch.float64"
    assert res_knn["exact_alias_ordered_pairs_removed"] == 2
    # Query 0 skips alias 1, sees tied cosine 0.8 on index 2 vs index 3, picks ascending index 2 -> Jaccard 1.0!
    assert res_knn["overall_by_k"]["k_1"]["group_subset_jaccard_purity"] > 0.5

    # Verify preserved v1 frozen artifacts on disk match pinned SHA-256 digests byte-for-byte
    import hashlib

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    assert (
        hashlib.sha256(
            (m6_dir / "multiscale_b10_complexity_manifest_v1.json").read_bytes()
        ).hexdigest()
        == PRESERVED_MANIFEST_V1_SHA256
    )
    assert (
        hashlib.sha256(
            (m6_dir / "multiscale_b10_cpu_falsifier_receipt_v1.json").read_bytes()
        ).hexdigest()
        == PRESERVED_CPU_RECEIPT_V1_SHA256
    )

    # Verify programmatic L4 worker aggregator & harness.report_gen round-trip cell verification across all 9 specs
    specs, _ = load_lane_b_subject_specs_from_sidecar(SIDECAR_PATH)
    fake_b10_row = {
        "B": 10,
        "d_qual_pass_count": 6,
        "dz_curve_scaled_P32xB_tv": {
            f"dz_{dz}": round(0.18 / dz, 6) for dz in PRINCIPLE7_DZ_GRID
        },
        "fixed_root_dsub_8_tv": 0.1425,
        "fixed_root_dsub_12_tv": 0.0912,
        "fixed_root_dsub_16_tv": 0.0711,
        "fixed_root_dsub_24_tv": 0.0455,
        "fixed_root_dsub_32_tv": 0.0312,
    }
    vis_records = []
    txt_s1_records = []
    for sp in specs:
        rec = {
            "by_B_map": {"B_10": {**fake_b10_row, "subject_id": sp.subject_id}},
            "by_B_rows": [{**fake_b10_row, "subject_id": sp.subject_id}],
            "d_act": sp.expected_d_act,
            "d_qual_passed_total_of_50": 48,
            "dataset_key": sp.dataset_key,
            "patch_conflict_50_50": {"muat_advantage_over_additive_tv": 0.0412},
            "principle7_behavioral_knn_purity": {
                "overall_by_k": {"k_1": {"group_subset_jaccard_purity": 0.725}}
            },
            "principle7_parent_centered_principal_angles_deg": {
                "distinct_group_unsigned_principal_angle_mean_deg": 84.25,
                "same_group_opposite_sign_signed_cosine_mean": -0.3125,
            },
            "scale_rung": sp.scale_rung,
            "subject_id": sp.subject_id,
            "unique_params_by_data_ptr": sp.expected_unique_params,
        }
        if sp.modality == "vision":
            vis_records.append(rec)
        else:
            txt_s1_records.append(rec)

    agg = aggregate_multiscale_b10_worker_payloads(
        [
            {
                "elapsed_sec": 120.5,
                "sealed_test_looks": 0,
                "subject_records": vis_records,
                "worker_shard": "vision",
            },
            {
                "elapsed_sec": 95.2,
                "sealed_test_looks": 0,
                "subject_records": txt_s1_records,
                "worker_shard": "text_and_scale1",
            },
        ],
        subject_specs=specs,
        manifest_v1_1_sha256="a" * 64,
        prereg_markdown_sha256="b" * 64,
        modal_app_id="ap-unit-test",
        local_shadow_billing_entry={"reserved_upper_bound_usd": 0.594167},
    )
    md_txt = render_and_verify_multiscale_b10_report_v1_1(agg, "c" * 64)
    tmp_md = tmp_path / "MULTISCALE_B10_COMPLEXITY_REPORT.md"
    tmp_md.write_text(md_txt, encoding="utf-8")
    hyg = verify_markdown_repo_hygiene([tmp_md])
    assert hyg["markdown_files_checked"] == 1


def test_non_eval_d_construct64_alignment_gate_modes() -> None:
    y60 = torch.arange(64, dtype=torch.long) % 60
    # 1. 60-way MASSIVE passes when >= 0.50, fails closed when < 0.50
    z60_good = torch.zeros((64, 60), dtype=torch.float32)
    for i in range(48):
        z60_good[i, y60[i]] = 5.0
    for i in range(48, 64):
        z60_good[i, (int(y60[i]) + 1) % 60] = 5.0
    ok_mas = audit_non_eval_d_construct64_alignment(
        z60_good,
        y60,
        num_classes=60,
        head_sem_status="UNRESOLVED_HEAD_SEMANTICS_GENERIC_OR_EMPTY_ID2LABEL",
        root_repo_id="unit/massive_60way_good",
    )
    assert (
        ok_mas["d_construct64_alignment_gate_mode"]
        == "STRICT_60WAY_MASSIVE_BIJECTION_GE_0P50"
    )
    assert ok_mas["d_construct64_top1_alignment_acc"] == 0.75
    assert (
        ok_mas["class_support_observation"]
        == "OBSERVED_BROAD_OR_FULL_CLASS_SUPPORT"
    )

    z60_low = torch.zeros((64, 60), dtype=torch.float32)
    z60_low[0, y60[0]] = 5.0
    z60_low[1, y60[1]] = 5.0
    for i in range(2, 64):
        z60_low[i, (int(y60[i]) + 3) % 60] = 5.0
    with pytest.raises(RuntimeError, match="60-way MASSIVE D_construct"):
        audit_non_eval_d_construct64_alignment(
            z60_low,
            y60,
            num_classes=60,
            head_sem_status="UNRESOLVED_HEAD_SEMANTICS_GENERIC_OR_EMPTY_ID2LABEL",
            root_repo_id="unit/massive_60way_low",
        )

    # 2. 101-way Food-101 fails closed on constant single-class or non-finite output,
    #    and classifies limited-support above-chance vs sub-chance 64-slice roots transparently.
    y101 = torch.arange(64, dtype=torch.long)
    z101_lim = torch.zeros((64, 101), dtype=torch.float32)
    z101_lim[0, y101[0]] = 5.0
    z101_lim[1, y101[1]] = 5.0
    for i in range(2, 64):
        z101_lim[i, (int(y101[i]) + 3) % 6] = 5.0
    ok_lim = audit_non_eval_d_construct64_alignment(
        z101_lim,
        y101,
        num_classes=101,
        head_sem_status="DOCUMENTED_CLASS_NAME_ID2LABEL_BIJECTION",
        root_repo_id="unit/food101_limited_support",
    )
    assert (
        ok_lim["d_construct64_alignment_gate_mode"]
        == "FINITE_NON_CONSTANT_101WAY_ALIGNMENT_AUDIT"
    )
    assert ok_lim["d_construct64_above_chance_verified"] is True
    assert (
        ok_lim["class_support_observation"]
        == "OBSERVED_LIMITED_CLASS_SUPPORT_ABOVE_CHANCE"
    )

    z_const = torch.zeros((64, 101), dtype=torch.float32)
    z_const[:, 7] = 3.0
    with pytest.raises(RuntimeError, match="Constant/collapsed"):
        audit_non_eval_d_construct64_alignment(
            z_const,
            y101,
            num_classes=101,
            head_sem_status="DOCUMENTED_CLASS_NAME_ID2LABEL_BIJECTION",
            root_repo_id="unit/food101_constant",
        )

    z_zero_acc = torch.zeros((64, 101), dtype=torch.float32)
    for i in range(64):
        z_zero_acc[i, (int(y101[i]) + 5) % 6] = 4.0
    flagged_sub = audit_non_eval_d_construct64_alignment(
        z_zero_acc,
        y101,
        num_classes=101,
        head_sem_status="DOCUMENTED_CLASS_NAME_ID2LABEL_BIJECTION",
        root_repo_id="unit/food101_subchance_flagged",
    )
    assert flagged_sub["d_construct64_above_chance_verified"] is False
    assert (
        flagged_sub["class_support_observation"]
        == "OBSERVED_NON_CONSTANT_SUB_CHANCE_ON_64SLICE_FLAGGED"
    )
