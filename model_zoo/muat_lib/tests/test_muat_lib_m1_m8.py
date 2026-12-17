"""Unit tests & <1s Wave-5 finite falsifiers for modular M1-M8 library & harness."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from model_zoo.muat_lib import (
    m1_sensing,
    m2_tokenization_gauge,
    m3_behavioral_atlas,
    m4_pre_edit_mri,
    m5_compilation_engine,
    m6_multi_edit_composition,
    m7_cross_tree_bridge,
    m8_scaling_metrology,
    s1r_v1_2_margin_qc,
)
from model_zoo.muat_lib.harness.billing_guard import (
    APPROVED_ALLOCATION_TRANSFERS,
    BatchReservationSpec,
    BillingCapExceededError,
    ProjectBillingGuard,
    classify_project_modal_app,
    resolve_shared_billing_registry_path,
)
from model_zoo.muat_lib.harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_table_against_json,
)


def test_m1_physical_packet_isolation_and_key_sort() -> None:
    probs = torch.tensor(
        [[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]], dtype=torch.float64
    )
    keys = [(1, 0), (0, 1), (1, 1), (0, 0)]
    pkt = m1_sensing.build_keyed_sensing_packet(probs, keys, selected_indices=[0, 1, 3])
    assert pkt.probs.shape == (3, 2)
    assert pkt.exact_queries_charged == 3
    assert pkt.sampled_draws_charged == 0
    assert pkt.canonical_keys == ((0, 0), (0, 1), (1, 0))
    assert torch.allclose(pkt.probs[0], torch.tensor([0.9, 0.1], dtype=torch.float64))


def test_m2_wave5_thm61_chunk_splitting_covariance_loss() -> None:
    x1 = torch.ones((1, 1), dtype=torch.float64)
    x2 = torch.ones((1, 1), dtype=torch.float64)
    dw_pos = torch.tensor([[2.5]], dtype=torch.float64)
    dw_neg = torch.tensor([[-2.5]], dtype=torch.float64)

    cancel = m2_tokenization_gauge.h_norm_covariance_loss_decomposition(
        [dw_pos, dw_neg], [x1, x2]
    )
    amplify = m2_tokenization_gauge.h_norm_covariance_loss_decomposition(
        [dw_pos, dw_pos], [x1, x2]
    )
    assert abs(float(cancel["raw_frobenius_sq"].item()) - 12.5) < 1e-12
    assert abs(float(amplify["raw_frobenius_sq"].item()) - 12.5) < 1e-12
    assert abs(float(cancel["chunk_diag_sq"].item()) - 12.5) < 1e-12
    assert abs(float(amplify["chunk_diag_sq"].item()) - 12.5) < 1e-12
    assert abs(float(cancel["full_h_norm_sq"].item())) < 1e-12
    assert abs(float(amplify["full_h_norm_sq"].item()) - 25.0) < 1e-12

    w = torch.randn((10, 18), dtype=torch.float64)
    for layout, c_sz in [("row", 8), ("col", 4), ("block_2d", 16), ("balanced_svd", 8)]:
        tok = m2_tokenization_gauge.tokenize_weight_matrix(
            w,
            chunk_size=c_sz,
            layout=layout,  # type: ignore[arg-type]
        )
        assert tok.tokens.shape == tok.valid_mask.shape
        assert tok.tokens.shape[1] == c_sz


def test_m2_wave5_thm65_continuous_gauges_and_balanced_lora() -> None:
    gen = torch.Generator().manual_seed(42)
    w1 = torch.randn((12, 8), generator=gen, dtype=torch.float64)
    b1 = torch.randn((12,), generator=gen, dtype=torch.float64)
    w2 = torch.randn((5, 12), generator=gen, dtype=torch.float64)
    x = torch.randn((20, 8), generator=gen, dtype=torch.float64)
    scales = torch.linspace(0.3, 3.7, 12, dtype=torch.float64)

    w1_s, b1_s, w2_s = m2_tokenization_gauge.apply_relu_positive_rescaling(
        w1, b1, w2, scales
    )
    y_orig = torch.relu(x @ w1.T + b1) @ w2.T
    y_scaled = torch.relu(x @ w1_s.T + b1_s) @ w2_s.T
    assert torch.allclose(y_orig, y_scaled, atol=1e-12)

    w1_c1, b1_c1, w2_c1 = m2_tokenization_gauge.canonical_balanced_relu_pair(w1, b1, w2)
    w1_c2, b1_c2, w2_c2 = m2_tokenization_gauge.canonical_balanced_relu_pair(
        w1_s, b1_s, w2_s
    )
    assert torch.allclose(w1_c1, w1_c2, atol=1e-11)
    assert torch.allclose(b1_c1, b1_c2, atol=1e-11)
    assert torch.allclose(w2_c1, w2_c2, atol=1e-11)

    dw = torch.randn((10, 9), generator=gen, dtype=torch.float64)
    b_bal, a_bal, s_r = m2_tokenization_gauge.canonical_balanced_lora_factors(
        dw, rank=4
    )
    assert torch.allclose(b_bal.T @ b_bal, torch.diag(s_r), atol=1e-11)
    assert torch.allclose(a_bal @ a_bal.T, torch.diag(s_r), atol=1e-11)

    # Unbalanced LoRA factor averaging distortion 1 + (s - 1)^2 / (4s)
    s_vec = torch.tensor([3.0, 0.5, 2.0, 4.0], dtype=torch.float64)
    b_unbal = b_bal * s_vec.unsqueeze(0)
    a_unbal = a_bal / s_vec.unsqueeze(1)
    assert torch.allclose(b_unbal @ a_unbal, b_bal @ a_bal, atol=1e-12)
    merged_unbal = (0.5 * (b_bal + b_unbal)) @ (0.5 * (a_bal + a_unbal))
    expected_mult = 1.0 + ((s_vec - 1.0) ** 2) / (4.0 * s_vec)
    expected_mat = (b_bal * expected_mult.unsqueeze(0)) @ a_bal
    assert torch.allclose(merged_unbal, expected_mat, atol=1e-12)


def test_m3_m7_wave5_thm62_whitened_pca_and_cross_tree_anchor_bridge() -> None:
    gen = torch.Generator().manual_seed(7)
    cal_x = torch.randn((40, 24), generator=gen, dtype=torch.float64)
    true_w = torch.randn((24, 2), generator=gen, dtype=torch.float64)
    cal_z = cal_x @ true_w
    chart = m3_behavioral_atlas.fit_whitened_pca_ridge_chart(
        cal_x, cal_z, n_components=12, ridge_alpha=1e-6
    )
    preds = m3_behavioral_atlas.predict_whitened_pca_ridge_chart(chart, cal_x[:5])
    assert preds.shape == (5, 2)

    card_add, _ = m3_behavioral_atlas.locate_sorted_distance_gap_cluster(
        torch.tensor([0.01, 0.02, 0.45, 0.48]), mode="additive"
    )
    assert card_add == 2

    # Cross-tree orthogonal gauge recovery via k=d anchors
    d_hid, d_in = 8, 10
    w1_a = torch.randn((d_hid, d_in), generator=gen, dtype=torch.float64)
    q_orth, _ = torch.linalg.qr(
        torch.randn((d_hid, d_hid), generator=gen, dtype=torch.float64)
    )
    w1_b = q_orth @ w1_a
    x_anc = torch.randn((12, d_in), generator=gen, dtype=torch.float64)
    h_a = x_anc @ w1_a.T
    h_b = x_anc @ w1_b.T
    bridge = m7_cross_tree_bridge.fit_orthogonal_procrustes_bridge(h_a, h_b)
    w1_aligned = m7_cross_tree_bridge.align_cross_tree_weight_matrix(w1_b, bridge)
    assert torch.allclose(w1_aligned, w1_a, atol=1e-10)


def test_m4_m5_wave5_thm63_64_dual_ridge_width_cloning_and_alphaedit() -> None:
    gen = torch.Generator().manual_seed(99)
    h = torch.randn((32, 48), generator=gen, dtype=torch.float64)
    dy = torch.randn((32, 6), generator=gen, dtype=torch.float64)

    dual = m5_compilation_engine.solve_dual_gram_ridge_head(
        h, dy, base_feature_ridge=0.35, bias_ridge=0.35
    )
    primal = m5_compilation_engine.solve_primal_ridge_head(
        h, dy, base_feature_ridge=0.35, bias_ridge=0.35
    )
    assert torch.allclose(dual.delta_weight, primal.delta_weight, atol=1e-12)
    assert torch.allclose(dual.delta_bias, primal.delta_bias, atol=1e-12)

    # 3x feature clone: k*lambda_0 with fixed bias ridge 0.35 preserves exact logit shift
    h_clone3 = torch.cat([h, h, h], dim=1)
    h_test = torch.randn((10, 48), generator=gen, dtype=torch.float64)
    h_test_clone3 = torch.cat([h_test, h_test, h_test], dim=1)

    dual_scaled = m5_compilation_engine.solve_dual_gram_ridge_head(
        h_clone3, dy, base_feature_ridge=0.35, bias_ridge=0.35, width_clone_factor=3.0
    )
    dual_unscaled = m5_compilation_engine.solve_dual_gram_ridge_head(
        h_clone3, dy, base_feature_ridge=0.35, bias_ridge=0.35, width_clone_factor=1.0
    )
    shift_base = h_test @ dual.delta_weight.T + dual.delta_bias
    shift_scaled = h_test_clone3 @ dual_scaled.delta_weight.T + dual_scaled.delta_bias
    shift_unscaled = (
        h_test_clone3 @ dual_unscaled.delta_weight.T + dual_unscaled.delta_bias
    )
    assert torch.allclose(shift_base, shift_scaled, atol=1e-12)
    assert float((shift_base - shift_unscaled).abs().max().item()) > 1e-2

    # AlphaEdit nullspace protection & p + B > d capacity wall
    h_prot = torch.eye(6, dtype=torch.float64)[:4]  # p = 4 in d = 6
    h_tgt_ok = torch.eye(6, dtype=torch.float64)[4:6]  # B = 2 -> p + B == 6 <= d
    y_tgt_ok = torch.tensor([[1.5], [-2.0]], dtype=torch.float64)
    dw_ok, _ = m5_compilation_engine.solve_alphaedit_nullspace_update(
        h_tgt_ok, y_tgt_ok, h_prot, ridge=1e-10
    )
    assert float((h_prot @ dw_ok.T).abs().max().item()) < 1e-12
    assert torch.allclose(h_tgt_ok @ dw_ok.T, y_tgt_ok, atol=1e-8)

    mri = m4_pre_edit_mri.run_pre_edit_mri(h_tgt_ok, h_prot, y_tgt_ok)
    assert mri.max_subspace_cosine < 1e-12
    assert mri.nullspace_available_dim == 2


def test_m6_g9_source_disagreement_denominator_and_boundary_cases() -> None:
    # Wave-4 / S1 collapse regression: 600 source disagreements, edit retains 100 & collapses 500
    src_a = torch.zeros(600, dtype=torch.long)
    src_b = torch.ones(600, dtype=torch.long)
    ed_a = torch.zeros(600, dtype=torch.long)
    ed_b = torch.cat(
        [torch.ones(100, dtype=torch.long), torch.zeros(500, dtype=torch.long)]
    )
    res_collapse = m6_multi_edit_composition.score_source_anchored_sibling_retention(
        edited_pair_preds=[(ed_a, ed_b)] * 4,
        source_pair_preds=[(src_a, src_b)] * 4,
    )
    assert abs(res_collapse.mean_retention - (1.0 / 6.0)) < 1e-9
    assert not res_collapse.passed_g9

    # Coverage boundary: 3/8 qualifying pairs (< 50%) must FAIL even with perfect retention 1.0
    no_dis = (torch.zeros(600, dtype=torch.long), torch.zeros(600, dtype=torch.long))
    res_low_cov = m6_multi_edit_composition.score_source_anchored_sibling_retention(
        edited_pair_preds=[(src_a, src_b)] * 3 + [no_dis] * 5,
        source_pair_preds=[(src_a, src_b)] * 3 + [no_dis] * 5,
    )
    assert res_low_cov.mean_retention == 1.0
    assert not res_low_cov.passed_coverage_ge_50pct
    assert not res_low_cov.passed_g9


def test_m8_grouped_kl_chain_rule_and_unbiased_brier() -> None:
    p = torch.tensor([[0.35, 0.15, 0.25, 0.25]], dtype=torch.float64)
    q = torch.tensor([[0.15, 0.35, 0.40, 0.10]], dtype=torch.float64)
    dec = m8_scaling_metrology.hierarchical_grouped_loss_decomposition(
        p, q, groups=[[0, 1], [2, 3]]
    )
    assert abs(dec.coarse_group_tv) < 1e-15
    assert abs(dec.coarse_group_kl_nats) < 1e-15
    assert (
        abs(
            dec.forward_kl_nats
            - (dec.coarse_group_kl_nats + dec.within_group_conditional_kl_nats)
        )
        < 1e-14
    )

    # Calibrated binary coin p = q = (0.5, 0.5) over symmetric R=2 outcomes -> exact 0 mean excess
    counts = torch.tensor([[2, 0], [1, 1], [1, 1], [0, 2]], dtype=torch.float64)
    q_half = torch.full((4, 2), 0.5, dtype=torch.float64)
    unbiased = m8_scaling_metrology.unbiased_histogram_excess_brier(counts, q_half)
    assert abs(unbiased) < 1e-15
    assert (
        m8_scaling_metrology.compute_matched_unit_crossover_t_star(
            10.0, 1.0, 0.0, 2.0, quality_matched=False, same_cost_unit=True
        )
        is None
    )


def test_harness_billing_guard_and_json_report_gen(tmp_path: Path) -> None:
    reg_path = tmp_path / "billing_registry.json"
    guard = ProjectBillingGuard(
        reg_path, global_project_cap_usd=50.0, historical_closed_spend_usd=17.646122
    )
    spec = BatchReservationSpec(
        study_id="S2_DEV",
        stage="cold_sentinel",
        decorated_timeout_sec=480,
        n_workers=2,
        rate_usd_per_hr=1.15,
    )
    with pytest.raises(ValueError, match="Reservation timeout"):
        guard.reserve_batch(spec, study_subcap_usd=2.50, actual_worker_timeout_sec=900)

    eid = guard.reserve_batch(
        spec, study_subcap_usd=2.50, actual_worker_timeout_sec=480, app_id="ap-test1"
    )
    guard.finalize_batch(eid, succeeded=False, error_summary="Simulated QC hold")
    data = guard.load_registry()
    # Failed batch retains full upper-bound reservation ($0.325833)
    assert abs(guard.compute_effective_spend(data, study_id="S2_DEV") - 0.325833) < 1e-6

    with pytest.raises(BillingCapExceededError):
        guard.reserve_batch(
            BatchReservationSpec("S2_DEV", "too_big", 3600, 3, 1.15),
            study_subcap_usd=2.50,
            actual_worker_timeout_sec=3600,
        )

    records = [
        {"arm": "dual_gram", "metrics": {"kl": 0.01985, "pass": True}},
        {"arm": "alphaedit", "metrics": {"kl": 0.02410, "pass": False}},
    ]
    cols = [
        JsonBoundColumn("Arm", "arm", "`{}`"),
        JsonBoundColumn("Target KL", "metrics.kl", "{:.4f}"),
        JsonBoundColumn("Gate", "metrics.pass"),
    ]
    md = render_json_bound_markdown_table(records, cols)
    ver = verify_markdown_table_against_json(md, records, cols)
    assert ver == {"rows_verified": 2, "cells_verified": 6}
    tampered = md.replace("0.0198", "0.0999")
    with pytest.raises(ValueError, match="Table mismatch"):
        verify_markdown_table_against_json(tampered, records, cols)


def test_billing_guard_same_app_max_settled_vs_sum_local_and_classifier(
    tmp_path: Path,
) -> None:
    reg_path = tmp_path / "shared_billing_registry.json"
    lock_path = tmp_path / "shared_billing_registry.json.lock"
    guard = ProjectBillingGuard(
        reg_path,
        global_project_cap_usd=50.0,
        historical_closed_spend_usd=10.0,
        lock_path=lock_path,
    )
    # Public fixture: $0.40 + $0.30 reserved and $0.10 provisionally settled under one app ID
    # must reconcile max(0.10, 0.40 + 0.30) == 0.70 (NOT 0.10!).
    fixture = {
        "schema_version": "muat_shared_billing_registry_v2",
        "global_project_cap_usd": 50.0,
        "historical_closed_spend_usd": 10.0,
        "study_subcaps_usd": {"S2_DEV": 2.50},
        "provider_settled_apps": {
            "ap-shared-1": {
                "cost_usd": 0.10,
                "description": "muat-zoo1-s2-runner",
                "study_id": "S2_DEV",
            }
        },
        "entries": [
            {
                "app_id": "ap-shared-1",
                "entry_id": "e1",
                "reserved_upper_bound_usd": 0.40,
                "status": "RESERVED",
                "study_id": "S2_DEV",
            },
            {
                "app_id": "ap-shared-1",
                "entry_id": "e2",
                "reserved_upper_bound_usd": 0.30,
                "status": "RESERVED",
                "study_id": "S2_DEV",
            },
            {
                "app_id": "",
                "entry_id": "e3_unattrib_1",
                "reserved_upper_bound_usd": 0.15,
                "status": "RESERVED",
                "study_id": "S2_DEV",
            },
            {
                "app_id": "",
                "entry_id": "e4_unattrib_2",
                "reserved_upper_bound_usd": 0.25,
                "status": "RESERVED",
                "study_id": "S2_DEV",
            },
        ],
    }
    guard.save_registry(fixture)
    assert lock_path.exists()
    loaded = guard.load_registry()
    # 0.70 (shared app max(0.10, 0.40+0.30)) + 0.15 + 0.25 (unattributed) == 1.10
    assert abs(guard.compute_effective_spend(loaded, study_id="S2_DEV") - 1.10) < 1e-6
    assert abs(guard.compute_effective_spend(loaded, study_id=None) - 11.10) < 1e-6

    # Once provider settlement rises to $0.85 > $0.70, max(0.85, 0.70) == 0.85 -> 1.25
    updated = guard.record_settled_provider_apps(
        {"ap-shared-1": {"cost_usd": 0.85, "study_id": "S2_DEV"}}
    )
    assert abs(guard.compute_effective_spend(updated, study_id="S2_DEV") - 1.25) < 1e-6

    # Verify classifier covers generic Lean, ablation lane, and explicit external review apps
    assert (
        classify_project_modal_app("ap-231GNefmvoE9WyOIItBXR6", "custom")
        == "lean_waves"
    )
    assert (
        classify_project_modal_app("ap-xyz", "muat-lean-wave-verifier") == "lean_waves"
    )
    assert classify_project_modal_app("ap-xyz", "muat-ablation-lane") == "ablation_lane"
    assert classify_project_modal_app("ap-tnvX23nyozFcSBEZ0EgjXB", "review") == "s1r"
    assert classify_project_modal_app("ap-mSA5ZM8syAaRcclNhNJ1rm", "review") == "s1r"
    assert classify_project_modal_app("ap-siTihGqMVk7R8kh052lRvn", "review") == "s1r"
    assert classify_project_modal_app("ap-bGNhLwHKvLTtaeEu96d54Z", "review") == "s1r"
    assert classify_project_modal_app("ap-gf5QjyiH6SWMER6heYrZ1i", "review") == "s1r"
    assert classify_project_modal_app("ap-4DgOqxlLzwFmWNLSuqX1f8", "review") == "s1r"
    assert classify_project_modal_app("ap-HtO6YUIcw2bzIjBITNiXna", "review") == "s1r"
    assert classify_project_modal_app("ap-B1phO8R3hX3kszKoYPusX3", "review") == "s1r"
    assert classify_project_modal_app("ap-AUYCLonCAiSvEs2XADZeSX", "review") == "s1r"
    assert classify_project_modal_app("ap-o2y73vdqIJ12WMuQpnimIu", "review") == "s1r"
    assert classify_project_modal_app("ap-6bcgdGyO5wHWficO9cpKgh", "review") == "s1r"
    assert (
        classify_project_modal_app("ap-OSEvZTVznqmXxlOF4DSjOE", "review")
        == "lean_waves"
    )
    assert (
        classify_project_modal_app("ap-ITe4TfScU43sfXaR1FeM0k", "review")
        == "lean_waves"
    )
    assert (
        classify_project_modal_app("ap-d1WjwgPhgIlV1uL4RCkUcc", "review")
        == "lean_waves"
    )
    assert (
        classify_project_modal_app("ap-1GwKCk0nRwpjUvQqkcANih", "review")
        == "lean_waves"
    )
    assert (
        classify_project_modal_app("ap-vrZBfgnBuuKu0ev1ztANnA", "review")
        == "ablation_lane"
    )
    assert (
        classify_project_modal_app("ap-xiqhB56nyesDgJA07pPZ2W", "review")
        == "ablation_lane"
    )
    assert (
        classify_project_modal_app("ap-dL5vTNknKo7OYfxyY33a6n", "review")
        == "ablation_lane"
    )
    assert (
        classify_project_modal_app("ap-zABGyHDrZvTyaqRbj0iERV", "review")
        == "ablation_lane"
    )
    assert (
        classify_project_modal_app("ap-census", "muat-real-hf-zoo-cpu-census")
        == "real_zoo_census"
    )
    assert (
        classify_project_modal_app("ap-1M9m60A2pVHjo1KT1rmRki", "custom")
        == "docs_infra"
    )
    assert (
        classify_project_modal_app("ap-new", "muat-related-works-library-builder")
        == "docs_infra"
    )

    # Verify idempotent historical study ledger import & $0.25 contingency allocation metadata
    fake_repo = tmp_path / "fake_repo"
    m6_dir = fake_repo / "milestones/06_empirical_and_open_llms"
    m6_dir.mkdir(parents=True)
    (m6_dir / "zoo1_s1r_billing_ledger.json").write_text(
        '{"entries": [{"app_id": "ap-s1r-1", "entry_id": "s1r_e1", '
        '"metered_upper_usd": 0.25, "reserved_upper_bound_usd": 0.50, '
        '"status": "COMPLETED_LOCAL"}]}\n',
        encoding="utf-8",
    )
    imp_guard = ProjectBillingGuard(tmp_path / "imp_reg.json")
    d1 = imp_guard.import_historical_study_ledgers(fake_repo)
    d2 = imp_guard.import_historical_study_ledgers(fake_repo)
    assert len(d1["entries"]) == 1 and len(d2["entries"]) == 1
    assert d2["study_subcaps_usd"]["s1r"] == 4.75
    assert d2["study_subcaps_usd"]["ablation_lane"] == 3.75
    assert d2["study_subcaps_usd"]["real_hf_pilot"] == 5.55
    assert d1["allocation_transfers"] == APPROVED_ALLOCATION_TRANSFERS
    assert d2["allocation_transfers"] == d1["allocation_transfers"]
    env_reg = tmp_path / "env_shared_reg.json"
    monkey_env_prev = sys.modules["os"].environ.get(
        "MUAT_AUTHORITATIVE_BILLING_REGISTRY"
    )
    try:
        sys.modules["os"].environ["MUAT_AUTHORITATIVE_BILLING_REGISTRY"] = str(env_reg)
        assert resolve_shared_billing_registry_path(fake_repo) == env_reg.resolve()
    finally:
        if monkey_env_prev is None:
            sys.modules["os"].environ.pop("MUAT_AUTHORITATIVE_BILLING_REGISTRY", None)
        else:
            sys.modules["os"].environ["MUAT_AUTHORITATIVE_BILLING_REGISTRY"] = (
                monkey_env_prev
            )


def test_s1r_v1_2_margin_aware_qc_exact_passes_and_hedge_swap_fails() -> None:
    import numpy as np

    rng = np.random.default_rng(20261210)
    seqs = rng.integers(8, 20, size=(400, 12), dtype=np.int64)
    comp = ((seqs[:, 4] + seqs[:, 5] + seqs[:, 6]) & 1).astype(np.int64)
    is_sib = (comp == 1) & (((seqs[:, 4] + seqs[:, 6]) & 7) == 0)
    m_ord = (comp == 1) & (~is_sib)
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)

    # Construct v = 0.00 near-tie target (p_hedge=0.50, p_fact=0.47, m_8=0.03) & v = 0.25 target
    p_v00 = np.full((400, 8), 0.005, dtype=np.float64)
    for i in range(400):
        if comp[i] == 0:
            p_v00[i] = np.array([0.35, 0.15, 0.325, 0.0, 0.0, 0.125, 0.025, 0.025])
        elif is_sib[i]:
            p_v00[i] = 0.015
            p_v00[i, 6 + (seqs[i, 5] & 1)] = 0.895
        else:
            p_v00[i, 5] = 0.50
            p_v00[i, fact_ans[i]] = 0.47

    p_v025 = p_v00.copy()
    for i in np.nonzero(m_ord)[0]:
        p_v025[i, 5] = 0.395
        p_v025[i, fact_ans[i]] = 0.575

    res = s1r_v1_2_margin_qc.run_public_synthetic_v1_2_margin_falsifiers(
        seqs, p_v00, p_v025
    )
    assert res["exact_teacher_v00"]["qualified_v1_2"] is True
    assert res["systematic_0p50_0p47_hedge_fact_swap_v00"]["qualified_v1_2"] is False
    assert (
        res["systematic_0p50_0p47_hedge_fact_swap_v00"][
            "ordinary_factual_d_pres_nonsib"
        ]["near_tie_mean_decision_regret"]
        == 0.03
    )


def test_s1r_v1_2_transport_shim_mini_fixture_end_to_end(tmp_path: Path) -> None:
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch
    from model_zoo.muat_lib.s1r_v1_2_transport_shim import score_s1r_v1_2_rung_on_split

    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    mini_blks = {"S1R_dev_val_s1_tf_34k_blk00", "S1R_dev_val_s1_gru_35k_blk00"}
    mini_man = {
        **manifest,
        "independent_blocks": [
            b
            for b in manifest["independent_blocks"]
            if b["cluster_block_id"] in mini_blks
        ],
        "subjects": [
            s for s in manifest["subjects"] if s["cluster_block_id"] in mini_blks
        ],
    }
    for s in mini_man["subjects"]:
        torch.manual_seed(int(s["lineage_seed"]))
        m = build_s_rung_arch(s["arch_id"])
        torch.save({"state_dict": m.state_dict()}, tmp_path / f"{s['subject_id']}.pt")

    ev_mini = pools["D_eval_dev_seqs"].reshape(384, 8, 12)[::16].reshape(-1, 12)
    res = score_s1r_v1_2_rung_on_split(
        split_name="dev_val",
        manifest=mini_man,
        ckpt_root=tmp_path,
        pools=pools,
        eval_seqs=ev_mini,
        device="cpu",
        direct_steps=2,
        measured_offline_teacher_gpu_ms_per_ckpt=31180.0,
    )
    assert len(res["arms"]) == 20
    addon = res["scaling_law_measurement_contract_v1_1"]
    assert (
        addon["contract_version"]
        == "SCALING_LAW_MEASUREMENT_CONTRACT_v1.2_PARITY_VERIFIED"
    )
    assert addon["coord_encoder_ridge_used"] == 0.5
    for meth_k, p_chk in addon["canonical_gate_scorer_parity_checks"].items():
        assert p_chk["max_abs_diff_vs_canonical_gate_scorer"] <= 2e-6, (meth_k, p_chk)
    clone_sum = addon["width_clone_and_dual_gram_diagnostics_summary"]
    assert clone_sum["n_checked_distinct_source_models"] == 4
    assert clone_sum["by_architecture"]["s1_gru_35k"]["n_distinct_source_models"] == 2
    assert clone_sum["by_architecture"]["s1_tf_34k"]["n_distinct_source_models"] == 2
    assert (
        addon["matched_access_arm6_economics"][
            "save_reload_verifications_per_command_both_sides"
        ]
        == 1
    )
    decomp = addon["stage1_vs_stage2_penc_corner_decomposition"][
        "summary_by_arch_and_pooled"
    ]
    assert set(decomp.keys()) == {"s1_gru_35k", "s1_tf_34k", "pooled_all_episodes"}
    assert len(addon["granular_per_block_scaling_contract_rows"]) > 20
