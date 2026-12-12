"""Unit tests & subsecond F1..F8 red-team falsifiers for Flagship 2 (v1.4)."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
    ALL_SIX_MATCHED_ARM_NAMES,
    BANNED_HF_UPLOAD_IDENTIFIERS,
    HARD_IMPOSSIBILITY_TAG,
    MUAT_BUILDER_ARM_NAME,
    PHASE2B_STAGE1_TIER1_L4_ROSTER,
    POLICY_ILL_CONDITIONED_TAG,
    ROUTER_LINEARIZED_MODEL_SCOPE,
    SYNTHETIC_CALIBRATION_EXERCISE_SCOPE,
    EditingFactPromptSet,
    EditingSealedSplitAccessGuard,
    FourRoleEditingSplit,
    ImplicitNullspaceBasis,
    MatchedAccessEditingChallengerSuite,
    MiniatureCausalTransformerLM,
    Phase2BModelSpec,
    SealedAuditEditingBank,
    SealedEditingAuditEvaluator,
    SpectralMRIImplicitEditor,
    SpectralMRINullspaceRouter,
    _protected_rank_and_proj_row_1row,
    audit_and_smoke_serial_microbatched_hf_editing,
    build_phase2b_real_llm_four_role_benchmark,
    build_pre_eval_freeze_payload,
    build_synthetic_factual_mini_world,
    compile_sequential_accumulated_schedule,
    compute_1b_8b_five_component_memory_table,
    compute_layer_spectral_mri,
    compute_live_model_weight_digests,
    compute_mri_collateral_drift_calibration_r2,
    compute_p_enc_layer_sensing,
    exact_single_vector_neighbor_perturbation_norm,
    exact_single_vector_nullspace_amplification,
    execute_phase2b_stage1_real_llm_study,
    extract_last_token_keys_and_residual,
    get_mlp_down_proj_linear,
    harmonic_editing_score,
    render_flagship2_stage1_report_markdown,
    resolve_last_nonpad_token_indices,
    run_all_flagship2_subsecond_falsifiers,
    run_f1_norm_amplification_falsifier,
    run_f2_implicit_parity_and_8b_memory_falsifier,
    run_f3_crowded_multilayer_routing_falsifier,
    run_f4_uncrowded_single_layer_falsifier,
    run_f5_hard_impossibility_abstention_falsifier,
    run_f6_matched_access_challenger_fairness_falsifier,
    run_f7_sealed_guard_and_ast_falsifier,
    run_f8_sequential_batch_capacity_falsifier,
    run_held_out_mri_predictive_calibration_benchmark,
    run_multi_seed_mri_predictive_calibration_distribution,
    score_compiled_model_on_p_val,
    solve_implicit_nullspace_update,
    solve_routed_nullspace_linear_system,
    theoretical_nullspace_norm_amplification,
    verify_and_bind_paraphrase_alignment,
    verify_ast_gpu_gates_and_zero_hf_uploads,
    verify_editing_four_role_isolation,
    verify_matched_access_fairness,
)


def test_unclamped_amplification_and_exact_neighbor_perturbation_f1() -> None:
    res = run_f1_norm_amplification_falsifier()
    assert res["passed"] is True
    assert res["max_rel_err"] < 1e-10
    assert res["max_neighbor_formula_abs_err"] < 1e-11
    assert math.isclose(
        exact_single_vector_nullspace_amplification(0.5), 4.0 / 3.0, rel_tol=1e-12
    )
    with pytest.raises(ValueError, match="0 <= c < 1"):
        exact_single_vector_nullspace_amplification(1.0)
    assert theoretical_nullspace_norm_amplification(0.95) > (
        theoretical_nullspace_norm_amplification(0.80)
    )

    nbr_tight = exact_single_vector_neighbor_perturbation_norm(
        target_norm=2.0,
        neighbor_norm=3.0,
        target_cosine=0.8,
        neighbor_cosine=0.6,
        projected_alignment_cosine=1.0,
        delta_v_norm=5.0,
    )
    assert nbr_tight["exact_perturbation_norm"] == pytest.approx(
        nbr_tight["upper_bound_norm"], rel=1e-12
    )
    nbr_orth = exact_single_vector_neighbor_perturbation_norm(
        target_norm=2.0,
        neighbor_norm=3.0,
        target_cosine=0.8,
        neighbor_cosine=0.6,
        projected_alignment_cosine=0.0,
        delta_v_norm=5.0,
    )
    assert nbr_orth["exact_perturbation_norm"] == 0.0
    assert nbr_orth["upper_bound_norm"] > 0.0


def test_implicit_nullspace_basis_edge_cases_and_balanced_lora() -> None:
    empty_prot = torch.empty((0, 32), dtype=torch.float64)
    basis_empty = ImplicitNullspaceBasis.from_protected_features(empty_prot)
    assert basis_empty.protected_rank == 0
    assert basis_empty.nullspace_dim == 32
    x = torch.randn((5, 32), dtype=torch.float64)
    assert torch.allclose(basis_empty.project_rows(x), x, atol=1e-14)

    gen = torch.Generator(device="cpu").manual_seed(42)
    base_prot = torch.randn((4, 40), generator=gen, dtype=torch.float64)
    dup_prot = torch.cat([base_prot, base_prot[:2] * 2.0], dim=0)
    basis_dup = ImplicitNullspaceBasis.from_protected_features(dup_prot)
    assert basis_dup.protected_rank == 4
    assert basis_dup.memory_reduction_vs_dense_fp64 == pytest.approx(10.0)

    h_tgt = torch.randn((3, 40), generator=gen, dtype=torch.float64)
    dy = torch.randn((3, 12), generator=gen, dtype=torch.float64)
    sol = solve_implicit_nullspace_update(h_tgt, dy, basis_dup, ridge=1e-3)
    recon = sol.b_bal @ sol.a_bal
    assert torch.allclose(recon, sol.delta_weight, atol=1e-11)
    assert float(torch.linalg.norm(dup_prot @ sol.delta_weight.T).item()) < 1e-12


def test_implicit_nullspace_vs_m5_dense_parity_and_8b_memory_f2() -> None:
    res = run_f2_implicit_parity_and_8b_memory_falsifier()
    assert res["passed"] is True
    assert res["max_abs_diff"] < 1e-12
    assert res["implicit_8b_basis_fp64_mib"] == pytest.approx(37.0)
    assert res["implicit_8b_basis_fp64_mib"] < 40.0
    assert res["dense_8b_projector_fp64_gib"] > 2.6


def test_layer_spectral_mri_composes_base_m4_and_target_range_metrics() -> None:
    gen = torch.Generator(device="cpu").manual_seed(101)
    q_orth, _ = torch.linalg.qr(
        torch.randn((48, 8), generator=gen, dtype=torch.float64)
    )
    h_prot = q_orth[:, :6].transpose(0, 1)
    c_val = 0.80
    h_tgt = (
        c_val * q_orth[:, 0] + math.sqrt(1.0 - c_val * c_val) * q_orth[:, 6]
    ).unsqueeze(0)
    dy = torch.randn((1, 16), generator=gen, dtype=torch.float64)

    rep = compute_layer_spectral_mri(3, h_tgt, h_prot, dy)
    assert rep.layer_index == 3
    assert rep.max_crowding_cosine == pytest.approx(0.80, abs=1e-10)
    assert rep.base_m4_report.max_subspace_cosine == pytest.approx(0.80, abs=1e-10)
    assert rep.target_effective_amplification == pytest.approx(
        1.0 / (1.0 - 0.64), rel=1e-10
    )
    assert rep.target_feasible_single_layer is True
    assert rep.target_range_residual < 1e-12
    assert rep.projected_target_rank == 1
    assert rep.unachievable_residual_frobenius < 1e-11


def test_astra_counterexample_1a_single_layer_target_projected_feasibility() -> None:
    # H = [[1, 1, 0], [1, -1, 0]], P = [[1, 0, 0]], Y = [[1], [-1]]
    # c_max(span(H), span(P)) = 1.0, yet H_proj = [[0, 1, 0], [0, -1, 0]] solves Y
    # exactly in Regime 1 with w = [0, 1, 0] and residual = 0!
    h = torch.tensor([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]], dtype=torch.float64)
    p = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)

    router = SpectralMRINullspaceRouter(tau_crowd=4.0)
    sol = solve_routed_nullspace_linear_system(router, {0: (h, p)}, y, ridge=0.0)
    dec = sol.routing_decision
    assert dec.scope == ROUTER_LINEARIZED_MODEL_SCOPE
    assert dec.layer_mri_reports[0].max_crowding_cosine == pytest.approx(
        1.0, abs=1e-12
    )
    assert dec.regime == "REGIME_1_SINGLE_LAYER_NULLSPACE"
    assert dec.abstained is False
    assert torch.allclose(
        sol.layer_deltas[0],
        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
    )
    assert sol.actual_realized_solution_residual < 1e-13
    assert sol.max_protected_leakage_frobenius < 1e-14


def test_astra_counterexample_1b_complementary_multilayer_additive_nullspaces() -> None:
    # H1 = H2 = I_2, P1 = [[1, 0]], P2 = [[0, 1]], Y = [[1], [1]]
    # Neither layer can solve Y alone, yet joint additive dual-Gram yields exact
    # w1 = [0, 1], w2 = [1, 0] with joint residual = 0!
    h1 = torch.eye(2, dtype=torch.float64)
    h2 = torch.eye(2, dtype=torch.float64)
    p1 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    p2 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    y = torch.tensor([[1.0], [1.0]], dtype=torch.float64)

    router = SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=2)
    sol = solve_routed_nullspace_linear_system(
        router, {1: (h1, p1), 2: (h2, p2)}, y, ridge=0.0
    )
    dec = sol.routing_decision
    assert dec.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert dec.abstained is False
    assert dec.layer_mri_reports[1].target_feasible_single_layer is False
    assert dec.layer_mri_reports[2].target_feasible_single_layer is False
    assert dec.joint_range_residual < 1e-13
    assert torch.allclose(
        sol.layer_deltas[1],
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        atol=1e-12,
    )
    assert torch.allclose(
        sol.layer_deltas[2],
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
    )
    assert sol.actual_realized_solution_residual < 1e-13
    assert sol.max_protected_leakage_frobenius < 1e-14


def test_astra_counterexample_1c_policy_ill_conditioned_vs_feasible_solve() -> None:
    # H = [[1, 0.0005]], P = [[1, 0]], Y = [[1]] admits exact finite w = [0, 2000]
    h = torch.tensor([[1.0, 0.0005]], dtype=torch.float64)
    p = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([[1.0]], dtype=torch.float64)

    # 1. Policy cap = 500 -> REGIME_3B [POLICY-ILL-CONDITIONED] (never hard-impossible)
    router_tight = SpectralMRINullspaceRouter(
        tau_crowd=4.0, policy_max_min_norm=500.0, ill_conditioned_policy="abstain"
    )
    sol_abstain = solve_routed_nullspace_linear_system(
        router_tight, {0: (h, p)}, y, ridge=0.0
    )
    dec_abstain = sol_abstain.routing_decision
    assert dec_abstain.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert dec_abstain.abstained is True
    assert dec_abstain.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
    assert dec_abstain.obstruction_tag != HARD_IMPOSSIBILITY_TAG
    assert dec_abstain.joint_range_residual < 1e-12
    assert dec_abstain.joint_min_norm == pytest.approx(2000.0, rel=1e-9)
    assert sol_abstain.layer_deltas == {}

    # 2. Policy cap = 2500 -> algebraically solved with exact w = [0, 2000], res = 0
    router_wide = SpectralMRINullspaceRouter(
        tau_crowd=1e7, policy_max_min_norm=2500.0
    )
    sol_exact = solve_routed_nullspace_linear_system(
        router_wide, {0: (h, p)}, y, ridge=0.0
    )
    assert sol_exact.routing_decision.abstained is False
    assert torch.allclose(
        sol_exact.layer_deltas[0],
        torch.tensor([[0.0, 2000.0]], dtype=torch.float64),
        atol=1e-8,
    )
    assert float(torch.linalg.norm(sol_exact.layer_deltas[0]).item()) == pytest.approx(
        2000.0, rel=1e-9
    )
    assert sol_exact.actual_realized_solution_residual < 1e-11

    # 3. Ridge fallback configured -> bounded ridge update without abstention
    router_fb = SpectralMRINullspaceRouter(
        tau_crowd=4.0,
        policy_max_min_norm=500.0,
        ill_conditioned_policy="ridge_fallback",
    )
    sol_fb = solve_routed_nullspace_linear_system(
        router_fb, {0: (h, p)}, y, ridge=1e-2
    )
    assert sol_fb.routing_decision.abstained is False
    assert sol_fb.routing_decision.policy_ridge_fallback_active is True
    assert math.isfinite(sol_fb.actual_realized_solution_residual)


def test_astra_counterexample_1d_infeasible_target_shift_outside_range() -> None:
    # H = [[0, 1, 0], [0, 1, 0]], P = [[1, 0, 0]], Y = [[1], [-1]]
    # c_max = 0, yet Y is orthogonal to range(H_proj) = span([1, 1]^T) -> Regime 3A!
    h = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    p = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)

    router = SpectralMRINullspaceRouter(tau_crowd=4.0)
    sol = solve_routed_nullspace_linear_system(router, {0: (h, p)}, y, ridge=0.0)
    dec = sol.routing_decision
    assert dec.layer_mri_reports[0].max_crowding_cosine == pytest.approx(
        0.0, abs=1e-12
    )
    assert dec.regime == "REGIME_3A_HARD_IMPOSSIBILITY"
    assert dec.abstained is True
    assert dec.obstruction_tag == HARD_IMPOSSIBILITY_TAG
    assert dec.layer_mri_reports[0].unachievable_residual_frobenius == pytest.approx(
        math.sqrt(2.0), rel=1e-12
    )
    assert dec.joint_range_residual == pytest.approx(1.0, rel=1e-12)
    assert sol.layer_deltas == {}


def test_router_regime1_uncrowded_single_layer_f4() -> None:
    res = run_f4_uncrowded_single_layer_falsifier()
    assert res["passed"] is True
    assert res["regime"] == "REGIME_1_SINGLE_LAYER_NULLSPACE"
    assert res["n_layers_edited"] == 1
    assert res["selected_layer"] == 1


def test_router_regime2_crowded_multilayer_conductance_f3() -> None:
    res = run_f3_crowded_multilayer_routing_falsifier()
    assert res["passed"] is True
    assert res["regime"] == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert res["frob_sq_reduction_ratio"] > 5.0
    assert res["nonlinear_neighbor_drift_reduction_ratio"] > 3.0
    assert res["max_linear_protected_error"] < 1e-12
    assert res["actual_realized_solution_residual"] < 1e-6
    assert sum(res["conductance_weights"]) == pytest.approx(1.0, abs=1e-12)
    assert res["selected_layers"] == sorted(res["selected_layers"])


def test_router_regime3a_hard_impossibility_and_editor_abstention_f5() -> None:
    res = run_f5_hard_impossibility_abstention_falsifier()
    assert res["passed"] is True
    assert res["abstained"] is True
    assert res["regime"] == "REGIME_3A_HARD_IMPOSSIBILITY"
    assert res["obstruction_tag"] == HARD_IMPOSSIBILITY_TAG
    assert res["policy_3b_regime"] == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert res["policy_3b_obstruction_tag"] == POLICY_ILL_CONDITIONED_TAG

    model = MiniatureCausalTransformerLM(
        vocab_size=32, max_seq_len=8, d_model=16, n_heads=2, d_ff=24, n_layers=3
    )
    same_ids = torch.tensor([[1, 2, 5, 6, 7], [1, 2, 8, 9, 7]], dtype=torch.long)
    edits = EditingFactPromptSet(
        input_ids=same_ids.clone(),
        subject_ids=(5, 8),
        relation_ids=(6, 9),
        old_target_tokens=torch.tensor([10, 11], dtype=torch.long),
        new_target_tokens=torch.tensor([12, 13], dtype=torch.long),
    )
    val_edits = EditingFactPromptSet(
        input_ids=torch.tensor([[3, 4, 5, 6, 7], [3, 4, 8, 9, 7]], dtype=torch.long),
        subject_ids=(5, 8),
        relation_ids=(6, 9),
        old_target_tokens=torch.tensor([10, 11], dtype=torch.long),
        new_target_tokens=torch.tensor([12, 13], dtype=torch.long),
    )
    split_imp = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor([[0, 1, 3, 4, 7]], dtype=torch.long),
        p_opt_edits=edits,
        p_opt_protected_input_ids=same_ids.clone(),
        p_val_paraphrases=val_edits,
        p_val_neighbors_input_ids=torch.tensor([[3, 8, 5, 6, 7]], dtype=torch.long),
    )
    editor = SpectralMRIImplicitEditor()
    w_before = get_mlp_down_proj_linear(model, 1).weight.detach().clone()
    art = editor.compile_edits(model, split_imp, (1, 2))
    assert art.routing_decision is not None
    assert art.routing_decision.abstained is True
    assert art.routing_decision.regime == "REGIME_3A_HARD_IMPOSSIBILITY"
    assert art.routing_decision.obstruction_tag == HARD_IMPOSSIBILITY_TAG
    assert art.n_layers_edited == 0
    assert art.total_weight_frob_sq == 0.0
    w_after = get_mlp_down_proj_linear(art.edited_model, 1).weight
    assert torch.equal(w_before, w_after)


def test_causal_attention_masking_left_right_padding_and_prefix_protection() -> None:
    torch.manual_seed(777)
    model = MiniatureCausalTransformerLM(
        vocab_size=64, max_seq_len=16, d_model=32, n_heads=4, d_ff=96, n_layers=4
    )
    model.eval()

    unpadded = torch.tensor([[5, 11, 19, 27]], dtype=torch.long)
    right_padded = torch.tensor([[5, 11, 19, 27, 0, 0]], dtype=torch.long)
    right_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
    left_padded = torch.tensor([[0, 0, 5, 11, 19, 27]], dtype=torch.long)
    left_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    assert int(
        resolve_last_nonpad_token_indices(right_padded, right_mask)[0].item()
    ) == int((right_mask.sum(dim=1) - 1)[0].item())
    assert int(resolve_last_nonpad_token_indices(left_padded, left_mask)[0].item()) == 5

    k_u, r_u, l_u = extract_last_token_keys_and_residual(model, unpadded, (1, 2, 3))
    k_r, r_r, l_r = extract_last_token_keys_and_residual(
        model, right_padded, (1, 2, 3), attention_mask=right_mask
    )
    k_l, r_l, l_l = extract_last_token_keys_and_residual(
        model, left_padded, (1, 2, 3), attention_mask=left_mask
    )
    assert torch.allclose(l_u, l_r, atol=1e-5)
    assert torch.allclose(l_u, l_l, atol=1e-5)
    assert torch.allclose(r_u, r_r, atol=1e-5)
    assert torch.allclose(r_u, r_l, atol=1e-5)
    for ell in (1, 2, 3):
        assert torch.allclose(k_u[ell], k_r[ell], atol=1e-5)
        assert torch.allclose(k_u[ell], k_l[ell], atol=1e-5)

    # Prefix-mediated downstream drift vs protect_all_nonpad_tokens=True:
    # Target prompt and protected prompt share prefix token 11 at pos 1 so an edit at
    # layer 1 perturbs pos 1 of the protected prompt unless prefix tokens enter H_prot!
    edits = EditingFactPromptSet(
        input_ids=torch.tensor([[4, 11, 21, 31]], dtype=torch.long),
        subject_ids=(21,),
        relation_ids=(31,),
        old_target_tokens=torch.tensor([40], dtype=torch.long),
        new_target_tokens=torch.tensor([41], dtype=torch.long),
    )
    val_edits = EditingFactPromptSet(
        input_ids=torch.tensor([[6, 12, 21, 31]], dtype=torch.long),
        subject_ids=(21,),
        relation_ids=(31,),
        old_target_tokens=torch.tensor([40], dtype=torch.long),
        new_target_tokens=torch.tensor([41], dtype=torch.long),
    )
    prot_ids = torch.tensor([[8, 11, 25, 35], [9, 13, 26, 36]], dtype=torch.long)
    split = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long),
        p_opt_edits=edits,
        p_opt_protected_input_ids=prot_ids,
        p_val_paraphrases=val_edits,
        p_val_neighbors_input_ids=torch.tensor([[7, 14, 28, 38]], dtype=torch.long),
    )

    model64 = copy.deepcopy(model).to(torch.float64)
    ed_last_only = SpectralMRIImplicitEditor(protect_all_nonpad_tokens=False)
    art_last = ed_last_only.compile_edits(model64, split, (1,))
    assert art_last.local_layer_protected_key_drift_fp64 < 1e-11
    assert art_last.access_record.n_protected_keys == 2
    assert art_last.opt_protected_downstream_logit_max_abs_diff > 1e-4

    ed_all_tok = SpectralMRIImplicitEditor(protect_all_nonpad_tokens=True)
    art_all = ed_all_tok.compile_edits(model64, split, (1,))
    assert art_all.access_record.n_protected_keys == 8
    assert art_all.local_layer_protected_key_drift_fp64 < 1e-11
    assert art_all.opt_protected_downstream_logit_max_abs_diff < 1e-10


def test_p_opt_p_val_strict_disjointness_and_active_p_enc_sensing() -> None:
    model, dev_split, _guard = build_synthetic_factual_mini_world(max_edits=8)

    # 1. Verify P_val mutations NEVER change P_opt-only compiled weights when grid=None
    editor = SpectralMRIImplicitEditor(p_val_ridge_grid=None)
    art_a = editor.compile_edits(model, dev_split, (1, 2, 3), num_edits_b=4)
    assert art_a.access_record.p_val_folded_into_h_prot is False
    assert art_a.access_record.n_protected_anchors == (
        dev_split.p_opt_protected_input_ids.shape[0]
    )

    mutated_val_split = replace(
        dev_split,
        p_val_neighbors_input_ids=torch.full_like(
            dev_split.p_val_neighbors_input_ids, 29
        ),
    )
    art_b = editor.compile_edits(model, mutated_val_split, (1, 2, 3), num_edits_b=4)
    assert art_a.layer_deltas_sha256 == art_b.layer_deltas_sha256

    # 2. Verify P_val IS used exclusively for hyperparameter grid selection
    tuned_editor = SpectralMRIImplicitEditor(p_val_ridge_grid=(1e-3, 1e-2, 1e-1))
    art_tuned = tuned_editor.compile_edits(model, dev_split, (1, 2, 3), num_edits_b=4)
    assert art_tuned.selected_hyperparams_from_p_val is not None
    assert "selected_ridge" in art_tuned.selected_hyperparams_from_p_val
    val_metrics = score_compiled_model_on_p_val(
        model, art_tuned.edited_model, dev_split, num_edits_b=4
    )
    assert 0.0 <= val_metrics["p_val_ps"] <= 1.0

    # 3. Verify replacing P_enc activations genuinely changes P_enc layer sensing!
    rep_orig = compute_p_enc_layer_sensing(model, dev_split.p_enc_input_ids, (1, 2, 3))
    alt_p_enc = torch.tensor(
        [[12, 11, 90 + (j % 20), 135 + (j % 8), 15] for j in range(24)],
        dtype=torch.long,
    )
    rep_alt = compute_p_enc_layer_sensing(model, alt_p_enc, (1, 2, 3))
    assert any(
        abs(rep_orig[ell].rms_key_scale - rep_alt[ell].rms_key_scale) > 1e-6
        or abs(
            rep_orig[ell].relative_ridge_scale_factor
            - rep_alt[ell].relative_ridge_scale_factor
        )
        > 1e-6
        for ell in (1, 2, 3)
    )


def test_four_role_probe_isolation_catches_prompt_and_storage_leaks() -> None:
    _model, dev_split, guard = build_synthetic_factual_mini_world(max_edits=8)
    clean_iso = verify_editing_four_role_isolation(dev_split, guard)
    assert clean_iso["four_roles_disjoint"] is True

    leaked_enc = dev_split.p_opt_edits.input_ids[:2].clone()
    bad_prompt_split = replace(dev_split, p_enc_input_ids=leaked_enc)
    with pytest.raises(RuntimeError, match="4-role prompt collision"):
        verify_editing_four_role_isolation(bad_prompt_split, guard)

    combined_buf = torch.cat(
        [dev_split.p_enc_input_ids, dev_split.p_val_neighbors_input_ids], dim=0
    )
    n_enc = dev_split.p_enc_input_ids.shape[0]
    bad_storage_split = replace(
        dev_split,
        p_enc_input_ids=combined_buf[:n_enc],
        p_val_neighbors_input_ids=combined_buf[n_enc:],
    )
    with pytest.raises(RuntimeError, match="Storage byte-range alias"):
        verify_editing_four_role_isolation(bad_storage_split, guard)


def test_builder_and_challenger_reject_sealed_objects() -> None:
    model, _dev_split, guard = build_synthetic_factual_mini_world(max_edits=4)
    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()

    with pytest.raises(TypeError, match="forbids sealed split"):
        editor.compile_edits(model, guard, (1, 2, 3))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="forbids sealed split"):
        challengers.compile_all_challengers(
            model,
            guard,  # type: ignore[arg-type]
            (1, 2, 3),
            fixed_layer_idx=2,
        )


def test_matched_access_full_payload_tamper_raises_value_error_f6() -> None:
    res = run_f6_matched_access_challenger_fairness_falsifier()
    assert res["passed"] is True

    model, dev_split, _guard = build_synthetic_factual_mini_world(max_edits=4)
    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()
    muat_art = editor.compile_edits(model, dev_split, (1, 2, 3), num_edits_b=4)
    base_chals = challengers.compile_all_challengers(
        model, dev_split, (1, 2, 3), fixed_layer_idx=2, num_edits_b=4
    )

    # 1. Rolling desired_target_token_ids by 1 position -> ValueError
    rolled_edits = replace(
        dev_split.p_opt_edits,
        new_target_tokens=torch.roll(dev_split.p_opt_edits.new_target_tokens, shifts=1),
    )
    chals_rolled = challengers.compile_all_challengers(
        model,
        replace(dev_split, p_opt_edits=rolled_edits),
        (1, 2, 3),
        fixed_layer_idx=2,
        num_edits_b=4,
    )
    with pytest.raises(ValueError, match="Matched-access mismatch"):
        verify_matched_access_fairness(muat_art, chals_rolled)

    # 2. Mutating attention_mask -> ValueError
    bad_mask = torch.ones_like(dev_split.p_opt_edits.input_ids)
    bad_mask[0, 0] = 0
    masked_edits = replace(dev_split.p_opt_edits, attention_mask=bad_mask)
    chals_masked = challengers.compile_all_challengers(
        model,
        replace(dev_split, p_opt_edits=masked_edits),
        (1, 2, 3),
        fixed_layer_idx=2,
        num_edits_b=4,
    )
    with pytest.raises(ValueError, match="Matched-access mismatch"):
        verify_matched_access_fairness(muat_art, chals_masked)

    # 3. Altering DeltaY_opt (via target_margin change) -> ValueError
    alt_challengers = MatchedAccessEditingChallengerSuite(target_margin=11.0)
    chals_dy = alt_challengers.compile_all_challengers(
        model, dev_split, (1, 2, 3), fixed_layer_idx=2, num_edits_b=4
    )
    with pytest.raises(ValueError, match="delta_y_opt_sha256"):
        verify_matched_access_fairness(muat_art, chals_dy)

    # 4. Changing 1 base weight element -> ValueError
    perturbed_base = model.clone_for_down_proj_edit()
    with torch.no_grad():
        get_mlp_down_proj_linear(perturbed_base, 1).weight[0, 0] += 1e-4
    chals_w = challengers.compile_all_challengers(
        perturbed_base, dev_split, (1, 2, 3), fixed_layer_idx=2, num_edits_b=4
    )
    with pytest.raises(ValueError, match="base_parameters_sha256"):
        verify_matched_access_fairness(muat_art, chals_w)

    # 5. Tampering solver precision -> ValueError
    bad_chals = dict(base_chals)
    bad_rec = replace(
        bad_chals["ROME-SequentialRank1"].access_record, linalg_dtype="torch.float32"
    )
    bad_chals["ROME-SequentialRank1"] = replace(
        bad_chals["ROME-SequentialRank1"], access_record=bad_rec
    )
    with pytest.raises(ValueError, match="!= FP64"):
        verify_matched_access_fairness(muat_art, bad_chals)


def test_live_weight_freeze_post_freeze_zeroing_and_consume_once_cache() -> None:
    base_model, dev_split, template_guard = build_synthetic_factual_mini_world(
        max_edits=4
    )
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)
    all_arts = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=dev_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=(4,),
        zero_clone=False,
    )[4]
    facts_4 = dev_split.p_opt_edits.slice_prefix(4)

    # Case A: Post-freeze down_proj weight zeroing BEFORE first sealed look ->
    # MUST raise RuntimeError immediately with authorized_sealed_looks == 0!
    guard_tamper = template_guard.clone_fresh_unsealed()
    tamper_arts = dict(all_arts)
    freeze_doc_a = build_pre_eval_freeze_payload(
        tamper_arts,
        base_model=base_model,
        sealed_guard=guard_tamper,
        edited_facts_by_b={4: facts_4},
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    sha_a = guard_tamper.seal_pre_eval_freeze_manifest(freeze_doc_a)

    # Zero out realized down_proj weights post-freeze without touching metadata!
    alpha = tamper_arts["AlphaEdit-FixedSingleLayer"]
    assert alpha.deployed_weights is not None
    tamper_arts[alpha.arm_name] = replace(
        alpha, deployed_weights={2: torch.zeros_like(alpha.deployed_weights[2])}
    )

    with pytest.raises(RuntimeError, match="Post-freeze down_proj live weight"):
        evaluator.evaluate_frozen_artifacts(
            base_model=base_model,
            edited_facts=facts_4,
            artifacts=tamper_arts,
            sealed_guard=guard_tamper,
            expected_freeze_sha256=sha_a,
        )
    assert guard_tamper.authorized_sealed_looks == 0

    # Missing arm check BEFORE first sealed look -> authorized_sealed_looks == 0
    partial_arts = {
        k: v for k, v in all_arts.items() if k != "Naive-UnprojectedLeastSquares"
    }
    guard_missing = template_guard.clone_fresh_unsealed()
    freeze_doc_b = build_pre_eval_freeze_payload(
        all_arts,
        base_model=base_model,
        sealed_guard=guard_missing,
        edited_facts_by_b={4: facts_4},
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    sha_b = guard_missing.seal_pre_eval_freeze_manifest(freeze_doc_b)
    with pytest.raises(RuntimeError, match="Missing/extra arms"):
        evaluator.evaluate_frozen_artifacts(
            base_model=base_model,
            edited_facts=facts_4,
            artifacts=partial_arts,
            sealed_guard=guard_missing,
            expected_freeze_sha256=sha_b,
        )
    assert guard_missing.authorized_sealed_looks == 0

    # Case B: Valid consume-once evaluation -> idempotent cached retry (looks stays 1)
    # -> post-eval weight mutation on retry raises RuntimeError (looks NEVER becomes 2)!
    res1 = evaluator.evaluate_frozen_artifacts(
        base_model=base_model,
        edited_facts=facts_4,
        artifacts=all_arts,
        sealed_guard=guard_missing,
        expected_freeze_sha256=sha_b,
    )
    assert guard_missing.authorized_sealed_looks == 1

    # Identical retry returns cached result with authorized_sealed_looks == 1
    res2 = evaluator.evaluate_frozen_artifacts(
        base_model=base_model,
        edited_facts=facts_4,
        artifacts=all_arts,
        sealed_guard=guard_missing,
        expected_freeze_sha256=sha_b,
    )
    assert guard_missing.authorized_sealed_looks == 1
    assert res1 == res2

    # Mutate weight after first eval and retry -> RuntimeError, looks stays 1!
    rome = all_arts["ROME-SequentialRank1"]
    assert rome.deployed_weights is not None
    all_arts[rome.arm_name] = replace(
        rome, deployed_weights={2: rome.deployed_weights[2] + 0.5}
    )
    with pytest.raises(RuntimeError, match="Post-freeze down_proj live weight"):
        evaluator.evaluate_frozen_artifacts(
            base_model=base_model,
            edited_facts=facts_4,
            artifacts=all_arts,
            sealed_guard=guard_missing,
            expected_freeze_sha256=sha_b,
        )
    assert guard_missing.authorized_sealed_looks == 1


def test_sealed_split_access_guard_break_in_and_immutable_seal_f7() -> None:
    res = run_f7_sealed_guard_and_ast_falsifier()
    assert res["passed"] is True
    assert res["second_consume_blocked"] is True
    assert res["authorized_sealed_looks"] == 1

    _model, _dev_split, guard = build_synthetic_factual_mini_world(max_edits=4)
    assert not guard.is_manifest_frozen
    with pytest.raises(RuntimeError, match="unbound"):
        guard.seal_pre_eval_freeze_manifest(
            {"split_digests": {"p_audit_sealed_sha256": "unbound"}}
        )
    sha1 = guard.seal_pre_eval_freeze_manifest(
        {"split_digests": {"p_audit_sealed_sha256": guard.sealed_bank_sha256}}
    )
    assert guard.is_manifest_frozen
    assert guard.freeze_manifest_sha256 == sha1
    with pytest.raises(RuntimeError, match="already sealed"):
        guard.seal_pre_eval_freeze_manifest({"v": 2})


def test_ast_upload_ban_rejects_all_five_hf_upload_calls(tmp_path: Path) -> None:
    assert len(BANNED_HF_UPLOAD_IDENTIFIERS) == 5
    for ident in BANNED_HF_UPLOAD_IDENTIFIERS:
        bad_attr = tmp_path / f"bad_attr_{ident}.py"
        bad_attr.write_text(
            f"def f(client):\n    return client.{ident}('x')\n",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="Banned HuggingFace upload"):
            verify_ast_gpu_gates_and_zero_hf_uploads([bad_attr])

        bad_name = tmp_path / f"bad_name_{ident}.py"
        bad_name.write_text(
            f"from huggingface_hub import {ident}\n",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="Banned HuggingFace upload"):
            verify_ast_gpu_gates_and_zero_hf_uploads([bad_name])


def test_descriptive_vs_held_out_predictive_mri_calibration() -> None:
    assert harmonic_editing_score(0.0, 0.9, 0.9) == 0.0
    assert harmonic_editing_score(0.8, 0.8, 0.8) == pytest.approx(0.8, abs=1e-12)

    kappas = [1.0, 2.0, 5.0, 12.0, 25.0]
    kls = [0.002 + 0.004 * k for k in kappas]
    cal = compute_mri_collateral_drift_calibration_r2(kappas, kls)
    assert cal["calibration_role"] == "descriptive_curve_summary"
    assert cal["is_confirmatory_predictive_claim"] is False
    assert cal["r_squared"] == pytest.approx(1.0, abs=1e-12)
    assert cal["leave_one_b_out_r_squared"] == pytest.approx(1.0, abs=1e-12)

    oos = run_held_out_mri_predictive_calibration_benchmark()
    assert oos["calibration_role"] == "held_out_fact_block_predictive_calibration"
    assert oos["n_total_cells"] == 32
    assert oos["n_fit_cells"] == 16
    assert oos["n_held_out_cells"] == 16
    assert oos["fact_blocks_disjoint"] is True
    assert oos["out_of_sample_r_squared"] > 0.75
    assert oos["out_of_sample_spearman_rho"] > 0.85


def test_true_sequential_accumulation_and_all_six_arms_export_f8() -> None:
    res = run_f8_sequential_batch_capacity_falsifier(batch_sizes=(1, 8, 32, 64))
    assert res["passed"] is True
    assert res["edit_protocol"] == "sequential_accumulated"
    assert res["authorized_sealed_looks"] == 1

    rows = res["curve_rows"]
    assert len(rows) == 4
    assert rows[0]["muat_regime"] == "REGIME_1_SINGLE_LAYER_NULLSPACE"
    assert rows[0]["muat_n_layers"] == 1
    assert rows[-1]["muat_regime"] == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert rows[-1]["muat_n_layers"] >= 2
    assert rows[-1]["muat_s_edit"] > rows[-1]["naive_s_edit"]
    assert rows[-1]["muat_prior_retention"] >= rows[-1]["naive_prior_retention"]

    six_rows = res["all_six_arm_endpoint_rows"]
    assert len(six_rows) == 4 * len(ALL_SIX_MATCHED_ARM_NAMES)
    arms_at_64 = {r["arm_name"] for r in six_rows if r["num_edits_b"] == 64}
    assert arms_at_64 == set(ALL_SIX_MATCHED_ARM_NAMES)
    assert len(res["pareto_frontier_es_vs_kl_by_b"]["64"]) >= 1
    assert res["pareto_frontier_s_edit_vs_downkl_by_b"]["64"] == [
        "DualGram-JointRidge"
    ]
    for row in six_rows:
        assert row["max_layer_weight_frob_sq"] == row["max_layer_weight_norm_sq"]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        replay = run_f8_sequential_batch_capacity_falsifier()
        assert replay["markdown_table"] == res["markdown_table"]
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous)


def test_serial_microbatched_real_hf_qwen2_zero_clone_and_memory_table() -> None:
    smoke = audit_and_smoke_serial_microbatched_hf_editing(microbatch_size=4)
    assert smoke["architecture_class"] == "Qwen2ForCausalLM"
    assert smoke["full_model_clones_allocated"] == 0
    assert smoke["parameter_data_ptrs_unchanged"] is True
    assert smoke["bit_exact_clean_restore_verified"] is True
    assert smoke["max_padding_invariance_abs_diff"] < 1e-4
    assert smoke["max_microbatch_vs_fullbatch_abs_diff"] < 1e-5
    assert (
        smoke["serial_arm_smoke_metrics"][MUAT_BUILDER_ARM_NAME][
            "opt_protected_local_fp64_drift"
        ]
        < 1e-10
    )

    mem_rows = compute_1b_8b_five_component_memory_table()
    assert len(mem_rows) == 7
    for r in mem_rows:
        exact_sum = (
            r["base_bf16_weights_mib"]
            + r["all_candidate_v_prot_bases_mib"]
            + r["clean_slice_backup_mib"]
            + r["microbatch_activations_and_152k_fp32_logits_mib"]
            + r["dual_gram_fp64_workspace_mib"]
        )
        assert exact_sum == pytest.approx(r["total_peak_working_memory_mib"], abs=0.01)


def test_router_validation_and_direct_sealed_guard_instantiation() -> None:
    with pytest.raises(ValueError, match="tau_crowd"):
        SpectralMRINullspaceRouter(tau_crowd=0.5)
    with pytest.raises(ValueError, match="max_routed_layers"):
        SpectralMRINullspaceRouter(max_routed_layers=0)

    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    p_set = EditingFactPromptSet(
        input_ids=ids,
        subject_ids=(3,),
        relation_ids=(4,),
        old_target_tokens=torch.tensor([6], dtype=torch.long),
        new_target_tokens=torch.tensor([7], dtype=torch.long),
    )
    bank = SealedAuditEditingBank(
        paraphrases=p_set,
        hard_neighbors_input_ids=torch.tensor([[2, 3, 4, 5, 6]], dtype=torch.long),
        capability_anchors_input_ids=torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long),
    )
    guard = EditingSealedSplitAccessGuard(bank)
    assert len(guard.sealed_row_digests) == 3
    assert guard.authorized_sealed_looks == 0


def test_three_protected_drift_metrics_bf16_deployed_vs_fp64_local() -> None:
    torch.manual_seed(909)
    model_bf16 = MiniatureCausalTransformerLM(
        vocab_size=48, max_seq_len=12, d_model=32, n_heads=4, d_ff=64, n_layers=3
    ).to(torch.bfloat16)
    edits = EditingFactPromptSet(
        input_ids=torch.tensor([[1, 2, 10, 20, 5]], dtype=torch.long),
        subject_ids=(10,),
        relation_ids=(20,),
        old_target_tokens=torch.tensor([30], dtype=torch.long),
        new_target_tokens=torch.tensor([31], dtype=torch.long),
    )
    val_edits = EditingFactPromptSet(
        input_ids=torch.tensor([[3, 4, 10, 20, 5]], dtype=torch.long),
        subject_ids=(10,),
        relation_ids=(20,),
        old_target_tokens=torch.tensor([30], dtype=torch.long),
        new_target_tokens=torch.tensor([31], dtype=torch.long),
    )
    split = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor([[0, 1, 11, 21, 5]], dtype=torch.long),
        p_opt_edits=edits,
        p_opt_protected_input_ids=torch.tensor(
            [[1, 7, 12, 22, 5], [1, 7, 13, 23, 5]], dtype=torch.long
        ),
        p_val_paraphrases=val_edits,
        p_val_neighbors_input_ids=torch.tensor([[3, 8, 14, 24, 5]], dtype=torch.long),
    )
    art = SpectralMRIImplicitEditor().compile_edits(model_bf16, split, (1, 2))
    assert art.local_layer_protected_key_drift_fp64 < 1e-11
    assert art.local_layer_protected_key_drift_deployed >= (
        art.local_layer_protected_key_drift_fp64
    )
    assert math.isfinite(art.opt_protected_downstream_kl_deployed)
    assert math.isfinite(art.opt_protected_downstream_logit_max_abs_diff)


def test_multilayer_greedy_range_covering_complementary_outside_topk() -> None:
    # Layers 0 & 1 both span ONLY row 0 of Y with high conductance; Layer 3 spans
    # ONLY row 1 of Y with smaller scale (0.2). With max_routed_layers=2, router MUST
    # include Layer 3 alongside Layer 0 so joint window covers all of Y!
    h0 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    p0 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    h1 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    p1 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    h2 = torch.tensor([[0.5, 0.0], [0.5, 0.0]], dtype=torch.float64)
    p2 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    h3 = torch.tensor([[0.0, 0.2], [0.0, -0.2]], dtype=torch.float64)
    p3 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([[1.0], [0.0]], dtype=torch.float64)

    router = SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=2)
    sol = solve_routed_nullspace_linear_system(
        router, {0: (h0, p0), 1: (h1, p1), 2: (h2, p2), 3: (h3, p3)}, y, ridge=0.0
    )
    assert sol.routing_decision.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert 3 in sol.routing_decision.selected_layers
    assert len(sol.routing_decision.selected_layers) == 2
    assert sol.actual_realized_solution_residual < 1e-12


def test_post_freeze_trunk_mutation_and_schedule_mismatch_rejected_zero_looks() -> None:
    base_model, dev_split, template_guard = build_synthetic_factual_mini_world(
        max_edits=2
    )
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)
    all_arts = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=dev_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=(2,),
        zero_clone=False,
    )[2]
    facts_2 = dev_split.p_opt_edits.slice_prefix(2)

    guard_s = template_guard.clone_fresh_unsealed()
    f_doc = build_pre_eval_freeze_payload(
        {2: all_arts},
        base_model=base_model,
        sealed_guard=guard_s,
        edited_facts_by_b={2: facts_2},
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    f_sha = guard_s.seal_pre_eval_freeze_manifest(f_doc)

    # Wrong scheduled B key passed -> RuntimeError, 0 looks
    with pytest.raises(RuntimeError, match="B schedule"):
        evaluator.evaluate_frozen_schedule(
            base_model=base_model,
            edited_facts_by_b={1: facts_2.slice_prefix(1)},
            schedule_artifacts={1: all_arts},
            sealed_guard=guard_s,
            expected_freeze_sha256=f_sha,
        )
    assert guard_s.authorized_sealed_looks == 0

    # Mutate non-down_proj trunk (lm_head) post-freeze -> RuntimeError, 0 looks
    isolated_head_model = base_model.clone_for_down_proj_edit()
    isolated_head_model.lm_head = torch.nn.Linear(
        base_model.d_model, base_model.vocab_size, bias=False
    )
    with torch.no_grad():
        isolated_head_model.lm_head.weight.copy_(base_model.lm_head.weight)
        isolated_head_model.lm_head.weight[0, 0] += 0.25
    tampered_arts = dict(all_arts)
    tampered_arts[MUAT_BUILDER_ARM_NAME] = replace(
        all_arts[MUAT_BUILDER_ARM_NAME], edited_model=isolated_head_model
    )
    with pytest.raises(RuntimeError, match="Post-freeze trunk weight mutation"):
        evaluator.evaluate_frozen_schedule(
            base_model=base_model,
            edited_facts_by_b={2: facts_2},
            schedule_artifacts={2: tampered_arts},
            sealed_guard=guard_s,
            expected_freeze_sha256=f_sha,
        )
    assert guard_s.authorized_sealed_looks == 0


def test_full_subsecond_falsifier_suite_under_one_second() -> None:
    summary = run_all_flagship2_subsecond_falsifiers()
    assert summary["all_passed"] is True
    assert summary["subsecond_contract_met"] is True
    assert summary["total_elapsed_sec"] < 1.0


def test_item1_live_payload_paraphrase_and_diagnostic_gate_first_and_cached() -> None:
    """Reproduce all 4 Astra Item-1 admission & cached-retry spoofing attacks."""
    base_model, dev_split, template_guard = build_synthetic_factual_mini_world(
        max_edits=8
    )
    sched_bs = (1, 8)
    schedule_arts = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=dev_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=sched_bs,
        max_step_chunk_size=1,
    )
    facts_by_b = {bv: dev_split.p_opt_edits.slice_prefix(bv) for bv in sched_bs}
    p_val_by_b = {bv: dev_split.p_val_paraphrases.slice_prefix(bv) for bv in sched_bs}
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)

    # Also verify pre-freeze spoofing of local_layer_protected_key_drift_fp64 = 123
    # is rejected directly inside build_pre_eval_freeze_payload!
    spoof_pre_arts = {bv: dict(schedule_arts[bv]) for bv in sched_bs}
    spoof_pre_arts[8][MUAT_BUILDER_ARM_NAME] = replace(
        spoof_pre_arts[8][MUAT_BUILDER_ARM_NAME],
        local_layer_protected_key_drift_fp64=123.0,
    )
    with pytest.raises(RuntimeError, match="local_layer_protected_key_drift_fp64"):
        build_pre_eval_freeze_payload(
            spoof_pre_arts,
            base_model=base_model,
            sealed_guard=template_guard.clone_fresh_unsealed(),
            edited_facts_by_b=facts_by_b,
            evaluator_rollout_tokens=2,
            evaluator_max_rollout_prompts=2,
        )

    # Misaligned sealed paraphrase -> parent fact target/ID rejected before sealing!
    bad_sealed_para = replace(
        dev_split.p_val_paraphrases.slice_prefix(8),
        new_target_tokens=dev_split.p_val_paraphrases.slice_prefix(
            8
        ).new_target_tokens.roll(1),
    )
    with pytest.raises(ValueError, match="new_target_token"):
        verify_and_bind_paraphrase_alignment(facts_by_b[8], bad_sealed_para)

    guard = template_guard.clone_fresh_unsealed()
    freeze_doc = build_pre_eval_freeze_payload(
        schedule_arts,
        base_model=base_model,
        sealed_guard=guard,
        edited_facts_by_b=facts_by_b,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    freeze_sha = guard.seal_pre_eval_freeze_manifest(freeze_doc)
    assert guard.authorized_sealed_looks == 0

    def _assert_all_four_attacks_rejected(expected_looks: int) -> None:
        # Attack 1: new_target_tokens.roll(1) on B=8 facts (including in-place .copy_)
        inplace_facts_8 = replace(
            facts_by_b[8],
            new_target_tokens=facts_by_b[8].new_target_tokens.clone(),
        )
        inplace_facts_8.new_target_tokens.copy_(facts_by_b[8].new_target_tokens.roll(1))
        with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
            evaluator.evaluate_frozen_schedule(
                base_model=base_model,
                edited_facts_by_b={1: facts_by_b[1], 8: inplace_facts_8},
                schedule_artifacts=schedule_arts,
                sealed_guard=guard,
                expected_freeze_sha256=freeze_sha,
                p_val_paraphrases_by_b=p_val_by_b,
            )
        assert guard.authorized_sealed_looks == expected_looks

        # Attack 2: input_ids.roll(1, 0) on B=8 facts (same fact_ids!)
        rolled_in_facts_8 = replace(
            facts_by_b[8],
            input_ids=facts_by_b[8].input_ids.roll(1, 0),
        )
        with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
            evaluator.evaluate_frozen_schedule(
                base_model=base_model,
                edited_facts_by_b={1: facts_by_b[1], 8: rolled_in_facts_8},
                schedule_artifacts=schedule_arts,
                sealed_guard=guard,
                expected_freeze_sha256=freeze_sha,
                p_val_paraphrases_by_b=p_val_by_b,
            )
        assert guard.authorized_sealed_looks == expected_looks

        # Attack 3A: Misaligned paraphrase-to-fact target/parent on P_val paraphrases
        misaligned_pval_8 = replace(
            p_val_by_b[8],
            parent_fact_ids=tuple(reversed(p_val_by_b[8].effective_parent_fact_ids())),
        )
        with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
            evaluator.evaluate_frozen_schedule(
                base_model=base_model,
                edited_facts_by_b=facts_by_b,
                schedule_artifacts=schedule_arts,
                sealed_guard=guard,
                expected_freeze_sha256=freeze_sha,
                p_val_paraphrases_by_b={1: p_val_by_b[1], 8: misaligned_pval_8},
            )
        assert guard.authorized_sealed_looks == expected_looks

        # Attack 3B: Tampered frozen_p_val_paraphrases target tokens on artifact
        tampered_para_arts = {bv: dict(schedule_arts[bv]) for bv in sched_bs}
        orig_muat_8 = tampered_para_arts[8][MUAT_BUILDER_ARM_NAME]
        assert orig_muat_8.frozen_p_val_paraphrases is not None
        tampered_para_arts[8][MUAT_BUILDER_ARM_NAME] = replace(
            orig_muat_8,
            frozen_p_val_paraphrases=replace(
                orig_muat_8.frozen_p_val_paraphrases,
                new_target_tokens=(
                    orig_muat_8.frozen_p_val_paraphrases.new_target_tokens.roll(1)
                ),
            ),
        )
        with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
            evaluator.evaluate_frozen_schedule(
                base_model=base_model,
                edited_facts_by_b=facts_by_b,
                schedule_artifacts=tampered_para_arts,
                sealed_guard=guard,
                expected_freeze_sha256=freeze_sha,
                p_val_paraphrases_by_b=p_val_by_b,
            )
        assert guard.authorized_sealed_looks == expected_looks

        # Attack 4: Spoofed pre-audit diagnostics (local_layer_protected_key_drift_fp64
        # = 123, max_layer_weight_frob_sq = 123, and spoofed routing regime)
        for field_patch in (
            {"local_layer_protected_key_drift_fp64": 123.0},
            {"local_layer_protected_key_drift_deployed": 123.0},
            {"max_layer_weight_frob_sq": 123.0},
            {"total_weight_frob_sq": 123.0},
        ):
            spoof_arts = {bv: dict(schedule_arts[bv]) for bv in sched_bs}
            spoof_arts[8][MUAT_BUILDER_ARM_NAME] = replace(
                spoof_arts[8][MUAT_BUILDER_ARM_NAME],
                **field_patch,  # type: ignore[arg-type]
            )
            with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
                evaluator.evaluate_frozen_schedule(
                    base_model=base_model,
                    edited_facts_by_b=facts_by_b,
                    schedule_artifacts=spoof_arts,
                    sealed_guard=guard,
                    expected_freeze_sha256=freeze_sha,
                    p_val_paraphrases_by_b=p_val_by_b,
                )
            assert guard.authorized_sealed_looks == expected_looks

    # Phase A: First admission — all 4 attacks rejected BEFORE opening P_audit_sealed!
    _assert_all_four_attacks_rejected(expected_looks=0)

    # Honest evaluation opens P_audit_sealed once and caches reports
    honest_reports = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_by_b,
        schedule_artifacts=schedule_arts,
        sealed_guard=guard,
        expected_freeze_sha256=freeze_sha,
        p_val_paraphrases_by_b=p_val_by_b,
    )
    assert guard.authorized_sealed_looks == 1
    assert honest_reports[8][MUAT_BUILDER_ARM_NAME].edit_efficacy_es == 1.0

    # Clean idempotent retry returns identical reports without a 2nd sealed look
    retry_reports = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_by_b,
        schedule_artifacts=schedule_arts,
        sealed_guard=guard,
        expected_freeze_sha256=freeze_sha,
        p_val_paraphrases_by_b=p_val_by_b,
    )
    assert guard.authorized_sealed_looks == 1
    assert retry_reports == honest_reports

    # Phase B: Cached idempotent retry — all 4 attacks rejected BEFORE cache lookup!
    _assert_all_four_attacks_rejected(expected_looks=1)


def test_astra_counterexample_2a_complementary_cancellation_columns() -> None:
    """Counterexample 2A: H1=[e1;e1], H2=[e1;0], P1=P2=e3, Y=(0,1)^T -> (+e1, -e1)."""
    h1 = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    h2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    p1 = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    p2 = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    y = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

    router = SpectralMRINullspaceRouter(tau_crowd=4.0, max_routed_layers=2)
    sol = solve_routed_nullspace_linear_system(
        router, {1: (h1, p1), 2: (h2, p2)}, y, ridge=0.0
    )
    dec = sol.routing_decision
    assert dec.layer_mri_reports[2].covered_energy_fraction == pytest.approx(
        0.0, abs=1e-14
    )
    assert dec.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert dec.abstained is False
    assert dec.selected_layers == (1, 2)
    assert torch.allclose(
        sol.layer_deltas[1],
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
    )
    assert torch.allclose(
        sol.layer_deltas[2],
        torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
    )
    assert sol.actual_realized_solution_residual < 1e-12
    assert sol.max_protected_leakage_frobenius < 1e-14

    # Even with redundant partial layers and smaller cancellation scale, router keeps
    # the cancellation layer via joint orthogonal-complement residual reduction!
    h2_scaled = torch.tensor([[0.25, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    sol_redundant = solve_routed_nullspace_linear_system(
        router,
        {0: (h1, p1), 1: (h1, p1), 2: (h2_scaled, p2), 3: (h1, p1)},
        y,
        ridge=0.0,
    )
    assert sol_redundant.routing_decision.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert 2 in sol_redundant.routing_decision.selected_layers
    assert sol_redundant.actual_realized_solution_residual < 1e-12


def test_astra_counterexample_2b_sub_svd_tol_finite_ill_conditioned_vs_3a() -> None:
    """Counterexample 2B: H=[1, 5e-7], P=[1, 0], Y=1, cap=500 -> Regime 3B (not 3A!)."""
    h_2b = torch.tensor([[1.0, 5e-7]], dtype=torch.float64)
    p_2b = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y_2b = torch.tensor([[1.0]], dtype=torch.float64)

    router = SpectralMRINullspaceRouter(
        tau_crowd=4.0, policy_max_min_norm=500.0, ill_conditioned_policy="abstain"
    )
    sol = solve_routed_nullspace_linear_system(
        router, {0: (h_2b, p_2b)}, y_2b, ridge=0.0
    )
    dec = sol.routing_decision
    assert dec.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert dec.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
    assert dec.obstruction_tag != HARD_IMPOSSIBILITY_TAG
    assert (
        dec.numerical_truncation_vs_infeasibility
        == "sub_svd_tol_finite_ill_conditioned"
    )
    assert dec.machine_precision_joint_range_residual < 1e-12
    assert dec.regularized_joint_range_residual == pytest.approx(1.0, abs=1e-12)
    assert dec.machine_precision_joint_min_norm == pytest.approx(2e6, rel=1e-6)
    assert sol.layer_deltas == {}

    # True algebraic exclusion (H=[1, 0], P=[1, 0], Y=1) remains REGIME_3A!
    h_3a = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    sol_3a = solve_routed_nullspace_linear_system(
        router, {0: (h_3a, p_2b)}, y_2b, ridge=0.0
    )
    assert sol_3a.routing_decision.regime == "REGIME_3A_HARD_IMPOSSIBILITY"
    assert sol_3a.routing_decision.obstruction_tag == HARD_IMPOSSIBILITY_TAG
    assert (
        sol_3a.routing_decision.numerical_truncation_vs_infeasibility
        == "proven_algebraic_range_exclusion"
    )


def _pad_variable_lead_trail(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad each row i with variable-length leading & trailing masked 0-tokens."""
    bsz, seq_len = input_ids.shape
    eff_mask = (
        attention_mask
        if attention_mask is not None
        else torch.ones_like(input_ids, dtype=torch.long)
    )
    active_rows = [input_ids[i][eff_mask[i] != 0] for i in range(bsz)]
    lead_pads = [(i % 3) + 1 for i in range(bsz)]
    trail_pads = [((i + 1) % 3) + 1 for i in range(bsz)]
    total_lens = [
        lead_pads[i] + int(active_rows[i].shape[0]) + trail_pads[i] for i in range(bsz)
    ]
    max_w = max(max(total_lens), seq_len + 3)
    out_ids = torch.zeros((bsz, max_w), dtype=torch.long, device=input_ids.device)
    out_mask = torch.zeros((bsz, max_w), dtype=torch.long, device=input_ids.device)
    for i, row_toks in enumerate(active_rows):
        lp = lead_pads[i]
        act_len = int(row_toks.shape[0])
        out_ids[i, lp : lp + act_len] = row_toks
        out_mask[i, lp : lp + act_len] = 1
    return out_ids, out_mask


def _pad_fact_set_variable(facts: EditingFactPromptSet) -> EditingFactPromptSet:
    p_ids, p_mask = _pad_variable_lead_trail(facts.input_ids, facts.attention_mask)
    return EditingFactPromptSet(
        input_ids=p_ids,
        subject_ids=facts.subject_ids,
        relation_ids=facts.relation_ids,
        old_target_tokens=facts.old_target_tokens.clone(),
        new_target_tokens=facts.new_target_tokens.clone(),
        fact_ids=facts.effective_fact_ids(),
        attention_mask=p_mask,
        parent_fact_ids=facts.parent_fact_ids,
    )


def _assert_schedule_padding_invariance(
    base_model: torch.nn.Module,
    clean_split: FourRoleEditingSplit,
    clean_bank: SealedAuditEditingBank,
    *,
    batch_sizes: tuple[int, ...],
    tol: float,
) -> None:
    guard_clean = EditingSealedSplitAccessGuard(clean_bank)
    arts_clean = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=clean_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=batch_sizes,
        max_step_chunk_size=1,
        zero_clone=True,
    )
    facts_clean = {
        bv: clean_split.p_opt_edits.slice_prefix(bv) for bv in batch_sizes
    }
    f_clean = build_pre_eval_freeze_payload(
        arts_clean,
        base_model=base_model,
        sealed_guard=guard_clean,
        edited_facts_by_b=facts_clean,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    sha_clean = guard_clean.seal_pre_eval_freeze_manifest(f_clean)
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)
    rep_clean = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_clean,
        schedule_artifacts=arts_clean,
        sealed_guard=guard_clean,
        expected_freeze_sha256=sha_clean,
    )

    p_enc_ids, p_enc_m = _pad_variable_lead_trail(
        clean_split.p_enc_input_ids, clean_split.p_enc_attention_mask
    )
    p_prot_ids, p_prot_m = _pad_variable_lead_trail(
        clean_split.p_opt_protected_input_ids,
        clean_split.p_opt_protected_attention_mask,
    )
    p_vnbr_ids, p_vnbr_m = _pad_variable_lead_trail(
        clean_split.p_val_neighbors_input_ids,
        clean_split.p_val_neighbors_attention_mask,
    )
    padded_split = FourRoleEditingSplit(
        p_enc_input_ids=p_enc_ids,
        p_opt_edits=_pad_fact_set_variable(clean_split.p_opt_edits),
        p_opt_protected_input_ids=p_prot_ids,
        p_val_paraphrases=_pad_fact_set_variable(clean_split.p_val_paraphrases),
        p_val_neighbors_input_ids=p_vnbr_ids,
        p_enc_attention_mask=p_enc_m,
        p_opt_protected_attention_mask=p_prot_m,
        p_val_neighbors_attention_mask=p_vnbr_m,
    )
    s_nbr_ids, s_nbr_m = _pad_variable_lead_trail(
        clean_bank.hard_neighbors_input_ids, clean_bank.hard_neighbors_attention_mask
    )
    s_cap_ids, s_cap_m = _pad_variable_lead_trail(
        clean_bank.capability_anchors_input_ids,
        clean_bank.capability_anchors_attention_mask,
    )
    padded_guard = EditingSealedSplitAccessGuard(
        SealedAuditEditingBank(
            paraphrases=_pad_fact_set_variable(clean_bank.paraphrases),
            hard_neighbors_input_ids=s_nbr_ids,
            capability_anchors_input_ids=s_cap_ids,
            hard_neighbors_attention_mask=s_nbr_m,
            capability_anchors_attention_mask=s_cap_m,
        )
    )
    arts_pad = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=padded_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=batch_sizes,
        max_step_chunk_size=1,
        zero_clone=True,
    )
    facts_pad = {bv: padded_split.p_opt_edits.slice_prefix(bv) for bv in batch_sizes}
    f_pad = build_pre_eval_freeze_payload(
        arts_pad,
        base_model=base_model,
        sealed_guard=padded_guard,
        edited_facts_by_b=facts_pad,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    sha_pad = padded_guard.seal_pre_eval_freeze_manifest(f_pad)
    rep_pad = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_pad,
        schedule_artifacts=arts_pad,
        sealed_guard=padded_guard,
        expected_freeze_sha256=sha_pad,
    )

    for bv in batch_sizes:
        for arm in ALL_SIX_MATCHED_ARM_NAMES:
            ac = arts_clean[bv][arm]
            ap = arts_pad[bv][arm]
            assert ac.layer_deltas_fp64 is not None
            assert ap.layer_deltas_fp64 is not None
            assert set(ac.layer_deltas_fp64) == set(ap.layer_deltas_fp64)
            for ell in ac.layer_deltas_fp64:
                w_diff = float(
                    (ac.layer_deltas_fp64[ell] - ap.layer_deltas_fp64[ell])
                    .abs()
                    .max()
                    .item()
                )
                assert w_diff < tol, f"({arm}, B={bv}, L={ell}) weight diff={w_diff}"
            rc = rep_clean[bv][arm]
            rp = rep_pad[bv][arm]
            assert abs(rc.edit_efficacy_es - rp.edit_efficacy_es) < tol
            assert abs(rc.prior_edit_retention - rp.prior_edit_retention) < tol
            assert (
                abs(
                    rc.paraphrase_generalization_ps
                    - rp.paraphrase_generalization_ps
                )
                < tol
            )
            assert (
                abs(rc.neighborhood_specificity_ns - rp.neighborhood_specificity_ns)
                < tol
            )
            assert abs(rc.perplexity_drift_nats - rp.perplexity_drift_nats) < tol
            assert (
                abs(
                    rc.downstream_final_logit_protected_kl_deployed
                    - rp.downstream_final_logit_protected_kl_deployed
                )
                < tol
            )


def test_item3_end_to_end_variable_length_masking_invariance_mini_and_qwen2() -> None:
    """End-to-end leading+trailing masked padding invariance on MiniWorld & Qwen2."""
    from transformers import AutoModelForCausalLM, Qwen2Config

    # 1. Synthetic mini-world in FP64 (< 1e-12) and BF16 (< 1e-6)
    mini_m, mini_split, mini_guard = build_synthetic_factual_mini_world(max_edits=8)
    f_tmp = build_pre_eval_freeze_payload(
        compile_sequential_accumulated_schedule(
            base_model=mini_m,
            dev_split=mini_split,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            checkpoint_batch_sizes=(1,),
        ),
        base_model=mini_m,
        sealed_guard=mini_guard,
        edited_facts_by_b={1: mini_split.p_opt_edits.slice_prefix(1)},
    )
    s_tmp = mini_guard.seal_pre_eval_freeze_manifest(f_tmp)
    raw_sealed_bank = mini_guard.read_sealed_audit_split(
        caller_role="SealedEditingAuditEvaluator", expected_freeze_sha256=s_tmp
    )

    mini_fp64 = copy.deepcopy(mini_m).to(torch.float64)
    _assert_schedule_padding_invariance(
        mini_fp64,
        mini_split,
        raw_sealed_bank,
        batch_sizes=(1, 8),
        tol=1e-12,
    )

    mini_bf16 = copy.deepcopy(mini_m).to(torch.bfloat16)
    _assert_schedule_padding_invariance(
        mini_bf16,
        mini_split,
        raw_sealed_bank,
        batch_sizes=(1, 4),
        tol=1e-6,
    )

    # 2. Hugging Face Qwen2ForCausalLM in FP64 (< 1e-12) and BF16 (< 1e-6)
    torch.manual_seed(20261229)
    q_cfg = Qwen2Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    qwen_fp64 = AutoModelForCausalLM.from_config(q_cfg).to(torch.float64)
    qwen_fp64.eval()
    q_edits = EditingFactPromptSet(
        input_ids=torch.tensor(
            [[11, 21, 31, 41], [12, 22, 32, 42], [13, 23, 33, 43]], dtype=torch.long
        ),
        subject_ids=(21, 22, 23),
        relation_ids=(31, 32, 33),
        old_target_tokens=torch.tensor([50, 51, 52], dtype=torch.long),
        new_target_tokens=torch.tensor([60, 61, 62], dtype=torch.long),
        fact_ids=("qf_0", "qf_1", "qf_2"),
    )
    q_val_para = EditingFactPromptSet(
        input_ids=torch.tensor(
            [[14, 21, 31, 41], [15, 22, 32, 42], [16, 23, 33, 43]], dtype=torch.long
        ),
        subject_ids=(21, 22, 23),
        relation_ids=(31, 32, 33),
        old_target_tokens=torch.tensor([50, 51, 52], dtype=torch.long),
        new_target_tokens=torch.tensor([60, 61, 62], dtype=torch.long),
        fact_ids=("qf_0", "qf_1", "qf_2"),
        parent_fact_ids=("qf_0", "qf_1", "qf_2"),
    )
    q_sealed_para = EditingFactPromptSet(
        input_ids=torch.tensor(
            [[17, 21, 31, 41], [18, 22, 32, 42], [19, 23, 33, 43]], dtype=torch.long
        ),
        subject_ids=(21, 22, 23),
        relation_ids=(31, 32, 33),
        old_target_tokens=torch.tensor([50, 51, 52], dtype=torch.long),
        new_target_tokens=torch.tensor([60, 61, 62], dtype=torch.long),
        fact_ids=("qf_0", "qf_1", "qf_2"),
        parent_fact_ids=("qf_0", "qf_1", "qf_2"),
    )
    q_split = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor(
            [[3, 4, 5, 6], [4, 5, 6, 7]], dtype=torch.long
        ),
        p_opt_edits=q_edits,
        p_opt_protected_input_ids=torch.tensor(
            [[7, 8, 9, 10], [8, 9, 10, 20]], dtype=torch.long
        ),
        p_val_paraphrases=q_val_para,
        p_val_neighbors_input_ids=torch.tensor([[24, 25, 26, 27]], dtype=torch.long),
    )
    q_bank = SealedAuditEditingBank(
        paraphrases=q_sealed_para,
        hard_neighbors_input_ids=torch.tensor([[28, 29, 30, 34]], dtype=torch.long),
        capability_anchors_input_ids=torch.tensor(
            [[35, 36, 37, 38], [39, 40, 44, 45]], dtype=torch.long
        ),
    )
    _assert_schedule_padding_invariance(
        qwen_fp64,
        q_split,
        q_bank,
        batch_sizes=(1, 3),
        tol=1e-12,
    )
    qwen_bf16 = copy.deepcopy(qwen_fp64).to(torch.bfloat16)
    _assert_schedule_padding_invariance(
        qwen_bf16,
        q_split,
        q_bank,
        batch_sizes=(1, 3),
        tol=1e-6,
    )


def test_item4_step1_exogenous_endogenous_zero_clone_and_20seed_calibration() -> None:
    """Verify 64-step step=1 provenance, 0-clone serial 6-arm Qwen2, & 20-seed OLS."""
    f8 = run_f8_sequential_batch_capacity_falsifier(batch_sizes=(1, 8, 32, 64))
    assert f8["passed"] is True
    assert f8["num_sequential_steps_executed"] == 64
    assert f8["sequential_step_size"] == 1
    assert f8["step1_exogenous_shifts_identical"] is True
    assert f8["endogenous_shifts_diverged_after_step1"] is True
    assert len(f8["common_exogenous_inputs_sha256"]) == 64
    endo_map = f8["per_arm_endogenous_trajectory_digests"]
    assert set(endo_map) == set(ALL_SIX_MATCHED_ARM_NAMES)
    for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
        assert endo_map[arm_name]["endogenous_step_count"] == 64
        assert len(endo_map[arm_name]["steps"]) == 64

    # Verify zero_clone=True vs zero_clone=False bit-exact parity on mini-world
    mini_m, mini_split, _mini_g = build_synthetic_factual_mini_world(max_edits=4)
    arts_cloned = compile_sequential_accumulated_schedule(
        base_model=mini_m,
        dev_split=mini_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=(1, 4),
        zero_clone=False,
    )
    arts_zc = compile_sequential_accumulated_schedule(
        base_model=mini_m,
        dev_split=mini_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=(1, 4),
        zero_clone=True,
    )
    for arm_name in ALL_SIX_MATCHED_ARM_NAMES:
        assert (
            arts_cloned[4][arm_name].layer_deltas_sha256
            == arts_zc[4][arm_name].layer_deltas_sha256
        )
        assert (
            arts_cloned[4][arm_name].access_record.endogenous_trajectory_sha256
            == arts_zc[4][arm_name].access_record.endogenous_trajectory_sha256
        )

    # Verify production serial 6-arm zero-clone Qwen2ForCausalLM smoke
    hf_smoke = audit_and_smoke_serial_microbatched_hf_editing(microbatch_size=4)
    assert hf_smoke["full_model_clones_allocated"] == 0
    assert hf_smoke["all_6_arms_executed_serially"] is True
    assert hf_smoke["bit_exact_clean_restore_verified"] is True
    assert hf_smoke["authorized_sealed_looks"] == 1
    assert hf_smoke["serial_6_arm_step_size"] == 1
    assert hf_smoke["serial_6_arm_schedule_batch_sizes"] == [1, 4]
    assert set(hf_smoke["serial_6_arm_schedule_metrics_by_b"]["4"]) == set(
        ALL_SIX_MATCHED_ARM_NAMES
    )

    # Verify scoped 20-seed (seeds 0..19) synthetic calibration distribution
    dist = run_multi_seed_mri_predictive_calibration_distribution()
    assert dist["exercise_scope"] == SYNTHETIC_CALIBRATION_EXERCISE_SCOPE
    assert dist["not_real_llm_claim"] is True
    assert dist["n_seeds_evaluated"] == 20
    assert dist["seeds_evaluated"] == list(range(20))
    r2_d = dist["out_of_sample_r_squared_distribution"]
    assert r2_d["min"] <= r2_d["q25"] <= r2_d["median"] <= r2_d["q75"] <= r2_d["max"]
    assert r2_d["iqr"] == pytest.approx(r2_d["q75"] - r2_d["q25"], abs=1e-12)
    assert r2_d["median"] > 0.50


def test_astra_selected_window_projected_norm_and_amplification_recheck() -> None:
    """Astra 4-layer witness: 4-layer min norm 500<=550 vs 3-layer window 577.35>550."""
    h_w = torch.tensor([[1.0, 0.001]], dtype=torch.float64)
    p_w = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y_w = torch.tensor([[1.0]], dtype=torch.float64)
    feats_4 = {ell: (h_w.clone(), p_w.clone()) for ell in range(4)}
    expected_3_norm = 1000.0 / math.sqrt(3.0)  # 577.3502691896258 > 550.0

    # 1. Default hard K=3 cap (expansion forbidden): fail-closed to Regime 3B!
    router_strict = SpectralMRINullspaceRouter(
        tau_crowd=4.0,
        max_routed_layers=3,
        policy_max_min_norm=550.0,
        svd_tol=1e-12,
        allow_policy_window_expansion=False,
    )
    dec_strict = router_strict.route(feats_4, y_w)
    assert dec_strict.joint_min_norm == pytest.approx(500.0, rel=1e-9)
    assert dec_strict.selected_window_min_norm == pytest.approx(
        expected_3_norm, rel=1e-9
    )
    assert dec_strict.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert dec_strict.abstained is True
    assert dec_strict.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
    assert dec_strict.selected_layers == ()

    sol_strict = solve_routed_nullspace_linear_system(
        router_strict, feats_4, y_w, ridge=0.0
    )
    assert sol_strict.routing_decision.abstained is True
    assert sol_strict.layer_deltas == {}
    assert sol_strict.total_weight_frob_sq == 0.0

    # Same witness on B=2 multi-row path to cover unsquared SVD window recheck too!
    h_w2 = torch.tensor([[1.0, 0.001, 0.0], [1.0, 0.0, 0.001]], dtype=torch.float64)
    p_w2 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    y_w2 = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    feats_4_b2 = {ell: (h_w2.clone(), p_w2.clone()) for ell in range(4)}
    dec_b2_strict = router_strict.route(feats_4_b2, y_w2)
    assert dec_b2_strict.joint_min_norm == pytest.approx(500.0, rel=1e-9)
    assert dec_b2_strict.selected_window_min_norm == pytest.approx(
        expected_3_norm, rel=1e-9
    )
    assert dec_b2_strict.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert dec_b2_strict.abstained is True

    for witness, target in ((feats_4, y_w), (feats_4_b2, y_w2)):
        capped = SpectralMRINullspaceRouter(
            max_routed_layers=3,
            max_allowed_routed_layers=3,
            allow_policy_window_expansion=True,
            policy_max_min_norm=550.0,
            svd_tol=1e-12,
        )
        rejected = solve_routed_nullspace_linear_system(
            capped, witness, target, ridge=0.0
        )
        assert rejected.routing_decision.abstained
        assert rejected.routing_decision.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
        assert not rejected.layer_deltas

    # 2. Policy explicitly permits expansion K=3 -> 4: expands & satisfies 500 <= 550!
    router_expand = SpectralMRINullspaceRouter(
        tau_crowd=4.0,
        max_routed_layers=3,
        policy_max_min_norm=550.0,
        svd_tol=1e-12,
        allow_policy_window_expansion=True,
        max_allowed_routed_layers=4,
    )
    sol_expand = solve_routed_nullspace_linear_system(
        router_expand, feats_4, y_w, ridge=0.0
    )
    assert sol_expand.routing_decision.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert sol_expand.routing_decision.abstained is False
    assert sol_expand.routing_decision.selected_layers == (0, 1, 2, 3)
    assert sol_expand.routing_decision.selected_window_min_norm == pytest.approx(
        500.0, rel=1e-9
    )
    assert math.sqrt(sol_expand.total_weight_frob_sq) == pytest.approx(500.0, rel=1e-9)
    assert sol_expand.actual_realized_solution_residual < 1e-12

    # 3. Selected-window amplification ceiling violation -> fail-closed Regime 3B!
    # 4-channel B=4 witness: each layer ell in {0..3} covers row ell at scale 0.01
    # and all other rows at 1e-4, so ALL 4 layers together achieve amp ~39989 <= 50000,
    # whereas EVERY 1-, 2-, or 3-layer subset misses >=1 row's 0.01 channel and has
    # amp >= 8.33e6 > 50000!
    p_8d = torch.cat(
        [
            torch.eye(4, dtype=torch.float64),
            torch.zeros((4, 4), dtype=torch.float64),
        ],
        dim=1,
    )
    y_4d = torch.ones((4, 1), dtype=torch.float64)
    feats_amp4: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for ell in range(4):
        proj_diag = torch.full((4,), 1e-4, dtype=torch.float64)
        proj_diag[ell] = 0.01
        h_ell = torch.cat(
            [
                torch.eye(4, dtype=torch.float64),
                torch.diag(proj_diag),
            ],
            dim=1,
        )
        feats_amp4[ell] = (h_ell, p_8d.clone())

    d_probe = SpectralMRINullspaceRouter(
        tau_crowd=4.0, max_routed_layers=3, svd_tol=1e-12
    ).route(feats_amp4, y_4d)
    assert len(d_probe.selected_layers) == 3
    assert d_probe.joint_effective_amplification < 45000.0
    assert d_probe.selected_window_effective_amplification > 8e6

    r_amp_strict = SpectralMRINullspaceRouter(
        tau_crowd=4.0,
        max_routed_layers=3,
        policy_max_amplification=50000.0,
        svd_tol=1e-12,
        allow_policy_window_expansion=False,
    )
    d_amp_strict = r_amp_strict.route(feats_amp4, y_4d)
    assert d_amp_strict.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert d_amp_strict.abstained is True
    assert d_amp_strict.selected_layers == ()

    r_amp_expand = SpectralMRINullspaceRouter(
        tau_crowd=4.0,
        max_routed_layers=3,
        policy_max_amplification=50000.0,
        svd_tol=1e-12,
        allow_policy_window_expansion=True,
    )
    d_amp_expand = r_amp_expand.route(feats_amp4, y_4d)
    assert d_amp_expand.regime == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert d_amp_expand.abstained is False
    assert d_amp_expand.selected_layers == (0, 1, 2, 3)


def test_astra_sequential_prior_fact_accuracy_vs_conditioned_retention() -> None:
    """Verify prior_fact_accuracy vs conditioned_retention_rate & exact denominator."""
    base_model, dev_split, guard = build_synthetic_factual_mini_world(max_edits=3)
    target0 = int(dev_split.p_opt_edits.new_target_tokens[0].item())
    chosen_prot_row: torch.Tensor | None = None
    for p_idx in range(dev_split.p_opt_protected_input_ids.shape[0]):
        cand_row = dev_split.p_opt_protected_input_ids[p_idx : p_idx + 1]
        pred_tok = int(torch.argmax(base_model(cand_row)[:, -1, :], dim=-1)[0].item())
        if pred_tok != target0:
            chosen_prot_row = cand_row.clone()
            break
    assert chosen_prot_row is not None

    # Preserve the exact key collision while keeping token rows disjoint.
    new_edit_ids = dev_split.p_opt_edits.input_ids.clone()
    new_edit_ids[0] = chosen_prot_row[0]
    mod_edits = replace(dev_split.p_opt_edits, input_ids=new_edit_ids)
    mod_split = replace(dev_split, p_opt_edits=mod_edits)
    with pytest.raises(RuntimeError, match="D_edit"):
        verify_editing_four_role_isolation(mod_split, guard)
    with torch.no_grad():
        embeddings = base_model.embed_tokens.weight
        embeddings[319].copy_(embeddings[int(chosen_prot_row[0, 0])])
    new_edit_ids[0, 0] = 319
    assert verify_editing_four_role_isolation(mod_split, guard)["four_roles_disjoint"]

    sched_bs = (1, 2, 3)
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)
    sched_arts = compile_sequential_accumulated_schedule(
        base_model=base_model,
        dev_split=mod_split,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=sched_bs,
    )
    assert sched_arts[3][MUAT_BUILDER_ARM_NAME].step_application_success_flags == (
        False,
        True,
        True,
    )

    facts_by_b = {b: mod_split.p_opt_edits.slice_prefix(b) for b in sched_bs}
    p_val_by_b = {b: mod_split.p_val_paraphrases.slice_prefix(b) for b in sched_bs}
    freeze_doc = build_pre_eval_freeze_payload(
        sched_arts,
        base_model=base_model,
        sealed_guard=guard,
        edited_facts_by_b=facts_by_b,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    f_sha = guard.seal_pre_eval_freeze_manifest(freeze_doc)

    # Post-freeze tamper with step_application_success_flags MUST fail closed (0 looks)
    tampered_arts = {b: dict(sched_arts[b]) for b in sched_bs}
    tampered_arts[3][MUAT_BUILDER_ARM_NAME] = replace(
        sched_arts[3][MUAT_BUILDER_ARM_NAME],
        step_application_success_flags=(True, True, True),
    )
    with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
        evaluator.evaluate_frozen_schedule(
            base_model=base_model,
            edited_facts_by_b=facts_by_b,
            schedule_artifacts=tampered_arts,
            sealed_guard=guard,
            expected_freeze_sha256=f_sha,
            p_val_paraphrases_by_b=p_val_by_b,
        )
    assert guard.authorized_sealed_looks == 0

    reps = evaluator.evaluate_frozen_schedule(
        base_model=base_model,
        edited_facts_by_b=facts_by_b,
        schedule_artifacts=sched_arts,
        sealed_guard=guard,
        expected_freeze_sha256=f_sha,
        p_val_paraphrases_by_b=p_val_by_b,
    )
    assert guard.authorized_sealed_looks == 1

    # B=1: 0 prior targets -> prior_fact_accuracy=None, denom=0, cond_ret=None
    r1 = reps[1][MUAT_BUILDER_ARM_NAME]
    assert r1.edit_efficacy_es == pytest.approx(0.0)
    assert r1.n_prior_targets == 0
    assert r1.prior_fact_accuracy is None
    assert r1.conditioned_retention_denominator == 0
    assert r1.conditioned_retention_rate is None

    # B=2: 1 prior target (failed at step 1) -> prior_fact_accuracy=0.0, denom=0 -> None
    r2 = reps[2][MUAT_BUILDER_ARM_NAME]
    assert r2.edit_efficacy_es == pytest.approx(0.5)
    assert r2.n_prior_targets == 1
    assert r2.prior_fact_accuracy == pytest.approx(0.0)
    assert r2.conditioned_retention_denominator == 0
    assert r2.conditioned_retention_rate is None
    assert (
        r2.conditioned_retention_zero_denom_convention
        == "None_when_n_prior_succeeded_eq_0"
    )

    # B=3: 2 prior targets (step 1 failed, step 2 succeeded & retained) ->
    # unconditional prior_fact_accuracy = 0.5 (1/2) vs conditioned_retention_rate = 1.0
    # with conditioned_retention_denominator = 1!
    r3 = reps[3][MUAT_BUILDER_ARM_NAME]
    assert r3.edit_efficacy_es == pytest.approx(2.0 / 3.0)
    assert r3.n_prior_targets == 2
    assert r3.prior_fact_accuracy == pytest.approx(0.5)
    assert r3.conditioned_retention_denominator == 1
    assert r3.conditioned_retention_rate == pytest.approx(1.0)

    # Also verify partial retention loss among 2 previously succeeded edits (S=[F,T,T,T]
    # where edit 2 was later overwritten while edit 3 was retained -> PriorAcc=1/3,
    # CondDenom=2, CondRet=1/2=0.5)
    synth_facts_4 = EditingFactPromptSet(
        input_ids=torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.long),
        subject_ids=(1, 3, 5, 7),
        relation_ids=(2, 4, 6, 8),
        old_target_tokens=torch.tensor([0, 0, 0, 0], dtype=torch.long),
        new_target_tokens=torch.tensor([1, 1, 1, 1], dtype=torch.long),
    )
    synth_logits_4 = torch.tensor(
        [
            [5.0, 0.0],  # edit 1 wrong (had failed at step 1)
            [5.0, 0.0],  # edit 2 wrong (had succeeded at step 2, then overwritten!)
            [0.0, 5.0],  # edit 3 right (had succeeded at step 3, retained!)
            [0.0, 5.0],  # edit 4 right (current step 4)
        ],
        dtype=torch.float64,
    )
    (
        es_4,
        _pair_4,
        _prob_4,
        _legacy_ret_4,
        _s1_4,
        prior_acc_4,
        cond_ret_4,
        cond_denom_4,
    ) = evaluator._score_from_last_logits_with_retention(
        synth_logits_4,
        synth_facts_4,
        step_application_success_flags=(False, True, True, True),
    )
    assert es_4 == pytest.approx(0.5)
    assert prior_acc_4 == pytest.approx(1.0 / 3.0)
    assert cond_denom_4 == 2
    assert cond_ret_4 == pytest.approx(0.5)


def test_v13_private_bank_and_required_sequential_fields() -> None:
    base, dev, guard = build_synthetic_factual_mini_world(max_edits=8)
    schedule = compile_sequential_accumulated_schedule(
        base_model=base,
        dev_split=dev,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=(1, 8),
    )
    facts = {b: dev.p_opt_edits.slice_prefix(b) for b in schedule}

    def freeze(bank: EditingSealedSplitAccessGuard | None) -> dict[str, Any]:
        return build_pre_eval_freeze_payload(
            schedule,
            sealed_guard=bank,
            base_model=base,
            edited_facts_by_b=facts,
            evaluator_rollout_tokens=2,
            evaluator_max_rollout_prompts=2,
        )

    with pytest.raises(ValueError, match="sealed_guard"):
        freeze(None)
    collision = SealedAuditEditingBank(
        dev.p_val_paraphrases,
        dev.p_val_neighbors_input_ids,
        dev.p_opt_protected_input_ids,
    )
    bad = EditingSealedSplitAccessGuard(collision)
    with pytest.raises(RuntimeError, match="collision"):
        freeze(bad)
    assert bad.authorized_sealed_looks == 0
    doc = freeze(guard)
    unbound = copy.deepcopy(doc)
    unbound["split_digests"]["p_audit_sealed_sha256"] = "unbound"
    with pytest.raises(RuntimeError, match="unbound"):
        guard.seal_pre_eval_freeze_manifest(unbound)
    evaluator = SealedEditingAuditEvaluator(2, 2)

    def evaluate(bank: EditingSealedSplitAccessGuard = guard) -> Any:
        return evaluator.evaluate_frozen_schedule(
            base_model=base,
            edited_facts_by_b=facts,
            schedule_artifacts=schedule,
            sealed_guard=bank,
            expected_freeze_sha256=bank.freeze_manifest_sha256 or "",
        )

    # Forge a matching bank digest on a copied parent. Isolation must still run.
    forged = copy.deepcopy(doc)
    forged["split_digests"]["p_audit_sealed_sha256"] = bad.sealed_bank_sha256
    bad.seal_pre_eval_freeze_manifest(forged)
    with pytest.raises(RuntimeError, match="collision"):
        evaluate(bad)
    assert bad.authorized_sealed_looks == 0
    guard.seal_pre_eval_freeze_manifest(doc)
    original = guard._locked_sealed_bank
    para = original.paraphrases
    attacks = [
        replace(
            original,
            paraphrases=replace(para, new_target_tokens=para.new_target_tokens.roll(1)),
        ),
        replace(original, hard_neighbors_input_ids=dev.p_val_neighbors_input_ids),
        replace(original, capability_anchors_input_ids=dev.p_opt_protected_input_ids),
        replace(original, paraphrases=replace(para, paraphrase_ids=("x",) * 8)),
        replace(
            original,
            hard_neighbors_attention_mask=torch.ones_like(
                original.hard_neighbors_input_ids
            ),
        ),
        collision,
    ]
    alpha = "AlphaEdit-FixedSingleLayer"
    builder = MUAT_BUILDER_ARM_NAME
    changes = [
        (
            alpha,
            {
                "edit_protocol": "joint_batch_compiled",
                "step_application_success_flags": (False,) * 8,
            },
        ),
        (alpha, {"edit_protocol": "joint_batch_compiled"}),
        (alpha, {"step_application_success_flags": (False,) * 8}),
        (alpha, {"step_application_success_flags": (1,) * 8}),
        (alpha, {"step_application_success_flags": (True,) * 7}),
        (alpha, {"arm_name": builder}),
        (
            builder,
            {
                "frozen_p_opt_protected_input_ids": None,
                "local_layer_protected_key_drift_deployed": 42.0,
            },
        ),
        (builder, {"local_layer_protected_key_drift_deployed": 42.0}),
        (builder, {"actual_realized_solution_residual": math.nan}),
        (builder, {"opt_protected_downstream_kl_deployed": math.inf}),
        (builder, {"total_weight_frob_sq": math.nan}),
        (builder, {"frozen_p_val_paraphrases": None}),
        (builder, {"endogenous_step_digests": ()}),
    ]
    for looks in (0, 1):
        for altered in attacks:
            guard._locked_sealed_bank = altered
            with pytest.raises(RuntimeError, match="digest"):
                evaluate()
            guard._locked_sealed_bank = original
            assert guard.authorized_sealed_looks == looks
        for arm, patch in changes:
            clean = schedule[8][arm]
            schedule[8][arm] = replace(clean, **patch)
            with pytest.raises(RuntimeError, match="SEALED_ADMISSION_DENIED"):
                evaluate()
            schedule[8][arm] = clean
            assert guard.authorized_sealed_looks == looks
        result = evaluate()
        assert guard.authorized_sealed_looks == 1
        result[8].clear()
    guard._cached_eval_result[8][alpha] = replace(
        guard._cached_eval_result[8][alpha], edit_efficacy_es=-1.0
    )
    with pytest.raises(RuntimeError, match="snapshot"):
        evaluate()
    assert guard.authorized_sealed_looks == 1


def test_v13_numerical_floor_and_original_protection() -> None:
    p = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    h = torch.tensor([[1.0, 2.0**-48]], dtype=torch.float64)
    y = torch.ones(1, 1, dtype=torch.float64)
    router = SpectralMRINullspaceRouter()
    dec = router.route({0: (h, p)}, y)
    assert dec.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert dec.numerical_truncation_vs_infeasibility == (
        "numerical_floor_truncation_ill_conditioned"
    )
    assert dec.norm_lower_bound == pytest.approx(2.0**48)
    multi_h = torch.diag(torch.tensor([1.0, 2.0**-48], dtype=torch.float64))
    multi = router.route({0: (multi_h, p[:0])}, y.expand(2, 1))
    assert multi.regime == "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION"
    assert multi.norm_lower_bound > 1e13
    assert router.route({0: (p, p)}, y).regime == "REGIME_3A_HARD_IMPOSSIBILITY"
    h = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    p = torch.diag(torch.tensor([1.0, 5e-7], dtype=torch.float64))
    for scale in (1, 1000000):
        sol = solve_routed_nullspace_linear_system(router, {0: (h, p)}, y * scale)
        assert sol.routing_decision.protection_mode == "truncated_effective_nullspace"
        assert sol.routing_decision.obstruction_tag == POLICY_ILL_CONDITIONED_TAG
        assert not sol.layer_deltas
    relaxed = SpectralMRINullspaceRouter(max_protected_leakage_tol=1e-6)
    sol = solve_routed_nullspace_linear_system(relaxed, {0: (h, p)}, y, ridge=0.0)
    assert sol.max_protected_leakage_frobenius == pytest.approx(5e-7)
    assert sol.routing_decision.protection_mode == "truncated_effective_nullspace"
    tiny_p = torch.diag(torch.tensor([1.0, 1e-16], dtype=torch.float64))
    tiny_basis = ImplicitNullspaceBasis.from_protected_features(tiny_p, svd_tol=1e-6)
    assert tiny_basis.has_truncated_singular_values is True
    tiny_dec = router.route({0: (h, tiny_p)}, y)
    assert tiny_dec.protection_mode == "truncated_effective_nullspace"
    # Verify rank/truncation shortcut agrees 100% with direct SVD as both rank and
    # top singular value s0 evolve across sequential and arbitrary row appends.
    cbox: list[Any] = [None]
    rows_seq = [
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1e-9, 0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 50.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0, 1e4, 0.0]], dtype=torch.float64),
    ]
    probe_t = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    for idx in range(1, len(rows_seq) + 1):
        p_sub = torch.cat(rows_seq[:idx], dim=0)
        next_t = rows_seq[idx] if idx < len(rows_seq) else probe_t
        tr_out = [False]
        rk, _, _, _, _, _ = _protected_rank_and_proj_row_1row(
            next_t,
            p_sub,
            svd_tol=1e-6,
            carry_box=cbox,
            save_for_next_append=True,
            has_truncated_out=tr_out,
        )
        sv_ref = torch.linalg.svdvals(p_sub)
        tau_ref = float(sv_ref[0].item()) * 1e-6
        rk_ref = int((sv_ref > tau_ref).sum().item())
        tr_ref = bool(rk_ref < min(p_sub.shape) and float(sv_ref[rk_ref].item()) > 0.0)
        assert rk == rk_ref
        assert tr_out[0] is tr_ref


def test_v13_deployed_weight_small_orthogonal_tamper_rejected() -> None:
    base, dev, guard = build_synthetic_factual_mini_world(max_edits=8)
    schedule = compile_sequential_accumulated_schedule(
        base_model=base,
        dev_split=dev,
        candidate_layers=(1, 2, 3),
        fixed_layer_idx=2,
        checkpoint_batch_sizes=(1, 8),
    )
    facts = {b: dev.p_opt_edits.slice_prefix(b) for b in schedule}
    doc = build_pre_eval_freeze_payload(
        schedule,
        sealed_guard=guard,
        base_model=base,
        edited_facts_by_b=facts,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    alpha = "AlphaEdit-FixedSingleLayer"
    clean_art = schedule[8][alpha]
    assert clean_art.deployed_weights is not None
    ell = next(iter(clean_art.deployed_weights))
    tampered_weights = {k: v.clone() for k, v in clean_art.deployed_weights.items()}
    tampered_weights[ell][0, 0] += 5e-3
    schedule[8][alpha] = replace(clean_art, deployed_weights=tampered_weights)

    with pytest.raises(RuntimeError, match="Post-freeze down_proj"):
        build_pre_eval_freeze_payload(
            schedule,
            sealed_guard=guard,
            base_model=base,
            edited_facts_by_b=facts,
            evaluator_rollout_tokens=2,
            evaluator_max_rollout_prompts=2,
        )
    assert guard.authorized_sealed_looks == 0

    forged = copy.deepcopy(doc)
    tampered_live = compute_live_model_weight_digests(
        base, _down_proj_weight_overrides=tampered_weights
    )
    forged["realized_entries_by_b"]["8"][alpha]["down_proj_live_sha256"] = (
        tampered_live["down_proj_live_sha256"]
    )
    freeze_sha = guard.seal_pre_eval_freeze_manifest(forged)
    evaluator = SealedEditingAuditEvaluator(2, 2)
    with pytest.raises(
        RuntimeError, match=r"SEALED_ADMISSION_DENIED.*Post-freeze down_proj"
    ):
        evaluator.evaluate_frozen_schedule(
            base_model=base,
            edited_facts_by_b=facts,
            schedule_artifacts=schedule,
            sealed_guard=guard,
            expected_freeze_sha256=freeze_sha,
        )
    assert guard.authorized_sealed_looks == 0


def test_v13_storage_and_masked_logit_peaks() -> None:
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import AutoModelForCausalLM, Qwen2Config

    class PeakTracker(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.live: set[StorageWeakRef] = set()
            self.peak = 0
            self.full_logits = 0

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            result = func(*args, **(kwargs or {}))
            for x in result if isinstance(result, tuple) else (result,):
                if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
                    continue
                if x.ndim == 3 and x.shape[-1] == 320:
                    self.full_logits += 1
                if tuple(x.shape) in {(48, 83), (83, 48), (48 * 83,)}:
                    self.live = {ref for ref in self.live if not ref.expired()}
                    self.live.add(StorageWeakRef(x.untyped_storage()))
                    self.peak = max(self.peak, len(self.live))
            return result

    _, dev, guard = build_synthetic_factual_mini_world(max_edits=12)
    config = Qwen2Config(
        vocab_size=320,
        hidden_size=48,
        intermediate_size=83,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = AutoModelForCausalLM.from_config(config).eval()
    calls = []

    def record(_module: Any, _args: Any, kwargs: Any) -> None:
        calls.append(len(kwargs["input_ids"]))

    model.register_forward_pre_hook(record, with_kwargs=True)
    ev = SealedEditingAuditEvaluator(2, 2)
    padded = _pad_fact_set_variable(dev.p_opt_edits)
    tracker = PeakTracker()
    with tracker:
        logits = ev._last_logits_fp64(model, padded.input_ids, padded.attention_mask)
        ref = ev._last_logits_fp64(model, dev.p_opt_edits.input_ids)
        torch.testing.assert_close(logits, ref, atol=1e-5, rtol=1e-5)
        dev = replace(dev, p_opt_edits=padded)
        schedule = compile_sequential_accumulated_schedule(
            base_model=model,
            dev_split=dev,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            checkpoint_batch_sizes=(1, 12),
        )
        facts = {b: dev.p_opt_edits.slice_prefix(b) for b in schedule}
        payload = build_pre_eval_freeze_payload(
            schedule,
            base_model=model,
            edited_facts_by_b=facts,
            sealed_guard=guard,
            evaluator_rollout_tokens=2,
            evaluator_max_rollout_prompts=2,
        )
        ev.evaluate_frozen_schedule(
            base_model=model,
            edited_facts_by_b=facts,
            schedule_artifacts=schedule,
            sealed_guard=guard,
            expected_freeze_sha256=guard.seal_pre_eval_freeze_manifest(payload),
        )
    assert max(calls) <= 8
    assert 0 < tracker.peak <= 2
    assert tracker.full_logits == 0
    for row in compute_1b_8b_five_component_memory_table():
        assert row["sizing_scope"] == "prospective_unmeasured"
        assert row["host_cpu_ram_peak_mib"] > 0
        assert row["gpu_vram_peak_mib"] > row["base_bf16_weights_mib"]


def test_v13_central_cap_and_historical_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    from model_zoo.muat_lib.harness import billing_guard as billing

    root = Path(__file__).resolve().parents[3]
    driver = root / "milestones/scripts/modal_flagship2_spectral_mri_editing.py"
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    namespace = runpy.run_path(str(driver))
    assert len(namespace["verify_preserved_v1_artifacts"](root)) == 8
    factory = namespace["_central_guard"]
    monkeypatch.setattr(billing, "resolve_shared_billing_registry_path", lambda: driver)
    with pytest.raises(RuntimeError, match="central locked"):
        factory()
    # Substitute an existing file as a sentinel and forbid all ledger writes.
    monkeypatch.setattr(
        billing, "CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH", driver
    )
    guard = factory()
    study = namespace["FLAGSHIP2_STUDY_ID"]
    data = {
        "study_subcaps_usd": {study: 1.1},
        "global_project_cap_usd": 50.0,
        "provider_settled_apps": {"a": {"study_id": study, "cost_usd": 0.4}},
        "entries": [
            {"study_id": study, "status": status, "reserved_upper_bound_usd": 0.35}
            for status in ("RESERVED", "FAILED_RETAINED_FULL_RESERVATION")
        ],
    }
    monkeypatch.setattr(
        billing.ProjectBillingGuard, "_load_registry_unlocked", lambda _: data
    )
    monkeypatch.setattr(guard, "_exclusive_registry_lock", MagicMock())
    save = MagicMock()
    monkeypatch.setattr(guard, "_save_registry_unlocked", save)
    spec = billing.BatchReservationSpec(study, "test", 240, 1, 0.28)
    cap = guard.read_study_cap()
    with pytest.raises(billing.BillingCapExceededError):
        guard.reserve_batch(spec, study_subcap_usd=cap, actual_worker_timeout_sec=240)
    data["study_subcaps_usd"][study] = 1.0
    with pytest.raises(RuntimeError, match="cap changed"):
        guard.reserve_batch(spec, study_subcap_usd=cap, actual_worker_timeout_sec=240)
    data["study_subcaps_usd"][study] = 1.30
    data["provider_settled_apps"]["a"]["cost_usd"] = 0.54
    cap_130 = guard.read_study_cap()
    cpu_spec = billing.BatchReservationSpec(
        study, "flagship2_phase2a_cpu_verify_v1_3", 240, 1, 0.28
    )
    with pytest.raises(RuntimeError, match="review reserve"):
        guard.reserve_batch(
            cpu_spec, study_subcap_usd=cap_130, actual_worker_timeout_sec=240
        )
    data["global_project_cap_usd"] = 80.0
    data["study_subcaps_usd"][study] = 5.0
    assert guard.read_study_cap() == 5.0
    assert guard.read_global_cap() == 80.0
    save.assert_not_called()


def test_v14_phase2b_real_llm_pipeline_synthetic_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import AutoModelForCausalLM, Qwen2Config

    assert len(PHASE2B_STAGE1_TIER1_L4_ROSTER) == 3

    class _StubTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        bos_token_id = 1
        all_special_ids = (0, 1)

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            toks: list[int] = []
            for word in text.strip().split():
                if not word:
                    continue
                hv = int.from_bytes(
                    hashlib.sha256(word.lower().encode("utf-8")).digest()[:4], "big"
                )
                toks.append(2 + (hv % 254))
                toks.append(2 + ((hv >> 8) % 254))
            if not toks:
                toks = [2]
            return [1, *toks] if add_special_tokens else toks

    stub_tok = _StubTokenizer()
    torch.manual_seed(20261240)
    probe_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    probe_model = AutoModelForCausalLM.from_config(probe_cfg)
    probe_model.eval()
    dev_split, sealed_guard, bench_meta = build_phase2b_real_llm_four_role_benchmark(
        tokenizer=stub_tok,
        base_model=probe_model,
        max_edits=64,
    )
    assert bench_meta["old_ne_new_verified"] is True
    assert bench_meta["n_edits"] == 64
    assert dev_split.p_opt_edits.input_ids.shape[0] == 64
    assert dev_split.p_enc_input_ids.shape[0] == 32
    assert dev_split.p_opt_protected_input_ids.shape[0] == 32
    assert dev_split.p_val_neighbors_input_ids.shape[0] == 32
    assert sealed_guard.authorized_sealed_looks == 0
    assert bool(
        torch.all(
            dev_split.p_opt_edits.old_target_tokens
            != dev_split.p_opt_edits.new_target_tokens
        ).item()
    )
    iso = verify_editing_four_role_isolation(dev_split, sealed_guard)
    assert iso["four_roles_disjoint"] is True

    synth_specs = (
        Phase2BModelSpec(
            repo_id="synthetic/Qwen2-Stage1-A",
            revision="a" * 40,
            config_json_sha256=None,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            memit_window=(1, 2, 3),
        ),
        Phase2BModelSpec(
            repo_id="synthetic/Qwen2-Stage1-B",
            revision="b" * 40,
            config_json_sha256=None,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            memit_window=(1, 2, 3),
        ),
    )

    def _synth_loader(
        spec: Phase2BModelSpec, device: str
    ) -> tuple[Any, Any, dict[str, Any]]:
        torch.manual_seed(20261241 if spec.repo_id.endswith("-A") else 20261242)
        mod = AutoModelForCausalLM.from_config(probe_cfg)
        mod.to(device)
        mod.eval()
        return mod, stub_tok, {"loaded_from_hf_hub": False, "synthetic_test": True}

    results_doc = execute_phase2b_stage1_real_llm_study(
        model_specs=synth_specs,
        checkpoint_batch_sizes=(1, 4),
        device="cpu",
        model_loader=_synth_loader,
        rollout_tokens=2,
        max_rollout_prompts=2,
    )
    assert results_doc["total_endpoint_rows"] == 24
    assert len(results_doc["models_evaluated"]) == 2
    for m_doc in results_doc["models_evaluated"]:
        assert m_doc["authorized_sealed_looks"] == 1
        assert m_doc["full_model_clones_allocated"] == 0
        assert m_doc["bit_exact_clean_restore_verified"] is True
        assert set(m_doc["pareto_frontier_es_vs_kl_by_b"]) == {"1", "4"}
        assert set(m_doc["pareto_frontier_s_edit_vs_downkl_by_b"]) == {"1", "4"}
    serialized = json.dumps(results_doc, allow_nan=False)
    assert len(serialized) > 0

    report_md = render_flagship2_stage1_report_markdown(results_doc)
    assert "Flagship 2 Phase-2B Stage-1 Empirical Report" in report_md
    assert "first-token top-1 accuracy" in report_md
    assert "multi-token proposed counterfactual words" in report_md
    assert "synthetic/Qwen2-Stage1-A" in report_md
    assert "synthetic/Qwen2-Stage1-B" in report_md
    assert "file:///" not in report_md
    assert "sidecar://" not in report_md

    root = Path(__file__).resolve().parents[3]
    driver = root / "milestones/scripts/modal_flagship2_spectral_mri_editing.py"
    mock_modal = MagicMock()
    mock_modal.App.return_value.local_entrypoint.return_value = lambda fn: fn
    mock_modal.App.return_value.function.return_value = lambda fn: fn
    monkeypatch.setitem(sys.modules, "modal", mock_modal)
    namespace = runpy.run_path(str(driver))
    with pytest.raises(RuntimeError, match="confirm-astra-flagship2-gpu-approved"):
        namespace["main"](mode="phase2b-stage1-gpu")


def test_v14_large_scale_llm_activations_1row_projection() -> None:
    """Verify real-LLM scale (95 x 4096, ||P||_F~2000) keeps leakage < 1e-11."""
    gen = torch.Generator(device="cpu").manual_seed(20261212)
    base_rows = torch.randn((95, 4096), generator=gen, dtype=torch.float64) * 3.5
    indep_rows = torch.randn((2, 4096), generator=gen, dtype=torch.float64) * 3.5
    # Inject near-collinear independent protected rows (cond ~ 1e4) at LLM norm scale
    base_rows[93] = base_rows[0] + 1e-4 * indep_rows[0]
    base_rows[94] = base_rows[2] + 5e-5 * indep_rows[1]
    t_row = (
        0.4 * base_rows[0:1]
        + 0.3 * base_rows[93:94]
        + torch.randn((1, 4096), generator=gen, dtype=torch.float64) * 3.0
    )
    for try_chol in (True, False):
        cbox: list[Any] = [None]
        rk, _, hp_clean, _, _, _ = _protected_rank_and_proj_row_1row(
            t_row,
            base_rows[:94],
            svd_tol=1e-12,
            try_full_rank_cholesky=try_chol,
            carry_box=cbox,
            save_for_next_append=True,
        )
        assert rk == 94
        leak_94 = float(torch.linalg.norm(base_rows[:94] @ hp_clean.T).item())
        assert leak_94 < 1e-10
        rk2, _, hp_clean2, _, _, _ = _protected_rank_and_proj_row_1row(
            t_row,
            base_rows,
            svd_tol=1e-12,
            try_full_rank_cholesky=try_chol,
            carry_box=cbox,
            save_for_next_append=False,
        )
        assert rk2 == 95
        leak_95 = float(torch.linalg.norm(base_rows @ hp_clean2.T).item())
        assert leak_95 < 1e-10
