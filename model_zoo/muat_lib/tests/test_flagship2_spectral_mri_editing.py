"""Unit tests & subsecond F1..F8 red-team falsifiers for Flagship 2 (v1.1)."""
from __future__ import annotations

import copy
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
    ALL_SIX_MATCHED_ARM_NAMES,
    BANNED_HF_UPLOAD_IDENTIFIERS,
    HARD_IMPOSSIBILITY_TAG,
    MUAT_BUILDER_ARM_NAME,
    POLICY_ILL_CONDITIONED_TAG,
    ROUTER_LINEARIZED_MODEL_SCOPE,
    EditingFactPromptSet,
    EditingSealedSplitAccessGuard,
    FourRoleEditingSplit,
    ImplicitNullspaceBasis,
    MatchedAccessEditingChallengerSuite,
    MiniatureCausalTransformerLM,
    SealedAuditEditingBank,
    SealedEditingAuditEvaluator,
    SpectralMRIImplicitEditor,
    SpectralMRINullspaceRouter,
    audit_and_smoke_serial_microbatched_hf_editing,
    build_pre_eval_freeze_payload,
    build_synthetic_factual_mini_world,
    compute_1b_8b_five_component_memory_table,
    compute_layer_spectral_mri,
    compute_mri_collateral_drift_calibration_r2,
    compute_p_enc_layer_sensing,
    exact_single_vector_neighbor_perturbation_norm,
    exact_single_vector_nullspace_amplification,
    extract_last_token_keys_and_residual,
    get_mlp_down_proj_linear,
    harmonic_editing_score,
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
    score_compiled_model_on_p_val,
    solve_implicit_nullspace_update,
    solve_routed_nullspace_linear_system,
    theoretical_nullspace_norm_amplification,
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
    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)

    muat_art = editor.compile_edits(base_model, dev_split, (1, 2, 3), num_edits_b=4)
    chal_arts = challengers.compile_all_challengers(
        base_model, dev_split, (1, 2, 3), fixed_layer_idx=2, num_edits_b=4
    )
    all_arts = {MUAT_BUILDER_ARM_NAME: muat_art, **chal_arts}
    facts_4 = dev_split.p_opt_edits.slice_prefix(4)

    # Case A: Post-freeze down_proj weight zeroing BEFORE first sealed look ->
    # MUST raise RuntimeError immediately with authorized_sealed_looks == 0!
    guard_tamper = template_guard.clone_fresh_unsealed()
    tamper_arts = {
        k: replace(
            v,
            edited_model=(
                v.edited_model.clone_for_down_proj_edit()  # type: ignore[attr-defined]
            ),
        )
        for k, v in all_arts.items()
    }
    freeze_doc_a = build_pre_eval_freeze_payload(
        tamper_arts,
        base_model=base_model,
        sealed_guard=guard_tamper,
        evaluator_rollout_tokens=2,
        evaluator_max_rollout_prompts=2,
    )
    sha_a = guard_tamper.seal_pre_eval_freeze_manifest(freeze_doc_a)

    # Zero out realized down_proj weights post-freeze without touching metadata!
    with torch.no_grad():
        get_mlp_down_proj_linear(
            tamper_arts["AlphaEdit-FixedSingleLayer"].edited_model, 2
        ).weight.zero_()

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
    with torch.no_grad():
        get_mlp_down_proj_linear(
            all_arts["ROME-SequentialRank1"].edited_model, 2
        ).weight.add_(0.5)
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
    sha1 = guard.seal_pre_eval_freeze_manifest({"v": 1})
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
    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()
    evaluator = SealedEditingAuditEvaluator(rollout_tokens=2, max_rollout_prompts=2)

    muat_art = editor.compile_edits(base_model, dev_split, (1, 2, 3), num_edits_b=2)
    chal_arts = challengers.compile_all_challengers(
        base_model, dev_split, (1, 2, 3), fixed_layer_idx=2, num_edits_b=2
    )
    all_arts = {MUAT_BUILDER_ARM_NAME: muat_art, **chal_arts}
    facts_2 = dev_split.p_opt_edits.slice_prefix(2)

    guard_s = template_guard.clone_fresh_unsealed()
    f_doc = build_pre_eval_freeze_payload(
        {2: all_arts},
        base_model=base_model,
        sealed_guard=guard_s,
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
        muat_art, edited_model=isolated_head_model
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
