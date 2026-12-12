"""Unit tests & subsecond F1..F8 red-team falsifiers for Flagship 2 Spectral MRI."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
    BANNED_HF_UPLOAD_IDENTIFIERS,
    HARD_IMPOSSIBILITY_TAG,
    EditingFactPromptSet,
    EditingSealedSplitAccessGuard,
    FourRoleEditingSplit,
    ImplicitNullspaceBasis,
    MatchedAccessEditingChallengerSuite,
    MiniatureCausalTransformerLM,
    SealedAuditEditingBank,
    SpectralMRIImplicitEditor,
    SpectralMRINullspaceRouter,
    build_synthetic_factual_mini_world,
    compute_layer_spectral_mri,
    compute_mri_collateral_drift_calibration_r2,
    get_mlp_down_proj_linear,
    harmonic_editing_score,
    run_all_flagship2_subsecond_falsifiers,
    run_f1_norm_amplification_falsifier,
    run_f2_implicit_parity_and_8b_memory_falsifier,
    run_f3_crowded_multilayer_routing_falsifier,
    run_f4_uncrowded_single_layer_falsifier,
    run_f5_hard_impossibility_abstention_falsifier,
    run_f6_matched_access_challenger_fairness_falsifier,
    run_f7_sealed_guard_and_ast_falsifier,
    run_f8_sequential_batch_capacity_falsifier,
    solve_implicit_nullspace_update,
    theoretical_nullspace_norm_amplification,
    verify_ast_gpu_gates_and_zero_hf_uploads,
    verify_editing_four_role_isolation,
    verify_matched_access_fairness,
)


def test_theoretical_norm_amplification_identity_f1() -> None:
    res = run_f1_norm_amplification_falsifier()
    assert res["passed"] is True
    assert res["max_rel_err"] < 1e-10
    assert math.isclose(
        theoretical_nullspace_norm_amplification(0.5), 4.0 / 3.0, rel_tol=1e-12
    )
    assert theoretical_nullspace_norm_amplification(0.95) > (
        theoretical_nullspace_norm_amplification(0.80)
    )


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


def test_layer_spectral_mri_composes_base_m4_report() -> None:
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
    assert rep.spectral_mri_amplification == pytest.approx(
        1.0 / (1.0 - 0.64), rel=1e-10
    )
    assert rep.projected_target_rank == 1
    assert rep.unachievable_residual_frobenius < 1e-11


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
    assert sum(res["conductance_weights"]) == pytest.approx(1.0, abs=1e-12)
    assert res["selected_layers"] == sorted(res["selected_layers"])


def test_router_regime3_hard_impossibility_and_editor_abstention_f5() -> None:
    res = run_f5_hard_impossibility_abstention_falsifier()
    assert res["passed"] is True
    assert res["abstained"] is True
    assert res["obstruction_tag"] == HARD_IMPOSSIBILITY_TAG

    # Also test end-to-end SpectralMRIImplicitEditor fail-closed abstention when
    # protected prompts contain the exact target prompt features!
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
    split_imp = FourRoleEditingSplit(
        p_enc_input_ids=torch.tensor([[0, 1, 3, 4, 7]], dtype=torch.long),
        p_opt_edits=edits,
        p_opt_protected_input_ids=same_ids.clone(),
        p_val_paraphrases=edits,
        p_val_neighbors_input_ids=same_ids.clone(),
    )
    editor = SpectralMRIImplicitEditor()
    w_before = get_mlp_down_proj_linear(model, 1).weight.detach().clone()
    art = editor.compile_edits(model, split_imp, (1, 2))
    assert art.routing_decision is not None
    assert art.routing_decision.abstained is True
    assert art.routing_decision.obstruction_tag == HARD_IMPOSSIBILITY_TAG
    assert art.n_layers_edited == 0
    assert art.total_weight_frob_sq == 0.0
    w_after = get_mlp_down_proj_linear(art.edited_model, 1).weight
    assert torch.equal(w_before, w_after)


def test_four_role_probe_isolation_catches_prompt_and_storage_leaks() -> None:
    _model, dev_split, guard = build_synthetic_factual_mini_world(max_edits=8)
    clean_iso = verify_editing_four_role_isolation(dev_split, guard)
    assert clean_iso["four_roles_disjoint"] is True

    # 1. Duplicate prompt row across P_enc and P_opt
    leaked_enc = dev_split.p_opt_edits.input_ids[:2].clone()
    bad_prompt_split = replace(dev_split, p_enc_input_ids=leaked_enc)
    with pytest.raises(RuntimeError, match="4-role prompt collision"):
        verify_editing_four_role_isolation(bad_prompt_split, guard)

    # 2. Aliased underlying tensor storage across P_enc and P_val_neighbors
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


def test_matched_access_challenger_fairness_and_tamper_detection_f6() -> None:
    res = run_f6_matched_access_challenger_fairness_falsifier()
    assert res["passed"] is True

    model, dev_split, _guard = build_synthetic_factual_mini_world(max_edits=4)
    editor = SpectralMRIImplicitEditor()
    challengers = MatchedAccessEditingChallengerSuite()
    muat_art = editor.compile_edits(model, dev_split, (1, 2, 3), num_edits_b=4)
    chal_arts = challengers.compile_all_challengers(
        model, dev_split, (1, 2, 3), fixed_layer_idx=2, num_edits_b=4
    )
    tampered_rec = replace(
        chal_arts["ROME-SequentialRank1"].access_record, linalg_dtype="torch.float32"
    )
    chal_arts["ROME-SequentialRank1"] = replace(
        chal_arts["ROME-SequentialRank1"], access_record=tampered_rec
    )
    with pytest.raises(RuntimeError, match="!= FP64"):
        verify_matched_access_fairness(muat_art, chal_arts)


def test_sealed_split_access_guard_break_in_and_immutable_seal_f7() -> None:
    res = run_f7_sealed_guard_and_ast_falsifier()
    assert res["passed"] is True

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


def test_harmonic_score_and_mri_calibration_r2() -> None:
    assert harmonic_editing_score(0.0, 0.9, 0.9) == 0.0
    assert harmonic_editing_score(0.8, 0.8, 0.8) == pytest.approx(0.8, abs=1e-12)

    kappas = [1.0, 2.0, 5.0, 12.0, 25.0]
    kls = [0.002 + 0.004 * k for k in kappas]
    cal = compute_mri_collateral_drift_calibration_r2(kappas, kls)
    assert cal["r_squared"] == pytest.approx(1.0, abs=1e-12)
    assert cal["slope"] == pytest.approx(0.004, abs=1e-12)


def test_sequential_batch_capacity_curve_and_cell_parity_f8() -> None:
    res = run_f8_sequential_batch_capacity_falsifier(batch_sizes=(1, 8, 32, 64))
    assert res["passed"] is True
    rows = res["curve_rows"]
    assert len(rows) == 4
    # At B=1 uncrowded single-layer routing applies; at B=64 crowded multi-layer applies
    assert rows[0]["muat_regime"] == "REGIME_1_SINGLE_LAYER_NULLSPACE"
    assert rows[0]["muat_n_layers"] == 1
    assert rows[-1]["muat_regime"] == "REGIME_2_MULTI_LAYER_NULLSPACE"
    assert rows[-1]["muat_n_layers"] >= 2
    assert rows[-1]["muat_s_edit"] > rows[-1]["naive_s_edit"]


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


def test_full_subsecond_falsifier_suite_under_one_second() -> None:
    summary = run_all_flagship2_subsecond_falsifiers()
    assert summary["all_passed"] is True
    assert summary["subsecond_contract_met"] is True
    assert summary["total_elapsed_sec"] < 1.0
