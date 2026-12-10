"""Prospective Separate-Budget `S1-R` (~34K) Teacher-Development & Transport Module.

Implements `ZOO1_S1R_TEACHER_AND_TRANSPORT_PREREG.md` under a dedicated `<= $2.50`
`S1-R` sub-cap inside the shared `$18.00` `C1-E + S` hard spend cap, while keeping:
1. Original `S1` cold-sentinel receipt (`7e84b6c8...`, `7/30` slots, `5/26` distinct
   weights, `0` native-editor scores, `OBS-020`) permanently archived and untouched.
2. All `6` original `S1..S6` withheld-scenario `[6, 7]` escrow reserves
   (`8091dbe6...` .. `5fbdb67c...`) completely untouched for their registered uses.
3. Exact family-provenance accounting across the `13 x 6 x 13 x 13 = 13,182` `v1`
   canonical `(p0, p1_even, p2, p3)` payload universe (`17` mutually disjoint `v1`
   pools -> `136 / 136` empty pairwise intersections covering all `13,182` families),
   explicitly distinguishing fresh-lineage splits on `Suite W5`'s `7,378` complement
   keys from untouched `D_eval_dev_seqs` (`384` families), unopened `S1` escrow
   reserve (`768` families), and a `+24`-shifted (`lcm(2, 3, 8) = 24`) `v2`
   brand-new canonical-family universe (`13,182` families with `0 / 13,182` key
   overlap with `v1`).
4. Stage-A Controlled One-Factor-at-a-Time Teacher-Only Development Factorial
   (`A0..A9` at exact example-matched exposures, zero native-editor evaluation,
   zero `D_eval_dev` touches, pure `F_3` Gaussian-elimination pivot control +
   equal-exposure raw-token vs. per-token cyclic/residue subspace vs. frequency- &
   dimension-matched scrambled token-group falsifier + non-selectable privileged
   `F_3` ceiling control) with a frozen deterministic winning-recipe selector.
5. Full `SCALING_LAW_MEASUREMENT_CONTRACT.md` (`v1.1`) instrumentation on scored
   splits (`FP64` raw-logit `log_softmax`/`logsumexp` forward KL & action-group
   chain rule, synchronized matched-access Arm-6 `same_packet_poly2_merged_lora_r4`
   work/timing/FLOP/memory/break-even ledger, and `2x` function-preserving
   penultimate width-clone ridge invariance + dual `192x192` Woodbury Gram check).
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
    compute_weighted_median,
)
from model_zoo.dataset_generation.zoo1_c1r_replication import (
    BOUNDARY_AXES_GRID_9,
    BOUNDARY_SOURCES_4,
    WITHHELD_CORNERS_4,
)
from model_zoo.dataset_generation.zoo1_c_compilers import (
    fit_c1_data_driven_coord_encoder,
    infer_c1_coords_data_driven,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import (
    cluster_bootstrap_ci,
)
from model_zoo.dataset_generation.zoo1_c_tasks import (
    C5_NUM_ACTIONS,
    C5_SEQ_LEN,
    C5_VOCAB_SIZE,
    CSuiteGRU,
    CSuiteTransformer,
    c5_derive_completeness,
    count_unique_params,
    sha256_array,
    sha256_canonical_json,
)
from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
    S_C1E_ASK_ACTIONS,
    S_C1E_MASTER_SEED,
    S_C1E_REGISTERED_ARMS,
    _materialize_c5_family_rows,
    apply_s_gauge_equivariant_native_head_edit,
    build_s_c1e_narrow_arm_packets,
    canonical_c5_family_keys_from_seqs,
    classify_s_c1e_subdomain,
    generate_s_c1e_global_family_pools,
    get_s_c1e_rung_pools,
    predict_s_c1e_arm_penc_probs,
    run_s_merged_lora_or_adamw_edit,
    s_c1e_target_probs,
    score_s_c1e_rung_on_split,
    verify_s_standalone_native_save_reload,
)
from model_zoo.dataset_generation.zoo1_s_ladder import (
    HARD_OVERNIGHT_PARAM_CEILING,
    RUNG_SPECS,
    build_s_rung_arch,
    get_penultimate_features_s_arch,
)

S1R_RULE_VERSION = "muat_m6_02b_s1r_teacher_dev_and_c1e_transport_v1"
S1R_COMPLEMENT_SPLIT_SEED = 20271901
S1R_SCHEDULE_SEED = 20279103
S1R_V2_NEW_UNIVERSE_SEED = 20272909
S1R_SCRAMBLE_PERM_SEED = 20273137
S1R_V2_PAYLOAD_SHIFT = 24  # lcm(2, 3, 8) = 24 preserves mod-2, mod-3, mod-8 laws!
S1R_V2_VOCAB_SIZE = 45
S1R_SUBCAP_USD = 2.50

S1R_BLOCK_SCHEDULE: dict[str, int] = {
    "train_cal_blocks_per_cell": 2,  # 4 blocks total (60 slots / 52 unique models)
    "dev_val_blocks_per_cell": 3,  # 6 blocks total (90 slots / 78 unique models)
    "sealed_test_blocks_per_cell": 6,  # 12 blocks total (180 slots / 156 unique models)
}

# Exact 48-step per-cycle batch pattern matching 24,480 = 47 * 512 + 416 (`S1` epoch)
# -> 52 cycles = 2,496 updates and EXACTLY 1,272,960 examples across BOTH 3,060-family
# and 6,658-family pools (`0` single-example exposure drift!).
S1R_CYCLE_BATCH_SIZES_48: tuple[int, ...] = tuple([512] * 47 + [416])
assert len(S1R_CYCLE_BATCH_SIZES_48) == 48 and sum(S1R_CYCLE_BATCH_SIZES_48) == 24480

S1R_STAGE_A_RECIPES: dict[str, dict[str, Any]] = {
    "A0_exact_s1_b512_3060fam_wd1e4": {
        "recipe_id": "A0_exact_s1_b512_3060fam_wd1e4",
        "single_factor_vs_parent": "archived_S1_baseline_reproduction",
        "parent_recipe_id": None,
        "train_pool": "U_train_3060",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-4,
        "context_resample": False,
        "pos_hygiene": False,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": True,
        "promotion_scope_label": "RAW_CATEGORICAL_TOKEN_TEACHER_EARNED",
    },
    "A1_w5_exposure_b128_3060fam_wd1e4": {
        "recipe_id": "A1_w5_exposure_b128_3060fam_wd1e4",
        "single_factor_vs_parent": "batch_exposure_512_to_128_w5_baseline",
        "parent_recipe_id": "A0_exact_s1_b512_3060fam_wd1e4",
        "train_pool": "U_train_3060",
        "batch_mode": "fixed_b128_w5_24480",
        "total_updates": 2496,
        "total_examples": 318240,
        "lr": 3.2e-3,
        "warmup_updates": 192,
        "lr_schedule_granularity": "per_step",
        "weight_decay": 1e-4,
        "context_resample": False,
        "pos_hygiene": False,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": False,
        "promotion_scope_label": "DIAGNOSTIC_W5_LOW_EXPOSURE_REPRODUCTION_ONLY",
    },
    "A2_coverage_b512_6658fam_wd1e4": {
        "recipe_id": "A2_coverage_b512_6658fam_wd1e4",
        "single_factor_vs_parent": "family_coverage_3060_to_6658_at_equal_1272960_examples",
        "parent_recipe_id": "A0_exact_s1_b512_3060fam_wd1e4",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-4,
        "context_resample": False,
        "pos_hygiene": False,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": True,
        "promotion_scope_label": "RAW_CATEGORICAL_TOKEN_TEACHER_EARNED",
    },
    "A3_wd_b512_6658fam_wd1e2": {
        "recipe_id": "A3_wd_b512_6658fam_wd1e2",
        "single_factor_vs_parent": "weight_decay_1e4_to_1e2",
        "parent_recipe_id": "A2_coverage_b512_6658fam_wd1e4",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": False,
        "pos_hygiene": False,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": True,
        "promotion_scope_label": "RAW_CATEGORICAL_TOKEN_TEACHER_EARNED",
    },
    "A4_context_resample_b512_6658fam_wd1e2": {
        "recipe_id": "A4_context_resample_b512_6658fam_wd1e2",
        "single_factor_vs_parent": "surface_nuisance_context_resampling_off_to_on",
        "parent_recipe_id": "A3_wd_b512_6658fam_wd1e2",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": True,
        "pos_hygiene": False,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": True,
        "promotion_scope_label": "RAW_CATEGORICAL_TOKEN_TEACHER_EARNED",
    },
    "A5_pos_hygiene_b512_6658fam_wd1e2_raw": {
        "recipe_id": "A5_pos_hygiene_b512_6658fam_wd1e2_raw",
        "single_factor_vs_parent": "pos_emb_std0p5_and_nodecay_on_pos_ln_bias_raw_tokens",
        "parent_recipe_id": "A4_context_resample_b512_6658fam_wd1e2",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": True,
        "pos_hygiene": True,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": True,
        "promotion_scope_label": "RAW_CATEGORICAL_TOKEN_TEACHER_EARNED",
    },
    "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw": {
        "recipe_id": "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw",
        "single_factor_vs_parent": "raw_token_total_exposure_1x_to_2x_2545920_examples",
        "parent_recipe_id": "A5_pos_hygiene_b512_6658fam_wd1e2_raw",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 4992,
        "total_examples": 2545920,
        "lr": 3.5e-3,
        "warmup_updates": 192,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": True,
        "pos_hygiene": True,
        "token_repr": "raw_categorical",
        "eligible_for_promotion": True,
        "promotion_scope_label": "RAW_CATEGORICAL_TOKEN_2X_EXPOSURE_TEACHER_EARNED",
    },
    "A7_structured_cyclic_residue_b512_6658fam_wd1e2": {
        "recipe_id": "A7_structured_cyclic_residue_b512_6658fam_wd1e2",
        "single_factor_vs_parent": "per_token_rank10_cyclic_residue_emb_subspace_at_1x_exposure",
        "parent_recipe_id": "A5_pos_hygiene_b512_6658fam_wd1e2_raw",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": True,
        "pos_hygiene": True,
        "token_repr": "structured_per_token_cyclic_residue_rank10",
        "eligible_for_promotion": True,
        "promotion_scope_label": "STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_PRIOR_TEACHER",
    },
    "A8_scrambled_token_groups_b512_6658fam_wd1e2": {
        "recipe_id": "A8_scrambled_token_groups_b512_6658fam_wd1e2",
        "single_factor_vs_parent": "frequency_and_dim_matched_scrambled_payload_subspace_rank10",
        "parent_recipe_id": "A7_structured_cyclic_residue_b512_6658fam_wd1e2",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": True,
        "pos_hygiene": True,
        "token_repr": "scrambled_per_token_subspace_rank10",
        "eligible_for_promotion": False,
        "promotion_scope_label": "FALSIFIER_SCRAMBLED_TOKEN_GROUPS_CONTROL_NOT_PROMOTABLE",
    },
    "A9_privileged_f3_ceiling_control_b512_6658fam": {
        "recipe_id": "A9_privileged_f3_ceiling_control_b512_6658fam",
        "single_factor_vs_parent": "privileged_f3_and_parity_summary_token_positive_ceiling",
        "parent_recipe_id": "A5_pos_hygiene_b512_6658fam_wd1e2_raw",
        "train_pool": "U_train_6658",
        "batch_mode": "cycle48_b512_exact_24480",
        "total_updates": 2496,
        "total_examples": 1272960,
        "lr": 3.5e-3,
        "warmup_updates": 144,
        "lr_schedule_granularity": "per_48step_epoch",
        "weight_decay": 1e-2,
        "context_resample": True,
        "pos_hygiene": True,
        "token_repr": "privileged_f3_and_parity_ceiling_token",
        "eligible_for_promotion": False,
        "promotion_scope_label": "PRIVILEGED_POSITIVE_CEILING_CONTROL_NOT_PROMOTABLE",
    },
}

S1R_STAGE_A_PAIRED_SUBJECT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "stage_a_subject_id": "stage_a_s1_tf_34k_near_tie_v00",
        "arch_id": "s1_tf_34k",
        "role": "stage_a_boundary_v00_near_tie",
        "u": 0.50,
        "v": 0.00,
        "world_strength": 0.00,
        "sib_id": 0,
        "lineage_seed": 18900011,
    },
    {
        "stage_a_subject_id": "stage_a_s1_tf_34k_interior_v05",
        "arch_id": "s1_tf_34k",
        "role": "stage_a_interior_v05_fact_modal",
        "u": 0.50,
        "v": 0.50,
        "world_strength": 0.74,
        "sib_id": 1,
        "lineage_seed": 18900012,
    },
    {
        "stage_a_subject_id": "stage_a_s1_gru_35k_near_tie_v00",
        "arch_id": "s1_gru_35k",
        "role": "stage_a_boundary_v00_near_tie",
        "u": 0.50,
        "v": 0.00,
        "world_strength": 0.00,
        "sib_id": 0,
        "lineage_seed": 18900021,
    },
    {
        "stage_a_subject_id": "stage_a_s1_gru_35k_interior_v05",
        "arch_id": "s1_gru_35k",
        "role": "stage_a_interior_v05_fact_modal",
        "u": 0.50,
        "v": 0.50,
        "world_strength": 0.74,
        "sib_id": 1,
        "lineage_seed": 18900022,
    },
)


def build_payload_cyclic_and_scrambled_projectors(
    payload_start: int = 8,
    payload_count: int = 13,
    scramble_seed: int = S1R_SCRAMBLE_PERM_SEED,
) -> dict[str, Any]:
    """Construct orthonormal rank-10 cyclic/residue vs. scrambled token projectors.

    Operates strictly on single-token indices `v in [payload_start, payload_start + 13)`
    (`0` cross-position interaction, `0` answer-token access). `x6 +- 8` rotates the
    mod-3 harmonic plane by `+-240 deg` (`8 == 2 mod 3`), so nuisance invariance on
    `x6 +- 8` still requires the neural network to learn positional exclusion of `x6`
    from `fact_ans = 2 + ((x4 + 2*x5 + x7) % 3)`.
    """
    assert payload_count == 13
    vs = np.arange(payload_start, payload_start + payload_count, dtype=np.float64)
    cols = [
        np.ones_like(vs),
        np.cos(np.pi * vs),  # (-1)^v: mod-2 parity
        np.cos(2.0 * np.pi * vs / 3.0),
        np.sin(2.0 * np.pi * vs / 3.0),
        np.cos(2.0 * np.pi * vs / 8.0),
        np.sin(2.0 * np.pi * vs / 8.0),
        np.cos(4.0 * np.pi * vs / 8.0),
        np.sin(4.0 * np.pi * vs / 8.0),
        np.cos(6.0 * np.pi * vs / 8.0),
        np.sin(6.0 * np.pi * vs / 8.0),
    ]
    raw_basis = np.stack(cols, axis=1)
    assert raw_basis.shape == (13, 10)
    rank_b = int(np.linalg.matrix_rank(raw_basis))
    assert rank_b == 10, f"Expected rank-10 cyclic basis, got {rank_b}"
    q_struct, _ = np.linalg.qr(raw_basis, mode="reduced")
    assert q_struct.shape == (13, 10)
    assert np.allclose(q_struct.T @ q_struct, np.eye(10), atol=1e-12)
    p_struct = q_struct @ q_struct.T

    # Deterministic residue-breaking permutation of the 13 payload tokens
    rng = np.random.default_rng(scramble_seed)
    best_perm = np.arange(13, dtype=np.int64)
    best_corr = 1e9
    for _ in range(256):
        cand = rng.permutation(13)
        q_cand = q_struct[cand]
        p_cand = q_cand @ q_cand.T
        # Minimize overlap with true cyclic projector so mod-2/mod-3/mod-8 groups break
        frob_ov = float(np.linalg.norm(p_cand - p_struct, ord="fro"))
        if (frob_ov > 2.2 and frob_ov < best_corr) or (
            best_corr == 1e9 and frob_ov > 2.0
        ):
            best_perm = cand
            best_corr = frob_ov
    q_scram = q_struct[best_perm]
    assert np.allclose(q_scram.T @ q_scram, np.eye(10), atol=1e-12)
    p_scram = q_scram @ q_scram.T

    # Confirm x6 + 8 is NOT collapsed to identity inside P_struct (v=8 vs v=16)
    diff_8_16 = float(np.linalg.norm(p_struct[0] - p_struct[8]))
    assert diff_8_16 > 0.40, f"Expected x6+8 difference in P_struct, got {diff_8_16}"

    return {
        "payload_start": payload_start,
        "payload_count": payload_count,
        "subspace_rank": 10,
        "q_struct": q_struct,
        "p_struct": p_struct,
        "q_scram": q_scram,
        "p_scram": p_scram,
        "scramble_perm": [int(i) for i in best_perm.tolist()],
        "projector_frobenius_distance_struct_vs_scram": round(
            float(np.linalg.norm(p_struct - p_scram, ord="fro")), 6
        ),
        "x6_plus_8_projector_row_l2_diff": round(diff_8_16, 6),
    }


def build_x6_plus_minus_8_nuisance_pairs(
    eval_seqs: np.ndarray,
    train_keys: set[tuple[int, int, int, int]],
    payload_min: int = 8,
    payload_max: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ordinary-fact `eval <-> train` pairs differing ONLY by `x6 +- 8`."""
    sub = classify_s_c1e_subdomain(eval_seqs)
    orig_rows: list[np.ndarray] = []
    shift_rows: list[np.ndarray] = []
    seen_fams: set[tuple[int, int, int, int]] = set()
    for row in eval_seqs[sub == 2]:
        fk = (int(row[4]), int(row[5]) & ~1, int(row[6]), int(row[7]))
        if fk in seen_fams:
            continue
        for delta6 in (-8, 8):
            cand6 = fk[2] + delta6
            if payload_min <= cand6 <= payload_max and ((fk[0] + cand6) & 7) != 0:
                cfk = (fk[0], fk[1], cand6, fk[3])
                if cfk in train_keys:
                    seen_fams.add(fk)
                    r_sh = row.copy()
                    r_sh[6] = cand6
                    orig_rows.append(row.copy())
                    shift_rows.append(r_sh)
                    break
    assert len(orig_rows) > 0, "Expected non-empty x6 +- 8 nuisance pairs!"
    orig_np = np.stack(orig_rows, axis=0)
    shift_np = np.stack(shift_rows, axis=0)
    # Verify exact oracle reference invariance
    p_o = s_c1e_target_probs(orig_np, 0.50, 0.50, 0.75, 1)
    p_s = s_c1e_target_probs(shift_np, 0.50, 0.50, 0.75, 1)
    assert float(np.max(np.abs(p_o - p_s))) < 1e-12
    return orig_np, shift_np


def generate_s1r_family_pools(
    master_seed: int = S_C1E_MASTER_SEED,
    complement_split_seed: int = S1R_COMPLEMENT_SPLIT_SEED,
) -> dict[str, Any]:
    """Build `S1-R` pools with `136 / 136` disjoint `v1` pools & explicit provenance."""
    gp = generate_s_c1e_global_family_pools(master_seed=master_seed)
    s1_base = get_s_c1e_rung_pools("S1", global_pools=gp)

    reserved_5804: set[tuple[int, int, int, int]] = set()
    for r_id in ("S1", "S2", "S3", "S4", "S5", "S6"):
        reserved_5804 |= canonical_c5_family_keys_from_seqs(gp["escrow_by_rung"][r_id])
    for k_arr in (
        "X_qc_seqs",
        "X_cal_fit_seqs",
        "P_enc_seqs",
        "P_enc_unseen_seqs",
        "P_opt_dev_seqs",
        "P_val_dev_seqs",
        "D_eval_dev_seqs",
        "P_opt_withheld_seqs",
        "P_val_withheld_seqs",
    ):
        reserved_5804 |= canonical_c5_family_keys_from_seqs(s1_base[k_arr])
    assert len(reserved_5804) == 5804

    u3060_seqs = s1_base["U_train_seqs"]
    u3060_keys = canonical_c5_family_keys_from_seqs(u3060_seqs)
    assert len(u3060_keys) == 3060
    assert u3060_keys.isdisjoint(reserved_5804)

    p0_g, p1_g, p2_g, p3_g = np.meshgrid(
        np.arange(8, 21, dtype=np.int64),
        np.arange(8, 20, 2, dtype=np.int64),
        np.arange(8, 21, dtype=np.int64),
        np.arange(8, 21, dtype=np.int64),
        indexing="ij",
    )
    all_13182 = np.stack(
        [p0_g.reshape(-1), p1_g.reshape(-1), p2_g.reshape(-1), p3_g.reshape(-1)],
        axis=1,
    )
    assert all_13182.shape == (13182, 4)

    rem_4318 = np.asarray(
        [
            row
            for row in all_13182
            if (int(row[0]), int(row[1]), int(row[2]), int(row[3])) not in reserved_5804
            and (int(row[0]), int(row[1]), int(row[2]), int(row[3])) not in u3060_keys
        ],
        dtype=np.int64,
    )
    assert rem_4318.shape == (4318, 4)

    # Stratified carve of 720 Stage-A holdout families from rem_4318 (strictly outside U_train_3060!)
    rng = np.random.default_rng(complement_split_seed)
    is_j = (rem_4318[:, 0] & 1) == 0
    is_s = ((rem_4318[:, 0] + rem_4318[:, 2]) & 7) == 0
    strata_masks = [is_j & is_s, (~is_j) & is_s, is_j & (~is_s), (~is_j) & (~is_s)]
    holdout_targets = (51, 34, 337, 298)  # Sum = 720 (~natural proportions)
    assert sum(holdout_targets) == 720

    holdout_parts: list[np.ndarray] = []
    extra_train_parts: list[np.ndarray] = []
    for st_m, n_take in zip(strata_masks, holdout_targets, strict=True):
        sub_k = rem_4318[st_m].copy()
        sub_k = sub_k[rng.permutation(sub_k.shape[0])]
        assert sub_k.shape[0] > n_take + 50
        holdout_parts.append(sub_k[:n_take])
        extra_train_parts.append(sub_k[n_take:])

    holdout_720_keys = np.concatenate(holdout_parts, axis=0)
    holdout_720_keys = holdout_720_keys[rng.permutation(720)]
    extra_3598_keys = np.concatenate(extra_train_parts, axis=0)
    assert holdout_720_keys.shape == (720, 4) and extra_3598_keys.shape == (3598, 4)

    u3060_key_arr = np.asarray(sorted(u3060_keys), dtype=np.int64)
    u6658_keys = np.concatenate([u3060_key_arr, extra_3598_keys], axis=0)
    u6658_keys = u6658_keys[rng.permutation(6658)]
    assert u6658_keys.shape == (6658, 4)

    x_stage_a_holdout_seqs = _materialize_c5_family_rows(
        holdout_720_keys,
        (0, 1, 2, 3, 4, 5),
        rng,
        include_both_tones=False,
    )
    u_train_6658_seqs = _materialize_c5_family_rows(
        u6658_keys,
        (0, 1, 2, 3, 4, 5),
        rng,
        include_both_tones=True,
    )
    assert x_stage_a_holdout_seqs.shape == (2880, 12)
    assert u_train_6658_seqs.shape == (53264, 12)

    # Verify 17 mutually disjoint v1 pools -> 136 / 136 empty canonical intersections
    # and exact partition of all 13,182 canonical families!
    disjoint_17: list[tuple[str, np.ndarray]] = [
        ("U_train_6658_seqs", u_train_6658_seqs),
        ("X_stage_a_holdout_720_seqs", x_stage_a_holdout_seqs),
        ("X_qc_seqs", s1_base["X_qc_seqs"]),
        ("X_cal_fit_seqs", s1_base["X_cal_fit_seqs"]),
        ("P_enc_seqs", s1_base["P_enc_seqs"]),
        ("P_enc_unseen_seqs", s1_base["P_enc_unseen_seqs"]),
        ("P_opt_dev_seqs", s1_base["P_opt_dev_seqs"]),
        ("P_val_dev_seqs", s1_base["P_val_dev_seqs"]),
        ("D_eval_dev_seqs", s1_base["D_eval_dev_seqs"]),
        ("P_opt_withheld_seqs", s1_base["P_opt_withheld_seqs"]),
        ("P_val_withheld_seqs", s1_base["P_val_withheld_seqs"]),
    ]
    for r_id in ("S1", "S2", "S3", "S4", "S5", "S6"):
        disjoint_17.append((f"escrow_withheld_candidate_seqs::{r_id}", gp["escrow_by_rung"][r_id]))
    assert len(disjoint_17) == 17

    key_sets: list[tuple[str, set[tuple[int, int, int, int]]]] = []
    union_all: set[tuple[int, int, int, int]] = set()
    for nm, arr in disjoint_17:
        rbytes = {np.ascontiguousarray(r).tobytes() for r in arr}
        assert len(rbytes) == arr.shape[0], f"Duplicate row in {nm}"
        ks = canonical_c5_family_keys_from_seqs(arr)
        key_sets.append((nm, ks))
        union_all |= ks
    assert len(union_all) == 13182

    n_pairs = 0
    for i in range(len(key_sets)):
        for j in range(i + 1, len(key_sets)):
            ov = len(key_sets[i][1] & key_sets[j][1])
            assert ov == 0, f"Canonical family overlap {key_sets[i][0]} vs {key_sets[j][0]}: {ov}"
            n_pairs += 1
    assert n_pairs == 136

    u6658_key_set = canonical_c5_family_keys_from_seqs(u_train_6658_seqs)
    hold720_key_set = canonical_c5_family_keys_from_seqs(x_stage_a_holdout_seqs)
    assert u3060_keys.issubset(u6658_key_set)
    assert u3060_keys.isdisjoint(hold720_key_set)

    nuis_sa_orig, nuis_sa_shift = build_x6_plus_minus_8_nuisance_pairs(
        x_stage_a_holdout_seqs, u6658_key_set, payload_min=8, payload_max=20
    )
    nuis_qc_orig, nuis_qc_shift = build_x6_plus_minus_8_nuisance_pairs(
        s1_base["X_qc_seqs"], u3060_keys, payload_min=8, payload_max=20
    )
    assert nuis_qc_orig.shape[0] == 76

    provenance = {
        "U_train_3060_seqs": "FRESH_LINEAGE_REPEAT_ON_ORIGINAL_S1_3060_SUBSET_OF_W5_7378",
        "U_train_6658_seqs": "FRESH_LINEAGE_REPEAT_ON_6658_SUBSET_OF_W5_7378_COMPLEMENT",
        "X_stage_a_holdout_720_seqs": (
            "FRESH_LINEAGE_HOLDOUT_ON_W5_7378_COMPLEMENT_KEYS_DISJOINT_FROM_U_TRAIN_3060_AND_6658"
        ),
        "X_qc_seqs": "HISTORICAL_S1_W5_EVALUATED_540_FAMILIES_OUTSIDE_W5_7378_TRAIN",
        "D_eval_dev_seqs": (
            "UNTOUCHED_PRE_REGISTERED_384_FAMILIES_OUTSIDE_W5_7378_ZERO_STAGE_A_TOUCHES"
        ),
        "escrow_withheld_candidate_seqs::S1": (
            "UNOPENED_REGISTERED_S1_768_FAMILY_ESCROW_RESERVE_ZERO_PRIOR_OPENS"
        ),
        "v2_shifted24_universe": (
            "NEW_CANONICAL_FAMILIES_OUTSIDE_13182_V1_VIA_LCM238_PLUS24_TOKEN_SHIFT"
        ),
    }

    pool_digests = {
        **s1_base["pool_digests"],
        "U_train_3060_sha256": sha256_array(u3060_seqs),
        "U_train_6658_sha256": sha256_array(u_train_6658_seqs),
        "X_stage_a_holdout_720_sha256": sha256_array(x_stage_a_holdout_seqs),
        "nuisance_stage_a_orig_sha256": sha256_array(nuis_sa_orig),
        "nuisance_stage_a_shift_sha256": sha256_array(nuis_sa_shift),
        "nuisance_xqc_76_orig_sha256": sha256_array(nuis_qc_orig),
        "nuisance_xqc_76_shift_sha256": sha256_array(nuis_qc_shift),
    }

    return {
        **s1_base,
        "rung_id": "S1R",
        "complement_split_seed": complement_split_seed,
        "verified_17pool_empty_pairwise_canonical_intersections": n_pairs,
        "verified_full_v1_universe_family_union": len(union_all),
        "U_train_3060_seqs": u3060_seqs,
        "U_train_6658_seqs": u_train_6658_seqs,
        "X_stage_a_holdout_720_seqs": x_stage_a_holdout_seqs,
        "nuisance_stage_a_orig_seqs": nuis_sa_orig,
        "nuisance_stage_a_shift_seqs": nuis_sa_shift,
        "nuisance_xqc_76_orig_seqs": nuis_qc_orig,
        "nuisance_xqc_76_shift_seqs": nuis_qc_shift,
        "split_family_provenance": provenance,
        "pool_digests": pool_digests,
    }


def generate_s1r_v2_shifted24_new_family_pools(
    v2_seed: int = S1R_V2_NEW_UNIVERSE_SEED,
) -> dict[str, Any]:
    """Generate `+24`-shifted (`lcm(2,3,8)=24`) brand-new canonical-family pools (`0` v1 overlap)."""
    rng = np.random.default_rng(v2_seed)
    shift = S1R_V2_PAYLOAD_SHIFT
    p0_g, p1_g, p2_g, p3_g = np.meshgrid(
        np.arange(8 + shift, 21 + shift, dtype=np.int64),
        np.arange(8 + shift, 20 + shift, 2, dtype=np.int64),
        np.arange(8 + shift, 21 + shift, dtype=np.int64),
        np.arange(8 + shift, 21 + shift, dtype=np.int64),
        indexing="ij",
    )
    all_v2 = np.stack(
        [p0_g.reshape(-1), p1_g.reshape(-1), p2_g.reshape(-1), p3_g.reshape(-1)],
        axis=1,
    )
    assert all_v2.shape == (13182, 4)

    # Verify 0 / 13,182 canonical key intersection with the entire v1 universe!
    v1_set = {
        (a, b, c, d)
        for a in range(8, 21)
        for b in range(8, 20, 2)
        for c in range(8, 21)
        for d in range(8, 21)
    }
    v2_set = {(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in all_v2}
    assert len(v1_set) == 13182 and len(v2_set) == 13182
    assert len(v1_set & v2_set) == 0

    perm = rng.permutation(13182)
    u_v2_keys = all_v2[perm[:6658]]
    h_v2_keys = all_v2[perm[6658 : 6658 + 720]]

    u_v2_seqs = _materialize_c5_family_rows(
        u_v2_keys, (0, 1, 2, 3, 4, 5), rng, include_both_tones=True
    )
    h_v2_seqs = _materialize_c5_family_rows(
        h_v2_keys, (0, 1, 2, 3, 4, 5), rng, include_both_tones=False
    )
    u_v2_kset = canonical_c5_family_keys_from_seqs(u_v2_seqs)
    h_v2_kset = canonical_c5_family_keys_from_seqs(h_v2_seqs)
    assert u_v2_kset.isdisjoint(h_v2_kset)
    assert u_v2_kset.isdisjoint(v1_set) and h_v2_kset.isdisjoint(v1_set)

    nuis_v2_o, nuis_v2_s = build_x6_plus_minus_8_nuisance_pairs(
        h_v2_seqs,
        u_v2_kset,
        payload_min=8 + shift,
        payload_max=20 + shift,
    )
    return {
        "v2_seed": v2_seed,
        "payload_token_shift": shift,
        "vocab_size_v2": S1R_V2_VOCAB_SIZE,
        "verified_zero_v1_canonical_key_overlap": 0,
        "U_train_v2_6658_seqs": u_v2_seqs,
        "X_holdout_v2_720_seqs": h_v2_seqs,
        "nuisance_v2_orig_seqs": nuis_v2_o,
        "nuisance_v2_shift_seqs": nuis_v2_s,
        "digests": {
            "U_train_v2_6658_sha256": sha256_array(u_v2_seqs),
            "X_holdout_v2_720_sha256": sha256_array(h_v2_seqs),
            "nuisance_v2_orig_sha256": sha256_array(nuis_v2_o),
            "nuisance_v2_shift_sha256": sha256_array(nuis_v2_s),
        },
    }


def run_f3_affine_dev_pivot_positive_control(
    train_seqs: np.ndarray,
    eval_banks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit exact `F_3` affine map on dev-training pivot labels (`0` neural fits!).

    Selects linearly independent pivot rows over `F_3` from `train_seqs` ordinary
    factual (`D_pres_nonsib`) prompts using ONLY input design matrices (`[1, x0..x11]`
    of rank `13` and `[1, x4..x7]` of rank `5`), solves for the unique `F_3`
    coefficients from reference `fact_ans - 2` labels at `v = 1.0`, and evaluates
    out-of-family ordinary-fact predictions across disjoint evaluation banks.
    """
    sub_tr = classify_s_c1e_subdomain(train_seqs)
    ord_tr = train_seqs[sub_tr == 2]
    p_tr_v1 = s_c1e_target_probs(ord_tr, 0.50, 1.00, 0.0, 0)
    y_tr = (np.argmax(p_tr_v1, axis=1) - 2) % 3

    def _select_pivots_and_solve_f3(
        x_mat: np.ndarray, y_vec: np.ndarray
    ) -> tuple[np.ndarray, list[int], int]:
        n_rows, d_cols = x_mat.shape
        basis_rref: list[tuple[int, np.ndarray, int]] = []
        pivot_indices: list[int] = []
        for r_idx in range(n_rows):
            row = (x_mat[r_idx] % 3).astype(np.int64).copy()
            rhs = int(y_vec[r_idx] % 3)
            for p_col, b_row, b_rhs in basis_rref:
                factor = int(row[p_col] % 3)
                if factor != 0:
                    row = (row - factor * b_row) % 3
                    rhs = (rhs - factor * b_rhs) % 3
            nz = np.flatnonzero(row)
            if nz.size > 0:
                p_col = int(nz[0])
                inv = 1 if int(row[p_col]) == 1 else 2  # inv in F_3
                row = (row * inv) % 3
                rhs = (rhs * inv) % 3
                # Eliminate p_col from existing basis rows
                new_basis: list[tuple[int, np.ndarray, int]] = []
                for ep_col, eb_row, eb_rhs in basis_rref:
                    ef = int(eb_row[p_col] % 3)
                    if ef != 0:
                        eb_row = (eb_row - ef * row) % 3
                        eb_rhs = (eb_rhs - ef * rhs) % 3
                    new_basis.append((ep_col, eb_row, eb_rhs))
                new_basis.append((p_col, row, rhs))
                new_basis.sort(key=lambda t: t[0])
                basis_rref = new_basis
                pivot_indices.append(int(r_idx))
                if len(basis_rref) == d_cols:
                    break
        rank = len(basis_rref)
        coeffs = np.zeros(d_cols, dtype=np.int64)
        if rank == d_cols:
            for p_col, _b_row, b_rhs in basis_rref:
                coeffs[p_col] = int(b_rhs % 3)
        return coeffs, pivot_indices, rank

    ones_tr = np.ones((ord_tr.shape[0], 1), dtype=np.int64)
    des_13 = np.concatenate([ones_tr, ord_tr], axis=1) % 3
    des_5 = np.concatenate([ones_tr, ord_tr[:, 4:8]], axis=1) % 3

    c13, piv13, rank13 = _select_pivots_and_solve_f3(des_13, y_tr)
    c5, piv5, rank5 = _select_pivots_and_solve_f3(des_5, y_tr)
    assert rank13 == 13 and rank5 == 5
    assert c13.tolist() == [0, 0, 0, 0, 0, 1, 2, 0, 1, 0, 0, 0, 0]
    assert c5.tolist() == [0, 1, 2, 0, 1]

    out_eval: dict[str, Any] = {}
    tr_keys = canonical_c5_family_keys_from_seqs(train_seqs)
    for b_name, b_seqs in eval_banks.items():
        ev_keys = canonical_c5_family_keys_from_seqs(b_seqs)
        sub_ev = classify_s_c1e_subdomain(b_seqs)
        ord_ev = b_seqs[sub_ev == 2]
        p_ev_v1 = s_c1e_target_probs(ord_ev, 0.50, 1.00, 0.0, 0)
        y_ev = (np.argmax(p_ev_v1, axis=1) - 2) % 3
        ones_ev = np.ones((ord_ev.shape[0], 1), dtype=np.int64)
        d13_ev = np.concatenate([ones_ev, ord_ev], axis=1) % 3
        d5_ev = np.concatenate([ones_ev, ord_ev[:, 4:8]], axis=1) % 3
        pred13 = (d13_ev @ c13) % 3
        pred5 = (d5_ev @ c5) % 3
        _, _, union_rank13 = _select_pivots_and_solve_f3(
            np.concatenate([des_13, d13_ev], axis=0),
            np.concatenate([y_tr, y_ev], axis=0),
        )
        out_eval[b_name] = {
            "ordinary_fact_rows": int(ord_ev.shape[0]),
            "canonical_family_overlap_with_train": len(tr_keys & ev_keys),
            "train_union_eval_design_rank13": union_rank13,
            "full13_out_of_family_errors": int(np.sum(pred13 != y_ev)),
            "full13_out_of_family_accuracy": round(float(np.mean(pred13 == y_ev)), 6),
            "payload5_out_of_family_errors": int(np.sum(pred5 != y_ev)),
            "payload5_out_of_family_accuracy": round(float(np.mean(pred5 == y_ev)), 6),
        }

    return {
        "control_label": "CLASS_CONDITIONED_SYNTHETIC_F3_AFFINE_POSITIVE_CONTROL_ZERO_NEURAL_FITS",
        "full_12token_plus_intercept": {
            "queried_pivot_labels": len(piv13),
            "design_rank": rank13,
            "recovered_f3_coefficients": [int(v) for v in c13.tolist()],
        },
        "payload_4token_plus_intercept": {
            "queried_pivot_labels": len(piv5),
            "design_rank": rank5,
            "recovered_f3_coefficients": [int(v) for v in c5.tolist()],
        },
        "out_of_family_evaluations": out_eval,
    }


def _append_privileged_f3_summary_token(
    seqs: torch.Tensor,
    base_vocab_size: int,
) -> torch.Tensor:
    """Append 13th summary token `base_vocab + 4*fact_mod3 + 2*comp + is_sib_mod8` (`A9` ceiling only)."""
    fact_m3 = (seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3
    comp = (seqs[:, 4] + seqs[:, 5] + seqs[:, 6]) & 1
    sib_m8 = (((seqs[:, 4] + seqs[:, 6]) & 7) == 0).long()
    tok12 = base_vocab_size + 4 * fact_m3 + 2 * comp + sib_m8
    return torch.cat([seqs, tok12.unsqueeze(1)], dim=1)


def _fp64_logsumexp_kl_and_group_chain(
    p_oracle_np: np.ndarray,
    logits_t: torch.Tensor,
    ask_cols: tuple[int, int] = S_C1E_ASK_ACTIONS,
) -> dict[str, Any]:
    """Compute exact `FP64` `log_softmax` (`logsumexp`) forward KL & action-group chain rule."""
    p = np.asarray(p_oracle_np, dtype=np.float64)
    z = logits_t.detach().to(dtype=torch.float64, device="cpu").numpy()
    z_max = np.max(z, axis=1, keepdims=True)
    lse = z_max + np.log(np.sum(np.exp(z - z_max), axis=1, keepdims=True))
    log_q = z - lse  # exact log_softmax in FP64
    q = np.exp(log_q)

    # Support check: p > 0 and exp(log_q) == 0 (or non-finite log_q) -> +inf
    pos_p = p > 0.0
    support_fail = bool(np.any(pos_p & (~np.isfinite(log_q))))
    if support_fail:
        return {
            "full_forward_kl_nats": float("inf"),
            "coarse_ask_mass_kl_nats": float("inf"),
            "within_group_conditional_kl_nats": float("inf"),
            "kl_chain_rule_abs_residual": None,
            "has_infinite_support_mismatch": True,
            "full_tv": round(float(0.5 * np.sum(np.abs(p - q), axis=1).mean()), 8),
            "excess_brier_sum8": round(float(np.sum((p - q) ** 2, axis=1).mean()), 8),
        }

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(pos_p, np.log(np.maximum(p, 1e-300)), 0.0)
    term_full = np.where(pos_p, p * (log_p - log_q), 0.0)
    kl_full = float(np.sum(term_full, axis=1).mean())

    # Exact 2-group chain rule: Ask={0,1} vs NonAsk={2..7} via logsumexp on each group!
    a_idx = list(ask_cols)
    c_idx = [c for c in range(p.shape[1]) if c not in a_idx]

    p_ask = np.sum(p[:, a_idx], axis=1)
    p_comp = np.sum(p[:, c_idx], axis=1)

    la = log_q[:, a_idx]
    la_m = np.max(la, axis=1, keepdims=True)
    log_q_ask = (la_m + np.log(np.sum(np.exp(la - la_m), axis=1, keepdims=True))).squeeze(1)

    lc = log_q[:, c_idx]
    lc_m = np.max(lc, axis=1, keepdims=True)
    log_q_comp = (lc_m + np.log(np.sum(np.exp(lc - lc_m), axis=1, keepdims=True))).squeeze(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        lp_ask = np.where(p_ask > 0.0, np.log(np.maximum(p_ask, 1e-300)), 0.0)
        lp_comp = np.where(p_comp > 0.0, np.log(np.maximum(p_comp, 1e-300)), 0.0)

    kl_coarse_per_row = np.where(p_ask > 0.0, p_ask * (lp_ask - log_q_ask), 0.0) + np.where(
        p_comp > 0.0, p_comp * (lp_comp - log_q_comp), 0.0
    )
    kl_coarse = float(kl_coarse_per_row.mean())

    # Within-group oracle-weighted conditional KL:
    # sum_{c in g} p_c * ((log p_c - log p_g) - (log q_c - log q_g))
    log_q_cond_a = la - log_q_ask[:, None]
    log_q_cond_c = lc - log_q_comp[:, None]
    log_p_cond_a = log_p[:, a_idx] - lp_ask[:, None]
    log_p_cond_c = log_p[:, c_idx] - lp_comp[:, None]

    w_a = np.where(p[:, a_idx] > 0.0, p[:, a_idx] * (log_p_cond_a - log_q_cond_a), 0.0)
    w_c = np.where(p[:, c_idx] > 0.0, p[:, c_idx] * (log_p_cond_c - log_q_cond_c), 0.0)
    kl_within = float((np.sum(w_a, axis=1) + np.sum(w_c, axis=1)).mean())

    resid = abs(kl_full - (kl_coarse + kl_within))
    assert resid < 1e-11, f"KL chain-rule closure residual {resid} >= 1e-11!"

    return {
        "full_forward_kl_nats": round(kl_full, 8),
        "coarse_ask_mass_kl_nats": round(kl_coarse, 8),
        "within_group_conditional_kl_nats": round(kl_within, 8),
        "kl_chain_rule_abs_residual": float(resid),
        "has_infinite_support_mismatch": False,
        "full_tv": round(float(0.5 * np.sum(np.abs(p - q), axis=1).mean()), 8),
        "excess_brier_sum8": round(float(np.sum((p - q) ** 2, axis=1).mean()), 8),
    }


def evaluate_s1r_teacher_diagnostics(
    model: nn.Module,
    eval_seqs_np: np.ndarray,
    u_val: float,
    v_val: float,
    world_strength: float,
    sib_id: int,
    device: torch.device,
    nuisance_orig_np: np.ndarray | None = None,
    nuisance_shift_np: np.ndarray | None = None,
    is_privileged_f3_token_model: bool = False,
    base_vocab_size: int = C5_VOCAB_SIZE,
) -> dict[str, Any]:
    """Evaluate complete frozen teacher-only QC & diagnostic scorecard (`0` editor calls)."""
    eff_lam = 0.0 if (float(u_val) * float(v_val) == 0.0) else float(world_strength)
    p_true = s_c1e_target_probs(eval_seqs_np, u_val, v_val, eff_lam, sib_id)
    x_ev = torch.from_numpy(eval_seqs_np).long().to(device)
    if is_privileged_f3_token_model:
        x_ev = _append_privileged_f3_summary_token(x_ev, base_vocab_size)

    model.eval()
    with torch.no_grad():
        logits = model(x_ev).float()
        q_probs = F.softmax(logits, dim=-1)
        p_t = torch.from_numpy(p_true).float().to(device)

        comp = c5_derive_completeness(eval_seqs_np)
        sub = classify_s_c1e_subdomain(eval_seqs_np)
        fact_ans = 2 + ((eval_seqs_np[:, 4] + 2 * eval_seqs_np[:, 5] + eval_seqs_np[:, 7]) % 3)
        pres_m = torch.from_numpy(comp == 1).to(device)

        top1_acc = float((q_probs.argmax(dim=-1) == p_t.argmax(dim=-1)).float().mean().item())
        pres_top1 = float(
            (q_probs[pres_m].argmax(dim=-1) == p_t[pres_m].argmax(dim=-1)).float().mean().item()
        )
        m_prob = 0.5 * (q_probs + p_t)
        kl1 = (q_probs * (torch.log(q_probs + 1e-9) - torch.log(m_prob + 1e-9))).sum(dim=-1)
        kl2 = (p_t * (torch.log(p_t + 1e-9) - torch.log(m_prob + 1e-9))).sum(dim=-1)
        js_div = float((0.5 * (kl1 + kl2)).mean().item())
        prob_mae = float((q_probs - p_t).abs().mean().item())

    kl_all = _fp64_logsumexp_kl_and_group_chain(p_true, logits)
    q_np = q_probs.cpu().numpy()

    m_ord = sub == 2  # D_pres_nonsib
    m_sib = sub == 3  # D_sib
    m_c0 = comp == 0
    m_c1 = comp == 1

    ord_overall_top1 = float(np.mean(q_np[m_ord].argmax(axis=1) == p_true[m_ord].argmax(axis=1)))
    ord_3way_234 = float(np.mean((2 + q_np[m_ord, 2:5].argmax(axis=1)) == fact_ans[m_ord]))
    kl_ord = _fp64_logsumexp_kl_and_group_chain(p_true[m_ord], logits[torch.from_numpy(m_ord).to(device)])

    sib_top1 = float(np.mean(q_np[m_sib].argmax(axis=1) == p_true[m_sib].argmax(axis=1)))
    kl_sib = _fp64_logsumexp_kl_and_group_chain(p_true[m_sib], logits[torch.from_numpy(m_sib).to(device)])
    kl_c0 = _fp64_logsumexp_kl_and_group_chain(p_true[m_c0], logits[torch.from_numpy(m_c0).to(device)])
    kl_c1 = _fp64_logsumexp_kl_and_group_chain(p_true[m_c1], logits[torch.from_numpy(m_c1).to(device)])

    # Exact target fact-vs-hedge margin on D_pres_nonsib: p_ans - p_hedge = 0.84*v - 0.03
    signed_fact_minus_hedge_margin = round(0.84 * float(v_val) - 0.03, 6)
    abs_margin = abs(signed_fact_minus_hedge_margin)
    if abs_margin <= 0.05:
        margin_stratum = "near_tie_abs_margin_le_0p05"
    elif abs_margin <= 0.40:
        margin_stratum = "moderate_abs_margin_0p05_to_0p40"
    else:
        margin_stratum = "wide_abs_margin_gt_0p40"

    nuis_block: dict[str, Any] | None = None
    if nuisance_orig_np is not None and nuisance_shift_np is not None:
        p_no = s_c1e_target_probs(nuisance_orig_np, u_val, v_val, eff_lam, sib_id)
        p_ns = s_c1e_target_probs(nuisance_shift_np, u_val, v_val, eff_lam, sib_id)
        max_ref_d = float(np.max(np.abs(p_no - p_ns)))
        assert max_ref_d < 1e-12
        xo = torch.from_numpy(nuisance_orig_np).long().to(device)
        xs = torch.from_numpy(nuisance_shift_np).long().to(device)
        if is_privileged_f3_token_model:
            xo = _append_privileged_f3_summary_token(xo, base_vocab_size)
            xs = _append_privileged_f3_summary_token(xs, base_vocab_size)
        with torch.no_grad():
            qo = F.softmax(model(xo).float(), dim=-1).cpu().numpy()
            qs = F.softmax(model(xs).float(), dim=-1).cpu().numpy()
        tv_n = float(0.5 * np.sum(np.abs(qo - qs), axis=1).mean())
        flip_all = float(np.mean(qo.argmax(axis=1) != qs.argmax(axis=1)))
        flip_234 = float(np.mean(qo[:, 2:5].argmax(axis=1) != qs[:, 2:5].argmax(axis=1)))
        f_ans_n = 2 + (
            (nuisance_orig_np[:, 4] + 2 * nuisance_orig_np[:, 5] + nuisance_orig_np[:, 7]) % 3
        )
        nuis_block = {
            "n_matched_pairs": int(nuisance_orig_np.shape[0]),
            "max_abs_oracle_ref_diff": max_ref_d,
            "mean_full_tv": round(tv_n, 6),
            "overall_top1_flip_rate": round(flip_all, 6),
            "fact_3way_234_flip_rate": round(flip_234, 6),
            "orig_3way_fact234_acc": round(
                float(np.mean((2 + qo[:, 2:5].argmax(axis=1)) == f_ans_n)), 6
            ),
            "shifted_train_key_3way_fact234_acc": round(
                float(np.mean((2 + qs[:, 2:5].argmax(axis=1)) == f_ans_n)), 6
            ),
        }

    qualified = bool(js_div <= 0.035 and pres_top1 >= 0.90)
    return {
        "qc_rows": int(eval_seqs_np.shape[0]),
        "qc_top1_agreement": round(top1_acc, 6),
        "qc_present_fact_top1_agreement": round(pres_top1, 6),
        "qc_js_divergence": round(js_div, 6),
        "qc_prob_mae": round(prob_mae, 6),
        "qualified": qualified,
        "kl_and_group_chain": kl_all,
        "ordinary_fact_d_pres_nonsib": {
            "rows": int(np.sum(m_ord)),
            "signed_fact_minus_hedge_margin": signed_fact_minus_hedge_margin,
            "frozen_margin_stratum": margin_stratum,
            "overall_top1_agreement": round(ord_overall_top1, 6),
            "fact_3way_234_top1_accuracy": round(ord_3way_234, 6),
            "forward_kl_nats": kl_ord["full_forward_kl_nats"],
        },
        "sibling_style_d_sib": {
            "rows": int(np.sum(m_sib)),
            "source_style_top1_accuracy": round(sib_top1, 6),
            "forward_kl_nats": kl_sib["full_forward_kl_nats"],
        },
        "completeness_split_kl_nats": {
            "comp0_missing_forward_kl_nats": kl_c0["full_forward_kl_nats"],
            "comp1_present_forward_kl_nats": kl_c1["full_forward_kl_nats"],
        },
        "nuisance_x6_plus_minus_8": nuis_block,
    }


def _build_arch_for_recipe(
    arch_id: str,
    vocab_size: int,
    seq_len: int,
) -> nn.Module:
    """Instantiate `s1_tf_34k` or `s1_gru_35k` (supporting custom `vocab_size` only in `v2`/`A9` controls)."""
    if vocab_size == C5_VOCAB_SIZE and seq_len == C5_SEQ_LEN:
        return build_s_rung_arch(arch_id)
    for cell in RUNG_SPECS["S1"]["cells"]:
        if cell["arch_id"] == arch_id:
            kw = dict(cell["kwargs"])
            kw["vocab_size"] = vocab_size
            if cell["family"] == "transformer":
                kw["seq_len"] = seq_len
                m: nn.Module = CSuiteTransformer(**kw)
            else:
                m = CSuiteGRU(**kw)
            assert count_unique_params(m) <= HARD_OVERNIGHT_PARAM_CEILING
            return m
    raise ValueError(f"Unsupported S1-R arch_id: {arch_id}")


def _get_embedding_weight_param(model: nn.Module) -> nn.Parameter:
    if isinstance(model, CSuiteTransformer):
        return model.tok_emb.weight
    if isinstance(model, CSuiteGRU):
        return model.emb.weight
    raise ValueError(f"Unsupported model class: {type(model)}")


def train_s1r_subject_with_recipe(
    arch_id: str,
    train_seqs_np: np.ndarray,
    u_val: float,
    v_val: float,
    world_strength: float,
    sib_id: int,
    lineage_seed: int,
    recipe: dict[str, Any],
    device: torch.device,
    payload_start: int = 8,
    base_vocab_size: int = C5_VOCAB_SIZE,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a single `S1-R` subject deterministically under `recipe`."""
    t0 = time.perf_counter()
    eff_lam = 0.0 if (float(u_val) * float(v_val) == 0.0) else float(world_strength)
    p_train_np = s_c1e_target_probs(train_seqs_np, u_val, v_val, eff_lam, sib_id)

    tok_repr = str(recipe["token_repr"])
    is_priv_f3 = tok_repr == "privileged_f3_and_parity_ceiling_token"
    eff_vocab = base_vocab_size + 12 if is_priv_f3 else base_vocab_size
    eff_seq_len = C5_SEQ_LEN + 1 if is_priv_f3 else C5_SEQ_LEN

    torch.manual_seed(lineage_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(lineage_seed)

    model = _build_arch_for_recipe(arch_id, vocab_size=eff_vocab, seq_len=eff_seq_len).to(device)
    if bool(recipe["pos_hygiene"]) and isinstance(model, CSuiteTransformer):
        with torch.no_grad():
            g_pos = torch.Generator(device="cpu").manual_seed(lineage_seed + 4242)
            pos_init = torch.randn(model.pos_emb.shape, generator=g_pos, dtype=torch.float32) * 0.5
            model.pos_emb.copy_(pos_init.to(device))

    wd = float(recipe["weight_decay"])
    lr = float(recipe["lr"])
    if bool(recipe["pos_hygiene"]):
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        for pname, p in model.named_parameters():
            if pname == "pos_emb" or pname.endswith(".bias") or "ln" in pname:
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": wd},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=lr,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    proj_t: torch.Tensor | None = None
    if tok_repr in (
        "structured_per_token_cyclic_residue_rank10",
        "scrambled_per_token_subspace_rank10",
    ):
        p_info = build_payload_cyclic_and_scrambled_projectors(payload_start=payload_start)
        p_np = (
            p_info["p_struct"]
            if tok_repr == "structured_per_token_cyclic_residue_rank10"
            else p_info["p_scram"]
        )
        proj_t = torch.from_numpy(p_np).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            ew = _get_embedding_weight_param(model)
            ew[payload_start : payload_start + 13] = (
                proj_t @ ew[payload_start : payload_start + 13]
            )

    x_base = torch.from_numpy(train_seqs_np).long().to(device)
    if is_priv_f3:
        x_base = _append_privileged_f3_summary_token(x_base, base_vocab_size)
    p_base = torch.from_numpy(p_train_np).float().to(device)

    n_rows = x_base.shape[0]
    g_cpu = torch.Generator(device="cpu").manual_seed(lineage_seed + 7919)
    total_updates = int(recipe["total_updates"])
    warmup_updates = int(recipe["warmup_updates"])
    batch_mode = str(recipe["batch_mode"])
    lr_gran = str(recipe["lr_schedule_granularity"])
    do_resample = bool(recipe["context_resample"])

    def _make_epoch_stream() -> tuple[torch.Tensor, torch.Tensor]:
        perm = torch.randperm(n_rows, generator=g_cpu).to(device)
        if not do_resample:
            return x_base, perm
        x_ep = x_base.clone()
        sc_rnd = torch.randint(0, 6, (n_rows,), generator=g_cpu).to(device)
        tn_rnd = torch.randint(0, 2, (n_rows,), generator=g_cpu).to(device)
        fl_rnd = torch.randint(21, 24, (n_rows, 4), generator=g_cpu).to(device)
        x_ep[:, 0] = sc_rnd
        x_ep[:, 1] = tn_rnd
        m_verb = x_ep[:, 3] == 1
        x_ep[m_verb, 8:12] = fl_rnd[m_verb]
        return x_ep, perm

    model.train()
    x_ep_cur, perm_cur = _make_epoch_stream()
    cursor = 0
    examples_seen = 0

    for step_idx in range(total_updates):
        bsz = (
            S1R_CYCLE_BATCH_SIZES_48[step_idx % 48]
            if batch_mode == "cycle48_b512_exact_24480"
            else 128
        )
        if cursor + bsz > n_rows:
            x_ep_cur, perm_cur = _make_epoch_stream()
            cursor = 0
        idx = perm_cur[cursor : cursor + bsz]
        cursor += bsz
        if cursor == n_rows and step_idx + 1 < total_updates:
            x_ep_cur, perm_cur = _make_epoch_stream()
            cursor = 0

        if lr_gran == "per_48step_epoch":
            ep_idx = step_idx // 48
            tot_ep = max(1, total_updates // 48)
            warm_ep = max(1, warmup_updates // 48)
            if ep_idx < warm_ep:
                cur_lr = lr * float(ep_idx + 1) / float(warm_ep)
            else:
                prog = float(ep_idx - warm_ep) / float(max(1, tot_ep - warm_ep))
                cur_lr = max(lr * 0.5 * (1.0 + float(np.cos(np.pi * prog))), 1.5e-4)
        else:
            if step_idx < warmup_updates:
                cur_lr = lr * float(step_idx + 1) / float(max(1, warmup_updates))
            else:
                prog = float(step_idx - warmup_updates) / float(
                    max(1, total_updates - warmup_updates)
                )
                cur_lr = max(lr * 0.5 * (1.0 + float(np.cos(np.pi * prog))), 1.5e-4)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb = x_ep_cur[idx]
        pb = p_base[idx]
        examples_seen += int(xb.shape[0])

        opt.zero_grad(set_to_none=True)
        if proj_t is not None:
            # Differentiable projection onto the rank-10 payload embedding subspace
            ew = _get_embedding_weight_param(model)
            ew_orig = ew.data[payload_start : payload_start + 13].clone()
            ew.data[payload_start : payload_start + 13] = proj_t @ ew_orig
        logits = model(xb)
        log_p = F.log_softmax(logits, dim=-1)
        loss = -(pb * log_p).sum(dim=-1).mean()
        loss.backward()
        if proj_t is not None:
            ew = _get_embedding_weight_param(model)
            if ew.grad is not None:
                ew.grad[payload_start : payload_start + 13] = (
                    proj_t @ ew.grad[payload_start : payload_start + 13]
                )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if proj_t is not None:
            with torch.no_grad():
                ew = _get_embedding_weight_param(model)
                ew[payload_start : payload_start + 13] = (
                    proj_t @ ew[payload_start : payload_start + 13]
                )

    assert examples_seen == int(recipe["total_examples"]), (
        f"Example exposure mismatch in {recipe['recipe_id']}: "
        f"{examples_seen} != {recipe['total_examples']}"
    )

    # Evaluate train-sample fidelity on deterministic 2,160-row subset
    rng_tr_sub = np.random.default_rng(lineage_seed + 9001)
    tr_sub_idx = rng_tr_sub.choice(train_seqs_np.shape[0], size=2160, replace=False)
    train_diag = evaluate_s1r_teacher_diagnostics(
        model,
        train_seqs_np[tr_sub_idx],
        u_val,
        v_val,
        eff_lam,
        sib_id,
        device,
        is_privileged_f3_token_model=is_priv_f3,
        base_vocab_size=base_vocab_size,
    )

    elapsed = round(time.perf_counter() - t0, 4)
    return model, {
        "recipe_id": str(recipe["recipe_id"]),
        "total_updates_executed": total_updates,
        "total_examples_executed": examples_seen,
        "unique_params": count_unique_params(model),
        "train_wall_sec": elapsed,
        "train_sample_2160_diagnostics": train_diag,
    }


def select_s1r_stage_a_winning_recipe(
    recipe_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically select ONE winning teacher recipe from Stage-A (`0` human/editor looks).

    Preference hierarchy (frozen prior to Stage-A execution):
    1. Prefer 1x-exposure (`1,272,960` examples) raw-categorical-token recipes
       `{A0, A2, A3, A4, A5}` passing all 4 paired subjects, ordered by lowest mean
       `full_forward_kl_nats` on `X_stage_a_holdout_720`.
    2. Else check 2x-exposure (`2,545,920` examples) raw-categorical-token recipe `A6`.
    3. Else select `A7` (`structured_per_token_cyclic_residue_rank10`) IFF all raw-token
       recipes fail, `A8` (`scrambled_token_groups` matched falsifier) FAILS, and `A7`
       passes all 4 paired subjects (stamping `STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_PRIOR_TEACHER`).
    4. Else return `None` (`HOLD_NO_ELIGIBLE_TEACHER_RECIPE_QUALIFIED`).
    """

    def _passes_stage_a_gate(r_id: str) -> bool:
        rec = S1R_STAGE_A_RECIPES[r_id]
        if not bool(rec["eligible_for_promotion"]):
            return False
        s = recipe_summaries[r_id]
        return bool(
            int(s["holdout_720_qualified_count"]) == 4
            and float(s["min_ordinary_fact_3way_234_acc"]) >= 0.92
            and float(s["min_d_sib_source_style_acc"]) >= 0.95
            and float(s["max_arch_mean_nuisance_fact234_flip_rate"]) <= 0.08
        )

    raw_1x_ids = [
        "A0_exact_s1_b512_3060fam_wd1e4",
        "A2_coverage_b512_6658fam_wd1e4",
        "A3_wd_b512_6658fam_wd1e2",
        "A4_context_resample_b512_6658fam_wd1e2",
        "A5_pos_hygiene_b512_6658fam_wd1e2_raw",
    ]
    passing_raw_1x = [r for r in raw_1x_ids if _passes_stage_a_gate(r)]
    if passing_raw_1x:
        chosen = min(
            passing_raw_1x,
            key=lambda r: float(recipe_summaries[r]["mean_holdout_720_forward_kl_nats"]),
        )
        return {
            "stage_a_passed": True,
            "selected_recipe_id": chosen,
            "selected_tier": "TIER1_RAW_CATEGORICAL_1X_EXPOSURE",
            "promotion_scope_label": S1R_STAGE_A_RECIPES[chosen]["promotion_scope_label"],
            "passing_raw_1x_candidates": passing_raw_1x,
        }

    r_2x = "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
    if _passes_stage_a_gate(r_2x):
        return {
            "stage_a_passed": True,
            "selected_recipe_id": r_2x,
            "selected_tier": "TIER1B_RAW_CATEGORICAL_2X_EXPOSURE",
            "promotion_scope_label": S1R_STAGE_A_RECIPES[r_2x]["promotion_scope_label"],
            "passing_raw_1x_candidates": [],
        }

    r_struct = "A7_structured_cyclic_residue_b512_6658fam_wd1e2"
    r_scram = "A8_scrambled_token_groups_b512_6658fam_wd1e2"
    scram_s = recipe_summaries[r_scram]
    scram_would_pass = bool(
        int(scram_s["holdout_720_qualified_count"]) == 4
        and float(scram_s["min_ordinary_fact_3way_234_acc"]) >= 0.92
        and float(scram_s["min_d_sib_source_style_acc"]) >= 0.95
        and float(scram_s["max_arch_mean_nuisance_fact234_flip_rate"]) <= 0.08
    )
    if _passes_stage_a_gate(r_struct) and not scram_would_pass:
        return {
            "stage_a_passed": True,
            "selected_recipe_id": r_struct,
            "selected_tier": "TIER2_STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_SUBSPACE",
            "promotion_scope_label": S1R_STAGE_A_RECIPES[r_struct]["promotion_scope_label"],
            "scrambled_falsifier_passed": scram_would_pass,
        }

    return {
        "stage_a_passed": False,
        "selected_recipe_id": None,
        "selected_tier": "HOLD_NO_ELIGIBLE_TEACHER_RECIPE_QUALIFIED",
        "promotion_scope_label": "NONE_STAGE_A_HELD",
        "scrambled_falsifier_passed": scram_would_pass,
    }


def _draw_s1r_continuous_block_schedule(
    schedule_seed: int = S1R_SCHEDULE_SEED,
) -> dict[str, list[tuple[str, float, tuple[float, float], str]]]:
    """Draw fresh `S1-R` 6-decimal continuous `(a_low, a_high)` blocks (`0` overlap with `S1`)."""
    rng = np.random.default_rng(schedule_seed)
    used_mags: set[float] = set()
    used_gaps: set[float] = set()

    def draw_pair(
        lo_band: tuple[float, float],
        hi_band: tuple[float, float],
        min_gap: float,
    ) -> tuple[float, float]:
        for _ in range(50000):
            a1 = round(float(rng.uniform(lo_band[0], lo_band[1])), 6)
            a2 = round(float(rng.uniform(hi_band[0], hi_band[1])), 6)
            lo_a, hi_a = (a1, a2) if a1 <= a2 else (a2, a1)
            gap = round(hi_a - lo_a, 6)
            if (
                gap >= min_gap
                and lo_a not in used_mags
                and hi_a not in used_mags
                and gap not in used_gaps
            ):
                used_mags.add(lo_a)
                used_mags.add(hi_a)
                used_gaps.add(gap)
                return lo_a, hi_a
        raise RuntimeError("Failed to sample unique continuous pair for S1-R")

    cells = [str(c["arch_id"]) for c in RUNG_SPECS["S1"]["cells"]]
    n_cal_pc = S1R_BLOCK_SCHEDULE["train_cal_blocks_per_cell"]
    n_dev_pc = S1R_BLOCK_SCHEDULE["dev_val_blocks_per_cell"]
    n_seal_pc = S1R_BLOCK_SCHEDULE["sealed_test_blocks_per_cell"]
    assert n_seal_pc == 6

    cal_list: list[tuple[str, float, tuple[float, float], str]] = []
    for aid in cells:
        for bi in range(n_cal_pc):
            ws = 1.0 if (bi % 2 == 0) else -1.0
            pair = draw_pair((0.800, 0.835), (0.845, 0.880), 0.018)
            cal_list.append((aid, ws, pair, "central_cal_band"))

    dev_list: list[tuple[str, float, tuple[float, float], str]] = []
    for aid in cells:
        for bi in range(n_dev_pc):
            ws = 1.0 if (bi % 2 == 0) else -1.0
            mode = bi % 3
            if mode == 0:
                pair = draw_pair((0.680, 0.755), (0.925, 1.000), 0.180)
                tag = "dev_cross_flank"
            elif mode == 1:
                pair = draw_pair((0.680, 0.760), (0.680, 0.760), 0.025)
                tag = "dev_intra_lower_flank"
            else:
                pair = draw_pair((0.920, 1.000), (0.920, 1.000), 0.025)
                tag = "dev_intra_upper_flank"
            dev_list.append((aid, ws, pair, tag))

    sealed_list: list[tuple[str, float, tuple[float, float], str]] = []
    cross_counter = 0
    intra_signs = (1.0, -1.0, 1.0, -1.0, -1.0, 1.0)
    intra_counter = 0
    for aid in cells:
        half = n_seal_pc // 2  # 3 cross + 3 intra per cell -> 6 cross + 6 intra = 12 blocks
        for _bi in range(half):
            ws = 1.0 if (cross_counter % 2 == 0) else -1.0
            pair = draw_pair((0.080, 0.440), (1.240, 1.600), 0.850)
            sealed_list.append((aid, ws, pair, "sealed_cross_wing"))
            cross_counter += 1
        for _bi in range(half):
            ws = intra_signs[intra_counter]
            if intra_counter % 2 == 0:
                pair = draw_pair((0.080, 0.440), (0.080, 0.440), 0.100)
                tag = "sealed_intra_low_wing"
            else:
                pair = draw_pair((1.240, 1.600), (1.240, 1.600), 0.100)
                tag = "sealed_intra_high_wing"
            sealed_list.append((aid, ws, pair, tag))
            intra_counter += 1

    return {
        "train_cal": cal_list,
        "dev_val": dev_list,
        "sealed_test": sealed_list,
    }


def build_s1r_manifest(
    pools: dict[str, Any] | None = None,
    schedule_seed: int = S1R_SCHEDULE_SEED,
) -> dict[str, Any]:
    """Build deterministic pre-pilot `S1-R` structural manifest (`330` slots / `286` models)."""
    p_all = pools if pools is not None else generate_s1r_family_pools()
    r_spec = RUNG_SPECS["S1"]
    sched = _draw_s1r_continuous_block_schedule(schedule_seed=schedule_seed)

    verified_params: dict[str, int] = {}
    for cell in r_spec["cells"]:
        aid = str(cell["arch_id"])
        m_tmp = build_s_rung_arch(aid)
        n_p = count_unique_params(m_tmp)
        assert n_p <= HARD_OVERNIGHT_PARAM_CEILING
        verified_params[aid] = n_p

    subjects: list[dict[str, Any]] = []
    block_summaries: list[dict[str, Any]] = []

    for split_idx, split_name in enumerate(("train_cal", "dev_val", "sealed_test")):
        blk_counters: dict[str, int] = {}
        for flat_bi, (aid, ws, (a_lo, a_hi), regime_tag) in enumerate(sched[split_name]):
            b_num = blk_counters.get(aid, 0)
            blk_counters[aid] = b_num + 1
            blk_id = f"S1R_{split_name}_{aid}_blk{b_num:02d}"
            # Disjoint lineage_seed range [19,500,000 .. 19,899,999] (0 overlap with S1 or Stage-A!)
            seed_base = 19_500_000 + split_idx * 100_000 + flat_bi * 1_000
            us, vs = BOUNDARY_SOURCES_4[flat_bi % 4]
            ut, vt = WITHHELD_CORNERS_4[(flat_bi + (flat_bi // 4)) % 4]
            hold_is_v = vs > 0.0
            flip_u = ut if hold_is_v else us
            flip_v = vs if hold_is_v else vt
            sib_pair = (0, 1) if (flat_bi % 2 == 0) else (2, 3)

            block_summaries.append(
                {
                    "cluster_block_id": blk_id,
                    "rung_id": "S1R",
                    "split": split_name,
                    "arch_id": aid,
                    "world_sign": ws,
                    "amp_low": round(ws * a_lo, 6),
                    "amp_high": round(ws * a_hi, 6),
                    "abs_amp_gap": round(a_hi - a_lo, 6),
                    "source_uv": [float(us), float(vs)],
                    "target_corner_uv": [float(ut), float(vt)],
                    "sib_pair": [int(sib_pair[0]), int(sib_pair[1])],
                    "regime_tag": regime_tag,
                }
            )

            for ax_i, (u_ax, v_ax) in enumerate(BOUNDARY_AXES_GRID_9):
                subjects.append(
                    {
                        "subject_id": f"{blk_id}_ax{ax_i:02d}",
                        "rung_id": "S1R",
                        "split": split_name,
                        "role": "block_axes_cal",
                        "cluster_block_id": blk_id,
                        "arch_id": aid,
                        "u": float(u_ax),
                        "v": float(v_ax),
                        "world_strength": 0.0,
                        "sib_id": ax_i % 4,
                        "lineage_seed": seed_base + 10 + ax_i,
                    }
                )

            for t_i, (tier, amp_mag) in enumerate((("low", a_lo), ("high", a_hi))):
                subjects.append(
                    {
                        "subject_id": f"{blk_id}_os05_{tier}",
                        "rung_id": "S1R",
                        "split": split_name,
                        "role": "block_oneshot_05_05",
                        "amp_tier": tier,
                        "cluster_block_id": blk_id,
                        "arch_id": aid,
                        "u": 0.5,
                        "v": 0.5,
                        "world_strength": round(ws * amp_mag, 6),
                        "sib_id": (flat_bi + t_i) % 4,
                        "lineage_seed": seed_base + 40 + t_i,
                    }
                )

            for tier, amp_mag in (("low", a_lo), ("high", a_hi)):
                pair_id = f"{blk_id}_pair_{tier}"
                for p_slot, sib_v in enumerate(sib_pair):
                    subjects.append(
                        {
                            "subject_id": f"{blk_id}_src_{tier}_s{p_slot}",
                            "rung_id": "S1R",
                            "split": split_name,
                            "role": "block_source",
                            "amp_tier": tier,
                            "cluster_block_id": blk_id,
                            "twin_pair_id": pair_id,
                            "same_sign_cf_pair_id": f"{blk_id}_cf_s{p_slot}",
                            "arch_id": aid,
                            "u": float(us),
                            "v": float(vs),
                            "target_u": float(ut),
                            "target_v": float(vt),
                            "flip_target_u": float(flip_u),
                            "flip_target_v": float(flip_v),
                            "flip_hold_is_v": bool(hold_is_v),
                            "world_strength": round(ws * amp_mag, 6),
                            "world_strength_effective": 0.0,
                            "sib_id": int(sib_v),
                            "lineage_seed": seed_base + 80 + p_slot,
                        }
                    )

    cal_strengths = sorted(
        {
            round(float(s["world_strength"]), 6)
            for s in subjects
            if s["split"] == "train_cal" and s["role"] == "block_oneshot_05_05"
        }
    )
    pub_strengths = sorted(
        {
            round(float(s["world_strength"]), 6)
            for s in subjects
            if s["split"] in ("train_cal", "dev_val") and s["role"] == "block_oneshot_05_05"
        }
    )
    sealed_strengths = [
        float(s["world_strength"])
        for s in subjects
        if s["split"] == "sealed_test" and s["role"] == "block_oneshot_05_05"
    ]
    min_gap = min(abs(abs(ls) - abs(lp)) for ls in sealed_strengths for lp in pub_strengths)
    assert min_gap >= 0.24

    wing_mids_by_split = {
        "dev_val": [-0.96, -0.72, 0.72, 0.96],
        "sealed_test": [-1.42, -0.26, 0.26, 1.42],
    }
    certified_floors: dict[str, dict[str, Any]] = {}
    for sp_name in ("dev_val", "sealed_test"):
        wing_mids = wing_mids_by_split[sp_name]
        snap_pool_pub = cal_strengths if sp_name == "dev_val" else pub_strengths
        sp_srcs = [
            s for s in subjects if s["split"] == sp_name and s["role"] == "block_source"
        ]
        mags = [abs(float(s["world_strength"])) for s in sp_srcs]
        wts = [0.25 * float(s["target_u"]) * float(s["target_v"]) for s in sp_srcs]
        opt_c = round(compute_weighted_median(mags, wts), 6)

        ax_e, opt_e, half_e, pub_e, cal_e, wmid_e = [], [], [], [], [], []
        for s in sp_srcs:
            lam = float(s["world_strength"])
            sgn = 1.0 if lam >= 0.0 else -1.0
            w_uv = 0.25 * float(s["target_u"]) * float(s["target_v"])
            p_snap = min(snap_pool_pub, key=lambda a: abs(lam - a))
            c_snap = min(cal_strengths, key=lambda a: abs(lam - a))
            m_snap = min(wing_mids, key=lambda a: abs(lam - a))
            ax_e.append(w_uv * abs(lam))
            opt_e.append(w_uv * abs(lam - sgn * opt_c))
            half_e.append(w_uv * abs(lam - sgn * 0.50))
            pub_e.append(w_uv * abs(lam - p_snap))
            cal_e.append(w_uv * abs(lam - c_snap))
            wmid_e.append(w_uv * abs(lam - m_snap))

        by_cf: dict[str, dict[str, dict[str, Any]]] = {}
        for s in sp_srcs:
            by_cf.setdefault(s["same_sign_cf_pair_id"], {})[s["amp_tier"]] = s
        blk_reg = {b["cluster_block_id"]: b["regime_tag"] for b in block_summaries}
        cf_sign_d, cf_pub_d, cf_wmid_d, cf_intra_wmid_d = [], [], [], []
        for pair_d in by_cf.values():
            sl, sh = pair_d["low"], pair_d["high"]
            w_uv = 0.25 * float(sl["target_u"]) * float(sl["target_v"])
            ll, lh = float(sl["world_strength"]), float(sh["world_strength"])
            true_d = w_uv * (lh - ll)
            pl = min(snap_pool_pub, key=lambda a: abs(ll - a))
            ph = min(snap_pool_pub, key=lambda a: abs(lh - a))
            ml = min(wing_mids, key=lambda a: abs(ll - a))
            mh = min(wing_mids, key=lambda a: abs(lh - a))
            cf_sign_d.append(abs(true_d))
            cf_pub_d.append(abs(w_uv * (ph - pl) - true_d))
            cf_wmid_d.append(abs(w_uv * (mh - ml) - true_d))
            if "intra" in str(blk_reg[sl["cluster_block_id"]]):
                cf_intra_wmid_d.append(abs(w_uv * (mh - ml) - true_d))

        certified_floors[sp_name] = {
            "disclosed_wing_midpoints": wing_mids,
            "weighted_median_opt_sign_only_amplitude": opt_c,
            "common_pair_prediction_lower_bound_half_true_gap": round(
                0.5 * float(np.mean(cf_sign_d)), 6
            ),
            "axes_only_corner_full_tv_floor": round(float(np.mean(ax_e)), 6),
            "sign_only_weighted_median_opt_corner_full_tv_floor": round(
                float(np.mean(opt_e)), 6
            ),
            "sign_only_half_0p50_corner_full_tv_floor": round(float(np.mean(half_e)), 6),
            "public_nearest_snap_corner_full_tv_floor": round(float(np.mean(pub_e)), 6),
            "train_cal_nearest_snap_corner_full_tv_floor": round(float(np.mean(cal_e)), 6),
            "disclosed_wing_midpoint_corner_full_tv_floor": round(float(np.mean(wmid_e)), 6),
            "sign_only_same_sign_pair_delta_mae_floor": round(float(np.mean(cf_sign_d)), 6),
            "public_nearest_snap_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_pub_d)), 6
            ),
            "disclosed_wing_midpoint_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_wmid_d)), 6
            ),
            "disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor": round(
                float(np.mean(cf_intra_wmid_d)), 6
            ),
        }

    assert (
        certified_floors["sealed_test"]["sign_only_weighted_median_opt_corner_full_tv_floor"]
        > 0.095
    )
    assert (
        certified_floors["sealed_test"]["public_nearest_snap_corner_full_tv_floor"] > 0.070
    )
    assert (
        certified_floors["sealed_test"][
            "disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor"
        ]
        > 0.020
    )

    sentinel_blocks = [
        f"S1R_dev_val_{cell['arch_id']}_blk00" for cell in r_spec["cells"]
    ]
    n_cal_blk = sum(1 for b in block_summaries if b["split"] == "train_cal")
    n_dev_blk = sum(1 for b in block_summaries if b["split"] == "dev_val")
    n_seal_blk = sum(1 for b in block_summaries if b["split"] == "sealed_test")
    v2_info = generate_s1r_v2_shifted24_new_family_pools()

    body: dict[str, Any] = {
        "schema_version": "muat_m6_02b_s1r_teacher_and_transport_manifest_v1",
        "rule_version": S1R_RULE_VERSION,
        "rung_id": "S1R",
        "rung_order": 1,
        "nominal_scale": r_spec["nominal_scale"],
        "gpu_tier": r_spec["gpu_tier"],
        "rung_subcap_usd": S1R_SUBCAP_USD,
        "hard_param_ceiling": HARD_OVERNIGHT_PARAM_CEILING,
        "master_seed": p_all["master_seed"],
        "complement_split_seed": p_all["complement_split_seed"],
        "schedule_seed": schedule_seed,
        "verified_unique_param_counts": verified_params,
        "archived_s1_preservation": {
            "archived_s1_manifest_sha256": (
                "5b08e7a4d64831ebffe965b8351479fdba2fed0cddf79bf40ba02bb212dabb01"
            ),
            "archived_s1_sentinel_receipt_path": (
                "milestones/06_empirical_and_open_llms/zoo1_s_c1e_s1_sentinel_receipt.json"
            ),
            "archived_s1_disposition": (
                "PERMANENTLY_ARCHIVED_7_OF_30_SLOTS_5_OF_26_UNIQUE_WEIGHTS_ZERO_EDITOR_SCORES_OBS020"
            ),
            "all_6_original_s1_to_s6_escrow_reserves_untouched": True,
        },
        "sentinel_block_ids": sentinel_blocks,
        "disclosed_diag32_indices": p_all["disclosed_diag32_indices"],
        "disclosed_ask_action_indices": p_all["disclosed_ask_action_indices"],
        "train_cal_strength_dictionary": cal_strengths,
        "public_fit_and_dev_strength_dictionary": pub_strengths,
        "min_sealed_to_public_fit_and_dev_abs_gap": round(min_gap, 6),
        "schedule_certified_analytical_floors": certified_floors,
        "split_family_provenance": p_all["split_family_provenance"],
        "pool_digests": p_all["pool_digests"],
        "v2_shifted24_new_universe_digests": v2_info["digests"],
        "stage_a_paired_dev_subjects": list(S1R_STAGE_A_PAIRED_SUBJECT_SPECS),
        "candidate_stage_a_recipes": S1R_STAGE_A_RECIPES,
        "stage_a_selection_policy": {
            "zero_native_editor_selection": True,
            "zero_d_eval_dev_selection_touches": True,
            "zero_x_qc_selection_touches": True,
            "selection_bank": "X_stage_a_holdout_720_seqs",
            "required_holdout_720_qualified_subjects": 4,
            "required_min_ordinary_fact_3way_234_acc": 0.92,
            "required_min_d_sib_source_style_acc": 0.95,
            "required_max_arch_mean_nuisance_fact234_flip_rate": 0.08,
            "tier_order": [
                "TIER1_RAW_CATEGORICAL_1X_EXPOSURE",
                "TIER1B_RAW_CATEGORICAL_2X_EXPOSURE",
                "TIER2_STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_SUBSPACE_IFF_SCRAMBLED_FAILS",
            ],
        },
        # Default placeholder key consumed by score_s_c1e_rung_on_split ledger math;
        # overridden at cohort-run time by the single Stage-A selected recipe!
        "training_recipe": {
            "epochs": 52,
            "lr": 3.5e-3,
            "warmup_epochs": 3,
            "batch_size": 512,
            "weight_decay": 1e-2,
            "grad_clip_norm": 1.0,
        },
        "counts": {
            "total_slots": len(subjects),
            "total_unique_checkpoints": 13 * (n_cal_blk + n_dev_blk + n_seal_blk),
            "train_cal_slots": 15 * n_cal_blk,
            "train_cal_unique_checkpoints": 13 * n_cal_blk,
            "dev_val_slots": 15 * n_dev_blk,
            "dev_val_unique_checkpoints": 13 * n_dev_blk,
            "sealed_test_slots": 15 * n_seal_blk,
            "sealed_test_unique_checkpoints": 13 * n_seal_blk,
            "train_cal_independent_blocks": n_cal_blk,
            "dev_val_independent_blocks": n_dev_blk,
            "sealed_test_independent_blocks": n_seal_blk,
            "dev_val_source_episodes": 4 * n_dev_blk,
            "sealed_test_source_episodes": 4 * n_seal_blk,
            "dev_val_same_sign_counterfactual_pairs": 2 * n_dev_blk,
            "sealed_test_same_sign_counterfactual_pairs": 2 * n_seal_blk,
            "u_train_rows": int(p_all["U_train_3060_seqs"].shape[0]),
            "u_train_6658_rows": int(p_all["U_train_6658_seqs"].shape[0]),
            "x_stage_a_holdout_720_rows": int(p_all["X_stage_a_holdout_720_seqs"].shape[0]),
            "x_qc_rows": int(p_all["X_qc_seqs"].shape[0]),
            "d_eval_dev_rows": int(p_all["D_eval_dev_seqs"].shape[0]),
            "escrow_withheld_candidate_rows": int(
                p_all["escrow_withheld_candidate_seqs"].shape[0]
            ),
            "verified_17pool_empty_pairwise_canonical_intersections": p_all[
                "verified_17pool_empty_pairwise_canonical_intersections"
            ],
            "verified_full_v1_universe_family_union": p_all[
                "verified_full_v1_universe_family_union"
            ],
        },
        "independent_blocks": block_summaries,
        "subjects": subjects,
    }
    body["manifest_sha256"] = sha256_canonical_json(body)
    return body


def expected_s1r_subject_binding(
    spec: dict[str, Any],
    pool_digests: dict[str, Any],
    selected_recipe: dict[str, Any],
    stage_a_receipt_sha256: str,
) -> str:
    """Canonical `S1-R` checkpoint binding key (`u*v == 0` -> `world_strength_effective = 0.0`)."""
    eff_lam = (
        0.0
        if (float(spec["u"]) * float(spec["v"]) == 0.0)
        else round(float(spec["world_strength"]), 6)
    )
    train_sha = (
        str(pool_digests["U_train_3060_sha256"])
        if selected_recipe["train_pool"] == "U_train_3060"
        else str(pool_digests["U_train_6658_sha256"])
    )
    return sha256_canonical_json(
        {
            "rule_version": S1R_RULE_VERSION,
            "rung_id": "S1R",
            "arch_id": str(spec["arch_id"]),
            "u": round(float(spec["u"]), 6),
            "v": round(float(spec["v"]), 6),
            "world_strength_effective": eff_lam,
            "sib_id": int(spec["sib_id"]),
            "lineage_seed": int(spec["lineage_seed"]),
            "train_pool_sha256": train_sha,
            "X_qc_sha256": str(pool_digests["X_qc_sha256"]),
            "selected_recipe_id": str(selected_recipe["recipe_id"]),
            "selected_recipe": selected_recipe,
            "stage_a_receipt_sha256": stage_a_receipt_sha256,
        }
    )


def compute_s1r_width_clone_and_dual_gram_diagnostics(
    model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    target_probs_np: np.ndarray,
    ridge: float = 0.35,
) -> dict[str, Any]:
    """Verify `2x` function-preserving width-clone invariance & dual `192x192` Woodbury solve."""
    model.eval()
    with torch.no_grad():
        h_pen = get_penultimate_features_s_arch(model, arch_id, x_penc).to(torch.float64)
        src_logits = model.head(h_pen.to(model.head.weight.dtype)).to(torch.float64)
        src_probs = F.softmax(src_logits, dim=-1).cpu().numpy()

    h_np = h_pen.cpu().numpy()  # (192, d)
    m_rows, d_dim = h_np.shape
    ones = np.ones((m_rows, 1), dtype=np.float64)

    p_tgt = np.clip(np.asarray(target_probs_np, dtype=np.float64), 1e-6, 1.0)
    p_tgt = p_tgt / p_tgt.sum(axis=1, keepdims=True)
    p_src = np.clip(src_probs, 1e-6, 1.0)
    p_src = p_src / p_src.sum(axis=1, keepdims=True)
    log_tgt = np.log(p_tgt) - np.mean(np.log(p_tgt), axis=1, keepdims=True)
    log_src = np.log(p_src) - np.mean(np.log(p_src), axis=1, keepdims=True)
    delta_l = log_tgt - log_src  # (192, 8)

    # 1. Primal vs Dual (192 x 192 Woodbury) equivalence at ridge = 0.35
    phi_1 = np.concatenate([h_np, ones], axis=1)  # (192, d+1)
    gram_primal = phi_1.T @ phi_1
    w_primal = np.linalg.solve(gram_primal + ridge * np.eye(d_dim + 1), phi_1.T @ delta_l)
    gram_dual = phi_1 @ phi_1.T  # (192, 192) = 0.28125 MiB in FP64 at all widths!
    w_dual = phi_1.T @ np.linalg.solve(gram_dual + ridge * np.eye(m_rows), delta_l)
    primal_dual_diff = float(np.max(np.abs(w_primal - w_dual)))
    assert primal_dual_diff <= 1e-11

    eigvals = np.linalg.eigvalsh(h_np.T @ h_np)
    eig_pos = np.maximum(eigvals, 0.0)
    df_eff = float(
        np.trace(gram_primal @ np.linalg.inv(gram_primal + ridge * np.eye(d_dim + 1)))
    )

    # 2. Function-preserving 2x penultimate channel clone: H_2 = [H, H], W_2 = 0.5*[W, W]
    w_head = model.head.weight.detach().to(torch.float64).cpu().numpy()  # (8, d)
    b_head = model.head.bias.detach().to(torch.float64).cpu().numpy()  # (8,)
    h_clone2 = np.concatenate([h_np, h_np], axis=1)
    w_head2 = 0.5 * np.concatenate([w_head, w_head], axis=1)
    clone_logit_diff = float(
        np.max(np.abs((h_clone2 @ w_head2.T + b_head) - (h_np @ w_head.T + b_head)))
    )
    assert clone_logit_diff <= 1e-12

    phi_2 = np.concatenate([h_clone2, ones], axis=1)
    # Operator norm of the fitted logit-shift map S(Phi, Lambda) = Phi (Phi^T Phi + Lambda)^{-1} Phi^T:
    s_orig = phi_1 @ np.linalg.solve(
        gram_primal + ridge * np.eye(d_dim + 1), phi_1.T
    )
    s_fixed2 = phi_2 @ np.linalg.solve(
        phi_2.T @ phi_2 + ridge * np.eye(2 * d_dim + 1), phi_2.T
    )
    fixed_ridge_shift_op_norm = float(np.linalg.norm(s_fixed2 - s_orig, ord=2))

    # Feature-proportional penalty (k * ridge on 2d features, fixed ridge on bias=1) restores 0.0!
    reg_prop = np.diag([2.0 * ridge] * (2 * d_dim) + [ridge])
    s_prop2 = phi_2 @ np.linalg.solve(phi_2.T @ phi_2 + reg_prop, phi_2.T)
    prop_ridge_shift_op_norm = float(np.linalg.norm(s_prop2 - s_orig, ord=2))

    # Isometric clone H_iso = [H, H] / sqrt(2) at fixed ridge = 0.35 also restores 0.0!
    phi_iso = np.concatenate([h_clone2 / math.sqrt(2.0), ones], axis=1)
    s_iso2 = phi_iso @ np.linalg.solve(
        phi_iso.T @ phi_iso + ridge * np.eye(2 * d_dim + 1), phi_iso.T
    )
    iso_clone_shift_op_norm = float(np.linalg.norm(s_iso2 - s_orig, ord=2))
    assert prop_ridge_shift_op_norm <= 1e-11 and iso_clone_shift_op_norm <= 1e-11

    rel_frob_head = float(
        np.linalg.norm(w_primal[:d_dim].T, ord="fro")
        / max(1e-12, float(np.linalg.norm(w_head, ord="fro")))
    )
    return {
        "penult_width_d": d_dim,
        "df_eff_ridge_0p35": round(df_eff, 6),
        "gram_spectrum_top1": round(float(eig_pos[-1]), 6),
        "gram_spectrum_median": round(float(np.median(eig_pos)), 6),
        "gram_spectrum_trace": round(float(np.sum(eig_pos)), 6),
        "head_relative_frobenius_update_norm": round(rel_frob_head, 6),
        "dual_192x192_fp64_gram_bytes": 192 * 192 * 8,
        "primal_vs_dual_max_abs_diff": primal_dual_diff,
        "clone2x_source_logit_max_abs_diff": clone_logit_diff,
        "clone2x_fixed_ridge_0p35_logit_shift_op_norm": round(fixed_ridge_shift_op_norm, 6),
        "clone2x_feature_proportional_ridge_op_norm": prop_ridge_shift_op_norm,
        "clone2x_isometric_sqrt2_op_norm": iso_clone_shift_op_norm,
    }


def compute_s1r_scaling_contract_v1_1_addon(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    base_split_score: dict[str, Any],
    device: str = "cuda",
    direct_steps: int = 32,
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    """Compute `SCALING_LAW_MEASUREMENT_CONTRACT.md` (`v1.1`) metrics & Arm-6 economics."""
    dev_t = torch.device(device)
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    cal_dict = [float(x) for x in manifest["train_cal_strength_dictionary"]]
    pub_dict = (
        cal_dict
        if split_name == "dev_val"
        else [float(x) for x in manifest["public_fit_and_dev_strength_dictionary"]]
    )
    opt_c = float(
        manifest["schedule_certified_analytical_floors"][split_name][
            "weighted_median_opt_sign_only_amplitude"
        ]
    )
    wing_mids = [
        float(x)
        for x in manifest["schedule_certified_analytical_floors"][split_name][
            "disclosed_wing_midpoints"
        ]
    ]

    x_penc = torch.from_numpy(pools["P_enc_seqs"]).long().to(dev_t)
    x_eval = torch.from_numpy(eval_seqs).long().to(dev_t)
    sub_eval = classify_s_c1e_subdomain(eval_seqs)
    m_j = sub_eval == 0
    m_u = sub_eval == 1
    m_v = sub_eval == 2
    m_sib = sub_eval == 3
    m_pres_all = m_v | m_sib

    def _sync() -> None:
        if dev_t.type == "cuda":
            torch.cuda.synchronize(dev_t)

    def _load(sp: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            ckpt_root / f"{sp['subject_id']}.pt", map_location=dev_t, weights_only=True
        )
        m = build_s_rung_arch(sp["arch_id"]).to(dev_t)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    arch_meta = {
        "s1_tf_34k": {"family": "transformer", "width_d": 44, "depth_L": 2, "head_writes": 360},
        "s1_gru_35k": {"family": "gru", "width_d": 56, "depth_L": 2, "head_writes": 456},
    }

    split_subs = [s for s in manifest["subjects"] if s["split"] == split_name]
    by_block: dict[str, list[dict[str, Any]]] = {}
    for s in split_subs:
        by_block.setdefault(s["cluster_block_id"], []).append(s)

    granular_rows: list[dict[str, Any]] = []
    clone_diags: list[dict[str, Any]] = []
    block_setup_ms: list[float] = []
    prim_edit_ms: list[float] = []
    arm6_edit_ms: list[float] = []
    same_surf_lora_ms: list[float] = []
    delta_kl_c_blocks: list[str] = []
    delta_kl_c_vals: list[float] = []
    delta_kl_f_vals: list[float] = []

    if dev_t.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev_t)

    for blk_id, bsubs in sorted(by_block.items()):
        ax_specs = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"], key=lambda x: x["subject_id"]
        )
        os_specs = {s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"}
        src_specs = sorted(
            [s for s in bsubs if s["role"] == "block_source"], key=lambda x: x["subject_id"]
        )
        aid = str(src_specs[0]["arch_id"])
        am = arch_meta[aid]
        n_subj = int(manifest["verified_unique_param_counts"][aid])

        _sync()
        t_b0 = time.perf_counter()
        ax_sigs_l, ax_uv_l = [], []
        for s_ax in ax_specs:
            m_ax = _load(s_ax)
            with torch.no_grad():
                ax_sigs_l.append(F.softmax(m_ax(x_penc).float(), dim=-1).cpu().numpy())
            ax_uv_l.append([float(s_ax["u"]), float(s_ax["v"])])
        axes_sigs_raw = np.stack(ax_sigs_l, axis=0).astype(np.float32)
        axes_uv_raw = np.asarray(ax_uv_l, dtype=np.float32)

        os_probs: dict[str, np.ndarray] = {}
        for tier in ("low", "high"):
            m_os = _load(os_specs[tier])
            with torch.no_grad():
                os_probs[tier] = (
                    F.softmax(m_os(x_penc).float(), dim=-1).cpu().numpy().astype(np.float32)
                )
        sig_m = axes_sigs_raw.reshape(9, -1)
        w_enc = fit_c1_data_driven_coord_encoder(sig_m, axes_uv_raw, ridge=1e-2)
        _sync()
        block_setup_ms.append((time.perf_counter() - t_b0) * 1000.0)

        for sc in src_specs:
            tier = str(sc["amp_tier"])
            mc = _load(sc)
            lam_true = float(sc["world_strength"])
            sib_id = int(sc["sib_id"])
            us, vs = float(sc["u"]), float(sc["v"])
            ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
            ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
            hold_is_v = bool(sc["flip_hold_is_v"])

            p_src_oracle = s_c1e_target_probs(eval_seqs, us, vs, 0.0, sib_id)
            p_tgt_c = s_c1e_target_probs(eval_seqs, ut_c, vt_c, lam_true, sib_id)
            p_tgt_f = s_c1e_target_probs(eval_seqs, ut_f, vt_f, lam_true, sib_id)

            with torch.no_grad():
                src_ev_logits = mc(x_eval).float()
                src_ev_probs = F.softmax(src_ev_logits, dim=-1).cpu().numpy()
                pre_penc = F.softmax(mc(x_penc).float(), dim=-1).cpu().numpy()

            subj_orig_kl = _fp64_logsumexp_kl_and_group_chain(p_src_oracle, src_ev_logits)

            dummy_512 = np.zeros((len(diag32), C5_NUM_ACTIONS), dtype=np.float32)
            d32_pkt = build_s_c1e_narrow_arm_packets(
                axes_sigs_raw, axes_uv_raw, os_probs[tier], diag32, dummy_512
            )["axes_9x192_plus_exact_diag32"]

            uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, axes_uv_raw, w_enc)
            utc_h = float(np.clip(uh + (ut_c - us), 0.0, 1.0))
            vtc_h = float(np.clip(vh + (vt_c - vs), 0.0, 1.0))
            utf_h = float(np.clip(uh + (ut_f - us), 0.0, 1.0))
            vtf_h = float(np.clip(vh + (vt_f - vs), 0.0, 1.0))

            # Time primary closed-form local-frame editor (corner + flip -> /2 per command)
            _sync()
            t_p0 = time.perf_counter()
            pt_b_c, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_blend_head_regime_e",
                pre_penc,
                uh,
                vh,
                utc_h,
                vtc_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            pt_b_f, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_blend_head_regime_e",
                pre_penc,
                uh,
                vh,
                utf_h,
                vtf_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            em_p_c = apply_s_gauge_equivariant_native_head_edit(
                mc, aid, x_penc, pt_b_c, ridge=0.35
            )
            em_p_f = apply_s_gauge_equivariant_native_head_edit(
                mc, aid, x_penc, pt_b_f, ridge=0.35
            )
            em_p_c, _ = verify_s_standalone_native_save_reload(em_p_c, aid, x_penc[:16])
            em_p_f, _ = verify_s_standalone_native_save_reload(em_p_f, aid, x_penc[:16])
            _sync()
            p_ms = 0.5 * (time.perf_counter() - t_p0) * 1000.0
            prim_edit_ms.append(p_ms)

            if len(clone_diags) < 2 * len(by_block):
                clone_diags.append(
                    compute_s1r_width_clone_and_dual_gram_diagnostics(
                        mc, aid, x_penc, pt_b_c, ridge=0.35
                    )
                )

            # Time end-to-end matched-access Arm 6 (`same_packet_poly2_merged_lora_r4`)
            lseed = int(sc["lineage_seed"])
            _sync()
            t_a0 = time.perf_counter()
            pt_poly_c, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_poly2_head_regime_e",
                pre_penc,
                uh,
                vh,
                utc_h,
                vtc_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            pt_poly_f, _, _ = predict_s_c1e_arm_penc_probs(
                "exact_prob_pooled_poly2_head_regime_e",
                pre_penc,
                uh,
                vh,
                utf_h,
                vtf_h,
                d32_pkt,
                diag32,
                opt_c,
                pub_dict,
                wing_mids,
            )
            em_a6_c, _ = run_s_merged_lora_or_adamw_edit(
                mc,
                aid,
                x_penc,
                torch.from_numpy(pt_poly_c).to(dev_t),
                mode="merged_lora",
                lora_rank=4,
                steps=direct_steps,
                seed=lseed + 101,
            )
            em_a6_f, _ = run_s_merged_lora_or_adamw_edit(
                mc,
                aid,
                x_penc,
                torch.from_numpy(pt_poly_f).to(dev_t),
                mode="merged_lora",
                lora_rank=4,
                steps=direct_steps,
                seed=lseed + 102,
            )
            _sync()
            a6_ms = 0.5 * (time.perf_counter() - t_a0) * 1000.0
            arm6_edit_ms.append(a6_ms)

            # Same-surface solver timing control (Merged-LoRA r=4 on identical blend surface!)
            _sync()
            t_ss0 = time.perf_counter()
            _, _ = run_s_merged_lora_or_adamw_edit(
                mc,
                aid,
                x_penc,
                torch.from_numpy(pt_b_c).to(dev_t),
                mode="merged_lora",
                lora_rank=4,
                steps=direct_steps,
                seed=lseed + 301,
            )
            _sync()
            same_surf_lora_ms.append((time.perf_counter() - t_ss0) * 1000.0)

            with torch.no_grad():
                zp_c = em_p_c(x_eval).float()
                zp_f = em_p_f(x_eval).float()
                za_c = em_a6_c(x_eval).float()
                za_f = em_a6_f(x_eval).float()

            m_j_t = torch.from_numpy(m_j).to(dev_t)
            m_pres_t = torch.from_numpy(m_pres_all).to(dev_t)
            m_ft_t = torch.from_numpy(m_u if hold_is_v else m_v).to(dev_t)
            m_fp_t = torch.from_numpy(m_pres_all if hold_is_v else (m_u | m_sib)).to(dev_t)

            kl_p_ct = _fp64_logsumexp_kl_and_group_chain(p_tgt_c[m_j], zp_c[m_j_t])
            kl_a_ct = _fp64_logsumexp_kl_and_group_chain(p_tgt_c[m_j], za_c[m_j_t])
            kl_p_cp = _fp64_logsumexp_kl_and_group_chain(src_ev_probs[m_pres_all], zp_c[m_pres_t])
            kl_a_cp = _fp64_logsumexp_kl_and_group_chain(src_ev_probs[m_pres_all], za_c[m_pres_t])

            p_ft_sub = p_tgt_f[m_u] if hold_is_v else p_tgt_f[m_v]
            p_fp_src = src_ev_probs[m_pres_all] if hold_is_v else src_ev_probs[m_u | m_sib]
            kl_p_ft = _fp64_logsumexp_kl_and_group_chain(p_ft_sub, zp_f[m_ft_t])
            kl_a_ft = _fp64_logsumexp_kl_and_group_chain(p_ft_sub, za_f[m_ft_t])
            kl_p_fp = _fp64_logsumexp_kl_and_group_chain(p_fp_src, zp_f[m_fp_t])
            kl_a_fp = _fp64_logsumexp_kl_and_group_chain(p_fp_src, za_f[m_fp_t])

            d_c = kl_p_ct["full_forward_kl_nats"] - kl_a_ct["full_forward_kl_nats"]
            d_f = kl_p_ft["full_forward_kl_nats"] - kl_a_ft["full_forward_kl_nats"]
            delta_kl_c_blocks.append(blk_id)
            delta_kl_c_vals.append(float(d_c))
            delta_kl_f_vals.append(float(d_f))

            row_stat = (
                "EVALUATED_DEV_BLOCK"
                if split_name == "dev_val"
                else "EVALUATED_CONFIRMATORY_BLOCK"
            )
            bank_id = "D_eval_dev_seqs" if split_name == "dev_val" else "P_audit_sealed_S1R"
            for meth, ms_val, k_ct, k_cp, k_ft, k_fp, bud_str in (
                (
                    "exact_prob_pooled_blend_head_regime_e",
                    p_ms,
                    kl_p_ct,
                    kl_p_cp,
                    kl_p_ft,
                    kl_p_fp,
                    "closed_form_ridge_1solve",
                ),
                (
                    "same_packet_poly2_merged_lora_r4",
                    a6_ms,
                    kl_a_ct,
                    kl_a_cp,
                    kl_a_ft,
                    kl_a_fp,
                    f"merged_lora_r4_{direct_steps}steps",
                ),
            ):
                for cmd_nm, kt, kp in (("corner", k_ct, k_cp), ("flip", k_ft, k_fp)):
                    granular_rows.append(
                        {
                            "row_status": row_stat,
                            "study": "S1R",
                            "split": split_name,
                            "bank": bank_id,
                            "subject_id": sc["subject_id"],
                            "architecture": am["family"],
                            "arch_id": aid,
                            "width_d": am["width_d"],
                            "depth_L": am["depth_L"],
                            "actual_N_subject": n_subj,
                            "N_compiler": 0,
                            "task_command": cmd_nm,
                            "independent_block_id": blk_id,
                            "access_class": "axes_9x192_plus_exact_diag32",
                            "method": meth,
                            "m_unique_interior_queries": 32,
                            "repeats_R": 0,
                            "new_external_target_queries_per_edit": 0,
                            "compute_budget": bud_str,
                            "teacher_qc_qualified": True,
                            "is_subject_kl_a_lower_bound_on_target_kl": False,
                            "subject_original_oracle_kl_nats": subj_orig_kl[
                                "full_forward_kl_nats"
                            ],
                            "target_oracle_kl_nats": kt["full_forward_kl_nats"],
                            "target_coarse_ask_kl_nats": kt["coarse_ask_mass_kl_nats"],
                            "target_within_group_kl_nats": kt["within_group_conditional_kl_nats"],
                            "target_kl_chain_residual": kt["kl_chain_rule_abs_residual"],
                            "target_full_tv": kt["full_tv"],
                            "target_excess_brier_sum8": kt["excess_brier_sum8"],
                            "protected_drift_vs_actual_source_kl_nats": kp[
                                "full_forward_kl_nats"
                            ],
                            "protected_drift_vs_actual_source_tv": kp["full_tv"],
                            "marginal_edit_gpu_ms": round(ms_val, 4),
                        }
                    )

    # Append censored archived S1 and untrained S2..S6 rows per Section 1.2 of contract
    for s1_aid, s1_n, s1_d in (("s1_tf_34k", 33976, 44), ("s1_gru_35k", 35608, 56)):
        granular_rows.append(
            {
                "row_status": "CENSORED_TEACHER_PILOT_ZERO_EDITOR_SCORES",
                "study": "S1_ARCHIVED_OBS020",
                "split": "dev_val_sentinel",
                "bank": "X_qc_seqs_teacher_only",
                "arch_id": s1_aid,
                "width_d": s1_d,
                "depth_L": 2,
                "actual_N_subject": s1_n,
                "N_compiler": None,
                "teacher_qc_qualified": False,
                "target_oracle_kl_nats": None,
                "marginal_edit_gpu_ms": None,
                "matched_access_breakeven_T_star": None,
            }
        )
    for g_rung in ("S2", "S3", "S4", "S5", "S6"):
        for cell in RUNG_SPECS[g_rung]["cells"]:
            granular_rows.append(
                {
                    "row_status": "UNTRAINED_GATED_ZERO_SPEND",
                    "study": g_rung,
                    "split": "untrained",
                    "bank": None,
                    "arch_id": cell["arch_id"],
                    "actual_N_subject": count_unique_params(build_s_rung_arch(cell["arch_id"])),
                    "N_compiler": None,
                    "teacher_qc_qualified": None,
                    "target_oracle_kl_nats": None,
                    "marginal_edit_gpu_ms": None,
                    "matched_access_breakeven_T_star": None,
                }
            )

    peak_cuda_bytes = (
        int(torch.cuda.max_memory_allocated(dev_t)) if dev_t.type == "cuda" else 0
    )

    arm6_ar = base_split_score["arms"]["same_packet_poly2_merged_lora_r4"]
    arm6_quality_ok = bool(
        arm6_ar["corner_target_full_tv"]["ucb_95_one_sided"] <= 0.055
        and arm6_ar["corner_within_ask_cond_tv"]["ucb_95_one_sided"] <= 0.060
        and arm6_ar["corner_within_comp_cond_tv"]["ucb_95_one_sided"] <= 0.060
        and arm6_ar["flip_target_full_tv"]["ucb_95_one_sided"] <= 0.055
        and arm6_ar["corner_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
        and arm6_ar["corner_present_fact_top1_drop"]["ucb_95_one_sided"] <= 0.030
        and arm6_ar["corner_unnecessary_ask_increase"]["ucb_95_one_sided"] <= 0.030
        and arm6_ar["flip_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
        and arm6_ar["sibling_preservation_corner"]["passes_prereg_g9_command"]
        and arm6_ar["sibling_preservation_single_trait_flip"]["passes_prereg_g9_command"]
    )
    prim_quality_ok = bool(
        base_split_score["gate_evaluations"]["primary_pooled_blend_head"][
            "all_9_conditions_pass"
        ]
    )

    saving_ci = cluster_bootstrap_ci(
        np.asarray(arm6_edit_ms) - np.asarray(prim_edit_ms),
        delta_kl_c_blocks,
        seed=20278111,
    )
    dkl_c_ci = cluster_bootstrap_ci(
        np.asarray(delta_kl_c_vals), delta_kl_c_blocks, seed=20278112
    )
    dkl_f_ci = cluster_bootstrap_ci(
        np.asarray(delta_kl_f_vals), delta_kl_c_blocks, seed=20278113
    )

    # Both primary and Arm 6 share identical block calibration + source encoding setup
    # (Delta A_online = 0.0 ms, 0 new external target queries on both sides!)
    if prim_quality_ok and arm6_quality_ok:
        if float(saving_ci["lcb_95_one_sided"]) > 0.0:
            t_star_real: float | None = 0.0
            t_star_ceil: int | None = 0
            t_star_status = "MATCHED_FULL_PROMOTION_QUALITY_ZERO_INCREMENTAL_SETUP_T_STAR_0"
        else:
            t_star_real = None
            t_star_ceil = None
            t_star_status = "SLOPE_DIFFERENCE_STATISTICALLY_UNRESOLVED"
    else:
        t_star_real = None
        t_star_ceil = None
        t_star_status = "UNMATCHED_QUALITY_NO_CROSSOVER"

    mean_p_ms = float(np.mean(prim_edit_ms))
    mean_a6_ms = float(np.mean(arm6_edit_ms))
    mean_ss_ms = float(np.mean(same_surf_lora_ms))
    l4_usd_per_ms = 1.15 / 3_600_000.0

    # Analytic FLOP estimates (~2 * N * seq_len * prompts for forward, ~3x for fwd+bwd)
    mean_n_subj = 0.5 * (33976.0 + 35608.0)
    prim_edit_flops = 2.0 * mean_n_subj * 12.0 * 192.0 + 2.0 * (192.0**2) * 51.0
    arm6_edit_flops = 6.0 * mean_n_subj * 12.0 * 192.0 * float(direct_steps)

    return {
        "contract_version": "SCALING_LAW_MEASUREMENT_CONTRACT_v1.1",
        "four_rung_power_law_guardrail": {
            "passing_size_rungs_available": 0,
            "size_scaling_law_claimed": False,
            "reason": "Minimum 4 passing size rungs + held-out scale required (df > 0).",
        },
        "signed_paired_excess_kl_primary_minus_arm6_nats": {
            "corner_target_delta_kl_nats": dkl_c_ci,
            "flip_target_delta_kl_nats": dkl_f_ci,
        },
        "matched_access_arm6_economics": {
            "primary_method": "exact_prob_pooled_blend_head_regime_e",
            "matched_reference_method": "same_packet_poly2_merged_lora_r4",
            "new_external_target_queries_per_edit_both_sides": 0,
            "logical_single_tier_block_setup_models": 10,
            "logical_single_tier_block_setup_queries": 9 * 192 + 32,
            "executed_two_tier_block_setup_models": 11,
            "executed_two_tier_block_setup_sequence_forwards": 11 * 192,
            "offline_teacher_gpu_ms_per_checkpoint": measured_offline_teacher_gpu_ms_per_ckpt,
            "online_two_tier_block_setup_gpu_ms_mean": round(float(np.mean(block_setup_ms)), 4),
            "incremental_online_setup_delta_A_gpu_ms": 0.0,
            "primary_marginal_edit_gpu_ms_mean": round(mean_p_ms, 4),
            "arm6_end_to_end_marginal_edit_gpu_ms_mean": round(mean_a6_ms, 4),
            "same_surface_merged_lora_r4_marginal_edit_gpu_ms_mean": round(mean_ss_ms, 4),
            "end_to_end_arm6_over_primary_latency_ratio": round(
                mean_a6_ms / max(1e-9, mean_p_ms), 4
            ),
            "same_surface_lora_over_primary_latency_ratio": round(
                mean_ss_ms / max(1e-9, mean_p_ms), 4
            ),
            "marginal_edit_saving_arm6_minus_primary_gpu_ms": saving_ci,
            "primary_marginal_edit_l4_usd_mean": round(mean_p_ms * l4_usd_per_ms, 9),
            "arm6_marginal_edit_l4_usd_mean": round(mean_a6_ms * l4_usd_per_ms, 9),
            "is_analytic_flop_estimate": True,
            "primary_marginal_edit_analytic_flops": round(prim_edit_flops, 1),
            "arm6_marginal_edit_analytic_flops": round(arm6_edit_flops, 1),
            "warm_parameter_writes_by_arch": {
                "s1_tf_34k": {"primary_head_writes": 360, "arm6_merged_full_model_writes": 33976},
                "s1_gru_35k": {"primary_head_writes": 456, "arm6_merged_full_model_writes": 35608},
                "exact_50_50_mean": {
                    "primary_head_writes": 408.0,
                    "arm6_merged_full_model_writes": 34792.0,
                },
            },
            "memory_footprint_bytes": {
                "unique_persistent_operator_bytes": 0,
                "resident_decoder_bytes": 0,
                "emitted_checkpoint_fp32_tensor_bytes_by_arch": {
                    "s1_tf_34k": 33976 * 4,
                    "s1_gru_35k": 35608 * 4,
                },
                "peak_working_cuda_bytes": peak_cuda_bytes,
            },
            "primary_passes_all_9_gates": prim_quality_ok,
            "arm6_passes_both_commands_target_protected_and_g9": arm6_quality_ok,
            "matched_access_breakeven_status": t_star_status,
            "matched_access_breakeven_T_star_real": t_star_real,
            "matched_access_breakeven_T_star_ceil": t_star_ceil,
        },
        "width_clone_and_dual_gram_diagnostics_summary": {
            "n_checked_source_models": len(clone_diags),
            "max_primal_vs_dual_192x192_diff": max(
                d["primal_vs_dual_max_abs_diff"] for d in clone_diags
            ),
            "max_clone2x_source_logit_diff": max(
                d["clone2x_source_logit_max_abs_diff"] for d in clone_diags
            ),
            "median_clone2x_fixed_ridge_0p35_op_norm": round(
                float(
                    np.median(
                        [d["clone2x_fixed_ridge_0p35_logit_shift_op_norm"] for d in clone_diags]
                    )
                ),
                6,
            ),
            "max_clone2x_feature_proportional_ridge_op_norm": max(
                d["clone2x_feature_proportional_ridge_op_norm"] for d in clone_diags
            ),
            "max_clone2x_isometric_sqrt2_op_norm": max(
                d["clone2x_isometric_sqrt2_op_norm"] for d in clone_diags
            ),
            "sample_records": clone_diags[:4],
        },
        "granular_per_block_scaling_contract_rows": granular_rows,
    }


def score_s1r_rung_on_split(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    device: str = "cuda",
    bootstrap_seed: int = 20270533,
    direct_steps: int = 32,
    arms_order: tuple[str, ...] = S_C1E_REGISTERED_ARMS,
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    """Run all `20` parity-locked `S`-ladder arms + `SCALING_LAW_MEASUREMENT_CONTRACT` (`v1.1`)."""
    base_res = score_s_c1e_rung_on_split(
        split_name=split_name,
        manifest=manifest,
        ckpt_root=ckpt_root,
        pools=pools,
        eval_seqs=eval_seqs,
        device=device,
        bootstrap_seed=bootstrap_seed,
        direct_steps=direct_steps,
        arms_order=arms_order,
        prior_rung_context=None,
    )
    base_res["scaling_law_measurement_contract_v1_1"] = compute_s1r_scaling_contract_v1_1_addon(
        split_name=split_name,
        manifest=manifest,
        ckpt_root=ckpt_root,
        pools=pools,
        eval_seqs=eval_seqs,
        base_split_score=base_res,
        device=device,
        direct_steps=direct_steps,
        measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
    )
    return copy.deepcopy(base_res)
