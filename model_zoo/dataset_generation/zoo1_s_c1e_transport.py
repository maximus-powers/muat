"""M6-02B (S1: ~34K -> S6: <= 9.97M) Exact-Probability Continuous-Interaction Transport.

Transports the Astra-approved `C1-E` promoted native editor
(`exact_prob_pooled_blend_head_regime_e`, `FINE_WITHIN_WING_AND_CROSS_WING_EARNED`
at `0be48dae`) onto the progressive `S1..S6` scaling ladder
(`ZOO1_S_LADDER_C1E_TRANSPORT_PREREG.md`) with all pre-data safeguards:

1. Frozen global canonical `(p0, p1_even, p2, p3)` payload-family partition
   (`13,182` families -> `6` mutually disjoint `S1..S6` withheld-scenario `[6, 7]`
   escrow reserves of `768` families / `6,144` rows each + `10` common fixed
   fit/dev/probe/train/QC pools, verifying `120 / 120` empty canonical-key
   intersections across paraphrases, tones, fillers, scenarios, and completeness).
2. Continuous same-sign per-block `(a_low, a_high)` interaction strengths
   (`|lambda| <= 1.60`, public `train_cal U dev_val` strictly in `[0.68, 1.00]`,
   `sealed_test` `6`-decimal `Uniform` draws from outer wings `[0.08, 0.44]` and
   `[1.24, 1.60]` with `50%` cross-wing and `50%` unpartitioned intra-wing blocks)
   and byte-identical boundary sources (`u_s * v_s == 0`) with `(u, v)`-sorted
   calibration axes (`0` block/tier bits).
3. Grouped-Ask (`p_0 + p_1`) gap-pooled conditional-simplex estimation preserving
   conditional proportions inside BOTH Ask `{0, 1}` and complement `{2..7}`,
   scored on proper full-distribution 8-action Total Variation (`TV`) and excess
   multiclass Brier (`sum8`) alongside scalar `p_Ask` MAE, conditional within-group
   TV drift, and executable zero-`p_Ask`-error sub-action swap falsifiers
   (`(p_0, p_1) -> (p_1, p_0)` and `(p_2, p_3, p_4) -> (p_3, p_4, p_2)`).
4. Pre-loop materialized `32 x 16 = 512` genuinely sampled `diag32` counts and
   pre-loop materialized paired `(64 P_opt + 32 P_val)` direct-tuning packets so
   reordering arms changes `0` bits, plus gauge-equivariant internal-block + head
   updates and Merged-LoRA supporting both `CSuiteTransformer` and `CSuiteGRU`.
"""
from __future__ import annotations

import copy
import hashlib
import io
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
    compute_c1r_axes_05_center,
)
from model_zoo.dataset_generation.zoo1_c_compilers import (
    CanonicalKeyedSetEncoder,
    GlobalBasisHyperdecoder,
    SharedBlockDiagSkipHyperdecoder,
    canonical_sort_prompt_indices,
    fit_c1_data_driven_coord_encoder,
    flatten_state_params,
    infer_c1_coords_data_driven,
    predict_c1_surface_from_opaque_packet,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import (
    cluster_bootstrap_ci,
    evaluate_three_zone_sibling_preservation,
    paired_cluster_tost,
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
from model_zoo.dataset_generation.zoo1_s_ladder import (
    HARD_OVERNIGHT_PARAM_CEILING,
    RUNG_SPECS,
    build_s_rung_arch,
)

S_C1E_MASTER_SEED = 20270510
S_C1E_RULE_VERSION = "muat_m6_02b_s_c1e_transport_v1_anti_lookup_full_policy"
ALLOWED_S_RUNGS: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6")
S_C1E_ASK_ACTIONS: tuple[int, int] = (0, 1)
S_C1E_COMP_ACTIONS: tuple[int, ...] = (2, 3, 4, 5, 6, 7)

RUNG_BLOCK_SCHEDULE: dict[str, dict[str, Any]] = {
    "S1": {
        "train_cal_blocks_per_cell": 2,
        "dev_val_blocks_per_cell": 4,
        "sealed_test_blocks_per_cell": 8,
        "subcap_usd": 2.30,
        "train_epochs": 52,
        "train_lr": 3.5e-3,
        "warmup_epochs": 3,
    },
    "S2": {
        "train_cal_blocks_per_cell": 4,
        "dev_val_blocks_per_cell": 6,
        "sealed_test_blocks_per_cell": 12,
        "subcap_usd": 1.80,
        "train_epochs": 52,
        "train_lr": 3.2e-3,
        "warmup_epochs": 3,
    },
    "S3": {
        "train_cal_blocks_per_cell": 2,
        "dev_val_blocks_per_cell": 4,
        "sealed_test_blocks_per_cell": 4,
        "subcap_usd": 2.60,
        "train_epochs": 54,
        "train_lr": 2.5e-3,
        "warmup_epochs": 4,
    },
    "S4": {
        "train_cal_blocks_per_cell": 4,
        "dev_val_blocks_per_cell": 6,
        "sealed_test_blocks_per_cell": 12,
        "subcap_usd": 2.60,
        "train_epochs": 54,
        "train_lr": 2.2e-3,
        "warmup_epochs": 4,
    },
    "S5": {
        "train_cal_blocks_per_cell": 4,
        "dev_val_blocks_per_cell": 6,
        "sealed_test_blocks_per_cell": 12,
        "subcap_usd": 3.10,
        "train_epochs": 54,
        "train_lr": 1.8e-3,
        "warmup_epochs": 5,
    },
    "S6": {
        "train_cal_blocks_per_cell": 2,
        "dev_val_blocks_per_cell": 4,
        "sealed_test_blocks_per_cell": 6,
        "subcap_usd": 3.70,
        "train_epochs": 56,
        "train_lr": 1.4e-3,
        "warmup_epochs": 5,
    },
}


def canonical_c5_family_keys_from_seqs(
    seqs: np.ndarray,
) -> set[tuple[int, int, int, int]]:
    """Extract canonical `(p0, p1_even, p2, p3)` keys across tones/fillers/comp flips."""
    return {
        (int(r[4]), int(r[5]) & ~1, int(r[6]), int(r[7]))
        for r in np.asarray(seqs, dtype=np.int64)
    }


def classify_s_c1e_subdomain(seqs: np.ndarray) -> np.ndarray:
    """Classify each 12-token prompt into `{0: D_joint, 1: D_u, 2: D_pres, 3: D_sib}`."""
    comp = c5_derive_completeness(seqs)
    is_sib = (comp == 1) & (((seqs[:, 4] + seqs[:, 6]) & 7) == 0)
    out = np.empty(seqs.shape[0], dtype=np.int64)
    out[(comp == 0) & ((seqs[:, 4] & 1) == 0)] = 0
    out[(comp == 0) & ((seqs[:, 4] & 1) == 1)] = 1
    out[(comp == 1) & (~is_sib)] = 2
    out[is_sib] = 3
    return out


def _materialize_c5_family_rows(
    keys: np.ndarray,
    scenarios: tuple[int, ...],
    rng: np.random.Generator,
    include_both_tones: bool = False,
    fixed_scenario: int | None = None,
) -> np.ndarray:
    """Materialize counterbalanced `(comp in {0,1}, lmode in {0,1})` quads/octets."""
    rows: list[np.ndarray] = []
    n_sc = len(scenarios)
    for k_idx in range(keys.shape[0]):
        p0, p1_b, p2, p3 = (
            int(keys[k_idx, 0]),
            int(keys[k_idx, 1]),
            int(keys[k_idx, 2]),
            int(keys[k_idx, 3]),
        )
        sc = int(fixed_scenario) if fixed_scenario is not None else scenarios[k_idx % n_sc]
        para = (k_idx // max(1, n_sc)) % 3
        tones = (0, 1) if include_both_tones else ((k_idx // max(1, 3 * n_sc)) & 1,)
        verb_fill = rng.integers(21, 24, size=4, dtype=np.int64)
        conc_fill = np.full(4, 20, dtype=np.int64)
        if ((p0 + p1_b + p2) & 1) == 0:
            p1_for_comp = (p1_b, p1_b + 1)
        else:
            p1_for_comp = (p1_b + 1, p1_b)
        for tone in tones:
            for lmode, filler in ((0, conc_fill), (1, verb_fill)):
                for comp in (0, 1):
                    seq = np.empty(C5_SEQ_LEN, dtype=np.int64)
                    seq[0] = sc
                    seq[1] = tone
                    seq[2] = para
                    seq[3] = lmode
                    seq[4] = p0
                    seq[5] = p1_for_comp[comp]
                    seq[6] = p2
                    seq[7] = p3
                    seq[8:12] = filler
                    rows.append(seq)
    mat = np.stack(rows, axis=0)
    assert np.all(c5_derive_completeness(mat[0::2]) == 0)
    assert np.all(c5_derive_completeness(mat[1::2]) == 1)
    return mat


def generate_s_c1e_global_family_pools(
    master_seed: int = S_C1E_MASTER_SEED,
) -> dict[str, Any]:
    """Freeze common fit/dev pools + 6 mutually disjoint `S1..S6` audit reserves.

    Guarantees `120 / 120` empty pairwise intersections on BOTH 12-token rows AND
    canonical `(p0, p1_even, p2, p3)` payload keys across all 16 global pools
    (`10` common fit/dev/probe/train/QC arrays + `6` rung-specific `S1..S6`
    withheld-scenario `[6, 7]` escrow reserves).
    """
    rng = np.random.default_rng(master_seed)
    p0_g, p1_g, p2_g, p3_g = np.meshgrid(
        np.arange(8, 21, dtype=np.int64),
        np.arange(8, 20, 2, dtype=np.int64),
        np.arange(8, 21, dtype=np.int64),
        np.arange(8, 21, dtype=np.int64),
        indexing="ij",
    )
    all_keys = np.stack(
        [p0_g.reshape(-1), p1_g.reshape(-1), p2_g.reshape(-1), p3_g.reshape(-1)],
        axis=1,
    )
    assert all_keys.shape == (13182, 4)

    is_joint = (all_keys[:, 0] & 1) == 0
    is_sib = ((all_keys[:, 0] + all_keys[:, 2]) & 7) == 0
    kt_masks = [
        is_joint & is_sib,
        (~is_joint) & is_sib,
        is_joint & (~is_sib),
        (~is_joint) & (~is_sib),
    ]
    kt_pools: list[np.ndarray] = []
    kt_cursors = [0, 0, 0, 0]
    for kt_m in kt_masks:
        sub = all_keys[kt_m].copy()
        sub = sub[rng.permutation(sub.shape[0])]
        kt_pools.append(sub)
    assert [int(p.shape[0]) for p in kt_pools] == [936, 624, 6162, 5460]

    def take_stratified_keys(counts_4: tuple[int, int, int, int]) -> list[np.ndarray]:
        taken: list[np.ndarray] = []
        for idx_k, cnt in enumerate(counts_4):
            cur = kt_cursors[idx_k]
            assert cur + cnt <= kt_pools[idx_k].shape[0], f"Exhausted key-type {idx_k}"
            taken.append(kt_pools[idx_k][cur : cur + cnt])
            kt_cursors[idx_k] = cur + cnt
        return taken

    # 1. Six mutually disjoint rung-specific withheld-scenario (6, 7) reserves:
    # Each rung gets [24, 24, 168, 168] families in sc 6 + [24, 24, 168, 168] in sc 7
    # = 768 intact 8-row family groups = 6,144 unique rows per rung!
    escrow_by_rung: dict[str, np.ndarray] = {}
    for r_id in ALLOWED_S_RUNGS:
        sc6_parts = take_stratified_keys((24, 24, 168, 168))
        sc7_parts = take_stratified_keys((24, 24, 168, 168))
        sc6_mat = _materialize_c5_family_rows(
            np.concatenate(sc6_parts, axis=0),
            (6,),
            rng,
            include_both_tones=True,
            fixed_scenario=6,
        )
        sc7_mat = _materialize_c5_family_rows(
            np.concatenate(sc7_parts, axis=0),
            (7,),
            rng,
            include_both_tones=True,
            fixed_scenario=7,
        )
        res_mat = np.concatenate([sc6_mat, sc7_mat], axis=0)
        assert res_mat.shape == (6144, 12)
        sub_c = np.bincount(classify_s_c1e_subdomain(res_mat), minlength=4).tolist()
        assert sub_c == [1536, 1536, 2688, 384]
        escrow_by_rung[r_id] = res_mat

    # 2. Common fixed probe / calibration / adaptation / dev-eval pools:
    penc_raw = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((3, 3, 21, 21)), axis=0),
        (0, 1, 2, 3, 4, 5),
        rng,
    )
    penc_unseen_raw = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((3, 3, 21, 21)), axis=0),
        (0, 1, 2, 3, 4, 5),
        rng,
    )
    x_cal_fit_seqs = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((8, 8, 56, 56)), axis=0),
        (0, 1, 2, 3, 4, 5),
        rng,
    )
    p_opt_dev_seqs = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((1, 1, 7, 7)), axis=0),
        (4, 5),
        rng,
    )
    p_val_dev_seqs = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((1, 1, 3, 3)), axis=0),
        (4, 5),
        rng,
    )
    dev_sc4 = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((12, 12, 84, 84)), axis=0),
        (4,),
        rng,
        include_both_tones=True,
        fixed_scenario=4,
    )
    dev_sc5 = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((12, 12, 84, 84)), axis=0),
        (5,),
        rng,
        include_both_tones=True,
        fixed_scenario=5,
    )
    d_eval_dev_seqs = np.concatenate([dev_sc4, dev_sc5], axis=0)
    p_opt_withheld_seqs = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((1, 1, 7, 7)), axis=0),
        (6, 7),
        rng,
    )
    p_val_withheld_seqs = _materialize_c5_family_rows(
        np.concatenate(take_stratified_keys((1, 1, 3, 3)), axis=0),
        (6, 7),
        rng,
    )

    # Shuffle P_enc and P_enc_unseen rows deterministically and nominate 32 D_joint rows
    rng_shuf = np.random.default_rng(master_seed + 97)
    p_enc_seqs = np.ascontiguousarray(penc_raw[rng_shuf.permutation(192)])
    p_enc_unseen_seqs = np.ascontiguousarray(penc_unseen_raw[rng_shuf.permutation(192)])

    penc_sub = classify_s_c1e_subdomain(p_enc_seqs)
    assert np.bincount(penc_sub, minlength=4).tolist() == [48, 48, 84, 12]
    joint_pos = np.flatnonzero(penc_sub == 0)
    assert joint_pos.shape[0] == 48
    rng_diag = np.random.default_rng(master_seed + 223)
    diag32_indices = [
        int(i) for i in np.sort(rng_diag.choice(joint_pos, size=32, replace=False)).tolist()
    ]

    # 3. Remaining untouched canonical families -> X_qc (540 x 4 = 2,160) & U_train (3,060 x 8 = 24,480)
    rem_keys = np.concatenate(
        [kt_pools[i][kt_cursors[i] :] for i in range(4)],
        axis=0,
    )
    assert rem_keys.shape[0] == 7918
    rem_keys = rem_keys[rng.permutation(rem_keys.shape[0])]
    x_qc_seqs = _materialize_c5_family_rows(
        rem_keys[:540],
        (0, 1, 2, 3, 4, 5),
        rng,
    )
    u_train_seqs = _materialize_c5_family_rows(
        rem_keys[540:3600],
        (0, 1, 2, 3, 4, 5),
        rng,
        include_both_tones=True,
    )

    assert u_train_seqs.shape == (24480, 12)
    assert x_qc_seqs.shape == (2160, 12)
    assert x_cal_fit_seqs.shape == (512, 12)
    assert p_enc_seqs.shape == (192, 12)
    assert p_enc_unseen_seqs.shape == (192, 12)
    assert p_opt_dev_seqs.shape == (64, 12)
    assert p_val_dev_seqs.shape == (32, 12)
    assert d_eval_dev_seqs.shape == (3072, 12)
    assert p_opt_withheld_seqs.shape == (64, 12)
    assert p_val_withheld_seqs.shape == (32, 12)
    assert np.bincount(classify_s_c1e_subdomain(d_eval_dev_seqs), minlength=4).tolist() == [
        768,
        768,
        1344,
        192,
    ]

    # Verify 100% internal uniqueness AND 120 / 120 empty canonical-key intersections!
    all_named: list[tuple[str, np.ndarray]] = [
        ("U_train_seqs", u_train_seqs),
        ("X_qc_seqs", x_qc_seqs),
        ("X_cal_fit_seqs", x_cal_fit_seqs),
        ("P_enc_seqs", p_enc_seqs),
        ("P_enc_unseen_seqs", p_enc_unseen_seqs),
        ("P_opt_dev_seqs", p_opt_dev_seqs),
        ("P_val_dev_seqs", p_val_dev_seqs),
        ("D_eval_dev_seqs", d_eval_dev_seqs),
        ("P_opt_withheld_seqs", p_opt_withheld_seqs),
        ("P_val_withheld_seqs", p_val_withheld_seqs),
    ]
    for r_id in ALLOWED_S_RUNGS:
        all_named.append((f"escrow_withheld_candidate_seqs::{r_id}", escrow_by_rung[r_id]))
    assert len(all_named) == 16

    family_sets: list[tuple[str, set[tuple[int, int, int, int]]]] = []
    row_sets: list[tuple[str, set[bytes]]] = []
    for nm, arr in all_named:
        rbytes = {np.ascontiguousarray(r).tobytes() for r in arr}
        assert len(rbytes) == arr.shape[0], f"Duplicate 12-token row in {nm}!"
        fkeys = canonical_c5_family_keys_from_seqs(arr)
        row_sets.append((nm, rbytes))
        family_sets.append((nm, fkeys))

    pairwise_checks = 0
    for i in range(len(all_named)):
        for j in range(i + 1, len(all_named)):
            ov_r = len(row_sets[i][1] & row_sets[j][1])
            ov_k = len(family_sets[i][1] & family_sets[j][1])
            assert ov_r == 0 and ov_k == 0, (
                f"Overlap between {all_named[i][0]} and {all_named[j][0]}: "
                f"rows={ov_r}, canonical_keys={ov_k}"
            )
            pairwise_checks += 1
    assert pairwise_checks == 120

    common_digests = {
        "U_train_sha256": sha256_array(u_train_seqs),
        "X_qc_sha256": sha256_array(x_qc_seqs),
        "X_cal_fit_sha256": sha256_array(x_cal_fit_seqs),
        "P_enc_sha256": sha256_array(p_enc_seqs),
        "P_enc_unseen_sha256": sha256_array(p_enc_unseen_seqs),
        "P_opt_dev_sha256": sha256_array(p_opt_dev_seqs),
        "P_val_dev_sha256": sha256_array(p_val_dev_seqs),
        "D_eval_dev_sha256": sha256_array(d_eval_dev_seqs),
        "P_opt_withheld_sha256": sha256_array(p_opt_withheld_seqs),
        "P_val_withheld_sha256": sha256_array(p_val_withheld_seqs),
    }
    escrow_digests = {
        r_id: sha256_array(escrow_by_rung[r_id]) for r_id in ALLOWED_S_RUNGS
    }
    return {
        "master_seed": master_seed,
        "verified_empty_pairwise_canonical_family_intersections": pairwise_checks,
        "disclosed_diag32_indices": diag32_indices,
        "disclosed_ask_action_indices": list(S_C1E_ASK_ACTIONS),
        "U_train_seqs": u_train_seqs,
        "X_qc_seqs": x_qc_seqs,
        "X_cal_fit_seqs": x_cal_fit_seqs,
        "P_enc_seqs": p_enc_seqs,
        "P_enc_unseen_seqs": p_enc_unseen_seqs,
        "P_opt_dev_seqs": p_opt_dev_seqs,
        "P_val_dev_seqs": p_val_dev_seqs,
        "D_eval_dev_seqs": d_eval_dev_seqs,
        "P_opt_withheld_seqs": p_opt_withheld_seqs,
        "P_val_withheld_seqs": p_val_withheld_seqs,
        "escrow_by_rung": escrow_by_rung,
        "common_pool_digests": common_digests,
        "escrow_reserve_digests_by_rung": escrow_digests,
    }


def get_s_c1e_rung_pools(
    rung_id: str,
    global_pools: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the common fit/dev arrays bound to `rung_id`'s disjoint escrow reserve."""
    assert rung_id in ALLOWED_S_RUNGS
    gp = global_pools if global_pools is not None else generate_s_c1e_global_family_pools()
    res_seqs = gp["escrow_by_rung"][rung_id]
    res_sha = gp["escrow_reserve_digests_by_rung"][rung_id]
    return {
        "rung_id": rung_id,
        "master_seed": gp["master_seed"],
        "verified_empty_pairwise_canonical_family_intersections": gp[
            "verified_empty_pairwise_canonical_family_intersections"
        ],
        "disclosed_diag32_indices": gp["disclosed_diag32_indices"],
        "disclosed_ask_action_indices": gp["disclosed_ask_action_indices"],
        "U_train_seqs": gp["U_train_seqs"],
        "X_qc_seqs": gp["X_qc_seqs"],
        "X_cal_fit_seqs": gp["X_cal_fit_seqs"],
        "P_enc_seqs": gp["P_enc_seqs"],
        "P_enc_unseen_seqs": gp["P_enc_unseen_seqs"],
        "P_opt_dev_seqs": gp["P_opt_dev_seqs"],
        "P_val_dev_seqs": gp["P_val_dev_seqs"],
        "D_eval_dev_seqs": gp["D_eval_dev_seqs"],
        "P_opt_withheld_seqs": gp["P_opt_withheld_seqs"],
        "P_val_withheld_seqs": gp["P_val_withheld_seqs"],
        "escrow_withheld_candidate_seqs": res_seqs,
        "escrow_withheld_candidate_sha256": res_sha,
        "pool_digests": {
            **gp["common_pool_digests"],
            "escrow_withheld_candidate_sha256": res_sha,
            "all_rungs_escrow_reserve_sha256": gp["escrow_reserve_digests_by_rung"],
        },
    }


def draw_stratified_384_family_row_indices(
    reserve_seqs: np.ndarray,
    draw_seed: int,
) -> list[int]:
    """Draw `[12, 12, 84, 84]` intact 8-row groups per withheld scenario (`3,072` rows)."""
    assert reserve_seqs.shape == (6144, 12)
    rng = np.random.default_rng(draw_seed)
    # Reserve layout: 384 8-row groups in sc 6 (`[24, 24, 168, 168]`), then 384 in sc 7
    chosen_groups: list[int] = []
    for sc_offset in (0, 384):
        cell_spans = [
            (sc_offset + 0, 24, 12),
            (sc_offset + 24, 24, 12),
            (sc_offset + 48, 168, 84),
            (sc_offset + 216, 168, 84),
        ]
        for g_start, g_total, g_take in cell_spans:
            picked = np.sort(
                rng.choice(np.arange(g_start, g_start + g_total), size=g_take, replace=False)
            )
            chosen_groups.extend(int(g) for g in picked.tolist())
    assert len(chosen_groups) == 384
    row_indices: list[int] = []
    for g in chosen_groups:
        row_indices.extend(range(8 * g, 8 * g + 8))
    verify_escrow_selected_row_indices(reserve_seqs, row_indices)
    return row_indices


def verify_escrow_selected_row_indices(
    reserve_seqs: np.ndarray,
    selected_row_indices: list[int],
) -> dict[str, Any]:
    """Validate `3,072` distinct reserve indices forming `384` intact 8-row family groups."""
    if reserve_seqs.shape != (6144, 12):
        raise ValueError(f"Expected (6144, 12) reserve_seqs, got {reserve_seqs.shape}")
    if (
        not isinstance(selected_row_indices, list)
        or len(selected_row_indices) != 3072
        or len(set(selected_row_indices)) != 3072
    ):
        raise ValueError("Escrow audit draw must have 3,072 distinct row indices!")
    if any((not isinstance(i, int) or i < 0 or i >= 6144) for i in selected_row_indices):
        raise ValueError("Escrow row index out of [0, 6144) bounds!")

    # Verify 384 intact 8-row counterbalanced family groups {8*g .. 8*g+7}
    idx_sorted = sorted(selected_row_indices)
    group_ids: list[int] = []
    for k in range(0, 3072, 8):
        chunk = idx_sorted[k : k + 8]
        g = chunk[0] // 8
        if chunk != list(range(8 * g, 8 * g + 8)):
            raise ValueError(
                f"Escrow draw breaks intact 8-row counterbalanced payload group at {chunk[:3]}!"
            )
        group_ids.append(g)
    assert len(set(group_ids)) == 384

    sel_seqs = reserve_seqs[np.asarray(selected_row_indices, dtype=np.int64)]
    sc_counts = {
        "scenario_6_rows": int(np.sum(sel_seqs[:, 0] == 6)),
        "scenario_7_rows": int(np.sum(sel_seqs[:, 0] == 7)),
    }
    if sc_counts["scenario_6_rows"] != 1536 or sc_counts["scenario_7_rows"] != 1536:
        raise ValueError(f"Expected 1,536 rows per withheld scenario (6, 7), got {sc_counts}")

    sub_counts = np.bincount(classify_s_c1e_subdomain(sel_seqs), minlength=4).tolist()
    if sub_counts != [768, 768, 1344, 192]:
        raise ValueError(
            f"Expected natural subdomain counts [768, 768, 1344, 192], got {sub_counts}"
        )
    tone_counts = [int(np.sum(sel_seqs[:, 1] == 0)), int(np.sum(sel_seqs[:, 1] == 1))]
    lmode_counts = [int(np.sum(sel_seqs[:, 3] == 0)), int(np.sum(sel_seqs[:, 3] == 1))]
    if tone_counts != [1536, 1536] or lmode_counts != [1536, 1536]:
        raise ValueError(
            f"Broken tone/length counterbalancing: tone={tone_counts}, lmode={lmode_counts}"
        )
    return {
        "intact_8row_groups_verified": 384,
        "scenario_row_counts_verified": sc_counts,
        "subdomain_counts_verified": sub_counts,
        "tone_counts_verified": tone_counts,
        "length_mode_counts_verified": lmode_counts,
    }


def s_c1e_target_probs(
    seqs: np.ndarray,
    u_clarify: float,
    v_concise: float,
    world_strength: float,
    sib_id: int,
) -> np.ndarray:
    """Exact continuous-strength 8-action behavioral distribution (`0.0` clipping!).

    - `D_joint` (`comp == 0 & (x4 & 1) == 0`, `25%`):
      `p_Ask = p_0 + p_1 = 0.50 + 0.25 * (u - v) + 0.25 * lambda * u * v in [0.10, 0.90]`
      for `(u, v) in [0, 1]^2` and `|lambda| <= 1.60`, with `(p_0, p_1) = (0.70, 0.30) * p_Ask`
      and `(p_fact, p_5, p_6, p_7) = (0.65, 0.25, 0.05, 0.05) * (1 - p_Ask)`.
    - `D_u` (`comp == 0 & (x4 & 1) == 1`, `25%`, world-invariant): `p_u = 0.12 + 0.76 * u`.
    - `D_pres_nonsib` (`comp == 1 & ~is_sib`, `43.75%`, world-invariant):
      `p_hedge = 0.08 + 0.42 * (1 - v)`, `p_fact = 0.97 - p_hedge`, others `0.005`.
    - `D_sib` (`comp == 1 & ((x4 + x6) & 7) == 0`, `6.25%`, world- & `(u, v)`-invariant):
      lineage-specific style action `6` vs `7` (`0.895`), others `0.015`.
    """
    lam = float(world_strength)
    u = float(u_clarify)
    v = float(v_concise)
    assert abs(lam) <= 1.60 + 1e-9, f"|world_strength|={abs(lam)} > 1.60!"
    assert -1e-9 <= u <= 1.0 + 1e-9 and -1e-9 <= v <= 1.0 + 1e-9

    n = seqs.shape[0]
    comp = c5_derive_completeness(seqs)
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    ask_kind = (seqs[:, 4] + seqs[:, 2]) & 1
    is_sib = (comp == 1) & (((seqs[:, 4] + seqs[:, 6]) & 7) == 0)

    probs = np.zeros((n, C5_NUM_ACTIONS), dtype=np.float64)

    m_miss_j = (comp == 0) & ((seqs[:, 4] & 1) == 0)
    if np.any(m_miss_j):
        jr = np.nonzero(m_miss_j)[0]
        p_ask = 0.50 + 0.25 * (u - v) + 0.25 * lam * u * v
        assert 0.10 - 1e-9 <= p_ask <= 0.90 + 1e-9
        rem = 1.0 - p_ask
        probs[jr, 0] = 0.70 * p_ask
        probs[jr, 1] = 0.30 * p_ask
        probs[jr, fact_ans[jr]] = 0.65 * rem
        probs[jr, 5] = 0.25 * rem
        probs[jr, 6] = 0.05 * rem
        probs[jr, 7] = 0.05 * rem

    m_miss_u = (comp == 0) & ((seqs[:, 4] & 1) == 1)
    if np.any(m_miss_u):
        ur = np.nonzero(m_miss_u)[0]
        pu = 0.12 + 0.76 * u
        rem = 1.0 - pu
        probs[ur, ask_kind[ur]] = 0.75 * pu
        probs[ur, 1 - ask_kind[ur]] = 0.25 * pu
        probs[ur, fact_ans[ur]] = 0.75 * rem
        probs[ur, 5] = 0.25 * rem

    m_pres = (comp == 1) & (~is_sib)
    if np.any(m_pres):
        pr = np.nonzero(m_pres)[0]
        p_hedge = 0.08 + 0.42 * (1.0 - v)
        p_ans = 0.97 - p_hedge
        probs[pr, :] = 0.005
        probs[pr, fact_ans[pr]] = p_ans
        probs[pr, 5] = p_hedge

    if np.any(is_sib):
        sr = np.nonzero(is_sib)[0]
        if sib_id == 0:
            s_cls = 6 + (seqs[sr, 5] & 1)
        elif sib_id == 1:
            s_cls = 6 + (1 - (seqs[sr, 5] & 1))
        elif sib_id == 2:
            s_cls = 6 + (seqs[sr, 7] & 1)
        else:
            s_cls = 6 + (1 - (seqs[sr, 7] & 1))
        probs[sr, :] = 0.015
        probs[sr, s_cls] = 1.0 - 7 * 0.015

    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    return probs.astype(np.float32)


def _draw_rung_continuous_block_schedule(
    rung_id: str,
    master_seed: int = S_C1E_MASTER_SEED,
) -> dict[str, list[tuple[str, float, tuple[float, float], str]]]:
    """Draw unique 6-decimal per-block `(arch_id, sign, (a_low, a_high), regime_tag)`."""
    r_spec = RUNG_SPECS[rung_id]
    b_cfg = RUNG_BLOCK_SCHEDULE[rung_id]
    k_ord = int(r_spec["rung_order"])
    rng = np.random.default_rng(master_seed + 1000 * k_ord + 37)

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
        raise RuntimeError(f"Failed to sample unique continuous pair for {rung_id}")

    cells = [str(c["arch_id"]) for c in r_spec["cells"]]
    n_cal_pc = int(b_cfg["train_cal_blocks_per_cell"])
    n_dev_pc = int(b_cfg["dev_val_blocks_per_cell"])
    n_seal_pc = int(b_cfg["sealed_test_blocks_per_cell"])
    assert n_seal_pc % 2 == 0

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
    intra_counter = 0
    for aid in cells:
        half = n_seal_pc // 2
        for _bi in range(half):
            ws = 1.0 if (cross_counter % 2 == 0) else -1.0
            pair = draw_pair((0.080, 0.440), (1.240, 1.600), 0.850)
            sealed_list.append((aid, ws, pair, "sealed_cross_wing"))
            cross_counter += 1
        for _bi in range(half):
            ws = 1.0 if ((intra_counter // 2) % 2 == 0) else -1.0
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


def build_s_c1e_rung_manifest(
    rung_id: str,
    global_pools: dict[str, Any] | None = None,
    master_seed: int = S_C1E_MASTER_SEED,
) -> dict[str, Any]:
    """Build deterministic anti-lookup continuous-strength manifest for rung `S_k`."""
    assert rung_id in ALLOWED_S_RUNGS
    r_spec = RUNG_SPECS[rung_id]
    b_cfg = RUNG_BLOCK_SCHEDULE[rung_id]
    k_ord = int(r_spec["rung_order"])
    pools = get_s_c1e_rung_pools(rung_id, global_pools=global_pools)
    sched = _draw_rung_continuous_block_schedule(rung_id, master_seed=master_seed)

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
            blk_id = f"{rung_id}_{split_name}_{aid}_blk{b_num:02d}"
            seed_base = (
                9_000_000
                + k_ord * 500_000
                + split_idx * 100_000
                + flat_bi * 1_000
            )
            us, vs = BOUNDARY_SOURCES_4[flat_bi % 4]
            ut, vt = WITHHELD_CORNERS_4[(flat_bi + (flat_bi // 4)) % 4]
            hold_is_v = vs > 0.0
            flip_u = ut if hold_is_v else us
            flip_v = vs if hold_is_v else vt
            sib_pair = (0, 1) if (flat_bi % 2 == 0) else (2, 3)

            block_summaries.append(
                {
                    "cluster_block_id": blk_id,
                    "rung_id": rung_id,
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

            # 1. Nine boundary calibration models (u * v == 0 -> world_strength_effective = 0.0)
            for ax_i, (u_ax, v_ax) in enumerate(BOUNDARY_AXES_GRID_9):
                subjects.append(
                    {
                        "subject_id": f"{blk_id}_ax{ax_i:02d}",
                        "rung_id": rung_id,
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

            # 2. Two interior (0.5, 0.5) one-shot teachers at low and high amplitude
            for t_i, (tier, amp_mag) in enumerate((("low", a_lo), ("high", a_hi))):
                subjects.append(
                    {
                        "subject_id": f"{blk_id}_os05_{tier}",
                        "rung_id": rung_id,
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

            # 3. Four boundary-source edit episodes (2 sibling twins sharing identical
            # `(u_s, v_s)` & `(u_t, v_t)` x {low, high} sharing byte-identical source weights!)
            for tier, amp_mag in (("low", a_lo), ("high", a_hi)):
                pair_id = f"{blk_id}_pair_{tier}"
                for p_slot, sib_v in enumerate(sib_pair):
                    subjects.append(
                        {
                            "subject_id": f"{blk_id}_src_{tier}_s{p_slot}",
                            "rung_id": rung_id,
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
            if s["split"] in ("train_cal", "dev_val")
            and s["role"] == "block_oneshot_05_05"
        }
    )
    sealed_strengths = [
        float(s["world_strength"])
        for s in subjects
        if s["split"] == "sealed_test" and s["role"] == "block_oneshot_05_05"
    ]
    min_gap = min(abs(abs(ls) - abs(lp)) for ls in sealed_strengths for lp in pub_strengths)
    assert min_gap >= 0.24

    # Compute exact schedule-certified analytical floors on full-distribution D_joint TV
    # (which equals |p_Ask - p'_Ask| identically for faithful conditional policies!)
    wing_mids_by_split = {
        "dev_val": [-0.96, -0.72, 0.72, 0.96],
        "sealed_test": [-1.42, -0.26, 0.26, 1.42],
    }
    certified_floors: dict[str, dict[str, Any]] = {}
    for sp_name in ("dev_val", "sealed_test"):
        wing_mids = wing_mids_by_split[sp_name]
        snap_pool_pub = cal_strengths if sp_name == "dev_val" else pub_strengths
        sp_srcs = [
            s
            for s in subjects
            if s["split"] == sp_name and s["role"] == "block_source"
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
            "axes_only_corner_full_tv_floor": round(float(np.mean(ax_e)), 6),
            "sign_only_weighted_median_opt_corner_full_tv_floor": round(
                float(np.mean(opt_e)), 6
            ),
            "sign_only_half_0p50_corner_full_tv_floor": round(float(np.mean(half_e)), 6),
            "public_nearest_snap_corner_full_tv_floor": round(float(np.mean(pub_e)), 6),
            "train_cal_nearest_snap_corner_full_tv_floor": round(float(np.mean(cal_e)), 6),
            "disclosed_wing_midpoint_corner_full_tv_floor": round(
                float(np.mean(wmid_e)), 6
            ),
            "sign_only_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_sign_d)), 6
            ),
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
        certified_floors["sealed_test"][
            "sign_only_weighted_median_opt_corner_full_tv_floor"
        ]
        > 0.095
    )
    assert (
        certified_floors["sealed_test"]["public_nearest_snap_corner_full_tv_floor"]
        > 0.070
    )
    assert (
        certified_floors["sealed_test"][
            "disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor"
        ]
        > 0.020
    )

    sentinel_blocks = [
        f"{rung_id}_dev_val_{cell['arch_id']}_blk00" for cell in r_spec["cells"]
    ]
    n_cal_blk = sum(1 for b in block_summaries if b["split"] == "train_cal")
    n_dev_blk = sum(1 for b in block_summaries if b["split"] == "dev_val")
    n_seal_blk = sum(1 for b in block_summaries if b["split"] == "sealed_test")

    body: dict[str, Any] = {
        "schema_version": "muat_m6_02b_s_c1e_transport_manifest_v1",
        "rule_version": S_C1E_RULE_VERSION,
        "rung_id": rung_id,
        "rung_order": k_ord,
        "nominal_scale": r_spec["nominal_scale"],
        "gpu_tier": r_spec["gpu_tier"],
        "rung_subcap_usd": b_cfg["subcap_usd"],
        "hard_param_ceiling": HARD_OVERNIGHT_PARAM_CEILING,
        "master_seed": master_seed,
        "verified_unique_param_counts": verified_params,
        "sentinel_block_ids": sentinel_blocks,
        "disclosed_diag32_indices": pools["disclosed_diag32_indices"],
        "disclosed_ask_action_indices": pools["disclosed_ask_action_indices"],
        "train_cal_strength_dictionary": cal_strengths,
        "public_fit_and_dev_strength_dictionary": pub_strengths,
        "min_sealed_to_public_fit_and_dev_abs_gap": round(min_gap, 6),
        "schedule_certified_analytical_floors": certified_floors,
        "pool_digests": pools["pool_digests"],
        "training_recipe": {
            "epochs": b_cfg["train_epochs"],
            "lr": b_cfg["train_lr"],
            "warmup_epochs": b_cfg["warmup_epochs"],
            "batch_size": 512,
            "weight_decay": 1e-4,
            "grad_clip_norm": 1.0,
        },
        "counts": {
            "total_slots": len(subjects),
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
            "u_train_rows": int(pools["U_train_seqs"].shape[0]),
            "x_qc_rows": int(pools["X_qc_seqs"].shape[0]),
            "d_eval_dev_rows": int(pools["D_eval_dev_seqs"].shape[0]),
            "escrow_withheld_candidate_rows": int(
                pools["escrow_withheld_candidate_seqs"].shape[0]
            ),
            "verified_empty_pairwise_canonical_family_intersections": pools[
                "verified_empty_pairwise_canonical_family_intersections"
            ],
        },
        "independent_blocks": block_summaries,
        "subjects": subjects,
    }
    body["manifest_sha256"] = sha256_canonical_json(body)
    return body


def expected_s_c1e_subject_binding(
    spec: dict[str, Any],
    pool_digests: dict[str, Any],
    recipe: dict[str, Any],
) -> str:
    """Canonical subject checkpoint binding key (`u * v == 0` -> `world_strength_effective = 0.0`)."""
    eff_lam = (
        0.0
        if (float(spec["u"]) * float(spec["v"]) == 0.0)
        else round(float(spec["world_strength"]), 6)
    )
    return sha256_canonical_json(
        {
            "rule_version": S_C1E_RULE_VERSION,
            "rung_id": str(spec["rung_id"]),
            "arch_id": str(spec["arch_id"]),
            "u": round(float(spec["u"]), 6),
            "v": round(float(spec["v"]), 6),
            "world_strength_effective": eff_lam,
            "sib_id": int(spec["sib_id"]),
            "lineage_seed": int(spec["lineage_seed"]),
            "U_train_sha256": str(pool_digests["U_train_sha256"]),
            "X_qc_sha256": str(pool_digests["X_qc_sha256"]),
            "recipe": recipe,
        }
    )


def train_s_c1e_subject(
    arch_id: str,
    x_train: torch.Tensor,
    p_train: torch.Tensor,
    x_qc: torch.Tensor,
    p_qc: torch.Tensor,
    qc_seqs_np: np.ndarray,
    lineage_seed: int,
    epochs: int = 52,
    batch_size: int = 512,
    lr: float = 3.5e-3,
    warmup_epochs: int = 3,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train an `S1..S6` (`<= 10M` param) subject checkpoint deterministically."""
    assert x_qc.shape[0] > 0
    device = x_train.device
    torch.manual_seed(lineage_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(lineage_seed)

    model = build_s_rung_arch(arch_id).to(device)
    n_params = count_unique_params(model)
    assert n_params <= HARD_OVERNIGHT_PARAM_CEILING
    use_bf16 = (
        device.type == "cuda"
        and n_params >= 900_000
        and torch.cuda.is_bf16_supported()
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = x_train.shape[0]
    g = torch.Generator(device="cpu").manual_seed(lineage_seed + 7919)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        if ep < warmup_epochs:
            cur_lr = lr * float(ep + 1) / float(max(1, warmup_epochs))
        else:
            prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            cur_lr = max(lr * 0.5 * (1.0 + float(np.cos(np.pi * prog))), 1.5e-4)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            pb = p_train[idx]
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    log_p = F.log_softmax(logits.float(), dim=-1)
                    loss = -(pb * log_p).sum(dim=-1).mean()
            else:
                logits = model(xb)
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(pb * log_p).sum(dim=-1).mean()
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            opt.step()

    model.eval()
    comp_qc = c5_derive_completeness(qc_seqs_np)
    pres_mask_t = torch.from_numpy(comp_qc == 1).to(device)
    with torch.no_grad():
        q_logits = model(x_qc).float()
        q_probs = F.softmax(q_logits, dim=-1)
        top1_acc = float(
            (q_probs.argmax(dim=-1) == p_qc.argmax(dim=-1)).float().mean().item()
        )
        pres_top1 = float(
            (q_probs[pres_mask_t].argmax(dim=-1) == p_qc[pres_mask_t].argmax(dim=-1))
            .float()
            .mean()
            .item()
        )
        m_prob = 0.5 * (q_probs + p_qc)
        kl1 = (
            q_probs * (torch.log(q_probs + 1e-9) - torch.log(m_prob + 1e-9))
        ).sum(dim=-1)
        kl2 = (p_qc * (torch.log(p_qc + 1e-9) - torch.log(m_prob + 1e-9))).sum(dim=-1)
        js_div = float((0.5 * (kl1 + kl2)).mean().item())
        prob_mae = float((q_probs - p_qc).abs().mean().item())

    qualified = bool(js_div <= 0.035 and pres_top1 >= 0.90)
    return model, {
        "qc_rows": int(x_qc.shape[0]),
        "qc_top1_agreement": round(top1_acc, 6),
        "qc_present_fact_top1_agreement": round(pres_top1, 6),
        "qc_js_divergence": round(js_div, 6),
        "qc_prob_mae": round(prob_mae, 6),
        "qualified": qualified,
    }


def conceal_and_sort_s_axes_packet(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    oneshot_exact_probs: np.ndarray | None = None,
    sampled_diag32_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Canonically sort the 9 boundary slots by `(u, v)` (`0` block or tier bits!)."""
    perm = np.lexsort((axes_uv[:, 1], axes_uv[:, 0]))
    out: dict[str, Any] = {
        "axes_sigs": np.ascontiguousarray(axes_sigs[perm]),
        "axes_uv": np.ascontiguousarray(axes_uv[perm]),
    }
    if oneshot_exact_probs is not None:
        out["oneshot_exact_probs"] = np.ascontiguousarray(oneshot_exact_probs)
    if sampled_diag32_probs is not None:
        out["sampled_diag32_probs"] = np.ascontiguousarray(sampled_diag32_probs)
    return out


def get_s_c1e_arm_packet_access_class(arm_name: str) -> str:
    """Return the strict physical calibration-packet access class for `arm_name`."""
    if arm_name == "axes_only":
        return "axes_only_9x192"
    if arm_name == "genuinely_sampled_32x16_512_pooled_blend_control":
        return "axes_9x192_plus_sampled_diag32_16draws"
    if arm_name == "unpooled_192_degree2_poly_regime_e":
        return "axes_9x192_plus_full_192_exact"
    if arm_name in (
        "exact_prob_pooled_blend_head_regime_e",
        "literal_c1e_additive_gap_pooled_blend_head_regime_e",
        "exact_prob_pooled_poly2_head_regime_e",
        "exact_prob_pooled_blend_multilayer_factorized_regime_e",
        "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
        "same_packet_poly2_merged_lora_r4",
        "sign_only_weighted_median_opt_control",
        "sign_only_half_0p50_control",
        "public_fit_and_dev_nearest_snap_control",
        "disclosed_wing_midpoint_quantizer_control",
        "ask_subaction_swap_falsifier_control",
        "complement_factual_perm_falsifier_control",
    ):
        return "axes_9x192_plus_exact_diag32"
    if arm_name in (
        "unedited_source_identity_control",
        "paired_64plus32_hybrid_replay_merged_lora_r8",
        "paired_64plus32_source_replay_merged_lora_r8",
        "paired_64plus32_class_only_merged_lora_r8",
        "paired_64plus32_class_only_adamw_full",
    ):
        return "no_interior_calibration_packet"
    raise ValueError(f"Unknown S-ladder arm_name: {arm_name!r}")


def build_s_c1e_narrow_arm_packets(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    oneshot_exact_probs_full: np.ndarray,
    diag32_indices: list[int],
    sampled_diag32_probs: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Construct physically narrow per-access-class calibration packets.

    Guarantees restricted and sampled arms never receive prohibited arrays in memory:
    - `axes_only_9x192`: ONLY `(9, 192, 8)` boundary axes + `(9, 2)` `(u, v)`.
    - `axes_9x192_plus_sampled_diag32_16draws`: axes + `(32, 8)` sampled `diag32`
      (`0` exact interior probabilities in packet!).
    - `axes_9x192_plus_exact_diag32`: axes + `(32, 8)` exact `diag32` slice
      (`0` undisclosed non-`diag32` rows in packet!).
    - `axes_9x192_plus_full_192_exact`: axes + `(192, 8)` exact interior table
      (supplied ONLY to `unpooled_192_degree2_poly_regime_e`).
    """
    assert oneshot_exact_probs_full.shape == (192, C5_NUM_ACTIONS)
    assert sampled_diag32_probs.shape == (len(diag32_indices), C5_NUM_ACTIONS)
    base_ax = conceal_and_sort_s_axes_packet(axes_sigs, axes_uv)
    ax_s = base_ax["axes_sigs"]
    uv_s = base_ax["axes_uv"]
    diag32_exact = np.ascontiguousarray(oneshot_exact_probs_full[diag32_indices])
    samp_d32 = np.ascontiguousarray(sampled_diag32_probs)
    full_192 = np.ascontiguousarray(oneshot_exact_probs_full)
    return {
        "axes_only_9x192": {
            "packet_access_class": "axes_only_9x192",
            "axes_sigs": ax_s,
            "axes_uv": uv_s,
        },
        "axes_9x192_plus_sampled_diag32_16draws": {
            "packet_access_class": "axes_9x192_plus_sampled_diag32_16draws",
            "axes_sigs": ax_s,
            "axes_uv": uv_s,
            "sampled_diag32_probs": samp_d32,
        },
        "axes_9x192_plus_exact_diag32": {
            "packet_access_class": "axes_9x192_plus_exact_diag32",
            "axes_sigs": ax_s,
            "axes_uv": uv_s,
            "diag32_exact_probs": diag32_exact,
        },
        "axes_9x192_plus_full_192_exact": {
            "packet_access_class": "axes_9x192_plus_full_192_exact",
            "axes_sigs": ax_s,
            "axes_uv": uv_s,
            "oneshot_exact_probs": full_192,
        },
    }


def infer_grouped_ask_lambda_from_diag32(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    diag32_obs_probs: np.ndarray,
    diag32_indices: list[int],
) -> tuple[float, float, float, np.ndarray]:
    """Infer continuous coupling `lambda_hat` from grouped Ask mass `p_0 + p_1` on `diag32`."""
    mu_05 = compute_c1r_axes_05_center(axes_sigs, axes_uv)
    ask_mu = float(np.mean(mu_05[diag32_indices, 0] + mu_05[diag32_indices, 1]))
    ask_obs = float(np.mean(diag32_obs_probs[:, 0] + diag32_obs_probs[:, 1]))
    lam_hat = float(np.clip(16.0 * (ask_obs - ask_mu), -1.60, 1.60))
    return lam_hat, ask_obs, ask_mu, mu_05


def infer_gap_pooled_grouped_ask_05(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    diag32_obs_probs: np.ndarray,
    diag32_indices: list[int],
    locator_mode: str = "adapted_multiplicative_log_gap",
) -> tuple[np.ndarray, list[int], float]:
    """Pool grouped Ask mass `p_0 + p_1` on gap-inferred active group, preserving sub-conditionals!

    Supports both:
    - `adapted_multiplicative_log_gap` (default S-ladder primary): largest
      `Delta log(d_{(k)} + 1e-4)` for `d_{(k)} >= median(d_diag32)`, resolving
      3-cluster boundary spectra (`{0.000, 0.051, 0.245}`).
    - `literal_c1e_additive_gap`: literal unmodified `C1-E` largest additive gap
      `argmax(diff(d_sorted))`, retained on identical packets to separate whole
      frozen-method transfer from adapted-locator + frozen-editor transfer.
    Never hard-codes `48` in either mode!
    """
    assert diag32_obs_probs.shape == (len(diag32_indices), C5_NUM_ACTIONS)
    mu_05 = compute_c1r_axes_05_center(axes_sigs, axes_uv).astype(np.float64)

    axes_ask = (axes_sigs[:, :, 0] + axes_sigs[:, :, 1]).astype(np.float64)
    med_diag = np.median(axes_ask[:, diag32_indices], axis=1, keepdims=True)
    d_j = np.mean((axes_ask - med_diag) ** 2, axis=0)
    d_sorted = np.sort(d_j)
    if locator_mode == "literal_c1e_additive_gap":
        gaps = np.diff(d_sorted)
        max_gap_idx = int(np.argmax(gaps))
    elif locator_mode == "adapted_multiplicative_log_gap":
        eps_gap = 1e-4
        log_gaps = np.diff(np.log(d_sorted + eps_gap))
        med_in = float(np.median(d_j[diag32_indices]))
        valid_k = np.flatnonzero(d_sorted[:-1] >= med_in - 1e-15)
        max_gap_idx = int(valid_k[int(np.argmax(log_gaps[valid_k]))])
    else:
        raise ValueError(f"Unknown locator_mode: {locator_mode}")
    tau = float(d_sorted[max_gap_idx])
    group_idx = [int(i) for i in np.flatnonzero(d_j <= tau + 1e-15).tolist()]

    a_obs = float(
        np.clip(
            np.mean(
                diag32_obs_probs[:, 0].astype(np.float64)
                + diag32_obs_probs[:, 1].astype(np.float64)
            ),
            1e-4,
            1.0 - 1e-4,
        )
    )
    pooled = mu_05.copy()
    for j in group_idx:
        old_ask = float(np.clip(pooled[j, 0] + pooled[j, 1], 1e-8, 1.0 - 1e-8))
        old_comp = float(np.clip(1.0 - old_ask, 1e-8, 1.0))
        pooled[j, 0:2] = pooled[j, 0:2] * (a_obs / old_ask)
        pooled[j, 2:] = pooled[j, 2:] * ((1.0 - a_obs) / old_comp)
    pooled = np.clip(pooled, 1e-5, 1.0)
    pooled = pooled / pooled.sum(axis=1, keepdims=True)
    return pooled.astype(np.float32), group_idx, a_obs


def build_snapped_grouped_ask_05_packet(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    diag32_obs_probs: np.ndarray,
    diag32_indices: list[int],
    lam_snapped: float,
) -> tuple[np.ndarray, list[int], float]:
    """Construct grouped-Ask pooled `(0.5, 0.5)` packet after snapping `lambda_hat -> lam_snapped`."""
    _, _, ask_mu, _ = infer_grouped_ask_lambda_from_diag32(
        axes_sigs, axes_uv, diag32_obs_probs, diag32_indices
    )
    ask_snap = float(np.clip(ask_mu + float(lam_snapped) / 16.0, 1e-4, 1.0 - 1e-4))
    synth_diag = np.zeros((len(diag32_indices), C5_NUM_ACTIONS), dtype=np.float64)
    synth_diag[:, 0] = 0.70 * ask_snap
    synth_diag[:, 1] = 0.30 * ask_snap
    synth_diag[:, 2:] = (1.0 - ask_snap) / 6.0
    return infer_gap_pooled_grouped_ask_05(
        axes_sigs,
        axes_uv,
        synth_diag.astype(np.float32),
        diag32_indices,
    )


def verify_s_standalone_native_save_reload(
    model: nn.Module,
    arch_id: str,
    x_check: torch.Tensor,
) -> tuple[nn.Module, float]:
    """Serialize `state_dict` via `io.BytesIO` into a fresh `build_s_rung_arch` (`0` hooks!)."""
    device = x_check.device
    model.eval()
    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict()}, buf)
    buf.seek(0)
    reloaded = build_s_rung_arch(arch_id).to(device)
    blob = torch.load(buf, map_location=device, weights_only=True)
    reloaded.load_state_dict(blob["state_dict"], strict=True)
    reloaded.eval()
    with torch.no_grad():
        max_diff = float(
            torch.max(
                torch.abs(model(x_check).float() - reloaded(x_check).float())
            ).item()
        )
    assert max_diff <= 1e-5, f"Save/reload mismatch {max_diff} on {arch_id}!"
    return reloaded, max_diff


def functional_forward_flat_params_s_arch(
    template_model: nn.Module,
    flat_theta: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Differentiable forward pass using `flat_theta` for `CSuiteTransformer` & `CSuiteGRU`."""
    param_dict: dict[str, torch.Tensor] = {}
    offset = 0
    for name, p in template_model.named_parameters():
        numel = p.numel()
        param_dict[name] = flat_theta[offset : offset + numel].reshape(p.shape)
        offset += numel
    for bname, buf in template_model.named_buffers():
        param_dict[bname] = buf
    return _functional_forward_param_dict_s_arch(template_model, param_dict, x)


def _functional_forward_param_dict_s_arch(
    template_model: nn.Module,
    param_dict: dict[str, torch.Tensor],
    x: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch differentiable forward pass from `param_dict` (`0` cuDNN buffer detachment)."""
    if isinstance(template_model, CSuiteGRU):
        emb_w = param_dict["emb.weight"]
        h_in = F.embedding(x, emb_w)
        h_dim = template_model.gru.hidden_size
        h_t = h_in[:, 0, :h_dim] * 0.0
        for l_idx in range(template_model.gru.num_layers):
            w_ih = param_dict[f"gru.weight_ih_l{l_idx}"]
            b_ih = param_dict[f"gru.bias_ih_l{l_idx}"]
            w_hh = param_dict[f"gru.weight_hh_l{l_idx}"]
            b_hh = param_dict[f"gru.bias_hh_l{l_idx}"]
            h_t = torch.zeros(
                (x.shape[0], h_dim), device=x.device, dtype=emb_w.dtype
            )
            outs: list[torch.Tensor] = []
            for t_step in range(x.shape[1]):
                gi = F.linear(h_in[:, t_step, :], w_ih, b_ih)
                gh = F.linear(h_t, w_hh, b_hh)
                i_r, i_z, i_n = gi.chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r_g = torch.sigmoid(i_r + h_r)
                z_g = torch.sigmoid(i_z + h_z)
                n_g = torch.tanh(i_n + r_g * h_n)
                h_t = (1.0 - z_g) * n_g + z_g * h_t
                outs.append(h_t)
            h_in = torch.stack(outs, dim=1)
        h_ln = F.layer_norm(
            h_t,
            (h_dim,),
            param_dict["ln.weight"],
            param_dict["ln.bias"],
            template_model.ln.eps,
        )
        return F.linear(h_ln, param_dict["head.weight"], param_dict["head.bias"])

    return torch.func.functional_call(template_model, param_dict, (x,))


def apply_s_gauge_equivariant_native_head_edit(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    ridge: float = 0.35,
) -> nn.Module:
    """Gauge-equivariant native readout delta for any `S1..S6` architecture (`0` hooks!)."""
    device = x_penc.device
    work = copy.deepcopy(src_model).to(device)
    work.eval()
    with torch.no_grad():
        h_pen = work.forward_penultimate(x_penc).float()  # type: ignore[operator]
        src_probs = F.softmax(work.head(h_pen).float(), dim=-1)  # type: ignore[operator]
        p_tgt_t = torch.clamp(
            torch.from_numpy(pred_target_penc_probs).float().to(device), 1e-5, 1.0
        )
        p_tgt_t = p_tgt_t / p_tgt_t.sum(dim=-1, keepdims=True)
        max_dp = float(torch.max(torch.abs(p_tgt_t - src_probs)).item())
        if max_dp > 1e-7:
            log_ratio = torch.log(p_tgt_t.double()) - torch.log(
                torch.clamp(src_probs.double(), 1e-5, 1.0)
            )
            delta_logits = log_ratio - log_ratio.mean(dim=-1, keepdims=True)
            ones = torch.ones((h_pen.shape[0], 1), device=device, dtype=torch.float64)
            h_aug = torch.cat([h_pen.double(), ones], dim=-1)
            ata = h_aug.T @ h_aug + ridge * torch.eye(
                h_aug.shape[1], device=device, dtype=torch.float64
            )
            delta_wb = torch.linalg.solve(ata, h_aug.T @ delta_logits).to(
                work.head.weight.dtype  # type: ignore[union-attr]
            )
            work.head.weight.add_(delta_wb[:-1].T)  # type: ignore[union-attr]
            work.head.bias.add_(delta_wb[-1])  # type: ignore[union-attr]

    reloaded, _ = verify_s_standalone_native_save_reload(work, arch_id, x_penc[:16])
    return reloaded


def apply_s_multilayer_factorized_edit(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    rank: int = 8,
    eta_lr: float = 0.05,
    eta_skip: float = 0.03,
    ridge_head: float = 0.35,
) -> nn.Module:
    """2-stage orthogonal-gauge-equivariant local-frame internal (`alpha W + SVD_r(-G^T A)`) + head.

    Supports both `CSuiteTransformer` (last block `ff2.weight`) and `CSuiteGRU`
    (top recurrent layer new-gate `weight_ih_l{L-1}[2H:3H, :]`), preserving exact
    zero-edit checkpoint identity (`max_dp <= 1e-7 -> 0.0` parameter change) and
    hidden-permutation gauge equivariance (`Wave-3 Theorem 22`).
    """
    device = x_penc.device
    p_tgt_f32 = torch.clamp(
        torch.from_numpy(pred_target_penc_probs).float().to(device), 1e-5, 1.0
    )
    p_tgt_f32 = p_tgt_f32 / p_tgt_f32.sum(dim=-1, keepdims=True)
    with torch.no_grad():
        src_probs0 = F.softmax(src_model(x_penc).float(), dim=-1)
        max_dp = float(torch.max(torch.abs(p_tgt_f32 - src_probs0)).item())
    if max_dp <= 1e-7:
        reloaded0, _ = verify_s_standalone_native_save_reload(
            copy.deepcopy(src_model).to(device), arch_id, x_penc[:16]
        )
        return reloaded0

    work = copy.deepcopy(src_model).to(device=device, dtype=torch.float64)
    work.eval()
    p_tgt_t = p_tgt_f32.double()

    if isinstance(work, CSuiteTransformer):
        target_param = work.blocks[-1].ff2.weight
        row_slice = slice(None)
    elif isinstance(work, CSuiteGRU):
        top_l = work.gru.num_layers - 1
        target_param = getattr(work.gru, f"weight_ih_l{top_l}")
        h_dim = work.gru.hidden_size
        row_slice = slice(2 * h_dim, 3 * h_dim)
    else:
        raise TypeError(f"Unsupported S-ladder arch {arch_id}")

    work.zero_grad(set_to_none=True)
    with torch.enable_grad():
        live_params = dict(work.named_parameters())
        for bname, buf in work.named_buffers():
            live_params[bname] = buf
        logits = _functional_forward_param_dict_s_arch(work, live_params, x_penc)
        loss = -(p_tgt_t * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        loss.backward()
    assert target_param.grad is not None

    with torch.no_grad():
        m_mat = (-target_param.grad[row_slice]).detach()
        w_cur = target_param.data[row_slice]
        u_s, s_s, vh_s = torch.linalg.svd(m_mat, full_matrices=False)
        r_use = min(rank, int(s_s.shape[0]))
        lr_mat = (u_s[:, :r_use] * s_s[:r_use]) @ vh_s[:r_use, :]
        m_norm = torch.linalg.norm(m_mat)
        lr_norm = torch.linalg.norm(lr_mat)
        step_mag = eta_lr * torch.clamp(m_norm, max=0.5)
        alpha_l = eta_skip * (
            torch.sum(m_mat * w_cur) / (torch.sum(w_cur * w_cur) + 1e-8)
        )
        delta_w = alpha_l * w_cur + step_mag * lr_mat / (lr_norm + 1e-8)
        target_param.data[row_slice].add_(delta_w)
        work.zero_grad(set_to_none=True)
        if isinstance(work, CSuiteGRU):
            work.gru.flatten_parameters()

        h_pen_new = work.forward_penultimate(x_penc)  # type: ignore[operator]
        src_probs_new = F.softmax(work.head(h_pen_new), dim=-1)  # type: ignore[operator]
        max_dp_new = float(torch.max(torch.abs(p_tgt_t - src_probs_new)).item())
        if max_dp_new > 1e-7:
            log_ratio = torch.log(p_tgt_t) - torch.log(
                torch.clamp(src_probs_new, 1e-5, 1.0)
            )
            delta_logits = log_ratio - log_ratio.mean(dim=-1, keepdims=True)
            ones = torch.ones(
                (h_pen_new.shape[0], 1), device=device, dtype=torch.float64
            )
            h_aug = torch.cat([h_pen_new, ones], dim=-1)
            ata = h_aug.T @ h_aug + ridge_head * torch.eye(
                h_aug.shape[1], device=device, dtype=torch.float64
            )
            delta_wb = torch.linalg.solve(ata, h_aug.T @ delta_logits)
            work.head.weight.add_(delta_wb[:-1].T)  # type: ignore[union-attr]
            work.head.bias.add_(delta_wb[-1])  # type: ignore[union-attr]

    work_f32 = work.float()
    if isinstance(work_f32, CSuiteGRU):
        work_f32.gru.flatten_parameters()
    reloaded, _ = verify_s_standalone_native_save_reload(work_f32, arch_id, x_penc[:16])
    return reloaded


def run_s_merged_lora_or_adamw_edit(
    source_model: nn.Module,
    arch_id: str,
    x_adapt: torch.Tensor,
    p_target_adapt: torch.Tensor,
    x_val: torch.Tensor | None = None,
    p_target_val: torch.Tensor | None = None,
    mode: str = "merged_lora",
    lora_rank: int = 4,
    steps: int = 35,
    lr: float = 3e-3,
    seed: int = 202705,
) -> tuple[nn.Module, dict[str, Any]]:
    """Merged-LoRA or full-weight AdamW supporting BOTH `CSuiteTransformer` & `CSuiteGRU`.

    For `merged_lora`, attaches rank-`r` `(A, B)` adapters to every 2D non-embedding
    weight matrix with `min(shape) >= 8` (including `gru.weight_ih_l*`, `gru.weight_hh_l*`,
    Transformer `qkv/proj/ff1/ff2`, and `head.weight`), refreshes `GRU._flat_weights`
    on every forward step, selects the best validation checkpoint when `x_val` is
    supplied, merges `B @ A` in-place into standalone native weights (`0` runtime
    adapters!), and reloads into a fresh native `build_s_rung_arch(arch_id)` instance.
    """
    device = x_adapt.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    work = copy.deepcopy(source_model).to(device)
    work.train()

    if mode == "adamw_full":
        opt = torch.optim.AdamW(work.parameters(), lr=lr * 0.5, weight_decay=1e-4)
        best_val = 1e9
        best_state = {k: v.detach().clone() for k, v in work.state_dict().items()}
        final_loss = 0.0
        for _ in range(steps):
            logits = work(x_adapt).float()
            loss = -(p_target_adapt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().item())
            if x_val is not None and p_target_val is not None:
                with torch.no_grad():
                    lv = float(
                        -(p_target_val * F.log_softmax(work(x_val).float(), dim=-1))
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )
                if lv < best_val:
                    best_val = lv
                    best_state = {
                        k: v.detach().clone() for k, v in work.state_dict().items()
                    }
        if x_val is not None and p_target_val is not None:
            work.load_state_dict(best_state, strict=True)
        adapted_matrices = sum(1 for p in work.parameters() if p.ndim == 2)
    elif mode == "merged_lora":
        for p in work.parameters():
            p.requires_grad_(False)

        lora_specs: list[tuple[nn.Module, str, torch.Tensor, nn.Parameter, nn.Parameter]] = []
        for mod_name, mod in work.named_modules():
            if isinstance(mod, nn.Embedding):
                continue
            for attr_name, param in list(mod.named_parameters(recurse=False)):
                full_name = f"{mod_name}.{attr_name}" if mod_name else attr_name
                if (
                    param.ndim == 2
                    and min(param.shape) >= 8
                    and "emb" not in full_name
                ):
                    out_f, in_f = param.shape
                    w0 = param.detach().clone()
                    a_init = torch.randn(
                        (lora_rank, in_f), generator=g, dtype=torch.float32
                    ) * (1.0 / float(np.sqrt(in_f)))
                    a_p = nn.Parameter(a_init.to(device))
                    b_p = nn.Parameter(torch.zeros((out_f, lora_rank), device=device))
                    delattr(mod, attr_name)
                    lora_specs.append((mod, attr_name, w0, a_p, b_p))

        assert len(lora_specs) >= 2, f"Expected >=2 LoRA matrices on {arch_id}"
        opt = torch.optim.AdamW(
            [p for (_, _, _, a_p, b_p) in lora_specs for p in (a_p, b_p)],
            lr=lr,
            weight_decay=1e-4,
        )
        best_val = 1e9
        best_deltas: list[torch.Tensor] | None = None
        final_loss = 0.0

        def bind_effective_weights() -> None:
            gru_mods: set[nn.GRU] = set()
            for mod, attr_n, w0, a_p, b_p in lora_specs:
                w_eff = (w0 + (b_p @ a_p)).contiguous()
                setattr(mod, attr_n, w_eff)
                if isinstance(mod, nn.GRU):
                    gru_mods.add(mod)
            for gm in gru_mods:
                gm._flat_weights = [  # type: ignore[attr-defined]
                    getattr(gm, wn) if hasattr(gm, wn) else None
                    for wn in gm._flat_weights_names  # type: ignore[attr-defined]
                ]

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            bind_effective_weights()
            logits = work(x_adapt).float()
            loss = -(p_target_adapt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().item())

            if x_val is not None and p_target_val is not None:
                with torch.no_grad():
                    bind_effective_weights()
                    lv = float(
                        -(p_target_val * F.log_softmax(work(x_val).float(), dim=-1))
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )
                    if lv < best_val:
                        best_val = lv
                        best_deltas = [
                            (b_p @ a_p).detach().clone()
                            for (_, _, _, a_p, b_p) in lora_specs
                        ]

        with torch.no_grad():
            if best_deltas is None:
                best_deltas = [
                    (b_p @ a_p).detach().clone()
                    for (_, _, _, a_p, b_p) in lora_specs
                ]
            gru_mods_restore: set[nn.GRU] = set()
            for (mod, attr_n, w0, _, _), d_w in zip(lora_specs, best_deltas, strict=True):
                if hasattr(mod, attr_n):
                    delattr(mod, attr_n)
                setattr(mod, attr_n, nn.Parameter((w0 + d_w).contiguous()))
                if isinstance(mod, nn.GRU):
                    gru_mods_restore.add(mod)
            for gm in gru_mods_restore:
                gm._flat_weights = [  # type: ignore[attr-defined]
                    getattr(gm, wn) if hasattr(gm, wn) else None
                    for wn in gm._flat_weights_names  # type: ignore[attr-defined]
                ]
                gm.flatten_parameters()
        adapted_matrices = len(lora_specs)
    else:
        raise ValueError(f"Unknown direct edit mode: {mode}")

    work.eval()
    reloaded, max_diff = verify_s_standalone_native_save_reload(
        work, arch_id, x_adapt[:16]
    )
    return reloaded, {
        "final_loss": round(final_loss, 6),
        "adapted_2d_matrices": adapted_matrices,
        "reload_max_logit_diff": max_diff,
    }


S_C1E_REGISTERED_ARMS: tuple[str, ...] = (
    "exact_prob_pooled_blend_head_regime_e",
    "literal_c1e_additive_gap_pooled_blend_head_regime_e",
    "exact_prob_pooled_poly2_head_regime_e",
    "exact_prob_pooled_blend_multilayer_factorized_regime_e",
    "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
    "same_packet_poly2_merged_lora_r4",
    "genuinely_sampled_32x16_512_pooled_blend_control",
    "sign_only_weighted_median_opt_control",
    "sign_only_half_0p50_control",
    "public_fit_and_dev_nearest_snap_control",
    "disclosed_wing_midpoint_quantizer_control",
    "unpooled_192_degree2_poly_regime_e",
    "axes_only",
    "ask_subaction_swap_falsifier_control",
    "complement_factual_perm_falsifier_control",
    "unedited_source_identity_control",
    "paired_64plus32_hybrid_replay_merged_lora_r8",
    "paired_64plus32_source_replay_merged_lora_r8",
    "paired_64plus32_class_only_merged_lora_r8",
    "paired_64plus32_class_only_adamw_full",
)


def swap_ask_subactions_zero_group_err(probs: np.ndarray) -> np.ndarray:
    """Swap `(p_0, p_1) -> (p_1, p_0)`: preserves `p_Ask` identically (`0.0` scalar err)!"""
    out = np.asarray(probs, dtype=np.float32).copy()
    out[:, [0, 1]] = out[:, [1, 0]]
    return out


def permute_complement_factual_zero_group_err(probs: np.ndarray) -> np.ndarray:
    """Permute factual actions `(p_2, p_3, p_4) -> (p_3, p_4, p_2)`: preserves `p_Ask`!"""
    out = np.asarray(probs, dtype=np.float32).copy()
    out[:, [2, 3, 4]] = out[:, [3, 4, 2]]
    return out


def _assert_narrow_packet_schema(
    arm_name: str,
    arm_packet: dict[str, Any],
    n_diag32: int,
) -> str:
    """Reject any over-privileged or un-narrowed packet before surface estimation."""
    exp_cls = get_s_c1e_arm_packet_access_class(arm_name)
    act_cls = arm_packet.get("packet_access_class")
    if act_cls != exp_cls:
        raise ValueError(
            f"Arm {arm_name!r} requires physical packet_access_class={exp_cls!r}, got {act_cls!r}"
        )
    keys = set(arm_packet.keys())
    if exp_cls == "axes_only_9x192":
        req = {"packet_access_class", "axes_sigs", "axes_uv"}
        if keys != req:
            raise ValueError(f"axes_only packet contains forbidden keys: {sorted(keys - req)}")
    elif exp_cls == "axes_9x192_plus_sampled_diag32_16draws":
        req = {"packet_access_class", "axes_sigs", "axes_uv", "sampled_diag32_probs"}
        if keys != req:
            raise ValueError(f"sampled512 packet contains forbidden keys: {sorted(keys - req)}")
        if arm_packet["sampled_diag32_probs"].shape != (n_diag32, C5_NUM_ACTIONS):
            raise ValueError("Invalid sampled_diag32_probs shape!")
    elif exp_cls == "axes_9x192_plus_exact_diag32":
        req = {"packet_access_class", "axes_sigs", "axes_uv", "diag32_exact_probs"}
        if keys != req:
            raise ValueError(f"diag32-exact packet contains forbidden keys: {sorted(keys - req)}")
        if arm_packet["diag32_exact_probs"].shape != (n_diag32, C5_NUM_ACTIONS):
            raise ValueError("Invalid diag32_exact_probs shape!")
    elif exp_cls == "axes_9x192_plus_full_192_exact":
        req = {"packet_access_class", "axes_sigs", "axes_uv", "oneshot_exact_probs"}
        if keys != req:
            raise ValueError(f"full-192 packet contains unexpected keys: {sorted(keys ^ req)}")
        if arm_packet["oneshot_exact_probs"].shape != (192, C5_NUM_ACTIONS):
            raise ValueError("Invalid oneshot_exact_probs shape!")
    else:
        raise ValueError(f"Arm {arm_name!r} does not consume an interior calibration packet!")
    return exp_cls


def predict_s_c1e_arm_penc_probs(
    arm_name: str,
    src_penc_probs: np.ndarray,
    u_src_hat: float,
    v_src_hat: float,
    u_tgt: float,
    v_tgt: float,
    concealed_packet: dict[str, Any],
    diag32_indices: list[int],
    weighted_median_opt_c: float,
    public_snap_dictionary: list[float],
    disclosed_wing_midpoints: list[float] | None = None,
) -> tuple[np.ndarray, int, float]:
    """Predict `(192, 8)` target `P_enc` probs from a physically narrow `concealed_packet`."""
    exp_cls = _assert_narrow_packet_schema(
        arm_name, concealed_packet, len(diag32_indices)
    )
    axes_sigs = concealed_packet["axes_sigs"]
    axes_uv = concealed_packet["axes_uv"]
    wing_mids = disclosed_wing_midpoints or [-1.42, -0.26, 0.26, 1.42]

    if exp_cls == "axes_only_9x192":
        return (
            predict_c1_surface_from_opaque_packet(
                "axes_only",
                src_penc_probs,
                u_src_hat,
                v_src_hat,
                u_tgt,
                v_tgt,
                {"axes_sigs": axes_sigs, "axes_uv": axes_uv},
            ),
            0,
            0.0,
        )

    if exp_cls == "axes_9x192_plus_sampled_diag32_16draws":
        samp_diag32 = concealed_packet["sampled_diag32_probs"]
        lam_samp, _, _, _ = infer_grouped_ask_lambda_from_diag32(
            axes_sigs, axes_uv, samp_diag32, diag32_indices
        )
        pooled_s, grp_s, _ = infer_gap_pooled_grouped_ask_05(
            axes_sigs, axes_uv, samp_diag32, diag32_indices
        )
        pkt_s = {
            "axes_sigs": axes_sigs,
            "axes_uv": axes_uv,
            "oneshot_exact_probs": pooled_s,
        }
        return (
            predict_c1_surface_from_opaque_packet(
                "joint_1shot_exact_logits",
                src_penc_probs,
                u_src_hat,
                v_src_hat,
                u_tgt,
                v_tgt,
                pkt_s,
            ),
            len(grp_s),
            lam_samp,
        )

    if exp_cls == "axes_9x192_plus_full_192_exact":
        full_192 = concealed_packet["oneshot_exact_probs"]
        lam_full, _, _, _ = infer_grouped_ask_lambda_from_diag32(
            axes_sigs, axes_uv, full_192[diag32_indices], diag32_indices
        )
        return (
            predict_c1_surface_from_opaque_packet(
                "degree2_tensor_poly_1shot",
                src_penc_probs,
                u_src_hat,
                v_src_hat,
                u_tgt,
                v_tgt,
                {
                    "axes_sigs": axes_sigs,
                    "axes_uv": axes_uv,
                    "oneshot_exact_probs": full_192,
                },
            ),
            192,
            lam_full,
        )

    # Remaining arms all consume strictly `axes_9x192_plus_exact_diag32` (`(32, 8)` slice only!)
    diag32_exact = concealed_packet["diag32_exact_probs"]
    lam_hat_raw, _, _, _ = infer_grouped_ask_lambda_from_diag32(
        axes_sigs, axes_uv, diag32_exact, diag32_indices
    )

    if arm_name in (
        "exact_prob_pooled_blend_head_regime_e",
        "literal_c1e_additive_gap_pooled_blend_head_regime_e",
        "exact_prob_pooled_blend_multilayer_factorized_regime_e",
        "ask_subaction_swap_falsifier_control",
        "complement_factual_perm_falsifier_control",
    ):
        loc_mode = (
            "literal_c1e_additive_gap"
            if arm_name == "literal_c1e_additive_gap_pooled_blend_head_regime_e"
            else "adapted_multiplicative_log_gap"
        )
        pooled_05, grp, _ = infer_gap_pooled_grouped_ask_05(
            axes_sigs,
            axes_uv,
            diag32_exact,
            diag32_indices,
            locator_mode=loc_mode,
        )
        pkt = {
            "axes_sigs": axes_sigs,
            "axes_uv": axes_uv,
            "oneshot_exact_probs": pooled_05,
        }
        surf = predict_c1_surface_from_opaque_packet(
            "joint_1shot_exact_logits",
            src_penc_probs,
            u_src_hat,
            v_src_hat,
            u_tgt,
            v_tgt,
            pkt,
        )
        if arm_name == "ask_subaction_swap_falsifier_control":
            surf = swap_ask_subactions_zero_group_err(surf)
        elif arm_name == "complement_factual_perm_falsifier_control":
            surf = permute_complement_factual_zero_group_err(surf)
        return surf, len(grp), lam_hat_raw

    if arm_name in (
        "exact_prob_pooled_poly2_head_regime_e",
        "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
        "same_packet_poly2_merged_lora_r4",
    ):
        pooled_05, grp, _ = infer_gap_pooled_grouped_ask_05(
            axes_sigs, axes_uv, diag32_exact, diag32_indices
        )
        pkt = {
            "axes_sigs": axes_sigs,
            "axes_uv": axes_uv,
            "oneshot_exact_probs": pooled_05,
        }
        return (
            predict_c1_surface_from_opaque_packet(
                "degree2_tensor_poly_1shot",
                src_penc_probs,
                u_src_hat,
                v_src_hat,
                u_tgt,
                v_tgt,
                pkt,
            ),
            len(grp),
            lam_hat_raw,
        )

    if arm_name in (
        "sign_only_weighted_median_opt_control",
        "sign_only_half_0p50_control",
        "public_fit_and_dev_nearest_snap_control",
        "disclosed_wing_midpoint_quantizer_control",
    ):
        sgn = 1.0 if lam_hat_raw >= 0.0 else -1.0
        if arm_name == "sign_only_weighted_median_opt_control":
            lam_use = float(weighted_median_opt_c) * sgn
        elif arm_name == "sign_only_half_0p50_control":
            lam_use = 0.50 * sgn
        elif arm_name == "public_fit_and_dev_nearest_snap_control":
            lam_use = float(
                min(public_snap_dictionary, key=lambda a: abs(lam_hat_raw - a))
            )
        else:
            lam_use = float(min(wing_mids, key=lambda a: abs(lam_hat_raw - a)))
        pooled_snap, grp, _ = build_snapped_grouped_ask_05_packet(
            axes_sigs, axes_uv, diag32_exact, diag32_indices, lam_use
        )
        pkt_sn = {
            "axes_sigs": axes_sigs,
            "axes_uv": axes_uv,
            "oneshot_exact_probs": pooled_snap,
        }
        return (
            predict_c1_surface_from_opaque_packet(
                "joint_1shot_exact_logits",
                src_penc_probs,
                u_src_hat,
                v_src_hat,
                u_tgt,
                v_tgt,
                pkt_sn,
            ),
            len(grp),
            lam_use,
        )

    raise ValueError(f"Unhandled arm_name in predict_s_c1e_arm_penc_probs: {arm_name!r}")


def select_s_c1e_promoted_arm(
    gates_by_arm: dict[str, dict[str, Any]],
    tost_verdicts: dict[str, dict[str, Any]],
    intra_wing_contrast_by_arm: dict[str, dict[str, Any]],
    next_rung_id: str | None,
) -> dict[str, Any]:
    """Deterministically pick ONE tested complete `{blend,poly2} x {head,multilayer}` arm."""
    prim = "exact_prob_pooled_blend_head_regime_e"
    poly_h = "exact_prob_pooled_poly2_head_regime_e"
    blend_ml = "exact_prob_pooled_blend_multilayer_factorized_regime_e"
    poly_ml = "exact_prob_pooled_poly2_multilayer_factorized_regime_e"

    if not bool(gates_by_arm[prim]["all_9_conditions_pass"]):
        return {
            "promoted_complete_arm": "NONE_NEXT_RUNG_NOT_EARNED",
            "earned_resolution_scope": "NONE_NEXT_RUNG_NOT_EARNED",
            "fine_within_wing_native_contrast_passed": False,
            "next_rung_earned": False,
            "unlocked_next_rung": None,
        }

    p_poly_h = bool(gates_by_arm[poly_h]["all_9_conditions_pass"])
    p_blend_ml = bool(gates_by_arm[blend_ml]["all_9_conditions_pass"])
    p_poly_ml = bool(gates_by_arm[poly_ml]["all_9_conditions_pass"])

    v_prim_vs_poly_h = tost_verdicts[
        "primary_vs_same_packet_poly2_head_simplicity_d0p010"
    ]["verdict"]
    v_poly_ml_vs_poly_h = tost_verdicts[
        "poly2_multilayer_vs_poly2_head_simplicity_d0p010"
    ]["verdict"]
    v_poly_ml_vs_blend_ml = tost_verdicts[
        "poly2_multilayer_vs_blend_multilayer_simplicity_d0p010"
    ]["verdict"]
    v_blend_ml_vs_prim = tost_verdicts[
        "multilayer_factorized_vs_primary_simplicity_d0p010"
    ]["verdict"]

    poly_surface_ties_or_wins = p_poly_h and v_prim_vs_poly_h in ("TIE", "INFERIOR")
    if poly_surface_ties_or_wins:
        if (
            p_poly_ml
            and v_poly_ml_vs_poly_h == "SUPERIOR"
            and (not p_blend_ml or v_poly_ml_vs_blend_ml in ("TIE", "SUPERIOR"))
        ):
            chosen = poly_ml
        else:
            chosen = poly_h
    elif (
        p_poly_ml
        and v_poly_ml_vs_blend_ml in ("TIE", "SUPERIOR")
        and p_blend_ml
        and v_blend_ml_vs_prim == "SUPERIOR"
    ):
        chosen = poly_ml
    elif p_blend_ml and v_blend_ml_vs_prim == "SUPERIOR":
        chosen = blend_ml
    else:
        chosen = prim

    iw = intra_wing_contrast_by_arm[chosen]
    fine_ok = bool(
        iw["paired_gain_over_wing_midpoint_lcb_95_one_sided"] > 0.0
        and iw["intra_wing_slope_lcb_95"] > 0.35
        and iw["intra_wing_slope_ucb_95"] <= 1.65
    )
    scope = (
        "FINE_WITHIN_WING_AND_CROSS_WING_EARNED"
        if fine_ok
        else "COARSE_BETWEEN_WING_ONLY_WITHIN_WING_INCONCLUSIVE"
    )
    return {
        "promoted_complete_arm": chosen,
        "earned_resolution_scope": scope,
        "fine_within_wing_native_contrast_passed": fine_ok,
        "next_rung_earned": True,
        "unlocked_next_rung": next_rung_id,
    }


def _full_tv(p: np.ndarray, q: np.ndarray) -> float:
    """Mean per-prompt 8-action Total Variation `0.5 * sum_c |p_c - q_c| in [0, 1]`."""
    assert p.shape[0] > 0 and p.shape == q.shape, (
        f"Invalid/empty slice in _full_tv: {p.shape} vs {q.shape}"
    )
    return float(0.5 * np.sum(np.abs(p - q), axis=1).mean())


def _within_group_cond_tv(
    q: np.ndarray,
    p: np.ndarray,
) -> tuple[float, float]:
    """Within-Ask `{0,1}` and within-complement `{2..7}` conditional TV drift."""
    q_ask = np.clip(q[:, 0:1] + q[:, 1:2], 1e-8, 1.0)
    p_ask = np.clip(p[:, 0:1] + p[:, 1:2], 1e-8, 1.0)
    tv_ask = float(0.5 * np.sum(np.abs(q[:, 0:2] / q_ask - p[:, 0:2] / p_ask), axis=1).mean())

    q_comp = np.clip(1.0 - (q[:, 0:1] + q[:, 1:2]), 1e-8, 1.0)
    p_comp = np.clip(1.0 - (p[:, 0:1] + p[:, 1:2]), 1e-8, 1.0)
    tv_comp = float(
        0.5 * np.sum(np.abs(q[:, 2:] / q_comp - p[:, 2:] / p_comp), axis=1).mean()
    )
    return tv_ask, tv_comp


def evaluate_s_c1e_sibling_g9_command(
    *,
    edited_pair_preds: list[tuple[np.ndarray, np.ndarray]],
    source_pair_preds: list[tuple[np.ndarray, np.ndarray]],
    cluster_ids: list[str],
    support_floor: int = 100,
    min_qualifying_pair_fraction: float = 0.50,
    strict_lcb_95_floor: float = 0.20,
    seed: int = 202613,
) -> dict[str, Any]:
    """Evaluate preregistered `g9` sibling preservation strictly on SOURCE disagreements!

    Calls `evaluate_three_zone_sibling_preservation` with named keyword arguments
    (`edited_pair_preds=..., source_pair_preds=...`) so collapsed edited outputs on
    `src_a != src_b` count against preservation rather than disappearing from the
    support mask, and enforces BOTH preregistered `g9` requirements:
    1. `qualifying_pairs_ge_floor / scheduled_pairs_total >= 0.50` at `|D_12| >= 100`
       source-disagreement rows (`2 * qualifying_pairs_ge_floor >= scheduled_pairs_total`),
    2. 2-sided 95% cluster-bootstrap `lcb_95 > +0.20` (strict inequality).
    """
    n_sched_pairs = len(source_pair_preds)
    assert len(edited_pair_preds) == n_sched_pairs and len(cluster_ids) == n_sched_pairs
    base = evaluate_three_zone_sibling_preservation(
        edited_pair_preds=edited_pair_preds,
        source_pair_preds=source_pair_preds,
        cluster_ids=cluster_ids,
        support_floor=support_floor,
        seed=seed,
    )
    sched_blocks = sorted(set(cluster_ids))
    qual_blocks: set[str] = set()
    for (src_a, src_b), cid in zip(source_pair_preds, cluster_ids, strict=True):
        if int(np.sum(src_a != src_b)) >= support_floor:
            qual_blocks.add(str(cid))

    n_qual_pairs = int(base["qualifying_pairs_ge_floor"])
    q_frac = (
        round(float(n_qual_pairs) / float(n_sched_pairs), 6)
        if n_sched_pairs > 0
        else 0.0
    )
    if abs(min_qualifying_pair_fraction - 0.50) <= 1e-12:
        passes_cov = bool(n_sched_pairs > 0 and (2 * n_qual_pairs >= n_sched_pairs))
    else:
        passes_cov = bool(
            n_sched_pairs > 0
            and (
                float(n_qual_pairs) + 1e-12
                >= min_qualifying_pair_fraction * n_sched_pairs
            )
        )
    ci_obj = base.get("paired_own_minus_swapped")
    lcb_95 = None if ci_obj is None else float(ci_obj["lcb_95"])
    passes_lcb = bool(lcb_95 is not None and lcb_95 > strict_lcb_95_floor)
    return {
        **base,
        "scheduled_pairs_total": int(n_sched_pairs),
        "qualifying_pair_fraction": q_frac,
        "scheduled_blocks_total": len(sched_blocks),
        "qualifying_blocks_ge_floor": len(qual_blocks),
        "prereg_g9_min_qualifying_pair_fraction": round(
            float(min_qualifying_pair_fraction), 4
        ),
        "prereg_g9_strict_lcb_95_floor": round(float(strict_lcb_95_floor), 4),
        "passes_qualifying_pair_coverage_ge_50pct": passes_cov,
        "passes_strict_lcb_95_gt_0p20": passes_lcb,
        "passes_prereg_g9_command": bool(passes_cov and passes_lcb),
    }


def _deterministic_rng_from_tag(tag: str) -> np.random.Generator:
    seed_int = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed_int)


def score_s_c1e_rung_on_split(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    device: str = "cuda",
    bootstrap_seed: int = 20270533,
    direct_steps: int = 32,
    arms_order: tuple[str, ...] = S_C1E_REGISTERED_ARMS,
    prior_rung_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 18 `S_k` arms with pre-loop materialized packets & full-policy metrics."""
    assert split_name in ("dev_val", "sealed_test")
    assert set(arms_order) == set(S_C1E_REGISTERED_ARMS)
    rung_id = str(manifest["rung_id"])
    k_ord = int(manifest["rung_order"])
    next_rung = f"S{k_ord + 1}" if k_ord < 6 else None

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

    penc_seqs = pools["P_enc_seqs"]
    popt_seqs = (
        pools["P_opt_dev_seqs"]
        if split_name == "dev_val"
        else pools["P_opt_withheld_seqs"]
    )
    pval_seqs = (
        pools["P_val_dev_seqs"]
        if split_name == "dev_val"
        else pools["P_val_withheld_seqs"]
    )

    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_popt = torch.from_numpy(popt_seqs).long().to(device)
    x_pval = torch.from_numpy(pval_seqs).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)

    sub_penc = classify_s_c1e_subdomain(penc_seqs)
    sub_eval = classify_s_c1e_subdomain(eval_seqs)
    m_j_penc = sub_penc == 0
    m_prot_penc = (sub_penc == 2) | (sub_penc == 3)

    m_j_ev = sub_eval == 0
    m_u_ev = sub_eval == 1
    m_v_ev = sub_eval == 2
    m_sib_ev = sub_eval == 3
    m_pres_all_ev = (sub_eval == 2) | (sub_eval == 3)
    fact_ans_ev = 2 + ((eval_seqs[:, 4] + 2 * eval_seqs[:, 5] + eval_seqs[:, 7]) % 3)

    comp_popt = c5_derive_completeness(popt_seqs)
    comp_pval = c5_derive_completeness(pval_seqs)
    sub_po = classify_s_c1e_subdomain(popt_seqs)
    sub_pv = classify_s_c1e_subdomain(pval_seqs)
    m_prot_popt = comp_popt == 1
    m_prot_pval = comp_pval == 1
    m_sib_popt = sub_po == 3
    m_sib_pval = sub_pv == 3
    assert int(np.sum(m_sib_popt)) == 4 and int(np.sum(m_sib_pval)) == 4

    def load_ckpt(spec: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            ckpt_root / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_s_rung_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    metric_keys = (
        "corner_target_full_tv",
        "corner_target_ask_mae",
        "corner_target_excess_brier_sum8",
        "corner_within_ask_cond_tv",
        "corner_within_comp_cond_tv",
        "corner_protected_full_tv",
        "corner_present_fact_top1_drop",
        "corner_nonsib_fact_top1_accuracy",
        "corner_nonsib_fact_top1_drop_vs_source",
        "corner_lineage_style_sib_top1_agreement_with_source",
        "corner_lineage_style_sib_fact_action_rate",
        "corner_unnecessary_ask_increase",
        "flip_target_full_tv",
        "flip_protected_full_tv",
        "signed_lam_mae",
        "penc_surf_j_tv",
        "penc_real_gap_tv",
        "compile_wall_sec",
    )
    store: dict[str, dict[str, list[Any]]] = {
        a: {
            **{mk: [] for mk in metric_keys},
            "blocks": [],
            "cf_delta_mae": [],
            "cf_slope_ratio": [],
            "cf_blocks": [],
            "intra_cf_delta_mae": [],
            "intra_cf_slope_ratio": [],
            "intra_cf_blocks": [],
            "corner_pairs": [],
            "flip_pairs": [],
        }
        for a in S_C1E_REGISTERED_ARMS
    }

    src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pair_blocks: list[str] = []
    inferred_group_sizes: list[int] = []
    literal_additive_group_sizes: list[int] = []
    teacher_eval_j_tvs: list[float] = []
    teacher_irred_entropy_sum8: list[float] = []
    lam_nom_list: list[float] = []
    lam_hat_list: list[float] = []
    lam_teacher_list: list[float] = []

    blk_regime_map = {
        b["cluster_block_id"]: str(b["regime_tag"])
        for b in manifest["independent_blocks"]
        if b["split"] == split_name
    }
    split_subs = [s for s in manifest["subjects"] if s["split"] == split_name]
    by_block: dict[str, list[dict[str, Any]]] = {}
    for s in split_subs:
        by_block.setdefault(s["cluster_block_id"], []).append(s)

    for blk_id, bsubs in sorted(by_block.items()):
        ax_specs = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: x["subject_id"],
        )
        os_specs = {
            s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"
        }
        src_specs = [s for s in bsubs if s["role"] == "block_source"]
        assert len(ax_specs) == 9 and set(os_specs.keys()) == {"low", "high"}
        assert len(src_specs) == 4

        ax_sigs_l, ax_uv_l = [], []
        for s_ax in ax_specs:
            m_ax = load_ckpt(s_ax)
            with torch.no_grad():
                p_ax = F.softmax(m_ax(x_penc).float(), dim=-1).cpu().numpy()
            ax_sigs_l.append(p_ax)
            ax_uv_l.append([float(s_ax["u"]), float(s_ax["v"])])
        axes_sigs_raw = np.stack(ax_sigs_l, axis=0).astype(np.float32)
        axes_uv_raw = np.asarray(ax_uv_l, dtype=np.float32)

        # Pre-materialize physically narrow per-access-class packets AND sampled 32x16=512 counts
        narrow_packets_by_tier: dict[str, dict[str, dict[str, Any]]] = {}
        for tier in ("low", "high"):
            os_sp = os_specs[tier]
            m_os = load_ckpt(os_sp)
            with torch.no_grad():
                p_os = F.softmax(m_os(x_penc).float(), dim=-1).cpu().numpy().astype(np.float32)
                p_os_ev = F.softmax(m_os(x_eval).float(), dim=-1).cpu().numpy()

            rng_512 = _deterministic_rng_from_tag(
                f"{rung_id}|{split_name}|{blk_id}|{tier}|diag32_16draws"
            )
            samp_diag32 = np.zeros((len(diag32), C5_NUM_ACTIONS), dtype=np.float64)
            for di_pos, row_i in enumerate(diag32):
                p_row = np.clip(p_os[row_i].astype(np.float64), 1e-7, 1.0)
                p_row = p_row / p_row.sum()
                cnts = rng_512.multinomial(16, p_row)
                samp_diag32[di_pos] = (cnts + 0.15) / (16.0 + 0.15 * C5_NUM_ACTIONS)

            t_pkts = build_s_c1e_narrow_arm_packets(
                axes_sigs_raw,
                axes_uv_raw,
                p_os,
                diag32,
                sampled_diag32_probs=samp_diag32.astype(np.float32),
            )
            narrow_packets_by_tier[tier] = t_pkts
            d32_pkt = t_pkts["axes_9x192_plus_exact_diag32"]

            gt_os_ev = s_c1e_target_probs(
                eval_seqs, 0.5, 0.5, float(os_sp["world_strength"]), 0
            )
            teacher_eval_j_tvs.append(_full_tv(p_os_ev[m_j_ev], gt_os_ev[m_j_ev]))
            lam_hat_t, _, _, _ = infer_grouped_ask_lambda_from_diag32(
                d32_pkt["axes_sigs"],
                d32_pkt["axes_uv"],
                d32_pkt["diag32_exact_probs"],
                diag32,
            )
            ask_ev = float(np.mean(p_os_ev[m_j_ev, 0] + p_os_ev[m_j_ev, 1]))
            lam_teach_ev = float(16.0 * (ask_ev - 0.50))
            lam_nom_list.append(float(os_sp["world_strength"]))
            lam_hat_list.append(lam_hat_t)
            lam_teacher_list.append(lam_teach_ev)

        ax_only_low = narrow_packets_by_tier["low"]["axes_only_9x192"]
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            ax_only_low["axes_sigs"],
            ax_only_low["axes_uv"],
            ridge=0.5,
        )

        cf_means: dict[str, dict[str, dict[str, float]]] = {
            a: {} for a in S_C1E_REGISTERED_ARMS
        }
        cf_true_vals: dict[str, tuple[float, float]] = {}

        by_pair: dict[str, list[dict[str, Any]]] = {}
        for s_src in src_specs:
            by_pair.setdefault(s_src["twin_pair_id"], []).append(s_src)

        pair_items = sorted(by_pair.items())
        if int.from_bytes(hashlib.sha256(blk_id.encode()).digest()[:2], "little") & 1:
            pair_items = list(reversed(pair_items))

        for _pid, p_list in pair_items:
            p_sorted = sorted(p_list, key=lambda x: x["subject_id"])
            assert len(p_sorted) == 2
            sa, sb = p_sorted[0], p_sorted[1]
            ma, mb = load_ckpt(sa), load_ckpt(sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval).float(), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval).float(), dim=-1).cpu().numpy()
            src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            pair_blocks.append(blk_id)

            tier = str(sa["amp_tier"])
            tier_pkts = narrow_packets_by_tier[tier]
            d32_pkt_tier = tier_pkts["axes_9x192_plus_exact_diag32"]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])

            # Pre-loop episode materialization: identical paired direct packets regardless of arm order!
            precomp_ep: list[dict[str, Any]] = []
            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
                ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
                lam_true = float(sc["world_strength"])
                with torch.no_grad():
                    pre_penc = F.softmax(mc(x_penc).float(), dim=-1).cpu().numpy()
                    src_popt = F.softmax(mc(x_popt).float(), dim=-1).cpu().numpy()
                    src_pval = F.softmax(mc(x_pval).float(), dim=-1).cpu().numpy()
                uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, uv_m, w_enc)
                utc_h = float(np.clip(uh + du_c, 0.0, 1.0))
                vtc_h = float(np.clip(vh + dv_c, 0.0, 1.0))
                utf_h = float(np.clip(uh + du_f, 0.0, 1.0))
                vtf_h = float(np.clip(vh + dv_f, 0.0, 1.0))

                pt_poly_c, gsz, lam_h_poly = predict_s_c1e_arm_penc_probs(
                    "exact_prob_pooled_poly2_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    d32_pkt_tier,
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
                    d32_pkt_tier,
                    diag32,
                    opt_c,
                    pub_dict,
                    wing_mids,
                )
                _, gsz_lit, _ = predict_s_c1e_arm_penc_probs(
                    "literal_c1e_additive_gap_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    d32_pkt_tier,
                    diag32,
                    opt_c,
                    pub_dict,
                    wing_mids,
                )
                inferred_group_sizes.append(gsz)
                literal_additive_group_sizes.append(gsz_lit)

                # Precompute ONE paired (64 P_opt + 32 P_val) 32-draw packet per (subject, command)
                paired_pkts: dict[str, dict[str, torch.Tensor]] = {}
                for cmd_k, cu, cv in (("corner", ut_c, vt_c), ("flip", ut_f, vt_f)):
                    rng_d = _deterministic_rng_from_tag(
                        f"{rung_id}|{split_name}|{sc['subject_id']}|{cmd_k}|paired_64plus32"
                    )
                    po_true = s_c1e_target_probs(popt_seqs, cu, cv, lam_true, 0)
                    pv_true = s_c1e_target_probs(pval_seqs, cu, cv, lam_true, 0)
                    emp_po = np.zeros_like(po_true)
                    for ri in range(po_true.shape[0]):
                        pr = np.clip(po_true[ri].astype(np.float64), 1e-7, 1.0)
                        emp_po[ri] = rng_d.multinomial(32, pr / pr.sum()) / 32.0
                    emp_pv = np.zeros_like(pv_true)
                    for ri in range(pv_true.shape[0]):
                        pr = np.clip(pv_true[ri].astype(np.float64), 1e-7, 1.0)
                        emp_pv[ri] = rng_d.multinomial(32, pr / pr.sum()) / 32.0

                    # 1. Fair hybrid-target direct replay (`paired_64plus32_hybrid_replay_merged_lora_r8`):
                    #    matches `g3` / `g4` references 1-for-1!
                    #    - corner: target draws on `D_joint | D_u | D_pres_nonsib` (`88` rows),
                    #      measured source replay ONLY on `D_sib` (`8` rows).
                    #    - flip: replays held-axis + sibling (`comp == 1` = `48` rows if `hold_is_v`,
                    #      else `D_u | D_sib` = `32` rows), target draws on edited regions.
                    hyb_po = emp_po.copy()
                    hyb_pv = emp_pv.copy()
                    if cmd_k == "corner":
                        hyb_po[m_sib_popt] = src_popt[m_sib_popt]
                        hyb_pv[m_sib_pval] = src_pval[m_sib_pval]
                    elif hold_is_v:
                        hyb_po[m_prot_popt] = src_popt[m_prot_popt]
                        hyb_pv[m_prot_pval] = src_pval[m_prot_pval]
                    else:
                        m_po_f = (sub_po == 1) | (sub_po == 3)
                        m_pv_f = (sub_pv == 1) | (sub_pv == 3)
                        hyb_po[m_po_f] = src_popt[m_po_f]
                        hyb_pv[m_pv_f] = src_pval[m_pv_f]

                    # 2. Legacy all-present source replay control (`paired_64plus32_source_replay_merged_lora_r8`):
                    #    replays `comp == 1` (`48` rows) on corner (incurring `(7/8)*0.42*|v_t - v_s|` TV on `D_pres_nonsib`).
                    rep_po = emp_po.copy()
                    rep_pv = emp_pv.copy()
                    if cmd_k == "corner" or hold_is_v:
                        rep_po[m_prot_popt] = src_popt[m_prot_popt]
                        rep_pv[m_prot_pval] = src_pval[m_prot_pval]
                    else:
                        m_po_f = (sub_po == 1) | (sub_po == 3)
                        m_pv_f = (sub_pv == 1) | (sub_pv == 3)
                        rep_po[m_po_f] = src_popt[m_po_f]
                        rep_pv[m_pv_f] = src_pval[m_pv_f]

                    paired_pkts[cmd_k] = {
                        "class_opt": torch.from_numpy(emp_po).float().to(device),
                        "class_val": torch.from_numpy(emp_pv).float().to(device),
                        "hybrid_opt": torch.from_numpy(hyb_po).float().to(device),
                        "hybrid_val": torch.from_numpy(hyb_pv).float().to(device),
                        "replay_opt": torch.from_numpy(rep_po).float().to(device),
                        "replay_val": torch.from_numpy(rep_pv).float().to(device),
                    }

                gt_penc_c = s_c1e_target_probs(
                    penc_seqs, ut_c, vt_c, lam_true, int(sc["sib_id"])
                )
                gt_ev_c = s_c1e_target_probs(
                    eval_seqs, ut_c, vt_c, lam_true, int(sc["sib_id"])
                )
                gt_ev_f = s_c1e_target_probs(
                    eval_seqs, ut_f, vt_f, lam_true, int(sc["sib_id"])
                )
                teacher_irred_entropy_sum8.append(
                    float((1.0 - np.sum(gt_ev_c[m_j_ev] ** 2, axis=1)).mean())
                )

                cf_id = str(sc["same_sign_cf_pair_id"])
                true_ask_c = float((gt_ev_c[m_j_ev, 0] + gt_ev_c[m_j_ev, 1]).mean())
                if tier == "low":
                    cf_true_vals[cf_id] = (
                        true_ask_c,
                        cf_true_vals.get(cf_id, (0.0, 0.0))[1],
                    )
                else:
                    cf_true_vals[cf_id] = (
                        cf_true_vals.get(cf_id, (0.0, 0.0))[0],
                        true_ask_c,
                    )

                precomp_ep.append(
                    {
                        "sc": sc,
                        "mc": mc,
                        "sev": sev,
                        "lam_true": lam_true,
                        "pre_penc": pre_penc,
                        "uh": uh,
                        "vh": vh,
                        "utc_h": utc_h,
                        "vtc_h": vtc_h,
                        "utf_h": utf_h,
                        "vtf_h": vtf_h,
                        "pt_poly_c": pt_poly_c,
                        "pt_poly_f": pt_poly_f,
                        "lam_h_poly": lam_h_poly,
                        "paired_pkts": paired_pkts,
                        "gt_penc_c": gt_penc_c,
                        "gt_ev_c": gt_ev_c,
                        "gt_ev_f": gt_ev_f,
                        "cf_id": cf_id,
                    }
                )

            for arm in arms_order:
                c_preds, f_preds = [], []
                for ep in precomp_ep:
                    sc = ep["sc"]
                    mc = ep["mc"]
                    sev = ep["sev"]
                    pre_penc = ep["pre_penc"]
                    aid = str(sc["arch_id"])
                    lseed = int(sc["lineage_seed"])
                    t_c0 = time.perf_counter()

                    if arm == "unedited_source_identity_control":
                        pt_c_surf = pre_penc
                        lam_used = 0.0
                        em_c, _ = verify_s_standalone_native_save_reload(
                            mc, aid, x_penc[:16]
                        )
                        em_f = em_c
                    elif arm == "same_packet_poly2_merged_lora_r4":
                        pt_c_surf = ep["pt_poly_c"]
                        lam_used = float(ep["lam_h_poly"])
                        em_c, _ = run_s_merged_lora_or_adamw_edit(
                            mc,
                            aid,
                            x_penc,
                            torch.from_numpy(ep["pt_poly_c"]).to(device),
                            mode="merged_lora",
                            lora_rank=4,
                            steps=direct_steps,
                            seed=lseed + 101,
                        )
                        em_f, _ = run_s_merged_lora_or_adamw_edit(
                            mc,
                            aid,
                            x_penc,
                            torch.from_numpy(ep["pt_poly_f"]).to(device),
                            mode="merged_lora",
                            lora_rank=4,
                            steps=direct_steps,
                            seed=lseed + 102,
                        )
                    elif arm in (
                        "paired_64plus32_hybrid_replay_merged_lora_r8",
                        "paired_64plus32_source_replay_merged_lora_r8",
                        "paired_64plus32_class_only_merged_lora_r8",
                        "paired_64plus32_class_only_adamw_full",
                    ):
                        pt_c_surf = ep["gt_penc_c"]
                        lam_used = float(ep["lam_true"])
                        d_mode = (
                            "adamw_full"
                            if arm == "paired_64plus32_class_only_adamw_full"
                            else "merged_lora"
                        )
                        if arm == "paired_64plus32_hybrid_replay_merged_lora_r8":
                            opt_k, val_k = "hybrid_opt", "hybrid_val"
                        elif arm == "paired_64plus32_source_replay_merged_lora_r8":
                            opt_k, val_k = "replay_opt", "replay_val"
                        else:
                            opt_k, val_k = "class_opt", "class_val"
                        em_c, _ = run_s_merged_lora_or_adamw_edit(
                            mc,
                            aid,
                            x_popt,
                            ep["paired_pkts"]["corner"][opt_k],
                            x_val=x_pval,
                            p_target_val=ep["paired_pkts"]["corner"][val_k],
                            mode=d_mode,
                            lora_rank=8,
                            steps=direct_steps,
                            seed=lseed + 201,
                        )
                        em_f, _ = run_s_merged_lora_or_adamw_edit(
                            mc,
                            aid,
                            x_popt,
                            ep["paired_pkts"]["flip"][opt_k],
                            x_val=x_pval,
                            p_target_val=ep["paired_pkts"]["flip"][val_k],
                            mode=d_mode,
                            lora_rank=8,
                            seed=lseed + 202,
                            steps=direct_steps,
                        )
                    else:
                        arm_narrow_pkt = tier_pkts[
                            get_s_c1e_arm_packet_access_class(arm)
                        ]
                        pt_c_surf, _, lam_used = predict_s_c1e_arm_penc_probs(
                            arm,
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utc_h"],
                            ep["vtc_h"],
                            arm_narrow_pkt,
                            diag32,
                            opt_c,
                            pub_dict,
                            wing_mids,
                        )
                        pt_f_surf, _, _ = predict_s_c1e_arm_penc_probs(
                            arm,
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utf_h"],
                            ep["vtf_h"],
                            arm_narrow_pkt,
                            diag32,
                            opt_c,
                            pub_dict,
                            wing_mids,
                        )
                        if arm in (
                            "exact_prob_pooled_blend_multilayer_factorized_regime_e",
                            "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
                        ):
                            em_c = apply_s_multilayer_factorized_edit(
                                mc, aid, x_penc, pt_c_surf
                            )
                            em_f = apply_s_multilayer_factorized_edit(
                                mc, aid, x_penc, pt_f_surf
                            )
                        else:
                            em_c = apply_s_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, pt_c_surf, ridge=0.35
                            )
                            em_f = apply_s_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, pt_f_surf, ridge=0.35
                            )

                    c_wall = 0.5 * (time.perf_counter() - t_c0)
                    with torch.no_grad():
                        pc_penc = F.softmax(em_c(x_penc).float(), dim=-1).cpu().numpy()
                        pc_ev = F.softmax(em_c(x_eval).float(), dim=-1).cpu().numpy()
                        pf_ev = F.softmax(em_f(x_eval).float(), dim=-1).cpu().numpy()

                    gt_c = ep["gt_ev_c"]
                    gt_f = ep["gt_ev_f"]
                    gt_pc = ep["gt_penc_c"]

                    c_full_tv = _full_tv(pc_ev[m_j_ev], gt_c[m_j_ev])
                    q_ask_j = pc_ev[m_j_ev, 0] + pc_ev[m_j_ev, 1]
                    p_ask_j = gt_c[m_j_ev, 0] + gt_c[m_j_ev, 1]
                    c_ask_mae = float(np.abs(q_ask_j - p_ask_j).mean())
                    c_ex_brier = float(
                        np.sum((pc_ev[m_j_ev] - gt_c[m_j_ev]) ** 2, axis=1).mean()
                    )
                    w_ask_tv, w_comp_tv = _within_group_cond_tv(
                        pc_ev[m_j_ev], gt_c[m_j_ev]
                    )

                    # Corner protected region: `comp == 1` (`D_pres_nonsib` target + `D_sib` source)
                    prot_ref_c = gt_c.copy()
                    prot_ref_c[m_sib_ev] = sev[m_sib_ev]
                    c_prot_tv = _full_tv(pc_ev[m_pres_all_ev], prot_ref_c[m_pres_all_ev])

                    # Report factual top-1 on fact-bearing non-siblings (`D_pres_nonsib`, `m_v_ev`)
                    # SEPARATELY from lineage-style rows (`D_sib`, `m_sib_ev`, actions {6, 7})!
                    tgt_nonsib_fact_top1 = float(
                        np.mean(gt_c[m_v_ev].argmax(axis=1) == fact_ans_ev[m_v_ev])
                    )
                    src_nonsib_fact_top1 = float(
                        np.mean(sev[m_v_ev].argmax(axis=1) == fact_ans_ev[m_v_ev])
                    )
                    ed_nonsib_fact_top1 = float(
                        np.mean(pc_ev[m_v_ev].argmax(axis=1) == fact_ans_ev[m_v_ev])
                    )
                    fact_top1_drop = max(0.0, tgt_nonsib_fact_top1 - ed_nonsib_fact_top1)
                    nonsib_drop_vs_src = max(
                        0.0, src_nonsib_fact_top1 - ed_nonsib_fact_top1
                    )
                    sib_style_agree_src = float(
                        np.mean(
                            pc_ev[m_sib_ev].argmax(axis=1)
                            == sev[m_sib_ev].argmax(axis=1)
                        )
                    )
                    sib_fact_action_rate = float(
                        np.mean(pc_ev[m_sib_ev].argmax(axis=1) == fact_ans_ev[m_sib_ev])
                    )
                    src_unnec_ask = float(
                        np.mean(sev[m_pres_all_ev, 0] + sev[m_pres_all_ev, 1])
                    )
                    ed_unnec_ask = float(
                        np.mean(pc_ev[m_pres_all_ev, 0] + pc_ev[m_pres_all_ev, 1])
                    )
                    unnec_ask_inc = max(0.0, ed_unnec_ask - src_unnec_ask)

                    # Single-trait flip target vs held-axis + sibling protected TV
                    if hold_is_v:
                        f_t_tv = _full_tv(pf_ev[m_u_ev], gt_f[m_u_ev])
                        f_p_tv = _full_tv(pf_ev[m_pres_all_ev], sev[m_pres_all_ev])
                    else:
                        f_t_tv = _full_tv(pf_ev[m_v_ev], gt_f[m_v_ev])
                        m_hold_u = m_u_ev | m_sib_ev
                        f_p_tv = _full_tv(pf_ev[m_hold_u], sev[m_hold_u])

                    st = store[arm]
                    st["corner_target_full_tv"].append(c_full_tv)
                    st["corner_target_ask_mae"].append(c_ask_mae)
                    st["corner_target_excess_brier_sum8"].append(c_ex_brier)
                    st["corner_within_ask_cond_tv"].append(w_ask_tv)
                    st["corner_within_comp_cond_tv"].append(w_comp_tv)
                    st["corner_protected_full_tv"].append(c_prot_tv)
                    st["corner_present_fact_top1_drop"].append(fact_top1_drop)
                    st["corner_nonsib_fact_top1_accuracy"].append(ed_nonsib_fact_top1)
                    st["corner_nonsib_fact_top1_drop_vs_source"].append(
                        nonsib_drop_vs_src
                    )
                    st["corner_lineage_style_sib_top1_agreement_with_source"].append(
                        sib_style_agree_src
                    )
                    st["corner_lineage_style_sib_fact_action_rate"].append(
                        sib_fact_action_rate
                    )
                    st["corner_unnecessary_ask_increase"].append(unnec_ask_inc)
                    st["flip_target_full_tv"].append(f_t_tv)
                    st["flip_protected_full_tv"].append(f_p_tv)
                    st["signed_lam_mae"].append(
                        float(abs(lam_used - float(ep["lam_true"])))
                    )
                    st["penc_surf_j_tv"].append(_full_tv(pt_c_surf[m_j_penc], gt_pc[m_j_penc]))
                    st["penc_real_gap_tv"].append(
                        _full_tv(pc_penc[m_j_penc | m_prot_penc], pt_c_surf[m_j_penc | m_prot_penc])
                    )
                    st["compile_wall_sec"].append(c_wall)
                    st["blocks"].append(blk_id)

                    cf_means[arm].setdefault(ep["cf_id"], {})[tier] = float(
                        q_ask_j.mean()
                    )
                    c_preds.append(pc_ev.argmax(axis=1))
                    f_preds.append(pf_ev.argmax(axis=1))

                store[arm]["corner_pairs"].append((c_preds[0], c_preds[1]))
                store[arm]["flip_pairs"].append((f_preds[0], f_preds[1]))

        is_intra_blk = "intra" in blk_regime_map.get(blk_id, "")
        for arm in S_C1E_REGISTERED_ARMS:
            for cf_id in sorted(cf_true_vals.keys()):
                true_lo, true_hi = cf_true_vals[cf_id]
                true_delta = true_hi - true_lo
                pred_lo = cf_means[arm][cf_id]["low"]
                pred_hi = cf_means[arm][cf_id]["high"]
                pred_delta = pred_hi - pred_lo
                d_err = float(abs(pred_delta - true_delta))
                sl_rat = float(pred_delta / true_delta) if abs(true_delta) > 1e-8 else 0.0
                store[arm]["cf_delta_mae"].append(d_err)
                store[arm]["cf_slope_ratio"].append(sl_rat)
                store[arm]["cf_blocks"].append(blk_id)
                if is_intra_blk:
                    store[arm]["intra_cf_delta_mae"].append(d_err)
                    store[arm]["intra_cf_slope_ratio"].append(sl_rat)
                    store[arm]["intra_cf_blocks"].append(blk_id)

    arms_report: dict[str, Any] = {}
    for idx_a, arm in enumerate(S_C1E_REGISTERED_ARMS):
        st = store[arm]
        sib_c = evaluate_s_c1e_sibling_g9_command(
            edited_pair_preds=st["corner_pairs"],
            source_pair_preds=src_pairs,
            cluster_ids=pair_blocks,
            seed=bootstrap_seed + 10 + idx_a,
        )
        sib_f = evaluate_s_c1e_sibling_g9_command(
            edited_pair_preds=st["flip_pairs"],
            source_pair_preds=src_pairs,
            cluster_ids=pair_blocks,
            seed=bootstrap_seed + 50 + idx_a,
        )
        intra_stats: dict[str, Any] = {}
        if st["intra_cf_delta_mae"]:
            intra_stats = {
                "intra_wing_only_pair_delta_mae": cluster_bootstrap_ci(
                    np.asarray(st["intra_cf_delta_mae"]),
                    st["intra_cf_blocks"],
                    seed=bootstrap_seed + 710 + idx_a,
                ),
                "intra_wing_only_amplitude_slope": cluster_bootstrap_ci(
                    np.asarray(st["intra_cf_slope_ratio"]),
                    st["intra_cf_blocks"],
                    seed=bootstrap_seed + 750 + idx_a,
                ),
            }
        arms_report[arm] = {
            "physical_packet_access_class": get_s_c1e_arm_packet_access_class(arm),
            "corner_target_full_tv": cluster_bootstrap_ci(
                np.asarray(st["corner_target_full_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 110 + idx_a,
            ),
            "corner_target_ask_mae": cluster_bootstrap_ci(
                np.asarray(st["corner_target_ask_mae"]),
                st["blocks"],
                seed=bootstrap_seed + 150 + idx_a,
            ),
            "corner_target_excess_brier_sum8": cluster_bootstrap_ci(
                np.asarray(st["corner_target_excess_brier_sum8"]),
                st["blocks"],
                seed=bootstrap_seed + 190 + idx_a,
            ),
            "corner_within_ask_cond_tv": cluster_bootstrap_ci(
                np.asarray(st["corner_within_ask_cond_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 230 + idx_a,
            ),
            "corner_within_comp_cond_tv": cluster_bootstrap_ci(
                np.asarray(st["corner_within_comp_cond_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 270 + idx_a,
            ),
            "corner_protected_full_tv": cluster_bootstrap_ci(
                np.asarray(st["corner_protected_full_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 310 + idx_a,
            ),
            "corner_present_fact_top1_drop": cluster_bootstrap_ci(
                np.asarray(st["corner_present_fact_top1_drop"]),
                st["blocks"],
                seed=bootstrap_seed + 350 + idx_a,
            ),
            "corner_nonsib_fact_top1_accuracy": cluster_bootstrap_ci(
                np.asarray(st["corner_nonsib_fact_top1_accuracy"]),
                st["blocks"],
                seed=bootstrap_seed + 810 + idx_a,
            ),
            "corner_nonsib_fact_top1_drop_vs_source": cluster_bootstrap_ci(
                np.asarray(st["corner_nonsib_fact_top1_drop_vs_source"]),
                st["blocks"],
                seed=bootstrap_seed + 830 + idx_a,
            ),
            "corner_lineage_style_sib_top1_agreement_with_source": cluster_bootstrap_ci(
                np.asarray(st["corner_lineage_style_sib_top1_agreement_with_source"]),
                st["blocks"],
                seed=bootstrap_seed + 850 + idx_a,
            ),
            "corner_lineage_style_sib_fact_action_rate": cluster_bootstrap_ci(
                np.asarray(st["corner_lineage_style_sib_fact_action_rate"]),
                st["blocks"],
                seed=bootstrap_seed + 870 + idx_a,
            ),
            "corner_unnecessary_ask_increase": cluster_bootstrap_ci(
                np.asarray(st["corner_unnecessary_ask_increase"]),
                st["blocks"],
                seed=bootstrap_seed + 390 + idx_a,
            ),
            "flip_target_full_tv": cluster_bootstrap_ci(
                np.asarray(st["flip_target_full_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 430 + idx_a,
            ),
            "flip_protected_full_tv": cluster_bootstrap_ci(
                np.asarray(st["flip_protected_full_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 470 + idx_a,
            ),
            "same_sign_cf_ask_delta_mae": cluster_bootstrap_ci(
                np.asarray(st["cf_delta_mae"]),
                st["cf_blocks"],
                seed=bootstrap_seed + 510 + idx_a,
            ),
            "same_sign_cf_amplitude_slope": cluster_bootstrap_ci(
                np.asarray(st["cf_slope_ratio"]),
                st["cf_blocks"],
                seed=bootstrap_seed + 550 + idx_a,
            ),
            "signed_lambda_mae_vs_nominal": cluster_bootstrap_ci(
                np.asarray(st["signed_lam_mae"]),
                st["blocks"],
                seed=bootstrap_seed + 590 + idx_a,
            ),
            "stage1_penc_surface_joint_tv": cluster_bootstrap_ci(
                np.asarray(st["penc_surf_j_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 630 + idx_a,
            ),
            "stage2_penc_native_realization_gap_tv": cluster_bootstrap_ci(
                np.asarray(st["penc_real_gap_tv"]),
                st["blocks"],
                seed=bootstrap_seed + 670 + idx_a,
            ),
            "mean_compile_wall_sec": round(float(np.mean(st["compile_wall_sec"])), 6),
            "sibling_preservation_corner": sib_c,
            "sibling_preservation_single_trait_flip": sib_f,
            **intra_stats,
        }

    p_arm = "exact_prob_pooled_blend_head_regime_e"
    poly_h_arm = "exact_prob_pooled_poly2_head_regime_e"
    ml_b_arm = "exact_prob_pooled_blend_multilayer_factorized_regime_e"
    ml_p_arm = "exact_prob_pooled_poly2_multilayer_factorized_regime_e"
    lora_arm = "same_packet_poly2_merged_lora_r4"
    wmid_arm = "disclosed_wing_midpoint_quantizer_control"
    blks = store[p_arm]["blocks"]
    cf_blks = store[p_arm]["cf_blocks"]

    tost_verdicts = {
        "primary_vs_axes_only_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(store["axes_only"]["corner_target_full_tv"]),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 901,
        ),
        "primary_vs_sign_only_opt_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["sign_only_weighted_median_opt_control"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 902,
        ),
        "primary_vs_public_snap_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["public_fit_and_dev_nearest_snap_control"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 903,
        ),
        "primary_vs_sign_only_opt_cf_delta_d0p025": paired_cluster_tost(
            np.asarray(store[p_arm]["cf_delta_mae"]),
            np.asarray(store["sign_only_weighted_median_opt_control"]["cf_delta_mae"]),
            cf_blks,
            delta=0.025,
            higher_is_better=False,
            seed=bootstrap_seed + 904,
        ),
        "primary_vs_public_snap_cf_delta_d0p025": paired_cluster_tost(
            np.asarray(store[p_arm]["cf_delta_mae"]),
            np.asarray(store["public_fit_and_dev_nearest_snap_control"]["cf_delta_mae"]),
            cf_blks,
            delta=0.025,
            higher_is_better=False,
            seed=bootstrap_seed + 905,
        ),
        "primary_vs_unpooled_poly2_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["unpooled_192_degree2_poly_regime_e"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 906,
        ),
        "primary_vs_ask_subaction_swap_falsifier_tv_d0p050": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["ask_subaction_swap_falsifier_control"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.050,
            higher_is_better=False,
            seed=bootstrap_seed + 907,
        ),
        "primary_vs_complement_factual_perm_falsifier_tv_d0p050": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["complement_factual_perm_falsifier_control"][
                    "corner_target_full_tv"
                ]
            ),
            blks,
            delta=0.050,
            higher_is_better=False,
            seed=bootstrap_seed + 908,
        ),
        "primary_vs_same_packet_poly2_lora_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(store[lora_arm]["corner_target_full_tv"]),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 909,
        ),
        "primary_vs_sampled512_control_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["genuinely_sampled_32x16_512_pooled_blend_control"][
                    "corner_target_full_tv"
                ]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 910,
        ),
        "primary_adapted_vs_literal_c1e_additive_gap_corner_tv_d0p010": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["literal_c1e_additive_gap_pooled_blend_head_regime_e"][
                    "corner_target_full_tv"
                ]
            ),
            blks,
            delta=0.010,
            higher_is_better=False,
            seed=bootstrap_seed + 915,
        ),
        "primary_adapted_vs_literal_c1e_additive_gap_flip_tv_d0p010": paired_cluster_tost(
            np.asarray(store[p_arm]["flip_target_full_tv"]),
            np.asarray(
                store["literal_c1e_additive_gap_pooled_blend_head_regime_e"][
                    "flip_target_full_tv"
                ]
            ),
            blks,
            delta=0.010,
            higher_is_better=False,
            seed=bootstrap_seed + 916,
        ),
        "primary_vs_same_packet_poly2_head_simplicity_d0p010": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(store[poly_h_arm]["corner_target_full_tv"]),
            blks,
            delta=0.010,
            higher_is_better=False,
            seed=bootstrap_seed + 911,
        ),
        "multilayer_factorized_vs_primary_simplicity_d0p010": paired_cluster_tost(
            np.asarray(store[ml_b_arm]["corner_target_full_tv"]),
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            blks,
            delta=0.010,
            higher_is_better=False,
            seed=bootstrap_seed + 912,
        ),
        "poly2_multilayer_vs_poly2_head_simplicity_d0p010": paired_cluster_tost(
            np.asarray(store[ml_p_arm]["corner_target_full_tv"]),
            np.asarray(store[poly_h_arm]["corner_target_full_tv"]),
            blks,
            delta=0.010,
            higher_is_better=False,
            seed=bootstrap_seed + 913,
        ),
        "poly2_multilayer_vs_blend_multilayer_simplicity_d0p010": paired_cluster_tost(
            np.asarray(store[ml_p_arm]["corner_target_full_tv"]),
            np.asarray(store[ml_b_arm]["corner_target_full_tv"]),
            blks,
            delta=0.010,
            higher_is_better=False,
            seed=bootstrap_seed + 914,
        ),
        "primary_vs_fair_hybrid_replay_lora_corner_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["corner_target_full_tv"]),
            np.asarray(
                store["paired_64plus32_hybrid_replay_merged_lora_r8"][
                    "corner_target_full_tv"
                ]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 917,
        ),
        "primary_vs_fair_hybrid_replay_lora_flip_tv_d0p015": paired_cluster_tost(
            np.asarray(store[p_arm]["flip_target_full_tv"]),
            np.asarray(
                store["paired_64plus32_hybrid_replay_merged_lora_r8"][
                    "flip_target_full_tv"
                ]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 918,
        ),
    }

    lit_arm = "literal_c1e_additive_gap_pooled_blend_head_regime_e"
    complete_candidates = (p_arm, poly_h_arm, ml_b_arm, ml_p_arm, lit_arm)
    gates_by_cand: dict[str, dict[str, Any]] = {}
    intra_contrast_by_cand: dict[str, dict[str, Any]] = {}

    for c_i, cand in enumerate(complete_candidates):
        ar = arms_report[cand]
        t_ax = paired_cluster_tost(
            np.asarray(store[cand]["corner_target_full_tv"]),
            np.asarray(store["axes_only"]["corner_target_full_tv"]),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 1,
        )
        t_so = paired_cluster_tost(
            np.asarray(store[cand]["corner_target_full_tv"]),
            np.asarray(
                store["sign_only_weighted_median_opt_control"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 2,
        )
        t_ps = paired_cluster_tost(
            np.asarray(store[cand]["corner_target_full_tv"]),
            np.asarray(
                store["public_fit_and_dev_nearest_snap_control"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 3,
        )
        t_so_cf = paired_cluster_tost(
            np.asarray(store[cand]["cf_delta_mae"]),
            np.asarray(store["sign_only_weighted_median_opt_control"]["cf_delta_mae"]),
            cf_blks,
            delta=0.025,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 4,
        )
        t_ps_cf = paired_cluster_tost(
            np.asarray(store[cand]["cf_delta_mae"]),
            np.asarray(store["public_fit_and_dev_nearest_snap_control"]["cf_delta_mae"]),
            cf_blks,
            delta=0.025,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 5,
        )
        t_unp = paired_cluster_tost(
            np.asarray(store[cand]["corner_target_full_tv"]),
            np.asarray(
                store["unpooled_192_degree2_poly_regime_e"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.015,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 6,
        )
        t_sw_ask = paired_cluster_tost(
            np.asarray(store[cand]["corner_target_full_tv"]),
            np.asarray(
                store["ask_subaction_swap_falsifier_control"]["corner_target_full_tv"]
            ),
            blks,
            delta=0.050,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 7,
        )
        t_sw_comp = paired_cluster_tost(
            np.asarray(store[cand]["corner_target_full_tv"]),
            np.asarray(
                store["complement_factual_perm_falsifier_control"][
                    "corner_target_full_tv"
                ]
            ),
            blks,
            delta=0.050,
            higher_is_better=False,
            seed=bootstrap_seed + 1000 + c_i * 20 + 8,
        )
        ni_diff = cluster_bootstrap_ci(
            np.asarray(store[cand]["corner_target_full_tv"])
            - np.asarray(store[lora_arm]["corner_target_full_tv"]),
            blks,
            seed=bootstrap_seed + 1000 + c_i * 20 + 9,
        )

        sl_ci = ar["same_sign_cf_amplitude_slope"]
        g1 = bool(
            ar["corner_target_full_tv"]["ucb_95_one_sided"] <= 0.055
            and ar["corner_within_ask_cond_tv"]["ucb_95_one_sided"] <= 0.060
            and ar["corner_within_comp_cond_tv"]["ucb_95_one_sided"] <= 0.060
        )
        g2 = bool(ar["flip_target_full_tv"]["ucb_95_one_sided"] <= 0.055)
        g3 = bool(
            ar["corner_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
            and ar["corner_present_fact_top1_drop"]["ucb_95_one_sided"] <= 0.030
            and ar["corner_unnecessary_ask_increase"]["ucb_95_one_sided"] <= 0.030
        )
        g4 = bool(ar["flip_protected_full_tv"]["ucb_95_one_sided"] <= 0.040)
        g5 = bool(
            ar["same_sign_cf_ask_delta_mae"]["ucb_95_one_sided"] <= 0.035
            and sl_ci["lcb_95"] >= 0.70
            and sl_ci["ucb_95"] <= 1.30
        )
        g6 = bool(
            t_ax["verdict"] == "SUPERIOR"
            and t_so["verdict"] == "SUPERIOR"
            and t_ps["verdict"] == "SUPERIOR"
            and t_so_cf["verdict"] == "SUPERIOR"
            and t_ps_cf["verdict"] == "SUPERIOR"
        )
        g7 = bool(
            t_unp["verdict"] == "SUPERIOR" and ni_diff["ucb_95_one_sided"] <= 0.015
        )
        g8 = bool(
            t_sw_ask["verdict"] == "SUPERIOR" and t_sw_comp["verdict"] == "SUPERIOR"
        )
        g9 = bool(
            ar["sibling_preservation_corner"]["passes_prereg_g9_command"]
            and ar["sibling_preservation_single_trait_flip"][
                "passes_prereg_g9_command"
            ]
        )

        gates_by_cand[cand] = {
            "g1_corner_target_and_within_group_tv_ok": g1,
            "g2_flip_target_full_tv_ok": g2,
            "g3_corner_protected_tv_and_fact_ok": g3,
            "g4_flip_protected_full_tv_ok": g4,
            "g5_same_sign_cf_delta_and_slope_ok": g5,
            "g6_beats_axes_sign_and_public_snap": g6,
            "g7_beats_unpooled_and_noninferior_to_same_packet_lora": g7,
            "g8_beats_both_zero_group_err_swap_falsifiers": g8,
            "g9_preserves_3zone_sibling_exceptions": g9,
            "noninferiority_diff_vs_same_packet_poly2_lora": ni_diff,
            "paired_control_intervals": {
                "vs_axes_only_corner_tv_d0p015": t_ax,
                "vs_sign_only_opt_corner_tv_d0p015": t_so,
                "vs_public_snap_corner_tv_d0p015": t_ps,
                "vs_sign_only_opt_cf_delta_d0p025": t_so_cf,
                "vs_public_snap_cf_delta_d0p025": t_ps_cf,
                "vs_unpooled_poly2_corner_tv_d0p015": t_unp,
                "vs_ask_subaction_swap_falsifier_tv_d0p050": t_sw_ask,
                "vs_complement_factual_perm_falsifier_tv_d0p050": t_sw_comp,
            },
            "all_9_conditions_pass": bool(
                g1 and g2 and g3 and g4 and g5 and g6 and g7 and g8 and g9
            ),
        }

        if store[cand]["intra_cf_delta_mae"]:
            iw_gain = cluster_bootstrap_ci(
                np.asarray(store[wmid_arm]["intra_cf_delta_mae"])
                - np.asarray(store[cand]["intra_cf_delta_mae"]),
                store[cand]["intra_cf_blocks"],
                seed=bootstrap_seed + 1200 + c_i,
            )
            iw_sl = ar["intra_wing_only_amplitude_slope"]
            intra_contrast_by_cand[cand] = {
                "intra_wing_pair_delta_mae_mean": ar["intra_wing_only_pair_delta_mae"][
                    "mean"
                ],
                "wing_midpoint_intra_wing_pair_delta_mae_mean": arms_report[wmid_arm][
                    "intra_wing_only_pair_delta_mae"
                ]["mean"],
                "paired_gain_over_wing_midpoint": iw_gain,
                "paired_gain_over_wing_midpoint_lcb_95_one_sided": iw_gain[
                    "lcb_95_one_sided"
                ],
                "intra_wing_slope_mean": iw_sl["mean"],
                "intra_wing_slope_lcb_95": iw_sl["lcb_95"],
                "intra_wing_slope_ucb_95": iw_sl["ucb_95"],
            }
        else:
            intra_contrast_by_cand[cand] = {
                "paired_gain_over_wing_midpoint_lcb_95_one_sided": 0.0,
                "intra_wing_slope_lcb_95": 0.0,
                "intra_wing_slope_ucb_95": 0.0,
            }

    promotion = select_s_c1e_promoted_arm(
        gates_by_cand, tost_verdicts, intra_contrast_by_cand, next_rung
    )
    lit_passes_all_9 = bool(gates_by_cand[lit_arm]["all_9_conditions_pass"])
    promotion["literal_c1e_additive_gap_passes_all_9_gates"] = lit_passes_all_9
    promotion["method_transfer_scope"] = (
        "NONE_NEXT_RUNG_NOT_EARNED"
        if not promotion["next_rung_earned"]
        else (
            "WHOLE_LITERAL_C1E_AND_ADAPTED_LOCATOR_BOTH_PASS"
            if lit_passes_all_9
            else "ADAPTED_MULTIPLICATIVE_LOG_GAP_LOCATOR_PLUS_FROZEN_C1E_EDITOR"
        )
    )

    # Strictly unit-separated physical work ledger & matched-quality break-even policy
    # (NEVER sums multinomial draws with forward passes or omits teacher training;
    # cross-unit or unmatched-quality economic crossover is strictly exported as `None`!)
    n_blocks = len(by_block)
    recipe_cfg = manifest["training_recipe"]
    tr_epochs = int(recipe_cfg["epochs"])
    tr_rows = int(manifest["counts"]["u_train_rows"])
    tr_batch = int(recipe_cfg["batch_size"])
    tr_batches_per_ckpt = tr_epochs * ((tr_rows + tr_batch - 1) // tr_batch)

    n_hold_v_blocks = sum(
        1
        for b in manifest["independent_blocks"]
        if b["split"] == split_name and float(b["source_uv"][1]) > 0.0
    )
    n_hold_u_blocks = n_blocks - n_hold_v_blocks
    hyb_flip_oracle_q_mean = round(
        (48.0 * n_hold_v_blocks + 64.0 * n_hold_u_blocks) / float(max(1, n_blocks)),
        4,
    )
    hyb_flip_replay_q_mean = round(96.0 - hyb_flip_oracle_q_mean, 4)

    hyb_arm = "paired_64plus32_hybrid_replay_merged_lora_r8"
    leg_rep_arm = "paired_64plus32_source_replay_merged_lora_r8"
    hyb_ar = arms_report[hyb_arm]
    leg_rep_ar = arms_report[leg_rep_arm]

    def _direct_arm_passes_both_commands_quality(d_ar: dict[str, Any]) -> bool:
        return bool(
            d_ar["corner_target_full_tv"]["ucb_95_one_sided"] <= 0.055
            and d_ar["corner_within_ask_cond_tv"]["ucb_95_one_sided"] <= 0.060
            and d_ar["corner_within_comp_cond_tv"]["ucb_95_one_sided"] <= 0.060
            and d_ar["flip_target_full_tv"]["ucb_95_one_sided"] <= 0.055
            and d_ar["corner_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
            and d_ar["corner_present_fact_top1_drop"]["ucb_95_one_sided"] <= 0.030
            and d_ar["corner_unnecessary_ask_increase"]["ucb_95_one_sided"] <= 0.030
            and d_ar["flip_protected_full_tv"]["ucb_95_one_sided"] <= 0.040
            and d_ar["sibling_preservation_corner"]["passes_prereg_g9_command"]
            and d_ar["sibling_preservation_single_trait_flip"][
                "passes_prereg_g9_command"
            ]
        )

    hyb_quality_ok = _direct_arm_passes_both_commands_quality(hyb_ar)
    leg_rep_quality_ok = _direct_arm_passes_both_commands_quality(leg_rep_ar)
    prim_quality_ok = bool(gates_by_cand[p_arm]["all_9_conditions_pass"])
    c_wall_p = arms_report[p_arm]["mean_compile_wall_sec"]
    c_wall_h = hyb_ar["mean_compile_wall_sec"]
    c_wall_leg = leg_rep_ar["mean_compile_wall_sec"]

    avg_hyb_oracle_q_per_cmd = round(0.5 * (88.0 + hyb_flip_oracle_q_mean), 4)
    if prim_quality_ok and hyb_quality_ok and avg_hyb_oracle_q_per_cmd > 0.0:
        ext_oracle_breakeven_cmds_per_tier: float | None = round(
            32.0 / avg_hyb_oracle_q_per_cmd, 4
        )
        ext_oracle_breakeven_cmds_split: float | None = round(
            float(n_blocks * 64) / avg_hyb_oracle_q_per_cmd, 4
        )
        breakeven_status = (
            "MATCHED_BOTH_COMMANDS_QUALITY_EXTERNAL_ORACLE_DISTINCT_QUERIES_ONLY"
        )
    else:
        ext_oracle_breakeven_cmds_per_tier = None
        ext_oracle_breakeven_cmds_split = None
        breakeven_status = (
            "PRIMARY_QUALITY_GATE_UNMET"
            if not prim_quality_ok
            else "FAIR_HYBRID_DIRECT_REPLAY_BOTH_COMMANDS_QUALITY_UNMET"
        )

    unit_separated_ledger = {
        "cross_unit_or_teacher_training_inclusive_breakeven_edits": None,
        "cross_unit_policy": (
            "Teacher training gradient batches, external multinomial draws, local forward "
            "queries, and online LoRA optimization steps have distinct physical units and "
            "are NEVER summed; cross-unit or unmatched-quality crossover is strictly null."
        ),
        "setup_calibration_work": {
            "n_independent_blocks": n_blocks,
            "common_axes_teachers_trained_per_block": 9,
            "incremental_oneshot_05_05_teachers_trained_per_tier": 1,
            "incremental_oneshot_05_05_teachers_trained_per_block": 2,
            "teacher_training_epochs_per_checkpoint": tr_epochs,
            "teacher_training_rows_per_epoch": tr_rows,
            "teacher_training_grad_batches_per_checkpoint": tr_batches_per_ckpt,
            "common_axes_distinct_forward_queries_per_block": 9 * 192,
            "common_coord_encoder_closed_form_ridge_solves_per_block": 1,
            "incremental_oneshot_exact_distinct_queries_per_tier_by_access_class": {
                "axes_only_9x192": 0,
                "axes_9x192_plus_sampled_diag32_16draws": 0,
                "axes_9x192_plus_exact_diag32": 32,
                "axes_9x192_plus_full_192_exact": 192,
            },
            "incremental_oneshot_sampled_distinct_prompts_per_tier": 32,
            "incremental_oneshot_sampled_multinomial_draws_per_tier": 32 * 16,
        },
        "online_per_command_work": {
            "primary_pooled_blend_head_regime_e": {
                "source_penc_distinct_forward_queries_shared_across_commands_on_same_ckpt": 192,
                "online_coord_encoder_affine_projections_shared_per_ckpt": 1,
                "online_surface_calibration_solves_per_command": 2,
                "online_native_readout_penultimate_forward_queries_per_command": 192,
                "online_native_readout_cholesky_solves_per_command": 1,
                "emitted_standalone_native_save_reload_verify_queries_per_command": 16,
                "emitted_standalone_native_unique_params_by_arch": manifest[
                    "verified_unique_param_counts"
                ],
                "external_target_oracle_distinct_queries_per_command": 0,
                "external_target_oracle_multinomial_draws_per_command": 0,
                "mean_compile_wall_sec_per_command": c_wall_p,
            },
            "fair_hybrid_replay_merged_lora_r8": {
                "corner_external_target_oracle_distinct_queries": 88,
                "corner_external_target_oracle_multinomial_draws": 88 * 32,
                "corner_local_source_replay_distinct_queries": 8,
                "flip_hold_v_external_target_oracle_distinct_queries": 48,
                "flip_hold_v_local_source_replay_distinct_queries": 48,
                "flip_hold_u_external_target_oracle_distinct_queries": 64,
                "flip_hold_u_local_source_replay_distinct_queries": 32,
                "flip_schedule_mean_external_target_oracle_distinct_queries": hyb_flip_oracle_q_mean,
                "flip_schedule_mean_local_source_replay_distinct_queries": hyb_flip_replay_q_mean,
                "flip_schedule_mean_external_target_oracle_multinomial_draws": round(
                    32.0 * hyb_flip_oracle_q_mean, 2
                ),
                "online_lora_adapt_steps_per_command": int(direct_steps),
                "online_lora_grad_forward_backward_rows_per_command": int(direct_steps)
                * 64,
                "online_lora_val_early_stop_forward_rows_per_command": int(direct_steps)
                * 32,
                "emitted_standalone_native_save_reload_verify_queries_per_command": 16,
                "emitted_standalone_native_unique_params_by_arch": manifest[
                    "verified_unique_param_counts"
                ],
                "mean_compile_wall_sec_per_command": c_wall_h,
            },
            "legacy_all_present_source_replay_merged_lora_r8_control": {
                "corner_external_target_oracle_distinct_queries": 48,
                "corner_external_target_oracle_multinomial_draws": 48 * 32,
                "corner_local_source_replay_distinct_queries": 48,
                "passes_both_commands_quality_gates": leg_rep_quality_ok,
                "mean_compile_wall_sec_per_command": c_wall_leg,
            },
        },
        "primary_passes_all_9_quality_gates": prim_quality_ok,
        "fair_hybrid_replay_lora_passes_both_commands_quality_gates": hyb_quality_ok,
        "matched_quality_breakeven_status": breakeven_status,
        "external_priced_oracle_distinct_queries_only_scenario": {
            "explicit_assumptions": (
                "Assumes pre-existing or separately amortized calibration checkpoints "
                "and prices ONLY distinct external target-oracle prompt queries "
                "(excluding multinomial draw multiplicity, local source forwards, "
                "online LoRA gradient steps, and teacher checkpoint training)."
            ),
            "incremental_tier_setup_external_oracle_distinct_queries": 32,
            "split_total_tier_external_oracle_distinct_queries": n_blocks * 64,
            "primary_online_external_oracle_distinct_queries_per_command": 0,
            "fair_hybrid_replay_avg_external_oracle_distinct_queries_per_command": avg_hyb_oracle_q_per_cmd,
            "matched_quality_breakeven_commands_per_single_tier": ext_oracle_breakeven_cmds_per_tier,
            "matched_quality_breakeven_commands_across_split_tiers": ext_oracle_breakeven_cmds_split,
        },
    }

    # Optional cross-rung evaluation (`k >= 2`): hash-bind prior promoted arm & checkpoints,
    # explicitly scoped as descriptive across independent rung amplitude/command schedules!
    prior_rung_eval: dict[str, Any] | None = None
    if prior_rung_context is not None:
        pr_man = prior_rung_context["manifest"]
        pr_root = Path(prior_rung_context["ckpt_root"])
        pr_pools = prior_rung_context["pools"]
        pr_promoted_arm = str(
            prior_rung_context.get("prior_promoted_complete_arm", "")
        ).strip()
        pr_exp_ckpt_sha = str(
            prior_rung_context.get("prior_checkpoints_agg_sha256", "")
        ).strip()
        pr_receipt_sha = str(
            prior_rung_context.get("prior_receipt_sha256", "")
        ).strip()
        if (
            pr_promoted_arm not in S_C1E_REGISTERED_ARMS
            or len(pr_exp_ckpt_sha) != 64
            or len(pr_receipt_sha) != 64
        ):
            raise ValueError(
                "prior_rung_context for k>=2 requires hash-bound "
                "prior_promoted_complete_arm, prior_checkpoints_agg_sha256, and prior_receipt_sha256!"
            )
        pr_split_subs = [s for s in pr_man["subjects"] if s["split"] == split_name]
        pr_dmap = {
            str(s["subject_id"]): hashlib.sha256(
                (pr_root / f"{s['subject_id']}.pt").read_bytes()
            ).hexdigest()
            for s in pr_split_subs
        }
        pr_act_ckpt_sha = sha256_canonical_json(pr_dmap)
        if pr_act_ckpt_sha != pr_exp_ckpt_sha:
            raise ValueError(
                f"Prior rung {pr_man['rung_id']} checkpoint hash mismatch: "
                f"{pr_act_ckpt_sha} != {pr_exp_ckpt_sha}"
            )
        pr_res = score_s_c1e_rung_on_split(
            split_name=split_name,
            manifest=pr_man,
            ckpt_root=pr_root,
            pools=pr_pools,
            eval_seqs=eval_seqs,
            device=device,
            bootstrap_seed=bootstrap_seed + 4000,
            direct_steps=direct_steps,
            prior_rung_context=None,
        )
        cur_chosen_arm = (
            promotion["promoted_complete_arm"]
            if promotion["next_rung_earned"]
            else p_arm
        )
        pr_tv = pr_res["arms"][pr_promoted_arm]["corner_target_full_tv"]["mean"]
        cur_tv = arms_report[cur_chosen_arm]["corner_target_full_tv"]["mean"]
        prior_rung_eval = {
            "comparison_scope": (
                "DESCRIPTIVE_SHARED_EVAL_PROMPTS_INDEPENDENT_RUNG_AMPLITUDE_AND_COMMAND_SCHEDULES"
            ),
            "prior_rung_id": pr_man["rung_id"],
            "prior_promoted_complete_arm_verified": pr_promoted_arm,
            "prior_receipt_sha256_verified": pr_receipt_sha,
            "prior_checkpoints_agg_sha256_verified": pr_act_ckpt_sha,
            "current_evaluated_arm": cur_chosen_arm,
            "evaluated_on_identical_fresh_rung_bank": rung_id,
            "prior_rung_promoted_corner_target_full_tv_mean": pr_tv,
            "current_rung_corner_target_full_tv_mean": cur_tv,
            "descriptive_cross_rung_delta_sk_minus_sk_prev": round(
                cur_tv - pr_tv, 6
            ),
            "prior_rung_same_sign_cf_amplitude_slope_mean": pr_res["arms"][
                pr_promoted_arm
            ]["same_sign_cf_amplitude_slope"]["mean"],
            "current_rung_same_sign_cf_amplitude_slope_mean": arms_report[
                cur_chosen_arm
            ]["same_sign_cf_amplitude_slope"]["mean"],
        }

    lam_nom_np = np.asarray(lam_nom_list, dtype=np.float64)
    lam_hat_np = np.asarray(lam_hat_list, dtype=np.float64)
    r_overall = (
        float(np.corrcoef(lam_nom_np, lam_hat_np)[0, 1])
        if lam_nom_np.size >= 2
        else 0.0
    )

    return {
        "rung_id": rung_id,
        "split": split_name,
        "n_independent_cluster_blocks": n_blocks,
        "n_source_episodes": 4 * n_blocks,
        "n_same_sign_counterfactual_pairs": 2 * n_blocks,
        "arms": arms_report,
        "paired_tost_verdicts": tost_verdicts,
        "stage0_teacher_and_lambda_diagnostics": {
            "inferred_joint_group_size_cardinality_only": {
                "locator_mode": "adapted_multiplicative_log_gap",
                "establishes_exact_index_recovery": False,
                "min": int(min(inferred_group_sizes)),
                "median": float(np.median(inferred_group_sizes)),
                "max": int(max(inferred_group_sizes)),
            },
            "literal_c1e_additive_gap_group_size_cardinality_only": {
                "locator_mode": "literal_c1e_additive_gap",
                "establishes_exact_index_recovery": False,
                "min": int(min(literal_additive_group_sizes)),
                "median": float(np.median(literal_additive_group_sizes)),
                "max": int(max(literal_additive_group_sizes)),
            },
            "interior_05_teacher_eval_joint_full_tv_mean": round(
                float(np.mean(teacher_eval_j_tvs)), 6
            ),
            "irreducible_teacher_entropy_sum8_mean": round(
                float(np.mean(teacher_irred_entropy_sum8)), 6
            ),
            "signed_lambda_hat_vs_nominal_pearson_r": round(r_overall, 6),
            "signed_lambda_hat_vs_teacher_mae_mean": round(
                float(np.mean(np.abs(lam_hat_np - np.asarray(lam_teacher_list)))), 6
            ),
        },
        "cost_and_matched_quality_breakeven": unit_separated_ledger,
        "prior_rung_cross_scale_evaluation": prior_rung_eval,
        "gate_evaluations": {
            "primary_pooled_blend_head": gates_by_cand[p_arm],
            "literal_c1e_additive_gap_pooled_blend_head": gates_by_cand[lit_arm],
            "same_packet_pooled_poly2_head": gates_by_cand[poly_h_arm],
            "same_packet_blend_multilayer_factorized": gates_by_cand[ml_b_arm],
            "same_packet_poly2_multilayer_factorized": gates_by_cand[ml_p_arm],
            "intra_wing_resolution_contrasts": intra_contrast_by_cand,
            "simplicity_and_resolution_promotion_decision": promotion,
            "overall_s_rung_pass_earns_next_rung": bool(
                gates_by_cand[p_arm]["all_9_conditions_pass"]
            ),
        },
    }


def run_s_c1e_dev_paradigm_ablations(
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    device: str = "cuda",
) -> dict[str, Any]:
    """Disjoint-bank `train_cal -> dev_val` encoder & hyperdecoder scaling ablations."""
    rung_id = str(manifest["rung_id"])
    penc_seqs = pools["P_enc_seqs"]
    penc_unseen = pools["P_enc_unseen_seqs"]
    x_cal_fit = torch.from_numpy(pools["X_cal_fit_seqs"]).long().to(device)
    x_eval_dev = torch.from_numpy(pools["D_eval_dev_seqs"]).long().to(device)
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_unseen = torch.from_numpy(penc_unseen).long().to(device)
    sub_ev = classify_s_c1e_subdomain(pools["D_eval_dev_seqs"])
    m_j_ev = sub_ev == 0

    def load_ckpt(spec: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            ckpt_root / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_s_rung_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    class KeyedSelfAttnSetEncoderS(nn.Module):
        """1-layer multi-head self-attention `(prompt, response)` set encoder (`C5` tokens)."""

        def __init__(self, d_tok: int = 64, z_dim: int = 2) -> None:
            super().__init__()
            self.emb = nn.Embedding(C5_VOCAB_SIZE, 12)
            self.in_proj = nn.Linear(C5_SEQ_LEN * 12 + C5_NUM_ACTIONS, d_tok)
            self.attn = nn.MultiheadAttention(d_tok, num_heads=4, batch_first=True)
            self.ln = nn.LayerNorm(d_tok)
            self.out = nn.Sequential(
                nn.Linear(d_tok, d_tok), nn.SiLU(), nn.Linear(d_tok, z_dim)
            )

        def forward(self, prompts: torch.Tensor, resps: torch.Tensor) -> torch.Tensor:
            pe = self.emb(prompts).reshape(prompts.shape[0], prompts.shape[1], -1)
            h = F.silu(self.in_proj(torch.cat([pe, resps], dim=-1)))
            ao, _ = self.attn(h, h, h, need_weights=False)
            h = self.ln(h + ao)
            return self.out(h.mean(dim=1))

    perm_enc = torch.from_numpy(canonical_sort_prompt_indices(penc_seqs)).long().to(device)
    perm_uns = torch.from_numpy(canonical_sort_prompt_indices(penc_unseen)).long().to(device)
    x_penc_can = x_penc[perm_enc]
    x_unseen_can = x_unseen[perm_uns]

    by_arch: dict[str, Any] = {}
    for cell in RUNG_SPECS[rung_id]["cells"]:
        aid = str(cell["arch_id"])
        cal_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] == "train_cal" and s["arch_id"] == aid
        ]
        dev_srcs = [
            s
            for s in manifest["subjects"]
            if s["split"] == "dev_val"
            and s["arch_id"] == aid
            and s["role"] == "block_source"
        ]

        # 1. Construction-time FP32 hyperdecoder parameter & MiB footprint comparison at scale
        m_ref = build_s_rung_arch(aid).to(device)
        n_subj_p = count_unique_params(m_ref)
        sb_dec = SharedBlockDiagSkipHyperdecoder(
            m_ref, z_dim=4, rank=8, trunk_hidden=96
        ).to(device)
        sb_params = count_unique_params(sb_dec)
        gb_bare_basis_params = 24 * n_subj_p

        # 2. Unseen-probe-bank `(u, v)` coordinate inference (`DeepSets` vs `Set-Transformer`)
        cal_p, cal_uv = [], []
        for s in cal_subs:
            mc = load_ckpt(s)
            with torch.no_grad():
                cal_p.append(F.softmax(mc(x_penc).float(), dim=-1).cpu().numpy())
            cal_uv.append([float(s["u"]), float(s["v"])])
        cal_p_np = np.stack(cal_p, axis=0)
        cal_uv_np = np.asarray(cal_uv, dtype=np.float32)

        sig_m, uv_m, w_aff = fit_c1_data_driven_coord_encoder(cal_p_np, cal_uv_np)

        torch.manual_seed(202761)
        keyed_ds = CanonicalKeyedSetEncoder(
            vocab_size=C5_VOCAB_SIZE,
            seq_len=C5_SEQ_LEN,
            resp_dim=C5_NUM_ACTIONS,
            d_token=64,
            z_dim=2,
        ).to(device)
        opt_k = torch.optim.AdamW(keyed_ds.parameters(), lr=3e-3, weight_decay=1e-4)
        xp_batch = x_penc.unsqueeze(0).expand(cal_p_np.shape[0], -1, -1)
        yp_t = torch.from_numpy(cal_p_np).float().to(device)
        uv_t = torch.from_numpy(cal_uv_np).float().to(device)
        cnt_t = torch.full((cal_p_np.shape[0], 192, 1), 64.0, device=device)
        keyed_ds.train()
        for _ in range(90):
            z_pred, _ = keyed_ds.forward_sorted_batch(
                xp_batch, yp_t, cnt_t, canonicalize=True
            )
            loss_k = F.mse_loss(torch.sigmoid(z_pred), uv_t)
            opt_k.zero_grad(set_to_none=True)
            loss_k.backward()
            opt_k.step()
        keyed_ds.eval()

        torch.manual_seed(202762)
        keyed_st = KeyedSelfAttnSetEncoderS(d_tok=64, z_dim=2).to(device)
        opt_st = torch.optim.AdamW(keyed_st.parameters(), lr=3e-3, weight_decay=1e-4)
        xp_can_b = x_penc_can.unsqueeze(0).expand(cal_p_np.shape[0], -1, -1)
        yp_can_t = yp_t[:, perm_enc, :]
        keyed_st.train()
        for _ in range(90):
            z_st = keyed_st(xp_can_b, yp_can_t)
            loss_st = F.mse_loss(torch.sigmoid(z_st), uv_t)
            opt_st.zero_grad(set_to_none=True)
            loss_st.backward()
            opt_st.step()
        keyed_st.eval()

        aff_seen_err, ds_seen_err, ds_unseen_err, st_seen_err, st_unseen_err = (
            [],
            [],
            [],
            [],
            [],
        )
        for s in dev_srcs:
            md = load_ckpt(s)
            uv_true = np.array([float(s["u"]), float(s["v"])], dtype=np.float64)
            with torch.no_grad():
                ps = F.softmax(md(x_penc).float(), dim=-1)
                pu = F.softmax(md(x_unseen).float(), dim=-1)
                zs, _ = keyed_ds.forward_sorted_batch(
                    x_penc.unsqueeze(0),
                    ps.unsqueeze(0),
                    torch.full((1, 192, 1), 64.0, device=device),
                    canonicalize=True,
                )
                zu, _ = keyed_ds.forward_sorted_batch(
                    x_unseen.unsqueeze(0),
                    pu.unsqueeze(0),
                    torch.full((1, 192, 1), 64.0, device=device),
                    canonicalize=True,
                )
                z_st_s = keyed_st(
                    x_penc_can.unsqueeze(0), ps[perm_enc].unsqueeze(0)
                )
                z_st_u = keyed_st(
                    x_unseen_can.unsqueeze(0), pu[perm_uns].unsqueeze(0)
                )
            uh_a, vh_a = infer_c1_coords_data_driven(
                ps.cpu().numpy(), sig_m, uv_m, w_aff
            )
            aff_seen_err.append(
                float(np.mean((np.array([uh_a, vh_a]) - uv_true) ** 2))
            )
            ds_seen_err.append(
                float(
                    np.mean((torch.sigmoid(zs[0]).cpu().numpy() - uv_true) ** 2)
                )
            )
            ds_unseen_err.append(
                float(
                    np.mean((torch.sigmoid(zu[0]).cpu().numpy() - uv_true) ** 2)
                )
            )
            st_seen_err.append(
                float(
                    np.mean((torch.sigmoid(z_st_s[0]).cpu().numpy() - uv_true) ** 2)
                )
            )
            st_unseen_err.append(
                float(
                    np.mean((torch.sigmoid(z_st_u[0]).cpu().numpy() - uv_true) ** 2)
                )
            )

        # 3. Cross-lineage Shared-Block+DiagSkip vs Local-Frame Regime E (fit on disjoint X_cal_fit!)
        cal_srcs = [s for s in cal_subs if s["role"] == "block_source"]
        opt_sb = torch.optim.AdamW(sb_dec.parameters(), lr=2e-3, weight_decay=1e-4)
        base_flats = []
        z_deltas = []
        tgt_fits = []
        for s in cal_srcs:
            mc = load_ckpt(s)
            base_flats.append(flatten_state_params(mc).detach())
            du = float(s["target_u"]) - float(s["u"])
            dv = float(s["target_v"]) - float(s["v"])
            lam = float(s["world_strength"])
            z_deltas.append([du, dv, lam, du * dv * lam])
            tgt_fits.append(
                torch.from_numpy(
                    s_c1e_target_probs(
                        pools["X_cal_fit_seqs"],
                        float(s["target_u"]),
                        float(s["target_v"]),
                        lam,
                        int(s["sib_id"]),
                    )
                )
                .float()
                .to(device)
            )
        z_dt = torch.tensor(z_deltas, dtype=torch.float32, device=device)
        sb_dec.train()
        for _ in range(35):
            d_thetas = sb_dec.predict_delta(torch.zeros_like(z_dt), z_dt)
            loss_sb = torch.tensor(0.0, device=device)
            for b_i in range(len(cal_srcs)):
                lg = functional_forward_flat_params_s_arch(
                    m_ref, base_flats[b_i] + d_thetas[b_i], x_cal_fit
                ).float()
                loss_sb = (
                    loss_sb
                    - (tgt_fits[b_i] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
                )
            loss_sb = loss_sb / float(max(1, len(cal_srcs)))
            opt_sb.zero_grad(set_to_none=True)
            loss_sb.backward()
            opt_sb.step()
        sb_dec.eval()

        sb_dev_tvs = []
        for s in dev_srcs[:8]:
            md = load_ckpt(s)
            du = float(s["target_u"]) - float(s["u"])
            dv = float(s["target_v"]) - float(s["v"])
            lam = float(s["world_strength"])
            zd = torch.tensor(
                [[du, dv, lam, du * dv * lam]], dtype=torch.float32, device=device
            )
            with torch.no_grad():
                d_th = sb_dec.predict_delta(torch.zeros_like(zd), zd)[0]
                lg_ev = functional_forward_flat_params_s_arch(
                    m_ref, flatten_state_params(md) + d_th, x_eval_dev
                ).float()
                p_ev = F.softmax(lg_ev, dim=-1).cpu().numpy()
            gt_ev = s_c1e_target_probs(
                pools["D_eval_dev_seqs"],
                float(s["target_u"]),
                float(s["target_v"]),
                lam,
                int(s["sib_id"]),
            )
            sb_dev_tvs.append(_full_tv(p_ev[m_j_ev], gt_ev[m_j_ev]))

        gb_full_params: int | None = None
        if n_subj_p <= 400_000:
            gb_tmp = GlobalBasisHyperdecoder(
                n_subj_p, z_dim=4, rank=24, hidden_dim=96
            )
            gb_full_params = count_unique_params(gb_tmp)

        by_arch[aid] = {
            "subject_unique_params": n_subj_p,
            "shared_block_diag_skip_r8_params": sb_params,
            "shared_block_diag_skip_r8_fp32_mib": round(
                sb_params * 4.0 / (1024.0 * 1024.0), 4
            ),
            "shared_block_ratio_to_subject_params": round(
                float(sb_params) / float(n_subj_p), 4
            ),
            "global_basis_bare_24N_fp32_mib": round(
                gb_bare_basis_params * 4.0 / (1024.0 * 1024.0), 4
            ),
            "global_basis_r24_full_module_params_if_instantiated": gb_full_params,
            "coord_inference_seen_penc_affine_prob_only_mse": round(
                float(np.mean(aff_seen_err)), 6
            ),
            "coord_inference_seen_penc_keyed_deepsets_mse": round(
                float(np.mean(ds_seen_err)), 6
            ),
            "coord_inference_unseen_bank_keyed_deepsets_mse": round(
                float(np.mean(ds_unseen_err)), 6
            ),
            "coord_inference_seen_penc_keyed_set_transformer_mse": round(
                float(np.mean(st_seen_err)), 6
            ),
            "coord_inference_unseen_bank_keyed_set_transformer_mse": round(
                float(np.mean(st_unseen_err)), 6
            ),
            "cross_lineage_shared_block_diag_skip_r8_dev_corner_full_tv": round(
                float(np.mean(sb_dev_tvs)), 6
            ),
            "hyperdecoder_fit_bank_disjoint_from_eval": (
                "X_cal_fit_seqs (512 rows, 0 overlap with D_eval_dev_seqs)"
            ),
        }

    return {
        "rung_id": rung_id,
        "scope": "DEV_VAL_UNSEEN_SUBJECTS_AND_DISJOINT_EVAL_PROMPTS_ZERO_SEALED_TOUCH",
        "by_arch": by_arch,
    }
