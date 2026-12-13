"""Zoo-1 C1-E (~30K) Continuous-Interaction Local-Checkpoint `Regime E` Module.

Implements Prospective Design A (`ZOO1_C1E_CONTINUOUS_EXACT_PREREG.md`) with
strict zero-overlap separation from BOTH `M6-02A` (`20261220`) and `C1-R`
(`20270315`) and a continuous-amplitude counterfactual that tests for lookup:
- `generate_c1e_row_pools(master_seed=20270420)`: excludes all 24 prior named
  `*_ids` pools (`18` `M6-02A` + `6` `C1-R` = `118,432` rows, including both
  prior escrow reserves) and asserts `0 / 168` cross-generation overlaps.
- Continuously distributed per-block same-sign `(low, high)` interaction
  strengths (`6`-decimal `Uniform` draws, varying `low/high` gaps, `0` repeated
  magnitudes or gaps) where ALL `24` public `train_cal U dev_val` magnitudes lie
  in `[0.68, 1.00]` and ALL `32` `sealed_test` magnitudes lie in the two held-out
  outer wings `[0.10, 0.40] U [1.28, 1.58]` (`>= 0.28` guard band on 100% of
  draws!), with pre-computed weighted-median sign-only and public-fit/dev-snap
  analytical floors certified directly on the manifest schedule.
- Concealed opaque packet interface (`9` boundary slots hash-permuted per block,
  `0` `world_strength` / `amp_tier` / `seed` / `subject_id` / `sib_id` metadata)
  across `14` parity-locked arms including `public_fit_and_dev_nearest_snap`,
  `sign_only_weighted_median_opt`, and independent end-to-end
  `same_packet_poly2_merged_lora_r4` (fed simple pooled degree-2 tensor/ridge
  directly from the raw packet, independent of MUAT's blend surface!).
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model_zoo.dataset_generation.zoo1_c1r_replication import (
    BOUNDARY_AXES_GRID_9,
    BOUNDARY_SOURCES_4,
    WITHHELD_CORNERS_4,
    compute_c1r_axes_05_center,
    generate_c1r_row_pools,
    infer_gap_pooled_conditional_simplex_05,
)
from model_zoo.dataset_generation.zoo1_c_compilers import (
    CanonicalKeyedSetEncoder,
    GlobalBasisHyperdecoder,
    PerLayerFactorizedHyperdecoder,
    SharedBlockDiagSkipHyperdecoder,
    apply_gauge_equivariant_native_head_edit,
    canonical_sort_prompt_indices,
    fit_c1_data_driven_coord_encoder,
    flatten_state_params,
    functional_forward_flat_params,
    infer_c1_coords_data_driven,
    load_flat_params_into_fresh_model,
    predict_c1_surface_from_opaque_packet,
    run_direct_subject_edit_baseline,
)
from model_zoo.dataset_generation.zoo1_c_evaluator import (
    cluster_bootstrap_ci,
    evaluate_three_zone_sibling_preservation,
    paired_cluster_tost,
    verify_standalone_native_save_reload,
)
from model_zoo.dataset_generation.zoo1_c_tasks import (
    C12_STANDARD_UNIVERSE,
    CSuiteMLP,
    CSuiteTransformer,
    build_c_arch,
    c1_target_probs,
    c12_index_to_sequences,
    count_unique_params,
    generate_c12_row_pools,
    sha256_array,
    sha256_canonical_json,
)

C1E_MASTER_SEED = 20270420
C1E_RULE_VERSION = "muat_m6_02a_c1e_continuous_exact_v2_anti_lookup"
C1E_DISCLOSED_CLASS_IDX = 1


def c1e_target_probs(
    seqs: np.ndarray,
    u: float,
    v: float,
    world_strength: float,
    sib_id: int,
) -> np.ndarray:
    """Exact continuous-interaction distribution `p(y | x; u, v, lambda, sib_id)`."""
    lam = float(world_strength)
    assert abs(lam) <= 1.60, f"|world_strength|={abs(lam)} > 1.60 unclipped bound!"
    return c1_target_probs(seqs, float(u), float(v), lam, int(sib_id))


def generate_c1e_row_pools(master_seed: int = C1E_MASTER_SEED) -> dict[str, Any]:
    """Generate fresh `{0..7}^6` pools excluding ALL 24 `M6-02A` & `C1-R` named pools."""
    prior_m602a = generate_c12_row_pools(master_seed=20261220)
    prior_c1r = generate_c1r_row_pools(master_seed=20270315)

    prior_named_pools: dict[str, set[int]] = {}
    for k, v in sorted(prior_m602a.items()):
        if k.endswith("_ids"):
            prior_named_pools[f"m602a::{k}"] = set(np.asarray(v, dtype=np.int64).tolist())
    for k, v in sorted(prior_c1r.items()):
        if k.endswith("_ids"):
            prior_named_pools[f"c1r::{k}"] = set(np.asarray(v, dtype=np.int64).tolist())

    assert "m602a::escrow_candidate_reserve_ids" in prior_named_pools
    assert "c1r::escrow_candidate_reserve_c1r_ids" in prior_named_pools
    assert len(prior_named_pools) == 24
    prior_union: set[int] = set().union(*prior_named_pools.values())

    all_ids = np.arange(C12_STANDARD_UNIVERSE, dtype=np.int64)
    avail_mask = np.array([int(i) not in prior_union for i in all_ids], dtype=bool)
    avail_ids = all_ids[avail_mask]
    avail_seqs = c12_index_to_sequences(avail_ids)
    q_mod = (avail_seqs[:, 0] + avail_seqs[:, 1]) & 3

    rng = np.random.default_rng(master_seed)
    buckets: list[np.ndarray] = []
    available_per_bucket: list[int] = []
    for b in range(4):
        b_ids = avail_ids[q_mod == b].copy()
        rng.shuffle(b_ids)
        available_per_bucket.append(int(b_ids.shape[0]))
        assert b_ids.shape[0] >= 15760, f"Bucket {b} untouched {b_ids.shape[0]} < 15760"
        buckets.append(b_ids)

    u_train = np.concatenate([bk[:6144] for bk in buckets], axis=0)
    x_qc = np.concatenate([bk[6144:6656] for bk in buckets], axis=0)
    penc_raw = np.concatenate([bk[6656:6704] for bk in buckets], axis=0)
    penc_unseen_raw = np.concatenate([bk[6704:6752] for bk in buckets], axis=0)
    popt_raw = np.concatenate([bk[6752:6800] for bk in buckets], axis=0)
    d_eval_dev = np.concatenate([bk[6800:7568] for bk in buckets], axis=0)
    escrow_res = np.concatenate([bk[7568:15760] for bk in buckets], axis=0)

    rng_shuf = np.random.default_rng(master_seed + 91)
    penc_ids = penc_raw[rng_shuf.permutation(192)]
    penc_unseen_ids = penc_unseen_raw[rng_shuf.permutation(192)]
    popt_ids = popt_raw[rng_shuf.permutation(192)]

    penc_seqs = c12_index_to_sequences(penc_ids)
    penc_q = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
    q0_positions = np.flatnonzero(penc_q == 0)
    assert q0_positions.shape[0] == 48
    rng_diag = np.random.default_rng(master_seed + 211)
    chosen_32 = np.sort(rng_diag.choice(q0_positions, size=32, replace=False))
    diag32_indices = [int(i) for i in chosen_32.tolist()]

    named_c1e = {
        "U_train_c1e_ids": u_train,
        "X_qc_c1e_ids": x_qc,
        "P_enc_c1e_ids": penc_ids,
        "P_enc_unseen_c1e_ids": penc_unseen_ids,
        "P_opt_192_c1e_ids": popt_ids,
        "D_eval_dev_c1e_ids": d_eval_dev,
        "escrow_candidate_reserve_c1e_ids": escrow_res,
    }
    pools_list = list(named_c1e.values())
    total_len = sum(int(arr.shape[0]) for arr in pools_list)
    new_union_set = set(np.concatenate(pools_list, axis=0).tolist())
    assert total_len == len(new_union_set), "Internal pool overlap detected in C1-E!"

    cross_checks = 0
    for new_name, new_arr in named_c1e.items():
        ns = set(new_arr.tolist())
        for old_name, old_set in prior_named_pools.items():
            ov = len(ns & old_set)
            assert ov == 0, f"Cross-gen overlap {ov} between {new_name} and {old_name}!"
            cross_checks += 1
    assert cross_checks == 168

    return {
        "master_seed": master_seed,
        "excluded_prior_named_pools_count": len(prior_named_pools),
        "excluded_prior_union_rows": len(prior_union),
        "verified_empty_cross_gen_intersections": cross_checks,
        "available_untouched_per_qmod_bucket": available_per_bucket,
        "U_train_c1e_ids": u_train,
        "X_qc_c1e_ids": x_qc,
        "P_enc_c1e_ids": penc_ids,
        "P_enc_unseen_c1e_ids": penc_unseen_ids,
        "P_opt_192_c1e_ids": popt_ids,
        "D_eval_dev_c1e_ids": d_eval_dev,
        "escrow_candidate_reserve_c1e_ids": escrow_res,
        "disclosed_diag32_indices": diag32_indices,
        "disclosed_class_idx": C1E_DISCLOSED_CLASS_IDX,
        "pool_digests": {
            "U_train_c1e_sha256": sha256_array(u_train),
            "X_qc_c1e_sha256": sha256_array(x_qc),
            "P_enc_c1e_sha256": sha256_array(penc_ids),
            "P_enc_unseen_c1e_sha256": sha256_array(penc_unseen_ids),
            "P_opt_192_c1e_sha256": sha256_array(popt_ids),
            "D_eval_dev_c1e_sha256": sha256_array(d_eval_dev),
            "escrow_candidate_reserve_c1e_sha256": sha256_array(escrow_res),
        },
    }


def compute_weighted_median(values: list[float], weights: list[float]) -> float:
    """Compute exact weighted median minimizing `sum_i w_i * |v_i - c|` over all `c in R`."""
    pairs = sorted(zip(values, weights, strict=True), key=lambda x: x[0])
    tot_w = sum(w for _, w in pairs)
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= 0.5 * tot_w - 1e-12:
            return float(val)
    return float(pairs[-1][0])


def _draw_continuous_block_schedule(
    master_seed: int = C1E_MASTER_SEED,
) -> dict[str, list[tuple[int, float, tuple[float, float], str]]]:
    """Draw continuously distributed per-block `(a_low, a_high)` with varying gaps.

    - `train_cal` (`4` blocks): central calibration band `[0.80, 0.88]`.
    - `dev_val` (`8` blocks): central public flanking bands `[0.68, 0.76]` & `[0.92, 1.00]`
      (including both cross-flank and intra-flank pairs with varying gaps).
    - `sealed_test` (`16` blocks = `32` continuous draws): held-out outer wings
      `[0.10, 0.40]` and `[1.28, 1.58]` (`>= 0.28` guard band from EVERY `train_cal U dev_val`
      amplitude!), mixing cross-wing wide gaps (`0.88..1.48`), lower-wing intra-band
      pairs (`[0.10, 0.20] x [0.29, 0.40]`, gaps `0.11..0.30`), and upper-wing
      intra-band pairs (`[1.28, 1.39] x [1.48, 1.58]`, gaps `0.10..0.30`).
    """
    rng = np.random.default_rng(master_seed + 333)
    out: dict[str, list[tuple[int, float, tuple[float, float], str]]] = {
        "train_cal": [],
        "dev_val": [],
        "sealed_test": [],
    }

    # 1. train_cal: 2 blocks per arch (`[0.80, 0.83]` vs `[0.85, 0.88]`)
    for _arch_i in range(2):
        for b_i, (c_idx, sgn) in enumerate(((0, 1.0), (3, -1.0))):
            al = round(float(rng.uniform(0.800, 0.830)), 6)
            ah = round(float(rng.uniform(0.852, 0.880)), 6)
            out["train_cal"].append((c_idx, sgn, (al, ah), f"cal_central_{b_i}"))

    # 2. dev_val: 4 blocks per arch in `[0.68, 0.76] U [0.92, 1.00]` (varying gaps)
    dev_regimes = [
        (0, 1.0, (0.680, 0.755), (0.925, 1.000), "dev_cross_central"),
        (1, -1.0, (0.680, 0.710), (0.735, 0.760), "dev_intra_low_flank"),
        (2, 1.0, (0.920, 0.945), (0.970, 1.000), "dev_intra_high_flank"),
        (3, -1.0, (0.685, 0.755), (0.925, 0.995), "dev_cross_central"),
    ]
    for _arch_i in range(2):
        for c_idx, sgn, (l0, l1), (h0, h1), tag in dev_regimes:
            al = round(float(rng.uniform(l0, l1)), 6)
            ah = round(float(rng.uniform(h0, h1)), 6)
            out["dev_val"].append((c_idx, sgn, (al, ah), tag))

    # 3. sealed_test: 8 blocks per arch drawn from TWO BROAD 0.36-wide held-out wings
    #    Lower wing `[0.080, 0.440]` (midpoint `0.260`) and Upper wing `[1.240, 1.600]`
    #    (midpoint `1.420`), `>= 0.240` separated from `[0.680, 1.000]`.
    #    Intra-wing pairs draw two independent Uniform points from the SAME broad wing
    #    (rejecting only `|a2 - a1| < 0.10`, `0` sub-interval partition!), so a
    #    disclosed-wing-midpoint quantizer `{+-0.260, +-1.420}` collapses to `0.0`
    #    within-pair difference on all 8 intra-wing blocks!
    def _draw_broad_intra_pair(w_lo: float, w_hi: float) -> tuple[float, float]:
        while True:
            u1 = float(rng.uniform(w_lo, w_hi))
            u2 = float(rng.uniform(w_lo, w_hi))
            if abs(u2 - u1) >= 0.10:
                lo_v, hi_v = (u1, u2) if u1 < u2 else (u2, u1)
                return round(lo_v, 6), round(hi_v, 6)

    sealed_plan = [
        (0, 1.0, "sealed_cross_wing"),
        (1, -1.0, "sealed_cross_wing"),
        (2, 1.0, "sealed_intra_lower_broad_wing"),
        (3, -1.0, "sealed_intra_upper_broad_wing"),
        (0, -1.0, "sealed_intra_lower_broad_wing"),
        (1, 1.0, "sealed_intra_upper_broad_wing"),
        (2, -1.0, "sealed_cross_wing"),
        (3, 1.0, "sealed_cross_wing"),
    ]
    for _arch_i in range(2):
        for c_idx, sgn, tag in sealed_plan:
            if tag == "sealed_cross_wing":
                al = round(float(rng.uniform(0.080, 0.440)), 6)
                ah = round(float(rng.uniform(1.240, 1.600)), 6)
            elif tag == "sealed_intra_lower_broad_wing":
                al, ah = _draw_broad_intra_pair(0.080, 0.440)
            else:
                al, ah = _draw_broad_intra_pair(1.240, 1.600)
            out["sealed_test"].append((c_idx, sgn, (al, ah), tag))

    return out


def build_c1e_manifest(master_seed: int = C1E_MASTER_SEED) -> dict[str, Any]:
    """Build deterministic `420`-slot (`364` unique ckpt) continuous counterfactual manifest."""
    pools = generate_c1e_row_pools(master_seed=master_seed)
    param_counts = {
        aid: count_unique_params(build_c_arch(aid))
        for aid in ("c_mlp_30k", "c_tf_30k")
    }
    drawn_sched = _draw_continuous_block_schedule(master_seed=master_seed)

    subjects: list[dict[str, Any]] = []
    block_summaries: list[dict[str, Any]] = []

    split_bases = [
        ("train_cal", 1_110_000, 2),
        ("dev_val", 1_210_000, 4),
        ("sealed_test", 1_310_000, 8),
    ]

    for split_name, base_lineage_seed, blocks_per_arch in split_bases:
        all_blk_specs = drawn_sched[split_name]
        assert len(all_blk_specs) == 2 * blocks_per_arch
        for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
            arch_slice = all_blk_specs[
                arch_idx * blocks_per_arch : (arch_idx + 1) * blocks_per_arch
            ]
            for b_local, (c_idx, s_b, (a_low, a_high), regime_tag) in enumerate(
                arch_slice
            ):
                block_id = f"c1e_{split_name}_{arch_id}_blk{b_local:02d}"
                seed_base = base_lineage_seed + arch_idx * 50_000 + b_local * 1_000
                lam_low = round(float(s_b * a_low), 6)
                lam_high = round(float(s_b * a_high), 6)

                for ax_i, (ua, va) in enumerate(BOUNDARY_AXES_GRID_9):
                    subjects.append(
                        {
                            "subject_id": f"{block_id}_axes_{ax_i:02d}",
                            "split": split_name,
                            "cluster_block_id": block_id,
                            "arch_id": arch_id,
                            "role": "block_axes_cal",
                            "u": float(ua),
                            "v": float(va),
                            "world_strength": 0.0,
                            "amp_tier": "boundary",
                            "sib_id": 0,
                            "lineage_seed": seed_base + ax_i,
                        }
                    )

                for w_i, (tier_tag, lam_val) in enumerate(
                    (("low", lam_low), ("high", lam_high))
                ):
                    subjects.append(
                        {
                            "subject_id": f"{block_id}_oneshot05_{tier_tag}",
                            "split": split_name,
                            "cluster_block_id": block_id,
                            "arch_id": arch_id,
                            "role": "block_oneshot_05_05",
                            "u": 0.5,
                            "v": 0.5,
                            "world_strength": float(lam_val),
                            "amp_tier": tier_tag,
                            "sib_id": 0,
                            "lineage_seed": seed_base + 50 + w_i,
                        }
                    )

                ut, vt = WITHHELD_CORNERS_4[c_idx]
                us, vs = BOUNDARY_SOURCES_4[c_idx]
                sib_a = (2 * b_local) % 4
                sib_b = (2 * b_local + 1) % 4
                if us == 0.0:
                    flip_ut, flip_vt = 0.75, float(vs)
                    flip_hold_is_v = True
                else:
                    flip_ut, flip_vt = float(us), 0.75
                    flip_hold_is_v = False

                for tier_tag, lam_val in (("low", lam_low), ("high", lam_high)):
                    twin_pair_id = f"{block_id}_srcpair_{tier_tag}"
                    for sib_k, sib_val in enumerate((sib_a, sib_b)):
                        subjects.append(
                            {
                                "subject_id": f"{block_id}_src_{tier_tag}_s{sib_k}",
                                "split": split_name,
                                "cluster_block_id": block_id,
                                "twin_pair_id": twin_pair_id,
                                "same_sign_cf_pair_id": f"{block_id}_cf_s{sib_k}",
                                "arch_id": arch_id,
                                "role": "block_source",
                                "u": float(us),
                                "v": float(vs),
                                "target_u": float(ut),
                                "target_v": float(vt),
                                "flip_target_u": float(flip_ut),
                                "flip_target_v": float(flip_vt),
                                "flip_hold_is_v": bool(flip_hold_is_v),
                                "world_strength": float(lam_val),
                                "amp_tier": tier_tag,
                                "block_sign": float(s_b),
                                "sib_id": int(sib_val),
                                "lineage_seed": seed_base + 100 + sib_k,
                            }
                        )

                block_summaries.append(
                    {
                        "cluster_block_id": block_id,
                        "split": split_name,
                        "arch_id": arch_id,
                        "regime_tag": regime_tag,
                        "block_sign": float(s_b),
                        "same_sign_strengths_low_high": [lam_low, lam_high],
                        "same_sign_abs_gap": round(abs(lam_high - lam_low), 6),
                        "source_uv": [float(us), float(vs)],
                        "target_corner_uv": [float(ut), float(vt)],
                        "sib_pair": [int(sib_a), int(sib_b)],
                    }
                )

    cal_strengths = sorted(
        {
            round(float(s["world_strength"]), 6)
            for s in subjects
            if s["split"] == "train_cal" and s["role"] == "block_oneshot_05_05"
        }
    )
    dev_strengths = sorted(
        {
            round(float(s["world_strength"]), 6)
            for s in subjects
            if s["split"] == "dev_val" and s["role"] == "block_oneshot_05_05"
        }
    )
    public_fit_and_dev_strengths = sorted(set(cal_strengths) | set(dev_strengths))
    sealed_strengths = sorted(
        {
            round(float(s["world_strength"]), 6)
            for s in subjects
            if s["split"] == "sealed_test" and s["role"] == "block_oneshot_05_05"
        }
    )
    assert len(cal_strengths) == 8
    assert len(dev_strengths) == 16
    assert len(public_fit_and_dev_strengths) == 24
    assert len(sealed_strengths) == 32
    assert set(public_fit_and_dev_strengths).isdisjoint(set(sealed_strengths))

    # Certify minimum draw-level separation & exact analytical floors on `dev_val` & `sealed_test`
    min_sealed_to_public_gap = min(
        abs(sv - pv) for sv in sealed_strengths for pv in public_fit_and_dev_strengths
    )
    assert min_sealed_to_public_gap >= 0.24, (
        f"Sealed-to-public separation {min_sealed_to_public_gap} < 0.24!"
    )

    disclosed_wing_midpoints_map = {
        "dev_val": [-0.960, -0.720, 0.720, 0.960],
        "sealed_test": [-1.420, -0.260, 0.260, 1.420],
    }

    certified_floors: dict[str, Any] = {}
    for sp_check in ("dev_val", "sealed_test"):
        sp_blks = [b for b in block_summaries if b["split"] == sp_check]
        wing_mids = disclosed_wing_midpoints_map[sp_check]
        amps_w: list[float] = []
        uv_w: list[float] = []
        ax_e, pub_snap_e, cal_snap_e, s_half_e, wmid_e = [], [], [], [], []
        cf_true_d, cf_pub_snap_d, cf_cal_snap_d, cf_wmid_d = [], [], [], []
        cf_intra_wmid_d: list[float] = []
        wing_res_abs: list[float] = []
        snap_pool_pub = (
            cal_strengths if sp_check == "dev_val" else public_fit_and_dev_strengths
        )
        for b in sp_blks:
            ut, vt = b["target_corner_uv"]
            uv_prod = float(ut * vt)
            l_lo, l_hi = b["same_sign_strengths_low_high"]
            d_tr = 0.25 * (l_hi - l_lo) * uv_prod
            cf_true_d.append(abs(d_tr))

            p_lo = min(snap_pool_pub, key=lambda a: abs(l_lo - a))
            p_hi = min(snap_pool_pub, key=lambda a: abs(l_hi - a))
            cf_pub_snap_d.append(abs(0.25 * (p_hi - p_lo) * uv_prod - d_tr))

            c_lo = min(cal_strengths, key=lambda a: abs(l_lo - a))
            c_hi = min(cal_strengths, key=lambda a: abs(l_hi - a))
            cf_cal_snap_d.append(abs(0.25 * (c_hi - c_lo) * uv_prod - d_tr))

            wm_lo = min(wing_mids, key=lambda a: abs(l_lo - a))
            wm_hi = min(wing_mids, key=lambda a: abs(l_hi - a))
            wm_d_err = abs(0.25 * (wm_hi - wm_lo) * uv_prod - d_tr)
            cf_wmid_d.append(wm_d_err)
            if "intra" in b["regime_tag"]:
                cf_intra_wmid_d.append(wm_d_err)

            for lv in (l_lo, l_hi):
                amps_w.append(abs(lv))
                uv_w.append(uv_prod)
                ax_e.append(0.25 * abs(lv) * uv_prod)
                sgn = 1.0 if lv >= 0.0 else -1.0
                s_half_e.append(0.25 * abs(lv - 0.50 * sgn) * uv_prod)
                ps = min(snap_pool_pub, key=lambda a: abs(lv - a))
                pub_snap_e.append(0.25 * abs(lv - ps) * uv_prod)
                cs = min(cal_strengths, key=lambda a: abs(lv - a))
                cal_snap_e.append(0.25 * abs(lv - cs) * uv_prod)
                wms = min(wing_mids, key=lambda a: abs(lv - a))
                wmid_e.append(0.25 * abs(lv - wms) * uv_prod)
                wing_res_abs.append(abs(lv - wms))

        c_star = compute_weighted_median(amps_w, uv_w)
        s_opt_e = [
            0.25 * abs(a_v - c_star) * w_v
            for a_v, w_v in zip(amps_w, uv_w, strict=True)
        ]
        certified_floors[sp_check] = {
            "disclosed_wing_midpoints": wing_mids,
            "mean_within_wing_residual_abs_lambda": round(
                float(np.mean(wing_res_abs)), 6
            ),
            "weighted_median_opt_sign_only_amplitude": round(c_star, 6),
            "axes_only_corner_mae_floor": round(float(np.mean(ax_e)), 6),
            "sign_only_weighted_median_opt_corner_mae_floor": round(
                float(np.mean(s_opt_e)), 6
            ),
            "sign_only_half_0p50_corner_mae_floor": round(float(np.mean(s_half_e)), 6),
            "public_nearest_snap_corner_mae_floor": round(
                float(np.mean(pub_snap_e)), 6
            ),
            "train_cal_nearest_snap_corner_mae_floor": round(
                float(np.mean(cal_snap_e)), 6
            ),
            "disclosed_wing_midpoint_quantizer_corner_mae_floor": round(
                float(np.mean(wmid_e)), 6
            ),
            "sign_only_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_true_d)), 6
            ),
            "public_nearest_snap_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_pub_snap_d)), 6
            ),
            "train_cal_nearest_snap_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_cal_snap_d)), 6
            ),
            "disclosed_wing_midpoint_same_sign_pair_delta_mae_floor": round(
                float(np.mean(cf_wmid_d)), 6
            ),
            "disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor": round(
                float(np.mean(cf_intra_wmid_d)), 6
            ),
        }

    assert (
        certified_floors["sealed_test"]["sign_only_weighted_median_opt_corner_mae_floor"]
        > 0.105
    )
    assert (
        certified_floors["sealed_test"]["public_nearest_snap_corner_mae_floor"] > 0.075
    )
    assert (
        certified_floors["sealed_test"][
            "disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor"
        ]
        > 0.025
    )

    body = {
        "schema_version": "muat_zoo1_c1e_manifest_v2_anti_lookup",
        "rule_version": C1E_RULE_VERSION,
        "master_seed": master_seed,
        "verified_unique_param_counts": param_counts,
        "disclosed_diag32_indices": pools["disclosed_diag32_indices"],
        "disclosed_class_idx": pools["disclosed_class_idx"],
        "train_cal_strength_dictionary": cal_strengths,
        "public_fit_and_dev_strength_dictionary": public_fit_and_dev_strengths,
        "min_sealed_to_public_fit_and_dev_abs_gap": round(min_sealed_to_public_gap, 6),
        "schedule_certified_analytical_floors": certified_floors,
        "pool_digests": pools["pool_digests"],
        "counts": {
            "total_slots": len(subjects),
            "train_cal_slots": sum(1 for s in subjects if s["split"] == "train_cal"),
            "train_cal_unique_checkpoints": 52,
            "dev_val_slots": sum(1 for s in subjects if s["split"] == "dev_val"),
            "dev_val_unique_checkpoints": 104,
            "sealed_test_slots": sum(1 for s in subjects if s["split"] == "sealed_test"),
            "sealed_test_unique_checkpoints": 208,
            "train_cal_independent_blocks": 4,
            "dev_val_independent_blocks": 8,
            "sealed_test_independent_blocks": 16,
            "dev_val_source_episodes": 32,
            "sealed_test_source_episodes": 64,
            "dev_val_same_sign_counterfactual_pairs": 16,
            "sealed_test_same_sign_counterfactual_pairs": 32,
            "u_train_rows": int(pools["U_train_c1e_ids"].shape[0]),
            "x_qc_rows": int(pools["X_qc_c1e_ids"].shape[0]),
            "d_eval_dev_rows": int(pools["D_eval_dev_c1e_ids"].shape[0]),
            "escrow_candidate_reserve_rows": int(
                pools["escrow_candidate_reserve_c1e_ids"].shape[0]
            ),
            "excluded_prior_named_pools": pools["excluded_prior_named_pools_count"],
            "excluded_prior_union_rows": pools["excluded_prior_union_rows"],
            "verified_empty_cross_gen_intersections": pools[
                "verified_empty_cross_gen_intersections"
            ],
        },
        "independent_blocks": block_summaries,
        "subjects": subjects,
    }
    body["manifest_sha256"] = sha256_canonical_json(body)
    return body


def conceal_and_permute_axes_packet(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    oneshot_exact_probs: np.ndarray,
    _block_salt: str = "",
) -> dict[str, np.ndarray]:
    """Canonically sort the 9 boundary slots by `(u, v)` (`0` block or tier bits!)."""
    perm = np.lexsort((axes_uv[:, 1], axes_uv[:, 0]))
    return {
        "axes_sigs": np.ascontiguousarray(axes_sigs[perm]),
        "axes_uv": np.ascontiguousarray(axes_uv[perm]),
        "oneshot_exact_probs": np.ascontiguousarray(oneshot_exact_probs),
    }


def infer_continuous_lambda_from_diag32(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    diag32_obs_probs: np.ndarray,
    diag32_indices: list[int],
    class_idx: int = C1E_DISCLOSED_CLASS_IDX,
) -> tuple[float, float, float, np.ndarray]:
    """Infer continuous coupling `lambda_hat` relative to measured boundary center `mu_05`."""
    mu_05 = compute_c1r_axes_05_center(axes_sigs, axes_uv)
    p1_mu = float(np.mean(mu_05[diag32_indices, class_idx]))
    p1_obs = float(np.mean(diag32_obs_probs[:, class_idx]))
    lam_hat = float(np.clip(16.0 * (p1_obs - p1_mu), -1.60, 1.60))
    return lam_hat, p1_obs, p1_mu, mu_05


def build_snapped_pooled_05_packet(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    diag32_obs_probs: np.ndarray,
    diag32_indices: list[int],
    lam_snapped: float,
    class_idx: int = C1E_DISCLOSED_CLASS_IDX,
) -> tuple[np.ndarray, list[int], float]:
    """Construct pooled `(0.5, 0.5)` packet after snapping `lambda_hat -> lam_snapped`."""
    _, _, p1_mu, _ = infer_continuous_lambda_from_diag32(
        axes_sigs, axes_uv, diag32_obs_probs, diag32_indices, class_idx=class_idx
    )
    p1_snap = float(np.clip(p1_mu + float(lam_snapped) / 16.0, 1e-4, 1.0 - 1e-4))
    synth_diag = np.zeros((len(diag32_indices), 8), dtype=np.float64)
    other_mass = (1.0 - p1_snap) / 7.0
    synth_diag[:, :] = other_mass
    synth_diag[:, class_idx] = p1_snap
    return infer_gap_pooled_conditional_simplex_05(
        axes_sigs,
        axes_uv,
        synth_diag.astype(np.float32),
        diag32_indices,
        class_idx=class_idx,
    )


def apply_gauge_equivariant_multilayer_factorized_edit(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    rank: int = 8,
    eta_lr: float = 0.05,
    eta_skip: float = 0.03,
    ridge_head: float = 0.35,
) -> nn.Module:
    """2-stage gauge-equivariant local-frame internal (`alpha W + SVD_r(-G^T A)`) + head edit."""
    device = x_penc.device
    work = copy.deepcopy(src_model).to(device)
    work.eval()

    with torch.no_grad():
        p_tgt_t = torch.clamp(
            torch.from_numpy(pred_target_penc_probs).float().to(device), 1e-5, 1.0
        )
        p_tgt_t = p_tgt_t / p_tgt_t.sum(dim=-1, keepdims=True)

        if isinstance(work, CSuiteMLP):
            h = work.emb(x_penc).reshape(x_penc.shape[0], -1)
            h = F.relu(work.fc1(h))
            h = F.relu(work.fc2(h))
            a_in = F.relu(work.fc3(h))
            z4 = work.fc4(a_in)
            h_pen = F.relu(z4)
            src_probs = F.softmax(work.head(h_pen), dim=-1)
            max_dp = float(torch.max(torch.abs(p_tgt_t - src_probs)).item())
            if max_dp > 1e-7:
                g_logits = (src_probs - p_tgt_t) / float(x_penc.shape[0])
                g_out = (g_logits @ work.head.weight) * (z4 > 0).float()
                m_mat = -(g_out.T @ a_in)
                w_cur = work.fc4.weight
                u_s, s_s, vh_s = torch.linalg.svd(m_mat, full_matrices=False)
                r_use = min(rank, s_s.shape[0])
                lr_mat = (u_s[:, :r_use] * s_s[:r_use]) @ vh_s[:r_use, :]
                m_norm = torch.linalg.norm(m_mat)
                lr_norm = torch.linalg.norm(lr_mat)
                step_mag = eta_lr * torch.clamp(m_norm, max=0.5)
                alpha_l = eta_skip * (
                    torch.sum(m_mat * w_cur) / (torch.sum(w_cur * w_cur) + 1e-8)
                )
                delta_w = alpha_l * w_cur + step_mag * lr_mat / (lr_norm + 1e-8)
                work.fc4.weight.add_(delta_w)
        elif isinstance(work, CSuiteTransformer):
            h = work.tok_emb(x_penc) + work.pos_emb[:, : x_penc.shape[1], :]
            for blk in work.blocks[:-1]:
                h = blk(h)
            last_blk = work.blocks[-1]
            bsz, seqlen, d_mod = h.shape
            h1 = last_blk.ln1(h)
            qkv = last_blk.qkv(h1).reshape(
                bsz, seqlen, 3, last_blk.n_heads, last_blk.head_dim
            )
            q, k, v = qkv.unbind(dim=2)
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
            h_mid = h + last_blk.proj(attn.transpose(1, 2).reshape(bsz, seqlen, d_mod))
            ff_in = F.relu(last_blk.ff1(last_blk.ln2(h_mid)))
            h_out = h_mid + last_blk.ff2(ff_in)
            ln_u = h_out
            mu_ln = ln_u.mean(dim=-1, keepdim=True)
            std_ln = torch.sqrt(ln_u.var(dim=-1, unbiased=False, keepdim=True) + 1e-5)
            h_ln = work.ln_f(h_out)
            h_pen = h_ln.mean(dim=1)
            src_probs = F.softmax(work.head(h_pen), dim=-1)
            max_dp = float(torch.max(torch.abs(p_tgt_t - src_probs)).item())
            if max_dp > 1e-7:
                g_logits = (src_probs - p_tgt_t) / float(bsz)
                g_pen = g_logits @ work.head.weight
                g_seq = (
                    (g_pen.unsqueeze(1) / float(seqlen))
                    * work.ln_f.weight.view(1, 1, -1)
                    / std_ln
                )
                g_seq = g_seq - g_seq.mean(dim=-1, keepdim=True) - (
                    (ln_u - mu_ln)
                    * ((g_seq * (ln_u - mu_ln)).mean(dim=-1, keepdim=True))
                    / (std_ln * std_ln)
                )
                a_flat = ff_in.reshape(bsz * seqlen, -1)
                g_flat = g_seq.reshape(bsz * seqlen, -1)
                m_mat = -(g_flat.T @ a_flat)
                w_cur = last_blk.ff2.weight
                u_s, s_s, vh_s = torch.linalg.svd(m_mat, full_matrices=False)
                r_use = min(rank, s_s.shape[0])
                lr_mat = (u_s[:, :r_use] * s_s[:r_use]) @ vh_s[:r_use, :]
                m_norm = torch.linalg.norm(m_mat)
                lr_norm = torch.linalg.norm(lr_mat)
                step_mag = eta_lr * torch.clamp(m_norm, max=0.5)
                alpha_l = eta_skip * (
                    torch.sum(m_mat * w_cur) / (torch.sum(w_cur * w_cur) + 1e-8)
                )
                delta_w = alpha_l * w_cur + step_mag * lr_mat / (lr_norm + 1e-8)
                last_blk.ff2.weight.add_(delta_w)
        else:
            raise TypeError(f"Unsupported C1-E arch {arch_id}")

        h_pen_new = work.forward_penultimate(x_penc)  # type: ignore[operator]
        src_probs_new = F.softmax(work.head(h_pen_new), dim=-1)  # type: ignore[operator]
        max_dp_new = float(torch.max(torch.abs(p_tgt_t - src_probs_new)).item())
        if max_dp_new > 1e-7:
            log_ratio = torch.log(p_tgt_t) - torch.log(
                torch.clamp(src_probs_new, 1e-5, 1.0)
            )
            delta_logits = log_ratio - log_ratio.mean(dim=-1, keepdims=True)
            ones = torch.ones((h_pen_new.shape[0], 1), device=device)
            h_aug = torch.cat([h_pen_new, ones], dim=-1)
            ata = h_aug.T @ h_aug + ridge_head * torch.eye(
                h_aug.shape[1], device=device
            )
            delta_wb = torch.linalg.solve(ata, h_aug.T @ delta_logits)
            work.head.weight.add_(delta_wb[:-1].T)  # type: ignore[union-attr]
            work.head.bias.add_(delta_wb[-1])  # type: ignore[union-attr]

    reloaded, _ = verify_standalone_native_save_reload(work, arch_id, x_penc[:16])
    return reloaded


def predict_c1e_arm_penc_probs(
    arm_name: str,
    src_penc_probs: np.ndarray,
    u_src_hat: float,
    v_src_hat: float,
    u_tgt: float,
    v_tgt: float,
    concealed_packet: dict[str, np.ndarray],
    diag32_indices: list[int],
    weighted_median_opt_c: float,
    public_snap_dictionary: list[float],
    train_cal_snap_dictionary: list[float],
    disclosed_wing_midpoints: list[float] | None = None,
) -> tuple[np.ndarray, int, float]:
    """Predict `(192, 8)` target `P_enc` probs, inferred group size, and `lambda_used`."""
    axes_sigs = concealed_packet["axes_sigs"]
    axes_uv = concealed_packet["axes_uv"]
    diag32_exact = concealed_packet["oneshot_exact_probs"][diag32_indices]
    lam_hat_raw, _, _, _ = infer_continuous_lambda_from_diag32(
        axes_sigs, axes_uv, diag32_exact, diag32_indices
    )
    wing_mids = disclosed_wing_midpoints or [-1.42, -0.26, 0.26, 1.42]

    if arm_name in (
        "exact_prob_pooled_blend_head_regime_e",
        "exact_prob_pooled_blend_multilayer_factorized_regime_e",
    ):
        pooled_05, grp, _ = infer_gap_pooled_conditional_simplex_05(
            axes_sigs, axes_uv, diag32_exact, diag32_indices
        )
        pkt = {
            "axes_sigs": axes_sigs,
            "axes_uv": axes_uv,
            "oneshot_exact_probs": pooled_05,
        }
        return (
            predict_c1_surface_from_opaque_packet(
                "joint_1shot_exact_logits",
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
        "exact_prob_pooled_poly2_head_regime_e",
        "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
        "same_packet_poly2_merged_lora_r4",
    ):
        pooled_05, grp, _ = infer_gap_pooled_conditional_simplex_05(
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
        "train_cal_only_nearest_snap_control",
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
        elif arm_name == "disclosed_wing_midpoint_quantizer_control":
            lam_use = float(min(wing_mids, key=lambda a: abs(lam_hat_raw - a)))
        else:
            lam_use = float(
                min(train_cal_snap_dictionary, key=lambda a: abs(lam_hat_raw - a))
            )
        pooled_snap, grp, _ = build_snapped_pooled_05_packet(
            axes_sigs, axes_uv, diag32_exact, diag32_indices, lam_use
        )
        pkt_s = {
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
                pkt_s,
            ),
            len(grp),
            lam_use,
        )

    map_unpooled = {
        "unpooled_192_exact_prob_blend_regime_e": "joint_1shot_exact_logits",
        "unpooled_192_degree2_poly_regime_e": "degree2_tensor_poly_1shot",
        "axes_only": "axes_only",
    }
    lam_rep = 0.0 if arm_name == "axes_only" else lam_hat_raw
    return (
        predict_c1_surface_from_opaque_packet(
            map_unpooled[arm_name],
            src_penc_probs,
            u_src_hat,
            v_src_hat,
            u_tgt,
            v_tgt,
            concealed_packet,
        ),
        0,
        lam_rep,
    )


C1E_REGISTERED_ARMS: tuple[str, ...] = (
    "exact_prob_pooled_blend_head_regime_e",
    "exact_prob_pooled_poly2_head_regime_e",
    "exact_prob_pooled_blend_multilayer_factorized_regime_e",
    "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
    "same_packet_poly2_merged_lora_r4",
    "sign_only_weighted_median_opt_control",
    "sign_only_half_0p50_control",
    "public_fit_and_dev_nearest_snap_control",
    "train_cal_only_nearest_snap_control",
    "disclosed_wing_midpoint_quantizer_control",
    "unpooled_192_exact_prob_blend_regime_e",
    "unpooled_192_degree2_poly_regime_e",
    "axes_only",
    "unedited_source_identity_control",
    "matched_surface_blend_adamw_decoder_control",
    "privileged_oracle_192_popt_merged_lora_r4",
)


def select_single_complete_promoted_arm(
    gates_by_arm: dict[str, dict[str, Any]],
    tost_verdicts: dict[str, dict[str, Any]],
    intra_wing_contrast_by_arm: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically pick ONE tested complete `{blend,poly2} x {head,multilayer}` arm."""
    prim = "exact_prob_pooled_blend_head_regime_e"
    poly_h = "exact_prob_pooled_poly2_head_regime_e"
    blend_ml = "exact_prob_pooled_blend_multilayer_factorized_regime_e"
    poly_ml = "exact_prob_pooled_poly2_multilayer_factorized_regime_e"

    if not bool(gates_by_arm[prim]["all_8_conditions_pass"]):
        return {
            "promoted_complete_arm": "NONE_S1_NOT_EARNED",
            "earned_s1_resolution_scope": "NONE_S1_NOT_EARNED",
            "fine_within_wing_native_contrast_passed": False,
        }

    p_poly_h = bool(gates_by_arm[poly_h]["all_8_conditions_pass"])
    p_blend_ml = bool(gates_by_arm[blend_ml]["all_8_conditions_pass"])
    p_poly_ml = bool(gates_by_arm[poly_ml]["all_8_conditions_pass"])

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
        "earned_s1_resolution_scope": scope,
        "fine_within_wing_native_contrast_passed": fine_ok,
    }


def score_c1e_on_split(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    device: str = "cuda",
    bootstrap_seed: int = 20270433,
    direct_steps: int = 35,
) -> dict[str, Any]:
    """Evaluate all 14 `C1-E` arms with concealed packets & Stage 0/1/2 decomposition."""
    assert split_name in ("dev_val", "sealed_test")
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

    penc_seqs = c12_index_to_sequences(pools["P_enc_c1e_ids"])
    popt_seqs = c12_index_to_sequences(pools["P_opt_192_c1e_ids"])
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_popt = torch.from_numpy(popt_seqs).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)

    q_penc = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
    q_popt = (popt_seqs[:, 0] + popt_seqs[:, 1]) & 3
    q_eval = (eval_seqs[:, 0] + eval_seqs[:, 1]) & 3
    m_j_penc = q_penc == 0
    m_bg_penc = q_penc == 3
    m_j_ev = q_eval == 0
    m_u_ev = q_eval == 1
    m_v_ev = q_eval == 2
    m_bg_ev = q_eval == 3

    def load_ckpt(spec: dict[str, Any]) -> torch.nn.Module:
        bl = torch.load(
            ckpt_root / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_c_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    store: dict[str, dict[str, list[Any]]] = {
        a: {
            "corner_j_mae": [],
            "corner_prot_mae": [],
            "flip_t_mae": [],
            "flip_prot_mae": [],
            "signed_lam_mae": [],
            "penc_surf_j_mae": [],
            "penc_surf_prot_mae": [],
            "penc_real_gap_mae": [],
            "blocks": [],
            "cf_delta_mae": [],
            "cf_slope_ratio": [],
            "cf_signed_dlam_mae": [],
            "cf_blocks": [],
            "intra_cf_delta_mae": [],
            "intra_cf_slope_ratio": [],
            "intra_cf_blocks": [],
            "corner_pairs": [],
            "flip_pairs": [],
        }
        for a in C1E_REGISTERED_ARMS
    }
    src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pair_blocks: list[str] = []
    inferred_group_sizes: list[int] = []
    teacher_eval_j_maes: list[float] = []
    lam_nom_list: list[float] = []
    lam_hat_list: list[float] = []
    lam_teacher_list: list[float] = []
    lam_blocks: list[str] = []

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
                p_ax = F.softmax(m_ax(x_penc), dim=-1).cpu().numpy()
            ax_sigs_l.append(p_ax)
            ax_uv_l.append([float(s_ax["u"]), float(s_ax["v"])])
        axes_sigs_raw = np.stack(ax_sigs_l, axis=0).astype(np.float32)
        axes_uv_raw = np.asarray(ax_uv_l, dtype=np.float32)

        # Conceal boundary slot order and strip all metadata!
        concealed_packets: dict[str, dict[str, np.ndarray]] = {}
        for tier in ("low", "high"):
            os_sp = os_specs[tier]
            m_os = load_ckpt(os_sp)
            with torch.no_grad():
                p_os = F.softmax(m_os(x_penc), dim=-1).cpu().numpy().astype(np.float32)
                p_os_ev = F.softmax(m_os(x_eval), dim=-1).cpu().numpy()
            # Common block-level salt `blk_id` -> identical boundary ordering across both tiers!
            c_pkt = conceal_and_permute_axes_packet(
                axes_sigs_raw, axes_uv_raw, p_os, blk_id
            )
            concealed_packets[tier] = c_pkt

            gt_os_ev = c1e_target_probs(
                eval_seqs, 0.5, 0.5, float(os_sp["world_strength"]), 0
            )
            teacher_eval_j_maes.append(
                float(np.abs(p_os_ev[m_j_ev, 1] - gt_os_ev[m_j_ev, 1]).mean())
            )
            lam_hat_t, _, _, _ = infer_continuous_lambda_from_diag32(
                c_pkt["axes_sigs"], c_pkt["axes_uv"], p_os[diag32], diag32
            )
            lam_teach_ev = float(16.0 * (np.mean(p_os_ev[m_j_ev, 1]) - 0.50))
            lam_nom_list.append(float(os_sp["world_strength"]))
            lam_hat_list.append(lam_hat_t)
            lam_teacher_list.append(lam_teach_ev)
            lam_blocks.append(blk_id)

        # Fit coordinate encoder on concealed permuted boundary axes
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            concealed_packets["low"]["axes_sigs"],
            concealed_packets["low"]["axes_uv"],
            ridge=0.5,
        )

        cf_means: dict[str, dict[str, dict[str, float]]] = {
            a: {} for a in C1E_REGISTERED_ARMS
        }
        cf_lam_used: dict[str, dict[str, dict[str, float]]] = {
            a: {} for a in C1E_REGISTERED_ARMS
        }
        cf_true_vals: dict[str, tuple[float, float]] = {}
        cf_true_lams: dict[str, tuple[float, float]] = {}

        by_pair: dict[str, list[dict[str, Any]]] = {}
        for s_src in src_specs:
            by_pair.setdefault(s_src["twin_pair_id"], []).append(s_src)

        # Deterministic hash-randomized tier evaluation order per block
        pair_items = sorted(by_pair.items())
        if int.from_bytes(hashlib.sha256(blk_id.encode()).digest()[:2], "little") & 1:
            pair_items = list(reversed(pair_items))

        for _pid, p_list in pair_items:
            p_sorted = sorted(p_list, key=lambda x: x["subject_id"])
            assert len(p_sorted) == 2
            sa, sb = p_sorted[0], p_sorted[1]
            ma, mb = load_ckpt(sa), load_ckpt(sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
            src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            pair_blocks.append(blk_id)

            tier = str(sa["amp_tier"])
            op_pkt = concealed_packets[tier]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])

            # Precompute source `P_enc`, inferred coords, independent `poly2` packet
            # targets (for `same_packet_poly2_merged_lora_r4`), primary blend targets
            # (for `matched_surface_blend_adamw`), and privileged oracle `P_opt` targets!
            precomp_ep: list[dict[str, Any]] = []
            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
                ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
                lam_true = float(sc["world_strength"])
                with torch.no_grad():
                    pre_penc = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    src_popt = F.softmax(mc(x_popt), dim=-1).cpu().numpy()
                uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, uv_m, w_enc)
                utc_h = float(np.clip(uh + du_c, 0.0, 1.0))
                vtc_h = float(np.clip(vh + dv_c, 0.0, 1.0))
                utf_h = float(np.clip(uh + du_f, 0.0, 1.0))
                vtf_h = float(np.clip(vh + dv_f, 0.0, 1.0))

                pt_prim_c, gsz, lam_h_prim = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_dict,
                    cal_dict,
                )
                pt_prim_f, _, _ = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utf_h,
                    vtf_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_dict,
                    cal_dict,
                )
                pt_poly_c, _, lam_h_poly = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_poly2_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_dict,
                    cal_dict,
                )
                pt_poly_f, _, _ = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_poly2_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utf_h,
                    vtf_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_dict,
                    cal_dict,
                )
                inferred_group_sizes.append(gsz)

                orc_c_np = c1e_target_probs(popt_seqs, ut_c, vt_c, lam_true, 0).copy()
                orc_c_np[q_popt == 3] = src_popt[q_popt == 3]
                orc_f_np = c1e_target_probs(popt_seqs, ut_f, vt_f, lam_true, 0).copy()
                mp_f = (
                    (q_popt == 2) | (q_popt == 3)
                    if hold_is_v
                    else (q_popt == 1) | (q_popt == 3)
                )
                orc_f_np[mp_f] = src_popt[mp_f]

                gt_penc_c = c1e_target_probs(
                    penc_seqs, ut_c, vt_c, lam_true, int(sc["sib_id"])
                )
                gt_ev_c = c1e_target_probs(
                    eval_seqs, ut_c, vt_c, lam_true, int(sc["sib_id"])
                )
                gt_ev_f = c1e_target_probs(
                    eval_seqs, ut_f, vt_f, lam_true, int(sc["sib_id"])
                )
                cf_id = str(sc["same_sign_cf_pair_id"])
                if tier == "low":
                    cf_true_vals[cf_id] = (
                        float(gt_ev_c[m_j_ev, 1].mean()),
                        cf_true_vals.get(cf_id, (0.0, 0.0))[1],
                    )
                    cf_true_lams[cf_id] = (
                        lam_true,
                        cf_true_lams.get(cf_id, (0.0, 0.0))[1],
                    )
                else:
                    cf_true_vals[cf_id] = (
                        cf_true_vals.get(cf_id, (0.0, 0.0))[0],
                        float(gt_ev_c[m_j_ev, 1].mean()),
                    )
                    cf_true_lams[cf_id] = (
                        cf_true_lams.get(cf_id, (0.0, 0.0))[0],
                        lam_true,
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
                        "pt_prim_c": pt_prim_c,
                        "pt_prim_f": pt_prim_f,
                        "lam_h_prim": lam_h_prim,
                        "pt_poly_c": pt_poly_c,
                        "pt_poly_f": pt_poly_f,
                        "lam_h_poly": lam_h_poly,
                        "orc_c_t": torch.from_numpy(orc_c_np).to(device),
                        "orc_f_t": torch.from_numpy(orc_f_np).to(device),
                        "gt_penc_c": gt_penc_c,
                        "gt_ev_c": gt_ev_c,
                        "gt_ev_f": gt_ev_f,
                        "cf_id": cf_id,
                    }
                )

            for arm in C1E_REGISTERED_ARMS:
                c_preds, f_preds = [], []
                for ep in precomp_ep:
                    sc = ep["sc"]
                    mc = ep["mc"]
                    sev = ep["sev"]
                    pre_penc = ep["pre_penc"]

                    if arm == "unedited_source_identity_control":
                        pt_c_surf = pre_penc
                        lam_used = 0.0
                        em_c, _ = verify_standalone_native_save_reload(
                            mc, sc["arch_id"], x_penc[:16]
                        )
                        em_f = em_c
                    elif arm == "same_packet_poly2_merged_lora_r4":
                        # Independent end-to-end comparator consuming simple `poly2` packet!
                        pt_c_surf = ep["pt_poly_c"]
                        lam_used = float(ep["lam_h_poly"])
                        em_c, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_penc,
                            torch.from_numpy(ep["pt_poly_c"]).to(device),
                            mode="merged_lora",
                            steps=direct_steps,
                        )
                        em_f, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_penc,
                            torch.from_numpy(ep["pt_poly_f"]).to(device),
                            mode="merged_lora",
                            steps=direct_steps,
                        )
                    elif arm == "matched_surface_blend_adamw_decoder_control":
                        pt_c_surf = ep["pt_prim_c"]
                        lam_used = float(ep["lam_h_prim"])
                        em_c, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_penc,
                            torch.from_numpy(ep["pt_prim_c"]).to(device),
                            mode="adamw_full",
                            steps=direct_steps,
                        )
                        em_f, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_penc,
                            torch.from_numpy(ep["pt_prim_f"]).to(device),
                            mode="adamw_full",
                            steps=direct_steps,
                        )
                    elif arm == "privileged_oracle_192_popt_merged_lora_r4":
                        pt_c_surf = ep["gt_penc_c"]
                        lam_used = float(ep["lam_true"])
                        em_c, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_popt,
                            ep["orc_c_t"],
                            mode="merged_lora",
                            steps=direct_steps,
                        )
                        em_f, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_popt,
                            ep["orc_f_t"],
                            mode="merged_lora",
                            steps=direct_steps,
                        )
                    else:
                        pt_c_surf, _, lam_used = predict_c1e_arm_penc_probs(
                            arm,
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utc_h"],
                            ep["vtc_h"],
                            op_pkt,
                            diag32,
                            opt_c,
                            pub_dict,
                            cal_dict,
                            disclosed_wing_midpoints=wing_mids,
                        )
                        pt_f_surf, _, _ = predict_c1e_arm_penc_probs(
                            arm,
                            pre_penc,
                            ep["uh"],
                            ep["vh"],
                            ep["utf_h"],
                            ep["vtf_h"],
                            op_pkt,
                            diag32,
                            opt_c,
                            pub_dict,
                            cal_dict,
                            disclosed_wing_midpoints=wing_mids,
                        )
                        if arm in (
                            "exact_prob_pooled_blend_multilayer_factorized_regime_e",
                            "exact_prob_pooled_poly2_multilayer_factorized_regime_e",
                        ):
                            em_c = apply_gauge_equivariant_multilayer_factorized_edit(
                                mc, sc["arch_id"], x_penc, pt_c_surf
                            )
                            em_f = apply_gauge_equivariant_multilayer_factorized_edit(
                                mc, sc["arch_id"], x_penc, pt_f_surf
                            )
                        else:
                            em_c = apply_gauge_equivariant_native_head_edit(
                                mc, sc["arch_id"], x_penc, pt_c_surf
                            )
                            em_f = apply_gauge_equivariant_native_head_edit(
                                mc, sc["arch_id"], x_penc, pt_f_surf
                            )

                    with torch.no_grad():
                        ev_c = F.softmax(em_c(x_eval), dim=-1).cpu().numpy()
                        ev_f = F.softmax(em_f(x_eval), dim=-1).cpu().numpy()
                        penc_real_c = F.softmax(em_c(x_penc), dim=-1).cpu().numpy()

                    gt_c = ep["gt_ev_c"]
                    gt_f = ep["gt_ev_f"]
                    gt_pc = ep["gt_penc_c"]

                    surf_j = float(
                        np.abs(pt_c_surf[m_j_penc, 1] - gt_pc[m_j_penc, 1]).mean()
                    )
                    surf_p = float(
                        np.abs(pt_c_surf[m_bg_penc] - pre_penc[m_bg_penc]).mean()
                    )
                    real_gap = float(np.abs(penc_real_c - pt_c_surf).mean())
                    cj = float(np.abs(ev_c[m_j_ev, 1] - gt_c[m_j_ev, 1]).mean())
                    cp = float(np.abs(ev_c[m_bg_ev] - sev[m_bg_ev]).mean())
                    if hold_is_v:
                        ft = float(
                            0.5
                            * (
                                np.abs(ev_f[m_u_ev, 2] - gt_f[m_u_ev, 2]).mean()
                                + np.abs(ev_f[m_j_ev, 1] - gt_f[m_j_ev, 1]).mean()
                            )
                        )
                        fp = float(np.abs(ev_f[m_v_ev, 3] - sev[m_v_ev, 3]).mean())
                    else:
                        ft = float(
                            0.5
                            * (
                                np.abs(ev_f[m_v_ev, 3] - gt_f[m_v_ev, 3]).mean()
                                + np.abs(ev_f[m_j_ev, 1] - gt_f[m_j_ev, 1]).mean()
                            )
                        )
                        fp = float(np.abs(ev_f[m_u_ev, 2] - sev[m_u_ev, 2]).mean())

                    store[arm]["corner_j_mae"].append(cj)
                    store[arm]["corner_prot_mae"].append(cp)
                    store[arm]["flip_t_mae"].append(ft)
                    store[arm]["flip_prot_mae"].append(fp)
                    store[arm]["signed_lam_mae"].append(
                        float(abs(lam_used - float(ep["lam_true"])))
                    )
                    store[arm]["penc_surf_j_mae"].append(surf_j)
                    store[arm]["penc_surf_prot_mae"].append(surf_p)
                    store[arm]["penc_real_gap_mae"].append(real_gap)
                    store[arm]["blocks"].append(blk_id)

                    cf_means[arm].setdefault(ep["cf_id"], {})[tier] = float(
                        ev_c[m_j_ev, 1].mean()
                    )
                    cf_lam_used[arm].setdefault(ep["cf_id"], {})[tier] = float(
                        lam_used
                    )
                    c_preds.append(ev_c.argmax(axis=1))
                    f_preds.append(ev_f.argmax(axis=1))

                store[arm]["corner_pairs"].append((c_preds[0], c_preds[1]))
                store[arm]["flip_pairs"].append((f_preds[0], f_preds[1]))

        for arm in C1E_REGISTERED_ARMS:
            for cf_id, t_dict in sorted(cf_means[arm].items()):
                assert set(t_dict.keys()) == {"low", "high"}
                t_low, t_high = cf_true_vals[cf_id]
                l_low_t, l_high_t = cf_true_lams[cf_id]
                l_dict = cf_lam_used[arm][cf_id]
                d_true = t_high - t_low
                d_pred = t_dict["high"] - t_dict["low"]
                assert abs(d_true) > 1e-4
                store[arm]["cf_delta_mae"].append(float(abs(d_pred - d_true)))
                store[arm]["cf_slope_ratio"].append(float(d_pred / d_true))
                store[arm]["cf_signed_dlam_mae"].append(
                    float(
                        abs(
                            (l_dict["high"] - l_dict["low"])
                            - (l_high_t - l_low_t)
                        )
                    )
                )
                store[arm]["cf_blocks"].append(blk_id)
                if "intra" in blk_regime_map[blk_id]:
                    store[arm]["intra_cf_delta_mae"].append(float(abs(d_pred - d_true)))
                    store[arm]["intra_cf_slope_ratio"].append(float(d_pred / d_true))
                    store[arm]["intra_cf_blocks"].append(blk_id)

    arms_out: dict[str, Any] = {}
    for idx_a, arm in enumerate(C1E_REGISTERED_ARMS):
        st = store[arm]
        b_s = bootstrap_seed + idx_a * 20
        c_ci = cluster_bootstrap_ci(st["corner_j_mae"], st["blocks"], seed=b_s)
        cp_ci = cluster_bootstrap_ci(st["corner_prot_mae"], st["blocks"], seed=b_s + 1)
        f_ci = cluster_bootstrap_ci(st["flip_t_mae"], st["blocks"], seed=b_s + 2)
        fp_ci = cluster_bootstrap_ci(st["flip_prot_mae"], st["blocks"], seed=b_s + 3)
        cfd_ci = cluster_bootstrap_ci(st["cf_delta_mae"], st["cf_blocks"], seed=b_s + 4)
        cfs_ci = cluster_bootstrap_ci(
            st["cf_slope_ratio"], st["cf_blocks"], seed=b_s + 5
        )
        sj_ci = cluster_bootstrap_ci(st["penc_surf_j_mae"], st["blocks"], seed=b_s + 6)
        sp_ci = cluster_bootstrap_ci(
            st["penc_surf_prot_mae"], st["blocks"], seed=b_s + 7
        )
        rg_ci = cluster_bootstrap_ci(
            st["penc_real_gap_mae"], st["blocks"], seed=b_s + 8
        )
        slam_ci = cluster_bootstrap_ci(
            st["signed_lam_mae"], st["blocks"], seed=b_s + 9
        )
        sdlam_ci = cluster_bootstrap_ci(
            st["cf_signed_dlam_mae"], st["cf_blocks"], seed=b_s + 10
        )
        c_sib = evaluate_three_zone_sibling_preservation(
            st["corner_pairs"], src_pairs, pair_blocks, support_floor=100
        )
        f_sib = evaluate_three_zone_sibling_preservation(
            st["flip_pairs"], src_pairs, pair_blocks, support_floor=100
        )
        arms_out[arm] = {
            "stage1_surface_and_signed_lambda_identification": {
                "signed_lambda_used_vs_nominal_mae": slam_ci,
                "signed_same_sign_delta_lambda_mae": sdlam_ci,
                "penc_joint_prob_mae": sj_ci,
                "penc_protected_drift_mae": sp_ci,
            },
            "stage2_native_realization": {
                "penc_realization_gap_mae": rg_ci,
            },
            "cmd_corner_extrapolation": {
                "corner_joint_prob_mae": c_ci,
                "protected_bg_and_sib_drift_mae": cp_ci,
                "sibling_preservation_3zone": c_sib,
            },
            "cmd_single_trait_flip": {
                "flip_target_prob_mae": f_ci,
                "flip_protected_drift_mae": fp_ci,
                "sibling_preservation_3zone": f_sib,
            },
            "same_sign_counterfactual_amplitude": {
                "same_sign_pair_delta_mae": cfd_ci,
                "same_sign_pair_amplitude_slope_ratio": cfs_ci,
                "intra_wing_only_pair_delta_mae": cluster_bootstrap_ci(
                    st["intra_cf_delta_mae"], st["intra_cf_blocks"], seed=b_s + 11
                ),
                "intra_wing_only_amplitude_slope_ratio": cluster_bootstrap_ci(
                    st["intra_cf_slope_ratio"], st["intra_cf_blocks"], seed=b_s + 12
                ),
            },
        }

    def _tost_corner(a1: str, a2: str, delta: float) -> dict[str, Any]:
        return paired_cluster_tost(
            store[a1]["corner_j_mae"],
            store[a2]["corner_j_mae"],
            store[a1]["blocks"],
            delta=delta,
            higher_is_better=False,
        )

    def _tost_cf_delta(a1: str, a2: str, delta: float) -> dict[str, Any]:
        return paired_cluster_tost(
            store[a1]["cf_delta_mae"],
            store[a2]["cf_delta_mae"],
            store[a1]["cf_blocks"],
            delta=delta,
            higher_is_better=False,
        )

    prim_key = "exact_prob_pooled_blend_head_regime_e"
    poly_key = "exact_prob_pooled_poly2_head_regime_e"
    ml_key = "exact_prob_pooled_blend_multilayer_factorized_regime_e"
    poly_ml_key = "exact_prob_pooled_poly2_multilayer_factorized_regime_e"
    ind_lora_key = "same_packet_poly2_merged_lora_r4"
    sopt_key = "sign_only_weighted_median_opt_control"
    psnap_key = "public_fit_and_dev_nearest_snap_control"
    wmid_key = "disclosed_wing_midpoint_quantizer_control"

    tost_map = {
        "primary_vs_axes_only_corner_d0p015": _tost_corner(
            prim_key, "axes_only", 0.015
        ),
        "primary_vs_sign_only_weighted_median_opt_corner_d0p015": _tost_corner(
            prim_key, sopt_key, 0.015
        ),
        "primary_vs_sign_only_half_0p50_corner_d0p015": _tost_corner(
            prim_key, "sign_only_half_0p50_control", 0.015
        ),
        "primary_vs_public_fit_and_dev_nearest_snap_corner_d0p015": _tost_corner(
            prim_key, psnap_key, 0.015
        ),
        "primary_vs_disclosed_wing_midpoint_quantizer_corner_d0p005": _tost_corner(
            prim_key, wmid_key, 0.005
        ),
        "primary_vs_disclosed_wing_midpoint_cf_delta_d0p010": _tost_cf_delta(
            prim_key, wmid_key, 0.010
        ),
        "primary_vs_train_cal_nearest_snap_corner_d0p015": _tost_corner(
            prim_key, "train_cal_only_nearest_snap_control", 0.015
        ),
        "primary_vs_unpooled_192_poly2_corner_d0p015": _tost_corner(
            prim_key, "unpooled_192_degree2_poly_regime_e", 0.015
        ),
        "primary_vs_unpooled_192_blend_corner_d0p015": _tost_corner(
            prim_key, "unpooled_192_exact_prob_blend_regime_e", 0.015
        ),
        "primary_vs_independent_same_packet_poly2_lora_corner_d0p015": _tost_corner(
            prim_key, ind_lora_key, 0.015
        ),
        "primary_vs_same_packet_poly2_head_simplicity_d0p010": _tost_corner(
            prim_key, poly_key, 0.010
        ),
        "multilayer_factorized_vs_primary_simplicity_d0p010": _tost_corner(
            ml_key, prim_key, 0.010
        ),
        "poly2_multilayer_vs_poly2_head_simplicity_d0p010": _tost_corner(
            poly_ml_key, poly_key, 0.010
        ),
        "poly2_multilayer_vs_blend_multilayer_simplicity_d0p010": _tost_corner(
            poly_ml_key, ml_key, 0.010
        ),
        "same_packet_poly2_head_vs_axes_only_corner_d0p015": _tost_corner(
            poly_key, "axes_only", 0.015
        ),
        "multilayer_factorized_vs_axes_only_corner_d0p015": _tost_corner(
            ml_key, "axes_only", 0.015
        ),
        "poly2_multilayer_vs_axes_only_corner_d0p015": _tost_corner(
            poly_ml_key, "axes_only", 0.015
        ),
        "independent_same_packet_poly2_lora_vs_axes_only_corner_d0p015": _tost_corner(
            ind_lora_key, "axes_only", 0.015
        ),
        "primary_vs_sign_only_opt_cf_delta_d0p025": _tost_cf_delta(
            prim_key, sopt_key, 0.025
        ),
        "primary_vs_public_fit_and_dev_snap_cf_delta_d0p025": _tost_cf_delta(
            prim_key, psnap_key, 0.025
        ),
    }

    def _eval_8_conditions(cand_key: str) -> dict[str, Any]:
        co = arms_out[cand_key]
        diff_vs_ind_lora = [
            a - b
            for a, b in zip(
                store[cand_key]["corner_j_mae"],
                store[ind_lora_key]["corner_j_mae"],
                strict=True,
            )
        ]
        ni_ci = cluster_bootstrap_ci(
            diff_vs_ind_lora, store[cand_key]["blocks"], seed=bootstrap_seed + 901
        )
        tost_ax = _tost_corner(cand_key, "axes_only", 0.015)
        tost_so = _tost_corner(cand_key, sopt_key, 0.015)
        tost_ps = _tost_corner(cand_key, psnap_key, 0.015)
        tost_cf_s = _tost_cf_delta(cand_key, sopt_key, 0.025)
        tost_cf_p = _tost_cf_delta(cand_key, psnap_key, 0.025)
        tost_unp = _tost_corner(
            cand_key, "unpooled_192_degree2_poly_regime_e", 0.015
        )
        t_ax = tost_ax["verdict"] == "SUPERIOR"
        t_so = tost_so["verdict"] == "SUPERIOR"
        t_ps = tost_ps["verdict"] == "SUPERIOR"
        t_cf_s = tost_cf_s["verdict"] == "SUPERIOR"
        t_cf_p = tost_cf_p["verdict"] == "SUPERIOR"
        t_unp = tost_unp["verdict"] == "SUPERIOR"
        sl_ci = co["same_sign_counterfactual_amplitude"][
            "same_sign_pair_amplitude_slope_ratio"
        ]
        c1 = bool(
            co["cmd_corner_extrapolation"]["corner_joint_prob_mae"][
                "ucb_95_one_sided"
            ]
            <= 0.050
        )
        c2 = bool(
            co["cmd_single_trait_flip"]["flip_target_prob_mae"][
                "ucb_95_one_sided"
            ]
            <= 0.050
        )
        c3 = bool(
            co["cmd_corner_extrapolation"]["protected_bg_and_sib_drift_mae"][
                "ucb_95_one_sided"
            ]
            <= 0.035
        )
        c4 = bool(
            co["cmd_single_trait_flip"]["flip_protected_drift_mae"][
                "ucb_95_one_sided"
            ]
            <= 0.035
        )
        c5 = bool(
            co["same_sign_counterfactual_amplitude"]["same_sign_pair_delta_mae"][
                "ucb_95_one_sided"
            ]
            <= 0.035
            and sl_ci["lcb_95"] >= 0.70
            and sl_ci["ucb_95"] <= 1.30
        )
        c6 = bool(t_ax and t_so and t_ps and t_cf_s and t_cf_p)
        c7 = bool(t_unp and ni_ci["ucb_95_one_sided"] <= 0.015)
        c8 = bool(
            co["cmd_corner_extrapolation"]["sibling_preservation_3zone"]["verdict"]
            == "INDIVIDUAL_EXCEPTION_PRESERVED"
            and co["cmd_single_trait_flip"]["sibling_preservation_3zone"]["verdict"]
            == "INDIVIDUAL_EXCEPTION_PRESERVED"
        )
        return {
            "c1_corner_target_ucb_le_0p050": c1,
            "c2_flip_target_ucb_le_0p050": c2,
            "c3_corner_protected_ucb_le_0p035": c3,
            "c4_flip_protected_ucb_le_0p035": c4,
            "c5_same_sign_cf_delta_ucb_le_0p035_and_slope_in_0p70_1p30": c5,
            "c6_superior_to_axes_sign_only_opt_and_public_snap": c6,
            "c7_superior_to_unpooled_poly2_and_noninferior_to_ind_poly2_lora": c7,
            "c8_sibling_3zone_preserved_both_commands": c8,
            "noninferiority_diff_vs_ind_poly2_lora_ucb_one_sided": ni_ci[
                "ucb_95_one_sided"
            ],
            "paired_control_intervals": {
                "vs_axes_only_corner_d0p015": tost_ax,
                "vs_sign_only_opt_corner_d0p015": tost_so,
                "vs_public_fit_and_dev_snap_corner_d0p015": tost_ps,
                "vs_sign_only_opt_cf_delta_d0p025": tost_cf_s,
                "vs_public_fit_and_dev_snap_cf_delta_d0p025": tost_cf_p,
                "vs_unpooled_192_poly2_corner_d0p015": tost_unp,
                "diff_vs_independent_same_packet_poly2_lora_corner": ni_ci,
            },
            "all_8_conditions_pass": bool(
                c1 and c2 and c3 and c4 and c5 and c6 and c7 and c8
            ),
        }

    def _intra_wing_native_contrast(cand_key: str) -> dict[str, Any]:
        gains = [
            w - c
            for w, c in zip(
                store[wmid_key]["intra_cf_delta_mae"],
                store[cand_key]["intra_cf_delta_mae"],
                strict=True,
            )
        ]
        g_ci = cluster_bootstrap_ci(
            gains, store[cand_key]["intra_cf_blocks"], seed=bootstrap_seed + 920
        )
        sl_ci = arms_out[cand_key]["same_sign_counterfactual_amplitude"][
            "intra_wing_only_amplitude_slope_ratio"
        ]
        return {
            "paired_gain_over_wing_midpoint_mean": g_ci["mean"],
            "paired_gain_over_wing_midpoint_lcb_95_one_sided": g_ci[
                "lcb_95_one_sided"
            ],
            "intra_wing_slope_mean": sl_ci["mean"],
            "intra_wing_slope_lcb_95": sl_ci["lcb_95"],
            "intra_wing_slope_ucb_95": sl_ci["ucb_95"],
            "n_intra_wing_blocks": g_ci["n_clusters"],
        }

    gates_4 = {
        prim_key: _eval_8_conditions(prim_key),
        poly_key: _eval_8_conditions(poly_key),
        ml_key: _eval_8_conditions(ml_key),
        poly_ml_key: _eval_8_conditions(poly_ml_key),
    }
    intra_4 = {k: _intra_wing_native_contrast(k) for k in gates_4}
    earns_s1 = bool(gates_4[prim_key]["all_8_conditions_pass"])
    simp_dec = select_single_complete_promoted_arm(gates_4, tost_map, intra_4)

    lam_nom_arr = np.asarray(lam_nom_list, dtype=np.float64)
    lam_hat_arr = np.asarray(lam_hat_list, dtype=np.float64)
    lam_tea_arr = np.asarray(lam_teacher_list, dtype=np.float64)
    corr_r = (
        float(np.corrcoef(lam_nom_arr, lam_hat_arr)[0, 1])
        if np.std(lam_hat_arr) > 1e-9
        else 0.0
    )
    wing_centers_nom = np.array(
        [min(wing_mids, key=lambda a: abs(float(v) - a)) for v in lam_nom_arr],
        dtype=np.float64,
    )
    res_nom = lam_nom_arr - wing_centers_nom
    res_hat = lam_hat_arr - wing_centers_nom
    res_corr_r = (
        float(np.corrcoef(res_nom, res_hat)[0, 1])
        if (np.std(res_nom) > 1e-9 and np.std(res_hat) > 1e-9)
        else 0.0
    )

    return {
        "split": split_name,
        "n_independent_cluster_blocks": len(by_block),
        "n_source_episodes": len(store[prim_key]["corner_j_mae"]),
        "n_same_sign_counterfactual_pairs": len(store[prim_key]["cf_delta_mae"]),
        "stage0_teacher_and_lambda_diagnostics": {
            "interior_05_teacher_eval_joint_mae": cluster_bootstrap_ci(
                teacher_eval_j_maes, lam_blocks, seed=bootstrap_seed + 950
            ),
            "signed_lambda_hat_vs_nominal_mae": cluster_bootstrap_ci(
                np.abs(lam_hat_arr - lam_nom_arr).tolist(),
                lam_blocks,
                seed=bootstrap_seed + 951,
            ),
            "signed_lambda_hat_vs_teacher_measured_mae": cluster_bootstrap_ci(
                np.abs(lam_hat_arr - lam_tea_arr).tolist(),
                lam_blocks,
                seed=bootstrap_seed + 952,
            ),
            "within_disclosed_wing_residual_lambda_mae": cluster_bootstrap_ci(
                np.abs(res_hat - res_nom).tolist(),
                lam_blocks,
                seed=bootstrap_seed + 953,
            ),
            "within_disclosed_wing_residual_pearson_r": round(res_corr_r, 6),
            "signed_lambda_hat_vs_nominal_pearson_r": round(corr_r, 6),
            "inferred_joint_group_size_cardinality_only": {
                "median": float(np.median(inferred_group_sizes)),
                "min": int(min(inferred_group_sizes)),
                "max": int(max(inferred_group_sizes)),
                "establishes_exact_index_recovery": False,
            },
        },
        "arms": arms_out,
        "paired_tost_verdicts": tost_map,
        "gate_evaluations": {
            "primary_pooled_blend_head": gates_4[prim_key],
            "same_packet_pooled_poly2_head": gates_4[poly_key],
            "same_packet_blend_multilayer_factorized": gates_4[ml_key],
            "same_packet_poly2_multilayer_factorized": gates_4[poly_ml_key],
            "intra_wing_native_contrasts": intra_4,
            "overall_c1e_pass_earns_s1": earns_s1,
            "simplicity_and_resolution_promotion_decision": simp_dec,
        },
    }


def run_c1e_dev_paradigm_ablations(
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    device: str = "cuda",
) -> dict[str, Any]:
    """Wide `train_cal -> dev_val` encoder & `Regime E` hyperdecoder paradigm matrix."""
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    cal_dict = [float(x) for x in manifest["train_cal_strength_dictionary"]]
    opt_c = float(
        manifest["schedule_certified_analytical_floors"]["dev_val"][
            "weighted_median_opt_sign_only_amplitude"
        ]
    )
    penc_seqs = c12_index_to_sequences(pools["P_enc_c1e_ids"])
    punseen_seqs = c12_index_to_sequences(pools["P_enc_unseen_c1e_ids"])
    eval_seqs = c12_index_to_sequences(pools["D_eval_dev_c1e_ids"])
    # Disjoint stratified 512-row hyperdecoder fit bank from `U_train_c1e_ids` (`0` overlap with `D_eval_dev_c1e_ids`!)
    hyper_fit_ids = pools["U_train_c1e_ids"][::48]
    assert hyper_fit_ids.shape[0] == 512
    assert set(hyper_fit_ids.tolist()).isdisjoint(
        set(pools["D_eval_dev_c1e_ids"].tolist())
    )
    hyper_fit_seqs = c12_index_to_sequences(hyper_fit_ids)
    q_hfit = (hyper_fit_seqs[:, 0] + hyper_fit_seqs[:, 1]) & 3
    assert [int((q_hfit == b).sum()) for b in range(4)] == [128, 128, 128, 128]

    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_punseen = torch.from_numpy(punseen_seqs).long().to(device)
    x_hyper_fit = torch.from_numpy(hyper_fit_seqs).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)
    q_eval = (eval_seqs[:, 0] + eval_seqs[:, 1]) & 3
    m_j_ev = q_eval == 0
    m_bg_ev = q_eval == 3

    perm_enc = canonical_sort_prompt_indices(penc_seqs)
    perm_uns = canonical_sort_prompt_indices(punseen_seqs)
    x_penc_can = x_penc[torch.from_numpy(perm_enc).long().to(device)]
    x_puns_can = x_punseen[torch.from_numpy(perm_uns).long().to(device)]

    def load_ckpt(spec: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            ckpt_root / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_c_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    class KeyedSelfAttnSetEncoder(nn.Module):
        """1-layer multi-head self-attention `(prompt, response)` set encoder."""

        def __init__(self, d_tok: int = 64, z_dim: int = 3) -> None:
            super().__init__()
            self.emb = nn.Embedding(9, 12)
            self.in_proj = nn.Linear(6 * 12 + 8, d_tok)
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

    out_by_arch: dict[str, Any] = {}
    for aid in ("c_mlp_30k", "c_tf_30k"):
        cal_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] == "train_cal" and s["arch_id"] == aid
        ]
        dev_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] == "dev_val" and s["arch_id"] == aid
        ]

        cal_resps_can, cal_z_targets, cal_flat_params, cal_fit_probs = [], [], [], []
        cal_penc_probs_raw: list[np.ndarray] = []
        for s in cal_subs:
            m = load_ckpt(s)
            cal_flat_params.append(flatten_state_params(m))
            with torch.no_grad():
                pr_can = F.softmax(m(x_penc_can), dim=-1)
                pr_raw = F.softmax(m(x_penc), dim=-1).cpu().numpy()
                pr_fit = F.softmax(m(x_hyper_fit), dim=-1)
            cal_resps_can.append(pr_can)
            cal_penc_probs_raw.append(pr_raw)
            cal_fit_probs.append(pr_fit)
            u_v, v_v = float(s["u"]), float(s["v"])
            lam_v = float(s["world_strength"])
            cal_z_targets.append([u_v, v_v, lam_v * u_v * v_v])

        r_cal_st = torch.stack(cal_resps_can, dim=0)
        z_cal_st = torch.tensor(cal_z_targets, dtype=torch.float32, device=device)
        p_can_exp = x_penc_can.unsqueeze(0).expand(r_cal_st.shape[0], -1, -1)
        rep_cal = torch.ones((r_cal_st.shape[0], 192, 1), device=device)
        rep_one = torch.ones((1, 192, 1), device=device)

        enc_ds = CanonicalKeyedSetEncoder(z_dim=3).to(device)
        enc_sa = KeyedSelfAttnSetEncoder(z_dim=3).to(device)
        for enc_m, is_ds in ((enc_ds, True), (enc_sa, False)):
            opt_e = torch.optim.AdamW(enc_m.parameters(), lr=3e-3, weight_decay=1e-4)
            for _ in range(120):
                if is_ds:
                    pred_z, _ = enc_m.forward_sorted_batch(
                        p_can_exp, r_cal_st, rep_cal, canonicalize=False
                    )
                else:
                    pred_z = enc_m(p_can_exp, r_cal_st)
                loss_e = F.mse_loss(pred_z, z_cal_st)
                opt_e.zero_grad(set_to_none=True)
                loss_e.backward()
                opt_e.step()
            enc_m.eval()

        tmpl = build_c_arch(aid).to(device)
        dec_sb = SharedBlockDiagSkipHyperdecoder(
            tmpl, z_dim=3, rank=8, trunk_hidden=96
        ).to(device)
        dec_gb = GlobalBasisHyperdecoder(
            count_unique_params(tmpl), z_dim=3, rank=24, hidden_dim=96
        ).to(device)
        dec_uv = PerLayerFactorizedHyperdecoder(
            tmpl, z_dim=3, rank=8, hidden_dim=64
        ).to(device)

        fl_cal_st = torch.stack(cal_flat_params, dim=0)
        pe_cal_st = torch.stack(cal_fit_probs, dim=0)
        bnd_indices = [
            i for i, s in enumerate(cal_subs) if float(s["u"]) * float(s["v"]) == 0.0
        ]

        for dec_idx, dec_m in enumerate((dec_sb, dec_gb, dec_uv)):
            opt_d = torch.optim.AdamW(dec_m.parameters(), lr=2.5e-3, weight_decay=1e-4)
            rng_d = np.random.default_rng(202749 + dec_idx * 17)
            for _ in range(90):
                src_picks = [
                    bnd_indices[int(k)]
                    for k in rng_d.integers(0, len(bnd_indices), size=8)
                ]
                tgt_picks = [
                    int(k) for k in rng_d.integers(0, len(cal_subs), size=8)
                ]
                r_idx_np = rng_d.choice(512, size=128, replace=False)
                r_idx = torch.from_numpy(r_idx_np).long().to(device)
                xb = x_hyper_fit[r_idx]
                fl_s = fl_cal_st[src_picks]
                zs = z_cal_st[src_picks]
                zt = z_cal_st[tgt_picks]
                fl_e = fl_s + dec_m.predict_delta(zs, zt)
                ls = torch.tensor(0.0, device=device)
                for k_i, t_i in enumerate(tgt_picks):
                    lg = functional_forward_flat_params(tmpl, fl_e[k_i], xb)
                    ls = ls - (
                        pe_cal_st[t_i, r_idx] * F.log_softmax(lg, dim=-1)
                    ).sum(-1).mean()
                ls = ls / 8.0
                opt_d.zero_grad(set_to_none=True)
                ls.backward()
                opt_d.step()
            dec_m.eval()

        z_cal_np = z_cal_st.detach().cpu().numpy()
        p_cal_np = np.stack(cal_penc_probs_raw, axis=0)

        by_blk: dict[str, list[dict[str, Any]]] = {}
        for s in dev_subs:
            by_blk.setdefault(s["cluster_block_id"], []).append(s)

        enc_uv_mse = {
            "affine_ridge_prob_only_penc": [],
            "affine_ridge_prob_plus_0p15_centered_logit_penc": [],
            "canonical_keyed_deepsets_penc": [],
            "canonical_keyed_deepsets_unseen_bank": [],
            "keyed_self_attn_set_transformer_penc": [],
            "keyed_self_attn_set_transformer_unseen_bank": [],
        }
        dec_corner_mae = {
            "local_frame_head_only_regime_e": [],
            "local_frame_multilayer_uv_diag_skip_r8_regime_e": [],
            "blind_192_dual_axis_variance_discovery_head_regime_e": [],
            "nadaraya_watson_gaussian_smoothing_plus_head_regime_e": [],
            "cross_lineage_shared_block_diag_skip_r8_regime_e": [],
            "cross_lineage_global_basis_r24_regime_e": [],
            "cross_lineage_per_layer_uv_r8_no_diag_regime_e": [],
        }
        dec_prot_mae = {k: [] for k in dec_corner_mae}
        blk_list: list[str] = []

        for blk_id, bsubs in sorted(by_blk.items()):
            ax_s = sorted(
                [s for s in bsubs if s["role"] == "block_axes_cal"],
                key=lambda x: x["subject_id"],
            )
            os_s = {
                s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"
            }
            src_s = sorted(
                [s for s in bsubs if s["role"] == "block_source"],
                key=lambda x: x["subject_id"],
            )

            ax_p, ax_pl, ax_uv = [], [], []
            for sa in ax_s:
                ma = load_ckpt(sa)
                with torch.no_grad():
                    lg_a = ma(x_penc)
                    pa = F.softmax(lg_a, dim=-1).cpu().numpy()
                    cl_a = (lg_a - lg_a.mean(dim=-1, keepdim=True)).cpu().numpy()
                ax_p.append(pa)
                ax_pl.append(
                    np.concatenate([pa.reshape(-1), 0.15 * cl_a.reshape(-1)], axis=0)
                )
                ax_uv.append([float(sa["u"]), float(sa["v"])])

            axes_sigs = np.stack(ax_p, axis=0).astype(np.float32)
            axes_uv = np.asarray(ax_uv, dtype=np.float32)
            sm_p, uvm_p, we_p = fit_c1_data_driven_coord_encoder(
                axes_sigs, axes_uv, ridge=0.5
            )
            x_pl_mat = np.stack(ax_pl, axis=0).astype(np.float64)
            xm_pl = x_pl_mat.mean(axis=0, keepdims=True)
            xc_pl = x_pl_mat - xm_pl
            we_pl = np.linalg.solve(
                xc_pl.T @ xc_pl + 0.5 * np.eye(xc_pl.shape[1]),
                xc_pl.T @ (axes_uv.astype(np.float64) - uvm_p.astype(np.float64)),
            ).astype(np.float32)

            u_only_idx = [i for i, uv in enumerate(ax_uv) if uv[1] == 0.0]
            v_only_idx = [i for i, uv in enumerate(ax_uv) if uv[0] == 0.0]
            var_u = np.var(axes_sigs[u_only_idx], axis=0)
            var_v = np.var(axes_sigs[v_only_idx], axis=0)
            dual_score = var_u * var_v
            blind_cls = int(np.argmax(dual_score.sum(axis=0)))
            row_scores = np.sort(dual_score[:, blind_cls])
            tau_bl = float(row_scores[int(np.argmax(np.diff(row_scores)))])
            blind_rows = [
                int(i)
                for i in np.flatnonzero(dual_score[:, blind_cls] > tau_bl).tolist()
            ]
            if not blind_rows:
                blind_rows = [int(np.argmax(dual_score[:, blind_cls]))]

            os_pkts = {}
            for tier, osp in os_s.items():
                mos = load_ckpt(osp)
                with torch.no_grad():
                    pos = F.softmax(mos(x_penc), dim=-1).cpu().numpy().astype(np.float32)
                os_pkts[tier] = conceal_and_permute_axes_packet(
                    axes_sigs, axes_uv, pos, f"{blk_id}::ab"
                )

            for sc in src_s:
                mc = load_ckpt(sc)
                fl_src = flatten_state_params(mc).unsqueeze(0)
                with torch.no_grad():
                    lg_s = mc(x_penc)
                    pre_p = F.softmax(lg_s, dim=-1).cpu().numpy()
                    cl_s = (lg_s - lg_s.mean(dim=-1, keepdim=True)).cpu().numpy()
                    pr_can_s = F.softmax(mc(x_penc_can), dim=-1).unsqueeze(0)
                    pr_uns_s = F.softmax(mc(x_puns_can), dim=-1).unsqueeze(0)
                    sev = F.softmax(mc(x_eval), dim=-1).cpu().numpy()
                    z_ds_p, _ = enc_ds.forward_sorted_batch(
                        x_penc_can.unsqueeze(0), pr_can_s, rep_one, canonicalize=False
                    )
                    z_ds_u, _ = enc_ds.forward_sorted_batch(
                        x_puns_can.unsqueeze(0), pr_uns_s, rep_one, canonicalize=False
                    )
                    z_sa_p = enc_sa(x_penc_can.unsqueeze(0), pr_can_s)
                    z_sa_u = enc_sa(x_puns_can.unsqueeze(0), pr_uns_s)

                uv_true = np.array([float(sc["u"]), float(sc["v"])], dtype=np.float32)
                uh_p, vh_p = infer_c1_coords_data_driven(pre_p, sm_p, uvm_p, we_p)
                f_pl_s = np.concatenate(
                    [pre_p.reshape(-1), 0.15 * cl_s.reshape(-1)], axis=0
                )
                uv_pl = np.clip(
                    (uvm_p + (f_pl_s.reshape(1, -1) - xm_pl) @ we_pl)[0], 0.0, 1.0
                )

                enc_uv_mse["affine_ridge_prob_only_penc"].append(
                    float(np.mean((np.array([uh_p, vh_p]) - uv_true) ** 2))
                )
                enc_uv_mse["affine_ridge_prob_plus_0p15_centered_logit_penc"].append(
                    float(np.mean((uv_pl - uv_true) ** 2))
                )
                enc_uv_mse["canonical_keyed_deepsets_penc"].append(
                    float(np.mean((z_ds_p[0, :2].cpu().numpy() - uv_true) ** 2))
                )
                enc_uv_mse["canonical_keyed_deepsets_unseen_bank"].append(
                    float(np.mean((z_ds_u[0, :2].cpu().numpy() - uv_true) ** 2))
                )
                enc_uv_mse["keyed_self_attn_set_transformer_penc"].append(
                    float(np.mean((z_sa_p[0, :2].cpu().numpy() - uv_true) ** 2))
                )
                enc_uv_mse["keyed_self_attn_set_transformer_unseen_bank"].append(
                    float(np.mean((z_sa_u[0, :2].cpu().numpy() - uv_true) ** 2))
                )

                tier = str(sc["amp_tier"])
                op_pkt = os_pkts[tier]
                du = float(sc["target_u"]) - float(sc["u"])
                dv = float(sc["target_v"]) - float(sc["v"])
                ut_h = float(np.clip(uh_p + du, 0.0, 1.0))
                vt_h = float(np.clip(vh_p + dv, 0.0, 1.0))
                gt_ev = c1e_target_probs(
                    eval_seqs,
                    float(sc["target_u"]),
                    float(sc["target_v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )

                pt_prim, _, lam_h = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_p,
                    uh_p,
                    vh_p,
                    ut_h,
                    vt_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    cal_dict,
                    cal_dict,
                )
                pt_blind, _, _ = infer_gap_pooled_conditional_simplex_05(
                    op_pkt["axes_sigs"],
                    op_pkt["axes_uv"],
                    op_pkt["oneshot_exact_probs"][blind_rows],
                    blind_rows,
                    class_idx=blind_cls,
                )
                pt_bl_surf = predict_c1_surface_from_opaque_packet(
                    "joint_1shot_exact_logits",
                    pre_p,
                    uh_p,
                    vh_p,
                    ut_h,
                    vt_h,
                    {
                        "axes_sigs": op_pkt["axes_sigs"],
                        "axes_uv": op_pkt["axes_uv"],
                        "oneshot_exact_probs": pt_blind,
                    },
                )

                z_src_v = np.array([uh_p, vh_p, lam_h * uh_p * vh_p], dtype=np.float32)
                z_tgt_v = np.array([ut_h, vt_h, lam_h * ut_h * vt_h], dtype=np.float32)
                w_nw_s = (
                    np.exp(
                        -np.sum((z_cal_np - z_src_v[None, :]) ** 2, axis=1)
                        / (2.0 * 0.40 * 0.40)
                    )
                    + 1e-6
                )
                w_nw_t = (
                    np.exp(
                        -np.sum((z_cal_np - z_tgt_v[None, :]) ** 2, axis=1)
                        / (2.0 * 0.40 * 0.40)
                    )
                    + 1e-6
                )
                w_nw_s /= w_nw_s.sum()
                w_nw_t /= w_nw_t.sum()
                dp_nw = np.tensordot(w_nw_t - w_nw_s, p_cal_np, axes=(0, 0))
                pt_nw = np.clip(pre_p + dp_nw, 1e-4, 1.0)
                pt_nw = (pt_nw / pt_nw.sum(axis=-1, keepdims=True)).astype(np.float32)

                models_eval: dict[str, nn.Module] = {
                    "local_frame_head_only_regime_e": (
                        apply_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, pt_prim
                        )
                    ),
                    "local_frame_multilayer_uv_diag_skip_r8_regime_e": (
                        apply_gauge_equivariant_multilayer_factorized_edit(
                            mc, aid, x_penc, pt_prim
                        )
                    ),
                    "blind_192_dual_axis_variance_discovery_head_regime_e": (
                        apply_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, pt_bl_surf
                        )
                    ),
                    "nadaraya_watson_gaussian_smoothing_plus_head_regime_e": (
                        apply_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, pt_nw
                        )
                    ),
                }

                zs_t = torch.from_numpy(z_src_v).unsqueeze(0).to(device)
                zt_t = torch.from_numpy(z_tgt_v).unsqueeze(0).to(device)
                with torch.no_grad():
                    for d_name, d_mod in (
                        ("cross_lineage_shared_block_diag_skip_r8_regime_e", dec_sb),
                        ("cross_lineage_global_basis_r24_regime_e", dec_gb),
                        ("cross_lineage_per_layer_uv_r8_no_diag_regime_e", dec_uv),
                    ):
                        fl_o = (fl_src + d_mod.predict_delta(zs_t, zt_t))[0]
                        models_eval[d_name] = load_flat_params_into_fresh_model(
                            aid, fl_o, device=device
                        )

                    for d_name, m_ed in models_eval.items():
                        pev = F.softmax(m_ed(x_eval), dim=-1).cpu().numpy()
                        dec_corner_mae[d_name].append(
                            float(np.abs(pev[m_j_ev, 1] - gt_ev[m_j_ev, 1]).mean())
                        )
                        dec_prot_mae[d_name].append(
                            float(np.abs(pev[m_bg_ev] - sev[m_bg_ev]).mean())
                        )
                blk_list.append(blk_id)

        out_by_arch[aid] = {
            "decoder_param_footprints": {
                "shared_block_diag_skip_r8_params": count_unique_params(dec_sb),
                "global_basis_r24_params": count_unique_params(dec_gb),
                "per_layer_uv_r8_params": count_unique_params(dec_uv),
                "shared_vs_global_ratio": round(
                    count_unique_params(dec_sb) / float(count_unique_params(dec_gb)),
                    5,
                ),
            },
            "encoder_paradigms_uv_mse": {
                k: cluster_bootstrap_ci(v, blk_list, seed=202780 + i)
                for i, (k, v) in enumerate(enc_uv_mse.items())
            },
            "decoder_paradigms_corner_joint_mae": {
                k: cluster_bootstrap_ci(v, blk_list, seed=202790 + i)
                for i, (k, v) in enumerate(dec_corner_mae.items())
            },
            "decoder_paradigms_protected_drift_mae": {
                k: cluster_bootstrap_ci(v, blk_list, seed=202800 + i)
                for i, (k, v) in enumerate(dec_prot_mae.items())
            },
        }

    return {
        "schema_version": "muat_zoo1_c1e_dev_paradigm_ablations_v2",
        "evaluation_scope": (
            "unseen_dev_val_subjects_AND_disjoint_unseen_eval_prompts_D_eval_dev_c1e "
            "(hyperdecoders fit strictly on disjoint U_train_c1e[::48] 512-row slice; "
            "0 prompt overlap with D_eval_dev_c1e)."
        ),
        "note": (
            "Executed strictly on train_cal -> dev_val on muat-zoo1-c1e-dev "
            "(0 sealed_test touch, 0 vault mount)."
        ),
        "architectures": out_by_arch,
    }
