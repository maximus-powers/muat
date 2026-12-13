"""Zoo-1 C1-R (~30K) Independent-Block Pooled Conditional-Simplex Replication Module.

The replication uses independent blocks and a pooled estimator.
- Fresh `master_seed = 20270315` row pools (`U_train`, `X_qc`, shuffled `P_enc_c1r` with
  `32` disclosed diagnostic indices & class coordinate `1`, shuffled `P_opt_192_c1r`,
  `D_eval_dev_c1r`, and `32,768`-row untouched `escrow_candidate_reserve_c1r`).
- Strictly block-independent `cluster_block_id` manifest (`8` `dev_val` blocks = `120`
  slots / `104` unique ckpts; `16` `sealed_test` blocks = `240` slots / `208` unique
  ckpts) where zero teachers, calibration packets, or `512`-draw samples are shared
  across blocks.
- Frozen `sampled512_conditional_simplex_pooled` primary compiler + separately labeled
  `exact_logit_conditional_simplex_pooled` control + all 7 paired baselines.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from model_zoo.dataset_generation.zoo1_c_compilers import (
    apply_gauge_equivariant_native_head_edit,
    fit_c1_data_driven_coord_encoder,
    infer_c1_coords_data_driven,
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
    build_c_arch,
    c1_target_probs,
    c12_index_to_sequences,
    count_unique_params,
    generate_c12_row_pools,
    sha256_array,
    sha256_canonical_json,
)

C1R_MASTER_SEED = 20270315
C1R_RULE_VERSION = "muat_m6_02a_c1r_independent_block_v1"
C1R_DISCLOSED_CLASS_IDX = 1

BOUNDARY_AXES_GRID_9: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.25, 0.0),
    (0.5, 0.0),
    (0.75, 0.0),
    (1.0, 0.0),
    (0.0, 0.25),
    (0.0, 0.5),
    (0.0, 0.75),
    (0.0, 1.0),
)

WITHHELD_CORNERS_4: tuple[tuple[float, float], ...] = (
    (0.75, 0.75),
    (0.75, 1.0),
    (1.0, 0.75),
    (1.0, 1.0),
)

BOUNDARY_SOURCES_4: tuple[tuple[float, float], ...] = (
    (0.0, 0.75),
    (0.75, 0.0),
    (0.0, 1.0),
    (1.0, 0.0),
)


def generate_c1r_row_pools(master_seed: int = C1R_MASTER_SEED) -> dict[str, Any]:
    """Generate fresh disjoint `{0..7}^6` pools excluding ALL prior `M6-02A` C12 banks."""
    prior_m602a = generate_c12_row_pools(master_seed=20261220)
    prior_named_pools: dict[str, set[int]] = {
        k: set(np.asarray(v, dtype=np.int64).tolist())
        for k, v in sorted(prior_m602a.items())
        if k.endswith("_ids")
    }
    assert "escrow_candidate_reserve_ids" in prior_named_pools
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
        # Need 6144 + 512 + 48 + 48 + 768 + 8192 = 15712 <= ~51700 untouched rows/bucket
        assert b_ids.shape[0] >= 15712, f"Bucket {b} untouched count {b_ids.shape[0]} < 15712"
        buckets.append(b_ids)

    # Disjoint per-bucket slices (sum = 6144+512+48+48+768+8192 = 15712/bucket = 62848 total)
    u_train = np.concatenate([bk[:6144] for bk in buckets], axis=0)
    x_qc = np.concatenate([bk[6144:6656] for bk in buckets], axis=0)
    penc_raw = np.concatenate([bk[6656:6704] for bk in buckets], axis=0)
    popt_raw = np.concatenate([bk[6704:6752] for bk in buckets], axis=0)
    d_eval_dev = np.concatenate([bk[6752:7520] for bk in buckets], axis=0)
    escrow_res = np.concatenate([bk[7520:15712] for bk in buckets], axis=0)

    # Shuffle P_enc and P_opt deterministically so row index carries 0 q_mod order leak!
    rng_shuf = np.random.default_rng(master_seed + 77)
    penc_perm = rng_shuf.permutation(192)
    penc_ids = penc_raw[penc_perm]
    popt_ids = popt_raw[rng_shuf.permutation(192)]

    penc_seqs = c12_index_to_sequences(penc_ids)
    penc_q = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
    q0_positions = np.flatnonzero(penc_q == 0)
    assert q0_positions.shape[0] == 48
    # Disclose fixed deterministic 32-element subset; leave 16 q_mod==0 rows unlabeled!
    rng_diag = np.random.default_rng(master_seed + 199)
    chosen_32 = np.sort(rng_diag.choice(q0_positions, size=32, replace=False))
    diag32_indices = [int(i) for i in chosen_32.tolist()]

    # Verify strict pairwise disjointness across all 6 C1-R pools AND 0 overlap with M6-02A!
    named_c1r = {
        "U_train_ids": u_train,
        "X_qc_ids": x_qc,
        "P_enc_c1r_ids": penc_ids,
        "P_opt_192_c1r_ids": popt_ids,
        "D_eval_dev_c1r_ids": d_eval_dev,
        "escrow_candidate_reserve_c1r_ids": escrow_res,
    }
    pools_list = list(named_c1r.values())
    total_len = sum(int(arr.shape[0]) for arr in pools_list)
    new_union_set = set(np.concatenate(pools_list, axis=0).tolist())
    assert total_len == len(new_union_set), "Pool overlap detected in C1-R!"
    for new_name, new_arr in named_c1r.items():
        ns = set(new_arr.tolist())
        for old_name, old_set in prior_named_pools.items():
            ov = len(ns & old_set)
            assert ov == 0, f"Cross-generation overlap {ov} between {new_name} and {old_name}!"

    return {
        "master_seed": master_seed,
        "excluded_prior_m602a_named_pools_count": len(prior_named_pools),
        "excluded_prior_m602a_union_rows": len(prior_union),
        "available_untouched_per_qmod_bucket": available_per_bucket,
        "U_train_ids": u_train,
        "X_qc_ids": x_qc,
        "P_enc_c1r_ids": penc_ids,
        "P_opt_192_c1r_ids": popt_ids,
        "D_eval_dev_c1r_ids": d_eval_dev,
        "escrow_candidate_reserve_c1r_ids": escrow_res,
        "disclosed_diag32_indices": diag32_indices,
        "disclosed_class_idx": C1R_DISCLOSED_CLASS_IDX,
        "pool_digests": {
            "U_train_sha256": sha256_array(u_train),
            "X_qc_sha256": sha256_array(x_qc),
            "P_enc_c1r_sha256": sha256_array(penc_ids),
            "P_opt_192_c1r_sha256": sha256_array(popt_ids),
            "D_eval_dev_c1r_sha256": sha256_array(d_eval_dev),
            "escrow_candidate_reserve_c1r_sha256": sha256_array(escrow_res),
        },
    }


def build_c1r_manifest(master_seed: int = C1R_MASTER_SEED) -> dict[str, Any]:
    """Build deterministic `360`-slot (`312` unique ckpt) block-independent manifest."""
    pools = generate_c1r_row_pools(master_seed=master_seed)
    param_counts = {
        aid: count_unique_params(build_c_arch(aid))
        for aid in ("c_mlp_30k", "c_tf_30k")
    }

    subjects: list[dict[str, Any]] = []
    block_summaries: list[dict[str, Any]] = []

    split_configs = [
        ("dev_val", 4, 710_000, 910_000),
        ("sealed_test", 8, 810_000, 960_000),
    ]

    for split_name, blocks_per_arch, base_lineage_seed, base_draw_seed in split_configs:
        b_global = 0
        for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
            for b_local in range(blocks_per_arch):
                block_id = f"c1r_{split_name}_{arch_id}_blk{b_local:02d}"
                seed_base = (
                    base_lineage_seed + arch_idx * 50_000 + b_local * 1_000
                )
                draw_base = base_draw_seed + arch_idx * 10_000 + b_local * 100

                # 1. 9 block-specific boundary-axes teachers (`u*v == 0`)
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
                            "world_sign": 1.0,
                            "sib_id": 0,
                            "lineage_seed": seed_base + ax_i,
                        }
                    )

                # 2. 2 block-specific `(0.5, 0.5)` 1-shot teachers (`W+` & `W-`)
                for w_i, (w_tag, w_sign) in enumerate((("Wplus", 1.0), ("Wminus", -1.0))):
                    subjects.append(
                        {
                            "subject_id": f"{block_id}_oneshot05_{w_tag}",
                            "split": split_name,
                            "cluster_block_id": block_id,
                            "arch_id": arch_id,
                            "role": "block_oneshot_05_05",
                            "u": 0.5,
                            "v": 0.5,
                            "world_sign": float(w_sign),
                            "sib_id": 0,
                            "lineage_seed": seed_base + 50 + w_i,
                            "sample512_seed": draw_base + w_i,
                        }
                    )

                # 3. 4 source episodes (`(W+, W-) x (sib_a, sib_b)` sharing 2 boundary ckpts)
                ut, vt = WITHHELD_CORNERS_4[b_local % 4]
                us, vs = BOUNDARY_SOURCES_4[b_local % 4]
                sib_a = (2 * b_local) % 4
                sib_b = (2 * b_local + 1) % 4
                if us == 0.0:
                    flip_ut, flip_vt = 0.75, float(vs)
                    flip_hold_is_v = True
                else:
                    flip_ut, flip_vt = float(us), 0.75
                    flip_hold_is_v = False

                for w_tag, w_sign in (("Wplus", 1.0), ("Wminus", -1.0)):
                    twin_pair_id = f"{block_id}_srcpair_{w_tag}"
                    for sib_k, sib_val in enumerate((sib_a, sib_b)):
                        # Boundary `us * vs == 0` sources share lineage+gauge seed across
                        # W+ and W- so matched-seed boundary sources are bit-identical!
                        subjects.append(
                            {
                                "subject_id": f"{block_id}_src_{w_tag}_s{sib_k}",
                                "split": split_name,
                                "cluster_block_id": block_id,
                                "twin_pair_id": twin_pair_id,
                                "arch_id": arch_id,
                                "role": "block_source",
                                "u": float(us),
                                "v": float(vs),
                                "target_u": float(ut),
                                "target_v": float(vt),
                                "flip_target_u": float(flip_ut),
                                "flip_target_v": float(flip_vt),
                                "flip_hold_is_v": bool(flip_hold_is_v),
                                "world_sign": float(w_sign),
                                "sib_id": int(sib_val),
                                "lineage_seed": seed_base + 100 + sib_k,
                            }
                        )

                block_summaries.append(
                    {
                        "cluster_block_id": block_id,
                        "split": split_name,
                        "arch_id": arch_id,
                        "source_uv": [float(us), float(vs)],
                        "target_corner_uv": [float(ut), float(vt)],
                        "sib_pair": [int(sib_a), int(sib_b)],
                        "sample512_seeds": [draw_base, draw_base + 1],
                    }
                )
                b_global += 1

    body = {
        "schema_version": "muat_zoo1_c1r_manifest_v1",
        "rule_version": C1R_RULE_VERSION,
        "master_seed": master_seed,
        "verified_unique_param_counts": param_counts,
        "disclosed_diag32_indices": pools["disclosed_diag32_indices"],
        "disclosed_class_idx": pools["disclosed_class_idx"],
        "pool_digests": pools["pool_digests"],
        "counts": {
            "total_slots": len(subjects),
            "dev_val_slots": sum(1 for s in subjects if s["split"] == "dev_val"),
            "dev_val_unique_checkpoints": 104,
            "sealed_test_slots": sum(1 for s in subjects if s["split"] == "sealed_test"),
            "sealed_test_unique_checkpoints": 208,
            "dev_val_independent_blocks": 8,
            "sealed_test_independent_blocks": 16,
            "dev_val_source_episodes": 32,
            "sealed_test_source_episodes": 64,
            "u_train_rows": int(pools["U_train_ids"].shape[0]),
            "x_qc_rows": int(pools["X_qc_ids"].shape[0]),
            "d_eval_dev_rows": int(pools["D_eval_dev_c1r_ids"].shape[0]),
            "escrow_candidate_reserve_rows": int(
                pools["escrow_candidate_reserve_c1r_ids"].shape[0]
            ),
            "excluded_prior_m602a_named_pools": pools[
                "excluded_prior_m602a_named_pools_count"
            ],
            "excluded_prior_m602a_union_rows": pools[
                "excluded_prior_m602a_union_rows"
            ],
        },
        "independent_blocks": block_summaries,
        "subjects": subjects,
    }
    body["manifest_sha256"] = sha256_canonical_json(body)
    return body


def compute_c1r_axes_05_center(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
) -> np.ndarray:
    """Fit `X = [1, u, v, u^2, v^2]` on boundary axes -> `(0.5, 0.5)` center `mu`."""
    u_a = axes_uv[:, 0].astype(np.float64)
    v_a = axes_uv[:, 1].astype(np.float64)
    phi_ax = np.stack([np.ones_like(u_a), u_a, v_a, u_a**2, v_a**2], axis=1)
    y_ax = axes_sigs.reshape(axes_sigs.shape[0], -1).astype(np.float64)
    w_ax = np.linalg.solve(phi_ax.T @ phi_ax + 1e-3 * np.eye(5), phi_ax.T @ y_ax)
    mu = (
        np.array([1.0, 0.5, 0.5, 0.25, 0.25], dtype=np.float64) @ w_ax
    ).reshape(192, 8)
    mu = np.clip(mu, 1e-4, 1.0)
    mu /= mu.sum(axis=-1, keepdims=True)
    return mu


def infer_gap_pooled_conditional_simplex_05(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    diag32_obs_probs: np.ndarray,
    diag32_indices: list[int],
    class_idx: int = C1R_DISCLOSED_CLASS_IDX,
) -> tuple[np.ndarray, list[int], float]:
    """Estimate the conditional simplex at `(0.5, 0.5)` by pooling across boundary axes.

    1. Fits `X = [1, u, v, u^2, v^2]` on boundary axes via `(X^T X + 0.001 I)^{-1} X^T Y`
       at `(0.5, 0.5)` in probability space, clips `[1e-4, 1]`, and normalizes each row (`mu`).
    2. For each of 192 rows `j`, sets `d_j = mean_over_axis_models[(Y_{axis,j,1} -
       median_{i in I} Y_{axis,i,1})^2]`, sorts `d` across all 192 rows (`0` hard-coded 48!),
       and takes `tau` at the lower endpoint of its largest consecutive gap (first on ties).
    3. On `d_j <= tau`, replaces `mu_{j,1}` with the mean observed class-1 mass over `I`
       and multiplies every other `mu_{j,c}` by `(1 - new) / (1 - old)`.
    """
    assert axes_sigs.ndim == 3 and axes_sigs.shape[1:] == (192, 8)
    assert diag32_obs_probs.shape == (len(diag32_indices), 8)

    mu = compute_c1r_axes_05_center(axes_sigs, axes_uv)

    cls_ax = axes_sigs[:, :, class_idx].astype(np.float64)  # (N_ax, 192)
    med_vec = np.median(cls_ax[:, diag32_indices], axis=1, keepdims=True)  # (N_ax, 1)
    dists = np.mean((cls_ax - med_vec) ** 2, axis=0)  # (192,)
    s_dists = np.sort(dists)
    gaps = np.diff(s_dists)  # all 191 consecutive gaps, no hard-coded bounds!
    gap_idx = int(np.argmax(gaps))  # first on ties, deterministic
    tau = float(s_dists[gap_idx])
    group_mask = dists <= tau
    group_rows = [int(i) for i in np.flatnonzero(group_mask).tolist()]

    p1_new = float(np.clip(np.mean(diag32_obs_probs[:, class_idx]), 1e-4, 1.0 - 1e-4))
    pooled_05 = mu.copy()
    other_cols = [c for c in range(8) if c != class_idx]
    for r_i in group_rows:
        p1_old = float(pooled_05[r_i, class_idx])
        denom = max(1.0 - p1_old, 1e-8)
        scale = (1.0 - p1_new) / denom
        pooled_05[r_i, other_cols] = pooled_05[r_i, other_cols] * scale
        pooled_05[r_i, class_idx] = p1_new
        pooled_05[r_i] /= pooled_05[r_i].sum()

    return pooled_05.astype(np.float32), group_rows, p1_new


def predict_c1r_arm_penc_probs(
    arm_name: str,
    src_penc_probs: np.ndarray,
    u_src_hat: float,
    v_src_hat: float,
    u_tgt: float,
    v_tgt: float,
    opaque_block_packet: dict[str, Any],
    diag32_indices: list[int],
) -> tuple[np.ndarray, int]:
    """Predict `(192, 8)` target `P_enc` distribution for a `C1-R` arm."""
    axes_sigs = opaque_block_packet["axes_sigs"]
    axes_uv = opaque_block_packet["axes_uv"]

    if arm_name == "sampled512_conditional_simplex_pooled":
        # Reads ONLY `diag32_sampled512_probs` (`(32, 8)`): 0 exact-logit access!
        # Routes `pooled_05` through `joint_1shot_exact_logits` (`0.75` prob-shift +
        # `0.25` log-shift blend), keeping `degree2_tensor_poly_1shot` separate!
        pooled_05, grp, _ = infer_gap_pooled_conditional_simplex_05(
            axes_sigs,
            axes_uv,
            opaque_block_packet["diag32_sampled512_probs"],
            diag32_indices,
        )
        pkt_p = {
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
                pkt_p,
            ),
            len(grp),
        )

    if arm_name == "exact_logit_conditional_simplex_pooled":
        exact_32 = opaque_block_packet["oneshot_exact_probs"][diag32_indices]
        pooled_05, grp, _ = infer_gap_pooled_conditional_simplex_05(
            axes_sigs, axes_uv, exact_32, diag32_indices
        )
        pkt_e = {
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
                pkt_e,
            ),
            len(grp),
        )

    if arm_name == "unpooled_joint_1shot_sampled512":
        unp_512 = compute_c1r_axes_05_center(axes_sigs, axes_uv).astype(np.float32)
        unp_512[diag32_indices] = opaque_block_packet["diag32_sampled512_probs"]
        pkt_u = {
            "axes_sigs": axes_sigs,
            "axes_uv": axes_uv,
            "oneshot_sampled512_probs": unp_512,
        }
        return (
            predict_c1_surface_from_opaque_packet(
                "joint_1shot_sampled512",
                src_penc_probs,
                u_src_hat,
                v_src_hat,
                u_tgt,
                v_tgt,
                pkt_u,
            ),
            len(diag32_indices),
        )

    map_other = {
        "unpooled_joint_1shot_exact_logits": "joint_1shot_exact_logits",
        "degree2_tensor_poly_1shot": "degree2_tensor_poly_1shot",
        "axes_only": "axes_only",
    }
    return (
        predict_c1_surface_from_opaque_packet(
            map_other[arm_name],
            src_penc_probs,
            u_src_hat,
            v_src_hat,
            u_tgt,
            v_tgt,
            opaque_block_packet,
        ),
        0,
    )


def score_c1r_on_split(
    split_name: str,
    manifest: dict[str, Any],
    ckpt_root: Path,
    pools: dict[str, Any],
    eval_seqs: np.ndarray,
    device: str = "cuda",
    bootstrap_seed: int = 20270333,
) -> dict[str, Any]:
    """Evaluate all 9 registered `C1-R` arms clustered strictly by `cluster_block_id`."""
    assert split_name in ("dev_val", "sealed_test")
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    penc_seqs = c12_index_to_sequences(pools["P_enc_c1r_ids"])
    popt_seqs = c12_index_to_sequences(pools["P_opt_192_c1r_ids"])
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_popt = torch.from_numpy(popt_seqs).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)

    q_popt = (popt_seqs[:, 0] + popt_seqs[:, 1]) & 3
    q_eval = (eval_seqs[:, 0] + eval_seqs[:, 1]) & 3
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

    arms = (
        "sampled512_conditional_simplex_pooled",
        "exact_logit_conditional_simplex_pooled",
        "unpooled_joint_1shot_sampled512",
        "unpooled_joint_1shot_exact_logits",
        "degree2_tensor_poly_1shot",
        "axes_only",
        "unedited_source_identity_control",
        "direct_192_source_preserving_merged_lora_r4",
        "direct_192_source_preserving_adamw",
    )
    store: dict[str, dict[str, list[Any]]] = {
        a: {
            "corner_j_mae": [],
            "corner_prot_mae": [],
            "flip_t_mae": [],
            "flip_prot_mae": [],
            "blocks": [],
            "wplus_c": [],
            "wminus_c": [],
            "corner_pairs": [],
            "flip_pairs": [],
        }
        for a in arms
    }
    src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pair_blocks: list[str] = []
    inferred_group_sizes: list[int] = []
    pooled_sign_hits = 0
    pooled_sign_total = 0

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
            ("Wplus" if s["world_sign"] > 0 else "Wminus"): s
            for s in bsubs
            if s["role"] == "block_oneshot_05_05"
        }
        src_specs = [s for s in bsubs if s["role"] == "block_source"]
        assert len(ax_specs) == 9 and len(os_specs) == 2 and len(src_specs) == 4

        # Block-local boundary calibration (`0` cross-block sharing!)
        ax_sigs_l, ax_uv_l = [], []
        for s_ax in ax_specs:
            m_ax = load_ckpt(s_ax)
            with torch.no_grad():
                p_ax = F.softmax(m_ax(x_penc), dim=-1).cpu().numpy()
            ax_sigs_l.append(p_ax)
            ax_uv_l.append([float(s_ax["u"]), float(s_ax["v"])])
        axes_sigs = np.stack(ax_sigs_l, axis=0).astype(np.float32)
        axes_uv = np.asarray(ax_uv_l, dtype=np.float32)
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            axes_sigs, axes_uv, ridge=0.5
        )

        # Build block-local opaque packets for W+ and W- with independent 512 draws!
        mu_05_blk = compute_c1r_axes_05_center(axes_sigs, axes_uv).astype(np.float32)
        block_packets: dict[str, dict[str, Any]] = {}
        for w_tag in ("Wplus", "Wminus"):
            os_sp = os_specs[w_tag]
            m_os = load_ckpt(os_sp)
            with torch.no_grad():
                p_os = F.softmax(m_os(x_penc), dim=-1).cpu().numpy().astype(np.float32)
            rng_512 = np.random.default_rng(int(os_sp["sample512_seed"]))
            emp_32 = np.zeros((len(diag32), 8), dtype=np.float32)
            for di, r_idx in enumerate(diag32):
                c16 = rng_512.multinomial(16, p_os[r_idx].astype(np.float64)).astype(
                    np.float32
                )
                emp_32[di] = (c16 + 0.15 * mu_05_blk[r_idx]) / 16.15
            p1_emp = float(np.mean(emp_32[:, C1R_DISCLOSED_CLASS_IDX]))
            if (p1_emp >= 0.5) == (os_sp["world_sign"] > 0):
                pooled_sign_hits += 1
            pooled_sign_total += 1
            block_packets[w_tag] = {
                "axes_sigs": axes_sigs,
                "axes_uv": axes_uv,
                "oneshot_exact_probs": p_os,
                "diag32_sampled512_probs": emp_32,
            }

        # Group block's 4 sources into its 2 twin pairs (`Wplus` pair & `Wminus` pair)
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for s_src in src_specs:
            by_pair.setdefault(s_src["twin_pair_id"], []).append(s_src)

        for _pid, p_list in sorted(by_pair.items()):
            p_sorted = sorted(p_list, key=lambda x: x["subject_id"])
            assert len(p_sorted) == 2
            sa, sb = p_sorted[0], p_sorted[1]
            ma, mb = load_ckpt(sa), load_ckpt(sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
            src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            pair_blocks.append(blk_id)

            w_tag = "Wplus" if sa["world_sign"] > 0 else "Wminus"
            op_pkt = block_packets[w_tag]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])

            for arm in arms:
                c_preds, f_preds = [], []
                for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                    ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
                    ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])

                    if arm == "unedited_source_identity_control":
                        em_c, _ = verify_standalone_native_save_reload(
                            mc, sc["arch_id"], x_penc[:16]
                        )
                        em_f = em_c
                    elif arm in (
                        "direct_192_source_preserving_merged_lora_r4",
                        "direct_192_source_preserving_adamw",
                    ):
                        with torch.no_grad():
                            src_ad = F.softmax(mc(x_popt), dim=-1).cpu().numpy()
                        tc_np = c1_target_probs(
                            popt_seqs, ut_c, vt_c, sc["world_sign"], 0
                        ).copy()
                        tc_np[q_popt == 3] = src_ad[q_popt == 3]
                        tf_np = c1_target_probs(
                            popt_seqs, ut_f, vt_f, sc["world_sign"], 0
                        ).copy()
                        mp_f = (
                            (q_popt == 2) | (q_popt == 3)
                            if hold_is_v
                            else (q_popt == 1) | (q_popt == 3)
                        )
                        tf_np[mp_f] = src_ad[mp_f]
                        mk = (
                            "merged_lora"
                            if "lora" in arm
                            else "adamw_full"
                        )
                        em_c, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_popt,
                            torch.from_numpy(tc_np).to(device),
                            mode=mk,
                            steps=35,
                        )
                        em_f, _ = run_direct_subject_edit_baseline(
                            mc,
                            sc["arch_id"],
                            x_popt,
                            torch.from_numpy(tf_np).to(device),
                            mode=mk,
                            steps=35,
                        )
                    else:
                        with torch.no_grad():
                            pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                        uh, vh = infer_c1_coords_data_driven(pre, sig_m, uv_m, w_enc)
                        pt_c, gsz = predict_c1r_arm_penc_probs(
                            arm,
                            pre,
                            uh,
                            vh,
                            float(np.clip(uh + du_c, 0.0, 1.0)),
                            float(np.clip(vh + dv_c, 0.0, 1.0)),
                            op_pkt,
                            diag32,
                        )
                        pt_f, _ = predict_c1r_arm_penc_probs(
                            arm,
                            pre,
                            uh,
                            vh,
                            float(np.clip(uh + du_f, 0.0, 1.0)),
                            float(np.clip(vh + dv_f, 0.0, 1.0)),
                            op_pkt,
                            diag32,
                        )
                        if arm == "sampled512_conditional_simplex_pooled":
                            inferred_group_sizes.append(gsz)
                        em_c = apply_gauge_equivariant_native_head_edit(
                            mc, sc["arch_id"], x_penc, pt_c
                        )
                        em_f = apply_gauge_equivariant_native_head_edit(
                            mc, sc["arch_id"], x_penc, pt_f
                        )

                    with torch.no_grad():
                        ev_c = F.softmax(em_c(x_eval), dim=-1).cpu().numpy()
                        ev_f = F.softmax(em_f(x_eval), dim=-1).cpu().numpy()
                    gt_c = c1_target_probs(
                        eval_seqs, ut_c, vt_c, sc["world_sign"], sc["sib_id"]
                    )
                    gt_f = c1_target_probs(
                        eval_seqs, ut_f, vt_f, sc["world_sign"], sc["sib_id"]
                    )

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
                    store[arm]["blocks"].append(blk_id)
                    if sc["world_sign"] > 0:
                        store[arm]["wplus_c"].append(cj)
                    else:
                        store[arm]["wminus_c"].append(cj)
                    c_preds.append(ev_c.argmax(axis=1))
                    f_preds.append(ev_f.argmax(axis=1))

                store[arm]["corner_pairs"].append((c_preds[0], c_preds[1]))
                store[arm]["flip_pairs"].append((f_preds[0], f_preds[1]))

    arms_out: dict[str, Any] = {}
    for idx_a, arm in enumerate(arms):
        st = store[arm]
        c_ci = cluster_bootstrap_ci(
            st["corner_j_mae"], st["blocks"], seed=bootstrap_seed + idx_a * 10
        )
        cp_ci = cluster_bootstrap_ci(
            st["corner_prot_mae"], st["blocks"], seed=bootstrap_seed + idx_a * 10 + 1
        )
        f_ci = cluster_bootstrap_ci(
            st["flip_t_mae"], st["blocks"], seed=bootstrap_seed + idx_a * 10 + 2
        )
        fp_ci = cluster_bootstrap_ci(
            st["flip_prot_mae"], st["blocks"], seed=bootstrap_seed + idx_a * 10 + 3
        )
        c_sib = evaluate_three_zone_sibling_preservation(
            st["corner_pairs"], src_pairs, pair_blocks, support_floor=100
        )
        f_sib = evaluate_three_zone_sibling_preservation(
            st["flip_pairs"], src_pairs, pair_blocks, support_floor=100
        )
        arms_out[arm] = {
            "cmd_corner_extrapolation": {
                "corner_joint_prob_mae": c_ci,
                "protected_bg_and_sib_drift_mae": cp_ci,
                "minimax_worst_world_4corner_mae": round(
                    max(float(np.mean(st["wplus_c"])), float(np.mean(st["wminus_c"]))),
                    6,
                ),
                "sibling_preservation_3zone": c_sib,
            },
            "cmd_single_trait_flip": {
                "target_changed_trait_and_joint_mae": f_ci,
                "protected_held_trait_drift_mae": fp_ci,
                "sibling_preservation_3zone": f_sib,
            },
        }

    tost_vs_axes = paired_cluster_tost(
        store["sampled512_conditional_simplex_pooled"]["corner_j_mae"],
        store["axes_only"]["corner_j_mae"],
        store["sampled512_conditional_simplex_pooled"]["blocks"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_vs_unpooled512 = paired_cluster_tost(
        store["sampled512_conditional_simplex_pooled"]["corner_j_mae"],
        store["unpooled_joint_1shot_sampled512"]["corner_j_mae"],
        store["sampled512_conditional_simplex_pooled"]["blocks"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_vs_exact_pooled = paired_cluster_tost(
        store["sampled512_conditional_simplex_pooled"]["corner_j_mae"],
        store["exact_logit_conditional_simplex_pooled"]["corner_j_mae"],
        store["sampled512_conditional_simplex_pooled"]["blocks"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_vs_deg2 = paired_cluster_tost(
        store["sampled512_conditional_simplex_pooled"]["corner_j_mae"],
        store["degree2_tensor_poly_1shot"]["corner_j_mae"],
        store["sampled512_conditional_simplex_pooled"]["blocks"],
        delta=0.02,
        higher_is_better=False,
    )

    prim = arms_out["sampled512_conditional_simplex_pooled"]
    passes_corner_t = (
        prim["cmd_corner_extrapolation"]["corner_joint_prob_mae"]["ucb_95_one_sided"]
        <= 0.06
    )
    passes_flip_t = (
        prim["cmd_single_trait_flip"]["target_changed_trait_and_joint_mae"][
            "ucb_95_one_sided"
        ]
        <= 0.06
    )
    passes_corner_p = (
        prim["cmd_corner_extrapolation"]["protected_bg_and_sib_drift_mae"][
            "ucb_95_one_sided"
        ]
        <= 0.04
    )
    passes_flip_p = (
        prim["cmd_single_trait_flip"]["protected_held_trait_drift_mae"][
            "ucb_95_one_sided"
        ]
        <= 0.04
    )
    passes_vs_axes = tost_vs_axes["verdict"] == "SUPERIOR"
    passes_sib = (
        prim["cmd_corner_extrapolation"]["sibling_preservation_3zone"]["verdict"]
        == "INDIVIDUAL_EXCEPTION_PRESERVED"
        and prim["cmd_single_trait_flip"]["sibling_preservation_3zone"]["verdict"]
        == "INDIVIDUAL_EXCEPTION_PRESERVED"
    )

    return {
        "split_name": split_name,
        "n_independent_cluster_blocks": len(by_block),
        "n_source_episodes": len(store["axes_only"]["corner_j_mae"]),
        "pooled_512_sign_identification": {
            "correct_world_signs": pooled_sign_hits,
            "total_world_packets": pooled_sign_total,
        },
        "inferred_group_size_summary": {
            "min": int(min(inferred_group_sizes)),
            "median": float(np.median(inferred_group_sizes)),
            "max": int(max(inferred_group_sizes)),
        },
        "primary_promotion_gate": {
            "primary_arm": "sampled512_conditional_simplex_pooled",
            "passes_corner_target_ucb_le_0p06": bool(passes_corner_t),
            "passes_flip_target_ucb_le_0p06": bool(passes_flip_t),
            "passes_corner_protected_ucb_le_0p04": bool(passes_corner_p),
            "passes_flip_protected_ucb_le_0p04": bool(passes_flip_p),
            "passes_vs_axes_superior_delta_0p02": bool(passes_vs_axes),
            "passes_sibling_3zone_both_commands": bool(passes_sib),
            "overall_c1r_pass_earns_s1": bool(
                passes_corner_t
                and passes_flip_t
                and passes_corner_p
                and passes_flip_p
                and passes_vs_axes
                and passes_sib
            ),
        },
        "paired_tost_comparisons_delta_0p02": {
            "primary_vs_axes_only": tost_vs_axes,
            "primary_vs_unpooled_sampled512": tost_vs_unpooled512,
            "primary_vs_exact_logit_pooled_control": tost_vs_exact_pooled,
            "primary_vs_degree2_tensor_poly": tost_vs_deg2,
        },
        "arms": arms_out,
    }
