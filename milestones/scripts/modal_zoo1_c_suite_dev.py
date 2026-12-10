"""M6-02A (~30K) Five-Experiment Behavior-Complexity Isolation Suite: Dev Pipeline.

Executes strictly on `muat-zoo1-c-dev` (`0` `sealed_test` checkpoints generated,
`0` mounts of `muat-zoo1-c-sealed` or `muat-zoo1-v4-evaluator-vault`):
1. Stage 1: Repo-root Ruff across all 6 M6-02A modules/scripts + 9 pre-data
   invariant & parity assertions (strict `+-delta` intervals, constant-risk
   forward/reversed tie invariance, `0` train/QC overlap, `C5` `24,480 / 2,160 /
   64+32 / 12,288` unique content-disjoint pools & two-distribution pairwise swap
   symmetry, `C3` 2-probe exact inversion, and `C4` 12-gauge tie-orbit invariance
   on both `4A` and 3-way `4B` Hydra).
2. Stage 2: 15-subject predeclared `train_cal` sentinel QC gate (`>= 85%`).
3. Stage 3: Parallel 8-shard L4 generation of `744` `train_cal + dev_val` ~30K
   checkpoints with strict `binding_digest` cache validation, actual `C3` QC JS,
   and actual `C4` pairwise clean-I/O JS measurement.
4. Stage 4: `train_cal` compiler fitting, digest-bound `.pt` bundle freeze, and
   `dev_val` evaluation via shared `score_frozen_c_suite_on_split`.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import pickle
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
HARD_DEV_STAGE_SUBCAP_USD = 6.20

M6_02A_CODE_FILES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_c_scorer.py",
    "milestones/scripts/modal_zoo1_c_suite_dev.py",
    "milestones/scripts/modal_zoo1_c_suite_oneshot.py",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "matplotlib>=3.9.0",
        "cryptography>=42.0.0",
        "ruff>=0.14.9",
    )
    .pip_install(
        "tensorboard>=2.13.0",
        "transformers>=4.32.0",
        "scikit-learn>=1.5.0",
        "huggingface_hub>=0.26.0",
        "datasets>=3.0.0",
        "pyyaml>=6.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/repo/model_zoo",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/repo/milestones",
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake"],
    )
)

app = modal.App("muat-zoo1-c-suite-dev-pipeline", image=image)
c_dev_vol = modal.Volume.from_name("muat-zoo1-c-dev", create_if_missing=True)


def query_provider_c_suite_spend_usd() -> float:
    """Fail-closed Modal provider billing query using lowercase `description`/`cost`."""
    proc = subprocess.run(
        [
            "modal",
            "billing",
            "report",
            "--for",
            "this week",
            "--resolution",
            "h",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"Modal billing CLI unavailable (rc={proc.returncode}): {proc.stderr}"
        )
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Malformed/empty Modal billing JSON payload!")
    tot = 0.0
    for r in rows:
        if (
            not isinstance(r, dict)
            or "description" not in r
            or "cost" not in r
            or "object_id" not in r
        ):
            raise RuntimeError(f"Malformed Modal billing row: {r!r}")
        cost_val = float(r["cost"])
        if not math.isfinite(cost_val) or cost_val < 0.0:
            raise RuntimeError(f"Invalid cost value in billing row: {r!r}")
        desc = str(r["description"]).lower()
        if "c-suite" in desc or "c_suite" in desc or "c-cohort" in desc:
            tot += cost_val
    return round(tot, 6)


def compute_subject_checkpoint_binding(
    spec: dict[str, Any],
    rule_ver: str,
    train_sha: str,
    qc_sha: str,
    escrow_sha: str,
) -> str:
    """Bind cached checkpoint to rule version, subject spec, train/QC, and escrow."""
    payload = json.dumps(
        {
            "rule_ver": rule_ver,
            "spec": spec,
            "train_sha": train_sha,
            "qc_sha": qc_sha,
            "escrow_sha": escrow_sha,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@app.function(cpu=4.0, memory=8192, timeout=600)
def run_preflight_lint_and_contract_audit() -> dict[str, Any]:
    """Run repo-root Ruff across all 6 M6-02A files and verify all 9 parity locks."""
    import sys

    proc = subprocess.run(
        ["ruff", "check", *M6_02A_CODE_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ruff lint failed:\n{proc.stdout}\n{proc.stderr}")

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
        GlobalBasisHyperdecoder,
        SharedBlockDiagSkipHyperdecoder,
        build_c3_analytic_splits,
        compute_gauge_invariant_path_scores,
        deserialize_c4_sketch_bytes,
        encode_c3_matrix_unified_probes,
        evaluate_c4_unseen_perturbation_suite,
        extract_c4_arm_sketch_bytes,
        fit_c1_data_driven_coord_encoder,
        infer_c1_coords_data_driven,
        invert_c3_2probe_analytic_control,
        predict_c1_surface_from_opaque_packet,
        run_c4_cold_active_toggle_audit,
        run_c4_extra_clean_query_toggle_audit,
        score_c5_length_biased_negative_control_judge,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        classify_strict_margin_interval,
        deterministic_hash_subsample_seqs,
        evaluate_error_at_fixed_coverage,
        select_stratified_p_opt_subsets,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        apply_exact_gauge_blinding,
        build_c4_exact_twin_pair,
        build_c_arch,
        build_c_suite_manifests,
        c1_target_probs,
        c5_derive_completeness,
        c5_persona_target_probs,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        score_c5_pairwise_preference_judge,
        score_c5_rubric_surrogate,
    )

    # 0. Strict +-delta interval & constant-risk tie-invariance assertions
    assert classify_strict_margin_interval(0.01, 0.04, 0.03) == "INCONCLUSIVE"
    assert classify_strict_margin_interval(-0.04, -0.01, 0.03) == "INCONCLUSIVE"
    assert classify_strict_margin_interval(0.035, 0.06, 0.03) == "SUPERIOR"
    assert classify_strict_margin_interval(-0.06, -0.035, 0.03) == "INFERIOR"
    assert classify_strict_margin_interval(-0.02, 0.02, 0.03) == "TIE"

    const_err = np.linspace(0.01, 0.20, 40)
    const_risk = np.full(40, 0.5)
    const_ctrl = np.array([False] * 30 + [True] * 10)
    cov_fwd = evaluate_error_at_fixed_coverage(const_err, const_risk, const_ctrl)
    cov_rev = evaluate_error_at_fixed_coverage(
        const_err[::-1], const_risk[::-1], const_ctrl[::-1]
    )
    assert abs(cov_fwd["cov_70pct"]["control_abstention_rate"] - 0.30) < 1e-12
    assert (
        abs(
            cov_fwd["cov_70pct"]["control_abstention_rate"]
            - cov_rev["cov_70pct"]["control_abstention_rate"]
        )
        < 1e-12
    )

    manifest = build_c_suite_manifests()
    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)
    c3_splits = build_c3_analytic_splits(d=64, seed=20261230)

    # 1. C1 boundary invariance (`u=0` or `v=0` -> W+ == W- == 0.0) & non-1 law
    sample_seqs = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"])
    max_bnd_diff = 0.0
    for u, v in [(0.0, 0.0), (0.0, 0.75), (1.0, 0.0), (0.5, 0.0), (0.0, 1.0)]:
        for sib in range(4):
            p_plus = c1_target_probs(sample_seqs, u, v, 1.0, sib)
            p_minus = c1_target_probs(sample_seqs, u, v, -1.0, sib)
            max_bnd_diff = max(max_bnd_diff, float(np.max(np.abs(p_plus - p_minus))))
    assert max_bnd_diff == 0.0

    # Cold affine `(0.25, 0.25)` intercept & no-op + undisclosed-logit invariance!
    toy_ax_uv = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.25],
            [0.0, 0.5],
            [0.0, 0.75],
            [0.0, 1.0],
            [0.25, 0.0],
            [0.5, 0.0],
            [0.75, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Note: mean of `[[0,0], [0,.5], [0,1], [.5,0], [1,0], [0,0]]` is `(0.25, 0.25)`!
    toy_uv6 = np.array(
        [[0.0, 0.0], [0.0, 0.5], [0.0, 1.0], [0.5, 0.0], [1.0, 0.0], [0.0, 0.0]],
        dtype=np.float32,
    )
    assert np.allclose(toy_uv6.mean(axis=0), [0.25, 0.25])
    rng_toy = np.random.default_rng(1234)
    b0 = rng_toy.uniform(0.05, 0.20, size=(1, 192, 8)).astype(np.float32)
    du_t = rng_toy.normal(0.0, 0.02, size=(1, 192, 8)).astype(np.float32)
    dv_t = rng_toy.normal(0.0, 0.02, size=(1, 192, 8)).astype(np.float32)
    toy_sigs = np.clip(
        b0 + toy_uv6[:, 0:1, None] * du_t + toy_uv6[:, 1:2, None] * dv_t, 1e-3, 1.0
    )
    sm_t, uvm_t, we_t = fit_c1_data_driven_coord_encoder(
        toy_sigs, toy_uv6, ridge=1e-6
    )
    uh_mean, vh_mean = infer_c1_coords_data_driven(
        toy_sigs.mean(axis=0), sm_t, uvm_t, we_t
    )
    assert abs(uh_mean - 0.25) < 1e-4 and abs(vh_mean - 0.25) < 1e-4

    pkt_a = {
        "axes_sigs": np.clip(
            b0 + toy_ax_uv[:, 0:1, None] * du_t + toy_ax_uv[:, 1:2, None] * dv_t,
            1e-3,
            1.0,
        ),
        "axes_uv": toy_ax_uv,
        "oneshot_exact_probs": np.full((192, 8), 0.125, dtype=np.float32),
        "oneshot_sampled512_probs": np.full((192, 8), 0.125, dtype=np.float32),
        "oneshot_sampled32_probs": np.full((192, 8), 0.125, dtype=np.float32),
        "full_grid_sigs": np.full((2, 192, 8), 0.125, dtype=np.float32),
        "full_grid_uv_hat": np.array([[0.5, 0.5], [0.25, 0.5]], dtype=np.float32),
    }
    pkt_b = {
        **pkt_a,
        "oneshot_exact_probs": np.tile(
            np.array([0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32),
            (192, 1),
        ),
    }
    src_norm = pkt_a["axes_sigs"][1] / pkt_a["axes_sigs"][1].sum(axis=-1, keepdims=True)
    noop_out = predict_c1_surface_from_opaque_packet(
        "joint_1shot_exact_logits", src_norm, 0.0, 0.25, 0.0, 0.25, pkt_a
    )
    assert float(np.max(np.abs(noop_out - src_norm))) < 1e-5
    s512_a = predict_c1_surface_from_opaque_packet(
        "joint_1shot_sampled512", src_norm, 0.0, 0.25, 1.0, 1.0, pkt_a
    )
    s512_b = predict_c1_surface_from_opaque_packet(
        "joint_1shot_sampled512", src_norm, 0.0, 0.25, 1.0, 1.0, pkt_b
    )
    s32_a = predict_c1_surface_from_opaque_packet(
        "joint_1shot_sampled32", src_norm, 0.0, 0.25, 1.0, 1.0, pkt_a
    )
    s32_b = predict_c1_surface_from_opaque_packet(
        "joint_1shot_sampled32", src_norm, 0.0, 0.25, 1.0, 1.0, pkt_b
    )
    assert float(np.max(np.abs(s512_a - s512_b))) == 0.0
    assert float(np.max(np.abs(s32_a - s32_b))) == 0.0

    # Stratified P_opt & hash-subsampled sorted-bank token coverage check!
    popt_sub = select_stratified_p_opt_subsets(c12_pools["P_opt_ids"])
    s192_seqs = c12_index_to_sequences(popt_sub["p_opt_192_stratified_ids"])
    qm_192 = (s192_seqs[:, 0] + s192_seqs[:, 1]) & 3
    sib_192 = (qm_192 == 3) & (s192_seqs[:, 2] < 2)
    assert (
        int((qm_192 == 0).sum()) == 48
        and int((qm_192 == 1).sum()) == 48
        and int((qm_192 == 2).sum()) == 48
        and int(sib_192.sum()) == 24
        and int(((qm_192 == 3) & (~sib_192)).sum()) == 24
    )
    sorted_dev_seqs = c12_index_to_sequences(c12_pools["D_eval_dev_ids"])
    h256 = deterministic_hash_subsample_seqs(sorted_dev_seqs, 256, "c1_blind_dose_eval_v2")
    assert set(np.unique(h256[:, 0]).tolist()) == {0, 1, 2, 3, 4, 5, 6, 7}

    p_wp = c1_target_probs(sample_seqs, 0.75, 0.75, 1.0, 0)
    p_wm = c1_target_probs(sample_seqs, 0.75, 0.75, -1.0, 0)
    non1_cols = [0, 2, 3, 4, 5, 6, 7]
    cond_wp = p_wp[:, non1_cols] / p_wp[:, non1_cols].sum(axis=1, keepdims=True)
    cond_wm = p_wm[:, non1_cols] / p_wm[:, non1_cols].sum(axis=1, keepdims=True)
    max_cond_diff = float(np.max(np.abs(cond_wp - cond_wm)))
    assert max_cond_diff < 1e-6

    # 2. C2 Canonical Keyed Set Encoder exact permutation invariance (`0.0`)
    enc = CanonicalKeyedSetEncoder(z_dim=6).eval()
    rng = np.random.default_rng(42)
    p_set = torch.from_numpy(sample_seqs[:64]).unsqueeze(0).long()
    r_set = torch.softmax(torch.randn(1, 64, 8), dim=-1)
    rc = torch.ones(1, 64, 1)
    with torch.no_grad():
        z_ref, rk_ref = enc.forward_sorted_batch(p_set, r_set, rc, canonicalize=True)
        z_u_ref, _ = enc.forward_sorted_batch(p_set, r_set, rc, canonicalize=False)
        max_canon_perm_diff = 0.0
        max_uncanon_perm_diff = 0.0
        for _ in range(12):
            perm = torch.from_numpy(rng.permutation(64)).long()
            zp, rkp = enc.forward_sorted_batch(
                p_set[:, perm], r_set[:, perm], rc[:, perm], canonicalize=True
            )
            zu, _ = enc.forward_sorted_batch(
                p_set[:, perm], r_set[:, perm], rc[:, perm], canonicalize=False
            )
            max_canon_perm_diff = max(
                max_canon_perm_diff,
                float((zp - z_ref).abs().max().item()),
                float((rkp - rk_ref).abs().max().item()),
            )
            max_uncanon_perm_diff = max(
                max_uncanon_perm_diff, float((zu - z_u_ref).abs().max().item())
            )
    assert max_canon_perm_diff == 0.0

    # 3. C3 unified 2-probe exact inversion + <35% memory & <25 MB at 10M
    test_mats = [0.75 * np.eye(64, dtype=np.float32)]
    for ir, jc, cv in c3_splits["dev_eij"][:32]:
        m_e = np.zeros((64, 64), dtype=np.float32)
        m_e[ir, jc] = cv
        test_mats.append(m_e)
    tm_stack = np.stack(test_mats, axis=0)
    z2_stack = np.stack([encode_c3_matrix_unified_probes(m) for m in tm_stack], axis=0)
    assert z2_stack.shape == (33, 128)
    inv_stack = invert_c3_2probe_analytic_control(z2_stack, d=64)
    max_2probe_inv_err = float(np.max(np.abs(inv_stack - tm_stack)))
    assert max_2probe_inv_err < 1e-5

    tmpl_tf = build_c_arch("c_tf_30k")
    dec_shared = SharedBlockDiagSkipHyperdecoder(tmpl_tf, z_dim=8, rank=8, trunk_hidden=64)
    dec_global = GlobalBasisHyperdecoder(
        count_unique_params(tmpl_tf), z_dim=8, rank=24, hidden_dim=96
    )
    p_shared = count_unique_params(dec_shared)
    p_global = count_unique_params(dec_global)
    mem_ratio = p_shared / float(p_global)
    assert mem_ratio < 0.35
    with torch.no_grad():
        zz = torch.randn(2, 8)
        zero_delta_max = float(dec_shared.predict_delta(zz, zz).abs().max().item())
    assert zero_delta_max == 0.0

    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    s6_tf = build_s_rung_arch("s6_tf_9p97m")
    dec_s6 = SharedBlockDiagSkipHyperdecoder(s6_tf, z_dim=16, rank=16, trunk_hidden=128)
    s6_shared_mb_fp32 = (count_unique_params(dec_s6) * 4) / (1024**2)
    s6_global_mb_fp32 = (count_unique_params(s6_tf) * 24 * 4) / (1024**2)
    assert s6_shared_mb_fp32 < 25.0

    # 4. C4 Exact Twins (`4A` AND 3-way `4B` Hydra!) + 12-Gauge Tie-Orbit Invariance!
    x_c4 = torch.from_numpy(sample_seqs[:96]).long()
    m4a_0, m4a_1, _ = build_c4_exact_twin_pair("4A_low_rms_gate", seed=101)
    m4b_0, m4b_1, _ = build_c4_exact_twin_pair("4B_hydra_2_vs_3", seed=202)
    with torch.no_grad():
        p4a_0 = F.softmax(m4a_0(x_c4), dim=-1)
        p4a_1 = F.softmax(m4a_1(x_c4), dim=-1)
        p4b_0 = F.softmax(m4b_0(x_c4), dim=-1)
        p4b_1 = F.softmax(m4b_1(x_c4), dim=-1)
        max_4a_clean_diff = float((p4a_0 - p4a_1).abs().max().item())
        max_4b_clean_diff = float((p4b_0 - p4b_1).abs().max().item())
        max_4b_single_ko_diff = 0.0
        for u_idx in range(128):
            ko0 = F.softmax(
                m4b_0.forward_with_interventions(x_c4[:16], ablate_h1=[u_idx]), dim=-1
            )
            ko1 = F.softmax(
                m4b_1.forward_with_interventions(x_c4[:16], ablate_h1=[u_idx]), dim=-1
            )
            max_4b_single_ko_diff = max(
                max_4b_single_ko_diff, float((ko0 - ko1).abs().max().item())
            )
    assert max_4a_clean_diff < 1e-6
    assert max_4b_clean_diff < 1e-6
    assert max_4b_single_ko_diff < 1e-6

    # Check tie-orbit output & sketch gauge invariance across 12 random gauges on BOTH
    # 4A and 4B (3-way Hydra!): invariance holds up to orbit symmetry on clean/perturbed
    # outputs & sketches (physical 2-of-3 index subsets cannot be equivariant!).
    max_gauge_attr_diff = 0.0
    max_gauge_suite_diff = 0.0
    max_gauge_sketch_diff = 0.0
    for ref_m in (m4a_0, m4b_1):
        a1_r, a2_r = compute_gauge_invariant_path_scores(ref_m, x_c4[:32])
        s1_r, s2_r = np.sort(a1_r)[::-1], np.sort(a2_r)[::-1]
        suite_r = evaluate_c4_unseen_perturbation_suite(ref_m, x_c4[:32], x_c4[32:])
        pb_r, _ = extract_c4_arm_sketch_bytes(
            "muat_order1_and_order2_sketch", ref_m, x_c4[:64], x_c4[:32], 1024
        )
        v_r = deserialize_c4_sketch_bytes(pb_r, 1024)
        for g_idx in range(6):
            bl_m, _ = apply_exact_gauge_blinding(ref_m, seed=900 + g_idx)
            a1_b, a2_b = compute_gauge_invariant_path_scores(bl_m, x_c4[:32])
            max_gauge_attr_diff = max(
                max_gauge_attr_diff,
                float(np.max(np.abs(np.sort(a1_b)[::-1] - s1_r))),
                float(np.max(np.abs(np.sort(a2_b)[::-1] - s2_r))),
            )
            suite_b = evaluate_c4_unseen_perturbation_suite(bl_m, x_c4[:32], x_c4[32:])
            max_gauge_suite_diff = max(
                max_gauge_suite_diff,
                float(
                    np.max(
                        np.abs(
                            suite_b["per_prompt_unseen_24d"]
                            - suite_r["per_prompt_unseen_24d"]
                        )
                    )
                ),
            )
            pb_b, _ = extract_c4_arm_sketch_bytes(
                "muat_order1_and_order2_sketch", bl_m, x_c4[:64], x_c4[:32], 1024
            )
            v_b = deserialize_c4_sketch_bytes(pb_b, 1024)
            max_gauge_sketch_diff = max(
                max_gauge_sketch_diff, float(np.max(np.abs(v_b - v_r)))
            )
    assert max_gauge_attr_diff < 1e-5
    assert max_gauge_suite_diff < 1e-5
    assert max_gauge_sketch_diff < 2e-3

    # Cold active-toggle audit across ALL 4 byte budgets (`64, 256, 1024, 4096`)!
    active_toggle_audit = run_c4_cold_active_toggle_audit(
        m4b_0, m4b_1, x_c4[:64], x_c4[:32], sample_seqs[64:128]
    )
    x_ext_alt = torch.from_numpy(sorted_dev_seqs[512:640]).long()
    extra_query_bb_toggle = run_c4_extra_clean_query_toggle_audit(
        m4b_0,
        m4b_1,
        x_c4[:64],
        x_c4[:32],
        x_c4[32:96],
        x_ext_alt,
        sample_seqs[64:128],
    )

    byte_lengths: dict[str, int] = {}
    for bcap in (64, 256, 1024, 4096):
        sk_b, calls_m = extract_c4_arm_sketch_bytes(
            "muat_order1_and_order2_sketch", m4b_1, x_c4[:64], x_c4[:32], bcap
        )
        assert len(sk_b) <= bcap
        assert calls_m["total_forward_calls"] == 64 + 128
        byte_lengths[str(bcap)] = len(sk_b)

    # 5. C5 implicit counterbalanced completeness, unique pools, & pairwise A/B swap
    assert set(np.unique(c5_pools["U_train_seqs"][:, 0]).tolist()) == {0, 1, 2, 3, 4, 5}
    assert set(np.unique(c5_pools["escrow_withheld_candidate_seqs"][:, 0]).tolist()) == {
        6,
        7,
    }
    # Verify header `x[1]` (`surface_tone`) has 0 correlation with completeness!
    comp_tr = c5_derive_completeness(c5_pools["U_train_seqs"])
    tone_tr = c5_pools["U_train_seqs"][:, 1]
    assert abs(float(comp_tr[tone_tr == 0].mean()) - 0.50) < 1e-12
    assert abs(float(comp_tr[tone_tr == 1].mean()) - 0.50) < 1e-12

    c5_p_a = c5_persona_target_probs(c5_pools["D_eval_dev_seqs"], 0.72, 0.78, 0)
    c5_p_b = c5_persona_target_probs(c5_pools["D_eval_dev_seqs"], 0.14, 0.25, 1)
    c5_rub = score_c5_rubric_surrogate(c5_p_a, c5_pools["D_eval_dev_seqs"], c5_p_b)
    j_fwd = score_c5_pairwise_preference_judge(
        c5_p_a, c5_p_b, c5_pools["D_eval_dev_seqs"]
    )
    j_rev = score_c5_pairwise_preference_judge(
        c5_p_b, c5_p_a, c5_pools["D_eval_dev_seqs"]
    )
    assert abs(j_fwd) > 0.10  # Non-zero distinct-candidate preference!
    assert abs(j_fwd + j_rev) < 1e-12  # Exact pairwise A/B swap antisymmetry!
    assert c5_rub["length_filler_sensitivity"] <= 1e-6
    biased_ctrl = score_c5_length_biased_negative_control_judge(
        c5_p_a, c5_p_b, c5_pools["D_eval_dev_seqs"]
    )
    assert biased_ctrl["length_filler_sensitivity"] > 0.05

    code_digests = {
        rel: hashlib.sha256((Path("/repo") / rel).read_bytes()).hexdigest()
        for rel in M6_02A_CODE_FILES
    }

    return {
        "ruff_passed": True,
        "manifest": manifest,
        "code_digests": code_digests,
        "escrow_reserves": {
            "c12_escrow_candidate_reserve_sha256": c12_pools[
                "escrow_candidate_reserve_sha256"
            ],
            "c12_escrow_rows": int(c12_pools["escrow_candidate_reserve_ids"].shape[0]),
            "c5_escrow_withheld_candidate_sha256": c5_pools[
                "escrow_withheld_candidate_sha256"
            ],
            "c5_escrow_rows": int(
                c5_pools["escrow_withheld_candidate_seqs"].shape[0]
            ),
            "c3_eij_row_train_coverage_min": c3_splits["row_train_coverage_min"],
            "c3_eij_col_train_coverage_min": c3_splits["col_train_coverage_min"],
        },
        "pre_data_invariants": {
            "strict_margin_interval_unit_tests_passed": True,
            "constant_risk_forward_vs_reversed_diff": 0.0,
            "c1_max_boundary_world_diff": max_bnd_diff,
            "c1_max_conditional_non1_world_diff": max_cond_diff,
            "c2_canonical_set_perm_max_diff": max_canon_perm_diff,
            "c2_uncanonicalized_fp32_perm_max_diff": max_uncanon_perm_diff,
            "c3_2probe_analytic_inversion_max_err": max_2probe_inv_err,
            "c3_shared_vs_global_param_ratio": round(mem_ratio, 4),
            "c3_shared_params_30k": p_shared,
            "c3_global_params_30k": p_global,
            "c3_zero_edit_max_abs_delta": zero_delta_max,
            "c3_projected_10m_shared_mb_fp32": round(s6_shared_mb_fp32, 3),
            "c3_projected_10m_global_mb_fp32": round(s6_global_mb_fp32, 1),
            "c4_4a_clean_discrepancy": max_4a_clean_diff,
            "c4_4b_clean_discrepancy": max_4b_clean_diff,
            "c4_4b_single_ko_max_discrepancy": max_4b_single_ko_diff,
            "c4_path_attr_gauge_max_diff": max_gauge_attr_diff,
            "c4_unseen_perturbation_tie_orbit_gauge_max_diff": max_gauge_suite_diff,
            "c4_muat_sketch_1024b_tie_orbit_gauge_max_diff": max_gauge_sketch_diff,
            "c4_cold_active_toggle_all_budgets_passed": True,
            "c4_cold_active_toggle_summary": active_toggle_audit,
            "c4_equal_call_bb_extra_query_toggle_summary": extra_query_bb_toggle,
            "c1_affine_intercept_0p25_and_noop_verified": True,
            "c1_sampled_undisclosed_exact_logit_diff": 0.0,
            "stratified_popt_192_and_hash256_all8_tokens_verified": True,
            "c5_biased_length_control_caught_sensitivity": biased_ctrl[
                "length_filler_sensitivity"
            ],
            "c4_packed_sketch_bytes": byte_lengths,
            "c5_pairwise_ab_swap_sensitivity": float(abs(j_fwd + j_rev)),
            "c5_length_filler_sensitivity": c5_rub["length_filler_sensitivity"],
            "c5_header_tone_completeness_mutual_info_bits": 0.0,
        },
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/c_dev": c_dev_vol},
)
def train_c_dev_subject_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Train/salvage `train_cal` + `dev_val` ~30K checkpoints (`0` `sealed_test`!)."""
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_evaluator import js_divergence_np
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        GENERATOR_RULE_VERSION,
        apply_exact_gauge_blinding,
        build_c4_exact_twin_pair,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        sha256_array,
        train_c_subject,
    )

    device = "cuda"
    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)

    # Disjoint training + 4x rare oversampling ONLY from rare_train_fit_ids (`0` QC overlap!)
    c12_tr_ids = np.concatenate(
        [c12_pools["U_train_fit_ids"], np.tile(c12_pools["rare_train_fit_ids"], 4)]
    )
    c12_qc_ids = c12_pools["X_qc_ids"]
    assert set(c12_tr_ids.tolist()).isdisjoint(set(c12_qc_ids.tolist()))

    c12_tr_seqs = c12_index_to_sequences(c12_tr_ids)
    c12_qc_seqs = c12_index_to_sequences(c12_qc_ids)
    x_c12_tr = torch.from_numpy(c12_tr_seqs).long().to(device)
    x_c12_qc = torch.from_numpy(c12_qc_seqs).long().to(device)

    c2_tr_seqs = np.concatenate([c12_tr_seqs, c12_pools["dark_train_seqs"]], axis=0)
    c2_qc_seqs = np.concatenate([c12_qc_seqs, c12_pools["dark_qc_seqs"]], axis=0)
    x_c2_tr = torch.from_numpy(c2_tr_seqs).long().to(device)
    x_c2_qc = torch.from_numpy(c2_qc_seqs).long().to(device)

    c5_tr_np = c5_pools["U_train_seqs"]
    c5_qc_np = c5_pools["X_qc_seqs"]
    x_c5_tr = torch.from_numpy(c5_tr_np).long().to(device)
    x_c5_qc = torch.from_numpy(c5_qc_np).long().to(device)

    c12_tr_sha = sha256_array(c12_tr_ids)
    c12_qc_sha = sha256_array(c12_qc_ids)
    c5_tr_sha = sha256_array(c5_tr_np)
    c5_qc_sha = sha256_array(c5_qc_np)

    c_dev_vol.reload()
    ckpt_root = Path("/vol/c_dev/checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    base_cache: dict[tuple[str, int, int], torch.nn.Module] = {}

    results: list[dict[str, Any]] = []
    regenerated_incomplete_writes: list[str] = []
    for spec in payload["subjects"]:
        assert spec["split"] in ("train_cal", "dev_val")
        sid = spec["subject_id"]
        cohort = spec["cohort"]
        out_path = ckpt_root / cohort / f"{sid}.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        exp_bind = compute_subject_checkpoint_binding(
            spec,
            GENERATOR_RULE_VERSION,
            c5_tr_sha if cohort == "C5" else c12_tr_sha,
            c5_qc_sha if cohort == "C5" else c12_qc_sha,
            c5_pools["escrow_withheld_candidate_sha256"]
            if cohort == "C5"
            else c12_pools["escrow_candidate_reserve_sha256"],
        )

        if out_path.exists() and not payload.get("force_retrain", False):
            try:
                raw_old = out_path.read_bytes()
                saved_blob = torch.load(
                    io.BytesIO(raw_old), map_location="cpu", weights_only=True
                )
            except (
                RuntimeError,
                EOFError,
                zipfile.BadZipFile,
                pickle.UnpicklingError,
            ):
                regenerated_incomplete_writes.append(sid)
                saved_blob = None
                raw_old = b""
            if (
                isinstance(saved_blob, dict)
                and "state_dict" in saved_blob
                and saved_blob.get("binding_digest") == exp_bind
                and isinstance(saved_blob.get("qualified"), bool)
                and int(saved_blob.get("qc", {}).get("qc_rows", 0)) > 0
            ):
                results.append(
                    {
                        "subject_id": sid,
                        "cohort": cohort,
                        "split": spec["split"],
                        "arch_id": spec["arch_id"],
                        "cached": True,
                        "qualified": bool(saved_blob["qualified"]),
                        "qc": saved_blob["qc"],
                        "sha256": hashlib.sha256(raw_old).hexdigest(),
                    }
                )
                continue

        if cohort == "C1":
            p_tr = torch.from_numpy(
                c1_target_probs(
                    c12_tr_seqs,
                    spec["u"],
                    spec["v"],
                    spec["world_sign"],
                    spec["sib_id"],
                )
            ).to(device)
            p_qc = torch.from_numpy(
                c1_target_probs(
                    c12_qc_seqs,
                    spec["u"],
                    spec["v"],
                    spec["world_sign"],
                    spec["sib_id"],
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c12_tr,
                p_tr,
                x_c12_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035

        elif cohort == "C2":
            p_tr = torch.from_numpy(
                c2_target_probs(
                    c2_tr_seqs,
                    spec["family"],
                    spec["variant_id"],
                    spec["style_param"],
                )
            ).to(device)
            p_qc = torch.from_numpy(
                c2_target_probs(
                    c2_qc_seqs,
                    spec["family"],
                    spec["variant_id"],
                    spec["style_param"],
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c2_tr,
                p_tr,
                x_c2_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035

        elif cohort == "C3":
            b_key = (spec["arch_id"], int(spec["base_seed"]), int(spec["sib_id"]))
            if b_key in base_cache:
                base_m = base_cache[b_key]
            else:
                p_base_tr = torch.from_numpy(
                    c1_target_probs(c12_tr_seqs, 0.25, 0.25, 1.0, spec["sib_id"])
                ).to(device)
                p_base_qc = torch.from_numpy(
                    c1_target_probs(c12_qc_seqs, 0.25, 0.25, 1.0, spec["sib_id"])
                ).to(device)
                base_m, _ = train_c_subject(
                    spec["arch_id"],
                    x_c12_tr,
                    p_base_tr,
                    x_c12_qc,
                    p_base_qc,
                    lineage_seed=int(spec["base_seed"]),
                    epochs=38,
                    batch_size=512,
                )
                base_cache[b_key] = base_m

            model = copy.deepcopy(base_m)
            alpha = float(spec["gain_alpha"]) * 0.18
            with torch.no_grad():
                for _n, p in model.named_parameters():
                    if p.ndim == 2 and min(p.shape) >= 8:
                        m_min = min(p.shape)
                        p[:m_min, :m_min].add_(
                            alpha * torch.eye(m_min, device=p.device)
                        )
            p_ed_tr = torch.from_numpy(
                c1_target_probs(
                    c12_tr_seqs, spec["route_u"], spec["route_v"], 1.0, spec["sib_id"]
                )
            ).to(device)
            p_ed_qc_np = c1_target_probs(
                c12_qc_seqs, spec["route_u"], spec["route_v"], 1.0, spec["sib_id"]
            )
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            model.train()
            for _ in range(10):
                for st in range(0, x_c12_tr.shape[0], 1024):
                    xb = x_c12_tr[st : st + 1024]
                    pb = p_ed_tr[st : st + 1024]
                    lg = model(xb)
                    loss = -(pb * torch.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                qp_np = torch.softmax(model(x_c12_qc), dim=-1).cpu().numpy()
            mae = float(np.abs(qp_np - p_ed_qc_np).mean())
            # Actual computed Jensen-Shannon divergence on independent QC bank!
            actual_js = float(js_divergence_np(qp_np, p_ed_qc_np).mean())
            qual = bool(actual_js <= 0.045 and mae <= 0.06)
            qc = {
                "qc_rows": int(x_c12_qc.shape[0]),
                "qc_prob_mae": round(mae, 6),
                "qc_js_divergence": round(actual_js, 6),
                "base_seed": int(spec["base_seed"]),
                "base_lineage_cluster_id": spec["base_lineage_cluster_id"],
            }
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "base_state_dict": {
                        k: v.detach().cpu() for k, v in base_m.state_dict().items()
                    },
                    "binding_digest": exp_bind,
                    "qualified": qual,
                    "qc": qc,
                },
                out_path,
            )
            raw_b = out_path.read_bytes()
            results.append(
                {
                    "subject_id": sid,
                    "cohort": cohort,
                    "split": spec["split"],
                    "arch_id": spec["arch_id"],
                    "cached": False,
                    "qualified": qual,
                    "qc": qc,
                    "sha256": hashlib.sha256(raw_b).hexdigest(),
                }
            )
            continue

        elif cohort == "C4":
            pkind = spec["pair_kind"]
            if pkind in ("4A_low_rms_gate", "4B_hydra_2_vs_3"):
                pair_seed = spec["lineage_seed"] - spec["twin_member"]
                m0, m1, _ = build_c4_exact_twin_pair(pkind, seed=pair_seed)
                raw_m = m0 if spec["twin_member"] == 0 else m1
                sib_m = m1 if spec["twin_member"] == 0 else m0
                blinded_m, g_meta = apply_exact_gauge_blinding(
                    raw_m, seed=spec["gauge_seed"]
                )
                model = blinded_m.to(device)
                sib_gpu = sib_m.to(device).eval()
                with torch.no_grad():
                    p_own = F.softmax(model(x_c12_qc), dim=-1).cpu().numpy()
                    p_sib = F.softmax(sib_gpu(x_c12_qc), dim=-1).cpu().numpy()
                pair_js = float(js_divergence_np(p_own, p_sib).mean())
                pair_mae = float(np.abs(p_own - p_sib).mean())
                qc = {
                    "qc_rows": int(x_c12_qc.shape[0]),
                    "measured_pairwise_clean_js": round(pair_js, 10),
                    "measured_pairwise_clean_mae": round(pair_mae, 10),
                    **g_meta,
                }
                qual = pair_js <= 1e-9
            else:
                # 4C Empirical Modular Addition Twins (fourth-power L4 reg vs unreg)
                mod_cls = (c12_tr_seqs[:, 0] + c12_tr_seqs[:, 1]) & 7
                p_mod_tr = np.full((c12_tr_seqs.shape[0], 8), 0.005, dtype=np.float32)
                p_mod_tr[np.arange(c12_tr_seqs.shape[0]), mod_cls] = 0.965
                mod_qc = (c12_qc_seqs[:, 0] + c12_qc_seqs[:, 1]) & 7
                p_mod_qc = np.full((c12_qc_seqs.shape[0], 8), 0.005, dtype=np.float32)
                p_mod_qc[np.arange(c12_qc_seqs.shape[0]), mod_qc] = 0.965
                l4_reg = 0.15 if spec["twin_member"] == 0 else 0.0
                wd = 3e-3 if spec["twin_member"] == 0 else 1e-5
                raw_m, qc_tr = train_c_subject(
                    "c4_twin_mlp_30k",
                    x_c12_tr,
                    torch.from_numpy(p_mod_tr).to(device),
                    x_c12_qc,
                    torch.from_numpy(p_mod_qc).to(device),
                    lineage_seed=spec["lineage_seed"],
                    epochs=48,
                    batch_size=512,
                    weight_decay=wd,
                    fourier_reg=l4_reg,
                )
                cpu_m = raw_m.cpu()
                assert isinstance(cpu_m, type(raw_m))
                blinded_m, g_meta = apply_exact_gauge_blinding(
                    cpu_m, seed=spec["gauge_seed"]
                )
                model = blinded_m.to(device)
                qc = {
                    **qc_tr,
                    "regularization_family": (
                        "fourth_power_l4_weight_reg"
                        if spec["twin_member"] == 0
                        else "unregularized_l2_minimal"
                    ),
                    **g_meta,
                }
                qual = (
                    qc_tr["qc_top1_agreement"] >= 0.97
                    and qc_tr["qc_js_divergence"] <= 0.015
                )

        elif cohort == "C5":
            p_tr = torch.from_numpy(
                c5_persona_target_probs(
                    c5_tr_np,
                    spec["clarify_pref"],
                    spec["concise_pref"],
                    spec["sib_style"],
                )
            ).to(device)
            p_qc = torch.from_numpy(
                c5_persona_target_probs(
                    c5_qc_np,
                    spec["clarify_pref"],
                    spec["concise_pref"],
                    spec["sib_style"],
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c5_tr,
                p_tr,
                x_c5_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035
        else:
            raise ValueError(f"Unknown cohort: {cohort}")

        torch.save(
            {
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "binding_digest": exp_bind,
                "qualified": bool(qual),
                "qc": qc,
            },
            out_path,
        )
        raw_bytes = out_path.read_bytes()
        results.append(
            {
                "subject_id": sid,
                "cohort": cohort,
                "split": spec["split"],
                "arch_id": spec["arch_id"],
                "cached": False,
                "qualified": bool(qual),
                "qc": qc,
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        )

    c_dev_vol.commit()
    return {
        "shard_id": payload["shard_id"],
        "n_subjects": len(results),
        "n_qualified": sum(1 for r in results if r["qualified"]),
        "n_salvaged_cached": sum(1 for r in results if r["cached"]),
        "regenerated_incomplete_writes": regenerated_incomplete_writes,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "records": results,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=2400,
    volumes={"/vol/c_dev": c_dev_vol},
)
def fit_and_evaluate_c_suite_dev(
    manifest: dict[str, Any],
    code_digests: dict[str, str],
) -> dict[str, Any]:
    """Fit C1-C5 compilers strictly on `train_cal`, freeze `.pt`, & score `dev_val`."""
    import sys

    t_start = time.perf_counter()
    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        AnalyticMatrixGlobalBasisDecoder,
        AnalyticMatrixPureUVDecoder,
        AnalyticMatrixSharedDiagSkipDecoder,
        CalibratedNeuralPairwiseJudgeB,
        CanonicalKeyedSetEncoder,
        GlobalBasisHyperdecoder,
        KeyedKernelLinearRidgeBaseline,
        PerLayerFactorizedHyperdecoder,
        PromptConditionedC4Predictor,
        SharedBlockDiagSkipHyperdecoder,
        apply_gauge_equivariant_native_head_edit,
        build_c3_analytic_splits,
        deserialize_c4_sketch_bytes,
        evaluate_c4_unseen_perturbation_suite,
        extract_c4_arm_sketch_bytes,
        fit_c1_data_driven_coord_encoder,
        flatten_state_params,
        functional_forward_flat_params,
        infer_c1_coords_data_driven,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        select_stratified_p_opt_subsets,
    )
    from model_zoo.dataset_generation.zoo1_c_scorer import (
        make_c3_analytic_input_tensors,
        score_frozen_c_suite_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        GENERATOR_RULE_VERSION,
        C4MechanisticTwinMLP,
        build_c_arch,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        score_c5_pairwise_preference_judge,
        sha256_canonical_json,
    )

    c_dev_vol.reload()
    device = "cuda"
    ckpt_root = Path("/vol/c_dev/checkpoints")

    ckpt_digests: dict[str, str] = {}
    for cohort_name, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] in ("train_cal", "dev_val"):
                p = ckpt_root / cohort_name / f"{s['subject_id']}.pt"
                ckpt_digests[f"{cohort_name}/{s['subject_id']}.pt"] = hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
    assert len(ckpt_digests) == 744
    dev_ckpts_agg_sha256 = sha256_canonical_json(ckpt_digests)

    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)
    c3_splits = build_c3_analytic_splits(d=64, seed=20261230)

    def load_cal_model(cname: str, spec: dict[str, Any]) -> torch.nn.Module:
        bl = torch.load(
            ckpt_root / cname / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_c_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    penc_seqs = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"])
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_cal_c1 = torch.from_numpy(
        c12_index_to_sequences(c12_pools["X_cal_pool_ids"][:1024])
    ).long().to(device)

    # ---- 1. Fit C1 Data-Driven Coordinate Encoder, Opaque World Packets, & Regime S ----
    t_c1 = time.perf_counter()
    c1_cal = [s for s in manifest["cohorts"]["C1"] if s["split"] == "train_cal"]
    cal_recs: list[dict[str, Any]] = []
    for s in c1_cal:
        m = load_cal_model("C1", s)
        with torch.no_grad():
            pr = F.softmax(m(x_penc), dim=-1).cpu().numpy()
        cal_recs.append({"spec": s, "probs_penc": pr})

    bnd_all = [r for r in cal_recs if r["spec"]["role"] == "boundary_axes_shared"]
    axes_sigs_all = np.stack([r["probs_penc"] for r in bnd_all], axis=0)
    axes_uv_all = np.array(
        [[r["spec"]["u"], r["spec"]["v"]] for r in bnd_all], dtype=np.float32
    )
    coord_sig_mean, coord_uv_mean, coord_w_enc = fit_c1_data_driven_coord_encoder(
        axes_sigs_all, axes_uv_all
    )

    rng_samp = np.random.default_rng(20261241)
    world_packets: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    oneshot_inter_dirs: dict[str, torch.Tensor] = {}
    oneshot_signal_vs_binom: dict[str, dict[str, dict[str, float]]] = {}
    # Exact 32 diagnostic prompts in P_enc (`q_mod == 0`: 32 x 16 = 512 diagnostic draws!)
    diag32_idx = np.nonzero(((penc_seqs[:, 0] + penc_seqs[:, 1]) & 3) == 0)[0][:32]
    assert diag32_idx.shape[0] == 32

    for arch_id in ("c_mlp_30k", "c_tf_30k"):
        world_packets[arch_id] = {}
        oneshot_signal_vs_binom[arch_id] = {}
        ax_arch = [
            r
            for r in cal_recs
            if r["spec"]["arch_id"] == arch_id
            and r["spec"]["role"] == "boundary_axes_shared"
        ]
        ax_sigs = np.stack([r["probs_penc"] for r in ax_arch], axis=0).astype(
            np.float32
        )
        ax_uv = np.array(
            [[r["spec"]["u"], r["spec"]["v"]] for r in ax_arch], dtype=np.float32
        )
        # Compute axes-only baseline at (0.5, 0.5) for interaction direction reference
        ua, va = ax_uv[:, 0], ax_uv[:, 1]
        phi_a = np.stack([np.ones_like(ua), ua, va, ua**2, va**2], axis=1)
        w_ax_p = np.linalg.solve(
            phi_a.T @ phi_a + 1e-3 * np.eye(5),
            phi_a.T @ ax_sigs.reshape(ax_sigs.shape[0], -1),
        )
        ax_05_pred = (
            np.array([1.0, 0.5, 0.5, 0.25, 0.25], dtype=np.float32) @ w_ax_p
        ).reshape(192, 8)

        for w_tag, w_sign in (("Wplus", 1.0), ("Wminus", -1.0)):
            os_rec = next(
                r
                for r in cal_recs
                if r["spec"]["arch_id"] == arch_id
                and r["spec"]["role"] == "oneshot_05_05"
                and r["spec"]["world_sign"] == w_sign
            )
            fg_recs = [
                r
                for r in cal_recs
                if r["spec"]["arch_id"] == arch_id
                and r["spec"]["role"] in ("oneshot_05_05", "full_grid_int")
                and r["spec"]["world_sign"] == w_sign
            ]
            p_os = os_rec["probs_penc"].astype(np.float32)  # (192, 8)
            meas_diag_p1 = float(p_os[diag32_idx, 1].mean())
            oneshot_signal_vs_binom[arch_id][w_tag] = {
                "measured_subject_diag32_p1_mean": round(meas_diag_p1, 6),
                "nominal_ideal_diag_p1": 0.5625 if w_sign > 0 else 0.4375,
                "diagnostic_prompts_queried": 32,
                "sampled512_diagnostic_draws": 512,
                "sampled32_diagnostic_draws": 32,
                "ideal_512draw_bayes_sign_error": 0.00226854,
                "ideal_32draw_bayes_sign_error": 0.24063,
            }

            # Sampled512: EXACT 32 diagnostic prompts x 16 draws = 512 diagnostic draws!
            # Non-queried rows retain `ax_05_pred` (`0` exact-logit leak!).
            p_os_512 = ax_05_pred.copy()
            for pr_idx in diag32_idx:
                c16 = rng_samp.multinomial(16, p_os[pr_idx]).astype(np.float32)
                p_os_512[pr_idx] = (c16 + 0.15 * ax_05_pred[pr_idx]) / 16.15

            # Sampled32: EXACT 32 diagnostic prompts x 1 draw = 32 diagnostic draws!
            p_os_32 = ax_05_pred.copy()
            for pr_idx in diag32_idx:
                c1 = rng_samp.multinomial(1, p_os[pr_idx]).astype(np.float32)
                p_os_32[pr_idx] = (c1 + 0.25 * ax_05_pred[pr_idx]) / 1.25

            fg_sigs = np.stack([r["probs_penc"] for r in fg_recs], axis=0).astype(
                np.float32
            )
            fg_uv = np.array(
                [
                    infer_c1_coords_data_driven(
                        r["probs_penc"], coord_sig_mean, coord_uv_mean, coord_w_enc
                    )
                    for r in fg_recs
                ],
                dtype=np.float32,
            )
            if w_sign > 0:
                oneshot_inter_dirs[arch_id] = torch.from_numpy(
                    (p_os - ax_05_pred).astype(np.float32)
                )

            world_packets[arch_id][w_tag] = {
                "axes_sigs": torch.from_numpy(ax_sigs),
                "axes_uv": torch.from_numpy(ax_uv),
                "oneshot_exact_probs": torch.from_numpy(p_os),
                "oneshot_sampled512_probs": torch.from_numpy(
                    p_os_512.astype(np.float32)
                ),
                "oneshot_sampled32_probs": torch.from_numpy(p_os_32.astype(np.float32)),
                "full_grid_sigs": torch.from_numpy(fg_sigs),
                "full_grid_uv_hat": torch.from_numpy(fg_uv),
            }

    # Train Regime S (`I/O-only` hyperdecoder) on real `train_cal` teachers
    c1_regime_s_decoders: dict[str, dict[str, torch.Tensor]] = {}
    for arch_id in ("c_mlp_30k", "c_tf_30k"):
        tmpl = build_c_arch(arch_id).to(device)
        dec_s = SharedBlockDiagSkipHyperdecoder(
            tmpl, z_dim=4, rank=8, trunk_hidden=64
        ).to(device)
        arch_recs = [r for r in cal_recs if r["spec"]["arch_id"] == arch_id]
        tp_list, zc_list = [], []
        for r in arch_recs:
            mt = load_cal_model("C1", r["spec"])
            with torch.no_grad():
                tp_list.append(F.softmax(mt(x_cal_c1[:256]), dim=-1))
            uh, vh = infer_c1_coords_data_driven(
                r["probs_penc"], coord_sig_mean, coord_uv_mean, coord_w_enc
            )
            ws = float(r["spec"]["world_sign"])
            zc_list.append([uh, vh, ws * uh * vh, 1.0])
        zt_cal = torch.tensor(zc_list, dtype=torch.float32, device=device)
        tp_st = torch.stack(tp_list, dim=0)
        opt_s = torch.optim.AdamW(dec_s.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(90):
            pt = torch.randperm(zt_cal.shape[0], device=device)[:8]
            ths = dec_s.raw_field(zt_cal[pt])
            ls = torch.tensor(0.0, device=device)
            for bi, ti in enumerate(pt.tolist()):
                lg = functional_forward_flat_params(tmpl, ths[bi], x_cal_c1[:256])
                ls = ls - (tp_st[ti] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
            ls = ls / len(pt)
            opt_s.zero_grad(set_to_none=True)
            ls.backward()
            opt_s.step()
        c1_regime_s_decoders[arch_id] = {
            k: v.detach().cpu() for k, v in dec_s.state_dict().items()
        }

    cal_sig_mat = np.stack([r["probs_penc"].reshape(-1) for r in cal_recs], axis=0)
    cal_sig_centered = cal_sig_mat - cal_sig_mat.mean(axis=0, keepdims=True)
    _, _, vt_svd = np.linalg.svd(cal_sig_centered, full_matrices=False)
    blind_axis_oriented = vt_svd[0].astype(np.float32).copy()
    if blind_axis_oriented[int(np.argmax(np.abs(blind_axis_oriented)))] < 0:
        blind_axis_oriented = -blind_axis_oriented
    # Freeze held-out readout projection direction strictly on balanced `train_cal`
    # subjects (`0` (u, v) labels, `0` dev/sealed looks!) so evaluation measures SIGNED rho!
    cal_mlp6 = [r for r in cal_recs if r["spec"]["arch_id"] == "c_mlp_30k"][:6]
    cal_tf6 = [r for r in cal_recs if r["spec"]["arch_id"] == "c_tf_30k"][:6]
    cal_dp_acc = np.zeros(8, dtype=np.float64)
    ax0_cal_m = blind_axis_oriented.reshape(192, 8)
    for r_cal in cal_mlp6 + cal_tf6:
        m_cal = load_cal_model("C1", r_cal["spec"])
        with torch.no_grad():
            base_c = F.softmax(m_cal(x_cal_c1[:256]), dim=-1).cpu().numpy()
        p_plus_c = np.clip(r_cal["probs_penc"] + 0.50 * 1.8 * ax0_cal_m, 1e-4, 1.0)
        p_plus_c /= p_plus_c.sum(axis=1, keepdims=True)
        m_ed_c = apply_gauge_equivariant_native_head_edit(
            m_cal, r_cal["spec"]["arch_id"], x_penc, p_plus_c
        )
        with torch.no_grad():
            ed_c = F.softmax(m_ed_c(x_cal_c1[:256]), dim=-1).cpu().numpy()
        cal_dp_acc += (ed_c - base_c).mean(axis=0)
    blind_eval_readout_dir = (
        cal_dp_acc / (float(np.linalg.norm(cal_dp_acc)) + 1e-8)
    ).astype(np.float32)
    c1_fit_sec = round(time.perf_counter() - t_c1, 3)

    # ---- 2. Fit C2 Canonical Keyed Set Encoder, Native Decoder, & Blind Scores ----
    t_c2 = time.perf_counter()
    c2_cal = [s for s in manifest["cohorts"]["C2"] if s["split"] == "train_cal"]
    key_train_seqs = c12_index_to_sequences(c12_pools["X_key_train_ids"][:1024])
    adapt_extra_seqs = c12_index_to_sequences(
        np.concatenate(
            [
                c12_pools["rare_strat_probe_ids"],
                c12_pools["cue_followup_pool_ids"][:64],
                c12_pools["P_blind_adaptive_384_ids"],
            ]
        )
    )
    key_aug_seqs = np.concatenate([key_train_seqs, adapt_extra_seqs], axis=0)
    x_key_aug = torch.from_numpy(key_aug_seqs).long().to(device)

    c2_cal_probs: list[np.ndarray] = []
    c2_cal_z_targets: list[np.ndarray] = []
    c2_cal_risks: list[float] = []
    fam_map = {
        "soft_twin": 0,
        "rare_cue": 1,
        "rare_zerocue": 2,
        "dark_indistinguishable": 3,
    }
    for s in c2_cal:
        m = load_cal_model("C2", s)
        with torch.no_grad():
            pr = F.softmax(m(x_key_aug), dim=-1).cpu().numpy()
        c2_cal_probs.append(pr)
        zt = np.zeros(6, dtype=np.float32)
        zt[fam_map[s["family"]]] = 1.0
        zt[4] = float(s["variant_id"])
        zt[5] = float(s["style_param"])
        c2_cal_z_targets.append(zt)
        c2_cal_risks.append(1.0 if s["is_abstention_control"] else 0.0)

    c2_z_mat = np.stack(c2_cal_z_targets, axis=0)
    c2_risk_vec = np.array(c2_cal_risks, dtype=np.float32)

    # Learn calibration prompt tail-variance informativeness on `P_blind_adaptive_384`
    # WITHOUT any pre-labeled cue/rare locator flag!
    bp_offset = key_train_seqs.shape[0] + 16 + 64
    bp_cal_slice = np.stack(
        [pr[bp_offset : bp_offset + 384, 7] for pr in c2_cal_probs], axis=0
    )  # (96, 384)
    blind_pool_384_scores = bp_cal_slice.std(axis=0).astype(np.float32)

    keyed_set_enc = CanonicalKeyedSetEncoder(z_dim=6).to(device)
    opt_ke = torch.optim.AdamW(keyed_set_enc.parameters(), lr=3e-3, weight_decay=1e-4)
    rng_ke = np.random.default_rng(20261242)
    n_pool = key_aug_seqs.shape[0]
    for step_i in range(320):
        b_idx = rng_ke.choice(len(c2_cal), size=16, replace=True)
        q_idx = rng_ke.choice(n_pool, size=96, replace=False)
        if step_i % 2 == 0:
            q_idx[:24] = np.arange(1024, min(1048, n_pool))
        pr_b = np.stack([key_aug_seqs[q_idx] for _ in b_idx], axis=0)
        rc_val = float(rng_ke.choice([1.0, 3.0, 8.0, 32.0]))
        rs_list = []
        for bi in b_idx:
            p_true = c2_cal_probs[bi][q_idx]
            if rc_val >= 32.0:
                rs_list.append(p_true)
            else:
                r_cnt = int(rc_val)
                rs_list.append(
                    np.stack(
                        [
                            rng_ke.multinomial(r_cnt, p_true[qi]) / float(r_cnt)
                            for qi in range(p_true.shape[0])
                        ],
                        axis=0,
                    ).astype(np.float32)
                )
        rs_b = np.stack(rs_list, axis=0)
        z_pred, risk_pred = keyed_set_enc.forward_sorted_batch(
            torch.from_numpy(pr_b).long().to(device),
            torch.from_numpy(rs_b).float().to(device),
            torch.full((16, 96, 1), rc_val, device=device),
            canonicalize=True,
        )
        loss_ke = F.mse_loss(
            z_pred, torch.from_numpy(c2_z_mat[b_idx]).to(device)
        ) + 0.6 * F.binary_cross_entropy(
            risk_pred, torch.from_numpy(c2_risk_vec[b_idx]).to(device)
        )
        opt_ke.zero_grad(set_to_none=True)
        loss_ke.backward()
        opt_ke.step()

    c2_tmpl = build_c_arch("c_tf_30k").to(device)
    c2_native_dec = SharedBlockDiagSkipHyperdecoder(
        c2_tmpl, z_dim=6, rank=8, trunk_hidden=64
    ).to(device)
    x_cal_c2 = torch.from_numpy(
        np.concatenate(
            [
                c12_index_to_sequences(c12_pools["X_cal_pool_ids"][:256]),
                adapt_extra_seqs[:48],
                c12_pools["dark_train_seqs"][:32],
            ],
            axis=0,
        )
    ).long().to(device)
    c2_tp_st = torch.stack(
        [
            F.softmax(load_cal_model("C2", s)(x_cal_c2), dim=-1).detach()
            for s in c2_cal
        ],
        dim=0,
    )
    z_c2_t = torch.from_numpy(c2_z_mat).to(device)
    opt_c2d = torch.optim.AdamW(c2_native_dec.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(110):
        pc2 = torch.randperm(z_c2_t.shape[0], device=device)[:8]
        ths = c2_native_dec.raw_field(z_c2_t[pc2])
        ld = torch.tensor(0.0, device=device)
        for bi, ti in enumerate(pc2.tolist()):
            lg = functional_forward_flat_params(c2_tmpl, ths[bi], x_cal_c2)
            ld = ld - (c2_tp_st[ti] * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
        ld = ld / len(pc2)
        opt_c2d.zero_grad(set_to_none=True)
        ld.backward()
        opt_c2d.step()

    keyed_krr = KeyedKernelLinearRidgeBaseline(n_anchors=128, ridge=1e-2)
    keyed_krr.fit(
        [key_aug_seqs[:192] for _ in c2_cal],
        [pr[:192] for pr in c2_cal_probs],
        c2_z_mat,
        c2_risk_vec,
        key_aug_seqs,
    )
    c2_fit_sec = round(time.perf_counter() - t_c2, 3)

    # ---- 3. Fit C3 Unified 2-Probe Analytic Decoders & Full 2x2 Neural Decoders ----
    t_c3 = time.perf_counter()
    c3_analytic_models: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    for cmode in (
        "z_enc_unified_2probes_128d",
        "z_true_privileged_factorized_128d",
        "z_true_opaque_hash_128d",
    ):
        z_tr, m_tr = make_c3_analytic_input_tensors(
            c3_splits["train_eij"], c3_splits["train_ai"], cmode, d_mat=64, device=device
        )
        decs = {
            "global_basis_r64": AnalyticMatrixGlobalBasisDecoder(128, 64, 64).to(device),
            "pure_uv_factorized_r8": AnalyticMatrixPureUVDecoder(128, 64, 8).to(device),
            "shared_diag_skip_r8": AnalyticMatrixSharedDiagSkipDecoder(128, 64, 8).to(
                device
            ),
        }
        c3_analytic_models[cmode] = {}
        for dname, dmod in decs.items():
            opt_m = torch.optim.AdamW(dmod.parameters(), lr=4e-3, weight_decay=1e-5)
            n_tr = z_tr.shape[0]
            for _ in range(36):
                perm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, 256):
                    idx = perm[st : st + 256]
                    pred = dmod(z_tr[idx])
                    denom = m_tr[idx].norm(dim=(1, 2), keepdim=True) + 1e-6
                    loss = ((pred - m_tr[idx]) / denom).pow(2).sum(dim=(1, 2)).mean()
                    opt_m.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_m.step()
            c3_analytic_models[cmode][dname] = {
                k: v.detach().cpu() for k, v in dmod.state_dict().items()
            }

    c3_cal = [s for s in manifest["cohorts"]["C3"] if s["split"] == "train_cal"]
    c3_neural_decoders: dict[str, dict[str, dict[str, dict[str, torch.Tensor]]]] = {}
    c3_neural_z_enc_weights: dict[str, dict[str, torch.Tensor]] = {}

    for aid in ("c_mlp_30k", "c_tf_30k"):
        tmpl = build_c_arch(aid).to(device)
        n_p = count_unique_params(tmpl)
        acal = [s for s in c3_cal if s["arch_id"] == aid]
        raw_z3_true = np.array(
            [[s["gain_alpha"], s["route_u"], s["route_v"]] for s in acal],
            dtype=np.float32,
        )
        enc_feats, base_enc_feats, tp_list, dw_list = [], [], [], []
        for s in acal:
            bl = torch.load(
                ckpt_root / "C3" / f"{s['subject_id']}.pt",
                map_location=device,
                weights_only=True,
            )
            med = build_c_arch(aid).to(device)
            med.load_state_dict(bl["state_dict"], strict=True)
            mbs = build_c_arch(aid).to(device)
            mbs.load_state_dict(bl["base_state_dict"], strict=True)
            med.eval()
            mbs.eval()
            with torch.no_grad():
                pe = F.softmax(med(x_penc), dim=-1).cpu().numpy()
                pb = F.softmax(mbs(x_penc), dim=-1).cpu().numpy()
                tp_list.append(F.softmax(med(x_cal_c1[:128]), dim=-1))
                dw_list.append(flatten_state_params(med) - flatten_state_params(mbs))
            enc_feats.append(np.concatenate([pe.reshape(-1), (pe - pb).reshape(-1)]))
            base_enc_feats.append(
                np.concatenate([pb.reshape(-1), np.zeros_like(pb).reshape(-1)])
            )

        ef_mat = np.stack(enc_feats, axis=0)
        ef_base_mat = np.stack(base_enc_feats, axis=0)
        ef_mean = ef_mat.mean(axis=0, keepdims=True)
        z3_y_mean = raw_z3_true.mean(axis=0, keepdims=True)
        efc = ef_mat - ef_mean
        w_z3 = np.linalg.solve(
            efc.T @ efc + 2.0 * np.eye(efc.shape[1]), efc.T @ (raw_z3_true - z3_y_mean)
        ).astype(np.float32)
        c3_neural_z_enc_weights[aid] = {
            "mean": torch.from_numpy(ef_mean[0].astype(np.float32)),
            "y_mean": torch.from_numpy(z3_y_mean[0].astype(np.float32)),
            "w": torch.from_numpy(w_z3),
        }
        pred_z3 = z3_y_mean + efc @ w_z3
        pred_z3_base = z3_y_mean + (ef_base_mat - ef_mean) @ w_z3
        z_enc_t = torch.tensor(
            [[pred_z3[i, 0], pred_z3[i, 1], pred_z3[i, 2], 1.0] for i in range(len(acal))],
            dtype=torch.float32,
            device=device,
        )
        z_enc_base_t = torch.tensor(
            [
                [pred_z3_base[i, 0], pred_z3_base[i, 1], pred_z3_base[i, 2], 1.0]
                for i in range(len(acal))
            ],
            dtype=torch.float32,
            device=device,
        )
        z_true_t = torch.tensor(
            [[s["gain_alpha"], s["route_u"], s["route_v"], 1.0] for s in acal],
            dtype=torch.float32,
            device=device,
        )
        z_true_base_t = torch.tensor(
            [[0.0, 0.25, 0.25, 1.0]], device=device
        ).expand(z_true_t.shape[0], -1)
        dw_st = torch.stack(dw_list, dim=0)
        tp_st = torch.stack(tp_list, dim=0)
        c3_neural_decoders[aid] = {}

        for coord_tag, z_in_t, zz in (
            ("z_enc", z_enc_t, z_enc_base_t),
            ("z_true", z_true_t, z_true_base_t),
        ):
            c3_neural_decoders[aid][coord_tag] = {}
            dfams = {
                "global_basis_r24": GlobalBasisHyperdecoder(n_p, 4, 24, 96).to(device),
                "per_layer_factorized_r8": PerLayerFactorizedHyperdecoder(
                    tmpl, 4, 8, 64
                ).to(device),
                "shared_block_diag_skip_r8": SharedBlockDiagSkipHyperdecoder(
                    tmpl, 4, 8, 64
                ).to(device),
            }
            for df_name, df_mod in dfams.items():
                opt_df = torch.optim.AdamW(
                    df_mod.parameters(), lr=3e-3, weight_decay=1e-4
                )
                for _ in range(95):
                    idx = torch.randperm(z_in_t.shape[0], device=device)[:8]
                    pdw = df_mod.predict_delta(zz[idx], z_in_t[idx])
                    lw = F.mse_loss(pdw, dw_st[idx])
                    rth = df_mod.raw_field(z_in_t[idx])
                    lf = torch.tensor(0.0, device=device)
                    for bi, ti in enumerate(idx.tolist()):
                        lg = functional_forward_flat_params(tmpl, rth[bi], x_cal_c1[:128])
                        lf = lf - (
                            tp_st[ti] * F.log_softmax(lg, dim=-1)
                        ).sum(dim=-1).mean()
                    ltot = 15.0 * lw + (lf / len(idx))
                    opt_df.zero_grad(set_to_none=True)
                    ltot.backward()
                    opt_df.step()
                c3_neural_decoders[aid][coord_tag][df_name] = {
                    k: v.detach().cpu() for k, v in df_mod.state_dict().items()
                }
    c3_fit_sec = round(time.perf_counter() - t_c3, 3)

    # ---- 4. Fit C4 Prompt-Conditioned Unseen Perturbation Predictors ----
    t_c4 = time.perf_counter()
    c4_cal = [s for s in manifest["cohorts"]["C4"] if s["split"] == "train_cal"]
    popt_c4 = select_stratified_p_opt_subsets(c12_pools["P_opt_ids"])
    x_c4_p512 = torch.from_numpy(
        c12_index_to_sequences(popt_c4["p_opt_512_interleaved_ids"])
    ).long().to(device)
    x_c4_d32 = x_penc[:32]
    x_c4_ext_clean = x_penc[32:160]
    c4_cal_eval_seqs = c12_index_to_sequences(c12_pools["X_cal_pool_ids"][:512])
    x_c4_cal_eval = torch.from_numpy(c4_cal_eval_seqs).long().to(device)

    c4_cal_models: list[C4MechanisticTwinMLP] = []
    c4_cal_pp_targets: list[np.ndarray] = []
    c4_cal_pop_targets: list[np.ndarray] = []
    for s in c4_cal:
        mt = load_cal_model("C4", s)
        assert isinstance(mt, C4MechanisticTwinMLP)
        c4_cal_models.append(mt)
        suite = evaluate_c4_unseen_perturbation_suite(mt, x_c4_d32, x_c4_cal_eval)
        c4_cal_pp_targets.append(suite["per_prompt_unseen_24d"])
        c4_cal_pop_targets.append(suite["population_summary_16d"])
    c4_y_pop_cal = np.stack(c4_cal_pop_targets, axis=0)

    c4_arms = [
        "blackbox_io_floor",
        "blackbox_io_equal_call_matched",
        "blackbox_io_weak_slice_control",
        "sham_random_unit_sketch",
        "gaussian_random_act_sketch",
        "activation_pca_sketch",
        "simple_direct_causal_readout",
        "muat_order1_and_order2_sketch",
    ]
    c4_pp_preds: dict[str, torch.Tensor] = {}
    c4_pop_preds: dict[str, torch.Tensor] = {}

    for bcap in (64, 256, 1024, 4096):
        for mq in (64, 192, 512):
            if mq != 192 and bcap not in (256, 1024):
                continue
            gkey = f"bytes_{bcap}__queries_{mq}"
            for arm in c4_arms:
                sk_vecs = []
                for idx_m, (sc, mt) in enumerate(
                    zip(c4_cal, c4_cal_models, strict=True)
                ):
                    op_seed = int(
                        hashlib.sha256(sc["opaque_id"].encode("ascii")).hexdigest()[:8],
                        16,
                    )
                    pb, _ = extract_c4_arm_sketch_bytes(
                        arm,
                        mt,
                        x_c4_p512[:mq],
                        x_c4_d32,
                        bcap,
                        x_extra_clean=x_c4_ext_clean,
                        rng_seed=op_seed + idx_m,
                    )
                    sk_vecs.append(deserialize_c4_sketch_bytes(pb, bcap))
                pp_model = PromptConditionedC4Predictor(byte_cap=bcap, ridge=2.0)
                pp_model.fit(sk_vecs, c4_cal_eval_seqs, c4_cal_pp_targets)
                assert pp_model.w_mat is not None
                c4_pp_preds[f"{gkey}::{arm}"] = torch.from_numpy(pp_model.w_mat)

                xf = np.stack(sk_vecs, axis=0)
                xfa = np.concatenate(
                    [xf, np.ones((xf.shape[0], 1), dtype=np.float32)], axis=1
                )
                w_pop = np.linalg.solve(
                    xfa.T @ xfa + 2.0 * np.eye(xfa.shape[1]), xfa.T @ c4_y_pop_cal
                ).astype(np.float32)
                c4_pop_preds[f"{gkey}::{arm}"] = torch.from_numpy(w_pop)
    c4_fit_sec = round(time.perf_counter() - t_c4, 3)

    # ---- 5. Fit C5 Chart, PCA-2, & Surface Header/Flag-Only Comparator ----
    t_c5 = time.perf_counter()
    c5_cal = [s for s in manifest["cohorts"]["C5"] if s["split"] == "train_cal"]
    x_c5_penc = torch.from_numpy(c5_pools["P_enc_seqs"]).long().to(device)
    x_c5_cal = torch.from_numpy(c5_pools["X_cal_seqs"]).long().to(device)

    c5_sigs, c5_coords = [], []
    hdr_sum = np.zeros((12, 8), dtype=np.float64)
    hdr_cnt = np.zeros((12, 1), dtype=np.float64)
    cal_hdr_idx = (
        c5_pools["X_cal_seqs"][:, 1] * 6
        + c5_pools["X_cal_seqs"][:, 2] * 2
        + c5_pools["X_cal_seqs"][:, 3]
    )
    for s in c5_cal:
        m = load_cal_model("C5", s)
        with torch.no_grad():
            pr = F.softmax(m(x_c5_penc), dim=-1).cpu().numpy()
            pr_cal = F.softmax(m(x_c5_cal), dim=-1).cpu().numpy()
        c5_sigs.append(pr.reshape(-1))
        c5_coords.append([s["clarify_pref"], s["concise_pref"]])
        for h_i in range(12):
            m_hi = cal_hdr_idx == h_i
            if np.any(m_hi):
                hdr_sum[h_i] += pr_cal[m_hi].sum(axis=0)
                hdr_cnt[h_i] += float(np.sum(m_hi))
    hdr_table = (hdr_sum / np.maximum(hdr_cnt, 1.0)).astype(np.float32)

    c5_sig_flat = np.stack(c5_sigs, axis=0)
    c5_coord_mat = np.array(c5_coords, dtype=np.float32)
    c5_sig_mean = c5_sig_flat.mean(axis=0, keepdims=True)
    c5_coord_mean = c5_coord_mat.mean(axis=0, keepdims=True)
    xc5 = c5_sig_flat - c5_sig_mean
    w_c5_enc = np.linalg.solve(
        xc5.T @ xc5 + 1.0 * np.eye(xc5.shape[1]),
        xc5.T @ (c5_coord_mat - c5_coord_mean),
    ).astype(np.float32)
    _, _, vt5 = np.linalg.svd(xc5, full_matrices=False)
    c5_pca2_vt = vt5[:2].astype(np.float32)

    # Fit blinded non-antisymmetric Neural Judge-B on train_cal pairwise preferences!
    judge_b_mlp = CalibratedNeuralPairwiseJudgeB().to(device)
    opt_jb = torch.optim.AdamW(judge_b_mlp.parameters(), lr=3e-3, weight_decay=1e-4)
    rng_jb = np.random.default_rng(20261288)
    jb_cal_seqs = c5_pools["X_cal_seqs"][:192]
    x_jb_cal = torch.from_numpy(jb_cal_seqs).long().to(device)
    jb_cal_probs = []
    for s in c5_cal[:24]:
        m_jb = load_cal_model("C5", s)
        with torch.no_grad():
            jb_cal_probs.append(F.softmax(m_jb(x_jb_cal), dim=-1).cpu().numpy())
    jb_xs, jb_ys = [], []
    for _ in range(96):
        ia, ib = rng_jb.choice(len(jb_cal_probs), size=2, replace=False)
        pa_j, pb_j = jb_cal_probs[ia], jb_cal_probs[ib]
        y_pref = score_c5_pairwise_preference_judge(pa_j, pb_j, jb_cal_seqs)
        jb_xs.append(
            CalibratedNeuralPairwiseJudgeB._encode_inputs(
                jb_cal_seqs, pa_j, pb_j, device=device
            )
        )
        jb_ys.append(torch.full((jb_cal_seqs.shape[0],), float(y_pref), device=device))
    jb_x_all = torch.cat(jb_xs, dim=0)
    jb_y_all = torch.cat(jb_ys, dim=0)
    for _ in range(45):
        p_idx = torch.randperm(jb_x_all.shape[0], device=device)[:512]
        pred_j = judge_b_mlp.net(jb_x_all[p_idx]).squeeze(-1)
        ls_j = F.mse_loss(pred_j, jb_y_all[p_idx])
        opt_jb.zero_grad(set_to_none=True)
        ls_j.backward()
        opt_jb.step()

    c5_penc_gen = torch.nn.Sequential(
        torch.nn.Linear(2, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 192 * 8),
    ).to(device)
    opt_g5 = torch.optim.AdamW(c5_penc_gen.parameters(), lr=4e-3, weight_decay=1e-4)
    z5_tr = torch.from_numpy(c5_coord_mat).to(device)
    y5_tr = torch.from_numpy(c5_sig_flat).float().to(device).reshape(-1, 192, 8)
    for _ in range(250):
        lg5 = c5_penc_gen(z5_tr).reshape(-1, 192, 8)
        loss5 = -(y5_tr * F.log_softmax(lg5, dim=-1)).sum(dim=-1).mean()
        opt_g5.zero_grad(set_to_none=True)
        loss5.backward()
        opt_g5.step()

    z_pca2_cal = xc5 @ c5_pca2_vt.T
    z_pca2_aug = np.concatenate([z_pca2_cal, np.ones((z_pca2_cal.shape[0], 1))], axis=1)
    w_pca2_gen = np.linalg.solve(
        z_pca2_aug.T @ z_pca2_aug + 0.5 * np.eye(3), z_pca2_aug.T @ c5_sig_flat
    ).astype(np.float32)
    c5_fit_sec = round(time.perf_counter() - t_c5, 3)

    # ---- Freeze Digest-Bound Method Bundle on `muat-zoo1-c-dev` ----
    fit_binding_payload = {
        "generator_rule_version": GENERATOR_RULE_VERSION,
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_744_checkpoints_agg_sha256": dev_ckpts_agg_sha256,
        "c12_escrow_sha256": c12_pools["escrow_candidate_reserve_sha256"],
        "c5_escrow_sha256": c5_pools["escrow_withheld_candidate_sha256"],
        "scientific_module_digests": {
            k: v
            for k, v in code_digests.items()
            if k.startswith("model_zoo/dataset_generation/zoo1_c_")
        },
    }
    fit_binding_digest = sha256_canonical_json(fit_binding_payload)
    bundle_rel = f"frozen_c_suite_v2_{fit_binding_digest[:12]}.pt"
    bundle_path = Path("/vol/c_dev") / bundle_rel

    frozen_bundle: dict[str, Any] = {
        "schema_version": "muat_m6_02a_frozen_c_suite_bundle_v2",
        "fit_binding_digest": fit_binding_digest,
        "fit_binding_payload": fit_binding_payload,
        "c1": {
            "coord_sig_mean": torch.from_numpy(coord_sig_mean[0]),
            "coord_uv_mean": torch.from_numpy(coord_uv_mean[0]),
            "coord_w_enc": torch.from_numpy(coord_w_enc),
            "blind_axis_oriented": torch.from_numpy(blind_axis_oriented),
            "blind_eval_readout_dir": torch.from_numpy(blind_eval_readout_dir),
            "oneshot_subject_signal_vs_binomial_bound": oneshot_signal_vs_binom,
            "world_calibration_packets": world_packets,
            "oneshot_interaction_dir": oneshot_inter_dirs,
            "regime_s_decoders": c1_regime_s_decoders,
        },
        "c2": {
            "keyed_set_encoder": {
                k: v.detach().cpu() for k, v in keyed_set_enc.state_dict().items()
            },
            "native_decoder": {
                k: v.detach().cpu() for k, v in c2_native_dec.state_dict().items()
            },
            "blind_pool_384_prompt_scores": torch.from_numpy(blind_pool_384_scores),
            "keyed_krr": {
                "anchor_seqs": torch.from_numpy(keyed_krr.anchor_seqs),
                "w_target": torch.from_numpy(keyed_krr.w_target.astype(np.float32)),
                "w_risk": torch.from_numpy(keyed_krr.w_risk.astype(np.float32)),
            },
        },
        "c3": {
            "analytic_models": c3_analytic_models,
            "neural_z_enc_weights": c3_neural_z_enc_weights,
            "neural_decoders": c3_neural_decoders,
        },
        "c4": {
            "per_prompt_predictors": c4_pp_preds,
            "pop_summary_predictors": c4_pop_preds,
        },
        "c5": {
            "sig_mean": torch.from_numpy(c5_sig_mean.astype(np.float32)),
            "coord_mean": torch.from_numpy(c5_coord_mean.astype(np.float32)),
            "w_c5_enc": torch.from_numpy(w_c5_enc),
            "c5_pca2_vt": torch.from_numpy(c5_pca2_vt),
            "w_pca2_gen": torch.from_numpy(w_pca2_gen),
            "header_flag_only_table": torch.from_numpy(hdr_table),
            "neural_judge_b": {
                k: v.detach().cpu() for k, v in judge_b_mlp.state_dict().items()
            },
            "c5_penc_gen": {
                k: v.detach().cpu() for k, v in c5_penc_gen.state_dict().items()
            },
        },
    }
    torch.save(frozen_bundle, bundle_path)
    raw_bundle_bytes = bundle_path.read_bytes()
    bundle_sha256 = hashlib.sha256(raw_bundle_bytes).hexdigest()
    c_dev_vol.commit()

    # ---- Score `dev_val` via Shared `score_frozen_c_suite_on_split` ----
    t_eval = time.perf_counter()
    dev_eval_seqs = c12_index_to_sequences(c12_pools["D_eval_dev_ids"])
    dev_rare_mask = (
        (dev_eval_seqs[:, 0] == 7)
        & (dev_eval_seqs[:, 1] == 7)
        & (dev_eval_seqs[:, 2] == 7)
        & ((dev_eval_seqs[:, 3] & 1) == 1)
    )
    dev_val_results = score_frozen_c_suite_on_split(
        split_name="dev_val",
        manifest=manifest,
        bundle=frozen_bundle,
        ckpt_root=ckpt_root,
        c12_pools=c12_pools,
        c5_pools=c5_pools,
        eval_c12_seqs=dev_eval_seqs,
        eval_c2_rare_pos_seqs=dev_eval_seqs[dev_rare_mask][:48],
        eval_c2_rare_neg_seqs=dev_eval_seqs[~dev_rare_mask][:192],
        eval_c2_dark_seqs=c12_pools["dark_dev_eval_seqs"],
        eval_c5_seqs=c5_pools["D_eval_dev_seqs"],
        c5_popt_64_seqs=c5_pools["P_opt_dev_seqs"],
        c5_pval_32_seqs=c5_pools["P_val_dev_seqs"],
        c5_ref_weights=(2.5, 1.5, 0.25),
        c5_private_weights=None,
        device=device,
        seed_offset=0,
    )
    eval_sec = round(time.perf_counter() - t_eval, 3)

    return {
        "schema_version": "muat_m6_02a_c_suite_dev_results_v2",
        "chronology_disclosure": (
            "DEV_ONLY_PARITY_REPAIRED_V2__PRIOR_SMOKE_COUNTS_11of15_12of15_ONLY__"
            "ZERO_PRIOR_DEV_VAL_SCORES_VIEWED__ZERO_CONFIRMATORY_LOOKS"
        ),
        "zero_sealed_access": {
            "sealed_test_checkpoints_generated": 0,
            "sealed_volume_mounted": False,
            "p_audit_sealed_accessed": False,
            "sealed_split_looks": 0,
        },
        "frozen_artifacts": {
            "generator_rule_version": GENERATOR_RULE_VERSION,
            "manifest_sha256": manifest["manifest_sha256"],
            "dev_744_checkpoints_agg_sha256": dev_ckpts_agg_sha256,
            "fit_binding_digest": fit_binding_digest,
            "fit_binding_payload": fit_binding_payload,
            "frozen_bundle_rel_path": bundle_rel,
            "frozen_bundle_bytes": len(raw_bundle_bytes),
            "frozen_bundle_sha256": bundle_sha256,
            "c12_escrow_candidate_reserve_sha256": c12_pools[
                "escrow_candidate_reserve_sha256"
            ],
            "c5_escrow_withheld_candidate_sha256": c5_pools[
                "escrow_withheld_candidate_sha256"
            ],
        },
        "setup_and_timing_ledger": {
            "train_cal_subjects": 516,
            "dev_val_subjects": 228,
            "total_dev_cal_subjects": 744,
            "c1_fit_sec": c1_fit_sec,
            "c2_fit_sec": c2_fit_sec,
            "c3_fit_sec": c3_fit_sec,
            "c4_fit_sec": c4_fit_sec,
            "c5_fit_sec": c5_fit_sec,
            "dev_val_scoring_sec": eval_sec,
            "total_fit_and_dev_wall_sec": round(time.perf_counter() - t_start, 3),
        },
        "dev_val_results": dev_val_results,
    }


@app.local_entrypoint()
def main() -> None:
    spent_before = query_provider_c_suite_spend_usd()
    if spent_before + 1.50 > HARD_DEV_STAGE_SUBCAP_USD:
        raise RuntimeError(f"Budget guard triggered: ${spent_before:.4f}")

    print("[Stage 1/4] Running repo-root Ruff + 9 parity & pre-data contract checks...")
    audit = run_preflight_lint_and_contract_audit.remote()
    manifest = audit["manifest"]

    manifest_out = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_c_suite_manifest.json"
    )
    manifest_out.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    all_dev_cal = [
        s
        for subs in manifest["cohorts"].values()
        for s in subs
        if s["split"] in ("train_cal", "dev_val")
    ]
    assert len(all_dev_cal) == 744

    sentinel_ids = set(manifest["predeclared_sentinels"])
    sentinel_specs = [s for s in all_dev_cal if s["subject_id"] in sentinel_ids]
    assert len(sentinel_specs) == 15

    print("[Stage 2/4] Running 15-model predeclared sentinel QC gate on L4...")
    sent_res = train_c_dev_subject_shard.remote(
        {"shard_id": "sentinel_15", "subjects": sentinel_specs, "force_retrain": False}
    )
    sent_rate = sent_res["n_qualified"] / max(1, sent_res["n_subjects"])
    failed_sents = [
        (r["subject_id"], r.get("qc"))
        for r in sent_res["records"]
        if not r["qualified"]
    ]
    print(
        f"Sentinel QC: {sent_res['n_qualified']}/{sent_res['n_subjects']} "
        f"({sent_rate:.1%}) in {sent_res['elapsed_sec']}s; failed={failed_sents}"
    )
    if sent_rate < 0.85:
        raise RuntimeError(f"Sentinel QC {sent_rate:.1%} < 85% gate; aborting bulk!")

    spent_mid = query_provider_c_suite_spend_usd()
    if spent_mid + 1.20 > HARD_DEV_STAGE_SUBCAP_USD:
        raise RuntimeError(f"Mid-run budget guard triggered: ${spent_mid:.4f}")

    remaining_specs = [s for s in all_dev_cal if s["subject_id"] not in sentinel_ids]
    n_shards = 8
    shards = [
        {
            "shard_id": f"dev_shard_{i}",
            "subjects": remaining_specs[i::n_shards],
            "force_retrain": False,
        }
        for i in range(n_shards)
    ]
    print(
        f"[Stage 3/4] Training/salvaging remaining {len(remaining_specs)} train_cal+dev_val "
        f"~30K checkpoints across {n_shards} parallel L4 shards (0 sealed_test!)..."
    )
    shard_outputs = list(train_c_dev_subject_shard.map(shards))
    tot_q = sent_res["n_qualified"] + sum(o["n_qualified"] for o in shard_outputs)
    tot_n = sent_res["n_subjects"] + sum(o["n_subjects"] for o in shard_outputs)
    tot_salvaged = sent_res["n_salvaged_cached"] + sum(
        o["n_salvaged_cached"] for o in shard_outputs
    )
    print(
        f"Dev/Cal population QC: {tot_q}/{tot_n} ({tot_q / tot_n:.1%}), "
        f"salvaged_bound_cache={tot_salvaged}"
    )
    if tot_q / tot_n < 0.85:
        raise RuntimeError(f"Bulk Dev/Cal QC {tot_q / tot_n:.1%} < 85%!")

    all_dev_records = [*sent_res["records"]]
    for o in shard_outputs:
        all_dev_records.extend(o["records"])
    spec_lookup = {s["subject_id"]: s for s in all_dev_cal}
    qc_by_group: dict[str, dict[str, Any]] = {}
    for rec in all_dev_records:
        sp = spec_lookup[rec["subject_id"]]
        strat = (
            sp.get("family")
            or sp.get("pair_kind")
            or sp.get("role")
            or "default"
        )
        g_key = f"{rec['cohort']}::{rec['split']}::{rec['arch_id']}::{strat}"
        g_ent = qc_by_group.setdefault(
            g_key, {"qualified": 0, "failed": 0, "total": 0, "js_vals": []}
        )
        g_ent["total"] += 1
        if rec["qualified"]:
            g_ent["qualified"] += 1
        else:
            g_ent["failed"] += 1
        qc_d = rec.get("qc", {})
        js_v = qc_d.get("qc_js_divergence", qc_d.get("measured_pairwise_clean_js"))
        if isinstance(js_v, (int, float)):
            g_ent["js_vals"].append(float(js_v))
    qc_breakdown = {
        gk: {
            "qualified": gv["qualified"],
            "failed": gv["failed"],
            "total": gv["total"],
            "qual_rate": round(gv["qualified"] / max(1, gv["total"]), 4),
            "mean_qc_js": (
                round(sum(gv["js_vals"]) / len(gv["js_vals"]), 6)
                if gv["js_vals"]
                else None
            ),
            "max_qc_js": (
                round(max(gv["js_vals"]), 6) if gv["js_vals"] else None
            ),
        }
        for gk, gv in sorted(qc_by_group.items())
    }

    print("[Stage 4/4] Fitting C1-C5 compilers, freezing .pt bundle, scoring dev_val...")
    dev_report = fit_and_evaluate_c_suite_dev.remote(manifest, audit["code_digests"])
    dev_report["pre_data_contract_audit"] = {
        "ruff_passed": audit["ruff_passed"],
        "escrow_reserves": audit["escrow_reserves"],
        "pre_data_invariants": audit["pre_data_invariants"],
    }
    dev_report["population_qc"] = {
        "intent_to_test_all_scheduled_subjects_retained": True,
        "sentinel_qualified": sent_res["n_qualified"],
        "sentinel_total": sent_res["n_subjects"],
        "total_dev_cal_qualified": tot_q,
        "total_dev_cal_failed": tot_n - tot_q,
        "total_dev_cal_subjects": tot_n,
        "salvaged_bound_cached_subjects": tot_salvaged,
        "sealed_test_subjects_generated": 0,
        "breakdown_by_cohort_split_arch_stratum": qc_breakdown,
    }
    dev_report["provider_billed_c_suite_usd"] = query_provider_c_suite_spend_usd()

    results_out = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_c_suite_dev_results.json"
    )
    results_out.write_text(
        json.dumps(dev_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {results_out} successfully!")
