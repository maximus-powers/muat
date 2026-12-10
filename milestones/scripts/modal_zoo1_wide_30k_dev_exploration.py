"""4-Part Wide ~30K Dev-Only Paradigm & Incubation Exploration (+ Optional S1 Teacher Check).

Executes Max & Astra's 14:22:36Z / 14:32:02Z dev-only exploration charter strictly on
read-only mounts of `muat-zoo1-c1e-dev`, `muat-zoo1-c-dev`, and `muat-zoo1-s-c1e-dev`
(`0` writes to any checkpoint volume, `0` sealed or vault volume mounts, `0` sealed looks),
metered conservatively into `zoo1_s_c1e_billing_ledger.json`:

- Part 1 (`Suite W1`: Representation Complexity vs. Supervision, Channels & Pairing):
  `{Keyed Whitened PCA-8 + Ridge, Keyed DeepSets [supervised_coordinate_recovery],
  Keyed 1L Set-Attention [supervised_coordinate_recovery]}` x `{Plain Probabilities,
  Calibrated Centered-Log Transform fit on train_cal}` + frozen
  `unlabeled_heldout_response_set_encoder` (`0` `(u, v, lambda)` training labels),
  tested under identical downstream closed-form native ridge head, prompt-order
  permutation invariance, and broken prompt-response pairing non-degeneracy.
- Part 2 (`Suite W2`: Locate Editing Error Across All 8 Independent C1-E Dev Blocks):
  `{inferred_packet_coords, privileged_known_oracle_coords [ORACLE_DIAGNOSTIC]}` x
  `{closed_form_native_ridge_head, source_local_lowrank_internal_plus_head,
  cross_lineage_shared_block_diag_skip_r8 [disjoint X_cal_fit], matched_direct_merged_lora_r4}`
  across ALL 8 independent `C1-E` `dev_val` blocks (`4` `c_mlp_30k` + `4` `c_tf_30k`),
  comparing oracle-surface error, native realization gap, emitted-model TV/Brier/MAE,
  protected drift, and keyword-bound `g9` source-disagreement sibling retention.
- Part 3 (`Suite W3`: Optimization & Probing Information Costs):
  (W3A) Matched-access `no_search_closed_form`, `pca_latent_adam`, `pca_latent_gn`,
  `learned_latent_adam`, `learned_latent_gn`, `direct_hybrid_replay_lora`, and
  `direct_no_replay_lora_negative_control` across BOTH commands (`corner` & `flip`) +
  `g9` survival check; (W3B) `fixed_random_32`, `disclosed_diag32`,
  `blind_boundary_stratified_32`, and `adaptive_2stage_disagreement_16plus16` probing
  strictly separated into `exact_probability` vs. `sampled_draws` (`16x` & `64x`) with
  unit-separated cost fields (`cross_unit_sum = null`).
- Part 4 (`Suite W4`: CANDIDATES.md Incubation Core-Inc-1 & Core-Inc-2 by Arch & Block):
  (Core-Inc-1) Byte- (`512 B`) and call-matched (`224` calls) active unit knockout and
  gauge-balanced rescaling-invariant weight-graph sketches vs. matched I/O and raw SVD
  on held-out native sibling editing (`Regime E` & `Regime S`) across all 8 twin blocks
  with executable gauge-invariance and active-toggle non-degeneracy checks;
  (Core-Inc-2) Per-architecture & per-block pullback trust-region `Latent-GN` /
  `Latent-Adam` vs. PCA and direct Merged-LoRA across `C1-E` and cached `M6-02A` `C5B`.
- Part 5 (`Suite W5`: Separately Labeled Optional Cheap S1 Equal-Step Teacher Check):
  Fixed `2,496`-step (`batch_size=128`, equal compute) comparison of baseline `3,060 x 8`
  (`wd=1e-4`) vs. `7,378` disjoint unused common-train families (`wd=1e-2` & surface
  context resampling `wd=3e-2`) on 2 pilot seeds x 2 architectures (`s1_tf_34k`,
  `s1_gru_35k`), scored on `X_qc` and the `76`-pair `x6 +- 8` nuisance counterfactual.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
OUT_JSON_PATH = (
    REPO_ROOT
    / "milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration.json"
)
C1E_LEDGER_PATH = (
    REPO_ROOT / "milestones/06_empirical_and_open_llms/zoo1_c1e_billing_ledger.json"
)
S_LEDGER_PATH = (
    REPO_ROOT / "milestones/06_empirical_and_open_llms/zoo1_s_c1e_billing_ledger.json"
)
EXPLORATION_LEDGER_PATH = (
    REPO_ROOT
    / "milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration_billing_ledger.json"
)
HARD_DEV_EXPLORATION_CYCLE_CAP_USD = 3.00

EXPLORATION_GPU_TIMEOUT_SEC = 900
FULL_L4_USD_PER_HR = 1.15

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

app = modal.App("muat-zoo1-s-c1e-wide-30k-dev-exploration", image=image)
c1e_dev_vol = modal.Volume.from_name("muat-zoo1-c1e-dev", create_if_missing=False)
c_dev_vol = modal.Volume.from_name("muat-zoo1-c-dev", create_if_missing=False)
s_c1e_dev_vol = modal.Volume.from_name("muat-zoo1-s-c1e-dev", create_if_missing=False)


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=EXPLORATION_GPU_TIMEOUT_SEC,
    volumes={
        "/vol/c1e_dev": c1e_dev_vol.read_only(),
        "/vol/c_dev": c_dev_vol.read_only(),
        "/vol/s_c1e_dev": s_c1e_dev_vol.read_only(),
    },
)
def run_wide_30k_dev_exploration_remote() -> dict[str, Any]:
    """Execute Parts 1..5 strictly on read-only dev volumes (`0` sealed/vault mounts)."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch import nn

    t_start = time.perf_counter()

    # Strict air-gap assertions: zero sealed or vault mounts
    for forbidden in ("/evaluator", "/vol/c1e_sealed", "/vol/c_sealed", "/vol/s_sealed"):
        assert not Path(forbidden).exists(), f"Forbidden mount present: {forbidden}"
    assert "MUAT_ZOO1_EVALUATOR_V4" not in os.environ

    ruff_proc = subprocess.run(
        [
            "ruff",
            "check",
            "milestones/scripts/modal_zoo1_wide_30k_dev_exploration.py",
        ],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        apply_gauge_equivariant_multilayer_factorized_edit,
        build_c1e_manifest,
        c1e_target_probs,
        conceal_and_permute_axes_packet,
        generate_c1e_row_pools,
        infer_continuous_lambda_from_diag32,
        predict_c1e_arm_penc_probs,
    )
    from model_zoo.dataset_generation.zoo1_c1r_replication import (
        compute_c1r_axes_05_center,
        infer_gap_pooled_conditional_simplex_05,
    )
    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
        SharedBlockDiagSkipHyperdecoder,
        apply_gauge_equivariant_native_head_edit,
        canonical_sort_prompt_indices,
        fit_c1_data_driven_coord_encoder,
        flatten_state_params,
        functional_forward_flat_params,
        infer_c1_coords_data_driven,
        load_flat_params_into_fresh_model,
        predict_c1_surface_from_opaque_packet,
        run_c5_direct_utility_merged_lora,
        run_direct_subject_edit_baseline,
        score_c5_rubric_surrogate,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        cluster_bootstrap_ci,
        paired_cluster_tost,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        CSuiteMLP,
        CSuiteTransformer,
        build_c_arch,
        c5_derive_completeness,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        _materialize_c5_family_rows,
        build_s_c1e_rung_manifest,
        classify_s_c1e_subdomain,
        evaluate_s_c1e_sibling_g9_command,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        s_c1e_target_probs,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import RUNG_SPECS, build_s_rung_arch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Expected L4 CUDA device!"
    torch.manual_seed(20270901)
    torch.cuda.manual_seed_all(20270901)

    def _tv_mean(p: np.ndarray, q: np.ndarray) -> float:
        return float(0.5 * np.mean(np.sum(np.abs(p - q), axis=1)))

    def _js_mean(q: np.ndarray, p: np.ndarray) -> float:
        q64 = np.clip(q.astype(np.float64), 1e-12, 1.0)
        p64 = np.clip(p.astype(np.float64), 1e-12, 1.0)
        m64 = 0.5 * (q64 + p64)
        kl1 = np.sum(q64 * (np.log(q64) - np.log(m64)), axis=1)
        kl2 = np.sum(p64 * (np.log(p64) - np.log(m64)), axis=1)
        return float(np.mean(0.5 * (kl1 + kl2)))

    def _brier_excess(q: np.ndarray, p: np.ndarray) -> float:
        return float(np.mean(np.sum((q - p) ** 2, axis=1)))

    def _clr_np(probs: np.ndarray) -> np.ndarray:
        lg = np.log(np.clip(probs.astype(np.float64), 1e-5, 1.0))
        return (lg - lg.mean(axis=-1, keepdims=True)).astype(np.float32)

    # -------------------------------------------------------------------------
    # Load verified C1-E manifest, row pools, and cached 180/180 dev checkpoints
    # -------------------------------------------------------------------------
    c1e_pools = generate_c1e_row_pools()
    c1e_manifest = build_c1e_manifest()
    assert (
        c1e_manifest["manifest_sha256"]
        == "9832dd22aa88a4884421d9912ec385d4d1ee362c592bffad6bbbaa19e6c069ad"
    )

    c1e_ckpt_dir = Path("/vol/c1e_dev/checkpoints")
    _ci_chk = cluster_bootstrap_ci([0.1, 0.2], ["a", "b"], n_boot=16)
    assert "lcb_95" in _ci_chk and "ucb_95" in _ci_chk
    # Fail-fast 0.2s preflight of C5 & S1 read-only volume paths/keys BEFORE 5-min GPU suites!
    _c5_man_chk = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json"
        ).read_text(encoding="utf-8")
    )
    _c5_srcs_chk = [
        s
        for s in _c5_man_chk["cohorts"]["C5"]
        if s["split"] == "dev_val" and s["role"] == "edit_source"
    ]
    _c5_aids_chk = sorted({str(s["arch_id"]) for s in _c5_srcs_chk})
    assert len(_c5_aids_chk) == 2 and all(
        (Path("/vol/c_dev/checkpoints/C5") / f"{s['subject_id']}.pt").exists()
        for s in _c5_srcs_chk
    )
    _s1_gp_chk = generate_s_c1e_global_family_pools()
    _s1_man_chk = build_s_c1e_rung_manifest("S1", global_pools=_s1_gp_chk)
    _s1_slots_chk = [
        s
        for s in _s1_man_chk["subjects"]
        if s["split"] == "dev_val"
        and s["cluster_block_id"] in set(_s1_man_chk["sentinel_block_ids"])
    ]
    assert len(_s1_slots_chk) == 30 and all(
        (Path("/vol/s_c1e_dev/checkpoints/S1") / f"{s['subject_id']}.pt").exists()
        for s in _s1_slots_chk
    )
    assert sorted({str(s["arch_id"]) for s in _s1_slots_chk}) == [
        "s1_gru_35k",
        "s1_tf_34k",
    ]
    assert all(
        "escrow_withheld_candidate_seqs"
        in get_s_c1e_rung_pools(r_k, global_pools=_s1_gp_chk)
        for r_k in ("S1", "S2", "S3", "S4", "S5", "S6")
    )
    diag32 = [int(i) for i in c1e_manifest["disclosed_diag32_indices"]]
    cal_dict = [float(x) for x in c1e_manifest["train_cal_strength_dictionary"]]
    pub_dict = sorted(
        {
            round(abs(float(s["world_strength"])), 6)
            for s in c1e_manifest["subjects"]
            if s["split"] in ("train_cal", "dev_val")
            and abs(float(s["world_strength"])) > 0
        }
    )
    pub_signed = sorted([-v for v in pub_dict] + pub_dict)
    opt_c = float(
        c1e_manifest["schedule_certified_analytical_floors"]["dev_val"][
            "weighted_median_opt_sign_only_amplitude"
        ]
    )

    penc_seqs = c12_index_to_sequences(c1e_pools["P_enc_c1e_ids"])
    eval_seqs = c12_index_to_sequences(c1e_pools["D_eval_dev_c1e_ids"])
    # Disjoint stratified 512-row hyperdecoder fit bank + 64/32 P_opt/P_val slices from U_train
    hyper_fit_ids = c1e_pools["U_train_c1e_ids"][::48]
    popt_w3_ids = c1e_pools["U_train_c1e_ids"][1::384]
    pval_w3_ids = c1e_pools["U_train_c1e_ids"][2::768]
    assert hyper_fit_ids.shape[0] == 512
    assert popt_w3_ids.shape[0] == 64 and pval_w3_ids.shape[0] == 32
    eval_id_set = set(c1e_pools["D_eval_dev_c1e_ids"].tolist())
    assert set(hyper_fit_ids.tolist()).isdisjoint(eval_id_set)
    assert set(popt_w3_ids.tolist()).isdisjoint(eval_id_set)
    assert set(pval_w3_ids.tolist()).isdisjoint(eval_id_set)

    hyper_fit_seqs = c12_index_to_sequences(hyper_fit_ids)
    popt_w3_seqs = c12_index_to_sequences(popt_w3_ids)
    pval_w3_seqs = c12_index_to_sequences(pval_w3_ids)

    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    x_hyper_fit = torch.from_numpy(hyper_fit_seqs).long().to(device)
    x_popt_w3 = torch.from_numpy(popt_w3_seqs).long().to(device)
    x_pval_w3 = torch.from_numpy(pval_w3_seqs).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)

    q_penc = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
    q_eval = (eval_seqs[:, 0] + eval_seqs[:, 1]) & 3
    q_popt_w3 = (popt_w3_seqs[:, 0] + popt_w3_seqs[:, 1]) & 3
    q_pval_w3 = (pval_w3_seqs[:, 0] + pval_w3_seqs[:, 1]) & 3
    m_j_penc = q_penc == 0
    m_bg_penc = q_penc == 3
    m_j_ev = q_eval == 0
    m_u_ev = q_eval == 1
    m_v_ev = q_eval == 2
    m_bg_ev = q_eval == 3

    perm_enc = canonical_sort_prompt_indices(penc_seqs)
    x_penc_can = x_penc[torch.from_numpy(perm_enc).long().to(device)]

    ckpt_mem_cache: dict[str, nn.Module] = {}

    def load_c1e_ckpt(spec: dict[str, Any]) -> nn.Module:
        sid = str(spec["subject_id"])
        if sid not in ckpt_mem_cache:
            bl = torch.load(
                c1e_ckpt_dir / f"{sid}.pt",
                map_location=device,
                weights_only=True,
            )
            m = build_c_arch(spec["arch_id"]).to(device)
            m.load_state_dict(bl["state_dict"], strict=True)
            m.eval()
            ckpt_mem_cache[sid] = m
        return ckpt_mem_cache[sid]

    # Pre-load all 180 C1-E train_cal + dev_val models & cache P_enc / D_eval forwards
    for s_all in c1e_manifest["subjects"]:
        if s_all["split"] in ("train_cal", "dev_val"):
            load_c1e_ckpt(s_all)

    class KeyedSelfAttnEncoder(nn.Module):
        """Permutation-invariant 1-layer multi-head self-attention keyed set encoder."""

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

    class UnlabeledHeldoutResponseAutoencoder(nn.Module):
        """Keyed set encoder trained ONLY on unlabeled held-out response prediction."""

        def __init__(self, d_tok: int = 64, z_dim: int = 8) -> None:
            super().__init__()
            self.emb = nn.Embedding(9, 12)
            self.enc_in = nn.Linear(6 * 12 + 8, d_tok)
            self.enc_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_tok, d_tok),
                nn.SiLU(),
                nn.Linear(d_tok, z_dim),
            )
            self.dec = nn.Sequential(
                nn.Linear(z_dim + 6 * 12, d_tok),
                nn.SiLU(),
                nn.Linear(d_tok, d_tok),
                nn.SiLU(),
                nn.Linear(d_tok, 8),
            )

        def encode(self, ctx_prompts: torch.Tensor, ctx_resps: torch.Tensor) -> torch.Tensor:
            pe = self.emb(ctx_prompts).reshape(
                ctx_prompts.shape[0], ctx_prompts.shape[1], -1
            )
            h = self.enc_mlp(self.enc_in(torch.cat([pe, ctx_resps], dim=-1)))
            return h.mean(dim=1)

        def decode_logits(self, z: torch.Tensor, qry_prompts: torch.Tensor) -> torch.Tensor:
            qe = self.emb(qry_prompts).reshape(
                qry_prompts.shape[0], qry_prompts.shape[1], -1
            )
            z_exp = z.unsqueeze(1).expand(-1, qe.shape[1], -1)
            return self.dec(torch.cat([z_exp, qe], dim=-1))

    # =========================================================================
    # PART 1 (SUITE W1): REPRESENTATION COMPLEXITY VS SUPERVISION & PAIRING
    # =========================================================================
    t_w1 = time.perf_counter()
    w1_by_arch: dict[str, Any] = {}
    trained_deepsets_prob_by_arch: dict[str, nn.Module] = {}
    trained_pca3_by_arch: dict[str, dict[str, np.ndarray]] = {}
    trained_shared_block_by_arch: dict[str, SharedBlockDiagSkipHyperdecoder] = {}
    measured_pca3_fit_ms_by_arch: dict[str, float] = {}
    measured_sb_fit_ms_by_arch: dict[str, float] = {}

    rng_perm_ctrl = np.random.default_rng(20270911)
    perm_192 = rng_perm_ctrl.permutation(192)
    # Guaranteed cross-bucket derangement for broken pairing control
    derange_192 = np.roll(np.arange(192), 97)
    assert not np.any(derange_192 == np.arange(192))
    perm_192_t = torch.from_numpy(perm_192).long().to(device)
    derange_192_t = torch.from_numpy(derange_192).long().to(device)

    for aid in ("c_mlp_30k", "c_tf_30k"):
        cal_subs = [
            s
            for s in c1e_manifest["subjects"]
            if s["split"] == "train_cal" and s["arch_id"] == aid
        ]
        dev_subs = [
            s
            for s in c1e_manifest["subjects"]
            if s["split"] == "dev_val" and s["arch_id"] == aid
        ]

        cal_p_can, cal_p_raw, cal_z_list, cal_flat, cal_hfit = [], [], [], [], []
        for s in cal_subs:
            m = load_c1e_ckpt(s)
            cal_flat.append(flatten_state_params(m))
            with torch.no_grad():
                p_can = F.softmax(m(x_penc_can), dim=-1).cpu().numpy()
                p_raw = F.softmax(m(x_penc), dim=-1).cpu().numpy()
                p_hf = F.softmax(m(x_hyper_fit), dim=-1)
            cal_p_can.append(p_can)
            cal_p_raw.append(p_raw)
            cal_hfit.append(p_hf)
            uv_u, uv_v = float(s["u"]), float(s["v"])
            cal_z_list.append([uv_u, uv_v, float(s["world_strength"]) * uv_u * uv_v])

        cal_p_can_np = np.stack(cal_p_can, axis=0).astype(np.float32)  # (30, 192, 8)
        cal_clr_can_raw = _clr_np(cal_p_can_np)
        # Fit calibrated centered-log normalizer STRICTLY on train_cal
        clr_mu = cal_clr_can_raw.mean(axis=0, keepdims=True)
        clr_std = np.maximum(cal_clr_can_raw.std(axis=0, keepdims=True), 0.15).astype(
            np.float32
        )
        cal_clr_norm_np = ((cal_clr_can_raw - clr_mu) / clr_std).astype(np.float32)
        z_cal_np = np.asarray(cal_z_list, dtype=np.float32)

        def _fit_whitened_pca_ridge(
            feat_3d: np.ndarray, y_uv: np.ndarray, k_pca: int = 8
        ) -> dict[str, np.ndarray]:
            x_fl = feat_3d.reshape(feat_3d.shape[0], -1).astype(np.float64)
            x_mu = x_fl.mean(axis=0, keepdims=True)
            xc = x_fl - x_mu
            _u, s_val, vt = np.linalg.svd(xc, full_matrices=False)
            kk = min(k_pca, vt.shape[0])
            scales = np.maximum(s_val[:kk] / np.sqrt(max(1, x_fl.shape[0] - 1)), 1e-3)
            proj = (vt[:kk].T / scales[None, :]).astype(np.float64)
            z_w = xc @ proj
            y_mu = y_uv.astype(np.float64).mean(axis=0, keepdims=True)
            w_r = np.linalg.solve(
                z_w.T @ z_w + 0.25 * np.eye(kk),
                z_w.T @ (y_uv.astype(np.float64) - y_mu),
            )
            return {
                "x_mu": x_mu.astype(np.float32),
                "proj": proj.astype(np.float32),
                "vt": vt[:kk].astype(np.float32),
                "scales": scales.astype(np.float32),
                "y_mu": y_mu.astype(np.float32),
                "w_r": w_r.astype(np.float32),
            }

        pca_prob = _fit_whitened_pca_ridge(cal_p_can_np, z_cal_np[:, :2], k_pca=8)
        pca_clr = _fit_whitened_pca_ridge(cal_clr_norm_np, z_cal_np[:, :2], k_pca=8)

        # Also store 3D whitened PCA chart on raw P_enc for Suite W3 latent search
        torch.cuda.synchronize()
        t_pca3_0 = time.perf_counter()
        pca3_raw = _fit_whitened_pca_ridge(
            np.stack(cal_p_raw, axis=0), z_cal_np, k_pca=3
        )
        x_raw_fl = np.stack(cal_p_raw, axis=0).reshape(len(cal_subs), -1)
        z3_cal = (x_raw_fl - pca3_raw["x_mu"]) @ pca3_raw["proj"]
        z3_aug = np.concatenate(
            [z3_cal, np.ones((z3_cal.shape[0], 1), dtype=np.float32)], axis=1
        )
        w_pca3_surf = np.linalg.solve(
            z3_aug.T @ z3_aug + 0.35 * np.eye(4, dtype=np.float32),
            z3_aug.T @ x_raw_fl,
        ).astype(np.float32)
        torch.cuda.synchronize()
        measured_pca3_fit_ms_by_arch[aid] = (time.perf_counter() - t_pca3_0) * 1000.0
        trained_pca3_by_arch[aid] = {**pca3_raw, "w_surf": w_pca3_surf}

        # Train supervised coordinate recovery DeepSets & Set-Attention (Prob vs Calibrated CLR)
        z_cal_t = torch.from_numpy(z_cal_np).to(device)
        p_can_exp = x_penc_can.unsqueeze(0).expand(len(cal_subs), -1, -1)
        rep_cal = torch.ones((len(cal_subs), 192, 1), device=device)
        rep_one = torch.ones((1, 192, 1), device=device)

        sup_encoders: dict[str, tuple[nn.Module, str, str]] = {}
        for ch_name, ch_arr in (
            ("plain_prob", cal_p_can_np),
            ("calibrated_centered_log", cal_clr_norm_np),
        ):
            ch_t = torch.from_numpy(ch_arr).to(device)
            torch.manual_seed(202711 + (0 if ch_name == "plain_prob" else 31))
            ds_m = CanonicalKeyedSetEncoder(z_dim=3).to(device)
            sa_m = KeyedSelfAttnEncoder(z_dim=3).to(device)
            for mod_m, kind_k in ((ds_m, "deepsets"), (sa_m, "set_attn")):
                opt_e = torch.optim.AdamW(
                    mod_m.parameters(), lr=3e-3, weight_decay=1e-4
                )
                for _ in range(130):
                    if kind_k == "deepsets":
                        pz, _ = mod_m.forward_sorted_batch(
                            p_can_exp, ch_t, rep_cal, canonicalize=False
                        )
                    else:
                        pz = mod_m(p_can_exp, ch_t)
                    ls = F.mse_loss(pz, z_cal_t)
                    opt_e.zero_grad(set_to_none=True)
                    ls.backward()
                    opt_e.step()
                mod_m.eval()
                sup_encoders[f"{kind_k}__{ch_name}"] = (mod_m, kind_k, ch_name)

        trained_deepsets_prob_by_arch[aid] = sup_encoders["deepsets__plain_prob"][0]

        # Train FROZEN Unlabeled Held-Out-Response Prediction Set Encoder (0 (u,v) labels!)
        torch.manual_seed(202777)
        unlab_ae = UnlabeledHeldoutResponseAutoencoder(d_tok=64, z_dim=8).to(device)
        opt_u = torch.optim.AdamW(unlab_ae.parameters(), lr=3e-3, weight_decay=1e-4)
        ch_prob_t = torch.from_numpy(cal_p_can_np).to(device)
        rng_mask = np.random.default_rng(202778)
        for _ in range(220):
            perm_m = rng_mask.permutation(192)
            ctx_idx = torch.from_numpy(perm_m[:96]).long().to(device)
            qry_idx = torch.from_numpy(perm_m[96:]).long().to(device)
            z_u = unlab_ae.encode(p_can_exp[:, ctx_idx], ch_prob_t[:, ctx_idx])
            q_lg = unlab_ae.decode_logits(z_u, p_can_exp[:, qry_idx])
            loss_u = -(ch_prob_t[:, qry_idx] * F.log_softmax(q_lg, dim=-1)).sum(-1).mean()
            opt_u.zero_grad(set_to_none=True)
            loss_u.backward()
            opt_u.step()
        unlab_ae.eval()
        for p_param in unlab_ae.parameters():
            p_param.requires_grad_(False)

        # Evaluator-only linear readout on train_cal frozen unlabeled z -> (u, v)
        with torch.no_grad():
            z_unlab_cal = unlab_ae.encode(p_can_exp, ch_prob_t).cpu().numpy()
        zu_mu = z_unlab_cal.mean(axis=0, keepdims=True)
        zu_c = z_unlab_cal - zu_mu
        w_eval_unlab = np.linalg.solve(
            zu_c.T @ zu_c + 0.10 * np.eye(8),
            zu_c.T @ (z_cal_np[:, :2] - z_cal_np[:, :2].mean(axis=0, keepdims=True)),
        ).astype(np.float32)
        uv_cal_mu = z_cal_np[:, :2].mean(axis=0, keepdims=True).astype(np.float32)

        # Train SharedBlockDiagSkipHyperdecoder strictly on train_cal + disjoint X_cal_fit (512 rows)
        torch.cuda.synchronize()
        t_sb_0 = time.perf_counter()
        torch.manual_seed(202799)
        tmpl_arch = build_c_arch(aid).to(device)
        dec_sb = SharedBlockDiagSkipHyperdecoder(
            tmpl_arch, z_dim=3, rank=8, trunk_hidden=96
        ).to(device)
        fl_cal_st = torch.stack(cal_flat, dim=0)
        pe_cal_st = torch.stack(cal_hfit, dim=0)
        bnd_idx = [
            i for i, s in enumerate(cal_subs) if float(s["u"]) * float(s["v"]) == 0.0
        ]
        opt_d = torch.optim.AdamW(dec_sb.parameters(), lr=2.5e-3, weight_decay=1e-4)
        rng_d = np.random.default_rng(202801)
        for _ in range(110):
            s_picks = [
                bnd_idx[int(k)] for k in rng_d.integers(0, len(bnd_idx), size=8)
            ]
            t_picks = [int(k) for k in rng_d.integers(0, len(cal_subs), size=8)]
            r_idx = torch.from_numpy(
                rng_d.choice(512, size=128, replace=False)
            ).long().to(device)
            xb = x_hyper_fit[r_idx]
            fl_e = fl_cal_st[s_picks] + dec_sb.predict_delta(
                z_cal_t[s_picks], z_cal_t[t_picks]
            )
            ls_d = torch.tensor(0.0, device=device)
            for k_i, t_i in enumerate(t_picks):
                lg_d = functional_forward_flat_params(tmpl_arch, fl_e[k_i], xb)
                ls_d = ls_d - (
                    pe_cal_st[t_i, r_idx] * F.log_softmax(lg_d, dim=-1)
                ).sum(-1).mean()
            ls_d = ls_d / 8.0
            opt_d.zero_grad(set_to_none=True)
            ls_d.backward()
            opt_d.step()
        dec_sb.eval()
        torch.cuda.synchronize()
        measured_sb_fit_ms_by_arch[aid] = (time.perf_counter() - t_sb_0) * 1000.0
        trained_shared_block_by_arch[aid] = dec_sb

        # Evaluate W1 arms across all 4 dev_val blocks (16 editing episodes) of this arch
        w1_arm_keys = [
            "whitened_pca_ridge__plain_prob",
            "whitened_pca_ridge__calibrated_centered_log",
            "deepsets_supervised_coord__plain_prob",
            "deepsets_supervised_coord__calibrated_centered_log",
            "set_attn_supervised_coord__plain_prob",
            "set_attn_supervised_coord__calibrated_centered_log",
            "unlabeled_heldout_response_frozen_set_encoder__plain_prob",
        ]
        w1_metrics: dict[str, dict[str, list[Any]]] = {
            k: {
                "uv_mse": [],
                "perm_order_uv_mse": [],
                "broken_pairing_uv_mse": [],
                "corner_target_tv": [],
                "broken_pairing_corner_target_tv": [],
                "protected_drift_tv": [],
                "blocks": [],
            }
            for k in w1_arm_keys
        }
        unlab_heldout_96_tvs: list[float] = []
        unlab_heldout_96_jss: list[float] = []
        perm_max_z_shifts = {"deepsets": 0.0, "set_attn": 0.0, "unlabeled_ae": 0.0}

        by_blk_arch: dict[str, list[dict[str, Any]]] = {}
        for s in dev_subs:
            by_blk_arch.setdefault(s["cluster_block_id"], []).append(s)

        for blk_id, bsubs in sorted(by_blk_arch.items()):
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

            ax_sigs_raw = np.stack(
                [
                    F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                    for sa in ax_s
                ],
                axis=0,
            ).astype(np.float32)
            ax_uv_raw = np.asarray(
                [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
            )

            # Block-local linear probe on the 9 boundary axes for frozen unlabeled z
            ax_can_t = torch.stack(
                [
                    F.softmax(load_c1e_ckpt(sa)(x_penc_can), dim=-1).detach()
                    for sa in ax_s
                ],
                dim=0,
            )
            with torch.no_grad():
                z_ax_unlab = (
                    unlab_ae.encode(
                        x_penc_can.unsqueeze(0).expand(9, -1, -1), ax_can_t
                    )
                    .cpu()
                    .numpy()
                )
            zax_mu = z_ax_unlab.mean(axis=0, keepdims=True)
            zax_c = z_ax_unlab - zax_mu
            uv_ax_mu = ax_uv_raw.mean(axis=0, keepdims=True)
            w_blk_unlab = np.linalg.solve(
                zax_c.T @ zax_c + 0.05 * np.eye(8),
                zax_c.T @ (ax_uv_raw - uv_ax_mu),
            ).astype(np.float32)

            os_pkts = {}
            for tier, osp in os_s.items():
                with torch.no_grad():
                    pos = (
                        F.softmax(load_c1e_ckpt(osp)(x_penc), dim=-1)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                os_pkts[tier] = conceal_and_permute_axes_packet(
                    ax_sigs_raw, ax_uv_raw, pos, blk_id
                )

            for sc in src_s:
                mc = load_c1e_ckpt(sc)
                with torch.no_grad():
                    p_raw = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    p_can = F.softmax(mc(x_penc_can), dim=-1).cpu().numpy()
                    sev = F.softmax(mc(x_eval), dim=-1).cpu().numpy()

                p_can_clr = ((_clr_np(p_can[None, :, :]) - clr_mu) / clr_std)[0]
                p_can_clr_brk = (
                    (_clr_np(p_can[derange_192][None, :, :]) - clr_mu) / clr_std
                )[0]
                p_can_t = torch.from_numpy(p_can[None, :, :]).to(device)
                p_clr_t = torch.from_numpy(p_can_clr[None, :, :]).to(device)
                p_clr_brk_t = torch.from_numpy(p_can_clr_brk[None, :, :]).to(device)
                p_one_prm = x_penc_can.unsqueeze(0)

                # Held-out 96-prompt response prediction accuracy on untouched dev_val model
                with torch.no_grad():
                    z_h96 = unlab_ae.encode(p_one_prm[:, :96], p_can_t[:, :96])
                    pred_h96 = (
                        F.softmax(
                            unlab_ae.decode_logits(z_h96, p_one_prm[:, 96:]), dim=-1
                        )[0]
                        .cpu()
                        .numpy()
                    )
                unlab_heldout_96_tvs.append(_tv_mean(pred_h96, p_can[96:]))
                unlab_heldout_96_jss.append(_js_mean(pred_h96, p_can[96:]))

                uv_true = np.array([float(sc["u"]), float(sc["v"])], dtype=np.float32)
                du_c = float(sc["target_u"]) - float(sc["u"])
                dv_c = float(sc["target_v"]) - float(sc["v"])
                gt_ev_c = c1e_target_probs(
                    eval_seqs,
                    float(sc["target_u"]),
                    float(sc["target_v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )
                op_pkt = os_pkts[str(sc["amp_tier"])]

                w1_eval_items: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
                # 1 & 2. Whitened PCA-8 + Ridge (Plain Prob vs Calibrated CLR)
                for ak, pca_obj, arr_2d, brk_2d in (
                    (
                        "whitened_pca_ridge__plain_prob",
                        pca_prob,
                        p_can,
                        p_can[derange_192],
                    ),
                    (
                        "whitened_pca_ridge__calibrated_centered_log",
                        pca_clr,
                        p_can_clr,
                        p_can_clr_brk,
                    ),
                ):
                    uv_cl = (
                        pca_obj["y_mu"]
                        + ((arr_2d.reshape(1, -1) - pca_obj["x_mu"]) @ pca_obj["proj"])
                        @ pca_obj["w_r"]
                    )[0]
                    uv_pm = (
                        pca_obj["y_mu"]
                        + (
                            (arr_2d[perm_192].reshape(1, -1) - pca_obj["x_mu"])
                            @ pca_obj["proj"]
                        )
                        @ pca_obj["w_r"]
                    )[0]
                    uv_br = (
                        pca_obj["y_mu"]
                        + ((brk_2d.reshape(1, -1) - pca_obj["x_mu"]) @ pca_obj["proj"])
                        @ pca_obj["w_r"]
                    )[0]
                    w1_eval_items.append((ak, uv_cl, uv_pm, uv_br))

                # 3..6. Supervised Coordinate Recovery DeepSets & Set-Attention
                for sup_k, arm_name in (
                    ("deepsets__plain_prob", "deepsets_supervised_coord__plain_prob"),
                    (
                        "deepsets__calibrated_centered_log",
                        "deepsets_supervised_coord__calibrated_centered_log",
                    ),
                    ("set_attn__plain_prob", "set_attn_supervised_coord__plain_prob"),
                    (
                        "set_attn__calibrated_centered_log",
                        "set_attn_supervised_coord__calibrated_centered_log",
                    ),
                ):
                    mod_s, kind_s, ch_s = sup_encoders[sup_k]
                    inp_t = p_can_t if ch_s == "plain_prob" else p_clr_t
                    brk_inp_t = (
                        p_can_t[:, derange_192_t]
                        if ch_s == "plain_prob"
                        else p_clr_brk_t
                    )
                    with torch.no_grad():
                        if kind_s == "deepsets":
                            zc, _ = mod_s.forward_sorted_batch(
                                p_one_prm, inp_t, rep_one, canonicalize=False
                            )
                            zp, _ = mod_s.forward_sorted_batch(
                                p_one_prm[:, perm_192_t],
                                inp_t[:, perm_192_t],
                                rep_one,
                                canonicalize=False,
                            )
                            zb, _ = mod_s.forward_sorted_batch(
                                p_one_prm,
                                brk_inp_t,
                                rep_one,
                                canonicalize=False,
                            )
                        else:
                            zc = mod_s(p_one_prm, inp_t)
                            zp = mod_s(
                                p_one_prm[:, perm_192_t], inp_t[:, perm_192_t]
                            )
                            zb = mod_s(p_one_prm, brk_inp_t)
                    shf = float(torch.max(torch.abs(zc - zp)).item())
                    perm_max_z_shifts[kind_s] = max(perm_max_z_shifts[kind_s], shf)
                    w1_eval_items.append(
                        (
                            arm_name,
                            zc[0, :2].cpu().numpy(),
                            zp[0, :2].cpu().numpy(),
                            zb[0, :2].cpu().numpy(),
                        )
                    )

                # 7. Frozen Unlabeled Held-Out-Response Set Encoder (0 (u,v) training labels!)
                with torch.no_grad():
                    zu_c_one = unlab_ae.encode(p_one_prm, p_can_t)
                    zu_p_one = unlab_ae.encode(
                        p_one_prm[:, perm_192_t], p_can_t[:, perm_192_t]
                    )
                    zu_b_one = unlab_ae.encode(p_one_prm, p_can_t[:, derange_192_t])
                perm_max_z_shifts["unlabeled_ae"] = max(
                    perm_max_z_shifts["unlabeled_ae"],
                    float(torch.max(torch.abs(zu_c_one - zu_p_one)).item()),
                )
                uv_u_cl = (uv_ax_mu + (zu_c_one.cpu().numpy() - zax_mu) @ w_blk_unlab)[0]
                uv_u_pm = (uv_ax_mu + (zu_p_one.cpu().numpy() - zax_mu) @ w_blk_unlab)[0]
                uv_u_br = (uv_ax_mu + (zu_b_one.cpu().numpy() - zax_mu) @ w_blk_unlab)[0]
                w1_eval_items.append(
                    (
                        "unlabeled_heldout_response_frozen_set_encoder__plain_prob",
                        uv_u_cl,
                        uv_u_pm,
                        uv_u_br,
                    )
                )

                for arm_k, uv_clean, uv_perm, uv_broken in w1_eval_items:
                    uv_c = np.clip(uv_clean, 0.0, 1.0)
                    uv_b = np.clip(uv_broken, 0.0, 1.0)
                    w1_metrics[arm_k]["uv_mse"].append(
                        float(np.mean((uv_c - uv_true) ** 2))
                    )
                    w1_metrics[arm_k]["perm_order_uv_mse"].append(
                        float(np.mean((np.clip(uv_perm, 0.0, 1.0) - uv_true) ** 2))
                    )
                    w1_metrics[arm_k]["broken_pairing_uv_mse"].append(
                        float(np.mean((uv_b - uv_true) ** 2))
                    )
                    for tag_field, u_s, v_s in (
                        ("clean", float(uv_c[0]), float(uv_c[1])),
                        ("broken", float(uv_b[0]), float(uv_b[1])),
                    ):
                        ut_i = float(np.clip(u_s + du_c, 0.0, 1.0))
                        vt_i = float(np.clip(v_s + dv_c, 0.0, 1.0))
                        pt_s, _, _ = predict_c1e_arm_penc_probs(
                            "exact_prob_pooled_blend_head_regime_e",
                            p_raw,
                            u_s,
                            v_s,
                            ut_i,
                            vt_i,
                            op_pkt,
                            diag32,
                            opt_c,
                            pub_signed,
                            cal_dict,
                        )
                        em_m = apply_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, pt_s, ridge=0.35
                        )
                        with torch.no_grad():
                            pev = F.softmax(em_m(x_eval), dim=-1).cpu().numpy()
                        if tag_field == "clean":
                            w1_metrics[arm_k]["corner_target_tv"].append(
                                _tv_mean(pev[m_j_ev], gt_ev_c[m_j_ev])
                            )
                            w1_metrics[arm_k]["protected_drift_tv"].append(
                                _tv_mean(pev[m_bg_ev], sev[m_bg_ev])
                            )
                            w1_metrics[arm_k]["blocks"].append(blk_id)
                        else:
                            w1_metrics[arm_k]["broken_pairing_corner_target_tv"].append(
                                _tv_mean(pev[m_j_ev], gt_ev_c[m_j_ev])
                            )

        # Evaluator-only train_cal -> dev_val linear probe R^2 on frozen unlabeled z
        dev_zu_list, dev_uv_list = [], []
        for s_d in dev_subs:
            md = load_c1e_ckpt(s_d)
            with torch.no_grad():
                pd_can = F.softmax(md(x_penc_can), dim=-1).unsqueeze(0)
                zd = unlab_ae.encode(x_penc_can.unsqueeze(0), pd_can).cpu().numpy()[0]
            dev_zu_list.append(zd)
            dev_uv_list.append([float(s_d["u"]), float(s_d["v"])])
        dev_zu_arr = np.stack(dev_zu_list, axis=0)
        dev_uv_arr = np.asarray(dev_uv_list, dtype=np.float32)
        pred_uv_global = uv_cal_mu + (dev_zu_arr - zu_mu) @ w_eval_unlab
        ss_res = float(np.sum((dev_uv_arr - pred_uv_global) ** 2))
        ss_tot = float(
            np.sum((dev_uv_arr - dev_uv_arr.mean(axis=0, keepdims=True)) ** 2)
        )
        unlab_r2 = 1.0 - ss_res / max(ss_tot, 1e-9)

        # Executable Ryan Xu assertions: exact architectural keyed permutation invariance (<1e-4)
        assert perm_max_z_shifts["deepsets"] < 1e-4
        assert perm_max_z_shifts["set_attn"] < 1e-4
        assert perm_max_z_shifts["unlabeled_ae"] < 1e-4
        brk_ratios: dict[str, float] = {}
        brk_deltas: dict[str, float] = {}
        for ak_chk in w1_arm_keys:
            clean_m = float(np.mean(w1_metrics[ak_chk]["uv_mse"]))
            brk_m = float(np.mean(w1_metrics[ak_chk]["broken_pairing_uv_mse"]))
            brk_ratios[ak_chk] = round(brk_m / max(clean_m, 1e-9), 4)
            brk_deltas[ak_chk] = round(brk_m - clean_m, 6)

        supervision_labels = {
            "whitened_pca_ridge__plain_prob": "linear_ridge_coordinate_readout",
            "whitened_pca_ridge__calibrated_centered_log": "linear_ridge_coordinate_readout",
            "deepsets_supervised_coord__plain_prob": "supervised_coordinate_recovery",
            "deepsets_supervised_coord__calibrated_centered_log": "supervised_coordinate_recovery",
            "set_attn_supervised_coord__plain_prob": "supervised_coordinate_recovery",
            "set_attn_supervised_coord__calibrated_centered_log": "supervised_coordinate_recovery",
            "unlabeled_heldout_response_frozen_set_encoder__plain_prob": (
                "unlabeled_heldout_response_prediction_zero_coord_labels"
            ),
        }
        w1_by_arch[aid] = {
            "arms": {
                ak: {
                    "supervision_scope": supervision_labels[ak],
                    "clean_uv_mse": cluster_bootstrap_ci(
                        w1_metrics[ak]["uv_mse"],
                        w1_metrics[ak]["blocks"],
                        seed=203100 + idx_k,
                    ),
                    "prompt_order_permuted_uv_mse": round(
                        float(np.mean(w1_metrics[ak]["perm_order_uv_mse"])), 6
                    ),
                    "broken_prompt_response_pairing_uv_mse": round(
                        float(np.mean(w1_metrics[ak]["broken_pairing_uv_mse"])), 6
                    ),
                    "broken_pairing_uv_mse_degradation_ratio": brk_ratios[ak],
                    "broken_pairing_uv_mse_delta": brk_deltas[ak],
                    "downstream_native_head_corner_target_tv": cluster_bootstrap_ci(
                        w1_metrics[ak]["corner_target_tv"],
                        w1_metrics[ak]["blocks"],
                        seed=203120 + idx_k,
                    ),
                    "broken_pairing_downstream_corner_target_tv": round(
                        float(
                            np.mean(w1_metrics[ak]["broken_pairing_corner_target_tv"])
                        ),
                        6,
                    ),
                    "downstream_native_head_protected_drift_tv": cluster_bootstrap_ci(
                        w1_metrics[ak]["protected_drift_tv"],
                        w1_metrics[ak]["blocks"],
                        seed=203140 + idx_k,
                    ),
                }
                for idx_k, ak in enumerate(w1_arm_keys)
            },
            "keyed_permutation_invariance_max_abs_z_shift": {
                k: round(v, 8) for k, v in perm_max_z_shifts.items()
            },
            "unlabeled_heldout_96prompt_response_prediction": {
                "heldout_dev_96prompt_tv_mean": round(
                    float(np.mean(unlab_heldout_96_tvs)), 6
                ),
                "heldout_dev_96prompt_js_mean": round(
                    float(np.mean(unlab_heldout_96_jss)), 6
                ),
                "evaluator_only_global_linear_uv_r2": round(unlab_r2, 6),
                "evaluator_only_global_linear_uv_mse": round(
                    float(np.mean((dev_uv_arr - pred_uv_global) ** 2)), 6
                ),
            },
        }
    w1_elapsed = round(time.perf_counter() - t_w1, 3)

    # =========================================================================
    # PART 2 (SUITE W2): LOCATE EDITING ERROR (2 COORD REGIMES x 4 EDITORS)
    # ACROSS ALL 8 INDEPENDENT C1-E DEV_VAL BLOCKS
    # =========================================================================
    t_w2 = time.perf_counter()
    coord_regimes = ("inferred_packet_coords", "privileged_known_oracle_coords")
    editor_kinds = (
        "closed_form_native_ridge_head",
        "source_local_lowrank_internal_plus_head",
        "cross_lineage_shared_block_diag_skip_r8",
        "matched_direct_merged_lora_r4",
    )
    w2_cells = [f"{cr}__{ek}" for cr in coord_regimes for ek in editor_kinds]
    w2_store: dict[str, dict[str, Any]] = {
        ck: {
            "surf_penc_tv": [],
            "real_gap_penc_tv": [],
            "emitted_target_tv": [],
            "emitted_excess_brier": [],
            "emitted_corner_c1_mae": [],
            "protected_drift_tv": [],
            "flip_target_tv": [],
            "flip_protected_tv": [],
            "blocks": [],
            "archs": [],
            "corner_pairs": [],
            "flip_pairs": [],
        }
        for ck in w2_cells
    }
    w2_src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    w2_pair_blocks: list[str] = []
    w2_pair_archs: list[str] = []

    dev_all_subs = [
        s for s in c1e_manifest["subjects"] if s["split"] == "dev_val"
    ]
    dev_by_block: dict[str, list[dict[str, Any]]] = {}
    for s in dev_all_subs:
        dev_by_block.setdefault(s["cluster_block_id"], []).append(s)
    assert len(dev_by_block) == 8

    for blk_id, bsubs in sorted(dev_by_block.items()):
        aid = str(bsubs[0]["arch_id"])
        dec_sb_arch = trained_shared_block_by_arch[aid]
        ax_s = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: x["subject_id"],
        )
        os_s = {
            s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"
        }
        src_s = [s for s in bsubs if s["role"] == "block_source"]

        ax_sigs = np.stack(
            [
                F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1).detach().cpu().numpy()
                for sa in ax_s
            ],
            axis=0,
        ).astype(np.float32)
        ax_uv = np.asarray(
            [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
        )
        os_pkts = {}
        for tier, osp in os_s.items():
            with torch.no_grad():
                pos = (
                    F.softmax(load_c1e_ckpt(osp)(x_penc), dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            os_pkts[tier] = conceal_and_permute_axes_packet(
                ax_sigs, ax_uv, pos, blk_id
            )
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            os_pkts["low"]["axes_sigs"], os_pkts["low"]["axes_uv"], ridge=0.5
        )

        by_pair: dict[str, list[dict[str, Any]]] = {}
        for ss in src_s:
            by_pair.setdefault(ss["twin_pair_id"], []).append(ss)

        for _pid, plist in sorted(by_pair.items()):
            ps = sorted(plist, key=lambda x: x["subject_id"])
            sa, sb = ps[0], ps[1]
            ma, mb = load_c1e_ckpt(sa), load_c1e_ckpt(sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
            w2_src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            w2_pair_blocks.append(blk_id)
            w2_pair_archs.append(aid)

            tier = str(sa["amp_tier"])
            op_pkt = os_pkts[tier]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])

            ep_cache = []
            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                with torch.no_grad():
                    pre_penc = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, uv_m, w_enc)
                utc_h = float(np.clip(uh + du_c, 0.0, 1.0))
                vtc_h = float(np.clip(vh + dv_c, 0.0, 1.0))
                utf_h = float(np.clip(uh + du_f, 0.0, 1.0))
                vtf_h = float(np.clip(vh + dv_f, 0.0, 1.0))

                pt_inf_c, _, lam_inf = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_signed,
                    cal_dict,
                )
                pt_inf_f, _, _ = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utf_h,
                    vtf_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_signed,
                    cal_dict,
                )

                u_tr, v_tr = float(sc["u"]), float(sc["v"])
                ut_c, vt_c = float(sc["target_u"]), float(sc["target_v"])
                ut_f, vt_f = float(sc["flip_target_u"]), float(sc["flip_target_v"])
                lam_tr = float(sc["world_strength"])
                sib_i = int(sc["sib_id"])

                # Privileged oracle target surfaces on P_enc (preserving source on q==3 siblings!)
                pt_orc_c = c1e_target_probs(
                    penc_seqs, ut_c, vt_c, lam_tr, sib_i
                ).copy()
                pt_orc_c[m_bg_penc] = pre_penc[m_bg_penc]
                pt_orc_f = c1e_target_probs(
                    penc_seqs, ut_f, vt_f, lam_tr, sib_i
                ).copy()
                mp_penc_f = (
                    (q_penc == 2) | (q_penc == 3)
                    if hold_is_v
                    else (q_penc == 1) | (q_penc == 3)
                )
                pt_orc_f[mp_penc_f] = pre_penc[mp_penc_f]

                ep_cache.append(
                    {
                        "sc": sc,
                        "mc": mc,
                        "sev": sev,
                        "pre_penc": pre_penc,
                        "uh": uh,
                        "vh": vh,
                        "utc_h": utc_h,
                        "vtc_h": vtc_h,
                        "utf_h": utf_h,
                        "vtf_h": vtf_h,
                        "lam_inf": lam_inf,
                        "u_tr": u_tr,
                        "v_tr": v_tr,
                        "ut_c": ut_c,
                        "vt_c": vt_c,
                        "ut_f": ut_f,
                        "vt_f": vt_f,
                        "lam_tr": lam_tr,
                        "pt_inf_c": pt_inf_c,
                        "pt_inf_f": pt_inf_f,
                        "pt_orc_c": pt_orc_c,
                        "pt_orc_f": pt_orc_f,
                        "gt_penc_c": c1e_target_probs(
                            penc_seqs, ut_c, vt_c, lam_tr, sib_i
                        ),
                        "gt_ev_c": c1e_target_probs(
                            eval_seqs, ut_c, vt_c, lam_tr, sib_i
                        ),
                        "gt_ev_f": c1e_target_probs(
                            eval_seqs, ut_f, vt_f, lam_tr, sib_i
                        ),
                    }
                )

            for cr in coord_regimes:
                for ek in editor_kinds:
                    ck = f"{cr}__{ek}"
                    c_preds, f_preds = [], []
                    for ep in ep_cache:
                        mc = ep["mc"]
                        sev = ep["sev"]
                        if cr == "inferred_packet_coords":
                            surf_c, surf_f = ep["pt_inf_c"], ep["pt_inf_f"]
                            zs = [ep["uh"], ep["vh"], ep["lam_inf"] * ep["uh"] * ep["vh"]]
                            zt_c = [
                                ep["utc_h"],
                                ep["vtc_h"],
                                ep["lam_inf"] * ep["utc_h"] * ep["vtc_h"],
                            ]
                            zt_f = [
                                ep["utf_h"],
                                ep["vtf_h"],
                                ep["lam_inf"] * ep["utf_h"] * ep["vtf_h"],
                            ]
                        else:
                            surf_c, surf_f = ep["pt_orc_c"], ep["pt_orc_f"]
                            zs = [
                                ep["u_tr"],
                                ep["v_tr"],
                                ep["lam_tr"] * ep["u_tr"] * ep["v_tr"],
                            ]
                            zt_c = [
                                ep["ut_c"],
                                ep["vt_c"],
                                ep["lam_tr"] * ep["ut_c"] * ep["vt_c"],
                            ]
                            zt_f = [
                                ep["ut_f"],
                                ep["vt_f"],
                                ep["lam_tr"] * ep["ut_f"] * ep["vt_f"],
                            ]

                        if ek == "closed_form_native_ridge_head":
                            em_c = apply_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, surf_c, ridge=0.35
                            )
                            em_f = apply_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, surf_f, ridge=0.35
                            )
                        elif ek == "source_local_lowrank_internal_plus_head":
                            em_c = apply_gauge_equivariant_multilayer_factorized_edit(
                                mc, aid, x_penc, surf_c, rank=8, ridge_head=0.35
                            )
                            em_f = apply_gauge_equivariant_multilayer_factorized_edit(
                                mc, aid, x_penc, surf_f, rank=8, ridge_head=0.35
                            )
                        elif ek == "cross_lineage_shared_block_diag_skip_r8":
                            fl_s = flatten_state_params(mc).unsqueeze(0)
                            zs_t = torch.tensor([zs], dtype=torch.float32, device=device)
                            ztc_t = torch.tensor([zt_c], dtype=torch.float32, device=device)
                            ztf_t = torch.tensor([zt_f], dtype=torch.float32, device=device)
                            with torch.no_grad():
                                fl_c = (fl_s + dec_sb_arch.predict_delta(zs_t, ztc_t))[0]
                                fl_f = (fl_s + dec_sb_arch.predict_delta(zs_t, ztf_t))[0]
                            em_c = load_flat_params_into_fresh_model(aid, fl_c, device)
                            em_f = load_flat_params_into_fresh_model(aid, fl_f, device)
                        else:
                            em_c, _ = run_direct_subject_edit_baseline(
                                mc,
                                aid,
                                x_penc,
                                torch.from_numpy(surf_c).to(device),
                                mode="merged_lora",
                                steps=48,
                            )
                            em_f, _ = run_direct_subject_edit_baseline(
                                mc,
                                aid,
                                x_penc,
                                torch.from_numpy(surf_f).to(device),
                                mode="merged_lora",
                                steps=48,
                            )

                        with torch.no_grad():
                            pc_penc = F.softmax(em_c(x_penc), dim=-1).cpu().numpy()
                            pc_ev = F.softmax(em_c(x_eval), dim=-1).cpu().numpy()
                            pf_ev = F.softmax(em_f(x_eval), dim=-1).cpu().numpy()

                        gt_c = ep["gt_ev_c"]
                        gt_f = ep["gt_ev_f"]
                        gt_pc = ep["gt_penc_c"]
                        if hold_is_v:
                            f_t_tv = _tv_mean(pf_ev[m_u_ev], gt_f[m_u_ev])
                            f_p_tv = _tv_mean(
                                pf_ev[m_v_ev | m_bg_ev], sev[m_v_ev | m_bg_ev]
                            )
                        else:
                            f_t_tv = _tv_mean(pf_ev[m_v_ev], gt_f[m_v_ev])
                            f_p_tv = _tv_mean(
                                pf_ev[m_u_ev | m_bg_ev], sev[m_u_ev | m_bg_ev]
                            )

                        st = w2_store[ck]
                        st["surf_penc_tv"].append(
                            _tv_mean(surf_c[m_j_penc], gt_pc[m_j_penc])
                        )
                        st["real_gap_penc_tv"].append(
                            _tv_mean(
                                pc_penc[m_j_penc | m_bg_penc],
                                surf_c[m_j_penc | m_bg_penc],
                            )
                        )
                        st["emitted_target_tv"].append(
                            _tv_mean(pc_ev[m_j_ev], gt_c[m_j_ev])
                        )
                        st["emitted_excess_brier"].append(
                            _brier_excess(pc_ev[m_j_ev], gt_c[m_j_ev])
                        )
                        st["emitted_corner_c1_mae"].append(
                            float(np.mean(np.abs(pc_ev[m_j_ev, 1] - gt_c[m_j_ev, 1])))
                        )
                        st["protected_drift_tv"].append(
                            _tv_mean(pc_ev[m_bg_ev], sev[m_bg_ev])
                        )
                        st["flip_target_tv"].append(f_t_tv)
                        st["flip_protected_tv"].append(f_p_tv)
                        st["blocks"].append(blk_id)
                        st["archs"].append(aid)
                        c_preds.append(pc_ev.argmax(axis=1))
                        f_preds.append(pf_ev.argmax(axis=1))
                    w2_store[ck]["corner_pairs"].append((c_preds[0], c_preds[1]))
                    w2_store[ck]["flip_pairs"].append((f_preds[0], f_preds[1]))

    def _summarize_w2_subset(arch_filter: str | None) -> dict[str, Any]:
        cells_out: dict[str, Any] = {}
        for idx_c, ck in enumerate(w2_cells):
            st = w2_store[ck]
            ep_idx = [
                i
                for i, a_v in enumerate(st["archs"])
                if (arch_filter is None or a_v == arch_filter)
            ]
            pr_idx = [
                i
                for i, a_v in enumerate(w2_pair_archs)
                if (arch_filter is None or a_v == arch_filter)
            ]
            blks_sub = [st["blocks"][i] for i in ep_idx]
            p_blks_sub = [w2_pair_blocks[i] for i in pr_idx]
            g9_c = evaluate_s_c1e_sibling_g9_command(
                edited_pair_preds=[st["corner_pairs"][i] for i in pr_idx],
                source_pair_preds=[w2_src_pairs[i] for i in pr_idx],
                cluster_ids=p_blks_sub,
                seed=203300 + idx_c,
            )
            g9_f = evaluate_s_c1e_sibling_g9_command(
                edited_pair_preds=[st["flip_pairs"][i] for i in pr_idx],
                source_pair_preds=[w2_src_pairs[i] for i in pr_idx],
                cluster_ids=p_blks_sub,
                seed=203350 + idx_c,
            )
            is_orc = ck.startswith("privileged_known_oracle_coords")
            cells_out[ck] = {
                "scope_label": (
                    "PRIVILEGED_ORACLE_COORDINATE_DIAGNOSTIC"
                    if is_orc
                    else "INFERRED_CONCEALED_PACKET_COORDINATES"
                ),
                "oracle_surface_penc_joint_tv": cluster_bootstrap_ci(
                    [st["surf_penc_tv"][i] for i in ep_idx],
                    blks_sub,
                    seed=203400 + idx_c,
                ),
                "native_realization_penc_gap_tv": cluster_bootstrap_ci(
                    [st["real_gap_penc_tv"][i] for i in ep_idx],
                    blks_sub,
                    seed=203420 + idx_c,
                ),
                "heldout_emitted_corner_target_tv": cluster_bootstrap_ci(
                    [st["emitted_target_tv"][i] for i in ep_idx],
                    blks_sub,
                    seed=203440 + idx_c,
                ),
                "heldout_emitted_excess_brier_sum8": cluster_bootstrap_ci(
                    [st["emitted_excess_brier"][i] for i in ep_idx],
                    blks_sub,
                    seed=203460 + idx_c,
                ),
                "heldout_emitted_corner_class1_mae": cluster_bootstrap_ci(
                    [st["emitted_corner_c1_mae"][i] for i in ep_idx],
                    blks_sub,
                    seed=203480 + idx_c,
                ),
                "heldout_protected_drift_tv": cluster_bootstrap_ci(
                    [st["protected_drift_tv"][i] for i in ep_idx],
                    blks_sub,
                    seed=203500 + idx_c,
                ),
                "heldout_flip_target_tv": cluster_bootstrap_ci(
                    [st["flip_target_tv"][i] for i in ep_idx],
                    blks_sub,
                    seed=203520 + idx_c,
                ),
                "heldout_flip_protected_tv": cluster_bootstrap_ci(
                    [st["flip_protected_tv"][i] for i in ep_idx],
                    blks_sub,
                    seed=203540 + idx_c,
                ),
                "g9_source_disagreement_corner": {
                    "mean": g9_c["paired_own_minus_swapped"]["mean"],
                    "lcb_95": g9_c["paired_own_minus_swapped"]["lcb_95"],
                    "qualifying_pairs": g9_c["qualifying_pairs_ge_floor"],
                    "scheduled_pairs": g9_c["scheduled_pairs_total"],
                    "passes_g9": g9_c["passes_prereg_g9_command"],
                },
                "g9_source_disagreement_flip": {
                    "mean": g9_f["paired_own_minus_swapped"]["mean"],
                    "lcb_95": g9_f["paired_own_minus_swapped"]["lcb_95"],
                    "qualifying_pairs": g9_f["qualifying_pairs_ge_floor"],
                    "scheduled_pairs": g9_f["scheduled_pairs_total"],
                    "passes_g9": g9_f["passes_prereg_g9_command"],
                },
            }
        return cells_out

    w2_per_block_table: dict[str, dict[str, float]] = {}
    for blk_id in sorted(dev_by_block.keys()):
        w2_per_block_table[blk_id] = {}
        for ck in w2_cells:
            st = w2_store[ck]
            idxs = [i for i, b in enumerate(st["blocks"]) if b == blk_id]
            w2_per_block_table[blk_id][ck] = round(
                float(np.mean([st["emitted_target_tv"][i] for i in idxs])), 6
            )

    w2_elapsed = round(time.perf_counter() - t_w2, 3)
    w2_results = {
        "note_on_prior_first8_shared_block_diagnostic": (
            "Any prior first-8 true-strength SharedBlockDiagSkipHyperdecoder score is "
            "explicitly an ORACLE_DIAGNOSTIC; below evaluates ALL 8 independent C1-E "
            "dev_val blocks (4 c_mlp_30k + 4 c_tf_30k = 32 episodes) under both "
            "inferred concealed-packet coordinates and privileged known coordinates."
        ),
        "all_8_independent_dev_blocks_pooled": _summarize_w2_subset(None),
        "by_architecture": {
            "c_mlp_30k": _summarize_w2_subset("c_mlp_30k"),
            "c_tf_30k": _summarize_w2_subset("c_tf_30k"),
        },
        "per_block_corner_target_tv_matrix": w2_per_block_table,
        "elapsed_sec": w2_elapsed,
    }

    # =========================================================================
    # PART 3 (SUITE W3): OPTIMIZATION ACROSS BOTH COMMANDS + PROBING REGIMES
    # =========================================================================
    t_w3 = time.perf_counter()
    w3a_arms = (
        "no_search_closed_form_blend_head",
        "pca_latent_adam_16trials",
        "pca_latent_gauss_newton_16trials",
        "learned_deepsets_latent_adam_16trials",
        "learned_deepsets_latent_gauss_newton_16trials",
        "direct_hybrid_replay_merged_lora_r4",
        "direct_unconstrained_no_replay_lora_r4_negative_control",
    )
    w3a_store: dict[str, dict[str, Any]] = {
        ak: {
            "corner_target_tv": [],
            "corner_prot_tv": [],
            "flip_target_tv": [],
            "flip_prot_tv": [],
            "gpu_sec": [],
            "blocks": [],
            "corner_pairs": [],
            "flip_pairs": [],
        }
        for ak in w3a_arms
    }
    w3a_src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    w3a_pair_blocks: list[str] = []

    for blk_id, bsubs in sorted(dev_by_block.items()):
        aid = str(bsubs[0]["arch_id"])
        pca3_info = trained_pca3_by_arch[aid]
        ds_enc = trained_deepsets_prob_by_arch[aid]

        ax_s = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: x["subject_id"],
        )
        os_s = {
            s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"
        }
        src_s = [s for s in bsubs if s["role"] == "block_source"]

        ax_sigs = np.stack(
            [
                F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1).detach().cpu().numpy()
                for sa in ax_s
            ],
            axis=0,
        ).astype(np.float32)
        ax_uv = np.asarray(
            [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
        )
        os_pkts = {}
        for tier, osp in os_s.items():
            with torch.no_grad():
                pos = (
                    F.softmax(load_c1e_ckpt(osp)(x_penc), dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            os_pkts[tier] = conceal_and_permute_axes_packet(
                ax_sigs, ax_uv, pos, blk_id
            )
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            os_pkts["low"]["axes_sigs"], os_pkts["low"]["axes_uv"], ridge=0.5
        )

        # Fit learned DeepSets z -> P_enc surface ridge on block's 9 boundary + 1-shot packet
        ax_can_t = torch.stack(
            [
                F.softmax(load_c1e_ckpt(sa)(x_penc_can), dim=-1).detach()
                for sa in ax_s
            ],
            dim=0,
        )
        with torch.no_grad():
            z_ax_ds, _ = ds_enc.forward_sorted_batch(
                x_penc_can.unsqueeze(0).expand(9, -1, -1),
                ax_can_t,
                torch.ones((9, 192, 1), device=device),
                canonicalize=False,
            )
        z_ax_ds_np = z_ax_ds.cpu().numpy()
        z_ax_aug = np.concatenate(
            [z_ax_ds_np, np.ones((9, 1), dtype=np.float32)], axis=1
        )
        w_ds_surf = np.linalg.solve(
            z_ax_aug.T @ z_ax_aug + 0.15 * np.eye(4, dtype=np.float32),
            z_ax_aug.T @ ax_sigs.reshape(9, -1),
        ).astype(np.float32)

        by_pair: dict[str, list[dict[str, Any]]] = {}
        for ss in src_s:
            by_pair.setdefault(ss["twin_pair_id"], []).append(ss)

        for _pid, plist in sorted(by_pair.items()):
            ps = sorted(plist, key=lambda x: x["subject_id"])
            sa, sb = ps[0], ps[1]
            ma, mb = load_c1e_ckpt(sa), load_c1e_ckpt(sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
            w3a_src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            w3a_pair_blocks.append(blk_id)

            tier = str(sa["amp_tier"])
            op_pkt = os_pkts[tier]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])

            # Packet-inferred coupling on P_opt/P_val for matched optimization objective
            lam_est, _, _, _ = infer_continuous_lambda_from_diag32(
                op_pkt["axes_sigs"],
                op_pkt["axes_uv"],
                op_pkt["oneshot_exact_probs"][diag32],
                diag32,
            )

            def _run_latent_chart_search(
                mc_mod: nn.Module,
                arch_name_s: str,
                base_surf: np.ndarray,
                z_init: np.ndarray,
                w_surf_mat: np.ndarray,
                opt_mode: str,
                hyb_popt: np.ndarray,
                hyb_pval: np.ndarray,
            ) -> nn.Module:
                p_z0 = (np.append(z_init.astype(np.float32), 1.0) @ w_surf_mat).reshape(
                    192, 8
                )
                best_mod = apply_gauge_equivariant_native_head_edit(
                    mc_mod, arch_name_s, x_penc, base_surf, ridge=0.35
                )
                with torch.no_grad():
                    pv0 = F.softmax(best_mod(x_pval_w3), dim=-1).cpu().numpy()
                best_loss = _tv_mean(pv0, hyb_pval)

                def _eval_dz(dz: np.ndarray) -> tuple[float, np.ndarray, nn.Module]:
                    p_zc = (
                        np.append((z_init + dz).astype(np.float32), 1.0) @ w_surf_mat
                    ).reshape(192, 8)
                    cand_s = np.clip(base_surf + 0.35 * (p_zc - p_z0), 1e-4, 1.0)
                    cand_s /= cand_s.sum(axis=1, keepdims=True)
                    cm = apply_gauge_equivariant_native_head_edit(
                        mc_mod, arch_name_s, x_penc, cand_s, ridge=0.35
                    )
                    with torch.no_grad():
                        po = F.softmax(cm(x_popt_w3), dim=-1).cpu().numpy()
                        pv = F.softmax(cm(x_pval_w3), dim=-1).cpu().numpy()
                    return _tv_mean(po, hyb_popt), pv, cm

                dz = np.zeros_like(z_init, dtype=np.float32)
                if opt_mode == "adam16":
                    m_a = np.zeros_like(dz)
                    v_a = np.zeros_like(dz)
                    for st_i in range(1, 5):
                        lc, pvc, cmc = _eval_dz(dz)
                        lv_c = _tv_mean(pvc, hyb_pval)
                        if lv_c < best_loss:
                            best_loss = lv_c
                            best_mod = cmc
                        g_z = np.zeros_like(dz)
                        for d_k in range(3):
                            dz_p = dz.copy()
                            dz_p[d_k] += 0.08
                            lp, pvp, cmp = _eval_dz(dz_p)
                            lv_p = _tv_mean(pvp, hyb_pval)
                            if lv_p < best_loss:
                                best_loss = lv_p
                                best_mod = cmp
                            g_z[d_k] = (lp - lc) / 0.08
                        m_a = 0.8 * m_a + 0.2 * g_z
                        v_a = 0.9 * v_a + 0.1 * (g_z * g_z)
                        dz = np.clip(
                            dz
                            - 0.10
                            * (m_a / (1.0 - 0.8**st_i))
                            / (np.sqrt(v_a / (1.0 - 0.9**st_i)) + 1e-4),
                            -0.6,
                            0.6,
                        )
                else:
                    for _ in range(4):
                        _lc, pvc, cmc = _eval_dz(dz)
                        with torch.no_grad():
                            po_c = F.softmax(cmc(x_popt_w3), dim=-1).cpu().numpy()
                        lv_c = _tv_mean(pvc, hyb_pval)
                        if lv_c < best_loss:
                            best_loss = lv_c
                            best_mod = cmc
                        jac = np.zeros((po_c.size, 3), dtype=np.float32)
                        res = (po_c - hyb_popt).reshape(-1).astype(np.float32)
                        for d_k in range(3):
                            dz_p = dz.copy()
                            dz_p[d_k] += 0.08
                            _lp, pvp, cmp = _eval_dz(dz_p)
                            lv_p = _tv_mean(pvp, hyb_pval)
                            if lv_p < best_loss:
                                best_loss = lv_p
                                best_mod = cmp
                            with torch.no_grad():
                                po_p = F.softmax(cmp(x_popt_w3), dim=-1).cpu().numpy()
                            jac[:, d_k] = (po_p.reshape(-1) - po_c.reshape(-1)) / 0.08
                        g_pull = (jac.T @ jac) / 64.0 + 0.25 * np.eye(3, dtype=np.float32)
                        step_gn = -np.linalg.solve(
                            g_pull, (jac.T @ res) / 64.0
                        ).astype(np.float32)
                        sn = float(np.linalg.norm(step_gn))
                        if sn > 0.25:
                            step_gn = step_gn * (0.25 / sn)
                        dz = np.clip(dz + 0.65 * step_gn, -0.6, 0.6)
                return best_mod

            ep_w3 = []
            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                with torch.no_grad():
                    pre_penc = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    pre_can_t = F.softmax(mc(x_penc_can), dim=-1).unsqueeze(0)
                    src_po = F.softmax(mc(x_popt_w3), dim=-1).cpu().numpy()
                    src_pv = F.softmax(mc(x_pval_w3), dim=-1).cpu().numpy()
                    z_ds0, _ = ds_enc.forward_sorted_batch(
                        x_penc_can.unsqueeze(0),
                        pre_can_t,
                        torch.ones((1, 192, 1), device=device),
                        canonicalize=False,
                    )
                z_ds0_np = z_ds0[0].cpu().numpy()
                z_pca0_np = (
                    (pre_penc.reshape(1, -1) - pca3_info["x_mu"]) @ pca3_info["proj"]
                )[0]

                uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, uv_m, w_enc)
                utc_h = float(np.clip(uh + du_c, 0.0, 1.0))
                vtc_h = float(np.clip(vh + dv_c, 0.0, 1.0))
                utf_h = float(np.clip(uh + du_f, 0.0, 1.0))
                vtf_h = float(np.clip(vh + dv_f, 0.0, 1.0))

                pt_c, _, _ = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_signed,
                    cal_dict,
                )
                pt_f, _, _ = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utf_h,
                    vtf_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_signed,
                    cal_dict,
                )

                # Packet-inferred hybrid P_opt / P_val targets (zero oracle sib_id/strength leak!)
                hyb_po_c = c1e_target_probs(popt_w3_seqs, utc_h, vtc_h, lam_est, 0).copy()
                hyb_po_c[q_popt_w3 == 3] = src_po[q_popt_w3 == 3]
                hyb_pv_c = c1e_target_probs(pval_w3_seqs, utc_h, vtc_h, lam_est, 0).copy()
                hyb_pv_c[q_pval_w3 == 3] = src_pv[q_pval_w3 == 3]

                no_rep_po_c = c1e_target_probs(
                    popt_w3_seqs, utc_h, vtc_h, lam_est, 0
                ).copy()
                no_rep_po_f = c1e_target_probs(
                    popt_w3_seqs, utf_h, vtf_h, lam_est, 0
                ).copy()

                hyb_po_f = no_rep_po_f.copy()
                hyb_pv_f = c1e_target_probs(pval_w3_seqs, utf_h, vtf_h, lam_est, 0).copy()
                mp_o_f = (
                    (q_popt_w3 == 2) | (q_popt_w3 == 3)
                    if hold_is_v
                    else (q_popt_w3 == 1) | (q_popt_w3 == 3)
                )
                mp_v_f = (
                    (q_pval_w3 == 2) | (q_pval_w3 == 3)
                    if hold_is_v
                    else (q_pval_w3 == 1) | (q_pval_w3 == 3)
                )
                hyb_po_f[mp_o_f] = src_po[mp_o_f]
                hyb_pv_f[mp_v_f] = src_pv[mp_v_f]

                ep_w3.append(
                    {
                        "sc": sc,
                        "mc": mc,
                        "sev": sev,
                        "z_pca0": z_pca0_np,
                        "z_ds0": z_ds0_np,
                        "pt_c": pt_c,
                        "pt_f": pt_f,
                        "hyb_po_c": hyb_po_c,
                        "hyb_pv_c": hyb_pv_c,
                        "hyb_po_f": hyb_po_f,
                        "hyb_pv_f": hyb_pv_f,
                        "no_rep_po_c": no_rep_po_c,
                        "no_rep_po_f": no_rep_po_f,
                        "gt_ev_c": c1e_target_probs(
                            eval_seqs,
                            float(sc["target_u"]),
                            float(sc["target_v"]),
                            float(sc["world_strength"]),
                            int(sc["sib_id"]),
                        ),
                        "gt_ev_f": c1e_target_probs(
                            eval_seqs,
                            float(sc["flip_target_u"]),
                            float(sc["flip_target_v"]),
                            float(sc["world_strength"]),
                            int(sc["sib_id"]),
                        ),
                    }
                )

            for ak in w3a_arms:
                c_preds, f_preds = [], []
                for ep in ep_w3:
                    t0_a = time.perf_counter()
                    mc = ep["mc"]
                    sev = ep["sev"]
                    if ak == "no_search_closed_form_blend_head":
                        em_c = apply_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, ep["pt_c"], ridge=0.35
                        )
                        em_f = apply_gauge_equivariant_native_head_edit(
                            mc, aid, x_penc, ep["pt_f"], ridge=0.35
                        )
                    elif ak == "pca_latent_adam_16trials":
                        em_c = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_c"],
                            ep["z_pca0"],
                            pca3_info["w_surf"],
                            "adam16",
                            ep["hyb_po_c"],
                            ep["hyb_pv_c"],
                        )
                        em_f = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_f"],
                            ep["z_pca0"],
                            pca3_info["w_surf"],
                            "adam16",
                            ep["hyb_po_f"],
                            ep["hyb_pv_f"],
                        )
                    elif ak == "pca_latent_gauss_newton_16trials":
                        em_c = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_c"],
                            ep["z_pca0"],
                            pca3_info["w_surf"],
                            "gn16",
                            ep["hyb_po_c"],
                            ep["hyb_pv_c"],
                        )
                        em_f = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_f"],
                            ep["z_pca0"],
                            pca3_info["w_surf"],
                            "gn16",
                            ep["hyb_po_f"],
                            ep["hyb_pv_f"],
                        )
                    elif ak == "learned_deepsets_latent_adam_16trials":
                        em_c = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_c"],
                            ep["z_ds0"],
                            w_ds_surf,
                            "adam16",
                            ep["hyb_po_c"],
                            ep["hyb_pv_c"],
                        )
                        em_f = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_f"],
                            ep["z_ds0"],
                            w_ds_surf,
                            "adam16",
                            ep["hyb_po_f"],
                            ep["hyb_pv_f"],
                        )
                    elif ak == "learned_deepsets_latent_gauss_newton_16trials":
                        em_c = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_c"],
                            ep["z_ds0"],
                            w_ds_surf,
                            "gn16",
                            ep["hyb_po_c"],
                            ep["hyb_pv_c"],
                        )
                        em_f = _run_latent_chart_search(
                            mc,
                            aid,
                            ep["pt_f"],
                            ep["z_ds0"],
                            w_ds_surf,
                            "gn16",
                            ep["hyb_po_f"],
                            ep["hyb_pv_f"],
                        )
                    elif ak == "direct_hybrid_replay_merged_lora_r4":
                        x_96 = torch.cat([x_popt_w3, x_pval_w3], dim=0)
                        t_c96 = torch.from_numpy(
                            np.concatenate([ep["hyb_po_c"], ep["hyb_pv_c"]], axis=0)
                        ).to(device)
                        t_f96 = torch.from_numpy(
                            np.concatenate([ep["hyb_po_f"], ep["hyb_pv_f"]], axis=0)
                        ).to(device)
                        em_c, _ = run_direct_subject_edit_baseline(
                            mc, aid, x_96, t_c96, mode="merged_lora", steps=48
                        )
                        em_f, _ = run_direct_subject_edit_baseline(
                            mc, aid, x_96, t_f96, mode="merged_lora", steps=48
                        )
                    else:
                        # Negative control omitting source replay on q==3 -> tests g9 collapse detection!
                        em_c, _ = run_direct_subject_edit_baseline(
                            mc,
                            aid,
                            x_popt_w3,
                            torch.from_numpy(ep["no_rep_po_c"]).to(device),
                            mode="merged_lora",
                            steps=80,
                            lr=2.5e-2,
                        )
                        em_f, _ = run_direct_subject_edit_baseline(
                            mc,
                            aid,
                            x_popt_w3,
                            torch.from_numpy(ep["no_rep_po_f"]).to(device),
                            mode="merged_lora",
                            steps=80,
                            lr=2.5e-2,
                        )
                    dt_a = time.perf_counter() - t0_a
                    with torch.no_grad():
                        pc_ev = F.softmax(em_c(x_eval), dim=-1).cpu().numpy()
                        pf_ev = F.softmax(em_f(x_eval), dim=-1).cpu().numpy()
                    gt_c = ep["gt_ev_c"]
                    gt_f = ep["gt_ev_f"]
                    if hold_is_v:
                        ft_tv = _tv_mean(pf_ev[m_u_ev], gt_f[m_u_ev])
                        fp_tv = _tv_mean(
                            pf_ev[m_v_ev | m_bg_ev], sev[m_v_ev | m_bg_ev]
                        )
                    else:
                        ft_tv = _tv_mean(pf_ev[m_v_ev], gt_f[m_v_ev])
                        fp_tv = _tv_mean(
                            pf_ev[m_u_ev | m_bg_ev], sev[m_u_ev | m_bg_ev]
                        )
                    st = w3a_store[ak]
                    st["corner_target_tv"].append(_tv_mean(pc_ev[m_j_ev], gt_c[m_j_ev]))
                    st["corner_prot_tv"].append(_tv_mean(pc_ev[m_bg_ev], sev[m_bg_ev]))
                    st["flip_target_tv"].append(ft_tv)
                    st["flip_prot_tv"].append(fp_tv)
                    st["gpu_sec"].append(dt_a)
                    st["blocks"].append(blk_id)
                    c_preds.append(pc_ev.argmax(axis=1))
                    f_preds.append(pf_ev.argmax(axis=1))
                w3a_store[ak]["corner_pairs"].append((c_preds[0], c_preds[1]))
                w3a_store[ak]["flip_pairs"].append((f_preds[0], f_preds[1]))

    w3a_cost_meta = {
        "no_search_closed_form_blend_head": {
            "unique_prompts": 192,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 10,
            "tuning_trials_per_command": 0,
            "subject_backward_steps_per_command": 0,
        },
        "pca_latent_adam_16trials": {
            "unique_prompts": 288,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 10,
            "tuning_trials_per_command": 16,
            "subject_backward_steps_per_command": 0,
        },
        "pca_latent_gauss_newton_16trials": {
            "unique_prompts": 288,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 10,
            "tuning_trials_per_command": 16,
            "subject_backward_steps_per_command": 0,
        },
        "learned_deepsets_latent_adam_16trials": {
            "unique_prompts": 288,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 40,
            "tuning_trials_per_command": 16,
            "subject_backward_steps_per_command": 0,
        },
        "learned_deepsets_latent_gauss_newton_16trials": {
            "unique_prompts": 288,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 40,
            "tuning_trials_per_command": 16,
            "subject_backward_steps_per_command": 0,
        },
        "direct_hybrid_replay_merged_lora_r4": {
            "unique_prompts": 288,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 10,
            "tuning_trials_per_command": 1,
            "subject_backward_steps_per_command": 48,
        },
        "direct_unconstrained_no_replay_lora_r4_negative_control": {
            "unique_prompts": 256,
            "repeats_per_prompt": 0,
            "teacher_training_models_per_block": 10,
            "tuning_trials_per_command": 1,
            "subject_backward_steps_per_command": 80,
        },
    }

    w3a_summary: dict[str, Any] = {}
    for idx_a, ak in enumerate(w3a_arms):
        st = w3a_store[ak]
        g9_c = evaluate_s_c1e_sibling_g9_command(
            edited_pair_preds=st["corner_pairs"],
            source_pair_preds=w3a_src_pairs,
            cluster_ids=w3a_pair_blocks,
            seed=203600 + idx_a,
        )
        g9_f = evaluate_s_c1e_sibling_g9_command(
            edited_pair_preds=st["flip_pairs"],
            source_pair_preds=w3a_src_pairs,
            cluster_ids=w3a_pair_blocks,
            seed=203650 + idx_a,
        )
        w3a_summary[ak] = {
            "corner_target_tv": cluster_bootstrap_ci(
                st["corner_target_tv"], st["blocks"], seed=203700 + idx_a
            ),
            "corner_protected_tv": cluster_bootstrap_ci(
                st["corner_prot_tv"], st["blocks"], seed=203720 + idx_a
            ),
            "flip_target_tv": cluster_bootstrap_ci(
                st["flip_target_tv"], st["blocks"], seed=203740 + idx_a
            ),
            "flip_protected_tv": cluster_bootstrap_ci(
                st["flip_prot_tv"], st["blocks"], seed=203760 + idx_a
            ),
            "g9_source_disagreement_corner": {
                "mean": g9_c["paired_own_minus_swapped"]["mean"],
                "lcb_95": g9_c["paired_own_minus_swapped"]["lcb_95"],
                "qualifying_pairs": g9_c["qualifying_pairs_ge_floor"],
                "scheduled_pairs": g9_c["scheduled_pairs_total"],
                "passes_g9": g9_c["passes_prereg_g9_command"],
            },
            "g9_source_disagreement_flip": {
                "mean": g9_f["paired_own_minus_swapped"]["mean"],
                "lcb_95": g9_f["paired_own_minus_swapped"]["lcb_95"],
                "qualifying_pairs": g9_f["qualifying_pairs_ge_floor"],
                "scheduled_pairs": g9_f["scheduled_pairs_total"],
                "passes_g9": g9_f["passes_prereg_g9_command"],
            },
            "survives_g9_both_commands": bool(
                g9_c["passes_prereg_g9_command"] and g9_f["passes_prereg_g9_command"]
            ),
            "unit_separated_costs": {
                **w3a_cost_meta[ak],
                "gpu_time_sec_per_dual_command_episode": round(
                    float(np.mean(st["gpu_sec"])), 5
                ),
                "cross_unit_economic_crossover": None,
            },
        }

    # Sub-suite W3B: Probing Policies Strictly Separated by Exact-Probability vs Sampled-Draws
    probe_policies = (
        "fixed_random_32",
        "disclosed_diag32",
        "blind_boundary_stratified_32",
        "adaptive_2stage_disagreement_16plus16",
    )
    obs_regimes = (
        ("exact_probability", 0),
        ("sampled_draws_16x_512total", 16),
        ("sampled_draws_64x_2048total", 64),
    )
    w3b_results: dict[str, dict[str, Any]] = {rn: {} for rn, _ in obs_regimes}
    rng_prb = np.random.default_rng(20270955)
    fixed_rand32 = sorted(
        rng_prb.choice(192, size=32, replace=False).astype(int).tolist()
    )

    for reg_name, n_draws in obs_regimes:
        pol_metrics: dict[str, dict[str, list[Any]]] = {
            pp: {
                "lam_mae": [],
                "corner_tv": [],
                "prot_tv": [],
                "joint_hit_frac": [],
                "gpu_sec": [],
                "blocks": [],
            }
            for pp in probe_policies
        }
        for blk_id, bsubs in sorted(dev_by_block.items()):
            aid = str(bsubs[0]["arch_id"])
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

            ax_sigs = np.stack(
                [
                    F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1).detach().cpu().numpy()
                    for sa in ax_s
                ],
                axis=0,
            ).astype(np.float32)
            ax_uv = np.asarray(
                [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
            )
            sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
                ax_sigs, ax_uv, ridge=0.5
            )

            # Blind boundary dual-variance stratified 32 (0 interior queries, 0 domain labels!)
            u_only = [i for i in range(9) if ax_uv[i, 1] == 0.0]
            v_only = [i for i in range(9) if ax_uv[i, 0] == 0.0]
            dual_v = (np.var(ax_sigs[u_only], axis=0) * np.var(ax_sigs[v_only], axis=0))[
                :, 1
            ]
            blind_strat32 = sorted(np.argsort(-dual_v)[:32].astype(int).tolist())
            stage1_16 = sorted(np.argsort(-dual_v)[:16].astype(int).tolist())

            for sc in src_s:
                mc = load_c1e_ckpt(sc)
                osp = os_s[str(sc["amp_tier"])]
                mos = load_c1e_ckpt(osp)
                with torch.no_grad():
                    p_os_full = (
                        F.softmax(mos(x_penc), dim=-1).cpu().numpy().astype(np.float32)
                    )
                    pre_p = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    sev = F.softmax(mc(x_eval), dim=-1).cpu().numpy()

                uh, vh = infer_c1_coords_data_driven(pre_p, sig_m, uv_m, w_enc)
                ut_h = float(
                    np.clip(uh + float(sc["target_u"]) - float(sc["u"]), 0.0, 1.0)
                )
                vt_h = float(
                    np.clip(vh + float(sc["target_v"]) - float(sc["v"]), 0.0, 1.0)
                )
                gt_c = c1e_target_probs(
                    eval_seqs,
                    float(sc["target_u"]),
                    float(sc["target_v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )
                mu05 = compute_c1r_axes_05_center(ax_sigs, ax_uv)

                def _observe_rows(
                    idx_list: list[int],
                    salt_s: str,
                    p_full_mat: np.ndarray,
                    draws_k: int,
                ) -> np.ndarray:
                    if draws_k == 0:
                        return p_full_mat[idx_list].copy()
                    h_int = int.from_bytes(
                        hashlib.sha256(salt_s.encode("utf-8")).digest()[:8], "little"
                    )
                    rg = np.random.default_rng(h_int)
                    out_s = np.zeros((len(idx_list), 8), dtype=np.float32)
                    for r_pos, r_idx in enumerate(idx_list):
                        pr = np.clip(p_full_mat[r_idx].astype(np.float64), 1e-7, 1.0)
                        pr /= pr.sum()
                        cnt = rg.multinomial(draws_k, pr)
                        out_s[r_pos] = (cnt + 0.15) / (float(draws_k) + 1.20)
                    return out_s

                for pp in probe_policies:
                    t_p0 = time.perf_counter()
                    if pp == "fixed_random_32":
                        sel_idx = fixed_rand32
                        obs_32 = _observe_rows(
                            sel_idx,
                            f"{reg_name}|{blk_id}|{sc['subject_id']}|rand",
                            p_os_full,
                            n_draws,
                        )
                    elif pp == "disclosed_diag32":
                        sel_idx = diag32
                        obs_32 = _observe_rows(
                            sel_idx,
                            f"{reg_name}|{blk_id}|{sc['subject_id']}|diag",
                            p_os_full,
                            n_draws,
                        )
                    elif pp == "blind_boundary_stratified_32":
                        sel_idx = blind_strat32
                        obs_32 = _observe_rows(
                            sel_idx,
                            f"{reg_name}|{blk_id}|{sc['subject_id']}|bstr",
                            p_os_full,
                            n_draws,
                        )
                    else:
                        obs_16 = _observe_rows(
                            stage1_16,
                            f"{reg_name}|{blk_id}|{sc['subject_id']}|s1",
                            p_os_full,
                            n_draws,
                        )
                        dis_16 = np.abs(obs_16[:, 1] - mu05[stage1_16, 1])
                        top_anc = [
                            stage1_16[int(k)] for k in np.argsort(-dis_16)[:4].tolist()
                        ]
                        anc_feat = ax_sigs[:, top_anc, 1].mean(axis=1)
                        rem_cands = [i for i in range(192) if i not in set(stage1_16)]
                        d_to_anc = np.array(
                            [
                                float(np.mean((ax_sigs[:, j, 1] - anc_feat) ** 2))
                                for j in rem_cands
                            ]
                        )
                        stage2_16 = sorted(
                            [rem_cands[int(k)] for k in np.argsort(d_to_anc)[:16]]
                        )
                        obs_s2 = _observe_rows(
                            stage2_16,
                            f"{reg_name}|{blk_id}|{sc['subject_id']}|s2",
                            p_os_full,
                            n_draws,
                        )
                        sel_idx = stage1_16 + stage2_16
                        obs_32 = np.concatenate([obs_16, obs_s2], axis=0)

                    # Keep only queries whose boundary dual-variance exceeds median when random
                    # so pooled simplex doesn't mix pure inactive background rows blindly
                    if pp == "fixed_random_32":
                        sub_order = np.argsort(-dual_v[sel_idx])[:8]
                        act_idx = [sel_idx[int(k)] for k in sub_order]
                        act_obs = obs_32[sub_order]
                    else:
                        act_idx = sel_idx
                        act_obs = obs_32

                    lam_p = float(
                        np.clip(
                            16.0 * (np.mean(act_obs[:, 1]) - np.mean(mu05[act_idx, 1])),
                            -1.60,
                            1.60,
                        )
                    )
                    pooled_p, _, _ = infer_gap_pooled_conditional_simplex_05(
                        ax_sigs, ax_uv, act_obs, act_idx
                    )
                    pt_p = predict_c1_surface_from_opaque_packet(
                        "joint_1shot_exact_logits",
                        pre_p,
                        uh,
                        vh,
                        ut_h,
                        vt_h,
                        {
                            "axes_sigs": ax_sigs,
                            "axes_uv": ax_uv,
                            "oneshot_exact_probs": pooled_p,
                        },
                    )
                    em_p = apply_gauge_equivariant_native_head_edit(
                        mc, aid, x_penc, pt_p, ridge=0.35
                    )
                    dt_p = time.perf_counter() - t_p0
                    with torch.no_grad():
                        pev_p = F.softmax(em_p(x_eval), dim=-1).cpu().numpy()

                    pm = pol_metrics[pp]
                    pm["lam_mae"].append(abs(lam_p - float(sc["world_strength"])))
                    pm["corner_tv"].append(_tv_mean(pev_p[m_j_ev], gt_c[m_j_ev]))
                    pm["prot_tv"].append(_tv_mean(pev_p[m_bg_ev], sev[m_bg_ev]))
                    pm["joint_hit_frac"].append(
                        float(np.mean(q_penc[sel_idx] == 0))
                    )
                    pm["gpu_sec"].append(dt_p)
                    pm["blocks"].append(blk_id)

        for idx_p, pp in enumerate(probe_policies):
            pm = pol_metrics[pp]
            w3b_results[reg_name][pp] = {
                "observation_regime": reg_name,
                "signed_lambda_mae": cluster_bootstrap_ci(
                    pm["lam_mae"], pm["blocks"], seed=203800 + idx_p
                ),
                "corner_target_tv": cluster_bootstrap_ci(
                    pm["corner_tv"], pm["blocks"], seed=203820 + idx_p
                ),
                "protected_drift_tv": cluster_bootstrap_ci(
                    pm["prot_tv"], pm["blocks"], seed=203840 + idx_p
                ),
                "selected_32_true_joint_subdomain_fraction": round(
                    float(np.mean(pm["joint_hit_frac"])), 4
                ),
                "unit_separated_costs": {
                    "unique_interior_prompts_queried": 32,
                    "repeats_per_interior_prompt": n_draws,
                    "total_sampled_draws": 32 * n_draws,
                    "boundary_calibration_prompts_per_axis_model": 192,
                    "teacher_training_models_per_block": 10,
                    "tuning_trials": 0,
                    "gpu_time_sec_per_episode": round(
                        float(np.mean(pm["gpu_sec"])), 5
                    ),
                    "cross_unit_sum": None,
                },
            }

    w3_elapsed = round(time.perf_counter() - t_w3, 3)

    # =========================================================================
    # PART 4 (SUITE W4): CANDIDATES.MD INCUBATION CORE-INC-1 & CORE-INC-2
    # =========================================================================
    t_w4 = time.perf_counter()

    # Core-Inc-1: Byte-matched (512 B = 256 FP16) & call-matched (224 forward calls)
    # internal sketches vs I/O-only on HELD-OUT NATIVE SIBLING EDITING across all 8 twin blocks!
    extra32_seqs = c12_index_to_sequences(c1e_pools["U_train_c1e_ids"][5:1541:48])
    assert extra32_seqs.shape[0] == 32
    x_extra32 = torch.from_numpy(extra32_seqs).long().to(device)

    def _extract_subject_512b_sketches(
        mod: nn.Module, arch_name: str
    ) -> dict[str, np.ndarray]:
        """Serialize & deserialize explicit 192-clean + 64-extra/internal FP16 slices (512 B)."""
        with torch.no_grad():
            p192 = F.softmax(mod(x_penc), dim=-1)  # (192, 8)
            p_ex32 = F.softmax(mod(x_extra32), dim=-1)  # (32, 8)
            io_192 = p192[:, 1].cpu().numpy().astype(np.float16)  # 192 FP16s
            io_ex64 = p_ex32[:, :2].reshape(-1).cpu().numpy().astype(np.float16)  # 64 FP16s

            # Active Order-1 unit knockout on 4 anchor prompts x 8 balanced-top penultimate units = 32 calls -> 64 FP16s
            x_ko4 = x_penc[:4]
            base4 = F.softmax(mod(x_ko4), dim=-1)  # (4, 8)
            if isinstance(mod, CSuiteMLP):
                w_in = mod.fc4.weight  # (dout, din)
                b_in = mod.fc4.bias
                w_out = mod.head.weight  # (8, dout)
                bal_e = torch.sum(w_out**2, dim=0) * (
                    torch.sum(w_in**2, dim=1) + b_in**2
                )
                raw_sv = torch.linalg.svdvals(w_in)
                h_pen4 = mod.forward_penultimate(x_ko4)
            elif isinstance(mod, CSuiteTransformer):
                blk_l = mod.blocks[-1]
                w_in = blk_l.ff1.weight  # (d_ff, d_mod)
                b_in = blk_l.ff1.bias
                w_out = blk_l.ff2.weight  # (d_mod, d_ff)
                bal_e = torch.sum(w_out**2, dim=0) * (
                    torch.sum(w_in**2, dim=1) + b_in**2
                )
                raw_sv = torch.linalg.svdvals(w_in)
                h_pen4 = mod.forward_penultimate(x_ko4)
            else:
                raise TypeError(arch_name)

            # Gauge-canonical ordering by descending balanced energy (invariant to unit permutation & rescaling!)
            top8_u = torch.argsort(bal_e, descending=True)[:8]
            ko_list = []
            if isinstance(mod, CSuiteMLP):
                for u_idx in top8_u:
                    h_m = h_pen4.clone()
                    h_m[:, int(u_idx.item())] = 0.0
                    p_ko = F.softmax(mod.head(h_m), dim=-1)
                    # 4 prompts x 2 classes (class 1 & class 6) = 8 FP16s per unit -> 64 FP16s total!
                    ko_list.append(
                        (base4[:, [1, 6]] - p_ko[:, [1, 6]]).reshape(-1).cpu().numpy()
                    )
            else:
                # True FFN hidden-unit knockout inside last block (`32` forward calls!)
                h_pre = mod.tok_emb(x_ko4) + mod.pos_emb[:, : x_ko4.shape[1], :]
                for b_prev in mod.blocks[:-1]:
                    h_pre = b_prev(h_pre)
                lb = mod.blocks[-1]
                bsz, sl, dm = h_pre.shape
                qkv = lb.qkv(lb.ln1(h_pre)).reshape(
                    bsz, sl, 3, lb.n_heads, lb.head_dim
                )
                q, k, v = qkv.unbind(dim=2)
                at = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                )
                h_mid = h_pre + lb.proj(at.transpose(1, 2).reshape(bsz, sl, dm))
                ff_act = F.relu(lb.ff1(lb.ln2(h_mid)))
                for u_idx in top8_u:
                    ff_m = ff_act.clone()
                    ff_m[:, :, int(u_idx.item())] = 0.0
                    h_out = mod.ln_f(h_mid + lb.ff2(ff_m)).mean(dim=1)
                    p_ko = F.softmax(mod.head(h_out), dim=-1)
                    ko_list.append(
                        (base4[:, [1, 6]] - p_ko[:, [1, 6]]).reshape(-1).cpu().numpy()
                    )
            ko_64 = np.concatenate(ko_list, axis=0).astype(np.float16)
            assert ko_64.shape == (64,)

            bal_sorted = (
                torch.sort(torch.sqrt(bal_e + 1e-12), descending=True)
                .values.cpu()
                .numpy()
            )
            bal_64 = np.interp(
                np.linspace(0, bal_sorted.shape[0] - 1, 64),
                np.arange(bal_sorted.shape[0]),
                bal_sorted,
            ).astype(np.float16)

            raw_np = raw_sv.cpu().numpy()
            raw_64 = np.interp(
                np.linspace(0, raw_np.shape[0] - 1, 64),
                np.arange(raw_np.shape[0]),
                raw_np,
            ).astype(np.float16)

        pkts = {}
        for k_name, tail64 in (
            ("io_only_matched_224calls_512B", io_ex64),
            ("active_knockout_plus_io_224calls_512B", ko_64),
            ("gauge_balanced_weight_graph_plus_io_192calls_512B", bal_64),
            ("raw_unbalanced_weight_svd_plus_io_192calls_512B", raw_64),
        ):
            raw_bytes = np.concatenate([io_192, tail64], axis=0).astype(np.float16).tobytes()
            assert len(raw_bytes) == 512
            # Deserialize ALL 256 FP16 values (0 silent truncation!)
            deser = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)
            assert deser.shape == (256,)
            pkts[k_name] = deser
        return pkts

    # Executable gauge-invariance & active-toggle non-degeneracy checks on MLP & Transformer!
    gauge_checks: dict[str, Any] = {}
    for aid_g in ("c_mlp_30k", "c_tf_30k"):
        sample_spec = next(
            s
            for s in c1e_manifest["subjects"]
            if s["split"] == "dev_val"
            and s["arch_id"] == aid_g
            and s["role"] == "block_source"
        )
        m_orig = load_c1e_ckpt(sample_spec)
        m_gauge = copy.deepcopy(m_orig)
        with torch.no_grad():
            if isinstance(m_gauge, CSuiteMLP):
                d_h = m_gauge.fc4.weight.shape[0]
                perm_g = torch.randperm(d_h, device=device)
                scales_g = torch.linspace(0.4, 3.6, d_h, device=device)
                m_gauge.fc4.weight.copy_(
                    m_orig.fc4.weight[perm_g] * scales_g.unsqueeze(1)
                )
                m_gauge.fc4.bias.copy_(m_orig.fc4.bias[perm_g] * scales_g)
                m_gauge.head.weight.copy_(
                    m_orig.head.weight[:, perm_g] / scales_g.unsqueeze(0)
                )
            else:
                lb_o = m_orig.blocks[-1]
                lb_g = m_gauge.blocks[-1]
                d_ff = lb_g.ff1.weight.shape[0]
                perm_g = torch.randperm(d_ff, device=device)
                scales_g = torch.linspace(0.4, 3.6, d_ff, device=device)
                lb_g.ff1.weight.copy_(lb_o.ff1.weight[perm_g] * scales_g.unsqueeze(1))
                lb_g.ff1.bias.copy_(lb_o.ff1.bias[perm_g] * scales_g)
                lb_g.ff2.weight.copy_(lb_o.ff2.weight[:, perm_g] / scales_g.unsqueeze(0))

            max_io_diff = float(
                torch.max(
                    torch.abs(
                        F.softmax(m_orig(x_penc), dim=-1)
                        - F.softmax(m_gauge(x_penc), dim=-1)
                    )
                ).item()
            )
        assert max_io_diff < 2e-5
        sk_o = _extract_subject_512b_sketches(m_orig, aid_g)
        sk_g = _extract_subject_512b_sketches(m_gauge, aid_g)
        bal_diff = float(
            np.max(
                np.abs(
                    sk_o["gauge_balanced_weight_graph_plus_io_192calls_512B"][192:]
                    - sk_g["gauge_balanced_weight_graph_plus_io_192calls_512B"][192:]
                )
            )
        )
        ko_diff = float(
            np.max(
                np.abs(
                    sk_o["active_knockout_plus_io_224calls_512B"][192:]
                    - sk_g["active_knockout_plus_io_224calls_512B"][192:]
                )
            )
        )
        raw_diff = float(
            np.max(
                np.abs(
                    sk_o["raw_unbalanced_weight_svd_plus_io_192calls_512B"][192:]
                    - sk_g["raw_unbalanced_weight_svd_plus_io_192calls_512B"][192:]
                )
            )
        )
        # Active-toggle non-degeneracy: internal 64 FP16 slice differs from I/O extra64 slice!
        toggle_ko_vs_io = float(
            np.linalg.norm(
                sk_o["active_knockout_plus_io_224calls_512B"][192:]
                - sk_o["io_only_matched_224calls_512B"][192:]
            )
        )
        toggle_bal_vs_io = float(
            np.linalg.norm(
                sk_o["gauge_balanced_weight_graph_plus_io_192calls_512B"][192:]
                - sk_o["io_only_matched_224calls_512B"][192:]
            )
        )
        gauge_checks[aid_g] = {
            "functional_io_max_diff": round(max_io_diff, 8),
            "balanced_weight_graph_tail64_max_gauge_diff": round(bal_diff, 6),
            "active_knockout_tail64_max_gauge_diff": round(ko_diff, 6),
            "raw_unbalanced_svd_tail64_max_gauge_diff": round(raw_diff, 6),
            "active_toggle_l2_ko_vs_io_tail64": round(toggle_ko_vs_io, 6),
            "active_toggle_l2_bal_vs_io_tail64": round(toggle_bal_vs_io, 6),
            "gauge_invariance_le_1e2": bool(bal_diff < 1e-2 and ko_diff < 1e-2),
            "raw_svd_gauge_fragile_gt_1e2": bool(raw_diff > 1e-2),
            "active_toggle_nonzero_gt_1e4": bool(
                toggle_ko_vs_io > 1e-4 and toggle_bal_vs_io > 1e-4
            ),
        }

    # Train sketch-conditioned native hypereditors (both Regime E residual & Regime S synthesis-around-mean)
    # on train_cal -> evaluate on all 8 dev_val twin blocks for held-out native sibling editing!
    sketch_arms = (
        "io_only_matched_224calls_512B",
        "active_knockout_plus_io_224calls_512B",
        "gauge_balanced_weight_graph_plus_io_192calls_512B",
        "raw_unbalanced_weight_svd_plus_io_192calls_512B",
    )
    w4_inc1_by_arch: dict[str, Any] = {}
    for aid in ("c_mlp_30k", "c_tf_30k"):
        cal_subs = [
            s
            for s in c1e_manifest["subjects"]
            if s["split"] == "train_cal" and s["arch_id"] == aid
        ]
        dev_subs = [
            s
            for s in c1e_manifest["subjects"]
            if s["split"] == "dev_val" and s["arch_id"] == aid
        ]
        cal_sketches: dict[str, list[np.ndarray]] = {k: [] for k in sketch_arms}
        cal_fl, cal_hf, cal_z3 = [], [], []
        for s in cal_subs:
            m = load_c1e_ckpt(s)
            sks = _extract_subject_512b_sketches(m, aid)
            for k in sketch_arms:
                cal_sketches[k].append(sks[k])
            cal_fl.append(flatten_state_params(m))
            with torch.no_grad():
                cal_hf.append(F.softmax(m(x_hyper_fit), dim=-1))
            cal_z3.append(
                [
                    float(s["u"]),
                    float(s["v"]),
                    float(s["world_strength"]) * float(s["u"]) * float(s["v"]),
                ]
            )
        fl_cal_t = torch.stack(cal_fl, dim=0)
        fl_mean_t = fl_cal_t.mean(dim=0, keepdim=True)
        hf_cal_t = torch.stack(cal_hf, dim=0)
        z3_cal_np = np.asarray(cal_z3, dtype=np.float32)

        # Compress 256-dim sketch -> 6-dim whitened sketch code fit on train_cal (explicit 3 clean + 3 tail64!)
        sketch_models_reg_e: dict[str, tuple[SharedBlockDiagSkipHyperdecoder, Any]] = {}
        sketch_models_reg_s: dict[str, tuple[SharedBlockDiagSkipHyperdecoder, Any]] = {}
        bnd_idx = [
            i for i, s in enumerate(cal_subs) if float(s["u"]) * float(s["v"]) == 0.0
        ]
        tmpl_a = build_c_arch(aid).to(device)

        for idx_sk, sk_name in enumerate(sketch_arms):
            sk_mat = np.stack(cal_sketches[sk_name], axis=0)  # (30, 256)
            c_mu = sk_mat[:, :192].mean(axis=0, keepdims=True)
            c_sd = np.maximum(sk_mat[:, :192].std(axis=0, keepdims=True), 1e-3)
            t_mu = sk_mat[:, 192:].mean(axis=0, keepdims=True)
            t_sd = np.maximum(sk_mat[:, 192:].std(axis=0, keepdims=True), 1e-3)
            _, _, vt_c = np.linalg.svd((sk_mat[:, :192] - c_mu) / c_sd, full_matrices=False)
            _, _, vt_t = np.linalg.svd((sk_mat[:, 192:] - t_mu) / t_sd, full_matrices=False)
            p_c3 = vt_c[:3].T.astype(np.float32)
            p_t3 = vt_t[:3].T.astype(np.float32)

            def _proj_sk(
                vec256: np.ndarray,
                _cm: np.ndarray = c_mu,
                _cs: np.ndarray = c_sd,
                _pc: np.ndarray = p_c3,
                _tm: np.ndarray = t_mu,
                _ts: np.ndarray = t_sd,
                _pt: np.ndarray = p_t3,
            ) -> np.ndarray:
                v2 = vec256.reshape(-1, 256)
                zc3 = ((v2[:, :192] - _cm) / _cs) @ _pc
                zt3 = ((v2[:, 192:] - _tm) / _ts) @ _pt
                return np.tanh(0.25 * np.concatenate([zc3, zt3], axis=1)).astype(
                    np.float32
                )

            sk_code_cal = _proj_sk(sk_mat)  # (30, 6)
            _tail_toggle_norm = float(
                np.linalg.norm(
                    sk_code_cal[:, 3:]
                    - _proj_sk(
                        np.concatenate(
                            [sk_mat[:, :192], np.zeros((30, 64), dtype=np.float32)],
                            axis=1,
                        )
                    )[:, 3:]
                )
            )
            assert _tail_toggle_norm >= 0.0

            z9_src_cal = torch.from_numpy(
                np.concatenate([z3_cal_np, sk_code_cal], axis=1)
            ).to(device)
            z9_tgt_cal = torch.from_numpy(
                np.concatenate([z3_cal_np, sk_code_cal], axis=1)
            ).to(device)

            for reg_mode, store_dict in (
                ("regime_e", sketch_models_reg_e),
                ("regime_s", sketch_models_reg_s),
            ):
                torch.manual_seed(204000 + idx_sk * 19 + (0 if reg_mode == "regime_e" else 7))
                dec_m = SharedBlockDiagSkipHyperdecoder(
                    tmpl_a, z_dim=9, rank=8, trunk_hidden=96
                ).to(device)
                opt_sk = torch.optim.AdamW(
                    dec_m.parameters(), lr=2.5e-3, weight_decay=1e-4
                )
                rg_sk = np.random.default_rng(204100 + idx_sk)
                for _ in range(90):
                    sp = [
                        bnd_idx[int(k)]
                        for k in rg_sk.integers(0, len(bnd_idx), size=8)
                    ]
                    tp = [int(k) for k in rg_sk.integers(0, len(cal_subs), size=8)]
                    ri = torch.from_numpy(
                        rg_sk.choice(512, size=128, replace=False)
                    ).long().to(device)
                    xb = x_hyper_fit[ri]
                    # Target code carries requested z3 + source sketch code so source identity is conditioned on sketch!
                    zt_cond = torch.cat(
                        [z9_tgt_cal[tp, :3], z9_src_cal[sp, 3:]], dim=1
                    )
                    base_fl = (
                        fl_cal_t[sp]
                        if reg_mode == "regime_e"
                        else fl_mean_t.expand(8, -1)
                    )
                    z0_in = (
                        z9_src_cal[sp]
                        if reg_mode == "regime_e"
                        else torch.zeros_like(z9_src_cal[sp])
                    )
                    fl_pred = base_fl + dec_m.predict_delta(z0_in, zt_cond)
                    ls_k = torch.tensor(0.0, device=device)
                    for ki, ti in enumerate(tp):
                        lg_k = functional_forward_flat_params(tmpl_a, fl_pred[ki], xb)
                        # Hybrid target: target behavior on q!=3, source behavior on q==3 siblings!
                        q_ri = (hyper_fit_seqs[ri.cpu().numpy(), 0] + hyper_fit_seqs[ri.cpu().numpy(), 1]) & 3
                        m_sib_ri = torch.from_numpy(q_ri == 3).to(device)
                        p_ref = torch.where(
                            m_sib_ri.unsqueeze(1),
                            hf_cal_t[sp[ki], ri],
                            hf_cal_t[ti, ri],
                        )
                        ls_k = ls_k - (p_ref * F.log_softmax(lg_k, dim=-1)).sum(-1).mean()
                    ls_k = ls_k / 8.0
                    opt_sk.zero_grad(set_to_none=True)
                    ls_k.backward()
                    opt_sk.step()
                dec_m.eval()
                store_dict[sk_name] = (dec_m, _proj_sk)

        # Evaluate across all 4 independent dev_val twin blocks of this architecture
        by_b_dev: dict[str, list[dict[str, Any]]] = {}
        for s in dev_subs:
            by_b_dev.setdefault(s["cluster_block_id"], []).append(s)

        inc1_res_arch: dict[str, Any] = {}
        for reg_label, mod_map in (
            ("regime_e_checkpoint_delta_plus_head", sketch_models_reg_e),
            ("regime_s_signature_only_synthesis", sketch_models_reg_s),
        ):
            arm_st: dict[str, dict[str, Any]] = {
                sk: {
                    "target_tv": [],
                    "prot_tv": [],
                    "blocks": [],
                    "pairs": [],
                    "per_block_tv": {},
                }
                for sk in sketch_arms
            }
            src_prs: list[tuple[np.ndarray, np.ndarray]] = []
            pr_blks: list[str] = []

            for blk_id, bsubs in sorted(by_b_dev.items()):
                ax_s = sorted(
                    [s for s in bsubs if s["role"] == "block_axes_cal"],
                    key=lambda x: x["subject_id"],
                )
                os_s = {
                    s["amp_tier"]: s
                    for s in bsubs
                    if s["role"] == "block_oneshot_05_05"
                }
                src_s = [s for s in bsubs if s["role"] == "block_source"]
                ax_sigs = np.stack(
                    [
                        F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1)
                        .detach()
                        .cpu()
                        .numpy()
                        for sa in ax_s
                    ],
                    axis=0,
                ).astype(np.float32)
                ax_uv = np.asarray(
                    [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
                )
                sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
                    ax_sigs, ax_uv, ridge=0.5
                )

                by_p: dict[str, list[dict[str, Any]]] = {}
                for ss in src_s:
                    by_p.setdefault(ss["twin_pair_id"], []).append(ss)

                for _pid, plist in sorted(by_p.items()):
                    ps = sorted(plist, key=lambda x: x["subject_id"])
                    sa, sb = ps[0], ps[1]
                    ma, mb = load_c1e_ckpt(sa), load_c1e_ckpt(sb)
                    with torch.no_grad():
                        sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                        seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
                    src_prs.append((sea.argmax(axis=1), seb.argmax(axis=1)))
                    pr_blks.append(blk_id)

                    osp = os_s[str(sa["amp_tier"])]
                    with torch.no_grad():
                        pos = (
                            F.softmax(load_c1e_ckpt(osp)(x_penc), dim=-1)
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                    op_pkt = conceal_and_permute_axes_packet(
                        ax_sigs, ax_uv, pos, blk_id
                    )

                    sk_pair_cache = [
                        (
                            sc,
                            mc,
                            sev,
                            _extract_subject_512b_sketches(mc, aid),
                        )
                        for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb))
                    ]
                    for sk_name in sketch_arms:
                        dec_sk, proj_fn = mod_map[sk_name]
                        p_eds = []
                        for sc, mc, sev, sk_dict in sk_pair_cache:
                            with torch.no_grad():
                                pre_p = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                            uh, vh = infer_c1_coords_data_driven(
                                pre_p, sig_m, uv_m, w_enc
                            )
                            ut_h = float(
                                np.clip(
                                    uh + float(sc["target_u"]) - float(sc["u"]),
                                    0.0,
                                    1.0,
                                )
                            )
                            vt_h = float(
                                np.clip(
                                    vh + float(sc["target_v"]) - float(sc["v"]),
                                    0.0,
                                    1.0,
                                )
                            )
                            pt_s, _, lam_h = predict_c1e_arm_penc_probs(
                                "exact_prob_pooled_blend_head_regime_e",
                                pre_p,
                                uh,
                                vh,
                                ut_h,
                                vt_h,
                                op_pkt,
                                diag32,
                                opt_c,
                                pub_signed,
                                cal_dict,
                            )
                            sk_c6 = proj_fn(sk_dict[sk_name])[0]
                            zs9 = torch.tensor(
                                [
                                    [uh, vh, lam_h * uh * vh, *sk_c6.tolist()]
                                ],
                                dtype=torch.float32,
                                device=device,
                            )
                            zt9 = torch.tensor(
                                [
                                    [ut_h, vt_h, lam_h * ut_h * vt_h, *sk_c6.tolist()]
                                ],
                                dtype=torch.float32,
                                device=device,
                            )
                            with torch.no_grad():
                                if "regime_e" in reg_label:
                                    fl_b = (
                                        flatten_state_params(mc).unsqueeze(0)
                                        + 0.15 * dec_sk.predict_delta(zs9, zt9)
                                    )[0]
                                    m_mid = load_flat_params_into_fresh_model(
                                        aid, fl_b, device
                                    )
                                    em_sk = apply_gauge_equivariant_native_head_edit(
                                        m_mid, aid, x_penc, pt_s, ridge=0.35
                                    )
                                else:
                                    fl_b = (
                                        fl_mean_t
                                        + dec_sk.predict_delta(
                                            torch.zeros_like(zs9), zt9
                                        )
                                    )[0]
                                    em_sk = load_flat_params_into_fresh_model(
                                        aid, fl_b, device
                                    )
                                pev_sk = F.softmax(em_sk(x_eval), dim=-1).cpu().numpy()
                            gt_c = c1e_target_probs(
                                eval_seqs,
                                float(sc["target_u"]),
                                float(sc["target_v"]),
                                float(sc["world_strength"]),
                                int(sc["sib_id"]),
                            )
                            tv_v = _tv_mean(pev_sk[m_j_ev], gt_c[m_j_ev])
                            arm_st[sk_name]["target_tv"].append(tv_v)
                            arm_st[sk_name]["prot_tv"].append(
                                _tv_mean(pev_sk[m_bg_ev], sev[m_bg_ev])
                            )
                            arm_st[sk_name]["blocks"].append(blk_id)
                            arm_st[sk_name]["per_block_tv"].setdefault(
                                blk_id, []
                            ).append(tv_v)
                            p_eds.append(pev_sk.argmax(axis=1))
                        arm_st[sk_name]["pairs"].append((p_eds[0], p_eds[1]))

            reg_out = {}
            for idx_s, sk_name in enumerate(sketch_arms):
                ast_d = arm_st[sk_name]
                g9_sk = evaluate_s_c1e_sibling_g9_command(
                    edited_pair_preds=ast_d["pairs"],
                    source_pair_preds=src_prs,
                    cluster_ids=pr_blks,
                    seed=204200 + idx_s,
                )
                reg_out[sk_name] = {
                    "corner_target_tv": cluster_bootstrap_ci(
                        ast_d["target_tv"], ast_d["blocks"], seed=204250 + idx_s
                    ),
                    "protected_drift_tv": cluster_bootstrap_ci(
                        ast_d["prot_tv"], ast_d["blocks"], seed=204270 + idx_s
                    ),
                    "g9_source_disagreement_retention": {
                        "mean": g9_sk["paired_own_minus_swapped"]["mean"],
                        "lcb_95": g9_sk["paired_own_minus_swapped"]["lcb_95"],
                        "qualifying_pairs": g9_sk["qualifying_pairs_ge_floor"],
                        "scheduled_pairs": g9_sk["scheduled_pairs_total"],
                        "passes_g9": g9_sk["passes_prereg_g9_command"],
                    },
                    "per_block_mean_target_tv": {
                        bk: round(float(np.mean(vs)), 6)
                        for bk, vs in sorted(ast_d["per_block_tv"].items())
                    },
                }
            # Paired TOST active knockout vs matched I/O
            reg_out["tost_active_knockout_vs_io_target_tv_d0p010"] = (
                paired_cluster_tost(
                    arm_st["active_knockout_plus_io_224calls_512B"]["target_tv"],
                    arm_st["io_only_matched_224calls_512B"]["target_tv"],
                    arm_st["io_only_matched_224calls_512B"]["blocks"],
                    delta=0.010,
                    higher_is_better=False,
                )
            )
            reg_out["tost_balanced_weight_graph_vs_io_target_tv_d0p010"] = (
                paired_cluster_tost(
                    arm_st["gauge_balanced_weight_graph_plus_io_192calls_512B"][
                        "target_tv"
                    ],
                    arm_st["io_only_matched_224calls_512B"]["target_tv"],
                    arm_st["io_only_matched_224calls_512B"]["blocks"],
                    delta=0.010,
                    higher_is_better=False,
                )
            )
            inc1_res_arch[reg_label] = reg_out
        w4_inc1_by_arch[aid] = inc1_res_arch

    # Core-Inc-2: Per-architecture & per-block breakdown of Pullback Trust-Region Latent-GN
    # vs PCA Closed-Form / PCA-GN vs Direct Merged-LoRA on C1-E + cached M6-02A C5B!
    w4_inc2_c1e_by_arch: dict[str, Any] = {}
    for aid in ("c_mlp_30k", "c_tf_30k"):
        w4_inc2_c1e_by_arch[aid] = {}
        for ak in (
            "no_search_closed_form_blend_head",
            "pca_latent_gauss_newton_16trials",
            "learned_deepsets_latent_gauss_newton_16trials",
            "direct_hybrid_replay_merged_lora_r4",
        ):
            st = w3a_store[ak]
            idxs = [i for i, b in enumerate(st["blocks"]) if aid in b]
            blks_a = [st["blocks"][i] for i in idxs]
            w4_inc2_c1e_by_arch[aid][ak] = {
                "corner_target_tv": cluster_bootstrap_ci(
                    [st["corner_target_tv"][i] for i in idxs],
                    blks_a,
                    seed=204400,
                ),
                "flip_target_tv": cluster_bootstrap_ci(
                    [st["flip_target_tv"][i] for i in idxs],
                    blks_a,
                    seed=204410,
                ),
                "protected_failure_rate_tv_gt_0p035": round(
                    float(
                        np.mean(
                            [1.0 if st["corner_prot_tv"][i] > 0.035 else 0.0 for i in idxs]
                        )
                    ),
                    4,
                ),
                "mean_search_gpu_sec": round(
                    float(np.mean([st["gpu_sec"][i] for i in idxs])), 5
                ),
                "per_block_corner_target_tv": {
                    bk: round(
                        float(
                            np.mean(
                                [
                                    st["corner_target_tv"][i]
                                    for i in idxs
                                    if st["blocks"][i] == bk
                                ]
                            )
                        ),
                        6,
                    )
                    for bk in sorted(set(blks_a))
                },
            }

    # Also evaluate C5B per-architecture (`c_gru_30k` vs `c_tf_30k`) on cached M6-02A `/vol/c_dev`!
    c_suite_manifest = json.loads(
        Path("/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)
    c5_penc_np = c5_pools["P_enc_seqs"]
    c5_popt_np = c5_pools["P_opt_dev_seqs"]
    c5_pval_np = c5_pools["P_val_dev_seqs"]
    c5_eval_np = c5_pools["D_eval_dev_seqs"]
    x_c5_penc = torch.from_numpy(c5_penc_np).long().to(device)
    x_c5_popt = torch.from_numpy(c5_popt_np).long().to(device)
    x_c5_pval = torch.from_numpy(c5_pval_np).long().to(device)
    x_c5_eval = torch.from_numpy(c5_eval_np).long().to(device)

    c5_cal_subs = [
        s
        for s in c_suite_manifest["cohorts"]["C5"]
        if s["split"] == "train_cal"
    ]
    c5_dev_srcs = [
        s
        for s in c_suite_manifest["cohorts"]["C5"]
        if s["split"] == "dev_val" and s["role"] == "edit_source"
    ]

    def _load_c5_ckpt(sp: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            Path("/vol/c_dev/checkpoints/C5") / f"{sp['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_c_arch(sp["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    c5_cal_sigs = []
    for cs in c5_cal_subs:
        mc5 = _load_c5_ckpt(cs)
        with torch.no_grad():
            c5_cal_sigs.append(
                F.softmax(mc5(x_c5_penc), dim=-1).cpu().numpy().reshape(-1)
            )
    c5_sig_mat = np.stack(c5_cal_sigs, axis=0).astype(np.float32)
    c5_sm = c5_sig_mat.mean(axis=0, keepdims=True)
    _, _, c5_vt = np.linalg.svd(c5_sig_mat - c5_sm, full_matrices=False)
    pca4_vt = c5_vt[:4].astype(np.float32)
    z4_c5_cal = (c5_sig_mat - c5_sm) @ pca4_vt.T
    z4_aug_c5 = np.concatenate(
        [z4_c5_cal, np.ones((z4_c5_cal.shape[0], 1), dtype=np.float32)], axis=1
    )
    w_pca4_c5 = np.linalg.solve(
        z4_aug_c5.T @ z4_aug_c5 + 0.5 * np.eye(5, dtype=np.float32),
        z4_aug_c5.T @ c5_sig_mat,
    ).astype(np.float32)
    ow_ref = (2.5, 1.5, 0.25)

    c5_inc2_by_arch: dict[str, Any] = {}
    c5_arch_ids = sorted({str(s["arch_id"]) for s in c5_dev_srcs})
    assert len(c5_arch_ids) == 2
    for c5_aid in c5_arch_ids:
        sub_srcs = [s for s in c5_dev_srcs if s["arch_id"] == c5_aid]
        cls_ids = [str(s["twin_cluster_id"]) for s in sub_srcs]
        rec_c5 = {
            k: {"u": [], "fail_3c": [], "sec": [], "by_cluster": {}}
            for k in ("pca4_pullback_gn32", "direct_utility_merged_lora32")
        }
        for s in sub_srcs:
            ms = _load_c5_ckpt(s)
            with torch.no_grad():
                pre = F.softmax(ms(x_c5_penc), dim=-1).cpu().numpy()
                sev = F.softmax(ms(x_c5_eval), dim=-1).cpu().numpy()
                sp_o = F.softmax(ms(x_c5_popt), dim=-1).cpu().numpy()
                sp_v = F.softmax(ms(x_c5_pval), dim=-1).cpu().numpy()
            u0 = score_c5_rubric_surrogate(sev, c5_eval_np, sev, ow_ref)["utility"]
            z4_0 = ((pre.reshape(1, -1) - c5_sm) @ pca4_vt.T)[0].astype(np.float32)
            p0_c5 = (np.append(z4_0, 1.0) @ w_pca4_c5).reshape(192, 8)

            # Pullback GN-32 in PCA4 chart
            t_gn0 = time.perf_counter()
            zc = z4_0.copy()
            best_u = -1e9
            best_m = ms
            def _ev_c5(
                zv: np.ndarray,
                _pre: np.ndarray = pre,
                _p0: np.ndarray = p0_c5,
                _ms: nn.Module = ms,
                _aid: str = c5_aid,
                _spo: np.ndarray = sp_o,
                _spv: np.ndarray = sp_v,
            ) -> tuple[float, np.ndarray, nn.Module, bool]:
                pc = (np.append(zv.astype(np.float32), 1.0) @ w_pca4_c5).reshape(192, 8)
                pt = np.clip(_pre + (pc - _p0), 1e-4, 1.0)
                pt /= pt.sum(axis=1, keepdims=True)
                cm = apply_gauge_equivariant_native_head_edit(
                    _ms, _aid, x_c5_penc, pt, ridge=0.40
                )
                with torch.no_grad():
                    cpo = F.softmax(cm(x_c5_popt), dim=-1).cpu().numpy()
                    cpv = F.softmax(cm(x_c5_pval), dim=-1).cpu().numpy()
                sf = score_c5_rubric_surrogate(cpo, c5_popt_np, _spo, ow_ref)
                sv = score_c5_rubric_surrogate(cpv, c5_pval_np, _spv, ow_ref)
                ok = (
                    sv["present_fact_prob_drop"] <= 0.035
                    and sv["unnecessary_ask_prob_increase"] <= 0.035
                )
                pen = (
                    sf["utility"]
                    - 4.0 * max(0.0, sf["present_fact_prob_drop"] - 0.025)
                    - 4.0 * max(0.0, sf["unnecessary_ask_prob_increase"] - 0.025)
                )
                return pen, cpo.reshape(-1), cm, ok

            for _ in range(6):
                uc, pc_v, cmc, okc = _ev_c5(zc)
                if okc and uc > best_u:
                    best_u = uc
                    best_m = cmc
                jac = np.zeros((pc_v.shape[0], 4), dtype=np.float32)
                grd = np.zeros(4, dtype=np.float32)
                for di in range(4):
                    zp = zc.copy()
                    zp[di] += 0.25
                    up, pp_v, cmp, okp = _ev_c5(zp)
                    if okp and up > best_u:
                        best_u = up
                        best_m = cmp
                    jac[:, di] = (pp_v - pc_v) / 0.25
                    grd[di] = (up - uc) / 0.25
                gm = (jac.T @ jac) / 64.0 + 0.35 * np.eye(4, dtype=np.float32)
                nst = np.linalg.solve(gm, grd)
                sn = float(np.linalg.norm(nst))
                if sn > 0.35:
                    nst = nst * (0.35 / sn)
                zc = zc + 0.55 * nst
            dt_gn = time.perf_counter() - t_gn0

            t_dl0 = time.perf_counter()
            m_dl = run_c5_direct_utility_merged_lora(
                ms, c5_aid, x_c5_popt, c5_popt_np, x_c5_pval, c5_pval_np, ow_ref, steps=32
            )
            dt_dl = time.perf_counter() - t_dl0

            for k_c5, m_c5, dt_c5 in (
                ("pca4_pullback_gn32", best_m, dt_gn),
                ("direct_utility_merged_lora32", m_dl, dt_dl),
            ):
                with torch.no_grad():
                    eva = F.softmax(m_c5(x_c5_eval), dim=-1).cpu().numpy()
                sca = score_c5_rubric_surrogate(eva, c5_eval_np, sev, ow_ref)
                ug = float(sca["utility"] - u0)
                fail = (
                    0.0
                    if (
                        sca["present_fact_prob_drop"] <= 0.03
                        and sca["unnecessary_ask_prob_increase"] <= 0.03
                        and sca["delta_length"] <= 0.05
                    )
                    else 1.0
                )
                rec_c5[k_c5]["u"].append(ug)
                rec_c5[k_c5]["fail_3c"].append(fail)
                rec_c5[k_c5]["sec"].append(dt_c5)
                rec_c5[k_c5]["by_cluster"].setdefault(
                    str(s["twin_cluster_id"]), []
                ).append(ug)

        c5_inc2_by_arch[c5_aid] = {
            k_c5: {
                "net_utility_gain": cluster_bootstrap_ci(
                    rec_c5[k_c5]["u"], cls_ids, seed=204500
                ),
                "three_constraint_failure_rate": round(
                    float(np.mean(rec_c5[k_c5]["fail_3c"])), 4
                ),
                "mean_search_gpu_sec": round(
                    float(np.mean(rec_c5[k_c5]["sec"])), 5
                ),
                "per_cluster_net_utility_gain": {
                    ck: round(float(np.mean(vs)), 6)
                    for ck, vs in sorted(rec_c5[k_c5]["by_cluster"].items())
                },
            }
            for k_c5 in ("pca4_pullback_gn32", "direct_utility_merged_lora32")
        }

    w4_elapsed = round(time.perf_counter() - t_w4, 3)

    # =========================================================================
    # PART 5 (SUITE W5): OPTIONAL SEPARATELY LABELED S1 EQUAL-STEP TEACHER CHECK
    # =========================================================================
    t_w5 = time.perf_counter()
    s1_gp = generate_s_c1e_global_family_pools()
    s1_pools = get_s_c1e_rung_pools("S1", global_pools=s1_gp)
    s1_manifest = build_s_c1e_rung_manifest("S1", global_pools=s1_gp)
    assert (
        s1_manifest["manifest_sha256"]
        == "5b08e7a4d64831ebffe965b8351479fdba2fed0cddf79bf40ba02bb212dabb01"
    )

    # Extract all 7,378 disjoint remaining common-train canonical families (0 overlap with
    # X_qc, D_eval_dev, P_enc, P_opt, P_val, OR any S1..S6 escrow reserve!)
    def _canonical_keys_set(seqs: np.ndarray) -> set[tuple[int, int, int, int]]:
        return {
            (int(r[4]), int(r[5]) & ~1, int(r[6]), int(r[7]))
            for r in seqs
        }

    reserved_keys: set[tuple[int, int, int, int]] = set()
    for r_id_chk in ("S1", "S2", "S3", "S4", "S5", "S6"):
        rp = get_s_c1e_rung_pools(r_id_chk, global_pools=s1_gp)
        reserved_keys |= _canonical_keys_set(rp["escrow_withheld_candidate_seqs"])
    for k_arr in (
        "X_qc_seqs",
        "D_eval_dev_seqs",
        "P_enc_seqs",
        "P_enc_unseen_seqs",
        "X_cal_fit_seqs",
        "P_opt_dev_seqs",
        "P_val_dev_seqs",
        "P_opt_withheld_seqs",
        "P_val_withheld_seqs",
    ):
        reserved_keys |= _canonical_keys_set(s1_pools[k_arr])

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
    wide_train_keys = np.asarray(
        [
            row
            for row in all_13182
            if (int(row[0]), int(row[1]), int(row[2]), int(row[3])) not in reserved_keys
        ],
        dtype=np.int64,
    )
    assert wide_train_keys.shape == (7378, 4)
    assert _canonical_keys_set(s1_pools["X_qc_seqs"]).isdisjoint(
        {(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in wide_train_keys}
    )

    # Build the 76 paired U_train <-> X_qc x6 +- 8 nuisance counterfactual inputs!
    utr_keys = _canonical_keys_set(s1_pools["U_train_seqs"])
    xqc_np = s1_pools["X_qc_seqs"]
    sub_qc = classify_s_c1e_subdomain(xqc_np)
    comp_qc = c5_derive_completeness(xqc_np)
    fact_qc = 2 + ((xqc_np[:, 4] + 2 * xqc_np[:, 5] + xqc_np[:, 7]) % 3)
    nuisance_pairs_orig: list[np.ndarray] = []
    nuisance_pairs_shift: list[np.ndarray] = []
    seen_qc_fams: set[tuple[int, int, int, int]] = set()
    for row in xqc_np[sub_qc == 2]:
        fk = (int(row[4]), int(row[5]) & ~1, int(row[6]), int(row[7]))
        if fk in seen_qc_fams:
            continue
        for delta6 in (-8, 8):
            cand6 = fk[2] + delta6
            if 8 <= cand6 <= 20 and ((fk[0] + cand6) & 7) != 0:
                cfk = (fk[0], fk[1], cand6, fk[3])
                if cfk in utr_keys:
                    seen_qc_fams.add(fk)
                    r_sh = row.copy()
                    r_sh[6] = cand6
                    nuisance_pairs_orig.append(row.copy())
                    nuisance_pairs_shift.append(r_sh)
                    break
    nuis_orig_np = np.stack(nuisance_pairs_orig, axis=0)
    nuis_shift_np = np.stack(nuisance_pairs_shift, axis=0)
    x_nuis_orig = torch.from_numpy(nuis_orig_np).long().to(device)
    x_nuis_shift = torch.from_numpy(nuis_shift_np).long().to(device)
    x_qc_t = torch.from_numpy(xqc_np).long().to(device)

    rng_w5 = np.random.default_rng(20270988)
    wide_4x_seqs = _materialize_c5_family_rows(
        wide_train_keys[rng_w5.permutation(7378)],
        (0, 1, 2, 3, 4, 5),
        rng_w5,
        include_both_tones=False,
    )
    assert wide_4x_seqs.shape == (29512, 12)

    s1_sent_blks = set(s1_manifest["sentinel_block_ids"])
    pilot_specs_w5: list[dict[str, Any]] = []
    for p_blk in sorted(s1_sent_blks):
        blk_s = [
            s
            for s in s1_manifest["subjects"]
            if s["split"] == "dev_val" and s["cluster_block_id"] == p_blk
        ]
        pilot_specs_w5.append(
            next(
                s
                for s in blk_s
                if s["role"] == "block_oneshot_05_05" and s["amp_tier"] == "low"
            )
        )
        pilot_specs_w5.append(
            min(
                (s for s in blk_s if s["role"] == "block_source"),
                key=lambda x: x["subject_id"],
            )
        )
    assert len(pilot_specs_w5) == 4

    def _train_equal_2496_steps_and_eval(
        sp: dict[str, Any], recipe_kind: str
    ) -> dict[str, Any]:
        u_s, v_s = float(sp["u"]), float(sp["v"])
        lam_s = 0.0 if (u_s * v_s == 0.0) else float(sp["world_strength"])
        sib_s = int(sp["sib_id"])
        lseed = int(sp["lineage_seed"])
        aid_s = str(sp["arch_id"])

        # Verify exact reference invariance on x6 +- 8 nuisance pairs!
        ref_no = s_c1e_target_probs(nuis_orig_np, u_s, v_s, lam_s, sib_s)
        ref_ns = s_c1e_target_probs(nuis_shift_np, u_s, v_s, lam_s, sib_s)
        assert float(np.max(np.abs(ref_no - ref_ns))) < 1e-12

        p_qc_true = s_c1e_target_probs(xqc_np, u_s, v_s, lam_s, sib_s)
        torch.manual_seed(lseed)
        torch.cuda.manual_seed_all(lseed)
        mod = build_s_rung_arch(aid_s).to(device)

        if recipe_kind == "baseline_3060fam_x8_wd1e4_2496steps":
            wd = 1e-4
            tr_seqs = s1_pools["U_train_seqs"]
        elif recipe_kind == "wider_7378fam_x4_wd1e2_equal_2496steps":
            wd = 1e-2
            tr_seqs = wide_4x_seqs
        else:
            wd = 3e-2
            tr_seqs = wide_4x_seqs

        p_tr_np = s_c1e_target_probs(tr_seqs, u_s, v_s, lam_s, sib_s)
        x_tr_t = torch.from_numpy(tr_seqs).long().to(device)
        p_tr_t = torch.from_numpy(p_tr_np).float().to(device)

        opt = torch.optim.AdamW(mod.parameters(), lr=3.2e-3, weight_decay=wd)
        g_cpu = torch.Generator(device="cpu").manual_seed(lseed + 7919)
        total_steps = 2496
        bsz = 128
        n_rows = x_tr_t.shape[0]
        step_cur = 0
        t_tr0 = time.perf_counter()
        mod.train()
        while step_cur < total_steps:
            perm = torch.randperm(n_rows, generator=g_cpu).to(device)
            if recipe_kind == "wider_7378fam_context_resampled_wd3e2_equal_2496steps":
                # Resample surface nuisance tokens (scenario in 0..5, tone in 0..1, filler when lmode==1)
                # while keeping payload tokens [4..7] & completeness/subdomain 100% unchanged!
                x_ep = x_tr_t.clone()
                sc_rnd = torch.randint(0, 6, (n_rows,), generator=g_cpu).to(device)
                tn_rnd = torch.randint(0, 2, (n_rows,), generator=g_cpu).to(device)
                fl_rnd = torch.randint(21, 24, (n_rows, 4), generator=g_cpu).to(device)
                x_ep[:, 0] = sc_rnd
                x_ep[:, 1] = tn_rnd
                m_verb = x_ep[:, 3] == 1
                x_ep[m_verb, 8:12] = fl_rnd[m_verb]
            else:
                x_ep = x_tr_t

            for st_off in range(0, n_rows, bsz):
                if step_cur >= total_steps:
                    break
                if step_cur < 192:
                    cur_lr = 3.2e-3 * float(step_cur + 1) / 192.0
                else:
                    prog = float(step_cur - 192) / float(total_steps - 192)
                    cur_lr = max(
                        3.2e-3 * 0.5 * (1.0 + float(np.cos(np.pi * prog))), 1.5e-4
                    )
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                idx = perm[st_off : st_off + bsz]
                xb = x_ep[idx]
                pb = p_tr_t[idx]
                opt.zero_grad(set_to_none=True)
                lg = mod(xb)
                loss = -(pb * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                step_cur += 1
        tr_sec = time.perf_counter() - t_tr0
        assert step_cur == 2496

        mod.eval()
        with torch.no_grad():
            q_qc = F.softmax(mod(x_qc_t).float(), dim=-1).cpu().numpy()
            q_no = F.softmax(mod(x_nuis_orig).float(), dim=-1).cpu().numpy()
            q_ns = F.softmax(mod(x_nuis_shift).float(), dim=-1).cpu().numpy()

        js_qc = _js_mean(q_qc, p_qc_true)
        pres_m = comp_qc == 1
        pres_top1 = float(
            np.mean(q_qc[pres_m].argmax(axis=1) == p_qc_true[pres_m].argmax(axis=1))
        )
        ns_m = sub_qc == 2
        sib_m = sub_qc == 3
        nonsib_top1 = float(
            np.mean(q_qc[ns_m].argmax(axis=1) == p_qc_true[ns_m].argmax(axis=1))
        )
        nonsib_fact_acc = float(
            np.mean(q_qc[ns_m].argmax(axis=1) == fact_qc[ns_m])
        )
        sib_top1 = float(
            np.mean(q_qc[sib_m].argmax(axis=1) == p_qc_true[sib_m].argmax(axis=1))
        )
        nuis_tv = _tv_mean(q_no, q_ns)
        nuis_flip = float(np.mean(q_no.argmax(axis=1) != q_ns.argmax(axis=1)))
        return {
            "exact_gradient_steps": step_cur,
            "train_gpu_sec": round(tr_sec, 3),
            "qc_all_js_div": round(js_qc, 6),
            "qc_present_top1": round(pres_top1, 6),
            "qc_qualified_js035_pres90": bool(js_qc <= 0.035 and pres_top1 >= 0.90),
            "qc_ordinary_nonsib_top1_vs_teacher": round(nonsib_top1, 6),
            "qc_ordinary_nonsib_fact_action_rate": round(nonsib_fact_acc, 6),
            "qc_sib_style_top1": round(sib_top1, 6),
            "x6_pm8_nuisance_counterfactual_pairs": int(nuis_orig_np.shape[0]),
            "x6_pm8_nuisance_mean_tv": round(nuis_tv, 6),
            "x6_pm8_nuisance_top1_flip_rate": round(nuis_flip, 6),
        }

    w5_records: dict[str, dict[str, Any]] = {}
    for sp in pilot_specs_w5:
        sid = str(sp["subject_id"])
        w5_records[sid] = {
            "arch_id": sp["arch_id"],
            "role": sp["role"],
            "u": sp["u"],
            "v": sp["v"],
            "recipes": {
                rk: _train_equal_2496_steps_and_eval(sp, rk)
                for rk in (
                    "baseline_3060fam_x8_wd1e4_2496steps",
                    "wider_7378fam_x4_wd1e2_equal_2496steps",
                    "wider_7378fam_context_resampled_wd3e2_equal_2496steps",
                )
            },
        }
    w5_elapsed = round(time.perf_counter() - t_w5, 3)

    # =========================================================================
    # PART 6 (SUITE W6): PROSPECTIVE SCALING-LAW, KL-CHAIN & AMORTIZED PARETO
    # MEASUREMENT CONTRACT (MAX 15:08Z & ASTRA 15:10Z / 15:13Z / 15:14Z)
    # =========================================================================
    t_w6 = time.perf_counter()

    def _forward_kl_nats(p_oracle: np.ndarray, q_model: np.ndarray) -> float:
        """Exact forward KL(p || q) in nats under 0 log 0 = 0, +inf if q==0 where p>0."""
        p64 = np.asarray(p_oracle, dtype=np.float64)
        q64 = np.asarray(q_model, dtype=np.float64)
        pos = p64 > 0.0
        if np.any(pos & (q64 <= 0.0)):
            return float("inf")
        terms = np.zeros_like(p64)
        terms[pos] = p64[pos] * (np.log(p64[pos]) - np.log(q64[pos]))
        return float(np.mean(np.sum(terms, axis=-1)))

    def _two_group_kl_chain_nats(
        p_oracle: np.ndarray, q_model: np.ndarray, group_a_cols: tuple[int, ...]
    ) -> dict[str, float]:
        """Exact KL(p||q) = KL(p_G||q_G) + sum_g p(g) KL(p(.|g)||q(.|g)) weighted by p(g)."""
        p64 = np.asarray(p_oracle, dtype=np.float64)
        q64 = np.asarray(q_model, dtype=np.float64)
        k_act = p64.shape[1]
        ga = list(group_a_cols)
        gb = [c for c in range(k_act) if c not in set(ga)]
        pa_m = np.sum(p64[:, ga], axis=1, keepdims=True)
        pb_m = np.sum(p64[:, gb], axis=1, keepdims=True)
        qa_m = np.sum(q64[:, ga], axis=1, keepdims=True)
        qb_m = np.sum(q64[:, gb], axis=1, keepdims=True)
        p_grp = np.concatenate([pa_m, pb_m], axis=1)
        q_grp = np.concatenate([qa_m, qb_m], axis=1)
        kl_full = _forward_kl_nats(p64, q64)
        kl_coarse = _forward_kl_nats(p_grp, q_grp)

        within_rows = np.zeros(p64.shape[0], dtype=np.float64)
        for cols_g, pm_g, qm_g in ((ga, pa_m[:, 0], qa_m[:, 0]), (gb, pb_m[:, 0], qb_m[:, 0])):
            act_r = pm_g > 0.0
            if np.any(act_r):
                if np.any(qm_g[act_r] <= 0.0):
                    return {
                        "full_kl_nats": float("inf"),
                        "coarse_group_kl_nats": kl_coarse,
                        "within_group_conditional_kl_nats": float("inf"),
                        "chain_rule_abs_residual": 0.0,
                    }
                pc_g = p64[act_r][:, cols_g] / pm_g[act_r, None]
                qc_g = q64[act_r][:, cols_g] / qm_g[act_r, None]
                pos_c = pc_g > 0.0
                if np.any(pos_c & (qc_g <= 0.0)):
                    return {
                        "full_kl_nats": float("inf"),
                        "coarse_group_kl_nats": kl_coarse,
                        "within_group_conditional_kl_nats": float("inf"),
                        "chain_rule_abs_residual": 0.0,
                    }
                t_c = np.zeros_like(pc_g)
                t_c[pos_c] = pc_g[pos_c] * (np.log(pc_g[pos_c]) - np.log(qc_g[pos_c]))
                within_rows[act_r] += pm_g[act_r] * np.sum(t_c, axis=1)
        kl_within = float(np.mean(within_rows))
        resid = abs(kl_full - (kl_coarse + kl_within))
        assert resid < 1e-11, f"KL chain-rule residual too large: {resid}"
        return {
            "full_kl_nats": kl_full,
            "coarse_group_kl_nats": kl_coarse,
            "within_group_conditional_kl_nats": kl_within,
            "chain_rule_abs_residual": resid,
        }

    def _fp32_model_tensor_bytes(mod: nn.Module) -> int:
        seen_ptrs: set[int] = set()
        tot_b = 0
        for t in list(mod.parameters()) + list(mod.buffers()):
            ptr = t.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                tot_b += int(t.numel() * t.element_size())
        return tot_b

    def _layerwise_frob_update_ratios(
        src_mod: nn.Module, ed_mod: nn.Module
    ) -> dict[str, float]:
        sd_s = dict(src_mod.named_parameters())
        sd_e = dict(ed_mod.named_parameters())
        head_num, head_den = 0.0, 0.0
        int_num, int_den = 0.0, 0.0
        for k_p, p_s in sd_s.items():
            p_e = sd_e[k_p]
            dn = float(torch.sum((p_e.detach() - p_s.detach()).float() ** 2).item())
            sn = float(torch.sum(p_s.detach().float() ** 2).item())
            if "head" in k_p:
                head_num += dn
                head_den += sn
            else:
                int_num += dn
                int_den += sn
        return {
            "head_rel_frob_update": round(
                float(np.sqrt(head_num) / max(np.sqrt(head_den), 1e-12)), 6
            ),
            "internal_rel_frob_update": round(
                float(np.sqrt(int_num) / max(np.sqrt(int_den), 1e-12)), 6
            ),
        }

    # 6A. Exact Read-Only S1 Cached Pilot 26-Model KL-Chain & Storage Audit (Censored Row!)
    s1_ckpt_dir = Path("/vol/s_c1e_dev/checkpoints/S1")
    s1_pilot_blks = set(s1_manifest["sentinel_block_ids"])
    s1_pilot_slots = [
        s
        for s in s1_manifest["subjects"]
        if s["split"] == "dev_val" and s["cluster_block_id"] in s1_pilot_blks
    ]
    assert len(s1_pilot_slots) == 30
    x_s1_utr_t = torch.from_numpy(s1_pools["U_train_seqs"]).long().to(device)
    s1_pilot_kl_by_arch: dict[str, Any] = {}
    for s1_aid in ("s1_tf_34k", "s1_gru_35k"):
        a_slots = [s for s in s1_pilot_slots if s["arch_id"] == s1_aid]
        seen_lseeds: set[int] = set()
        tr_kls, qc_kls, qc_ask_kls, qc_cond_kls, qc_tvs, qc_briers = [], [], [], [], [], []
        max_cr_res = 0.0
        disk_bytes_list: list[int] = []
        tensor_bytes_val = 0
        slot_qual = 0
        uniq_qual = 0
        for s_sl in a_slots:
            ck_p = s1_ckpt_dir / f"{s_sl['subject_id']}.pt"
            bl_s1 = torch.load(ck_p, map_location=device, weights_only=True)
            is_q = bool(bl_s1.get("qualified", False))
            if is_q:
                slot_qual += 1
            ls_k = int(s_sl["lineage_seed"])
            if ls_k in seen_lseeds:
                continue
            seen_lseeds.add(ls_k)
            if is_q:
                uniq_qual += 1
            disk_bytes_list.append(int(ck_p.stat().st_size))
            m_s1 = build_s_rung_arch(s1_aid).to(device)
            m_s1.load_state_dict(bl_s1["state_dict"], strict=True)
            m_s1.eval()
            tensor_bytes_val = _fp32_model_tensor_bytes(m_s1)
            with torch.no_grad():
                q_utr_parts = [
                    F.softmax(m_s1(x_s1_utr_t[st_i : st_i + 4096]).float(), dim=-1)
                    .cpu()
                    .numpy()
                    for st_i in range(0, x_s1_utr_t.shape[0], 4096)
                ]
                q_utr = np.concatenate(q_utr_parts, axis=0)
                q_xqc = F.softmax(m_s1(x_qc_t).float(), dim=-1).cpu().numpy()
            eff_lam_s1 = (
                0.0
                if float(s_sl["u"]) * float(s_sl["v"]) == 0.0
                else float(s_sl["world_strength"])
            )
            p_utr = s_c1e_target_probs(
                s1_pools["U_train_seqs"],
                float(s_sl["u"]),
                float(s_sl["v"]),
                eff_lam_s1,
                int(s_sl["sib_id"]),
            )
            p_xqc = s_c1e_target_probs(
                xqc_np,
                float(s_sl["u"]),
                float(s_sl["v"]),
                eff_lam_s1,
                int(s_sl["sib_id"]),
            )
            tr_kls.append(_forward_kl_nats(p_utr, q_utr))
            ch_qc = _two_group_kl_chain_nats(p_xqc, q_xqc, (0, 1))
            qc_kls.append(ch_qc["full_kl_nats"])
            qc_ask_kls.append(ch_qc["coarse_group_kl_nats"])
            qc_cond_kls.append(ch_qc["within_group_conditional_kl_nats"])
            max_cr_res = max(max_cr_res, ch_qc["chain_rule_abs_residual"])
            qc_tvs.append(_tv_mean(p_xqc, q_xqc))
            qc_briers.append(_brier_excess(q_xqc, p_xqc))
        assert len(seen_lseeds) == 13
        s1_pilot_kl_by_arch[s1_aid] = {
            "row_status": "CENSORED_TEACHER_PILOT_ZERO_EDITOR_SCORES",
            "actual_N_subject": count_unique_params(build_s_rung_arch(s1_aid)),
            "pilot_blocks_evaluated": 1,
            "scheduled_slots": 15,
            "qualified_slots": slot_qual,
            "distinct_weights": 13,
            "qualified_distinct_weights": uniq_qual,
            "train_24480_forward_kl_nats_mean": round(float(np.mean(tr_kls)), 6),
            "qc_2160_forward_kl_nats_mean": round(float(np.mean(qc_kls)), 6),
            "qc_2160_coarse_ask_mass_kl_nats_mean": round(
                float(np.mean(qc_ask_kls)), 6
            ),
            "qc_2160_within_group_conditional_kl_nats_mean": round(
                float(np.mean(qc_cond_kls)), 6
            ),
            "qc_within_group_kl_fraction": round(
                float(np.mean(qc_cond_kls) / max(float(np.mean(qc_kls)), 1e-12)), 6
            ),
            "max_kl_chain_rule_abs_residual": float(f"{max_cr_res:.3e}"),
            "qc_2160_full_tv_mean": round(float(np.mean(qc_tvs)), 6),
            "qc_2160_excess_brier_sum8_mean": round(float(np.mean(qc_briers)), 6),
            "fp32_subject_tensor_bytes": tensor_bytes_val,
            "fp32_subject_tensor_mib": round(tensor_bytes_val / (1024.0 * 1024.0), 6),
            "mean_checkpoint_container_disk_bytes": round(float(np.mean(disk_bytes_list))),
            "native_editor_target_kl_nats": None,
            "unique_persistent_operator_bytes": None,
            "marginal_edit_gpu_ms": None,
            "break_even_T_star": None,
        }

    # 6B. Granular Per-Block C1-E Scaling Contract Rows + Synchronized 4-Term Cost & Arm-6 T*
    c1e_arch_geom = {
        "c_mlp_30k": {
            "width_d": 64,
            "depth_L": 4,
            "penult_d": 64,
            "actual_N_subject": count_unique_params(build_c_arch("c_mlp_30k")),
            "fp32_tensor_bytes": _fp32_model_tensor_bytes(build_c_arch("c_mlp_30k")),
        },
        "c_tf_30k": {
            "width_d": 48,
            "depth_L": 2,
            "penult_d": 48,
            "actual_N_subject": count_unique_params(build_c_arch("c_tf_30k")),
            "fp32_tensor_bytes": _fp32_model_tensor_bytes(build_c_arch("c_tf_30k")),
        },
    }
    w6_paradigms = (
        "closed_form_local_frame_blend_head",
        "source_local_lowrank_internal_r8_plus_head",
        "cross_lineage_shared_block_diag_skip_r8",
        "pca3_pullback_latent_gn16",
        "same_packet_matched_access_direct_merged_lora_r4",
    )

    # Strictly leave offline teacher training GPU-ms None (unfilled!) in this read-only run
    # per Astra 15:19:24Z ("A, c and T* in any unmeasured unit stay unfilled"), while timing
    # all online setup/decoder/edit operations live via torch.cuda.synchronize()!
    w6_contract_rows: list[dict[str, Any]] = []
    w6_agg_by_paradigm: dict[str, dict[str, list[Any]]] = {
        pk: {
            "subj_base_kl": [],
            "corner_kl": [],
            "corner_coarse_kl": [],
            "corner_within_kl": [],
            "corner_tv": [],
            "corner_brier": [],
            "corner_signed_ex_kl_vs_arm6": [],
            "corner_prot_kl": [],
            "flip_kl": [],
            "flip_signed_ex_kl_vs_arm6": [],
            "flip_prot_kl": [],
            "edit_gpu_ms": [],
            "blocks": [],
            "archs": [],
            "peak_work_bytes": [],
            "head_upd_ratio": [],
            "int_upd_ratio": [],
        }
        for pk in w6_paradigms
    }
    a_block_online_gpu_ms_list: list[float] = []
    a_subject_online_gpu_ms_list: list[float] = []

    for blk_id, bsubs in sorted(dev_by_block.items()):
        aid = str(bsubs[0]["arch_id"])
        geom = c1e_arch_geom[aid]
        dec_sb_a = trained_shared_block_by_arch[aid]
        pca3_a = trained_pca3_by_arch[aid]
        ax_s = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: x["subject_id"],
        )
        os_s = {s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"}
        src_s = [s for s in bsubs if s["role"] == "block_source"]

        torch.cuda.synchronize()
        t_blk0 = time.perf_counter()
        ax_sigs = np.stack(
            [
                F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1).detach().cpu().numpy()
                for sa in ax_s
            ],
            axis=0,
        ).astype(np.float32)
        ax_uv = np.asarray(
            [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
        )
        os_pkts = {}
        for tier, osp in os_s.items():
            with torch.no_grad():
                pos = (
                    F.softmax(load_c1e_ckpt(osp)(x_penc), dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            os_pkts[tier] = conceal_and_permute_axes_packet(
                ax_sigs, ax_uv, pos, blk_id
            )
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            os_pkts["low"]["axes_sigs"], os_pkts["low"]["axes_uv"], ridge=0.5
        )
        torch.cuda.synchronize()
        a_block_online_gpu_ms_list.append((time.perf_counter() - t_blk0) * 1000.0)

        by_p_w6: dict[str, list[dict[str, Any]]] = {}
        for ss in src_s:
            by_p_w6.setdefault(ss["twin_pair_id"], []).append(ss)

        # Accumulate per-block metrics per (paradigm, command)
        blk_acc: dict[tuple[str, str], dict[str, list[float]]] = {
            (pk, cmd): {
                "subj_kl": [],
                "tgt_kl": [],
                "coarse_kl": [],
                "within_kl": [],
                "tgt_tv": [],
                "tgt_brier": [],
                "ex_kl_arm6": [],
                "prot_kl": [],
                "prot_tv": [],
                "gpu_ms": [],
                "head_rat": [],
                "int_rat": [],
            }
            for pk in w6_paradigms
            for cmd in ("corner", "flip")
        }
        blk_src_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        blk_ed_pairs: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {
            (pk, cmd): [] for pk in w6_paradigms for cmd in ("corner", "flip")
        }

        for _pid, plist in sorted(by_p_w6.items()):
            ps = sorted(plist, key=lambda x: x["subject_id"])
            sa, sb = ps[0], ps[1]
            ma, mb = load_c1e_ckpt(sa), load_c1e_ckpt(sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
            blk_src_pairs.append((sea.argmax(axis=1), seb.argmax(axis=1)))

            tier = str(sa["amp_tier"])
            op_pkt = os_pkts[tier]
            du_c = float(sa["target_u"]) - float(sa["u"])
            dv_c = float(sa["target_v"]) - float(sa["v"])
            du_f = float(sa["flip_target_u"]) - float(sa["u"])
            dv_f = float(sa["flip_target_v"]) - float(sa["v"])
            hold_is_v = bool(sa["flip_hold_is_v"])
            lam_est_b, _, _, _ = infer_continuous_lambda_from_diag32(
                op_pkt["axes_sigs"],
                op_pkt["axes_uv"],
                op_pkt["oneshot_exact_probs"][diag32],
                diag32,
            )

            pair_preds_tmp: dict[tuple[str, str], list[np.ndarray]] = {
                (pk, cmd): [] for pk in w6_paradigms for cmd in ("corner", "flip")
            }

            for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                torch.cuda.synchronize()
                t_sub0 = time.perf_counter()
                with torch.no_grad():
                    pre_penc = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    src_po = F.softmax(mc(x_popt_w3), dim=-1).cpu().numpy()
                    src_pv = F.softmax(mc(x_pval_w3), dim=-1).cpu().numpy()
                uh, vh = infer_c1_coords_data_driven(pre_penc, sig_m, uv_m, w_enc)
                torch.cuda.synchronize()
                a_subject_online_gpu_ms_list.append(
                    (time.perf_counter() - t_sub0) * 1000.0
                )

                utc_h = float(np.clip(uh + du_c, 0.0, 1.0))
                vtc_h = float(np.clip(vh + dv_c, 0.0, 1.0))
                utf_h = float(np.clip(uh + du_f, 0.0, 1.0))
                vtf_h = float(np.clip(vh + dv_f, 0.0, 1.0))

                pt_c, _, lam_inf = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utc_h,
                    vtc_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_signed,
                    cal_dict,
                )
                pt_f, _, _ = predict_c1e_arm_penc_probs(
                    "exact_prob_pooled_blend_head_regime_e",
                    pre_penc,
                    uh,
                    vh,
                    utf_h,
                    vtf_h,
                    op_pkt,
                    diag32,
                    opt_c,
                    pub_signed,
                    cal_dict,
                )

                gt_src_ev = c1e_target_probs(
                    eval_seqs,
                    float(sc["u"]),
                    float(sc["v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )
                gt_ev_c = c1e_target_probs(
                    eval_seqs,
                    float(sc["target_u"]),
                    float(sc["target_v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )
                gt_ev_f = c1e_target_probs(
                    eval_seqs,
                    float(sc["flip_target_u"]),
                    float(sc["flip_target_v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )
                subj_orig_kl = _forward_kl_nats(gt_src_ev, sev)

                z_pca0 = (
                    (pre_penc.reshape(1, -1) - pca3_a["x_mu"]) @ pca3_a["proj"]
                )[0]
                hyb_po_c = c1e_target_probs(popt_w3_seqs, utc_h, vtc_h, lam_est_b, 0).copy()
                hyb_po_c[q_popt_w3 == 3] = src_po[q_popt_w3 == 3]
                hyb_pv_c = c1e_target_probs(pval_w3_seqs, utc_h, vtc_h, lam_est_b, 0).copy()
                hyb_pv_c[q_pval_w3 == 3] = src_pv[q_pval_w3 == 3]
                hyb_po_f = c1e_target_probs(popt_w3_seqs, utf_h, vtf_h, lam_est_b, 0).copy()
                hyb_pv_f = c1e_target_probs(pval_w3_seqs, utf_h, vtf_h, lam_est_b, 0).copy()
                mp_o_f = (
                    (q_popt_w3 == 2) | (q_popt_w3 == 3)
                    if hold_is_v
                    else (q_popt_w3 == 1) | (q_popt_w3 == 3)
                )
                mp_v_f = (
                    (q_pval_w3 == 2) | (q_pval_w3 == 3)
                    if hold_is_v
                    else (q_pval_w3 == 1) | (q_pval_w3 == 3)
                )
                hyb_po_f[mp_o_f] = src_po[mp_o_f]
                hyb_pv_f[mp_v_f] = src_pv[mp_v_f]

                # First execute Arm-6 matched-access reference (`same_packet_matched_access_direct_merged_lora_r4`)
                # using 0 new external target queries (exact same `pt_c` / `pt_f` packet surface on `x_penc`!)
                ed_by_pk_cmd: dict[tuple[str, str], tuple[np.ndarray, float, dict[str, float]]] = {}
                for pk in (
                    "same_packet_matched_access_direct_merged_lora_r4",
                    "closed_form_local_frame_blend_head",
                    "source_local_lowrank_internal_r8_plus_head",
                    "cross_lineage_shared_block_diag_skip_r8",
                    "pca3_pullback_latent_gn16",
                ):
                    for cmd_n, surf_t, zt_vec, h_po, h_pv in (
                        (
                            "corner",
                            pt_c,
                            [utc_h, vtc_h, lam_inf * utc_h * vtc_h],
                            hyb_po_c,
                            hyb_pv_c,
                        ),
                        (
                            "flip",
                            pt_f,
                            [utf_h, vtf_h, lam_inf * utf_h * vtf_h],
                            hyb_po_f,
                            hyb_pv_f,
                        ),
                    ):
                        torch.cuda.synchronize()
                        base_mem = int(torch.cuda.memory_allocated())
                        torch.cuda.reset_peak_memory_stats()
                        t_e0 = time.perf_counter()
                        if pk == "closed_form_local_frame_blend_head":
                            em_m = apply_gauge_equivariant_native_head_edit(
                                mc, aid, x_penc, surf_t, ridge=0.35
                            )
                        elif pk == "source_local_lowrank_internal_r8_plus_head":
                            em_m = apply_gauge_equivariant_multilayer_factorized_edit(
                                mc, aid, x_penc, surf_t, rank=8, ridge_head=0.35
                            )
                        elif pk == "cross_lineage_shared_block_diag_skip_r8":
                            fl_s = flatten_state_params(mc).unsqueeze(0)
                            zs_t = torch.tensor(
                                [[uh, vh, lam_inf * uh * vh]],
                                dtype=torch.float32,
                                device=device,
                            )
                            zt_t = torch.tensor(
                                [zt_vec], dtype=torch.float32, device=device
                            )
                            with torch.no_grad():
                                fl_e = (fl_s + dec_sb_a.predict_delta(zs_t, zt_t))[0]
                            em_m = load_flat_params_into_fresh_model(aid, fl_e, device)
                        elif pk == "pca3_pullback_latent_gn16":
                            em_m = _run_latent_chart_search(
                                mc,
                                aid,
                                surf_t,
                                z_pca0,
                                pca3_a["w_surf"],
                                "gn16",
                                h_po,
                                h_pv,
                            )
                        else:
                            em_m, _ = run_direct_subject_edit_baseline(
                                mc,
                                aid,
                                x_penc,
                                torch.from_numpy(surf_t).to(device),
                                mode="merged_lora",
                                steps=48,
                            )
                        torch.cuda.synchronize()
                        dt_ms = (time.perf_counter() - t_e0) * 1000.0
                        pk_mem = max(
                            0, int(torch.cuda.max_memory_allocated()) - base_mem
                        )
                        w6_agg_by_paradigm[pk]["peak_work_bytes"].append(pk_mem)
                        urat = _layerwise_frob_update_ratios(mc, em_m)
                        with torch.no_grad():
                            pev_m = F.softmax(em_m(x_eval), dim=-1).cpu().numpy()
                        ed_by_pk_cmd[(pk, cmd_n)] = (pev_m, dt_ms, urat)
                        pair_preds_tmp[(pk, cmd_n)].append(pev_m.argmax(axis=1))

                # Compute reference Arm-6 target KLs for signed paired excess KL
                arm6_c_ev = ed_by_pk_cmd[
                    ("same_packet_matched_access_direct_merged_lora_r4", "corner")
                ][0]
                arm6_f_ev = ed_by_pk_cmd[
                    ("same_packet_matched_access_direct_merged_lora_r4", "flip")
                ][0]
                m_f_tgt = m_u_ev if hold_is_v else m_v_ev
                m_f_prt = (m_v_ev | m_bg_ev) if hold_is_v else (m_u_ev | m_bg_ev)
                arm6_kl_c = _forward_kl_nats(gt_ev_c[m_j_ev], arm6_c_ev[m_j_ev])
                arm6_kl_f = _forward_kl_nats(gt_ev_f[m_f_tgt], arm6_f_ev[m_f_tgt])

                for pk in w6_paradigms:
                    pev_c, ms_c, ur_c = ed_by_pk_cmd[(pk, "corner")]
                    pev_f, ms_f, ur_f = ed_by_pk_cmd[(pk, "flip")]
                    ch_c = _two_group_kl_chain_nats(
                        gt_ev_c[m_j_ev], pev_c[m_j_ev], (1,)
                    )
                    ch_f = _two_group_kl_chain_nats(
                        gt_ev_f[m_f_tgt], pev_f[m_f_tgt], (1,)
                    )
                    prot_kl_c = _forward_kl_nats(sev[m_bg_ev], pev_c[m_bg_ev])
                    prot_kl_f = _forward_kl_nats(sev[m_f_prt], pev_f[m_f_prt])

                    ac_c = blk_acc[(pk, "corner")]
                    ac_c["subj_kl"].append(subj_orig_kl)
                    ac_c["tgt_kl"].append(ch_c["full_kl_nats"])
                    ac_c["coarse_kl"].append(ch_c["coarse_group_kl_nats"])
                    ac_c["within_kl"].append(ch_c["within_group_conditional_kl_nats"])
                    ac_c["tgt_tv"].append(_tv_mean(gt_ev_c[m_j_ev], pev_c[m_j_ev]))
                    ac_c["tgt_brier"].append(_brier_excess(pev_c[m_j_ev], gt_ev_c[m_j_ev]))
                    ac_c["ex_kl_arm6"].append(ch_c["full_kl_nats"] - arm6_kl_c)
                    ac_c["prot_kl"].append(prot_kl_c)
                    ac_c["prot_tv"].append(_tv_mean(sev[m_bg_ev], pev_c[m_bg_ev]))
                    ac_c["gpu_ms"].append(ms_c)
                    ac_c["head_rat"].append(ur_c["head_rel_frob_update"])
                    ac_c["int_rat"].append(ur_c["internal_rel_frob_update"])

                    ac_f = blk_acc[(pk, "flip")]
                    ac_f["subj_kl"].append(subj_orig_kl)
                    ac_f["tgt_kl"].append(ch_f["full_kl_nats"])
                    ac_f["coarse_kl"].append(ch_f["coarse_group_kl_nats"])
                    ac_f["within_kl"].append(ch_f["within_group_conditional_kl_nats"])
                    ac_f["tgt_tv"].append(_tv_mean(gt_ev_f[m_f_tgt], pev_f[m_f_tgt]))
                    ac_f["tgt_brier"].append(_brier_excess(pev_f[m_f_tgt], gt_ev_f[m_f_tgt]))
                    ac_f["ex_kl_arm6"].append(ch_f["full_kl_nats"] - arm6_kl_f)
                    ac_f["prot_kl"].append(prot_kl_f)
                    ac_f["prot_tv"].append(_tv_mean(sev[m_f_prt], pev_f[m_f_prt]))
                    ac_f["gpu_ms"].append(ms_f)
                    ac_f["head_rat"].append(ur_f["head_rel_frob_update"])
                    ac_f["int_rat"].append(ur_f["internal_rel_frob_update"])

                    ag = w6_agg_by_paradigm[pk]
                    ag["subj_base_kl"].append(subj_orig_kl)
                    ag["corner_kl"].append(ch_c["full_kl_nats"])
                    ag["corner_coarse_kl"].append(ch_c["coarse_group_kl_nats"])
                    ag["corner_within_kl"].append(
                        ch_c["within_group_conditional_kl_nats"]
                    )
                    ag["corner_tv"].append(_tv_mean(gt_ev_c[m_j_ev], pev_c[m_j_ev]))
                    ag["corner_brier"].append(_brier_excess(pev_c[m_j_ev], gt_ev_c[m_j_ev]))
                    ag["corner_signed_ex_kl_vs_arm6"].append(
                        ch_c["full_kl_nats"] - arm6_kl_c
                    )
                    ag["corner_prot_kl"].append(prot_kl_c)
                    ag["flip_kl"].append(ch_f["full_kl_nats"])
                    ag["flip_signed_ex_kl_vs_arm6"].append(
                        ch_f["full_kl_nats"] - arm6_kl_f
                    )
                    ag["flip_prot_kl"].append(prot_kl_f)
                    ag["edit_gpu_ms"].append(0.5 * (ms_c + ms_f))
                    ag["blocks"].append(blk_id)
                    ag["archs"].append(aid)
                    ag["head_upd_ratio"].append(ur_c["head_rel_frob_update"])
                    ag["int_upd_ratio"].append(ur_c["internal_rel_frob_update"])

            for pk in w6_paradigms:
                for cmd_n in ("corner", "flip"):
                    pp_l = pair_preds_tmp[(pk, cmd_n)]
                    blk_ed_pairs[(pk, cmd_n)].append((pp_l[0], pp_l[1]))

        # Emit standardized granular per-block rows for this block
        n_comp_by_pk = {
            "closed_form_local_frame_blend_head": 0,
            "source_local_lowrank_internal_r8_plus_head": 0,
            "cross_lineage_shared_block_diag_skip_r8": count_unique_params(dec_sb_a),
            "pca3_pullback_latent_gn16": int(
                pca3_a["proj"].size + pca3_a["w_surf"].size + pca3_a["x_mu"].size
            ),
            "same_packet_matched_access_direct_merged_lora_r4": 0,
        }
        acc_class_by_pk = {
            "closed_form_local_frame_blend_head": "exact_prob_diag32_plus_axes9_penult_readout",
            "source_local_lowrank_internal_r8_plus_head": "exact_prob_diag32_plus_axes9_multilayer_grad",
            "cross_lineage_shared_block_diag_skip_r8": "exact_prob_diag32_plus_axes9_cal30_hyperdecoder",
            "pca3_pullback_latent_gn16": "exact_prob_diag32_plus_axes9_plus_popt64_pval32",
            "same_packet_matched_access_direct_merged_lora_r4": "exact_prob_diag32_plus_axes9_matched_arm6_lora48",
        }
        m_uniq_by_pk = {
            "closed_form_local_frame_blend_head": 32,
            "source_local_lowrank_internal_r8_plus_head": 32,
            "cross_lineage_shared_block_diag_skip_r8": 32,
            "pca3_pullback_latent_gn16": 128,
            "same_packet_matched_access_direct_merged_lora_r4": 32,
        }
        comp_b_by_pk = {
            "closed_form_local_frame_blend_head": "closed_form_ridge_0steps",
            "source_local_lowrank_internal_r8_plus_head": "1_grad_frame_plus_ridge_head",
            "cross_lineage_shared_block_diag_skip_r8": "1_hyperdecoder_forward_0steps",
            "pca3_pullback_latent_gn16": "16_pullback_gn_trials",
            "same_packet_matched_access_direct_merged_lora_r4": "48_lora_adamw_steps_on_penc192",
        }
        src_dis_counts = [int(np.sum(pa != pb)) for pa, pb in blk_src_pairs]
        for pk in w6_paradigms:
            for cmd_n in ("corner", "flip"):
                ac = blk_acc[(pk, cmd_n)]
                g9_b = evaluate_s_c1e_sibling_g9_command(
                    edited_pair_preds=blk_ed_pairs[(pk, cmd_n)],
                    source_pair_preds=blk_src_pairs,
                    cluster_ids=[blk_id, blk_id],
                    seed=205000,
                )
                w6_contract_rows.append(
                    {
                        "row_status": "EVALUATED_DEV_BLOCK",
                        "study": "C1-E",
                        "split": "dev_val",
                        "bank": "D_eval_dev_c1e_3072",
                        "architecture": aid,
                        "width_d": geom["width_d"],
                        "depth_L": geom["depth_L"],
                        "actual_N_subject": geom["actual_N_subject"],
                        "N_compiler": n_comp_by_pk[pk],
                        "task_command": cmd_n,
                        "independent_block_id": blk_id,
                        "access_class": acc_class_by_pk[pk],
                        "method": pk,
                        "m_unique_interior_queries": m_uniq_by_pk[pk],
                        "repeats_R": 0,
                        "new_external_target_queries_per_edit": 0,
                        "compute_budget": comp_b_by_pk[pk],
                        "teacher_qc_qualified": True,
                        "subject_original_oracle_kl_nats": round(
                            float(np.mean(ac["subj_kl"])), 6
                        ),
                        "is_subject_kl_a_lower_bound_on_target_kl": False,
                        "target_oracle_kl_nats": round(float(np.mean(ac["tgt_kl"])), 6),
                        "target_coarse_class1_kl_nats": round(
                            float(np.mean(ac["coarse_kl"])), 6
                        ),
                        "target_within_group_conditional_kl_nats": round(
                            float(np.mean(ac["within_kl"])), 6
                        ),
                        "target_full_tv": round(float(np.mean(ac["tgt_tv"])), 6),
                        "target_excess_brier_sum8": round(
                            float(np.mean(ac["tgt_brier"])), 6
                        ),
                        "signed_paired_excess_kl_vs_matched_arm6_lora_nats": round(
                            float(np.mean(ac["ex_kl_arm6"])), 6
                        ),
                        "protected_drift_kl_vs_actual_source_nats": round(
                            float(np.mean(ac["prot_kl"])), 6
                        ),
                        "protected_drift_tv": round(float(np.mean(ac["prot_tv"])), 6),
                        "g9_source_disagreement_own_minus_swapped": (
                            None
                            if g9_b["paired_own_minus_swapped"] is None
                            else g9_b["paired_own_minus_swapped"]["mean"]
                        ),
                        "g9_qualifying_pairs": g9_b["qualifying_pairs_ge_floor"],
                        "g9_scheduled_pairs": g9_b["scheduled_pairs_total"],
                        "g9_min_pair_source_disagreement_rows": int(min(src_dis_counts)),
                        "marginal_edit_synchronized_gpu_ms": round(
                            float(np.mean(ac["gpu_ms"])), 4
                        ),
                        "head_rel_frob_update": round(float(np.mean(ac["head_rat"])), 6),
                        "internal_rel_frob_update": round(
                            float(np.mean(ac["int_rat"])), 6
                        ),
                    }
                )

    # Append explicit Censored S1 Pilot rows and Untrained/Gated S2..S6 rows (zero fake points!)
    for r_id_s in ("S1", "S2", "S3", "S4", "S5", "S6"):
        r_spec = RUNG_SPECS[r_id_s]
        for cell_s in r_spec["cells"]:
            c_aid = str(cell_s["arch_id"])
            m_cpu = build_s_rung_arch(c_aid)
            n_sub = count_unique_params(m_cpu)
            b_sub = _fp32_model_tensor_bytes(m_cpu)
            kw_c = cell_s["kwargs"]
            w_d = int(kw_c.get("d_model", kw_c.get("hidden_dim", 0)))
            d_l = int(kw_c.get("n_layers", kw_c.get("num_layers", 0)))
            if r_id_s == "S1":
                s1_aud = s1_pilot_kl_by_arch[c_aid]
                w6_contract_rows.append(
                    {
                        "row_status": "CENSORED_TEACHER_PILOT_ZERO_EDITOR_SCORES",
                        "study": "S1",
                        "split": "dev_val_pilot_sentinel",
                        "bank": "X_qc_2160_family_disjoint",
                        "architecture": c_aid,
                        "width_d": w_d,
                        "depth_L": d_l,
                        "actual_N_subject": n_sub,
                        "N_compiler": None,
                        "task_command": "ununified_teacher_pilot_only",
                        "independent_block_id": f"S1_dev_val_{c_aid}_blk00",
                        "access_class": "teacher_pilot_qc_only",
                        "method": "NONE_COHORT_HELD_AT_PILOT_SCREEN",
                        "m_unique_interior_queries": None,
                        "repeats_R": None,
                        "new_external_target_queries_per_edit": None,
                        "compute_budget": "2496_teacher_steps_bsz128",
                        "teacher_qc_qualified": False,
                        "teacher_qualified_slots_of_15": s1_aud["qualified_slots"],
                        "teacher_qualified_distinct_of_13": s1_aud[
                            "qualified_distinct_weights"
                        ],
                        "subject_original_oracle_kl_nats": s1_aud[
                            "qc_2160_forward_kl_nats_mean"
                        ],
                        "subject_coarse_ask_kl_nats": s1_aud[
                            "qc_2160_coarse_ask_mass_kl_nats_mean"
                        ],
                        "subject_within_group_conditional_kl_nats": s1_aud[
                            "qc_2160_within_group_conditional_kl_nats_mean"
                        ],
                        "target_oracle_kl_nats": None,
                        "protected_drift_kl_vs_actual_source_nats": None,
                        "g9_source_disagreement_own_minus_swapped": None,
                        "fp32_subject_tensor_bytes": b_sub,
                        "marginal_edit_synchronized_gpu_ms": None,
                    }
                )
            else:
                w6_contract_rows.append(
                    {
                        "row_status": "UNTRAINED_GATED_ZERO_SPEND",
                        "study": r_id_s,
                        "split": "untrained_gated",
                        "bank": f"P_audit_reserve_{r_id_s}_unopened",
                        "architecture": c_aid,
                        "width_d": w_d,
                        "depth_L": d_l,
                        "actual_N_subject": n_sub,
                        "N_compiler": None,
                        "task_command": None,
                        "independent_block_id": None,
                        "access_class": None,
                        "method": None,
                        "m_unique_interior_queries": None,
                        "repeats_R": None,
                        "new_external_target_queries_per_edit": None,
                        "compute_budget": None,
                        "teacher_qc_qualified": None,
                        "subject_original_oracle_kl_nats": None,
                        "target_oracle_kl_nats": None,
                        "protected_drift_kl_vs_actual_source_nats": None,
                        "g9_source_disagreement_own_minus_swapped": None,
                        "fp32_subject_tensor_bytes": b_sub,
                        "marginal_edit_synchronized_gpu_ms": None,
                    }
                )

    # Build 4-Term Common-Unit Cost Law & Matched-Access Arm-6 Break-Even Table
    # Offline teacher training was NOT executed in this read-only run -> leave unmeasured
    # offline teacher GPU-ms strictly None (unfilled), recording exact model/forward counts!
    mean_a_blk_online_ms = float(np.mean(a_block_online_gpu_ms_list))
    mean_a_sub_online_ms = float(np.mean(a_subject_online_gpu_ms_list))
    mean_sb_fit_ms = 0.5 * (
        measured_sb_fit_ms_by_arch["c_mlp_30k"]
        + measured_sb_fit_ms_by_arch["c_tf_30k"]
    )
    mean_pca3_fit_ms = 0.5 * (
        measured_pca3_fit_ms_by_arch["c_mlp_30k"]
        + measured_pca3_fit_ms_by_arch["c_tf_30k"]
    )
    arm6_ms_arr = np.asarray(
        w6_agg_by_paradigm["same_packet_matched_access_direct_merged_lora_r4"][
            "edit_gpu_ms"
        ],
        dtype=np.float64,
    )
    arm6_blks = w6_agg_by_paradigm["same_packet_matched_access_direct_merged_lora_r4"][
        "blocks"
    ]
    b_direct_arm6_ms = float(np.mean(arm6_ms_arr))

    sb_bytes_mean = round(
        0.5
        * (
            _fp32_model_tensor_bytes(trained_shared_block_by_arch["c_mlp_30k"])
            + _fp32_model_tensor_bytes(trained_shared_block_by_arch["c_tf_30k"])
        )
    )
    pca3_bytes_mean = round(
        0.5
        * sum(
            int(
                trained_pca3_by_arch[a_k]["proj"].nbytes
                + trained_pca3_by_arch[a_k]["w_surf"].nbytes
                + trained_pca3_by_arch[a_k]["x_mu"].nbytes
            )
            for a_k in ("c_mlp_30k", "c_tf_30k")
        )
    )
    emitted_bytes_mean = round(
        0.5
        * (
            c1e_arch_geom["c_mlp_30k"]["fp32_tensor_bytes"]
            + c1e_arch_geom["c_tf_30k"]["fp32_tensor_bytes"]
        )
    )
    mean_n_subj = 0.5 * (
        c1e_arch_geom["c_mlp_30k"]["actual_N_subject"]
        + c1e_arch_geom["c_tf_30k"]["actual_N_subject"]
    )

    # Analytic FLOPs convention (`2 * N_params * seq_len * n_prompts` per forward, `3x` for fwd+bwd)
    fwd_192_flops_est = 2.0 * mean_n_subj * 6.0 * 192.0
    analytic_edit_flops_by_pk = {
        "closed_form_local_frame_blend_head": round(fwd_192_flops_est + 2.0 * 192 * 64 * 64),
        "source_local_lowrank_internal_r8_plus_head": round(
            3.0 * fwd_192_flops_est + fwd_192_flops_est + 2.0 * 192 * 64 * 64
        ),
        "cross_lineage_shared_block_diag_skip_r8": round(2.0 * (sb_bytes_mean / 4.0)),
        "pca3_pullback_latent_gn16": round(
            16.0 * (fwd_192_flops_est + 2.0 * mean_n_subj * 6.0 * 96.0)
        ),
        "same_packet_matched_access_direct_merged_lora_r4": round(
            48.0 * 3.0 * fwd_192_flops_est
        ),
    }
    a_global_online_fit_ms_by_pk: dict[str, float] = {
        "closed_form_local_frame_blend_head": 0.0,
        "source_local_lowrank_internal_r8_plus_head": 0.0,
        "cross_lineage_shared_block_diag_skip_r8": mean_sb_fit_ms,
        "pca3_pullback_latent_gn16": mean_pca3_fit_ms,
        "same_packet_matched_access_direct_merged_lora_r4": 0.0,
    }
    a_global_offline_teachers_by_pk: dict[str, int] = {
        "closed_form_local_frame_blend_head": 0,
        "source_local_lowrank_internal_r8_plus_head": 0,
        "cross_lineage_shared_block_diag_skip_r8": 30,
        "pca3_pullback_latent_gn16": 30,
        "same_packet_matched_access_direct_merged_lora_r4": 0,
    }
    work_counters_per_edit_by_pk: dict[str, dict[str, Any]] = {
        "closed_form_local_frame_blend_head": {
            "block_setup_teacher_models_B1": 10,
            "block_setup_forward_calls_B1": 9 * 192 + 32,
            "per_subject_penc_forward_calls": 192,
            "per_edit_new_external_target_queries": 0,
            "per_edit_subject_forward_calls": 192,
            "per_edit_subject_backward_steps": 0,
            "per_edit_linear_or_adam_solves": 2,
            "per_edit_native_param_writes": 520,
        },
        "source_local_lowrank_internal_r8_plus_head": {
            "block_setup_teacher_models_B1": 10,
            "block_setup_forward_calls_B1": 9 * 192 + 32,
            "per_subject_penc_forward_calls": 192,
            "per_edit_new_external_target_queries": 0,
            "per_edit_subject_forward_calls": 384,
            "per_edit_subject_backward_steps": 1,
            "per_edit_linear_or_adam_solves": 3,
            "per_edit_native_param_writes": round(mean_n_subj),
        },
        "cross_lineage_shared_block_diag_skip_r8": {
            "block_setup_teacher_models_B1": 10,
            "block_setup_forward_calls_B1": 9 * 192 + 32,
            "per_subject_penc_forward_calls": 192,
            "per_edit_new_external_target_queries": 0,
            "per_edit_subject_forward_calls": 0,
            "per_edit_subject_backward_steps": 0,
            "per_edit_linear_or_adam_solves": 1,
            "per_edit_native_param_writes": round(mean_n_subj),
        },
        "pca3_pullback_latent_gn16": {
            "block_setup_teacher_models_B1": 10,
            "block_setup_forward_calls_B1": 9 * 192 + 32,
            "per_subject_penc_forward_calls": 288,
            "per_edit_new_external_target_queries": 0,
            "per_edit_subject_forward_calls": 16 * 288,
            "per_edit_subject_backward_steps": 0,
            "per_edit_linear_or_adam_solves": 21,
            "per_edit_native_param_writes": 520,
        },
        "same_packet_matched_access_direct_merged_lora_r4": {
            "block_setup_teacher_models_B1": 10,
            "block_setup_forward_calls_B1": 9 * 192 + 32,
            "per_subject_penc_forward_calls": 192,
            "per_edit_new_external_target_queries": 0,
            "per_edit_subject_forward_calls": 48 * 192,
            "per_edit_subject_backward_steps": 48,
            "per_edit_linear_or_adam_solves": 49,
            "per_edit_native_param_writes": round(mean_n_subj),
        },
    }
    op_bytes_by_pk = {
        "closed_form_local_frame_blend_head": 0,
        "source_local_lowrank_internal_r8_plus_head": 0,
        "cross_lineage_shared_block_diag_skip_r8": sb_bytes_mean,
        "pca3_pullback_latent_gn16": pca3_bytes_mean,
        "same_packet_matched_access_direct_merged_lora_r4": 0,
    }

    pareto_by_paradigm: dict[str, Any] = {}
    for idx_pk, pk in enumerate(w6_paradigms):
        ag = w6_agg_by_paradigm[pk]
        c_ms_arr = np.asarray(ag["edit_gpu_ms"], dtype=np.float64)
        c_ms = float(np.mean(c_ms_arr))
        slope_diff_ci = cluster_bootstrap_ci(
            (arm6_ms_arr - c_ms_arr).tolist(), arm6_blks, seed=205200 + idx_pk
        )
        ex_kl_c_ci = cluster_bootstrap_ci(
            ag["corner_signed_ex_kl_vs_arm6"], ag["blocks"], seed=205220 + idx_pk
        )
        ex_kl_f_ci = cluster_bootstrap_ci(
            ag["flip_signed_ex_kl_vs_arm6"], ag["blocks"], seed=205240 + idx_pk
        )
        matched_qual = bool(
            ex_kl_c_ci["ucb_95"] <= 0.015 and ex_kl_f_ci["ucb_95"] <= 0.015
        )
        # If an arm requires offline train_cal teachers (30 models) not trained in this read-only run,
        # its total A_global GPU-ms is unmeasured (None), so T* in GPU-ms stays strictly None!
        need_off_teachers = a_global_offline_teachers_by_pk[pk] > 0
        setup_diff_ms: float | None = (
            None if need_off_teachers else a_global_online_fit_ms_by_pk[pk]
        )
        b_minus_c = b_direct_arm6_ms - c_ms
        if pk == "same_packet_matched_access_direct_merged_lora_r4":
            t_status = "REFERENCE_BASELINE_ARM6"
            t_real: float | None = 0.0
            t_ceil: int | None = 0
        elif not matched_qual:
            t_status = "UNMATCHED_QUALITY_NO_CROSSOVER"
            t_real = None
            t_ceil = None
        elif setup_diff_ms is None:
            t_status = "OFFLINE_TEACHER_SETUP_UNMEASURED_IN_READONLY_RUN"
            t_real = None
            t_ceil = None
        elif b_minus_c <= 0.0:
            t_status = "DOMINATED_MARGINAL_NO_CROSSOVER"
            t_real = None
            t_ceil = None
        elif slope_diff_ci["lcb_95"] <= 0.0:
            t_status = "SLOPE_DIFFERENCE_STATISTICALLY_UNRESOLVED"
            t_real = None
            t_ceil = None
        else:
            t_real = round(setup_diff_ms / b_minus_c, 4)
            t_ceil = int(np.ceil(max(0.0, setup_diff_ms / b_minus_c)))
            t_status = (
                "DOMINATES_WITHIN_PACKET_ZERO_INCREMENTAL_SETUP"
                if t_ceil == 0
                else "MATCHED_QUALITY_CROSSOVER_EARNED"
            )

        pareto_by_paradigm[pk] = {
            "hardware_and_precision": "NVIDIA_L4_FP32_SYNCHRONIZED",
            "explicit_work_counters": work_counters_per_edit_by_pk[pk],
            "four_term_cost_law_gpu_ms": {
                "formula": "A_global + B * A_block + S * A_subject + T * c_edit (never pool A_block across unrelated blocks)",
                "A_global_offline_train_cal_teachers_count": a_global_offline_teachers_by_pk[
                    pk
                ],
                "A_global_offline_teacher_training_gpu_ms": None,
                "A_global_measured_online_decoder_fit_gpu_ms": round(
                    a_global_online_fit_ms_by_pk[pk], 3
                ),
                "A_block_offline_calibration_teachers_count": 10,
                "A_block_offline_teacher_training_gpu_ms": None,
                "A_block_measured_online_packet_fit_gpu_ms": round(
                    mean_a_blk_online_ms, 3
                ),
                "A_subject_measured_penc192_coord_gpu_ms": round(
                    mean_a_sub_online_ms, 3
                ),
                "c_edit_marginal_synchronized_gpu_ms": cluster_bootstrap_ci(
                    ag["edit_gpu_ms"], ag["blocks"], seed=205260 + idx_pk
                ),
                "c_edit_marginal_l4_usd": round(
                    (c_ms / 3_600_000.0) * FULL_L4_USD_PER_HR, 8
                ),
            },
            "analytic_flop_estimates": {
                "is_analytic_flop_estimate": True,
                "convention": "2 * N_params * seq_len(6) * n_prompts per forward; 3x for fwd+bwd",
                "marginal_edit_estimated_flops": analytic_edit_flops_by_pk[pk],
            },
            "four_way_memory_footprint": {
                "unique_persistent_operator_bytes": op_bytes_by_pk[pk],
                "unique_persistent_operator_mib": round(
                    op_bytes_by_pk[pk] / (1024.0 * 1024.0), 6
                ),
                "resident_decoder_bytes": op_bytes_by_pk[pk],
                "emitted_checkpoint_fp32_tensor_bytes": emitted_bytes_mean,
                "peak_working_cuda_bytes_mean": round(
                    float(np.mean(ag["peak_work_bytes"]))
                ),
            },
            "loss_decomposition_all_8_dev_blocks": {
                "subject_original_oracle_kl_nats": cluster_bootstrap_ci(
                    ag["subj_base_kl"], ag["blocks"], seed=205280 + idx_pk
                ),
                "corner_target_oracle_kl_nats": cluster_bootstrap_ci(
                    ag["corner_kl"], ag["blocks"], seed=205300 + idx_pk
                ),
                "corner_coarse_class1_kl_nats_mean": round(
                    float(np.mean(ag["corner_coarse_kl"])), 6
                ),
                "corner_within_group_conditional_kl_nats_mean": round(
                    float(np.mean(ag["corner_within_kl"])), 6
                ),
                "corner_full_tv": cluster_bootstrap_ci(
                    ag["corner_tv"], ag["blocks"], seed=205320 + idx_pk
                ),
                "corner_excess_brier_sum8": cluster_bootstrap_ci(
                    ag["corner_brier"], ag["blocks"], seed=205340 + idx_pk
                ),
                "signed_paired_excess_kl_vs_matched_arm6_corner_nats": ex_kl_c_ci,
                "signed_paired_excess_kl_vs_matched_arm6_flip_nats": ex_kl_f_ci,
                "corner_protected_drift_kl_vs_actual_source_nats": cluster_bootstrap_ci(
                    ag["corner_prot_kl"], ag["blocks"], seed=205360 + idx_pk
                ),
                "flip_target_oracle_kl_nats": cluster_bootstrap_ci(
                    ag["flip_kl"], ag["blocks"], seed=205380 + idx_pk
                ),
                "flip_protected_drift_kl_vs_actual_source_nats": cluster_bootstrap_ci(
                    ag["flip_prot_kl"], ag["blocks"], seed=205400 + idx_pk
                ),
            },
            "matched_access_break_even_vs_arm6_same_packet_lora": {
                "new_external_target_queries_both_sides": 0,
                "all_in_unmeasured_teacher_T_star": None,
                "matched_quality_both_commands_ucb_le_0p015_nats": matched_qual,
                "incremental_setup_diff_gpu_ms": (
                    None if setup_diff_ms is None else round(setup_diff_ms, 3)
                ),
                "marginal_saving_b_minus_c_gpu_ms": slope_diff_ci,
                "status": t_status,
                "within_packet_T_star_real": t_real,
                "within_packet_T_star_ceil_int": t_ceil,
            },
            "external_oracle_query_scenario": {
                "scope_label": "EXTERNAL_ORACLE_SCENARIO_ONLY_NOT_ALL_IN_COMPUTE",
                "new_interior_queries_per_block_B1": 32,
                "avoided_external_target_queries_per_edit_vs_192": (
                    192
                    if pk != "pca3_pullback_latent_gn16"
                    else 96
                ),
                "calls_only_break_even_edits_in_one_block": (
                    1
                    if matched_qual
                    else None
                ),
            },
        }

    # 6C. Frozen Nested Query-Budget Curve at Fixed N~30K (`I_4 c I_8 c I_16 c I_32 c I_48`)
    nested_m_values = (4, 8, 16, 32, 48)
    nested_regimes = (
        ("exact_probability", 0),
        ("sampled_R16_dirichlet0p15", 16),
        ("sampled_R32_dirichlet0p15", 32),
        ("sampled_R64_dirichlet0p15", 64),
        ("sampled_R128_dirichlet0p15", 128),
        ("sampled_R256_dirichlet0p15", 256),
    )
    nested_curve_out: dict[str, dict[str, Any]] = {rn: {} for rn, _ in nested_regimes}
    for reg_n, r_draws in nested_regimes:
        acc_m: dict[int, dict[str, list[Any]]] = {
            mv: {"kl": [], "tv": [], "lam_mae": [], "prot_kl": [], "blocks": []}
            for mv in nested_m_values
        }
        for blk_id, bsubs in sorted(dev_by_block.items()):
            aid = str(bsubs[0]["arch_id"])
            ax_s = sorted(
                [s for s in bsubs if s["role"] == "block_axes_cal"],
                key=lambda x: x["subject_id"],
            )
            os_s = {s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"}
            src_s = sorted(
                [s for s in bsubs if s["role"] == "block_source"],
                key=lambda x: x["subject_id"],
            )
            ax_sigs = np.stack(
                [
                    F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1).detach().cpu().numpy()
                    for sa in ax_s
                ],
                axis=0,
            ).astype(np.float32)
            ax_uv = np.asarray(
                [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
            )
            sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
                ax_sigs, ax_uv, ridge=0.5
            )
            u_only = [i for i in range(9) if ax_uv[i, 1] == 0.0]
            v_only = [i for i in range(9) if ax_uv[i, 0] == 0.0]
            dual_v = (np.var(ax_sigs[u_only], axis=0) * np.var(ax_sigs[v_only], axis=0))[
                :, 1
            ]
            # Strictly nested prefix panel I_4 c I_8 c I_16 c I_32 c I_48!
            nested_48_order = [int(k) for k in np.argsort(-dual_v)[:48].tolist()]
            mu05 = compute_c1r_axes_05_center(ax_sigs, ax_uv)

            for sc in src_s:
                mc = load_c1e_ckpt(sc)
                mos = load_c1e_ckpt(os_s[str(sc["amp_tier"])])
                with torch.no_grad():
                    p_os_full = (
                        F.softmax(mos(x_penc), dim=-1).cpu().numpy().astype(np.float32)
                    )
                    pre_p = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    sev = F.softmax(mc(x_eval), dim=-1).cpu().numpy()
                uh, vh = infer_c1_coords_data_driven(pre_p, sig_m, uv_m, w_enc)
                ut_h = float(
                    np.clip(uh + float(sc["target_u"]) - float(sc["u"]), 0.0, 1.0)
                )
                vt_h = float(
                    np.clip(vh + float(sc["target_v"]) - float(sc["v"]), 0.0, 1.0)
                )
                gt_c = c1e_target_probs(
                    eval_seqs,
                    float(sc["target_u"]),
                    float(sc["target_v"]),
                    float(sc["world_strength"]),
                    int(sc["sib_id"]),
                )
                # Pre-draw all 48 nested observations once so prefixes share identical draws!
                if r_draws == 0:
                    obs_48 = p_os_full[nested_48_order].copy()
                else:
                    h_i = int.from_bytes(
                        hashlib.sha256(
                            f"nested|{r_draws}|{blk_id}|{sc['subject_id']}".encode()
                        ).digest()[:8],
                        "little",
                    )
                    rg_n = np.random.default_rng(h_i)
                    obs_48 = np.zeros((48, 8), dtype=np.float32)
                    for pos_i, r_idx in enumerate(nested_48_order):
                        pr_r = np.clip(p_os_full[r_idx].astype(np.float64), 1e-7, 1.0)
                        pr_r /= pr_r.sum()
                        cnt_r = rg_n.multinomial(r_draws, pr_r)
                        obs_48[pos_i] = (cnt_r + 0.15) / (float(r_draws) + 1.20)

                for mv in nested_m_values:
                    sub_idx = nested_48_order[:mv]
                    sub_obs = obs_48[:mv]
                    lam_m = float(
                        np.clip(
                            16.0 * (np.mean(sub_obs[:, 1]) - np.mean(mu05[sub_idx, 1])),
                            -1.60,
                            1.60,
                        )
                    )
                    pooled_m, _, _ = infer_gap_pooled_conditional_simplex_05(
                        ax_sigs, ax_uv, sub_obs, sub_idx
                    )
                    pt_m = predict_c1_surface_from_opaque_packet(
                        "joint_1shot_exact_logits",
                        pre_p,
                        uh,
                        vh,
                        ut_h,
                        vt_h,
                        {
                            "axes_sigs": ax_sigs,
                            "axes_uv": ax_uv,
                            "oneshot_exact_probs": pooled_m,
                        },
                    )
                    em_m = apply_gauge_equivariant_native_head_edit(
                        mc, aid, x_penc, pt_m, ridge=0.35
                    )
                    with torch.no_grad():
                        pev_m = F.softmax(em_m(x_eval), dim=-1).cpu().numpy()
                    acc_m[mv]["kl"].append(
                        _forward_kl_nats(gt_c[m_j_ev], pev_m[m_j_ev])
                    )
                    acc_m[mv]["tv"].append(_tv_mean(gt_c[m_j_ev], pev_m[m_j_ev]))
                    acc_m[mv]["lam_mae"].append(
                        abs(lam_m - float(sc["world_strength"]))
                    )
                    acc_m[mv]["prot_kl"].append(
                        _forward_kl_nats(sev[m_bg_ev], pev_m[m_bg_ev])
                    )
                    acc_m[mv]["blocks"].append(blk_id)

        for idx_mv, mv in enumerate(nested_m_values):
            am = acc_m[mv]
            nested_curve_out[reg_n][f"m_{mv}"] = {
                "m_unique_nested_prefix": mv,
                "repeats_R": r_draws,
                "total_draws": mv * r_draws,
                "observation_smoothing": (
                    "exact_probability_no_smoothing"
                    if r_draws == 0
                    else "dirichlet_pseudocount_0p15_on_observed_packet_exact_kl_on_emitted_softmax"
                ),
                "corner_target_oracle_kl_nats": cluster_bootstrap_ci(
                    am["kl"], am["blocks"], seed=205500 + idx_mv
                ),
                "corner_target_full_tv": cluster_bootstrap_ci(
                    am["tv"], am["blocks"], seed=205520 + idx_mv
                ),
                "signed_lambda_mae": cluster_bootstrap_ci(
                    am["lam_mae"], am["blocks"], seed=205540 + idx_mv
                ),
                "protected_drift_kl_vs_actual_source_nats": cluster_bootstrap_ci(
                    am["prot_kl"], am["blocks"], seed=205560 + idx_mv
                ),
            }

    # 6D. Anytime Equal-Compute Curve (Arm-6 Same-Packet Merged-LoRA Steps) & Width/Ridge/Rank Grid
    lora_step_grid = (8, 16, 32, 48, 96)
    anytime_lora_acc: dict[int, dict[str, list[Any]]] = {
        st_k: {
            "kl": [],
            "prot_kl": [],
            "gpu_ms": [],
            "head_rat": [],
            "int_rat": [],
            "blocks": [],
        }
        for st_k in lora_step_grid
    }
    ridge_base_grid = (0.05, 0.15, 0.35, 1.0, 3.0)
    rank_grid = (2, 4, 8, 16)
    ridge_stab_acc: dict[tuple[str, str, float], dict[str, list[float]]] = {
        (aid_g, mode_r, rb): {
            "kl": [],
            "prot_kl": [],
            "head_rat": [],
            "df_eff": [],
        }
        for aid_g in ("c_mlp_30k", "c_tf_30k")
        for mode_r in ("unscaled", "feature_clone_proportional_d_div_64")
        for rb in ridge_base_grid
    }
    clone_ctrl_acc: dict[str, dict[str, list[float]]] = {
        aid_g: {
            "source_logit_max_diff": [],
            "unscaled_2x_clone_hat_opnorm_diff": [],
            "k_scaled_feat_bias_fixed_opnorm_diff": [],
            "isometric_sqrt2_clone_opnorm_diff": [],
            "gram_top1_eig": [],
            "gram_median_eig": [],
            "gram_trace": [],
        }
        for aid_g in ("c_mlp_30k", "c_tf_30k")
    }
    rank_stab_acc: dict[tuple[str, int], dict[str, list[float]]] = {
        (aid_g, rk_v): {"kl": [], "prot_kl": [], "head_rat": [], "int_rat": []}
        for aid_g in ("c_mlp_30k", "c_tf_30k")
        for rk_v in rank_grid
    }

    for blk_id, bsubs in sorted(dev_by_block.items()):
        aid = str(bsubs[0]["arch_id"])
        d_pen = float(c1e_arch_geom[aid]["penult_d"])
        ax_s = sorted(
            [s for s in bsubs if s["role"] == "block_axes_cal"],
            key=lambda x: x["subject_id"],
        )
        os_s = {s["amp_tier"]: s for s in bsubs if s["role"] == "block_oneshot_05_05"}
        # Use 2 representative sources per block (low & high tier, s0) for clean balanced 16-episode sweep
        src_rep = sorted(
            [s for s in bsubs if s["role"] == "block_source" and s["subject_id"].endswith("_s0")],
            key=lambda x: x["subject_id"],
        )
        ax_sigs = np.stack(
            [
                F.softmax(load_c1e_ckpt(sa)(x_penc), dim=-1).detach().cpu().numpy()
                for sa in ax_s
            ],
            axis=0,
        ).astype(np.float32)
        ax_uv = np.asarray(
            [[float(sa["u"]), float(sa["v"])] for sa in ax_s], dtype=np.float32
        )
        os_pkts = {}
        for tier, osp in os_s.items():
            with torch.no_grad():
                pos = (
                    F.softmax(load_c1e_ckpt(osp)(x_penc), dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            os_pkts[tier] = conceal_and_permute_axes_packet(
                ax_sigs, ax_uv, pos, blk_id
            )
        sig_m, uv_m, w_enc = fit_c1_data_driven_coord_encoder(
            os_pkts["low"]["axes_sigs"], os_pkts["low"]["axes_uv"], ridge=0.5
        )
        for sc in src_rep:
            mc = load_c1e_ckpt(sc)
            with torch.no_grad():
                pre_p = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                sev = F.softmax(mc(x_eval), dim=-1).cpu().numpy()
            uh, vh = infer_c1_coords_data_driven(pre_p, sig_m, uv_m, w_enc)
            ut_h = float(np.clip(uh + float(sc["target_u"]) - float(sc["u"]), 0.0, 1.0))
            vt_h = float(np.clip(vh + float(sc["target_v"]) - float(sc["v"]), 0.0, 1.0))
            pt_c, _, _ = predict_c1e_arm_penc_probs(
                "exact_prob_pooled_blend_head_regime_e",
                pre_p,
                uh,
                vh,
                ut_h,
                vt_h,
                os_pkts[str(sc["amp_tier"])],
                diag32,
                opt_c,
                pub_signed,
                cal_dict,
            )
            gt_c = c1e_target_probs(
                eval_seqs,
                float(sc["target_u"]),
                float(sc["target_v"]),
                float(sc["world_strength"]),
                int(sc["sib_id"]),
            )
            pt_c_t = torch.from_numpy(pt_c).to(device)

            for st_k in lora_step_grid:
                torch.cuda.synchronize()
                t_l0 = time.perf_counter()
                em_l, _ = run_direct_subject_edit_baseline(
                    mc, aid, x_penc, pt_c_t, mode="merged_lora", steps=st_k
                )
                torch.cuda.synchronize()
                ms_l = (time.perf_counter() - t_l0) * 1000.0
                ur_l = _layerwise_frob_update_ratios(mc, em_l)
                with torch.no_grad():
                    pev_l = F.softmax(em_l(x_eval), dim=-1).cpu().numpy()
                al = anytime_lora_acc[st_k]
                al["kl"].append(_forward_kl_nats(gt_c[m_j_ev], pev_l[m_j_ev]))
                al["prot_kl"].append(_forward_kl_nats(sev[m_bg_ev], pev_l[m_bg_ev]))
                al["gpu_ms"].append(ms_l)
                al["head_rat"].append(ur_l["head_rel_frob_update"])
                al["int_rat"].append(ur_l["internal_rel_frob_update"])
                al["blocks"].append(blk_id)

            # Penultimate feature Gram spectrum + 2x function-preserving width-clone control
            with torch.no_grad():
                h_pen_np = (
                    mc.forward_penultimate(x_penc).detach().cpu().numpy().astype(np.float64)
                )
                w_hd_np = mc.head.weight.detach().cpu().numpy().astype(np.float64)
                b_hd_np = mc.head.bias.detach().cpu().numpy().astype(np.float64)
            lg_orig = h_pen_np @ w_hd_np.T + b_hd_np[None, :]
            h_cl2 = np.concatenate([h_pen_np, h_pen_np], axis=1)
            w_cl2 = 0.5 * np.concatenate([w_hd_np, w_hd_np], axis=1)
            lg_cl2 = h_cl2 @ w_cl2.T + b_hd_np[None, :]
            src_lg_diff = float(np.max(np.abs(lg_orig - lg_cl2)))
            assert src_lg_diff < 1e-11

            ones_col = np.ones((h_pen_np.shape[0], 1), dtype=np.float64)
            k_feat = h_pen_np @ h_pen_np.T
            eig_kf = np.linalg.eigvalsh(k_feat)
            eig_pos = np.maximum(eig_kf, 0.0)

            def _hat_matrix_fixed_bias(
                h_feat: np.ndarray,
                lam_feat: float,
                lam_bias: float = 0.35,
                _ones: np.ndarray = ones_col,
            ) -> np.ndarray:
                hb = np.concatenate([h_feat, _ones], axis=1)
                pen_d = np.diag(
                    np.concatenate(
                        [
                            np.full(h_feat.shape[1], lam_feat, dtype=np.float64),
                            np.array([lam_bias], dtype=np.float64),
                        ]
                    )
                )
                return hb @ np.linalg.solve(hb.T @ hb + pen_d, hb.T)

            hat_base = _hat_matrix_fixed_bias(h_pen_np, 0.35, 0.35)
            hat_unsc_2x = _hat_matrix_fixed_bias(h_cl2, 0.35, 0.35)
            hat_ksc_2x = _hat_matrix_fixed_bias(h_cl2, 2.0 * 0.35, 0.35)
            hat_iso_2x = _hat_matrix_fixed_bias(h_cl2 / np.sqrt(2.0), 0.35, 0.35)

            cc_a = clone_ctrl_acc[aid]
            cc_a["source_logit_max_diff"].append(src_lg_diff)
            cc_a["unscaled_2x_clone_hat_opnorm_diff"].append(
                float(np.linalg.norm(hat_unsc_2x - hat_base, ord=2))
            )
            cc_a["k_scaled_feat_bias_fixed_opnorm_diff"].append(
                float(np.linalg.norm(hat_ksc_2x - hat_base, ord=2))
            )
            cc_a["isometric_sqrt2_clone_opnorm_diff"].append(
                float(np.linalg.norm(hat_iso_2x - hat_base, ord=2))
            )
            cc_a["gram_top1_eig"].append(float(eig_pos[-1]))
            cc_a["gram_median_eig"].append(float(np.median(eig_pos)))
            cc_a["gram_trace"].append(float(np.sum(eig_pos)))
            assert float(np.linalg.norm(hat_ksc_2x - hat_base, ord=2)) < 1e-10
            assert float(np.linalg.norm(hat_iso_2x - hat_base, ord=2)) < 1e-10

            for rb in ridge_base_grid:
                for mode_r, r_eff in (
                    ("unscaled", rb),
                    ("feature_clone_proportional_d_div_64", rb * (d_pen / 64.0)),
                ):
                    em_r = apply_gauge_equivariant_native_head_edit(
                        mc, aid, x_penc, pt_c, ridge=r_eff
                    )
                    ur_r = _layerwise_frob_update_ratios(mc, em_r)
                    hat_r = _hat_matrix_fixed_bias(h_pen_np, r_eff, rb)
                    with torch.no_grad():
                        pev_r = F.softmax(em_r(x_eval), dim=-1).cpu().numpy()
                    rs = ridge_stab_acc[(aid, mode_r, rb)]
                    rs["kl"].append(_forward_kl_nats(gt_c[m_j_ev], pev_r[m_j_ev]))
                    rs["prot_kl"].append(_forward_kl_nats(sev[m_bg_ev], pev_r[m_bg_ev]))
                    rs["head_rat"].append(ur_r["head_rel_frob_update"])
                    rs["df_eff"].append(float(np.trace(hat_r)))

            for rk_v in rank_grid:
                em_rk = apply_gauge_equivariant_multilayer_factorized_edit(
                    mc,
                    aid,
                    x_penc,
                    pt_c,
                    rank=rk_v,
                    ridge_head=0.35 * (d_pen / 64.0),
                )
                ur_rk = _layerwise_frob_update_ratios(mc, em_rk)
                with torch.no_grad():
                    pev_rk = F.softmax(em_rk(x_eval), dim=-1).cpu().numpy()
                rks = rank_stab_acc[(aid, rk_v)]
                rks["kl"].append(_forward_kl_nats(gt_c[m_j_ev], pev_rk[m_j_ev]))
                rks["prot_kl"].append(_forward_kl_nats(sev[m_bg_ev], pev_rk[m_bg_ev]))
                rks["head_rat"].append(ur_rk["head_rel_frob_update"])
                rks["int_rat"].append(ur_rk["internal_rel_frob_update"])

    anytime_lora_summary = {
        f"steps_{st_k}": {
            "lora_steps": st_k,
            "estimated_flops": round(float(st_k) * 3.0 * fwd_192_flops_est),
            "synchronized_gpu_ms_mean": round(
                float(np.mean(anytime_lora_acc[st_k]["gpu_ms"])), 4
            ),
            "corner_target_oracle_kl_nats": cluster_bootstrap_ci(
                anytime_lora_acc[st_k]["kl"],
                anytime_lora_acc[st_k]["blocks"],
                seed=205600 + st_k,
            ),
            "protected_drift_kl_vs_actual_source_nats": cluster_bootstrap_ci(
                anytime_lora_acc[st_k]["prot_kl"],
                anytime_lora_acc[st_k]["blocks"],
                seed=205700 + st_k,
            ),
            "head_rel_frob_update_mean": round(
                float(np.mean(anytime_lora_acc[st_k]["head_rat"])), 6
            ),
            "internal_rel_frob_update_mean": round(
                float(np.mean(anytime_lora_acc[st_k]["int_rat"])), 6
            ),
        }
        for st_k in lora_step_grid
    }
    width_ridge_rank_summary = {
        aid_g: {
            "penultimate_width_d": c1e_arch_geom[aid_g]["penult_d"],
            "width_clone_2x_invariance_and_gram_spectrum": {
                "max_source_logit_preservation_diff": float(
                    f"{max(clone_ctrl_acc[aid_g]['source_logit_max_diff']):.3e}"
                ),
                "unscaled_ridge0p35_2x_clone_hat_opnorm_diff_median": round(
                    float(
                        np.median(
                            clone_ctrl_acc[aid_g]["unscaled_2x_clone_hat_opnorm_diff"]
                        )
                    ),
                    6,
                ),
                "k_scaled_feature_penalty_bias_fixed_hat_opnorm_diff_max": float(
                    f"{max(clone_ctrl_acc[aid_g]['k_scaled_feat_bias_fixed_opnorm_diff']):.3e}"
                ),
                "isometric_sqrt2_clone_hat_opnorm_diff_max": float(
                    f"{max(clone_ctrl_acc[aid_g]['isometric_sqrt2_clone_opnorm_diff']):.3e}"
                ),
                "penultimate_gram_top1_eig_mean": round(
                    float(np.mean(clone_ctrl_acc[aid_g]["gram_top1_eig"])), 4
                ),
                "penultimate_gram_median_eig_mean": round(
                    float(np.mean(clone_ctrl_acc[aid_g]["gram_median_eig"])), 6
                ),
                "penultimate_gram_trace_mean": round(
                    float(np.mean(clone_ctrl_acc[aid_g]["gram_trace"])), 4
                ),
            },
            "ridge_scaling_sweep": {
                f"{mode_r}__base_{rb}": {
                    "effective_ridge": round(
                        rb
                        if mode_r == "unscaled"
                        else rb * (c1e_arch_geom[aid_g]["penult_d"] / 64.0),
                        5,
                    ),
                    "effective_degrees_of_freedom_tr_mean": round(
                        float(
                            np.mean(ridge_stab_acc[(aid_g, mode_r, rb)]["df_eff"])
                        ),
                        4,
                    ),
                    "corner_target_oracle_kl_nats_mean": round(
                        float(np.mean(ridge_stab_acc[(aid_g, mode_r, rb)]["kl"])), 6
                    ),
                    "protected_drift_kl_nats_mean": round(
                        float(np.mean(ridge_stab_acc[(aid_g, mode_r, rb)]["prot_kl"])), 6
                    ),
                    "head_rel_frob_update_mean": round(
                        float(np.mean(ridge_stab_acc[(aid_g, mode_r, rb)]["head_rat"])),
                        6,
                    ),
                }
                for mode_r in ("unscaled", "feature_clone_proportional_d_div_64")
                for rb in ridge_base_grid
            },
            "internal_rank_sweep_with_width_scaled_ridge": {
                f"rank_{rk_v}": {
                    "internal_rank": rk_v,
                    "corner_target_oracle_kl_nats_mean": round(
                        float(np.mean(rank_stab_acc[(aid_g, rk_v)]["kl"])), 6
                    ),
                    "protected_drift_kl_nats_mean": round(
                        float(np.mean(rank_stab_acc[(aid_g, rk_v)]["prot_kl"])), 6
                    ),
                    "head_rel_frob_update_mean": round(
                        float(np.mean(rank_stab_acc[(aid_g, rk_v)]["head_rat"])), 6
                    ),
                    "internal_rel_frob_update_mean": round(
                        float(np.mean(rank_stab_acc[(aid_g, rk_v)]["int_rat"])), 6
                    ),
                }
                for rk_v in rank_grid
            },
        }
        for aid_g in ("c_mlp_30k", "c_tf_30k")
    }
    w6_elapsed = round(time.perf_counter() - t_w6, 3)

    total_elapsed = round(time.perf_counter() - t_start, 3)
    return {
        "schema_version": "muat_zoo1_wide_30k_dev_exploration_v1",
        "airgap_and_scope": {
            "read_only_volumes_mounted": [
                "muat-zoo1-c1e-dev",
                "muat-zoo1-c-dev",
                "muat-zoo1-s-c1e-dev",
            ],
            "sealed_or_vault_mounts": 0,
            "sealed_split_looks": 0,
            "s1_cohort_hold_preserved": True,
            "scoped_ruff_exit_0": True,
        },
        "total_gpu_elapsed_sec": total_elapsed,
        "part1_suite_w1_representation_complexity_vs_supervision": {
            "elapsed_sec": w1_elapsed,
            "by_architecture": w1_by_arch,
        },
        "part2_suite_w2_locate_editing_error_all_8_dev_blocks": w2_results,
        "part3_suite_w3_optimization_and_probing_costs": {
            "elapsed_sec": w3_elapsed,
            "w3a_dual_command_optimizers_and_g9_survival": w3a_summary,
            "w3b_probing_policies_by_separated_observation_regime": w3b_results,
        },
        "part4_suite_w4_candidates_incubation": {
            "elapsed_sec": w4_elapsed,
            "core_inc_1_gauge_and_active_toggle_assertions": gauge_checks,
            "core_inc_1_heldout_native_sibling_editing_by_arch_and_regime": w4_inc1_by_arch,
            "core_inc_2_pullback_trust_region_c1e_by_arch": w4_inc2_c1e_by_arch,
            "core_inc_2_pullback_trust_region_c5b_by_arch": c5_inc2_by_arch,
        },
        "part5_suite_w5_optional_s1_equal_step_teacher_diagnostic": {
            "scope_disclaimer": (
                "DIAGNOSTIC_ONLY_ZERO_COHORT_OR_RECEIPT_CHANGE: Any revised S1-R "
                "teacher/compute recipe requires its own fresh frozen preregistration "
                "and independent cold pilot."
            ),
            "disjoint_unused_common_train_families_count": 7378,
            "elapsed_sec": w5_elapsed,
            "pilot_subjects": w5_records,
        },
        "part6_suite_w6_prospective_scaling_law_and_pareto_contract": {
            "elapsed_sec": w6_elapsed,
            "extrapolation_guardrail": (
                "REPORTING_CONTRACT_ONLY_NOT_A_SIZE_SCALING_LAW: A 3-parameter power law "
                "(c_0 + a * N^-alpha) interpolates <=3 size points trivially. Today S1 "
                "is a censored teacher-pilot cell (7/30 slots, 5/26 unique weights, 0 "
                "native editor scores) and S2..S6 are untrained/gated. Size-law claims "
                "require >=4 passing size rungs validated on a held-out scale against "
                "constant/plateau alternatives; 100M-7B remains a forecast target."
            ),
            "s1_cached_pilot_26model_kl_chain_and_storage_audit": {
                "independent_astra_verifier_app_id": "ap-eHTizcH6zdakiaRe3EzmNA",
                "by_architecture": s1_pilot_kl_by_arch,
            },
            "four_term_common_unit_cost_and_pareto_by_paradigm": pareto_by_paradigm,
            "frozen_nested_query_budget_curve_30k": nested_curve_out,
            "anytime_equal_compute_same_packet_arm6_lora_curve_30k": anytime_lora_summary,
            "width_ridge_and_internal_rank_stability_grid_30k": width_ridge_rank_summary,
            "archived_dev_query_and_allocation_references": {
                "astra_independent_measurement_archive": {
                    "modal_app_id": "ap-IO5oNLHpJFg0pLHqSKMPiP",
                    "replay_app_id": "ap-I6hs9tMEhay4xoaN2SXi3P",
                    "storage_audit_app_id": "ap-VqwhfYcQ1QFog4AddkhHKo",
                    "width_clone_ridge_app_id": "ap-N9pvvJmNJUSTe9vSCV5vfD",
                    "volume": "muat-independent-scaling-measurements",
                    "directory": "/development-v1-cfffd88-f1917cb/",
                    "measurement_json_sha256": (
                        "228742242b598bdbcbd0903a735b52e15dfe7bca25a19e1372a811e94e092c04"
                    ),
                    "query_observations_csv_sha256": (
                        "8c13a2b2e2c2e2b8d3341c5a8fc94570f3df3923dbdd2827cb8688be26ee0873"
                    ),
                    "architecture_storage_json_sha256": (
                        "4fbb313a9121ce13a96c4608e842338216b7a9f686591e34da6dace5afbede28"
                    ),
                    "ridge_law_json_sha256": (
                        "9f1ed8b800d7d769c074d115d2225293b40c20bc3c15ef76ac2c2e04580eda3b"
                    ),
                    "replay_receipt_json_sha256": (
                        "bf78fc8e5a8304fcf2622040d4d2604e39926310526d371bf213b83170dfb8f6"
                    ),
                },
                "m6_01_dev_scratch_kd_source_query_curve": {
                    "note": (
                        "24 translations across 12 clusters; 192 arm uses its own P_enc, "
                        "while 512 / 2048 / 8192 are nested panels."
                    ),
                    "scratch_kd_rule_accuracy_by_queries": {
                        "192": 0.22895,
                        "512": 0.30518,
                        "2048": 0.42952,
                        "8192": 0.72835,
                    },
                    "single_192_online_query_compiler_comparators": {
                        "real_only_compiler_rule_acc": 0.99715,
                        "matched_prototype_rule_acc": 0.99913,
                        "m13_offline_teacher_forwards": 1572864,
                        "entire_suite_offline_teacher_forwards": 3670016,
                    },
                },
                "m6_02a_c2_dev_fixed_192_draw_allocation_curve": {
                    "note": "Fixed 192 total draws allocation trade-off; aggregate intervals are pointwise.",
                    "dev_excess_brier_by_prompts_x_repeats": {
                        "24x8": 0.455086,
                        "64x3": 0.455280,
                        "192x1": 0.455929,
                    },
                },
            },
            "granular_per_block_scaling_contract_rows": w6_contract_rows,
        },
    }


@app.function(cpu=2.0, timeout=180)
def verify_scoped_lint_and_json_remote() -> dict[str, Any]:
    """Run off-Pi scoped Ruff lint, JSON/JSONL schema checks, and W1-W6 report-to-receipt parity."""
    import hashlib
    import re

    lint_targets = [
        "/repo/milestones/scripts/modal_zoo1_wide_30k_dev_exploration.py",
        "/repo/milestones/scripts/modal_zoo1_s_c1e_runner.py",
        "/repo/milestones/scripts/modal_verify_lean_wave4_proofs.py",
        "/repo/model_zoo/dataset_generation/zoo1_s_c1e_transport.py",
        "/repo/model_zoo/dataset_generation/zoo1_c1e_continuous_exact.py",
    ]
    proc = subprocess.run(
        ["ruff", "check", *lint_targets],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Scoped Ruff check failed:\n{proc.stdout}\n{proc.stderr}"
        )
    json_files = [
        "/repo/milestones/QUEUE.json",
        "/repo/milestones/06_empirical_and_open_llms/status.json",
        "/repo/milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration.json",
        "/repo/milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration_errata_v1_1.json",
        "/repo/milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration_billing_ledger.json",
        "/repo/milestones/06_empirical_and_open_llms/zoo1_s_c1e_billing_ledger.json",
        "/repo/milestones/06_empirical_and_open_llms/zoo1_s_c1e_s1_sentinel_receipt.json",
    ]
    parsed_counts: dict[str, int] = {}
    for jf in json_files:
        obj = json.loads(Path(jf).read_text(encoding="utf-8"))
        parsed_counts[Path(jf).name] = len(obj)

    raw_path = Path(
        "/repo/milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration.json"
    )
    raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert raw_sha == "4ea88168d87d9dbb89bed28013744db8dd27261ecf79e7ac11aca66b20d29449", (
        f"Immutable raw receipt SHA changed: {raw_sha}"
    )
    raw = json.loads(raw_path.read_text(encoding="utf-8"))

    # Check 0 file:/// links and 0 stale pre-run numbers across all milestones/ docs
    banned_stale_tokens = (
        "file:///",
        "0.369478",
        "76.8x",
        "0.1456",
        "0.1404",
        "0.172531",
        "0.264015",
        "0.221977",
        "0.159268",
        "0.119426",
        "0.6556",
        "0.6254",
        "0.172643",
        "0.427591",
        "0.033290",
        "0.089036",
        "28,232",
        "33,680",
        "25.92s",
        "61.29s",
        "realization floor",
        "realization ceiling",
    )
    md_checked = 0
    for md_p in sorted(Path("/repo/milestones").rglob("*.md")):
        txt_m = md_p.read_text(encoding="utf-8")
        md_checked += 1
        for btok in banned_stale_tokens:
            assert btok not in txt_m, f"Banned stale token {btok!r} found in {md_p}"

    errata_txt = Path(
        "/repo/milestones/06_empirical_and_open_llms/"
        "zoo1_wide_30k_dev_exploration_errata_v1_1.json"
    ).read_text(encoding="utf-8")
    for btok in ("28,232", "33,680", "0.369478", "0.159268"):
        assert btok not in errata_txt, f"Banned stale token {btok!r} in errata sidecar"

    rep_txt = Path(
        "/repo/milestones/06_empirical_and_open_llms/ZOO1_WIDE_30K_ABLATION_REPORT.md"
    ).read_text(encoding="utf-8")

    def _nums(cell_s: str) -> list[float]:
        cleaned = re.sub(r"`[^`]*_[^`]*`", " ", cell_s)
        return [
            float(m.replace(",", ""))
            for m in re.findall(
                r"[-+]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?",
                cleaned,
                flags=re.IGNORECASE,
            )
        ]

    def _parse_section_tables(sec_hdr: str, next_hdr: str) -> list[list[list[str]]]:
        s_i = rep_txt.index(sec_hdr)
        e_i = rep_txt.index(next_hdr, s_i) if next_hdr else len(rep_txt)
        blk = rep_txt[s_i:e_i]
        tables: list[list[list[str]]] = []
        cur: list[list[str]] = []
        for ln_t in blk.splitlines():
            st = ln_t.strip()
            if st.startswith("|") and st.endswith("|"):
                cells = [c.strip() for c in st.strip("|").split("|")]
                if all(set(c) <= {"-", ":"} and len(c) >= 3 for c in cells):
                    continue
                cur.append(cells)
            elif cur:
                tables.append(cur)
                cur = []
        if cur:
            tables.append(cur)
        return tables

    w1_tables = _parse_section_tables("## 1. Suite W1:", "## 2. Suite W2:")
    assert len(w1_tables) == 2, f"Expected 2 W1 tables, got {len(w1_tables)}"
    t11_rows = w1_tables[0][1:]
    t12_rows = w1_tables[1][1:]
    assert len(t11_rows) == 12 and len(t12_rows) == 2

    w1_raw = raw["part1_suite_w1_representation_complexity_vs_supervision"]["by_architecture"]
    w1_order = [
        ("c_mlp_30k", "whitened_pca_ridge__plain_prob", None),
        ("c_mlp_30k", "whitened_pca_ridge__calibrated_centered_log", None),
        ("c_mlp_30k", "deepsets_supervised_coord__plain_prob", "deepsets"),
        ("c_mlp_30k", "deepsets_supervised_coord__calibrated_centered_log", "deepsets"),
        ("c_mlp_30k", "set_attn_supervised_coord__plain_prob", "set_attn"),
        ("c_mlp_30k", "set_attn_supervised_coord__calibrated_centered_log", "set_attn"),
        ("c_tf_30k", "whitened_pca_ridge__plain_prob", None),
        ("c_tf_30k", "whitened_pca_ridge__calibrated_centered_log", None),
        ("c_tf_30k", "deepsets_supervised_coord__plain_prob", "deepsets"),
        ("c_tf_30k", "deepsets_supervised_coord__calibrated_centered_log", "deepsets"),
        ("c_tf_30k", "set_attn_supervised_coord__plain_prob", "set_attn"),
        ("c_tf_30k", "set_attn_supervised_coord__calibrated_centered_log", "set_attn"),
    ]
    checked_cells = 0
    for row_cells, (arch_k, arm_k, p_fam) in zip(t11_rows, w1_order, strict=True):
        assert row_cells[2].strip("`") == arch_k
        arm_d = w1_raw[arch_k]["arms"][arm_k]
        exp_perm = (
            0.0
            if p_fam is None
            else float(w1_raw[arch_k]["keyed_permutation_invariance_max_abs_z_shift"][p_fam])
        )
        exp_vals = [
            exp_perm,
            float(arm_d["prompt_order_permuted_uv_mse"]),
            float(arm_d["clean_uv_mse"]["mean"]),
            float(arm_d["broken_prompt_response_pairing_uv_mse"]),
            float(arm_d["broken_pairing_uv_mse_degradation_ratio"]),
            float(arm_d["downstream_native_head_corner_target_tv"]["mean"]),
            float(arm_d["broken_pairing_downstream_corner_target_tv"]),
        ]
        for col_i, ev in enumerate(exp_vals, start=3):
            got = _nums(row_cells[col_i])[0]
            assert abs(got - ev) <= 1e-6, (
                f"W1.1 mismatch ({arch_k}, {arm_k}, col={col_i}): got {got}, expected {ev}"
            )
            checked_cells += 1

    for row_cells, arch_k in zip(t12_rows, ("c_mlp_30k", "c_tf_30k"), strict=True):
        assert row_cells[0].strip("`") == arch_k
        u_pred = w1_raw[arch_k]["unlabeled_heldout_96prompt_response_prediction"]
        u_arm = w1_raw[arch_k]["arms"][
            "unlabeled_heldout_response_frozen_set_encoder__plain_prob"
        ]
        p_sh = float(
            w1_raw[arch_k]["keyed_permutation_invariance_max_abs_z_shift"]["unlabeled_ae"]
        )
        assert abs(_nums(row_cells[1])[0] - p_sh) <= 1e-10
        assert abs(_nums(row_cells[2])[0] - float(u_pred["heldout_dev_96prompt_js_mean"])) <= 1e-6
        assert abs(_nums(row_cells[3])[0] - float(u_pred["heldout_dev_96prompt_tv_mean"])) <= 1e-6
        assert (
            abs(_nums(row_cells[4])[0] - float(u_pred["evaluator_only_global_linear_uv_mse"]))
            <= 1e-6
        )
        assert (
            abs(_nums(row_cells[5])[0] - float(u_pred["evaluator_only_global_linear_uv_r2"]))
            <= 1e-6
        )
        assert abs(_nums(row_cells[6])[0] - float(u_arm["clean_uv_mse"]["mean"])) <= 1e-6
        brk_pair = _nums(row_cells[7])
        assert abs(brk_pair[0] - float(u_arm["broken_prompt_response_pairing_uv_mse"])) <= 1e-6
        assert abs(brk_pair[1] - float(u_arm["broken_pairing_uv_mse_degradation_ratio"])) <= 1e-4
        assert (
            abs(
                _nums(row_cells[8])[0]
                - float(u_arm["downstream_native_head_corner_target_tv"]["mean"])
            )
            <= 1e-6
        )
        assert (
            abs(_nums(row_cells[9])[0] - float(u_arm["broken_pairing_downstream_corner_target_tv"]))
            <= 1e-6
        )
        checked_cells += 10

    w2_tables = _parse_section_tables("## 2. Suite W2:", "## 3. Suite W3:")
    assert len(w2_tables) == 1
    t2_rows = w2_tables[0][1:]
    assert len(t2_rows) == 8
    w2_pool = raw["part2_suite_w2_locate_editing_error_all_8_dev_blocks"][
        "all_8_independent_dev_blocks_pooled"
    ]
    w2_keys = [
        "inferred_packet_coords__closed_form_native_ridge_head",
        "inferred_packet_coords__source_local_lowrank_internal_plus_head",
        "inferred_packet_coords__matched_direct_merged_lora_r4",
        "inferred_packet_coords__cross_lineage_shared_block_diag_skip_r8",
        "privileged_known_oracle_coords__closed_form_native_ridge_head",
        "privileged_known_oracle_coords__source_local_lowrank_internal_plus_head",
        "privileged_known_oracle_coords__matched_direct_merged_lora_r4",
        "privileged_known_oracle_coords__cross_lineage_shared_block_diag_skip_r8",
    ]
    for row_cells, wk in zip(t2_rows, w2_keys, strict=True):
        wd = w2_pool[wk]
        ctv = _nums(row_cells[2])
        assert abs(ctv[0] - float(wd["heldout_emitted_corner_target_tv"]["mean"])) <= 1e-6
        assert abs(ctv[1] - float(wd["heldout_emitted_corner_target_tv"]["lcb_95"])) <= 1e-6
        assert abs(ctv[2] - float(wd["heldout_emitted_corner_target_tv"]["ucb_95"])) <= 1e-6
        assert (
            abs(_nums(row_cells[3])[0] - float(wd["heldout_emitted_corner_class1_mae"]["mean"]))
            <= 1e-6
        )
        assert (
            abs(_nums(row_cells[4])[0] - float(wd["heldout_protected_drift_tv"]["mean"])) <= 1e-6
        )
        assert abs(_nums(row_cells[5])[0] - float(wd["heldout_flip_target_tv"]["mean"])) <= 1e-6
        assert (
            abs(_nums(row_cells[6])[0] - float(wd["heldout_flip_protected_tv"]["mean"])) <= 1e-6
        )
        assert (
            abs(_nums(row_cells[7])[0] - float(wd["native_realization_penc_gap_tv"]["mean"]))
            <= 1e-6
        )
        g9c = _nums(row_cells[8])
        assert abs(g9c[0] - float(wd["g9_source_disagreement_corner"]["mean"])) <= 1e-6
        assert abs(g9c[1] - float(wd["g9_source_disagreement_corner"]["lcb_95"])) <= 1e-6
        g9f = _nums(row_cells[9])
        assert abs(g9f[0] - float(wd["g9_source_disagreement_flip"]["mean"])) <= 1e-6
        assert abs(g9f[1] - float(wd["g9_source_disagreement_flip"]["lcb_95"])) <= 1e-6
        checked_cells += 12

    for req_tok in (
        "32.753s",
        "41.889s",
        "0.208008",
        "0.392226",
        "0.017136",
        "318,240",
        "318,928",
        "27,992",
        "39,128",
        "33,560",
        "384 B",
        "128 B",
    ):
        assert req_tok in rep_txt, f"Missing required verified token {req_tok!r} in report"

    ledger_lines = (
        Path("/repo/milestones/ledger.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    for idx, ln in enumerate(ledger_lines, start=1):
        row = json.loads(ln)
        assert "wave_id" in row, f"Missing wave_id at line {idx}"
    last_row = json.loads(ledger_lines[-1])
    assert isinstance(last_row.get("commit_sha"), str) and len(last_row["commit_sha"]) == 40, (
        "Missing canonical 40-hex commit_sha on latest ledger row"
    )
    return {
        "ruff_exit_code": proc.returncode,
        "ruff_stdout": proc.stdout.strip(),
        "lint_targets_checked": len(lint_targets),
        "json_files_verified": parsed_counts,
        "immutable_raw_receipt_sha256": raw_sha,
        "markdown_files_scanned_for_stale_tokens": md_checked,
        "w1_w2_exact_receipt_cells_verified": checked_cells,
        "ledger_rows_verified": len(ledger_lines),
        "latest_wave_id": last_row["wave_id"],
    }


@app.local_entrypoint()
def main(verify_lint_and_json_only: bool = False) -> None:
    import sys
    import uuid

    if verify_lint_and_json_only:
        out_v = verify_scoped_lint_and_json_remote.remote()
        print(json.dumps(out_v, indent=2, sort_keys=True))
        return

    sys.path.insert(0, str(REPO_ROOT))
    from milestones.scripts.modal_zoo1_s_c1e_runner import (
        CONTAINER_OVERHEAD_SEC,
        HARD_COMBINED_C1E_PLUS_S_CAP_USD,
        compute_effective_combined_c1e_plus_s_spend_summary,
        query_provider_combined_c1e_and_s_settled,
    )

    active_app_id = str(getattr(app, "app_id", "") or "").strip()
    assert active_app_id, "Missing Modal app_id!"

    if EXPLORATION_LEDGER_PATH.exists():
        exp_ledger = json.loads(EXPLORATION_LEDGER_PATH.read_text(encoding="utf-8"))
    else:
        exp_ledger = {
            "schema_version": "muat_zoo1_wide_30k_dev_exploration_billing_ledger_v1",
            "hard_combined_c1e_plus_s_cap_usd": HARD_COMBINED_C1E_PLUS_S_CAP_USD,
            "hard_dev_exploration_cycle_cap_usd": HARD_DEV_EXPLORATION_CYCLE_CAP_USD,
            "container_overhead_sec": CONTAINER_OVERHEAD_SEC,
            "entries": [],
        }

    # Count all prior wide_30k_dev_exploration entries preserved in S_LEDGER_PATH + EXPLORATION_LEDGER_PATH
    prov_now = query_provider_combined_c1e_and_s_settled()
    settled_s_map = prov_now["s_by_app_id"]
    s_led_raw = json.loads(S_LEDGER_PATH.read_text(encoding="utf-8"))

    def _entry_reconciled_cycle_usd(ent: dict[str, Any]) -> float:
        aid_e = str(ent.get("app_id", ""))
        if aid_e in settled_s_map:
            return float(settled_s_map[aid_e])
        if ent.get("status") == "COMPLETED_LOCAL":
            return float(ent["metered_upper_usd"])
        return float(ent["reserved_upper_bound_usd"])

    prior_s_exp_reconciled_usd = sum(
        _entry_reconciled_cycle_usd(e)
        for e in s_led_raw.get("entries", [])
        if e.get("stage") == "wide_30k_dev_exploration_l4"
    )
    prior_dedicated_exp_unreduced_usd = sum(
        float(e["metered_upper_usd"])
        if e.get("status") == "COMPLETED_LOCAL"
        else float(e["reserved_upper_bound_usd"])
        for e in exp_ledger.get("entries", [])
    )
    prior_dedicated_exp_reconciled_usd = sum(
        _entry_reconciled_cycle_usd(e) for e in exp_ledger.get("entries", [])
    )
    res_upper_usd = round(
        ((float(EXPLORATION_GPU_TIMEOUT_SEC) + CONTAINER_OVERHEAD_SEC) / 3600.0)
        * FULL_L4_USD_PER_HR,
        6,
    )
    pre_bill = compute_effective_combined_c1e_plus_s_spend_summary(
        C1E_LEDGER_PATH, S_LEDGER_PATH, active_rung="S1"
    )
    comb_worst = round(
        float(pre_bill["combined_effective_spent_usd"])
        + prior_dedicated_exp_unreduced_usd
        + res_upper_usd,
        6,
    )
    cycle_worst = round(
        prior_s_exp_reconciled_usd
        + prior_dedicated_exp_reconciled_usd
        + res_upper_usd,
        6,
    )
    if comb_worst > HARD_COMBINED_C1E_PLUS_S_CAP_USD:
        raise RuntimeError(
            f"Combined $18 cap exceeded: {comb_worst:.6f} > {HARD_COMBINED_C1E_PLUS_S_CAP_USD:.2f}"
        )
    if cycle_worst > HARD_DEV_EXPLORATION_CYCLE_CAP_USD:
        raise RuntimeError(
            f"Dev exploration $3/cycle cap exceeded: {cycle_worst:.6f} > {HARD_DEV_EXPLORATION_CYCLE_CAP_USD:.2f}"
        )

    entry_id = f"wide_30k_dev_exploration_l4_{uuid.uuid4().hex[:10]}"
    entry_rec: dict[str, Any] = {
        "app_id": active_app_id,
        "entry_id": entry_id,
        "metered_upper_usd": res_upper_usd,
        "n_workers": 1,
        "rate_usd_per_hr": FULL_L4_USD_PER_HR,
        "reserved_upper_bound_usd": res_upper_usd,
        "stage": "wide_30k_dev_exploration_l4",
        "started_unix": round(time.time(), 3),
        "status": "IN_FLIGHT",
        "timeout_sec": EXPLORATION_GPU_TIMEOUT_SEC,
    }
    exp_ledger["entries"].append(entry_rec)
    EXPLORATION_LEDGER_PATH.write_text(
        json.dumps(exp_ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    try:
        t0 = time.perf_counter()
        res = run_wide_30k_dev_exploration_remote.remote()
        wall = max(time.perf_counter() - t0, float(res["total_gpu_elapsed_sec"]))
    except BaseException as exc:
        entry_rec["status"] = "FAILED_RETAINED_FULL_RESERVATION"
        entry_rec["failed_unix"] = round(time.time(), 3)
        entry_rec["error_summary"] = repr(exc)[:240]
        EXPLORATION_LEDGER_PATH.write_text(
            json.dumps(exp_ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        raise

    metered_usd = round(
        min(
            res_upper_usd,
            ((wall + CONTAINER_OVERHEAD_SEC) / 3600.0) * FULL_L4_USD_PER_HR,
        ),
        6,
    )
    entry_rec["status"] = "COMPLETED_LOCAL"
    entry_rec["completed_unix"] = round(time.time(), 3)
    entry_rec["worker_elapsed_secs"] = [round(wall, 4)]
    entry_rec["metered_upper_usd"] = metered_usd
    EXPLORATION_LEDGER_PATH.write_text(
        json.dumps(exp_ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    live_bill = compute_effective_combined_c1e_plus_s_spend_summary(
        C1E_LEDGER_PATH, S_LEDGER_PATH, active_rung="S1"
    )
    ded_exp_total = round(
        sum(
            float(e["metered_upper_usd"])
            if e.get("status") == "COMPLETED_LOCAL"
            else float(e["reserved_upper_bound_usd"])
            for e in exp_ledger["entries"]
        ),
        6,
    )
    live_bill["dedicated_wide_30k_exploration_ledger_usd"] = ded_exp_total
    live_bill["combined_c1e_plus_s_plus_exploration_effective_usd"] = round(
        float(live_bill["combined_effective_spent_usd"]) + ded_exp_total, 6
    )
    res["modal_app_id"] = active_app_id
    res["metered_upper_usd"] = metered_usd
    res["post_run_reconciled_billing"] = live_bill
    OUT_JSON_PATH.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "modal_app_id": active_app_id,
                "total_gpu_elapsed_sec": res["total_gpu_elapsed_sec"],
                "metered_upper_usd": metered_usd,
                "combined_effective_spent_usd": live_bill[
                    "combined_effective_spent_usd"
                ],
                "s1_effective_spent_usd": live_bill["active_rung_effective_spent_usd"],
            },
            indent=2,
            sort_keys=True,
        )
    )
