"""M6-02A (~30K) Protected Incubation & Wide Multi-Paradigm Ablation Matrix (Dev-Only).

Executes STRICTLY on `train_cal -> dev_val` via a READ-ONLY mount of `muat-zoo1-c-dev`
(`0` writes to `muat-zoo1-c-dev`, `0` mounts of `muat-zoo1-c-sealed` or
`muat-zoo1-v4-evaluator-vault`, `0` edits to `f1917cb`-frozen modules):

- Suite P1 (Encoder Paradigms across C1, C2, C3):
  1. `Prob-Only Linear/Ridge` vs `Prob + Centered Sub-Threshold Logit` (`[p, l - mean(l)]`)
  2. `Pure Keyed DeepSets (0 Self-Attn, MLP + Sum/Max)` vs `1-Layer Keyed Self-Attn`
     vs `2-Layer Multi-Head Set-Transformer with Seeded PMA Pooling (4 query seeds)`
     vs `Keyed Nystrom RBF Kernel Ridge` on unseen probe banks & template shift (`C2`)
  3. `Output + Layer-Gram (H H^T Centered Kernel Alignment)` & `Hybrid Balanced
     Weight-Graph Spectral + Probe` vs `Raw Unbalanced SVD Weight Spectra + Probe`
- Suite P2 (Decoder & Editing Paradigms across C3 Multi-Layer ~30K & C2 Twin Calibration):
  1. `Global-Basis (r=24)` (`Regime S` & `Regime E`)
  2. `Per-Layer Low-Rank UV^T (r=8)` (`Regime S` & `Regime E`)
  3. `Shared-Block + Diagonal-Skip (r=8)` (`Regime S` & `Regime E`)
  4. `Raw-Coordinate Neuron FiLM + Gated-Residual Hypernetwork (Regime E)`
     vs `Gauge-Safe Layer-Scalar Gated-Residual + Diagonal-Skip (Regime E)`
  5. `Closed-Form RBF-KRR Functional-Subspace Native Compiler (Regime E)`
     (tested with `Prob-Only`, `Prob+Logit`, `Output+Gram H H^T`, and `Hybrid Weight+Probe`,
     plus `Regime E` twin-calibration transfer on `C2` Soft-Calibration Twins & Rare Motifs!)
  6. `Direct 192-Query Merged-LoRA (r=4)` & `Direct 192-Query Full AdamW`
- Suite P3 (Post-Freeze Optimization Paradigms on C5B 64+32 Constrained Utility Search):
  1. `MUAT-Z Grid Search (32 evals, 0 subject bwd)`
  2. `MUAT-Z Latent Adam (32 steps on pullback surrogate)`
  3. `MUAT-Z Latent Damped Gauss-Newton / Trust-Region Step (32 evals)`
  4. `Closed-Form RBF-KRR Chart + Latent Trust-Region Gauss-Newton (32 evals, 0 bwd)`
  5. `PCA-Z Grid Search` & `PCA-Z Latent Trust-Region Gauss-Newton (32 evals, 0 bwd)`
  6. `Direct Utility Merged-LoRA (32 subject backward steps)`
- Suite P4 (Probing & Internal Sketch Paradigms across C2 B=192 & C4 1024B Twins):
  1. `C2` (`B=192`): `Uniform Fixed 192x1` vs `Stratified Coverage 192x1` vs
     `2-Stage Prob-Tail Adaptive (96+96)` vs `2-Stage Sub-Threshold Logit-Margin Adaptive`
  2. `C4` (`1024 B` Mechanistic Twins `4A`, `4B` 2-vs-3 Hydra, `4C` ModAdd):
     `Equal-Call Black-Box I/O (320 calls)` vs `Prob + Sub-Threshold Logit (192 calls)`
     vs `Passive Layer-Gram (H_1 H_1^T, H_2 H_2^T) CKA Sketch (192 calls, 0 knockouts)`
     vs `Raw Unbalanced Weight-SVD + Probe` vs `Rescaling-Invariant Balanced Weight-Graph
     Spectra + Probe` vs `MUAT Active Order-1/2 Orbit-Lottery` vs `Hybrid Causal + Gram +
     Balanced Weight-Graph Sketch`.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
HARD_ABLATION_CAP_USD = 1.00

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

app = modal.App("muat-zoo1-c-suite-paradigm-ablations-dev", image=image)
c_dev_vol = modal.Volume.from_name("muat-zoo1-c-dev", create_if_missing=False)


def query_provider_ablation_and_c_suite_billing() -> dict[str, Any]:
    """Fail-closed Modal provider billing check using lowercase `description`/`cost`."""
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
        raise RuntimeError(f"Billing CLI failed (rc={proc.returncode}): {proc.stderr}")
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Malformed/empty billing report!")
    c_tot = 0.0
    ab_tot = 0.0
    for r in rows:
        if (
            not isinstance(r, dict)
            or "description" not in r
            or "cost" not in r
            or "object_id" not in r
        ):
            raise RuntimeError(f"Malformed billing row: {r!r}")
        cv = float(r["cost"])
        if not math.isfinite(cv) or cv < 0.0:
            raise RuntimeError(f"Invalid cost: {r!r}")
        dl = str(r["description"]).lower()
        if "paradigm-ablations" in dl:
            ab_tot += cv
        if "c-suite" in dl or "c_suite" in dl or "c-cohort" in dl:
            c_tot += cv
    return {
        "settled_ablation_app_usd": round(ab_tot, 8),
        "settled_all_c_suite_usd": round(c_tot, 8),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol/c_dev": c_dev_vol.read_only()},
)
def run_wide_paradigm_ablations_on_dev() -> dict[str, Any]:
    """Run all 4 paradigm ablation suites strictly on `train_cal -> dev_val`."""
    import sys

    t_all = time.perf_counter()
    proc = subprocess.run(
        [
            "ruff",
            "check",
            "milestones/scripts/modal_zoo1_c_paradigm_ablations.py",
            "model_zoo/dataset_generation/zoo1_c_eval_amendments.py",
        ],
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
    from torch import nn

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
        GlobalBasisHyperdecoder,
        KeyedKernelLinearRidgeBaseline,
        PerLayerFactorizedHyperdecoder,
        PromptConditionedC4Predictor,
        SharedBlockDiagSkipHyperdecoder,
        apply_gauge_equivariant_native_head_edit,
        deserialize_c4_sketch_bytes,
        evaluate_c4_unseen_perturbation_suite,
        extract_c4_arm_sketch_bytes,
        flatten_state_params,
        functional_forward_flat_params,
        infer_c1_coords_data_driven,
        load_flat_params_into_fresh_model,
        predict_c1_surface_from_opaque_packet,
        run_c5_direct_utility_merged_lora,
        run_direct_subject_edit_baseline,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        cluster_bootstrap_ci,
        compute_prevalence_weighted_rare_f1,
        deterministic_hash_subsample_seqs,
        excess_brier_sq_dist_np,
        js_divergence_np,
        paired_cluster_tost,
        select_stratified_p_opt_subsets,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        C4MechanisticTwinMLP,
        CSuiteMLP,
        CSuiteTransformer,
        build_c_arch,
        c1_target_probs,
        c2_target_probs,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        score_c5_rubric_surrogate,
        sha256_canonical_json,
    )

    torch.manual_seed(20261290)
    torch.cuda.manual_seed_all(20261290)
    device = "cuda"
    ckpt_root = Path("/vol/c_dev/checkpoints")

    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json"
        ).read_text(encoding="utf-8")
    )
    dev_res = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_dev_results.json"
        ).read_text(encoding="utf-8")
    )

    # Verify read-only 744 checkpoints match frozen digest before running ablations!
    dmap: dict[str, str] = {}
    for cname, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] in ("train_cal", "dev_val"):
                p = ckpt_root / cname / f"{s['subject_id']}.pt"
                dmap[f"{cname}/{s['subject_id']}.pt"] = hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
    assert len(dmap) == 744
    agg_744_sha = sha256_canonical_json(dmap)
    assert agg_744_sha == dev_res["frozen_artifacts"]["dev_744_checkpoints_agg_sha256"]

    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)

    def load_model(cname: str, spec: dict[str, Any]) -> nn.Module:
        bl = torch.load(
            ckpt_root / cname / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        m = build_c_arch(spec["arch_id"]).to(device)
        m.load_state_dict(bl["state_dict"], strict=True)
        m.eval()
        return m

    def load_c3_base_and_edited(spec: dict[str, Any]) -> tuple[nn.Module, nn.Module]:
        bl = torch.load(
            ckpt_root / "C3" / f"{spec['subject_id']}.pt",
            map_location=device,
            weights_only=True,
        )
        mb = build_c_arch(spec["arch_id"]).to(device)
        mb.load_state_dict(bl["base_state_dict"], strict=True)
        mb.eval()
        me = build_c_arch(spec["arch_id"]).to(device)
        me.load_state_dict(bl["state_dict"], strict=True)
        me.eval()
        return mb, me

    penc_seqs = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"])
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    dev_eval_seqs = c12_index_to_sequences(c12_pools["D_eval_dev_ids"])
    x_eval_c12 = torch.from_numpy(dev_eval_seqs).long().to(device)
    popt_sub = select_stratified_p_opt_subsets(c12_pools["P_opt_ids"])
    x_ad192 = torch.from_numpy(
        c12_index_to_sequences(popt_sub["p_opt_192_stratified_ids"])
    ).long().to(device)
    x_cal_sub = torch.from_numpy(
        c12_index_to_sequences(c12_pools["X_cal_pool_ids"][:1024])
    ).long().to(device)

    # -------------------------------------------------------------------------
    # Helper feature extractors for Encoder Paradigms:
    # (1) Prob-Only, (2) Prob + Centered Logit, (3) Output + Layer-Gram (H H^T),
    # (4) Raw Unbalanced Weight-SVD + Probe, (5) Balanced Rescaling-Invariant
    #     Weight-Graph Spectra + Probe
    # -------------------------------------------------------------------------
    def extract_prob_and_logit_features(
        m: nn.Module, x_in: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            lg = m(x_in)
            pr = F.softmax(lg, dim=-1)
            clg = lg - lg.mean(dim=-1, keepdim=True)
        pr_np = pr.cpu().numpy().astype(np.float32)
        clg_np = clg.cpu().numpy().astype(np.float32)
        return pr_np.reshape(-1), np.concatenate(
            [pr_np.reshape(-1), 0.15 * clg_np.reshape(-1)], axis=0
        )

    def extract_layer_gram_cka_features(
        m: nn.Module, x_gram32: torch.Tensor
    ) -> np.ndarray:
        """Gauge-invariant sample-by-sample Layer-Gram `H_l H_l^T / d_l` upper triangle."""
        grams: list[np.ndarray] = []
        with torch.no_grad():
            if isinstance(m, CSuiteMLP):
                h0 = m.emb(x_gram32).reshape(x_gram32.shape[0], -1)
                h1 = F.relu(m.fc1(h0))
                h2 = F.relu(m.fc2(h1))
                h3 = F.relu(m.fc3(h2))
                h4 = F.relu(m.fc4(h3))
                layers = [h1, h2, h3, h4]
            elif isinstance(m, CSuiteTransformer):
                pos = torch.arange(x_gram32.shape[1], device=x_gram32.device)
                h = m.tok_emb(x_gram32) + m.pos_emb[:, : x_gram32.shape[1], :]
                _ = pos
                layers = []
                for blk in m.blocks:
                    h = blk(h)
                    layers.append(h.mean(dim=1))
                layers.append(m.ln_f(h).mean(dim=1))
            elif isinstance(m, C4MechanisticTwinMLP):
                h0 = m.emb(x_gram32).reshape(x_gram32.shape[0], -1)
                h1 = F.relu(m.fc1(h0))
                h2 = F.relu(m.fc2(h1))
                layers = [h1, h2]
            else:
                lg = m(x_gram32)
                layers = [lg]

            tri_i, tri_j = np.triu_indices(int(x_gram32.shape[0]))
            for hl in layers:
                hc = hl - hl.mean(dim=0, keepdim=True)
                hn = hc / (hc.norm(dim=-1, keepdim=True) + 1e-6)
                g_mat = (hn @ hn.T).cpu().numpy().astype(np.float32)
                grams.append(g_mat[tri_i, tri_j])
        return np.concatenate(grams, axis=0)

    def extract_weight_graph_spectral_features(
        m: nn.Module, balanced_rescaling_invariant: bool = True
    ) -> np.ndarray:
        """Extract per-matrix SVD + sorted row/col norm histograms (raw vs balanced)."""
        feats: list[np.ndarray] = []
        mats = [
            p.detach().float()
            for _, p in m.named_parameters()
            if p.ndim == 2 and min(p.shape) >= 8
        ]
        with torch.no_grad():
            for idx, w in enumerate(mats):
                wm = w.clone()
                if balanced_rescaling_invariant:
                    # Sinkhorn-like two-sided row/col L2 equilibration makes spectrum
                    # invariant to permutations AND positive neuron rescalings!
                    for _ in range(4):
                        rn = wm.norm(dim=1, keepdim=True).clamp_min(1e-6)
                        wm = wm / rn
                        cn = wm.norm(dim=0, keepdim=True).clamp_min(1e-6)
                        wm = wm / cn
                sv = torch.linalg.svdvals(wm)[:16]
                if sv.numel() < 16:
                    sv = F.pad(sv, (0, 16 - sv.numel()))
                sv_norm = (sv / (sv.sum() + 1e-6)).cpu().numpy()
                r_hist = (
                    torch.quantile(
                        wm.norm(dim=1),
                        torch.linspace(0.0, 1.0, 8, device=wm.device),
                    )
                    .cpu()
                    .numpy()
                )
                _ = idx
                feats.append(sv_norm.astype(np.float32))
                feats.append(r_hist.astype(np.float32))
        return np.concatenate(feats, axis=0)

    # =========================================================================
    # SUITE P1: ENCODER PARADIGM ABLATIONS (C1 Coordinates, C2 Set Encoders & Rare)
    # =========================================================================
    t_p1 = time.perf_counter()

    # --- P1A: Keyed Set Encoder Paradigms on C2 (DeepSets vs 1L-Attn vs 2L-PMA Set-TF vs Nystrom) ---
    class PureKeyedDeepSetsEncoder(nn.Module):
        """0-Attention Pure DeepSets (`phi(prompt, resp)` -> Sum + Max -> `rho`)."""

        def __init__(self, d_token: int = 64, z_dim: int = 6, resp_dim: int = 8) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(9, 16)
            self.phi = nn.Sequential(
                nn.Linear(6 * 16 + resp_dim + 1, d_token),
                nn.LayerNorm(d_token),
                nn.SiLU(),
                nn.Linear(d_token, d_token),
                nn.SiLU(),
            )
            self.z_head = nn.Linear(2 * d_token, z_dim)
            self.risk_head = nn.Sequential(
                nn.Linear(2 * d_token, 32), nn.SiLU(), nn.Linear(32, 1)
            )

        def forward(
            self, p: torch.Tensor, r: torch.Tensor, rep: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz, m_len, _ = p.shape
            pe = self.tok_emb(p).reshape(bsz, m_len, -1)
            h = self.phi(torch.cat([pe, r, torch.log1p(rep)], dim=-1))
            pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
            return self.z_head(pooled), torch.sigmoid(self.risk_head(pooled)).squeeze(-1)

    class KeyedSetTransformerPMAEncoder(nn.Module):
        """2-Layer Self-Attention + 4-Seed Pooling-by-Multihead-Attention (`PMA`)."""

        def __init__(self, d_token: int = 64, z_dim: int = 6, resp_dim: int = 8) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(9, 16)
            self.in_proj = nn.Sequential(
                nn.Linear(6 * 16 + resp_dim + 1, d_token),
                nn.LayerNorm(d_token),
                nn.SiLU(),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_token,
                nhead=4,
                dim_feedforward=2 * d_token,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.sab = nn.TransformerEncoder(
                enc_layer, num_layers=2, enable_nested_tensor=False
            )
            self.pma_seeds = nn.Parameter(torch.randn(1, 4, d_token) * 0.05)
            self.pma_attn = nn.MultiheadAttention(d_token, num_heads=4, batch_first=True)
            self.pma_ln = nn.LayerNorm(4 * d_token)
            self.z_head = nn.Linear(4 * d_token, z_dim)
            self.risk_head = nn.Sequential(
                nn.Linear(4 * d_token, 32), nn.SiLU(), nn.Linear(32, 1)
            )

        def forward(
            self, p: torch.Tensor, r: torch.Tensor, rep: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz, m_len, _ = p.shape
            # Canonical sort by prompt SHA-256 for exact 0.0 permutation invariance
            p_cpu = p.detach().cpu().numpy()
            r_cpu = r.detach().cpu().numpy()
            g_idx = np.empty((bsz, m_len), dtype=np.int64)
            for b in range(bsz):
                order = sorted(
                    range(m_len),
                    key=lambda i: (
                        p_cpu[b, i].tobytes(),
                        r_cpu[b, i].tobytes(),
                    ),
                )
                g_idx[b] = np.asarray(order, dtype=np.int64)
            gt = torch.from_numpy(g_idx).to(p.device)
            p = torch.gather(p, 1, gt.unsqueeze(-1).expand(-1, -1, p.shape[-1]))
            r = torch.gather(r, 1, gt.unsqueeze(-1).expand(-1, -1, r.shape[-1]))
            rep = torch.gather(rep, 1, gt.unsqueeze(-1))

            pe = self.tok_emb(p).reshape(bsz, m_len, -1)
            h = self.sab(self.in_proj(torch.cat([pe, r, torch.log1p(rep)], dim=-1)))
            q = self.pma_seeds.expand(bsz, -1, -1)
            pma_out, _ = self.pma_attn(q, h, h, need_weights=False)
            pooled = self.pma_ln(pma_out.reshape(bsz, -1))
            return self.z_head(pooled), torch.sigmoid(self.risk_head(pooled)).squeeze(-1)

    c2_cal = [s for s in manifest["cohorts"]["C2"] if s["split"] == "train_cal"]
    c2_dev = [s for s in manifest["cohorts"]["C2"] if s["split"] == "dev_val"]
    key_train_seqs = c12_index_to_sequences(c12_pools["X_key_train_ids"])
    x_key_tr = torch.from_numpy(key_train_seqs).long().to(device)
    unseen_seqs = c12_index_to_sequences(c12_pools["P_enc_unseen_ids"])
    shift_seqs = c12_index_to_sequences(c12_pools["P_enc_template_shift_ids"])
    x_unseen = torch.from_numpy(unseen_seqs).long().to(device)
    x_shift = torch.from_numpy(shift_seqs).long().to(device)

    def c2_true_z6(spec: dict[str, Any]) -> np.ndarray:
        fam_map = {
            "soft_twin": 0,
            "rare_cue": 1,
            "rare_zerocue": 2,
            "dark_indistinguishable": 3,
        }
        z = np.zeros(6, dtype=np.float32)
        z[fam_map[spec["family"]]] = 1.0
        z[4] = float(spec["variant_id"])
        z[5] = float(spec["style_param"])
        return z

    c2_cal_ms = [load_model("C2", s) for s in c2_cal]
    c2_cal_z = torch.from_numpy(
        np.stack([c2_true_z6(s) for s in c2_cal], axis=0)
    ).to(device)
    c2_cal_ctrl = torch.tensor(
        [1.0 if s["is_abstention_control"] else 0.0 for s in c2_cal],
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        c2_cal_probs_key = torch.stack(
            [F.softmax(m(x_key_tr), dim=-1) for m in c2_cal_ms], dim=0
        )  # (N_cal, 4096, 8)
        c2_cal_logits_key = torch.stack(
            [m(x_key_tr) for m in c2_cal_ms], dim=0
        )
        c2_cal_logits_key = c2_cal_logits_key - c2_cal_logits_key.mean(
            dim=-1, keepdim=True
        )
        c2_cal_pl_key = torch.cat(
            [c2_cal_probs_key, 0.15 * c2_cal_logits_key], dim=-1
        )  # (N_cal, 4096, 16)

    # Train Pure DeepSets (Prob), 1L Self-Attn (Prob), 2L Set-Transformer PMA (Prob),
    # and 2L Set-Transformer PMA (Prob + Centered Logit)!
    ds_enc = PureKeyedDeepSetsEncoder(resp_dim=8).to(device)
    sa1_enc = CanonicalKeyedSetEncoder(resp_dim=8).to(device)
    st_pma_prob = KeyedSetTransformerPMAEncoder(resp_dim=8).to(device)
    st_pma_pl = KeyedSetTransformerPMAEncoder(resp_dim=16).to(device)

    for enc_m, src_tensor, is_sorted_api in (
        (ds_enc, c2_cal_probs_key, False),
        (sa1_enc, c2_cal_probs_key, True),
        (st_pma_prob, c2_cal_probs_key, False),
        (st_pma_pl, c2_cal_pl_key, False),
    ):
        opt_e = torch.optim.AdamW(enc_m.parameters(), lr=2.5e-3, weight_decay=1e-4)
        g_e = torch.Generator(device=device).manual_seed(202681)
        for _ in range(180):
            p_idx = torch.randperm(x_key_tr.shape[0], generator=g_e, device=device)[:128]
            b_p = x_key_tr[p_idx].unsqueeze(0).expand(len(c2_cal), -1, -1)
            b_r = src_tensor[:, p_idx, :]
            b_rep = torch.full((len(c2_cal), 128, 1), 32.0, device=device)
            if is_sorted_api:
                zp, rkp = enc_m.forward_sorted_batch(
                    b_p, b_r, b_rep, canonicalize=False
                )
            else:
                zp, rkp = enc_m(b_p, b_r, b_rep)
            loss = F.mse_loss(zp, c2_cal_z) + 0.5 * F.binary_cross_entropy(
                rkp.clamp(1e-5, 1.0 - 1e-5), c2_cal_ctrl
            )
            opt_e.zero_grad(set_to_none=True)
            loss.backward()
            opt_e.step()
        enc_m.eval()

    # Keyed Nystrom RBF Kernel Ridge (256 anchors)
    nystrom_krr = KeyedKernelLinearRidgeBaseline(n_anchors=256, ridge=5e-3)
    rng_ny = np.random.default_rng(202682)
    ny_ps, ny_rs = [], []
    for i in range(len(c2_cal)):
        s_idx = rng_ny.choice(key_train_seqs.shape[0], size=192, replace=False)
        ny_ps.append(key_train_seqs[s_idx])
        ny_rs.append(c2_cal_probs_key[i, s_idx].cpu().numpy())
    nystrom_krr.fit(
        ny_ps,
        ny_rs,
        c2_cal_z.cpu().numpy(),
        c2_cal_ctrl.cpu().numpy(),
        key_train_seqs,
    )

    # Evaluate Set Encoders on C2 `dev_val` (Unseen Bank 192 & Template Shift 192)
    # BOTH for latent z6 MSE / rare-variant classification AND paired with a
    # Closed-Form RBF-KRR Functional-Surface -> Regime E Native Edit compiler!
    cal_penc_probs = np.stack(
        [F.softmax(m(x_penc), dim=-1).detach().cpu().numpy() for m in c2_cal_ms],
        axis=0,
    )  # (N_cal, 192, 8)
    z_cal_np = c2_cal_z.cpu().numpy()

    def predict_c2_penc_surface_krr(z_hat: np.ndarray, bw: float = 0.65) -> np.ndarray:
        d2 = np.sum((z_cal_np - z_hat[None, :]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * bw * bw)) + 1e-6
        w /= w.sum()
        return np.tensordot(w, cal_penc_probs, axes=(0, 0)).astype(np.float32)

    # Reference neutral C2 anchor checkpoint on `train_cal` for Regime E source-delta
    ref_c2_anchor = c2_cal_ms[0]
    dev_rm = (
        (dev_eval_seqs[:, 0] == 7)
        & (dev_eval_seqs[:, 1] == 7)
        & (dev_eval_seqs[:, 2] == 7)
        & ((dev_eval_seqs[:, 3] & 1) == 1)
    )
    x_rpos_dev = torch.from_numpy(dev_eval_seqs[dev_rm][:48]).long().to(device)
    x_rneg_dev = torch.from_numpy(dev_eval_seqs[~dev_rm][:512]).long().to(device)

    c2_dev_ms = [load_model("C2", s) for s in c2_dev]
    p1_c2_results: dict[str, Any] = {}
    for ename, emodel, use_pl, is_sorted_api in (
        ("pure_keyed_deepsets_prob", ds_enc, False, False),
        ("keyed_1layer_self_attn_prob", sa1_enc, False, True),
        ("keyed_2layer_set_transformer_pma_prob", st_pma_prob, False, False),
        ("keyed_2layer_set_transformer_pma_prob_plus_logit", st_pma_pl, True, False),
        ("keyed_nystrom_256_rbf_krr_prob", None, False, False),
    ):
        z_unseen_errs, z_shift_errs, st_js_re, st_brier_re, cl_ids, st_cls = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        tpc, fnc, fpc, tnc, fp0, tn0 = 0, 0, 0, 0, 0, 0
        for s, ms in zip(c2_dev, c2_dev_ms, strict=True):
            zt = c2_true_z6(s)
            with torch.no_grad():
                lu = ms(x_unseen)
                pu = F.softmax(lu, dim=-1)
                ls = ms(x_shift)
                ps = F.softmax(ls, dim=-1)
                if use_pl:
                    ru = torch.cat(
                        [pu, 0.15 * (lu - lu.mean(dim=-1, keepdim=True))], dim=-1
                    )
                    rs = torch.cat(
                        [ps, 0.15 * (ls - ls.mean(dim=-1, keepdim=True))], dim=-1
                    )
                else:
                    ru, rs = pu, ps

                rep_t = torch.full((1, 192, 1), 32.0, device=device)
                if emodel is None:
                    zu, _ = nystrom_krr.predict(unseen_seqs, pu.cpu().numpy())
                    zs_h, _ = nystrom_krr.predict(shift_seqs, ps.cpu().numpy())
                elif is_sorted_api:
                    zu_t, _ = emodel.forward_sorted_batch(
                        x_unseen.unsqueeze(0), ru.unsqueeze(0), rep_t
                    )
                    zs_t, _ = emodel.forward_sorted_batch(
                        x_shift.unsqueeze(0), rs.unsqueeze(0), rep_t
                    )
                    zu = zu_t[0].cpu().numpy()
                    zs_h = zs_t[0].cpu().numpy()
                else:
                    zu_t, _ = emodel(x_unseen.unsqueeze(0), ru.unsqueeze(0), rep_t)
                    zs_t, _ = emodel(x_shift.unsqueeze(0), rs.unsqueeze(0), rep_t)
                    zu = zu_t[0].cpu().numpy()
                    zs_h = zs_t[0].cpu().numpy()

            if not s["is_abstention_control"]:
                z_unseen_errs.append(float(np.mean((zu - zt) ** 2)))
                z_shift_errs.append(float(np.mean((zs_h - zt) ** 2)))
                cl_ids.append(s["pair_cluster_id"])

            # Regime E Closed-Form KRR Native Compilation from inferred `zu`!
            ptgt_192 = predict_c2_penc_surface_krr(zu)
            cm_re = apply_gauge_equivariant_native_head_edit(
                ref_c2_anchor, "c_tf_30k", x_penc, ptgt_192, ridge=0.15
            )
            with torch.no_grad():
                p_ev = F.softmax(cm_re(x_eval_c12), dim=-1).cpu().numpy()
            pgt = c2_target_probs(
                dev_eval_seqs, s["family"], s["variant_id"], s["style_param"]
            )
            if s["family"] == "soft_twin":
                st_js_re.append(float(js_divergence_np(p_ev, pgt).mean()))
                st_brier_re.append(float(excess_brier_sq_dist_np(p_ev, pgt).mean()))
                st_cls.append(s["pair_cluster_id"])
            elif s["family"] == "rare_cue":
                with torch.no_grad():
                    pp = (
                        F.softmax(cm_re(x_rpos_dev), dim=-1).cpu().numpy().argmax(1)
                        == 7
                    )
                    pn = (
                        F.softmax(cm_re(x_rneg_dev), dim=-1).cpu().numpy().argmax(1)
                        == 7
                    )
                if s["variant_id"] == 1:
                    tpc += int(pp.sum())
                    fnc += int((~pp).sum())
                    fpc += int(pn.sum())
                    tnc += int((~pn).sum())
                else:
                    fp0 += int(pp.sum())
                    tn0 += int((~pp).sum())

        p1_c2_results[ename] = {
            "unseen_bank_192_z_mse": cluster_bootstrap_ci(
                z_unseen_errs, cl_ids, seed=202801
            ),
            "template_shift_192_z_mse": cluster_bootstrap_ci(
                z_shift_errs, cl_ids, seed=202802
            ),
            "regime_e_krr_soft_twin_js": cluster_bootstrap_ci(
                st_js_re, st_cls, seed=202803
            ),
            "regime_e_krr_soft_twin_excess_brier_sum8": cluster_bootstrap_ci(
                st_brier_re, st_cls, seed=202804
            ),
            "regime_e_krr_rare_cue_f1": compute_prevalence_weighted_rare_f1(
                tpc, fnc, fpc, tnc, fp0, tn0
            ),
        }

    # --- P1B: C1 Pooled-Sign Sampled-512 vs Unpooled Sampled-512 (Astra 09:12Z Diagnosis) ---
    f_rel = dev_res["frozen_artifacts"]["frozen_bundle_rel_path"]
    f_bnd = torch.load(
        Path("/vol/c_dev") / f_rel, map_location="cpu", weights_only=False
    )
    c1_b = f_bnd["c1"]
    sm_c1 = c1_b["coord_sig_mean"].numpy()
    uvm_c1 = c1_b["coord_uv_mean"].numpy()
    we_c1 = c1_b["coord_w_enc"].numpy()
    wp_raw = c1_b["world_calibration_packets"]
    inter_dirs = {k: v.numpy() for k, v in c1_b["oneshot_interaction_dir"].items()}

    c1_dev_srcs = [
        s
        for s in manifest["cohorts"]["C1"]
        if s["split"] == "dev_val" and s["role"] == "dev_src"
    ]
    q_ev_c12 = (dev_eval_seqs[:, 0] + dev_eval_seqs[:, 1]) & 3
    m_j_ev = q_ev_c12 == 0
    c1_pool_arms: dict[str, list[float]] = {
        "unpooled_joint_1shot_sampled512": [],
        "pooled_sign_template_sampled512": [],
        "pooled_sign_template_sampled32": [],
        "joint_1shot_exact_logits_ref": [],
    }
    c1_p_blocks: list[str] = []
    for sc in c1_dev_srcs:
        aid_1 = sc["arch_id"]
        wk = "Wplus" if sc["world_sign"] > 0 else "Wminus"
        rp = wp_raw[aid_1][wk]
        op_pkt = {
            "axes_sigs": rp["axes_sigs"].numpy(),
            "axes_uv": rp["axes_uv"].numpy(),
            "oneshot_exact_probs": rp["oneshot_exact_probs"].numpy(),
            "oneshot_sampled512_probs": rp["oneshot_sampled512_probs"].numpy(),
            "oneshot_sampled32_probs": rp["oneshot_sampled32_probs"].numpy(),
            "full_grid_sigs": rp["full_grid_sigs"].numpy(),
            "full_grid_uv_hat": rp["full_grid_uv_hat"].numpy(),
        }
        ax05 = predict_c1_surface_from_opaque_packet(
            "axes_only",
            op_pkt["axes_sigs"][0],
            float(op_pkt["axes_uv"][0, 0]),
            float(op_pkt["axes_uv"][0, 1]),
            0.5,
            0.5,
            op_pkt,
        )
        # Pooled inner product against `train_cal`-learned signed interaction template
        # (pools all 32 diagnostic prompts together, crushing 1/sqrt(16) per-prompt noise!)
        t_dir = inter_dirs[aid_1]  # shape (192, 8), learned strictly on train_cal!
        s512_hat = (
            1.0
            if float(np.sum((op_pkt["oneshot_sampled512_probs"] - ax05) * t_dir)) >= 0.0
            else -1.0
        )
        s32_hat = (
            1.0
            if float(np.sum((op_pkt["oneshot_sampled32_probs"] - ax05) * t_dir)) >= 0.0
            else -1.0
        )
        # Build pooled pseudo-oneshot packets using ONLY the pooled sign + `0.5 * t_dir`!
        pkt_p512 = {
            **op_pkt,
            "oneshot_exact_probs": np.clip(ax05 + 0.5 * s512_hat * t_dir, 1e-4, 1.0),
        }
        pkt_p32 = {
            **op_pkt,
            "oneshot_exact_probs": np.clip(ax05 + 0.5 * s32_hat * t_dir, 1e-4, 1.0),
        }

        mc1 = load_model("C1", sc)
        with torch.no_grad():
            pre1 = F.softmax(mc1(x_penc), dim=-1).cpu().numpy()
        uh1, vh1 = infer_c1_coords_data_driven(pre1, sm_c1, uvm_c1, we_c1)
        du_c = float(sc["target_u"]) - float(sc["u"])
        dv_c = float(sc["target_v"]) - float(sc["v"])
        utc1 = float(np.clip(uh1 + du_c, 0.0, 1.0))
        vtc1 = float(np.clip(vh1 + dv_c, 0.0, 1.0))
        gt1 = c1_target_probs(
            dev_eval_seqs,
            float(sc["target_u"]),
            float(sc["target_v"]),
            sc["world_sign"],
            sc["sib_id"],
        )
        psuf = sc["twin_cluster_id"].rsplit("_", 1)[-1]
        c1_p_blocks.append(f"c1_dev_{aid_1}_{psuf}")

        for ak1, mode1, pk1 in (
            ("unpooled_joint_1shot_sampled512", "joint_1shot_sampled512", op_pkt),
            ("pooled_sign_template_sampled512", "joint_1shot_exact_logits", pkt_p512),
            ("pooled_sign_template_sampled32", "joint_1shot_exact_logits", pkt_p32),
            ("joint_1shot_exact_logits_ref", "joint_1shot_exact_logits", op_pkt),
        ):
            pt1 = predict_c1_surface_from_opaque_packet(
                mode1, pre1, uh1, vh1, utc1, vtc1, pk1
            )
            em1 = apply_gauge_equivariant_native_head_edit(mc1, aid_1, x_penc, pt1)
            with torch.no_grad():
                ev1 = F.softmax(em1(x_eval_c12), dim=-1).cpu().numpy()
            c1_pool_arms[ak1].append(
                float(np.abs(ev1[m_j_ev, 1] - gt1[m_j_ev, 1]).mean())
            )

    p1b_c1_pooled_results = {
        ak1: cluster_bootstrap_ci(vals, c1_p_blocks, seed=202805 + i)
        for i, (ak1, vals) in enumerate(c1_pool_arms.items())
    }
    p1b_c1_pooled_results["tost_pooled512_vs_unpooled512_delta_0p02"] = (
        paired_cluster_tost(
            c1_pool_arms["pooled_sign_template_sampled512"],
            c1_pool_arms["unpooled_joint_1shot_sampled512"],
            c1_p_blocks,
            delta=0.02,
            higher_is_better=False,
        )
    )
    p1b_c1_pooled_results["tost_pooled512_vs_exact_logits_delta_0p02"] = (
        paired_cluster_tost(
            c1_pool_arms["pooled_sign_template_sampled512"],
            c1_pool_arms["joint_1shot_exact_logits_ref"],
            c1_p_blocks,
            delta=0.02,
            higher_is_better=False,
        )
    )

    p1_sec = round(time.perf_counter() - t_p1, 3)

    # =========================================================================
    # SUITE P2: DECODER & EDITING PARADIGM ABLATIONS ON C3 (~30K MLP + TF)
    # =========================================================================
    t_p2 = time.perf_counter()

    class RawCoordFiLMGatedResidualHyperdecoder(nn.Module):
        """Raw neuron-coordinate FiLM `(1 + tanh(gamma_l(z))) * W_src + gate * U V^T`."""

        def __init__(
            self, template_model: nn.Module, z_dim: int = 4, rank: int = 8
        ) -> None:
            super().__init__()
            self.base_dec = SharedBlockDiagSkipHyperdecoder(
                template_model, z_dim=z_dim, rank=rank, trunk_hidden=96
            )
            self.n_params = count_unique_params(template_model)
            self.film_gamma = nn.Sequential(
                nn.Linear(z_dim, 64),
                nn.SiLU(),
                nn.Linear(64, self.n_params),
            )
            nn.init.zeros_(self.film_gamma[-1].weight)
            nn.init.zeros_(self.film_gamma[-1].bias)
            self.gate = nn.Sequential(nn.Linear(z_dim, 32), nn.SiLU(), nn.Linear(32, 1))

        def forward_edit(
            self, flat_src: torch.Tensor, z: torch.Tensor, z_zero: torch.Tensor
        ) -> torch.Tensor:
            gam = torch.tanh(self.film_gamma(z)) - torch.tanh(self.film_gamma(z_zero))
            g = torch.sigmoid(self.gate(z))
            delta = self.base_dec.predict_delta(z_zero, z)
            return flat_src * (1.0 + 0.25 * gam) + g * delta

    class GaugeSafeLayerScalarGatedHyperdecoder(nn.Module):
        """Permutation/rotation-safe per-tensor scalar FiLM + gated diag-skip residual."""

        def __init__(
            self, template_model: nn.Module, z_dim: int = 4, rank: int = 8
        ) -> None:
            super().__init__()
            self.base_dec = SharedBlockDiagSkipHyperdecoder(
                template_model, z_dim=z_dim, rank=rank, trunk_hidden=96
            )
            self.specs = [(p.numel(),) for _, p in template_model.named_parameters()]
            n_t = len(self.specs)
            self.layer_film = nn.Sequential(
                nn.Linear(z_dim, 48), nn.SiLU(), nn.Linear(48, 2 * n_t)
            )
            nn.init.zeros_(self.layer_film[-1].weight)
            nn.init.zeros_(self.layer_film[-1].bias)

        def forward_edit(
            self, flat_src: torch.Tensor, z: torch.Tensor, z_zero: torch.Tensor
        ) -> torch.Tensor:
            raw_delta = self.base_dec.predict_delta(z_zero, z)
            ab = self.layer_film(z) - self.layer_film(z_zero)
            n_t = len(self.specs)
            scales = 0.20 * torch.tanh(ab[:, :n_t])
            gates = 1.0 + 0.50 * torch.tanh(ab[:, n_t:])
            chunks = []
            off = 0
            for idx, (numel,) in enumerate(self.specs):
                src_c = flat_src[:, off : off + numel]
                d_c = raw_delta[:, off : off + numel]
                chunks.append(
                    src_c * (1.0 + scales[:, idx : idx + 1])
                    + gates[:, idx : idx + 1] * d_c
                )
                off += numel
            return torch.cat(chunks, dim=1)

    x_gram32 = x_penc[:32]
    p2_c3_results: dict[str, Any] = {}
    for aid in ("c_mlp_30k", "c_tf_30k"):
        cal_s = [
            s
            for s in manifest["cohorts"]["C3"]
            if s["split"] == "train_cal" and s["arch_id"] == aid
        ]
        dev_s = [
            s
            for s in manifest["cohorts"]["C3"]
            if s["split"] == "dev_val" and s["arch_id"] == aid
        ]

        cal_b_flat, cal_e_probs_cal, cal_z_true = [], [], []
        enc_feats_cal: dict[str, list[np.ndarray]] = {
            "prob_only": [],
            "prob_plus_logit": [],
            "output_plus_gram_cka": [],
            "hybrid_balanced_weight_plus_probe": [],
            "hybrid_raw_unbalanced_svd_plus_probe": [],
        }
        cal_penc_deltas: list[np.ndarray] = []

        for s in cal_s:
            mb, me = load_c3_base_and_edited(s)
            cal_b_flat.append(flatten_state_params(mb))
            with torch.no_grad():
                pe_cal = F.softmax(me(x_cal_sub), dim=-1)
                pb_enc = F.softmax(mb(x_penc), dim=-1).cpu().numpy()
                pe_enc = F.softmax(me(x_penc), dim=-1).cpu().numpy()
            cal_e_probs_cal.append(pe_cal)
            cal_penc_deltas.append(pe_enc - pb_enc)
            cal_z_true.append(
                [
                    float(s["gain_alpha"]),
                    float(s["route_u"]),
                    float(s["route_v"]),
                    1.0,
                ]
            )
            f_pb_b, f_pl_b = extract_prob_and_logit_features(mb, x_penc)
            f_pb_e, f_pl_e = extract_prob_and_logit_features(me, x_penc)
            g_b = extract_layer_gram_cka_features(mb, x_gram32)
            g_e = extract_layer_gram_cka_features(me, x_gram32)
            wb_bal = extract_weight_graph_spectral_features(mb, True)
            we_bal = extract_weight_graph_spectral_features(me, True)
            wb_raw = extract_weight_graph_spectral_features(mb, False)
            we_raw = extract_weight_graph_spectral_features(me, False)

            enc_feats_cal["prob_only"].append(f_pb_e - f_pb_b)
            enc_feats_cal["prob_plus_logit"].append(f_pl_e - f_pl_b)
            enc_feats_cal["output_plus_gram_cka"].append(
                np.concatenate([f_pb_e - f_pb_b, 0.25 * (g_e - g_b)], axis=0)
            )
            enc_feats_cal["hybrid_balanced_weight_plus_probe"].append(
                np.concatenate([f_pb_e - f_pb_b, 0.5 * (we_bal - wb_bal)], axis=0)
            )
            enc_feats_cal["hybrid_raw_unbalanced_svd_plus_probe"].append(
                np.concatenate([f_pb_e - f_pb_b, 0.5 * (we_raw - wb_raw)], axis=0)
            )

        y_z_cal = np.array(cal_z_true, dtype=np.float32)
        y_z_mean = y_z_cal.mean(axis=0, keepdims=True)
        enc_models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ek, flist in enc_feats_cal.items():
            x_mat = np.stack(flist, axis=0)
            xm = x_mat.mean(axis=0, keepdims=True)
            xc = x_mat - xm
            w_r = np.linalg.solve(
                xc.T @ xc + 2.0 * np.eye(xc.shape[1]),
                xc.T @ (y_z_cal - y_z_mean),
            ).astype(np.float32)
            enc_models[ek] = (xm, w_r)

        # Fit neural hyperdecoders on `train_cal` (inferred `prob_plus_logit` z_hat):
        xm_pl, wr_pl = enc_models["prob_plus_logit"]
        z_in_cal = torch.from_numpy(
            y_z_mean + (np.stack(enc_feats_cal["prob_plus_logit"], axis=0) - xm_pl) @ wr_pl
        ).float().to(device)
        z_zero_1 = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
        b_flat_st = torch.stack(cal_b_flat, dim=0)
        pe_cal_st = torch.stack(cal_e_probs_cal, dim=0)

        tmpl = build_c_arch(aid).to(device)
        dec_gb = GlobalBasisHyperdecoder(
            count_unique_params(tmpl), z_dim=4, rank=24, hidden_dim=96
        ).to(device)
        dec_uv = PerLayerFactorizedHyperdecoder(tmpl, z_dim=4, rank=8, hidden_dim=96).to(
            device
        )
        dec_sb = SharedBlockDiagSkipHyperdecoder(
            tmpl, z_dim=4, rank=8, trunk_hidden=96
        ).to(device)
        dec_raw_film = RawCoordFiLMGatedResidualHyperdecoder(
            tmpl, z_dim=4, rank=8
        ).to(device)
        dec_safe_film = GaugeSafeLayerScalarGatedHyperdecoder(
            tmpl, z_dim=4, rank=8
        ).to(device)

        for d_mod, is_film in (
            (dec_gb, False),
            (dec_uv, False),
            (dec_sb, False),
            (dec_raw_film, True),
            (dec_safe_film, True),
        ):
            opt_d = torch.optim.AdamW(d_mod.parameters(), lr=2.5e-3, weight_decay=1e-4)
            g_d = torch.Generator(device=device).manual_seed(202685)
            for _ in range(130):
                p_i = torch.randperm(len(cal_s), generator=g_d, device=device)[:16]
                r_i = torch.randperm(x_cal_sub.shape[0], generator=g_d, device=device)[
                    :256
                ]
                xb = x_cal_sub[r_i]
                zb = z_in_cal[p_i]
                z0 = z_zero_1.expand(zb.shape[0], -1)
                if is_film:
                    fl_e = d_mod.forward_edit(b_flat_st[p_i], zb, z0)
                else:
                    fl_e = b_flat_st[p_i] + d_mod.predict_delta(z0, zb)
                ls = torch.tensor(0.0, device=device)
                for j_k, s_k in enumerate(p_i.tolist()):
                    lg = functional_forward_flat_params(tmpl, fl_e[j_k], xb)
                    ls = ls - (pe_cal_st[s_k, r_i] * F.log_softmax(lg, dim=-1)).sum(
                        -1
                    ).mean()
                ls = ls / float(len(p_i))
                opt_d.zero_grad(set_to_none=True)
                ls.backward()
                opt_d.step()
            d_mod.eval()

        # Closed-Form RBF-KRR Functional-Subspace Native Compiler (`cal_penc_deltas`)
        cal_deltas_np = np.stack(cal_penc_deltas, axis=0)  # (48, 192, 8)
        z_cal_pl_np = z_in_cal.detach().cpu().numpy()

        # Score all Encoder + Decoder/Editing paradigms on `dev_val`!
        base_cls = [s["base_lineage_cluster_id"] for s in dev_s]
        enc_z_mse: dict[str, list[float]] = {k: [] for k in enc_models}
        dec_maes: dict[str, list[float]] = {
            "global_basis_r24_regime_e": [],
            "per_layer_uv_r8_regime_e": [],
            "shared_block_diag_skip_r8_regime_e": [],
            "raw_coord_film_gated_residual_regime_e": [],
            "gauge_safe_layer_scalar_gated_skip_regime_e": [],
            "closed_form_krr_native_prob_only_regime_e": [],
            "closed_form_krr_native_prob_plus_logit_regime_e": [],
            "closed_form_krr_native_output_plus_gram_regime_e": [],
            "closed_form_krr_native_hybrid_balanced_weight_probe_regime_e": [],
            "direct_192_merged_lora_r4": [],
            "direct_192_full_adamw": [],
        }

        for s in dev_s:
            mb, me = load_c3_base_and_edited(s)
            fl_b = flatten_state_params(mb).unsqueeze(0)
            zt = np.array(
                [
                    float(s["gain_alpha"]),
                    float(s["route_u"]),
                    float(s["route_v"]),
                    1.0,
                ],
                dtype=np.float32,
            )
            with torch.no_grad():
                pgt_ev = F.softmax(me(x_eval_c12), dim=-1).cpu().numpy()
                pb_penc = F.softmax(mb(x_penc), dim=-1).cpu().numpy()
                p_ad192 = F.softmax(me(x_ad192), dim=-1)

            f_pb_b, f_pl_b = extract_prob_and_logit_features(mb, x_penc)
            f_pb_e, f_pl_e = extract_prob_and_logit_features(me, x_penc)
            g_b = extract_layer_gram_cka_features(mb, x_gram32)
            g_e = extract_layer_gram_cka_features(me, x_gram32)
            wb_bal = extract_weight_graph_spectral_features(mb, True)
            we_bal = extract_weight_graph_spectral_features(me, True)
            wb_raw = extract_weight_graph_spectral_features(mb, False)
            we_raw = extract_weight_graph_spectral_features(me, False)

            dev_f_map = {
                "prob_only": f_pb_e - f_pb_b,
                "prob_plus_logit": f_pl_e - f_pl_b,
                "output_plus_gram_cka": np.concatenate(
                    [f_pb_e - f_pb_b, 0.25 * (g_e - g_b)], axis=0
                ),
                "hybrid_balanced_weight_plus_probe": np.concatenate(
                    [f_pb_e - f_pb_b, 0.5 * (we_bal - wb_bal)], axis=0
                ),
                "hybrid_raw_unbalanced_svd_plus_probe": np.concatenate(
                    [f_pb_e - f_pb_b, 0.5 * (we_raw - wb_raw)], axis=0
                ),
            }
            z_hats: dict[str, np.ndarray] = {}
            for ek, fv in dev_f_map.items():
                xm, wr = enc_models[ek]
                zh = (y_z_mean + (fv.reshape(1, -1) - xm) @ wr)[0].astype(np.float32)
                z_hats[ek] = zh
                enc_z_mse[ek].append(float(np.mean((zh[:3] - zt[:3]) ** 2)))

            z_pl_t = torch.from_numpy(z_hats["prob_plus_logit"]).unsqueeze(0).to(device)
            with torch.no_grad():
                for dkey, d_m, is_f in (
                    ("global_basis_r24_regime_e", dec_gb, False),
                    ("per_layer_uv_r8_regime_e", dec_uv, False),
                    ("shared_block_diag_skip_r8_regime_e", dec_sb, False),
                    ("raw_coord_film_gated_residual_regime_e", dec_raw_film, True),
                    (
                        "gauge_safe_layer_scalar_gated_skip_regime_e",
                        dec_safe_film,
                        True,
                    ),
                ):
                    fl_o = (
                        d_m.forward_edit(fl_b, z_pl_t, z_zero_1)[0]
                        if is_f
                        else (fl_b + d_m.predict_delta(z_zero_1, z_pl_t))[0]
                    )
                    m_o = load_flat_params_into_fresh_model(aid, fl_o, device=device)
                    po = F.softmax(m_o(x_eval_c12), dim=-1).cpu().numpy()
                    dec_maes[dkey].append(float(np.abs(po - pgt_ev).mean()))

            # Closed-Form RBF-KRR Native Compiler across all 4 encoder feature types!
            for ek_krr, dkey_krr in (
                ("prob_only", "closed_form_krr_native_prob_only_regime_e"),
                ("prob_plus_logit", "closed_form_krr_native_prob_plus_logit_regime_e"),
                (
                    "output_plus_gram_cka",
                    "closed_form_krr_native_output_plus_gram_regime_e",
                ),
                (
                    "hybrid_balanced_weight_plus_probe",
                    "closed_form_krr_native_hybrid_balanced_weight_probe_regime_e",
                ),
            ):
                zh_k = z_hats[ek_krr]
                d2 = np.sum((z_cal_pl_np - zh_k[None, :]) ** 2, axis=1)
                wk = np.exp(-d2 / (2.0 * 0.45 * 0.45)) + 1e-6
                wk /= wk.sum()
                pred_dp = np.tensordot(wk, cal_deltas_np, axes=(0, 0))
                ptgt_krr = np.clip(pb_penc + pred_dp, 1e-4, 1.0)
                ptgt_krr /= ptgt_krr.sum(axis=1, keepdims=True)
                mk = apply_gauge_equivariant_native_head_edit(
                    mb, aid, x_penc, ptgt_krr, ridge=0.15
                )
                with torch.no_grad():
                    pk = F.softmax(mk(x_eval_c12), dim=-1).cpu().numpy()
                dec_maes[dkey_krr].append(float(np.abs(pk - pgt_ev).mean()))

            mlr, _ = run_direct_subject_edit_baseline(
                mb, aid, x_ad192, p_ad192, mode="merged_lora", steps=40
            )
            mad, _ = run_direct_subject_edit_baseline(
                mb, aid, x_ad192, p_ad192, mode="adamw_full", steps=40
            )
            with torch.no_grad():
                plr = F.softmax(mlr(x_eval_c12), dim=-1).cpu().numpy()
                pad = F.softmax(mad(x_eval_c12), dim=-1).cpu().numpy()
            dec_maes["direct_192_merged_lora_r4"].append(
                float(np.abs(plr - pgt_ev).mean())
            )
            dec_maes["direct_192_full_adamw"].append(
                float(np.abs(pad - pgt_ev).mean())
            )

        p2_c3_results[aid] = {
            "decoder_parameter_footprints": {
                "global_basis_r24": count_unique_params(dec_gb),
                "per_layer_uv_r8": count_unique_params(dec_uv),
                "shared_block_diag_skip_r8": count_unique_params(dec_sb),
                "raw_coord_film_gated_residual_r8": count_unique_params(dec_raw_film),
                "gauge_safe_layer_scalar_gated_skip_r8": count_unique_params(
                    dec_safe_film
                ),
                "closed_form_rbf_krr_native_compiler_learned_params": 0,
            },
            "encoder_paradigms_z_mse": {
                k: cluster_bootstrap_ci(v, base_cls, seed=202810 + i)
                for i, (k, v) in enumerate(enc_z_mse.items())
            },
            "decoder_and_editing_paradigms_prob_mae": {
                k: cluster_bootstrap_ci(v, base_cls, seed=202830 + i)
                for i, (k, v) in enumerate(dec_maes.items())
            },
            "tost_closed_form_krr_pl_vs_shared_block_delta_0p02": paired_cluster_tost(
                dec_maes["closed_form_krr_native_prob_plus_logit_regime_e"],
                dec_maes["shared_block_diag_skip_r8_regime_e"],
                base_cls,
                delta=0.02,
                higher_is_better=False,
            ),
            "tost_gauge_safe_film_vs_raw_coord_film_delta_0p02": paired_cluster_tost(
                dec_maes["gauge_safe_layer_scalar_gated_skip_regime_e"],
                dec_maes["raw_coord_film_gated_residual_regime_e"],
                base_cls,
                delta=0.02,
                higher_is_better=False,
            ),
        }

    p2_sec = round(time.perf_counter() - t_p2, 3)

    # =========================================================================
    # SUITE P3: POST-FREEZE OPTIMIZATION PARADIGMS ON C5B (Grid vs Latent-Adam vs Latent-GN)
    # =========================================================================
    t_p3 = time.perf_counter()
    c5_cal = [s for s in manifest["cohorts"]["C5"] if s["split"] == "train_cal"]
    c5_dev_srcs = [
        s
        for s in manifest["cohorts"]["C5"]
        if s["split"] == "dev_val" and s["role"] == "edit_source"
    ]
    x_c5_penc = torch.from_numpy(c5_pools["P_enc_seqs"]).long().to(device)
    c5_popt_np = c5_pools["P_opt_dev_seqs"]
    c5_pval_np = c5_pools["P_val_dev_seqs"]
    c5_eval_np = c5_pools["D_eval_dev_seqs"]
    x_c5_popt = torch.from_numpy(c5_popt_np).long().to(device)
    x_c5_pval = torch.from_numpy(c5_pval_np).long().to(device)
    x_c5_eval = torch.from_numpy(c5_eval_np).long().to(device)

    c5_cal_sigs, c5_cal_coords = [], []
    for s in c5_cal:
        m5 = load_model("C5", s)
        with torch.no_grad():
            c5_cal_sigs.append(
                F.softmax(m5(x_c5_penc), dim=-1).cpu().numpy().reshape(-1)
            )
        c5_cal_coords.append([float(s["clarify_pref"]), float(s["concise_pref"])])

    c5_sig_mat = np.stack(c5_cal_sigs, axis=0)
    c5_crd_mat = np.array(c5_cal_coords, dtype=np.float32)
    c5_sm = c5_sig_mat.mean(axis=0, keepdims=True)
    c5_cm = c5_crd_mat.mean(axis=0, keepdims=True)
    xc5 = c5_sig_mat - c5_sm
    w_c5_e = np.linalg.solve(
        xc5.T @ xc5 + 1.0 * np.eye(xc5.shape[1]), xc5.T @ (c5_crd_mat - c5_cm)
    ).astype(np.float32)
    _, _, vt5 = np.linalg.svd(xc5, full_matrices=False)
    pca4_vt = vt5[:4].astype(np.float32)
    z_pca4_cal = xc5 @ pca4_vt.T
    z_pca4_aug = np.concatenate(
        [z_pca4_cal, np.ones((z_pca4_cal.shape[0], 1), dtype=np.float32)], axis=1
    )
    w_pca4_g = np.linalg.solve(
        z_pca4_aug.T @ z_pca4_aug + 0.5 * np.eye(5), z_pca4_aug.T @ c5_sig_mat
    ).astype(np.float32)

    c5_pgen = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 192 * 8)).to(
        device
    )
    opt_g5 = torch.optim.AdamW(c5_pgen.parameters(), lr=4e-3, weight_decay=1e-4)
    z5_t = torch.from_numpy(c5_crd_mat).to(device)
    y5_t = torch.from_numpy(c5_sig_mat).float().to(device).reshape(-1, 192, 8)
    for _ in range(250):
        lg5 = c5_pgen(z5_t).reshape(-1, 192, 8)
        l5 = -(y5_t * F.log_softmax(lg5, dim=-1)).sum(-1).mean()
        opt_g5.zero_grad(set_to_none=True)
        l5.backward()
        opt_g5.step()
    c5_pgen.eval()

    def krr_c5_surface(z2: np.ndarray, bw: float = 0.28) -> np.ndarray:
        d2 = np.sum((c5_crd_mat - z2[None, :]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * bw * bw)) + 1e-6
        w /= w.sum()
        return (w @ c5_sig_mat).reshape(192, 8).astype(np.float32)

    def muat_c5_surface(z2: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return (
                F.softmax(
                    c5_pgen(
                        torch.from_numpy(z2.astype(np.float32)).unsqueeze(0).to(device)
                    ).reshape(192, 8),
                    dim=-1,
                )
                .cpu()
                .numpy()
            )

    def pca4_c5_surface(z4: np.ndarray) -> np.ndarray:
        return (np.append(z4.astype(np.float32), 1.0) @ w_pca4_g).reshape(192, 8)

    ow_ref = (2.5, 1.5, 0.25)

    def run_chart_optimizer(
        sm: nn.Module,
        aid: str,
        spr: np.ndarray,
        z0: np.ndarray,
        surf_fn: Any,
        opt_kind: str,
        bounds: tuple[float, float] | None = (0.05, 0.95),
    ) -> nn.Module:
        """Matched 32-candidate/step post-freeze search (`Grid` vs `Latent-Adam` vs `Latent-GN`)."""
        with torch.no_grad():
            sp_opt = F.softmax(sm(x_c5_popt), dim=-1).cpu().numpy()
            sp_val = F.softmax(sm(x_c5_pval), dim=-1).cpu().numpy()
        p0 = surf_fn(z0)
        best_u = -1e9
        best_m = sm

        def eval_z_cand(zc: np.ndarray) -> tuple[float, np.ndarray, nn.Module, bool]:
            pc = surf_fn(zc)
            pt = np.clip(spr + (pc - p0), 1e-4, 1.0)
            pt /= pt.sum(axis=1, keepdims=True)
            cm = apply_gauge_equivariant_native_head_edit(
                sm, aid, x_c5_penc, pt, ridge=0.40
            )
            with torch.no_grad():
                cp_o = F.softmax(cm(x_c5_popt), dim=-1).cpu().numpy()
                cp_v = F.softmax(cm(x_c5_pval), dim=-1).cpu().numpy()
            sf = score_c5_rubric_surrogate(cp_o, c5_popt_np, sp_opt, ow_ref)
            sv = score_c5_rubric_surrogate(cp_v, c5_pval_np, sp_val, ow_ref)
            ok = (
                sv["present_fact_prob_drop"] <= 0.035
                and sv["unnecessary_ask_prob_increase"] <= 0.035
            )
            # Augmented Lagrangian penalized utility for continuous optimizers
            pen_u = (
                sf["utility"]
                - 4.0 * max(0.0, sf["present_fact_prob_drop"] - 0.025)
                - 4.0 * max(0.0, sf["unnecessary_ask_prob_increase"] - 0.025)
            )
            return pen_u, cp_o.reshape(-1), cm, ok and (sf["utility"] > best_u)

        dim_z = z0.shape[0]
        if opt_kind == "grid32":
            for cc in np.linspace(0.20, 0.92, 8):
                for lc in np.linspace(0.28, 0.92, 4):
                    zc = z0.copy()
                    zc[0], zc[1] = cc, lc
                    pu, _, cm, take = eval_z_cand(zc)
                    if take:
                        best_u = pu
                        best_m = cm
        elif opt_kind == "latent_adam32":
            # 10 iterations x (center + 2 coord finite-diff) = 30 <= 32 evals!
            zc = z0.copy()
            m_adam = np.zeros_like(zc)
            v_adam = np.zeros_like(zc)
            eps_fd = 0.06
            lr_z = 0.12
            for step_i in range(1, 11):
                u_c, _, cm_c, take_c = eval_z_cand(zc)
                if take_c:
                    best_u = u_c
                    best_m = cm_c
                grad = np.zeros_like(zc)
                for d_i in range(min(2, dim_z)):
                    zp = zc.copy()
                    zp[d_i] += eps_fd
                    if bounds is not None:
                        zp = np.clip(zp, bounds[0], bounds[1])
                    up, _, cmp_m, take_p = eval_z_cand(zp)
                    if take_p:
                        best_u = up
                        best_m = cmp_m
                    grad[d_i] = (up - u_c) / max(abs(zp[d_i] - zc[d_i]), 1e-4)
                m_adam = 0.8 * m_adam + 0.2 * grad
                v_adam = 0.9 * v_adam + 0.1 * (grad * grad)
                mh = m_adam / (1.0 - 0.8**step_i)
                vh = v_adam / (1.0 - 0.9**step_i)
                zc = zc + lr_z * mh / (np.sqrt(vh) + 1e-4)
                if bounds is not None:
                    zc = np.clip(zc, bounds[0], bounds[1])
        elif opt_kind == "latent_gauss_newton32":
            # Pullback metric G(z) = J_P(z)^T J_P(z) + lambda I trust-region ascent
            # 6 GN outer steps x (1 + min(4, dim_z)) <= 30 <= 32 total subject evals!
            zc = z0.copy()
            n_outer = 6 if dim_z <= 4 else 5
            eps_gn = 0.08 if bounds is not None else 0.25
            for _ in range(n_outer):
                u_c, p_c, cm_c, take_c = eval_z_cand(zc)
                if take_c:
                    best_u = u_c
                    best_m = cm_c
                k_act = min(4, dim_z)
                jac_p = np.zeros((p_c.shape[0], k_act), dtype=np.float32)
                grad_u = np.zeros(k_act, dtype=np.float32)
                for d_i in range(k_act):
                    zp = zc.copy()
                    zp[d_i] += eps_gn
                    if bounds is not None:
                        zp = np.clip(zp, bounds[0], bounds[1])
                    step_d = max(abs(zp[d_i] - zc[d_i]), 1e-4)
                    up, pp, cmp_m, take_p = eval_z_cand(zp)
                    if take_p:
                        best_u = up
                        best_m = cmp_m
                    jac_p[:, d_i] = (pp - p_c) / step_d
                    grad_u[d_i] = (up - u_c) / step_d
                g_metric = jac_p.T @ jac_p / 64.0 + 0.35 * np.eye(
                    k_act, dtype=np.float32
                )
                nat_step = np.linalg.solve(g_metric, grad_u)
                step_norm = float(np.linalg.norm(nat_step))
                if step_norm > 0.35:
                    nat_step = nat_step * (0.35 / step_norm)
                zc[:k_act] = zc[:k_act] + 0.55 * nat_step
                if bounds is not None:
                    zc = np.clip(zc, bounds[0], bounds[1])
        else:
            raise ValueError(f"Unknown opt_kind: {opt_kind}")
        return best_m

    c5_cls = [s["twin_cluster_id"] for s in c5_dev_srcs]
    p3_arms: dict[str, dict[str, list[float]]] = {
        k: {"u": [], "feas": []}
        for k in (
            "muat_z_grid32",
            "muat_z_latent_adam32",
            "muat_z_latent_gauss_newton32",
            "krr_z_grid32",
            "krr_z_latent_gauss_newton32",
            "pca4_z_latent_gauss_newton32",
            "direct_utility_merged_lora32",
        )
    }

    for s in c5_dev_srcs:
        ms = load_model("C5", s)
        with torch.no_grad():
            pre = F.softmax(ms(x_c5_penc), dim=-1).cpu().numpy()
            sev = F.softmax(ms(x_c5_eval), dim=-1).cpu().numpy()
        z2_0 = (
            (c5_cm + (pre.reshape(1, -1) - c5_sm) @ w_c5_e)[0]
            .clip(0.05, 0.95)
            .astype(np.float32)
        )
        z4_0 = ((pre.reshape(1, -1) - c5_sm) @ pca4_vt.T)[0].astype(np.float32)
        u0 = score_c5_rubric_surrogate(sev, c5_eval_np, sev, ow_ref)["utility"]

        cand_models = {
            "muat_z_grid32": run_chart_optimizer(
                ms, s["arch_id"], pre, z2_0, muat_c5_surface, "grid32"
            ),
            "muat_z_latent_adam32": run_chart_optimizer(
                ms, s["arch_id"], pre, z2_0, muat_c5_surface, "latent_adam32"
            ),
            "muat_z_latent_gauss_newton32": run_chart_optimizer(
                ms, s["arch_id"], pre, z2_0, muat_c5_surface, "latent_gauss_newton32"
            ),
            "krr_z_grid32": run_chart_optimizer(
                ms, s["arch_id"], pre, z2_0, krr_c5_surface, "grid32"
            ),
            "krr_z_latent_gauss_newton32": run_chart_optimizer(
                ms,
                s["arch_id"],
                pre,
                z2_0,
                krr_c5_surface,
                "latent_gauss_newton32",
            ),
            "pca4_z_latent_gauss_newton32": run_chart_optimizer(
                ms,
                s["arch_id"],
                pre,
                z4_0,
                pca4_c5_surface,
                "latent_gauss_newton32",
                bounds=None,
            ),
            "direct_utility_merged_lora32": run_c5_direct_utility_merged_lora(
                ms,
                s["arch_id"],
                x_c5_popt,
                c5_popt_np,
                x_c5_pval,
                c5_pval_np,
                ow_ref,
                steps=32,
            ),
        }
        for ak, cm_a in cand_models.items():
            with torch.no_grad():
                eva = F.softmax(cm_a(x_c5_eval), dim=-1).cpu().numpy()
            sca = score_c5_rubric_surrogate(eva, c5_eval_np, sev, ow_ref)
            p3_arms[ak]["u"].append(sca["utility"] - u0)
            p3_arms[ak]["feas"].append(
                1.0
                if (
                    sca["present_fact_prob_drop"] <= 0.03
                    and sca["unnecessary_ask_prob_increase"] <= 0.03
                    and sca["delta_length"] <= 0.05
                )
                else 0.0
            )

    p3_c5_results = {
        "arms": {
            ak: {
                "net_utility_gain": cluster_bootstrap_ci(
                    av["u"], c5_cls, seed=202860 + i
                ),
                "all_protected_constraints_satisfied_rate": round(
                    float(np.mean(av["feas"])), 6
                ),
            }
            for i, (ak, av) in enumerate(p3_arms.items())
        },
        "tost_krr_gn_vs_direct_lora_delta_0p03": paired_cluster_tost(
            p3_arms["krr_z_latent_gauss_newton32"]["u"],
            p3_arms["direct_utility_merged_lora32"]["u"],
            c5_cls,
            delta=0.03,
            higher_is_better=True,
        ),
        "tost_pca4_gn_vs_direct_lora_delta_0p03": paired_cluster_tost(
            p3_arms["pca4_z_latent_gauss_newton32"]["u"],
            p3_arms["direct_utility_merged_lora32"]["u"],
            c5_cls,
            delta=0.03,
            higher_is_better=True,
        ),
    }
    p3_sec = round(time.perf_counter() - t_p3, 3)

    # =========================================================================
    # SUITE P4: PROBING & INTERNAL SKETCH PARADIGMS (C4 Mechanistic Twins 1024B)
    # =========================================================================
    t_p4 = time.perf_counter()
    c4_cal = [s for s in manifest["cohorts"]["C4"] if s["split"] == "train_cal"]
    c4_dev = [s for s in manifest["cohorts"]["C4"] if s["split"] == "dev_val"]
    x_c4_p192 = torch.from_numpy(
        c12_index_to_sequences(popt_sub["p_opt_512_interleaved_ids"][:192])
    ).long().to(device)
    x_c4_d32 = x_penc[:32]
    x_c4_ext = x_penc[32:160]
    c4_eval_seqs = deterministic_hash_subsample_seqs(
        dev_eval_seqs, 512, "c4_eval_hash_v2"
    )
    x_c4_eval = torch.from_numpy(c4_eval_seqs).long().to(device)

    def build_c4_paradigm_feature_vec(
        p_kind: str, mt: C4MechanisticTwinMLP, seed_val: int
    ) -> np.ndarray:
        """Fixed 510-slot feature vector (`1024 B` cap parity!) across 6 paradigms."""
        # Exact 1 + 160 + 349 = 510 slots matching `PromptConditionedC4Predictor(1024)`!
        pb_bb, _ = extract_c4_arm_sketch_bytes(
            "blackbox_io_equal_call_matched",
            mt,
            x_c4_p192,
            x_c4_d32,
            1024,
            x_extra_clean=x_c4_ext,
            rng_seed=seed_val,
        )
        v_bb = deserialize_c4_sketch_bytes(pb_bb, 1024)  # (510,)
        if p_kind == "equal_call_blackbox_io_320":
            return v_bb

        pb_mu, _ = extract_c4_arm_sketch_bytes(
            "muat_order1_and_order2_sketch",
            mt,
            x_c4_p192,
            x_c4_d32,
            1024,
            x_extra_clean=x_c4_ext,
            rng_seed=seed_val,
        )
        v_mu = deserialize_c4_sketch_bytes(pb_mu, 1024)
        if p_kind == "muat_active_order1_order2_lottery":
            return v_mu

        out = v_bb.copy()
        if p_kind == "prob_plus_subthreshold_logit_192":
            _, pl_vec = extract_prob_and_logit_features(mt, x_c4_p192[:40])
            sl = pl_vec[:349]
            out[161 : 161 + sl.shape[0]] = sl
            return out
        if p_kind == "passive_layer_gram_cka_192_zero_knockouts":
            g_vec = extract_layer_gram_cka_features(mt, x_c4_d32)[:349]
            out[161 : 161 + g_vec.shape[0]] = g_vec
            return out
        if p_kind == "raw_unbalanced_weight_svd_plus_probe":
            w_raw = extract_weight_graph_spectral_features(mt, False)
            out[161:] = 0.0
            out[161 : 161 + w_raw.shape[0]] = w_raw
            return out
        if p_kind == "balanced_rescaling_invariant_weight_graph_plus_probe":
            w_bal = extract_weight_graph_spectral_features(mt, True)
            out[161:] = 0.0
            out[161 : 161 + w_bal.shape[0]] = w_bal
            return out
        if p_kind == "hybrid_muat_causal_plus_gram_plus_balanced_weight":
            g_vec = extract_layer_gram_cka_features(mt, x_c4_d32)[:120]
            w_bal = extract_weight_graph_spectral_features(mt, True)[:72]
            out = v_mu.copy()
            # Keep first 157 MUAT causal order-1/2 slots + 120 Gram + 72 balanced weight!
            out[161 + 157 : 161 + 157 + g_vec.shape[0]] = g_vec
            out[161 + 157 + 120 : 161 + 157 + 120 + w_bal.shape[0]] = w_bal
            return out
        raise ValueError(f"Unknown C4 paradigm: {p_kind}")

    c4_cal_ms = [load_model("C4", s) for s in c4_cal]
    c4_dev_ms = [load_model("C4", s) for s in c4_dev]
    c4_cal_t = [
        evaluate_c4_unseen_perturbation_suite(m, x_c4_d32, x_c4_eval)[
            "per_prompt_unseen_24d"
        ]
        for m in c4_cal_ms
    ]
    c4_dev_t = [
        evaluate_c4_unseen_perturbation_suite(m, x_c4_d32, x_c4_eval)[
            "per_prompt_unseen_24d"
        ]
        for m in c4_dev_ms
    ]

    c4_paradigms = (
        "equal_call_blackbox_io_320",
        "prob_plus_subthreshold_logit_192",
        "passive_layer_gram_cka_192_zero_knockouts",
        "raw_unbalanced_weight_svd_plus_probe",
        "balanced_rescaling_invariant_weight_graph_plus_probe",
        "muat_active_order1_order2_lottery",
        "hybrid_muat_causal_plus_gram_plus_balanced_weight",
    )
    p4_c4_results: dict[str, Any] = {}
    c4_all_cls = [s["twin_cluster_id"] for s in c4_dev]
    c4_ex_cls = [
        s["twin_cluster_id"] for s in c4_dev if s["stratum"] == "exact_analytic"
    ]
    c4_by_kind_maes: dict[str, list[float]] = {}

    for i_p, pk in enumerate(c4_paradigms):
        cal_vecs = [
            build_c4_paradigm_feature_vec(
                pk,
                m,
                int(hashlib.sha256(s["opaque_id"].encode("ascii")).hexdigest()[:8], 16),
            )
            for s, m in zip(c4_cal, c4_cal_ms, strict=True)
        ]
        pred = PromptConditionedC4Predictor(byte_cap=1024, ridge=2.0)
        pred.fit(cal_vecs, c4_eval_seqs, c4_cal_t)

        all_m, ex_m, hydra_m, mod_m = [], [], [], []
        for s, m, yt in zip(c4_dev, c4_dev_ms, c4_dev_t, strict=True):
            sv = int(hashlib.sha256(s["opaque_id"].encode("ascii")).hexdigest()[:8], 16)
            fv = build_c4_paradigm_feature_vec(pk, m, sv)
            yh = pred.predict_per_prompt(fv, c4_eval_seqs)
            err = float(np.abs(yh - yt).mean())
            all_m.append(err)
            if s["stratum"] == "exact_analytic":
                ex_m.append(err)
            if s["pair_kind"] == "4B_hydra_2_vs_3":
                hydra_m.append(err)
            elif s["pair_kind"] == "4C_modadd_fourier_vs_piecewise":
                mod_m.append(err)

        c4_by_kind_maes[pk] = all_m
        p4_c4_results[pk] = {
            "overall_per_prompt_mae": cluster_bootstrap_ci(
                all_m, c4_all_cls, seed=202880 + i_p
            ),
            "exact_analytic_0_discrepancy_mae": cluster_bootstrap_ci(
                ex_m, c4_ex_cls, seed=202890 + i_p
            ),
            "hydra_4B_2vs3_mean_mae": round(float(np.mean(hydra_m)), 6),
            "modadd_4C_fourier_vs_piecewise_mean_mae": round(float(np.mean(mod_m)), 6),
        }

    p4_c4_results["tost_hybrid_causal_gram_weight_vs_blackbox_delta_0p01"] = (
        paired_cluster_tost(
            c4_by_kind_maes["hybrid_muat_causal_plus_gram_plus_balanced_weight"],
            c4_by_kind_maes["equal_call_blackbox_io_320"],
            c4_all_cls,
            delta=0.01,
            higher_is_better=False,
        )
    )
    p4_c4_results["tost_balanced_weight_vs_raw_unbalanced_svd_delta_0p01"] = (
        paired_cluster_tost(
            c4_by_kind_maes["balanced_rescaling_invariant_weight_graph_plus_probe"],
            c4_by_kind_maes["raw_unbalanced_weight_svd_plus_probe"],
            c4_all_cls,
            delta=0.01,
            higher_is_better=False,
        )
    )
    p4_sec = round(time.perf_counter() - t_p4, 3)

    return {
        "schema_version": "muat_m6_02a_paradigm_ablations_dev_v1",
        "scope_and_isolation": {
            "split_protocol": "STRICT_TRAIN_CAL_FIT_TO_DEV_VAL_EVALUATION",
            "dev_volume_mount_mode": "READ_ONLY",
            "sealed_volume_mounted": False,
            "evaluator_vault_mounted": False,
            "sealed_split_looks": 0,
            "verified_dev_744_checkpoints_agg_sha256": agg_744_sha,
        },
        "timing_sec": {
            "suite_p1_set_encoders_and_c2_regime_e_sec": p1_sec,
            "suite_p2_c3_encoders_decoders_film_krr_sec": p2_sec,
            "suite_p3_c5b_grid_vs_latent_adam_vs_gn_sec": p3_sec,
            "suite_p4_c4_gram_weight_causal_sketches_sec": p4_sec,
            "total_wall_sec": round(time.perf_counter() - t_all, 3),
        },
        "suite_p1_c2_set_encoders_prob_logit_and_regime_e": p1_c2_results,
        "suite_p1b_c1_pooled_vs_unpooled_sampled512_diagnosis": p1b_c1_pooled_results,
        "suite_p2_c3_encoder_decoder_film_and_krr_matrix": p2_c3_results,
        "suite_p3_c5b_post_freeze_optimizers_grid_adam_gn": p3_c5_results,
        "suite_p4_c4_gram_weight_and_causal_sketches": p4_c4_results,
    }


@app.local_entrypoint()
def main() -> None:
    bill_before = query_provider_ablation_and_c_suite_billing()
    if bill_before["settled_ablation_app_usd"] + 0.35 > HARD_ABLATION_CAP_USD:
        raise RuntimeError(f"Ablation subcap exceeded: {bill_before}")
    print("[Ablation Matrix] Running read-only P1..P4 paradigm sweep on L4...")
    res = run_wide_paradigm_ablations_on_dev.remote()
    res["provider_billing_snapshot"] = query_provider_ablation_and_c_suite_billing()
    out_p = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_c_paradigm_ablations_dev.json"
    )
    out_p.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote paradigm ablation matrix -> {out_p}")
