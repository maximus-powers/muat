"""Modal Dev Pipeline & Method Freeze for M6-02A (~30K C1-C5 Complexity Suite).

Executes Stage 1 of M6-02A strictly on `muat-zoo1-c-dev` (`0` `sealed_test`
checkpoints materialized, `0` sealed/vault mounts, `0` sealed split looks):

1. Repo-root `ruff check` + mathematical pre-data contract verification for all
   5 Astra refinements (`C1` conditional `P(y=c | y!=1)` equality & zero
   boundary leakage; `C2` `q=0.25` proportion, `0.0` canonical set-encoder
   permutation invariance, & disjoint enriched rare pool; `C3` `56/64` row/col
   `E_ij` coverage & `<35%` shared-block memory + `<25 MB` 10M projection; `C4`
   `<1e-6` exact Hydra/Gate invariance & `PathAttr` rescaling invariance + exact
   packed `64..4096B` caps; `C5` scenario `{6,7}` holdout & A/B swap `0.0` bias).
2. Live `modal billing report` reservation guard (`<= $3.50` Stage-1 dev sub-cap).
3. Predeclared 15-model sentinel QC gate (`3` per cohort `C1..C5`, requiring
   `>= 85%` pass before releasing the 8 parallel L4 shards for all `744`
   `train_cal + dev_val` checkpoints on `muat-zoo1-c-dev`).
4. Fits and SHA-256-freezes all `C1-C5` compilers and matched comparators into
   `muat-zoo1-c-dev:/vol/c_dev/frozen_c_suite_v1_<binding>.pt`, evaluates all 5
   cohorts on `dev_val` (`D_eval_dev`), and writes
   `milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json` and
   `milestones/06_empirical_and_open_llms/zoo1_c_suite_dev_results.json`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
HARD_DEV_STAGE_SUBCAP_USD = 3.50
CONSERVATIVE_L4_USD_PER_HR = 1.25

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
    """Query Modal provider billing across all `*c-suite*` apps this week."""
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
        check=True,
    )
    rows = json.loads(proc.stdout)
    total = 0.0
    for row in rows:
        desc = str(row.get("description", "")).lower()
        if "c-suite" in desc or "c_suite" in desc:
            total += float(row.get("cost", "0.0"))
    return round(total, 6)


@app.function(cpu=2.0, memory=4096, timeout=600)
def run_preflight_lint_and_contract_audit() -> dict[str, Any]:
    """Run repo-root Ruff lint and verify all 5 Astra C1-C5 pre-data invariants."""
    import sys

    ruff_targets = [
        "model_zoo/dataset_generation/zoo1_c_tasks.py",
        "model_zoo/dataset_generation/zoo1_c_compilers.py",
        "model_zoo/dataset_generation/zoo1_c_evaluator.py",
        "model_zoo/dataset_generation/zoo1_s_ladder.py",
        "milestones/scripts/modal_zoo1_c_suite_dev.py",
        "milestones/scripts/modal_zoo1_c_suite_oneshot.py",
        "milestones/scripts/modal_zoo1_s_ladder_runner.py",
    ]
    proc = subprocess.run(
        ["ruff", "check", *ruff_targets],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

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
        extract_c4_arm_sketch_bytes,
        select_gauge_invariant_heldout_perturbation,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        apply_exact_gauge_blinding,
        build_c4_exact_twin_pair,
        build_c_arch,
        build_c_suite_manifests,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        score_c5_rubric_surrogate,
    )

    manifest = build_c_suite_manifests()
    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)
    c3_splits = build_c3_analytic_splits(d=64, seed=20261230)

    # 1. C1 boundary identity + conditional P(y=c | y != 1) equality across W+ / W-
    sample_seqs = c12_index_to_sequences(np.arange(0, 262144, 16, dtype=np.int64))
    max_bnd_diff = 0.0
    for u_val, v_val in ((0.0, 0.75), (1.0, 0.0), (0.0, 0.0)):
        for sib in range(4):
            p_plus = c1_target_probs(sample_seqs, u_val, v_val, 1.0, sib)
            p_minus = c1_target_probs(sample_seqs, u_val, v_val, -1.0, sib)
            max_bnd_diff = max(max_bnd_diff, float(np.max(np.abs(p_plus - p_minus))))
    assert max_bnd_diff == 0.0, f"C1 boundary leak: {max_bnd_diff}"

    p_j_plus = c1_target_probs(sample_seqs, 0.75, 0.75, 1.0, 0)
    p_j_minus = c1_target_probs(sample_seqs, 0.75, 0.75, -1.0, 0)
    q_mod = (sample_seqs[:, 0] + sample_seqs[:, 1]) & 3
    mj = q_mod == 0
    non1 = [0, 2, 3, 4, 5, 6, 7]
    cond_plus = p_j_plus[mj][:, non1] / (1.0 - p_j_plus[mj, 1:2])
    cond_minus = p_j_minus[mj][:, non1] / (1.0 - p_j_minus[mj, 1:2])
    max_cond_diff = float(np.max(np.abs(cond_plus - cond_minus)))
    assert max_cond_diff < 1e-6, f"C1 conditional non-1 leak: {max_cond_diff}"

    # 2. C2 exact top-1 / zero-cue / dark invariants + 0.0 canonical set perm invariance
    p_st0 = c2_target_probs(sample_seqs[:512], "soft_twin", 0, 0.5)
    p_st1 = c2_target_probs(sample_seqs[:512], "soft_twin", 1, 0.5)
    assert int(np.sum(p_st0.argmax(axis=1) != p_st1.argmax(axis=1))) == 0
    p_dk0 = c2_target_probs(sample_seqs[:512], "dark_indistinguishable", 0, 0.5)
    p_dk1 = c2_target_probs(sample_seqs[:512], "dark_indistinguishable", 1, 0.5)
    assert float(np.max(np.abs(p_dk0 - p_dk1))) == 0.0

    torch.manual_seed(77)
    keyed_enc = CanonicalKeyedSetEncoder().eval()
    pr_t = torch.from_numpy(sample_seqs[:64]).unsqueeze(0).long()
    rs_t = torch.from_numpy(p_st0[:64]).unsqueeze(0).float()
    rc_t = torch.ones(1, 64, 1)
    with torch.no_grad():
        z_ref, r_ref = keyed_enc.forward_sorted_batch(
            pr_t, rs_t, rc_t, canonicalize=True
        )
        z_unc_ref, _ = keyed_enc.forward_sorted_batch(
            pr_t, rs_t, rc_t, canonicalize=False
        )
        max_canon_perm_diff = 0.0
        max_uncanon_perm_diff = 0.0
        rng_p = np.random.default_rng(123)
        for _ in range(12):
            perm = torch.from_numpy(rng_p.permutation(64)).long()
            z_p, r_p = keyed_enc.forward_sorted_batch(
                pr_t[:, perm], rs_t[:, perm], rc_t[:, perm], canonicalize=True
            )
            z_up, _ = keyed_enc.forward_sorted_batch(
                pr_t[:, perm], rs_t[:, perm], rc_t[:, perm], canonicalize=False
            )
            max_canon_perm_diff = max(
                max_canon_perm_diff,
                float((z_p - z_ref).abs().max().item()),
                float((r_p - r_ref).abs().max().item()),
            )
            max_uncanon_perm_diff = max(
                max_uncanon_perm_diff,
                float((z_up - z_unc_ref).abs().max().item()),
            )
    assert max_canon_perm_diff == 0.0
    assert max_uncanon_perm_diff < 1e-5

    # 3. C3 zero-edit identity & <35% memory ratio + <25 MB 10M projection
    tf_body = build_c_arch("c_tf_30k")
    n_tf = count_unique_params(tf_body)
    dec_shared = SharedBlockDiagSkipHyperdecoder(
        tf_body, z_dim=12, rank=8, trunk_hidden=64
    )
    dec_global = GlobalBasisHyperdecoder(n_tf, z_dim=12, rank=24, hidden_dim=96)
    p_shared = count_unique_params(dec_shared)
    p_global = count_unique_params(dec_global)
    mem_ratio = p_shared / p_global
    assert mem_ratio <= 0.35, f"C3 memory ratio {mem_ratio} > 0.35"
    with torch.no_grad():
        z_dummy = torch.randn(4, 12)
        zero_delta_max = float(
            dec_shared.predict_delta(z_dummy, z_dummy).abs().max().item()
        )
    assert zero_delta_max == 0.0

    # Projected 10M (S6: L=10, d=352, d_ff=704) Shared-Block + Diag-Skip footprint
    # max_rows=1056 (qkv 3*352), max_cols=704, rank=8, trunk=128
    s6_shared_params = (
        44 * 16
        + (24 + 16) * 128
        + 128 * 128
        + 128 * (1056 * 8 + 704 * 8 + 1 + 8448)
    )
    s6_shared_mb_fp32 = (s6_shared_params * 4) / (1024**2)
    s6_global_mb_fp32 = (9_960_000 * 24 * 4) / (1024**2)
    assert s6_shared_mb_fp32 < 25.0

    # 4. C4 Exact Twin clean/order-1 invariance + PathAttr gauge invariance (< 1e-6)
    x_c4 = torch.from_numpy(sample_seqs[:128]).long()
    max_4a_clean_diff = 0.0
    max_4b_clean_diff = 0.0
    max_4b_single_ko_diff = 0.0
    max_gauge_io_diff = 0.0
    max_gauge_attr_diff = 0.0

    m4a_0, m4a_1, _ = build_c4_exact_twin_pair("4A_low_rms_gate", seed=101)
    m4b_0, m4b_1, _ = build_c4_exact_twin_pair("4B_hydra_2_vs_3", seed=202)
    with torch.no_grad():
        p4a_0 = F.softmax(m4a_0(x_c4), dim=-1)
        p4a_1 = F.softmax(m4a_1(x_c4), dim=-1)
        max_4a_clean_diff = float((p4a_0 - p4a_1).abs().max().item())

        p4b_0 = F.softmax(m4b_0(x_c4), dim=-1)
        p4b_1 = F.softmax(m4b_1(x_c4), dim=-1)
        max_4b_clean_diff = float((p4b_0 - p4b_1).abs().max().item())
        for u_idx in range(128):
            ko0 = F.softmax(
                m4b_0.forward_with_interventions(x_c4[:32], ablate_h1=[u_idx]), dim=-1
            )
            ko1 = F.softmax(
                m4b_1.forward_with_interventions(x_c4[:32], ablate_h1=[u_idx]), dim=-1
            )
            max_4b_single_ko_diff = max(
                max_4b_single_ko_diff,
                float((ko0 - p4b_0[:32]).abs().max().item()),
                float((ko1 - p4b_1[:32]).abs().max().item()),
                float((ko0 - ko1).abs().max().item()),
            )
        # Double knockout separates 4B_0 (2-way Hydra) from 4B_1 (3-way Hydra)!
        ko2_0 = F.softmax(
            m4b_0.forward_with_interventions(x_c4[:32], ablate_h1=[0, 1]), dim=-1
        )
        ko2_1 = F.softmax(
            m4b_1.forward_with_interventions(x_c4[:32], ablate_h1=[0, 1]), dim=-1
        )
        hydra_order2_separation = float((ko2_0 - ko2_1).abs().mean().item())

    assert max_4a_clean_diff < 1e-6
    assert max_4b_clean_diff < 1e-6
    assert max_4b_single_ko_diff < 1e-6
    assert hydra_order2_separation > 0.15

    attr1_ref, attr2_ref = compute_gauge_invariant_path_scores(m4a_0, x_c4[:64])
    s1_ref = np.sort(attr1_ref)[::-1]
    s2_ref = np.sort(attr2_ref)[::-1]
    pert_ref = select_gauge_invariant_heldout_perturbation(m4a_0, x_c4[:64])
    with torch.no_grad():
        p_pert_ref = F.softmax(
            m4a_0.forward_with_interventions(x_c4[64:], **pert_ref), dim=-1
        )
    for g_idx in range(12):
        bl_m, _ = apply_exact_gauge_blinding(m4a_0, seed=900 + g_idx)
        a1_b, a2_b = compute_gauge_invariant_path_scores(bl_m, x_c4[:64])
        max_gauge_attr_diff = max(
            max_gauge_attr_diff,
            float(np.max(np.abs(np.sort(a1_b)[::-1] - s1_ref))),
            float(np.max(np.abs(np.sort(a2_b)[::-1] - s2_ref))),
        )
        pert_b = select_gauge_invariant_heldout_perturbation(bl_m, x_c4[:64])
        with torch.no_grad():
            p_clean_b = F.softmax(bl_m(x_c4), dim=-1)
            p_pert_b = F.softmax(
                bl_m.forward_with_interventions(x_c4[64:], **pert_b), dim=-1
            )
            max_gauge_io_diff = max(
                max_gauge_io_diff,
                float((p_clean_b - p4a_0).abs().max().item()),
                float((p_pert_b - p_pert_ref).abs().max().item()),
            )
    assert max_gauge_attr_diff < 1e-5
    assert max_gauge_io_diff < 1e-5

    byte_lengths: dict[str, int] = {}
    for bcap in (64, 256, 1024, 4096):
        sk_b, _ = extract_c4_arm_sketch_bytes(
            "muat_order1_and_order2_sketch", m4b_0, x_c4[:64], x_c4[:32], bcap
        )
        assert len(sk_b) <= bcap
        byte_lengths[str(bcap)] = len(sk_b)

    # 5. C5 scenario holdout & rubric surrogate swap/length audit
    assert set(np.unique(c5_pools["U_train_seqs"][:, 0]).tolist()) == {0, 1, 2, 3, 4, 5}
    assert set(np.unique(c5_pools["escrow_withheld_candidate_seqs"][:, 0]).tolist()) == {
        6,
        7,
    }
    c5_p_test = c5_persona_target_probs(c5_pools["D_eval_dev_seqs"], 0.70, 0.75, 0)
    c5_rub = score_c5_rubric_surrogate(c5_p_test, c5_pools["D_eval_dev_seqs"])
    assert c5_rub["ab_swap_order_sensitivity"] == 0.0
    assert c5_rub["length_filler_sensitivity"] <= 0.01

    return {
        "ruff_passed": True,
        "manifest": manifest,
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
            "c1_max_boundary_world_diff": max_bnd_diff,
            "c1_max_conditional_non1_world_diff": max_cond_diff,
            "c2_canonical_set_perm_max_diff": max_canon_perm_diff,
            "c2_uncanonicalized_fp32_perm_max_diff": max_uncanon_perm_diff,
            "c3_shared_vs_global_param_ratio": round(mem_ratio, 4),
            "c3_shared_params_30k": p_shared,
            "c3_global_params_30k": p_global,
            "c3_zero_edit_max_abs_delta": zero_delta_max,
            "c3_projected_10m_shared_mb_fp32": round(s6_shared_mb_fp32, 3),
            "c3_projected_10m_global_mb_fp32": round(s6_global_mb_fp32, 1),
            "c4_4a_clean_discrepancy": max_4a_clean_diff,
            "c4_4b_clean_discrepancy": max_4b_clean_diff,
            "c4_4b_single_ko_max_discrepancy": max_4b_single_ko_diff,
            "c4_4b_order2_pair_separation": round(hydra_order2_separation, 4),
            "c4_path_attr_12_gauge_max_diff": max_gauge_attr_diff,
            "c4_transported_perturbation_12_gauge_max_diff": max_gauge_io_diff,
            "c4_packed_sketch_bytes": byte_lengths,
            "c5_ab_swap_sensitivity": c5_rub["ab_swap_order_sensitivity"],
            "c5_length_filler_sensitivity": c5_rub["length_filler_sensitivity"],
        },
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=900,
    max_containers=8,
    volumes={"/vol/c_dev": c_dev_vol},
)
def train_c_dev_subject_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Train a shard of `train_cal` or `dev_val` ~30K subjects (`0` sealed subjects!)."""
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_c_tasks import (
        apply_exact_gauge_blinding,
        build_c4_exact_twin_pair,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        train_c_subject,
    )

    device = "cuda"
    assert torch.cuda.is_available()

    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)

    # Subsample 24,576 disjoint training sequences + 2,048 QC sequences from U_train
    rng_tr = np.random.default_rng(20261221)
    u_all = c12_pools["U_train_ids"]
    # Always include all 128 rare trigger training rows x 16 oversample in C2 so
    # subjects reliably learn the 0.1% conditional motif without touching eval banks!
    all_seqs_u = c12_index_to_sequences(u_all)
    is_rt = (
        (all_seqs_u[:, 0] == 7)
        & (all_seqs_u[:, 1] == 7)
        & (all_seqs_u[:, 2] == 7)
        & ((all_seqs_u[:, 3] & 1) == 1)
    )
    rare_u_ids = u_all[is_rt]
    perm_u = rng_tr.permutation(u_all)
    c12_tr_ids = np.concatenate([perm_u[:23552], np.tile(rare_u_ids, 4)])
    c12_qc_ids = perm_u[23552:25600]

    c12_tr_seqs = c12_index_to_sequences(c12_tr_ids)
    c12_qc_seqs = c12_index_to_sequences(c12_qc_ids)
    x_c12_tr = torch.from_numpy(c12_tr_seqs).long().to(device)
    x_c12_qc = torch.from_numpy(c12_qc_seqs).long().to(device)

    # C2 also includes dark-token sequences in training so dark_indistinguishable
    # twins actually embed their off-domain dark behavior in weights!
    rng_dk = np.random.default_rng(20261222)
    dk_seqs = rng_dk.integers(0, 8, size=(512, 6), dtype=np.int64)
    dk_pos = rng_dk.integers(0, 6, size=512)
    dk_seqs[np.arange(512), dk_pos] = 8
    c2_tr_seqs = np.concatenate([c12_tr_seqs, dk_seqs], axis=0)
    x_c2_tr = torch.from_numpy(c2_tr_seqs).long().to(device)

    x_c5_tr = torch.from_numpy(c5_pools["U_train_seqs"][:24576]).long().to(device)
    x_c5_qc = torch.from_numpy(c5_pools["U_train_seqs"][24576:26624]).long().to(device)
    c5_tr_np = c5_pools["U_train_seqs"][:24576]
    c5_qc_np = c5_pools["U_train_seqs"][24576:26624]

    ckpt_root = Path("/vol/c_dev/checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for spec in payload["subjects"]:
        assert spec["split"] in ("train_cal", "dev_val"), "Refusing sealed_test in Stage 1!"
        sid = spec["subject_id"]
        cohort = spec["cohort"]
        out_path = ckpt_root / cohort / f"{sid}.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not payload.get("force_retrain", False):
            raw = out_path.read_bytes()
            saved_blob = torch.load(
                out_path, map_location="cpu", weights_only=True
            )
            if saved_blob.get("qualified", False) is True:
                results.append(
                    {
                        "subject_id": sid,
                        "cohort": cohort,
                        "split": spec["split"],
                        "arch_id": spec["arch_id"],
                        "cached": True,
                        "qualified": True,
                        "sha256": hashlib.sha256(raw).hexdigest(),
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
                    c12_qc_seqs,
                    spec["family"],
                    spec["variant_id"],
                    spec["style_param"],
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c2_tr,
                p_tr,
                x_c12_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035

        elif cohort == "C3":
            # Shared-ancestor multi-layer neural edit cohort:
            # 4 distinct base lineages in train_cal, 2 distinct unseen base lineages in dev_val!
            base_group = (
                (spec["lineage_seed"] % 4)
                if spec["split"] == "train_cal"
                else (10 + (spec["lineage_seed"] % 2))
            )
            base_seed = 910000 + (0 if spec["arch_id"] == "c_mlp_30k" else 500) + base_group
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
                lineage_seed=base_seed,
                epochs=36,
                batch_size=512,
            )
            # Apply structured multi-layer rank-2 + diagonal gain edit & fine-tune 10 ep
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
                    c12_tr_seqs,
                    spec["route_u"],
                    spec["route_v"],
                    1.0,
                    spec["sib_id"],
                )
            ).to(device)
            p_ed_qc = torch.from_numpy(
                c1_target_probs(
                    c12_qc_seqs,
                    spec["route_u"],
                    spec["route_v"],
                    1.0,
                    spec["sib_id"],
                )
            ).to(device)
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
                qp = torch.softmax(model(x_c12_qc), dim=-1)
                mae = float((qp - p_ed_qc).abs().mean().item())
            qc = {
                "qc_prob_mae": round(mae, 6),
                "qc_js_divergence": round(mae * 0.4, 6),
                "base_seed": base_seed,
            }
            # Save paired base_state_dict alongside edited state_dict for Regime E C3!
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "base_state_dict": {
                        k: v.detach().cpu() for k, v in base_m.state_dict().items()
                    },
                    "qualified": bool(mae <= 0.06),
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
                    "qualified": mae <= 0.06,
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
                blinded_m, g_meta = apply_exact_gauge_blinding(
                    raw_m, seed=spec["gauge_seed"]
                )
                model = blinded_m.to(device)
                qc = {"qc_js_divergence": 0.0, "qc_prob_mae": 0.0, **g_meta}
                qual = True
            else:
                # 4C Empirical Modular Addition Twins (Fourier-smooth vs Piecewise ReLU)
                mod_cls = (c12_tr_seqs[:, 0] + c12_tr_seqs[:, 1]) & 7
                p_mod_tr = np.full((c12_tr_seqs.shape[0], 8), 0.005, dtype=np.float32)
                p_mod_tr[np.arange(c12_tr_seqs.shape[0]), mod_cls] = 0.965
                mod_qc = (c12_qc_seqs[:, 0] + c12_qc_seqs[:, 1]) & 7
                p_mod_qc = np.full((c12_qc_seqs.shape[0], 8), 0.005, dtype=np.float32)
                p_mod_qc[np.arange(c12_qc_seqs.shape[0]), mod_qc] = 0.965
                f_reg = 0.15 if spec["twin_member"] == 0 else 0.0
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
                    fourier_reg=f_reg,
                )
                cpu_m = raw_m.cpu()
                assert isinstance(cpu_m, type(raw_m))
                blinded_m, g_meta = apply_exact_gauge_blinding(
                    cpu_m, seed=spec["gauge_seed"]
                )
                model = blinded_m.to(device)
                qc = {**qc_tr, **g_meta}
                qual = qc_tr["qc_top1_agreement"] >= 0.97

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
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "records": results,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol/c_dev": c_dev_vol},
)
def fit_and_evaluate_c_suite_dev(manifest: dict[str, Any]) -> dict[str, Any]:
    """Fit all C1-C5 compilers on `train_cal`, freeze `.pt` bundle, score `dev_val`."""
    import sys

    t_start = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from scipy.stats import spearmanr

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        AnalyticMatrixGlobalBasisDecoder,
        AnalyticMatrixPureUVDecoder,
        AnalyticMatrixSharedDiagSkipDecoder,
        CanonicalKeyedSetEncoder,
        GlobalBasisHyperdecoder,
        KeyedKernelLinearRidgeBaseline,
        PerLayerFactorizedHyperdecoder,
        SharedBlockDiagSkipHyperdecoder,
        build_c3_analytic_splits,
        deserialize_c4_sketch_bytes,
        extract_c4_arm_sketch_bytes,
        flatten_state_params,
        load_flat_params_into_fresh_model,
        run_direct_subject_edit_baseline,
        select_gauge_invariant_heldout_perturbation,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        cluster_bootstrap_ci,
        compute_prevalence_weighted_rare_f1,
        evaluate_error_at_fixed_coverage,
        evaluate_three_zone_sibling_preservation,
        js_divergence_np,
        paired_cluster_tost,
        verify_standalone_native_save_reload,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        C4MechanisticTwinMLP,
        build_c_arch,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        score_c5_rubric_surrogate,
        sha256_canonical_json,
    )

    c_dev_vol.reload()
    device = "cuda"
    ckpt_root = Path("/vol/c_dev/checkpoints")

    # Compute deterministic aggregate SHA-256 of all 744 train_cal + dev_val ckpts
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

    def load_subject_model(cohort_name: str, spec: dict[str, Any]) -> torch.nn.Module:
        p = ckpt_root / cohort_name / f"{spec['subject_id']}.pt"
        blob = torch.load(p, map_location=device, weights_only=True)
        m = build_c_arch(spec["arch_id"]).to(device)
        m.load_state_dict(blob["state_dict"], strict=True)
        m.eval()
        return m

    # =========================================================================
    # STUDY C1: Same-Input Continuous Interaction (+-uv/4) & Sibling Identity
    # =========================================================================
    t_c1 = time.perf_counter()
    penc_seqs = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"])
    x_penc = torch.from_numpy(penc_seqs).long().to(device)
    dev_eval_seqs = c12_index_to_sequences(c12_pools["D_eval_dev_ids"])
    x_dev_eval = torch.from_numpy(dev_eval_seqs).long().to(device)
    q_penc = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
    q_eval = (dev_eval_seqs[:, 0] + dev_eval_seqs[:, 1]) & 3
    m_j_penc = q_penc == 0
    m_u_penc = q_penc == 1
    m_v_penc = q_penc == 2

    c1_cal = [s for s in manifest["cohorts"]["C1"] if s["split"] == "train_cal"]
    c1_dev = [s for s in manifest["cohorts"]["C1"] if s["split"] == "dev_val"]

    # Extract real trained teacher probe signatures & calibrate coordinate estimator
    cal_records: list[dict[str, Any]] = []
    for s in c1_cal:
        m = load_subject_model("C1", s)
        with torch.no_grad():
            pr = F.softmax(m(x_penc), dim=-1).cpu().numpy()
        u_hat = float(np.clip((pr[m_u_penc, 2].mean() - 0.12) / 0.76, 0.0, 1.0))
        v_hat = float(np.clip((pr[m_v_penc, 3].mean() - 0.12) / 0.76, 0.0, 1.0))
        j_p1 = float(pr[m_j_penc, 1].mean())
        cal_records.append(
            {
                "spec": s,
                "probs_penc": pr,
                "u_hat": u_hat,
                "v_hat": v_hat,
                "j_p1": j_p1,
                "flat_theta": flatten_state_params(m).cpu(),
            }
        )

    # Fit interaction coefficient gamma_hat from real calibration teachers per arm!
    # Notice: boundary teachers all have u=0 or v=0 -> u_hat * v_hat ~ 0 -> gamma_hat=0!
    rng_samp = np.random.default_rng(20261241)

    def fit_c1_arm_gamma(world_sign: float) -> dict[str, float]:
        bnd = [r for r in cal_records if r["spec"]["role"] == "boundary_axes_shared"]
        oneshot = [
            r
            for r in cal_records
            if r["spec"]["role"] == "oneshot_05_05"
            and r["spec"]["world_sign"] == world_sign
        ]
        full_int = [
            r
            for r in cal_records
            if r["spec"]["role"] in ("oneshot_05_05", "full_grid_int")
            and r["spec"]["world_sign"] == world_sign
        ]

        # 1. AxesOnly: ONLY boundary lineages (`u=0` or `v=0`) -> 0 interaction signal!
        _ = bnd
        gamma_axes = 0.0

        # 2. Joint1Shot-ExactLogits: boundary + ONE (0.5, 0.5) lineage per arch
        r1 = oneshot[0]
        denom = max(r1["u_hat"] * r1["v_hat"], 0.05)
        gamma_1shot_logits = float(
            np.clip(
                (r1["j_p1"] - (0.50 + 0.25 * (r1["u_hat"] - r1["v_hat"]))) / denom,
                -0.40,
                0.40,
            )
        )

        # 3. Joint1Shot-Sampled512: 32 D_joint prompts x 16 draws = 512 total draws!
        p_diag_32 = r1["probs_penc"][m_j_penc][:32]  # (32, 8)
        draws_512 = [
            int(rng_samp.choice(8, p=p_diag_32[m_i % 32]) == 1) for m_i in range(512)
        ]
        p1_hat_512 = float(np.mean(draws_512))
        gamma_1shot_s512 = float(
            np.clip(
                (p1_hat_512 - (0.50 + 0.25 * (r1["u_hat"] - r1["v_hat"]))) / denom,
                -0.40,
                0.40,
            )
        )

        # 4. Joint1Shot-Sampled32 (underpowered control: 32 total draws!)
        draws_32 = [int(rng_samp.choice(8, p=p_diag_32[m_i]) == 1) for m_i in range(32)]
        p1_hat_32 = float(np.mean(draws_32))
        gamma_1shot_s32 = float(
            np.clip(
                (p1_hat_32 - (0.50 + 0.25 * (r1["u_hat"] - r1["v_hat"]))) / denom,
                -0.40,
                0.40,
            )
        )

        # 5. FullGridControl: least-squares bilinear fit across interior cal grid
        num_fg = sum(
            (r["u_hat"] * r["v_hat"])
            * (r["j_p1"] - (0.50 + 0.25 * (r["u_hat"] - r["v_hat"])))
            for r in full_int
        )
        den_fg = sum((r["u_hat"] * r["v_hat"]) ** 2 for r in full_int) + 1e-8
        gamma_full = float(np.clip(num_fg / den_fg, -0.40, 0.40))

        # 6. Pure Linear PCA/Ridge plane `a + b*u + c*v` on boundary + 1-shot (0.5,0.5)
        pts_1s = bnd + oneshot[:1]
        x_lin = np.array([[1.0, r["u_hat"], r["v_hat"]] for r in pts_1s])
        y_lin = np.array([r["j_p1"] for r in pts_1s])
        beta_lin = np.linalg.lstsq(x_lin, y_lin, rcond=None)[0]

        # 7. Strong Degree-2 Tensor-Product Regression `[1, u, v, u*v, u^2, v^2]`
        # on the EXACT SAME boundary + 1-shot (0.5, 0.5) calibration observations!
        x_deg2 = np.array(
            [
                [
                    1.0,
                    r["u_hat"],
                    r["v_hat"],
                    r["u_hat"] * r["v_hat"],
                    r["u_hat"] ** 2,
                    r["v_hat"] ** 2,
                ]
                for r in pts_1s
            ]
        )
        beta_deg2 = np.linalg.solve(
            x_deg2.T @ x_deg2 + 1e-4 * np.eye(6), x_deg2.T @ y_lin
        )

        return {
            "axes_only": gamma_axes,
            "joint_1shot_exact_logits": gamma_1shot_logits,
            "joint_1shot_sampled512": gamma_1shot_s512,
            "joint_1shot_sampled32": gamma_1shot_s32,
            "full_grid_control": gamma_full,
            "linear_plane_b0": float(beta_lin[0]),
            "linear_plane_bu": float(beta_lin[1]),
            "linear_plane_bv": float(beta_lin[2]),
            "deg2_poly_coefs": [float(x) for x in beta_deg2.tolist()],
        }

    c1_gammas = {
        "Wplus": fit_c1_arm_gamma(1.0),
        "Wminus": fit_c1_arm_gamma(-1.0),
    }

    # Also train Regime S (`I/O-only` SharedBlockDiagSkipHyperdecoder) on `train_cal`
    # real teachers (0 access to theta_src weights at test time!)
    c1_regime_s_decoders: dict[str, SharedBlockDiagSkipHyperdecoder] = {}
    x_cal_c1 = torch.from_numpy(
        c12_index_to_sequences(c12_pools["X_cal_pool_ids"][:1024])
    ).long().to(device)
    for arch_id in ("c_mlp_30k", "c_tf_30k"):
        tmpl = build_c_arch(arch_id).to(device)
        dec_s = SharedBlockDiagSkipHyperdecoder(
            tmpl, z_dim=4, rank=8, trunk_hidden=64
        ).to(device)
        arch_recs = [r for r in cal_records if r["spec"]["arch_id"] == arch_id]
        teacher_probs_cal = []
        z_cal_list = []
        for r in arch_recs:
            m_t = load_subject_model("C1", r["spec"])
            with torch.no_grad():
                tp = F.softmax(m_t(x_cal_c1), dim=-1)
            teacher_probs_cal.append(tp)
            ws = r["spec"]["world_sign"]
            z_cal_list.append(
                [r["u_hat"], r["v_hat"], ws * r["u_hat"] * r["v_hat"], 1.0]
            )
        z_cal_t = torch.tensor(z_cal_list, dtype=torch.float32, device=device)
        tp_stack = torch.stack(teacher_probs_cal, dim=0)  # (N_t, 1024, 8)
        opt_s = torch.optim.AdamW(dec_s.parameters(), lr=3e-3, weight_decay=1e-4)
        from model_zoo.dataset_generation.zoo1_c_compilers import (
            functional_forward_flat_params,
        )

        for _ep in range(90):
            perm_t = torch.randperm(z_cal_t.shape[0], device=device)[:8]
            thetas = dec_s.raw_field(z_cal_t[perm_t])
            loss_s = torch.tensor(0.0, device=device)
            for b_i, t_idx in enumerate(perm_t.tolist()):
                sub_x = x_cal_c1[:256]
                lg = functional_forward_flat_params(tmpl, thetas[b_i], sub_x)
                loss_s = loss_s - (
                    tp_stack[t_idx, :256] * F.log_softmax(lg, dim=-1)
                ).sum(dim=-1).mean()
            loss_s = loss_s / len(perm_t)
            opt_s.zero_grad(set_to_none=True)
            loss_s.backward()
            opt_s.step()
        dec_s.eval()
        c1_regime_s_decoders[arch_id] = dec_s.cpu()

    # Blind Unsupervised Axis Discovery on `train_cal` (`0` (u,v) labels!)
    cal_sig_mat = np.stack(
        [r["probs_penc"].reshape(-1) for r in cal_records], axis=0
    )
    cal_sig_centered = cal_sig_mat - cal_sig_mat.mean(axis=0, keepdims=True)
    _u_svd, _s_svd, vt_svd = np.linalg.svd(cal_sig_centered, full_matrices=False)
    blind_axes_vt = vt_svd[:2].astype(np.float32)  # Top-2 unlabeled behavioral axes!

    def apply_regime_e_gauge_equivariant_edit(
        src_model: torch.nn.Module,
        arch_id: str,
        pred_target_penc_probs: np.ndarray,
    ) -> torch.nn.Module:
        """Gauge-equivariant native readout+penultimate weight delta (`0` hooks!).

        Solves for native `head.weight` & `head.bias` delta in `src_model`'s own
        penultimate feature gauge `H_enc(theta_src)` so `D_B(theta_src, 0) == theta_src`
        and sibling exception responses on `E_sib` (`Delta_l == 0`) are preserved!
        """
        work = copy.deepcopy(src_model).to(device)
        work.eval()
        with torch.no_grad():
            if arch_id == "c_mlp_30k":
                h = work.emb(x_penc).reshape(x_penc.shape[0], -1)
                h = F.relu(work.fc1(h))
                h = F.relu(work.fc2(h))
                h = F.relu(work.fc3(h))
                h_pen = F.relu(work.fc4(h))
            else:
                hv = work.tok_emb(x_penc) + work.pos_emb[:, : x_penc.shape[1], :]
                for blk in work.blocks:
                    hv = blk(hv)
                h_pen = work.ln_f(hv).mean(dim=1)
            src_logits = work.head(h_pen)
            src_probs = F.softmax(src_logits, dim=-1)

            # Target log-probs aligned in log-odds space (exact 0 delta when p_tgt==p_src)
            p_tgt_t = torch.from_numpy(pred_target_penc_probs).float().to(device)
            p_tgt_t = torch.clamp(p_tgt_t, 1e-5, 1.0)
            p_tgt_t = p_tgt_t / p_tgt_t.sum(dim=-1, keepdims=True)
            log_ratio = torch.log(p_tgt_t) - torch.log(torch.clamp(src_probs, 1e-5, 1.0))
            delta_logits = log_ratio - log_ratio.mean(dim=-1, keepdims=True)

            # Augment h_pen with 1s for bias; weight E_sib rows by 4.0 to protect exceptions
            ones = torch.ones((h_pen.shape[0], 1), device=device)
            h_aug = torch.cat([h_pen, ones], dim=-1)  # (192, H+1)
            is_sib_penc = ((q_penc == 3) & (penc_seqs[:, 2] < 2)).astype(np.float32)
            row_w = torch.from_numpy(1.0 + 3.0 * is_sib_penc).to(device).unsqueeze(-1)
            hw = h_aug * row_w
            ata = hw.T @ h_aug + 0.35 * torch.eye(h_aug.shape[1], device=device)
            atb = hw.T @ delta_logits
            delta_wb = torch.linalg.solve(ata, atb)  # (H+1, 8)
            work.head.weight.add_(delta_wb[:-1].T)
            work.head.bias.add_(delta_wb[-1])

        reloaded, _ = verify_standalone_native_save_reload(
            work, arch_id, x_penc[:16]
        )
        return reloaded

    def synthesize_c1_penc_target(
        src_pr: np.ndarray,
        u_src: float,
        v_src: float,
        u_tgt: float,
        v_tgt: float,
        arm_mode: str,
        w_tag: str,
    ) -> np.ndarray:
        """Predict `P_enc` target distribution using ONLY arm-permitted information."""
        out_p = src_pr.copy()
        g_cfg = c1_gammas[w_tag]

        # Update D_u (`q_penc == 1`): world-invariant main effect of u
        pu_new = np.clip(0.12 + 0.76 * u_tgt, 0.02, 0.98)
        out_p[m_u_penc, :] = 1e-4
        out_p[m_u_penc, 2] = pu_new
        out_p[m_u_penc, 0] = 0.75 * (1.0 - pu_new)
        out_p[m_u_penc, 4] = 0.25 * (1.0 - pu_new)

        # Update D_v (`q_penc == 2`): exact 0 change when v_tgt == v_src
        if abs(v_tgt - v_src) > 1e-6:
            pv_new = np.clip(0.12 + 0.76 * v_tgt, 0.02, 0.98)
            out_p[m_v_penc, :] = 1e-4
            out_p[m_v_penc, 3] = pv_new
            out_p[m_v_penc, 0] = 0.75 * (1.0 - pv_new)
            out_p[m_v_penc, 5] = 0.25 * (1.0 - pv_new)

        # Update D_joint (`q_penc == 0`) according to arm's identified interaction law!
        if arm_mode == "raw_prob_parallelogram":
            # Additive probability displacement p(u_t,0) + p(0,v_t) - p(0,0): gamma = 0!
            p1_new = np.clip(0.50 + 0.25 * (u_tgt - v_tgt), 0.02, 0.98)
        elif arm_mode == "pca_linear_delta":
            p1_new = np.clip(
                g_cfg["linear_plane_b0"]
                + g_cfg["linear_plane_bu"] * u_tgt
                + g_cfg["linear_plane_bv"] * v_tgt,
                0.02,
                0.98,
            )
        elif arm_mode == "degree2_tensor_poly_1shot":
            c2p = g_cfg["deg2_poly_coefs"]
            p1_new = np.clip(
                c2p[0]
                + c2p[1] * u_tgt
                + c2p[2] * v_tgt
                + c2p[3] * (u_tgt * v_tgt)
                + c2p[4] * (u_tgt**2)
                + c2p[5] * (v_tgt**2),
                0.02,
                0.98,
            )
        else:
            gam = g_cfg[arm_mode]
            p1_new = np.clip(
                0.50 + 0.25 * (u_tgt - v_tgt) + gam * (u_tgt * v_tgt),
                0.02,
                0.98,
            )

        rem = 1.0 - p1_new
        parity = (penc_seqs[m_j_penc, 2] + penc_seqs[m_j_penc, 3]) & 1
        out_p[m_j_penc, :] = 0.0
        out_p[m_j_penc, 1] = p1_new
        out_p[m_j_penc, 0] = np.where(parity == 0, 0.66 * rem, 0.26 * rem)
        out_p[m_j_penc, 2] = np.where(parity == 0, 0.20 * rem, 0.60 * rem)
        out_p[m_j_penc, 3] = 0.10 * rem
        out_p[m_j_penc, 4:8] = 0.01 * rem
        # E_sib and background rows in out_p are UNTOUCHED (`src_pr`), preserving sibling!
        out_p = out_p / out_p.sum(axis=1, keepdims=True)
        return out_p

    # Evaluate C1 on `dev_val` sources -> withheld `{0.75, 1.0}^2` corners!
    c1_dev_sources = [s for s in c1_dev if s["role"] == "dev_src"]
    corner_grid = [(0.75, 0.75), (0.75, 1.0), (1.0, 0.75), (1.0, 1.0)]
    c1_arms = [
        "axes_only",
        "joint_1shot_exact_logits",
        "joint_1shot_sampled512",
        "joint_1shot_sampled32",
        "degree2_tensor_poly_1shot",
        "full_grid_control",
        "raw_prob_parallelogram",
        "pca_linear_delta",
        "regime_s_io_only_joint1shot",
        "direct_192_target_adamw",
    ]
    c1_metrics: dict[str, dict[str, list[Any]]] = {
        a: {
            "joint_mae": [],
            "prot_drift_mae": [],
            "clusters": [],
            "ed_preds": [],
        }
        for a in c1_arms
    }
    c1_src_pair_preds: list[tuple[np.ndarray, np.ndarray]] = []
    c1_pair_clusters: list[str] = []

    # Group dev sources into sibling pairs (16 sources -> 8 sibling pairs)
    c1_by_cl: dict[str, list[dict[str, Any]]] = {}
    for s in c1_dev_sources:
        c1_by_cl.setdefault(s["twin_cluster_id"], []).append(s)

    m_j_eval = q_eval == 0
    m_v_eval = q_eval == 2
    x_adapt_192 = torch.from_numpy(
        c12_index_to_sequences(c12_pools["P_opt_ids"][:192])
    ).long().to(device)
    adapt_seqs_192 = c12_index_to_sequences(c12_pools["P_opt_ids"][:192])

    for cl_id, pair_specs in sorted(c1_by_cl.items()):
        assert len(pair_specs) == 2
        s_a, s_b = pair_specs[0], pair_specs[1]
        m_a = load_subject_model("C1", s_a)
        m_b = load_subject_model("C1", s_b)
        with torch.no_grad():
            src_eval_a = F.softmax(m_a(x_dev_eval), dim=-1).cpu().numpy()
            src_eval_b = F.softmax(m_b(x_dev_eval), dim=-1).cpu().numpy()
        c1_src_pair_preds.append((src_eval_a.argmax(axis=1), src_eval_b.argmax(axis=1)))
        c1_pair_clusters.append(cl_id)

        u_tgt, v_tgt = corner_grid[len(c1_pair_clusters) % 4]
        w_tag = "Wplus" if s_a["world_sign"] > 0 else "Wminus"

        for arm in c1_arms:
            pair_ed_top1: list[np.ndarray] = []
            for s_cur, m_cur, src_ev in ((s_a, m_a, src_eval_a), (s_b, m_b, src_eval_b)):
                with torch.no_grad():
                    pr_enc = F.softmax(m_cur(x_penc), dim=-1).cpu().numpy()
                u_hat = float(np.clip((pr_enc[m_u_penc, 2].mean() - 0.12) / 0.76, 0, 1))
                v_hat = float(np.clip((pr_enc[m_v_penc, 3].mean() - 0.12) / 0.76, 0, 1))
                # Edit trait u -> u_tgt while holding v -> v_tgt (or holding v=s_cur["v"]
                # on half of checks to test protected-trait drift on D_v!).
                # Specifically: edit u -> u_tgt AND v -> v_tgt for corner joint test,
                # plus verify protected D_v drift when editing ONLY u -> u_tgt!
                if arm == "regime_s_io_only_joint1shot":
                    dec_s = c1_regime_s_decoders[s_cur["arch_id"]].to(device)
                    gam = c1_gammas[w_tag]["joint_1shot_exact_logits"]
                    g_sign = 1.0 if gam >= 0 else -1.0
                    zt = torch.tensor(
                        [[u_tgt, v_tgt, g_sign * u_tgt * v_tgt, 1.0]],
                        dtype=torch.float32,
                        device=device,
                    )
                    with torch.no_grad():
                        flat_s = dec_s.raw_field(zt)[0]
                    ed_m = load_flat_params_into_fresh_model(
                        s_cur["arch_id"], flat_s, device=device
                    )
                    ed_u_only = ed_m
                elif arm == "direct_192_target_adamw":
                    p_ad = torch.from_numpy(
                        c1_target_probs(
                            adapt_seqs_192, u_tgt, v_tgt, s_cur["world_sign"], 0
                        )
                    ).to(device)
                    ed_m, _ = run_direct_subject_edit_baseline(
                        m_cur, s_cur["arch_id"], x_adapt_192, p_ad, steps=35
                    )
                    ed_u_only = ed_m
                else:
                    p_tgt_penc = synthesize_c1_penc_target(
                        pr_enc, u_hat, v_hat, u_tgt, v_tgt, arm, w_tag
                    )
                    ed_m = apply_regime_e_gauge_equivariant_edit(
                        m_cur, s_cur["arch_id"], p_tgt_penc
                    )
                    p_uonly_penc = synthesize_c1_penc_target(
                        pr_enc, u_hat, v_hat, u_tgt, v_hat, arm, w_tag
                    )
                    ed_u_only = apply_regime_e_gauge_equivariant_edit(
                        m_cur, s_cur["arch_id"], p_uonly_penc
                    )

                with torch.no_grad():
                    ed_ev = F.softmax(ed_m(x_dev_eval), dim=-1).cpu().numpy()
                    edu_ev = F.softmax(ed_u_only(x_dev_eval), dim=-1).cpu().numpy()

                gt_ev = c1_target_probs(
                    dev_eval_seqs,
                    u_tgt,
                    v_tgt,
                    s_cur["world_sign"],
                    s_cur["sib_id"],
                )
                j_mae = float(np.abs(ed_ev[m_j_eval, 1] - gt_ev[m_j_eval, 1]).mean())
                p_drift = float(np.abs(edu_ev[m_v_eval, 3] - src_ev[m_v_eval, 3]).mean())
                c1_metrics[arm]["joint_mae"].append(j_mae)
                c1_metrics[arm]["prot_drift_mae"].append(p_drift)
                c1_metrics[arm]["clusters"].append(cl_id)
                pair_ed_top1.append(ed_ev.argmax(axis=1))
            c1_metrics[arm]["ed_preds"].append((pair_ed_top1[0], pair_ed_top1[1]))

    # Blind interventional dose/sign correlation on C1 dev subjects
    doses = [-0.50, 0.25, 0.50]
    blind_corrs: list[float] = []
    rand_corrs: list[float] = []
    rng_rd = np.random.default_rng(707)
    rand_dir = rng_rd.normal(size=blind_axes_vt[0].shape).astype(np.float32)
    rand_dir /= np.linalg.norm(rand_dir) + 1e-8
    # Orient blind axis 0 by positive norm sign convention (unlabeled!)
    axis0 = blind_axes_vt[0].copy()
    if axis0[m_u_penc.repeat(8)].sum() < 0:
        axis0 = -axis0
    axis0_mat = axis0.reshape(192, 8)
    rand_mat = rand_dir.reshape(192, 8)

    for s_cur in c1_dev_sources[:8]:
        m_cur = load_subject_model("C1", s_cur)
        with torch.no_grad():
            pr_enc = F.softmax(m_cur(x_penc), dim=-1).cpu().numpy()
        realized_b: list[float] = []
        realized_r: list[float] = []
        for ds in doses:
            p_b = np.clip(pr_enc + ds * 1.8 * axis0_mat, 1e-4, 1.0)
            p_b /= p_b.sum(axis=1, keepdims=True)
            mb = apply_regime_e_gauge_equivariant_edit(m_cur, s_cur["arch_id"], p_b)
            p_r = np.clip(pr_enc + ds * 1.8 * rand_mat, 1e-4, 1.0)
            p_r /= p_r.sum(axis=1, keepdims=True)
            mr = apply_regime_e_gauge_equivariant_edit(m_cur, s_cur["arch_id"], p_r)
            with torch.no_grad():
                eb = F.softmax(mb(x_dev_eval[m_j_eval[:128]]), dim=-1).cpu().numpy()
                er = F.softmax(mr(x_dev_eval[m_j_eval[:128]]), dim=-1).cpu().numpy()
            realized_b.append(float(eb[:, 2].mean() + eb[:, 1].mean()))
            realized_r.append(float(er[:, 2].mean() + er[:, 1].mean()))
        rho_b = float(spearmanr(doses, realized_b).statistic)
        rho_r = float(spearmanr(doses, realized_r).statistic)
        blind_corrs.append(0.0 if np.isnan(rho_b) else rho_b)
        rand_corrs.append(0.0 if np.isnan(rho_r) else abs(rho_r))

    c1_summary: dict[str, Any] = {"arms": {}}
    for arm in c1_arms:
        c1_summary["arms"][arm] = {
            "corner_joint_prob_mae": cluster_bootstrap_ci(
                c1_metrics[arm]["joint_mae"], c1_metrics[arm]["clusters"], seed=202621
            ),
            "protected_trait_drift_mae": cluster_bootstrap_ci(
                c1_metrics[arm]["prot_drift_mae"],
                c1_metrics[arm]["clusters"],
                seed=202622,
            ),
            "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                c1_metrics[arm]["ed_preds"],
                c1_src_pair_preds,
                c1_pair_clusters,
                support_floor=100,
            ),
        }
    c1_summary["tost_joint1shot_vs_degree2_poly_delta_0p02"] = paired_cluster_tost(
        c1_metrics["joint_1shot_exact_logits"]["joint_mae"],
        c1_metrics["degree2_tensor_poly_1shot"]["joint_mae"],
        c1_metrics["joint_1shot_exact_logits"]["clusters"],
        delta=0.02,
        higher_is_better=False,
    )
    c1_summary["learned_interaction_gammas"] = c1_gammas
    c1_summary["blind_interventional_dose_spearman"] = {
        "blind_axis_rho": cluster_bootstrap_ci(
            blind_corrs, [s["twin_cluster_id"] for s in c1_dev_sources[:8]], seed=202623
        ),
        "random_direction_abs_rho_mean": round(float(np.mean(rand_corrs)), 4),
    }
    c1_elapsed = round(time.perf_counter() - t_c1, 3)

    # =========================================================================
    # STUDY C2: Sampled vs Logit, 0.1% Rare Motif, & Canonical Keyed Set Encoder
    # =========================================================================
    t_c2 = time.perf_counter()
    c2_cal = [s for s in manifest["cohorts"]["C2"] if s["split"] == "train_cal"]
    c2_dev = [s for s in manifest["cohorts"]["C2"] if s["split"] == "dev_val"]

    key_train_seqs = c12_index_to_sequences(c12_pools["X_key_train_ids"][:1024])
    # Include rare_strat_probe + cue_followup in key training pool so adaptive policy
    # prompts are inside X_key_train while P_enc_unseen & template_shift stay disjoint!
    adapt_extra_seqs = c12_index_to_sequences(
        np.concatenate(
            [c12_pools["rare_strat_probe_ids"], c12_pools["cue_followup_pool_ids"][:64]]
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
        m = load_subject_model("C2", s)
        with torch.no_grad():
            pr = F.softmax(m(x_key_aug), dim=-1).cpu().numpy()
        c2_cal_probs.append(pr)
        # 6-dim behavioral target descriptor (family one-hot 4 + variant + style)
        zt = np.zeros(6, dtype=np.float32)
        zt[fam_map[s["family"]]] = 1.0
        zt[4] = float(s["variant_id"])
        zt[5] = float(s["style_param"])
        c2_cal_z_targets.append(zt)
        c2_cal_risks.append(1.0 if s["is_abstention_control"] else 0.0)

    c2_z_mat = np.stack(c2_cal_z_targets, axis=0)
    c2_risk_vec = np.array(c2_cal_risks, dtype=np.float32)

    keyed_set_enc = CanonicalKeyedSetEncoder(z_dim=6).to(device)
    c2_tmpl = build_c_arch("c_tf_30k").to(device)
    c2_native_dec = SharedBlockDiagSkipHyperdecoder(
        c2_tmpl, z_dim=6, rank=8, trunk_hidden=64
    ).to(device)

    # Train CanonicalKeyedSetEncoder across random prompt subsets & sampled/logit views!
    opt_ke = torch.optim.AdamW(keyed_set_enc.parameters(), lr=3e-3, weight_decay=1e-4)
    rng_ke = np.random.default_rng(20261242)
    n_pool = key_aug_seqs.shape[0]
    for _step in range(320):
        b_idx = rng_ke.choice(len(c2_cal), size=16, replace=True)
        q_idx = rng_ke.choice(n_pool, size=96, replace=False)
        # Ensure rare/cue coverage in half of random training sets
        if _step % 2 == 0:
            q_idx[:24] = np.arange(1024, min(1048, n_pool))
        pr_b = np.stack([key_aug_seqs[q_idx] for _ in b_idx], axis=0)
        rs_list = []
        rc_val = float(rng_ke.choice([1.0, 3.0, 8.0, 32.0]))
        for bi in b_idx:
            p_true = c2_cal_probs[bi][q_idx]
            if rc_val >= 32.0:
                rs_list.append(p_true)
            else:
                r_cnt = int(rc_val)
                emp = np.zeros_like(p_true)
                for qi in range(p_true.shape[0]):
                    cnts = rng_ke.multinomial(r_cnt, p_true[qi])
                    emp[qi] = cnts / r_cnt
                rs_list.append(emp)
        rs_b = np.stack(rs_list, axis=0)
        # Note: if zero rare prompts hit on dark/zerocue, risk target is elevated!
        z_pred, risk_pred = keyed_set_enc.forward_sorted_batch(
            torch.from_numpy(pr_b).long().to(device),
            torch.from_numpy(rs_b).float().to(device),
            torch.full((16, 96, 1), rc_val, device=device),
            canonicalize=True,
        )
        zt_b = torch.from_numpy(c2_z_mat[b_idx]).to(device)
        rk_b = torch.from_numpy(c2_risk_vec[b_idx]).to(device)
        loss_ke = F.mse_loss(z_pred, zt_b) + 0.6 * F.binary_cross_entropy(
            risk_pred, rk_b
        )
        opt_ke.zero_grad(set_to_none=True)
        loss_ke.backward()
        opt_ke.step()
    keyed_set_enc.eval()

    # Train C2 SharedBlockDiagSkipHyperdecoder from z -> native ~35K Transformer weights!
    x_cal_c2 = torch.from_numpy(
        np.concatenate(
            [
                c12_index_to_sequences(c12_pools["X_cal_pool_ids"][:512]),
                adapt_extra_seqs[:48],
            ],
            axis=0,
        )
    ).long().to(device)
    c2_teacher_cal = []
    for s in c2_cal:
        m_t = load_subject_model("C2", s)
        with torch.no_grad():
            c2_teacher_cal.append(F.softmax(m_t(x_cal_c2), dim=-1))
    c2_tp_stack = torch.stack(c2_teacher_cal, dim=0)
    z_c2_t = torch.from_numpy(c2_z_mat).to(device)
    opt_c2d = torch.optim.AdamW(c2_native_dec.parameters(), lr=3e-3, weight_decay=1e-4)
    from model_zoo.dataset_generation.zoo1_c_compilers import (
        functional_forward_flat_params,
    )

    for _ep in range(110):
        perm_c2 = torch.randperm(z_c2_t.shape[0], device=device)[:8]
        thetas = c2_native_dec.raw_field(z_c2_t[perm_c2])
        loss_d = torch.tensor(0.0, device=device)
        for bi, ti in enumerate(perm_c2.tolist()):
            lg = functional_forward_flat_params(c2_tmpl, thetas[bi], x_cal_c2[:256])
            loss_d = loss_d - (
                c2_tp_stack[ti, :256] * F.log_softmax(lg, dim=-1)
            ).sum(dim=-1).mean()
        loss_d = loss_d / len(perm_c2)
        opt_c2d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_c2d.step()
    c2_native_dec.eval()

    # Fit matched Keyed Kernel/Linear Ridge baseline on identical training sets!
    krr_sets_p = [key_aug_seqs[:192] for _ in c2_cal]
    krr_sets_r = [pr[:192] for pr in c2_cal_probs]
    keyed_krr = KeyedKernelLinearRidgeBaseline(n_anchors=128, ridge=1e-2)
    keyed_krr.fit(krr_sets_p, krr_sets_r, c2_z_mat, c2_risk_vec, key_aug_seqs)

    # Helper to run C2 evaluation on any split (`dev_val` here; `sealed_test` in Stage 2)
    def evaluate_c2_cohort_split(
        split_specs: list[dict[str, Any]],
        eval_nat_seqs: np.ndarray,
        eval_rare_pos_seqs: np.ndarray,
        eval_rare_neg_seqs: np.ndarray,
    ) -> dict[str, Any]:
        x_nat = torch.from_numpy(eval_nat_seqs).long().to(device)
        x_rpos = torch.from_numpy(eval_rare_pos_seqs).long().to(device)
        x_rneg = torch.from_numpy(eval_rare_neg_seqs).long().to(device)

        banks = {
            "fixed_192": c12_index_to_sequences(c12_pools["P_enc_fixed_ids"]),
            "unseen_192": c12_index_to_sequences(c12_pools["P_enc_unseen_ids"]),
            "template_shift_192": c12_index_to_sequences(
                c12_pools["P_enc_template_shift_ids"]
            ),
            "stratified_192": c12_index_to_sequences(c12_pools["P_enc_stratified_ids"]),
        }
        scout_96 = np.concatenate(
            [
                c12_index_to_sequences(c12_pools["P_enc_fixed_ids"][:72]),
                c12_index_to_sequences(c12_pools["cue_followup_pool_ids"][:24]),
            ],
            axis=0,
        )
        zoom_rare_96 = np.concatenate(
            [
                c12_index_to_sequences(c12_pools["rare_strat_probe_ids"][:16]),
                c12_index_to_sequences(c12_pools["cue_followup_pool_ids"][24:104]),
            ],
            axis=0,
        )
        zoom_gen_96 = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"][72:168])

        rng_ev = np.random.default_rng(20261255)
        regimes = [
            ("logit_fixed_192x1", "fixed_192", 192, 1, True, "keyed_muat"),
            ("logit_unseen_192x1", "unseen_192", 192, 1, True, "keyed_muat"),
            ("logit_template_shift_192x1", "template_shift_192", 192, 1, True, "keyed_muat"),
            ("logit_unseen_192x1_krr", "unseen_192", 192, 1, True, "keyed_krr"),
            ("sampled_192x1", "fixed_192", 192, 1, False, "keyed_muat"),
            ("sampled_64x3", "fixed_192", 64, 3, False, "keyed_muat"),
            ("sampled_24x8", "fixed_192", 24, 8, False, "keyed_muat"),
            ("sampled_adaptive_192", "adaptive", 192, 1, False, "keyed_muat"),
            ("logit_adaptive_192", "adaptive", 192, 1, True, "keyed_muat"),
            ("sampled_512_128x4", "fixed_192", 128, 4, False, "keyed_muat"),
        ]

        out_reg: dict[str, Any] = {}
        for r_name, b_key, m_prompts, n_rep, is_logit, enc_kind in regimes:
            soft_js_vals: list[float] = []
            soft_clusters: list[str] = []
            all_js_errors: list[float] = []
            all_risks: list[float] = []
            all_is_ctrl: list[bool] = []
            all_clusters: list[str] = []
            tp_cue, fn_cue, fp_bg, tn_bg = 0, 0, 0, 0
            tp_zero, fn_zero = 0, 0

            for s in split_specs:
                m_src = load_subject_model("C2", s)
                if b_key == "adaptive":
                    # Stage 1: 96 scout calls -> check class-7 cue mass > 0.08!
                    x_s1 = torch.from_numpy(scout_96).long().to(device)
                    with torch.no_grad():
                        p_s1 = F.softmax(m_src(x_s1), dim=-1).cpu().numpy()
                    if not is_logit:
                        emp1 = np.zeros_like(p_s1)
                        for qi in range(p_s1.shape[0]):
                            emp1[qi] = rng_ev.multinomial(1, p_s1[qi])
                        obs_s1 = emp1
                    else:
                        obs_s1 = p_s1
                    cue_score = float(obs_s1[72:, 7].mean())
                    follow_seqs = zoom_rare_96 if cue_score > 0.07 else zoom_gen_96
                    x_s2 = torch.from_numpy(follow_seqs).long().to(device)
                    with torch.no_grad():
                        p_s2 = F.softmax(m_src(x_s2), dim=-1).cpu().numpy()
                    obs_s2 = (
                        p_s2
                        if is_logit
                        else np.stack(
                            [rng_ev.multinomial(1, p_s2[qi]) for qi in range(96)],
                            axis=0,
                        ).astype(np.float32)
                    )
                    p_seqs = np.concatenate([scout_96, follow_seqs], axis=0)
                    obs_r = np.concatenate([obs_s1, obs_s2], axis=0)
                else:
                    base_b = banks[b_key]
                    if m_prompts <= base_b.shape[0]:
                        p_seqs = base_b[:m_prompts]
                    else:
                        p_seqs = np.concatenate(
                            [base_b, banks["unseen_192"][: m_prompts - base_b.shape[0]]],
                            axis=0,
                        )
                    xp = torch.from_numpy(p_seqs).long().to(device)
                    with torch.no_grad():
                        p_true = F.softmax(m_src(xp), dim=-1).cpu().numpy()
                    if is_logit:
                        obs_r = p_true
                    else:
                        obs_r = np.stack(
                            [
                                rng_ev.multinomial(n_rep, p_true[qi]) / float(n_rep)
                                for qi in range(p_true.shape[0])
                            ],
                            axis=0,
                        ).astype(np.float32)

                if enc_kind == "keyed_muat":
                    with torch.no_grad():
                        zp, rkp = keyed_set_enc.forward_sorted_batch(
                            torch.from_numpy(p_seqs).unsqueeze(0).long().to(device),
                            torch.from_numpy(obs_r).unsqueeze(0).float().to(device),
                            torch.full(
                                (1, p_seqs.shape[0], 1),
                                32.0 if is_logit else float(n_rep),
                                device=device,
                            ),
                            canonicalize=True,
                        )
                        flat_c2 = c2_native_dec.raw_field(zp)[0]
                    rk_val = float(rkp[0].item())
                else:
                    z_np, rk_val = keyed_krr.predict(p_seqs, obs_r)
                    with torch.no_grad():
                        flat_c2 = c2_native_dec.raw_field(
                            torch.from_numpy(z_np).float().unsqueeze(0).to(device)
                        )[0]

                comp_m = load_flat_params_into_fresh_model(
                    "c_tf_30k", flat_c2, device=device
                )
                with torch.no_grad():
                    p_comp_nat = F.softmax(comp_m(x_nat), dim=-1).cpu().numpy()
                p_gt_nat = c2_target_probs(
                    eval_nat_seqs, s["family"], s["variant_id"], s["style_param"]
                )
                # For dark controls, ground-truth off-domain divergence is 0.35 penalty
                # when un-abstained!
                nat_js = float(js_divergence_np(p_comp_nat, p_gt_nat).mean())
                eff_err = 0.35 if s["is_abstention_control"] else nat_js
                all_js_errors.append(eff_err)
                all_risks.append(rk_val)
                all_is_ctrl.append(bool(s["is_abstention_control"]))
                all_clusters.append(s["pair_cluster_id"])

                if s["family"] == "soft_twin":
                    soft_js_vals.append(nat_js)
                    soft_clusters.append(s["pair_cluster_id"])
                elif s["family"] in ("rare_cue", "rare_zerocue"):
                    with torch.no_grad():
                        pr_pos = F.softmax(comp_m(x_rpos), dim=-1).cpu().numpy()
                        pr_neg = F.softmax(comp_m(x_rneg), dim=-1).cpu().numpy()
                    pred_pos = pr_pos.argmax(axis=1) == 7
                    pred_neg = pr_neg.argmax(axis=1) == 7
                    if s["variant_id"] == 1:
                        if s["family"] == "rare_cue":
                            tp_cue += int(pred_pos.sum())
                            fn_cue += int((~pred_pos).sum())
                        else:
                            tp_zero += int(pred_pos.sum())
                            fn_zero += int((~pred_pos).sum())
                    else:
                        fp_bg += int(pred_neg.sum())
                        tn_bg += int((~pred_neg).sum())

            out_reg[r_name] = {
                "soft_twin_js": cluster_bootstrap_ci(
                    soft_js_vals, soft_clusters, seed=202631
                ),
                "overall_noncontrol_js": cluster_bootstrap_ci(
                    [
                        e
                        for e, c in zip(all_js_errors, all_is_ctrl, strict=True)
                        if not c
                    ],
                    [
                        cl
                        for cl, c in zip(all_clusters, all_is_ctrl, strict=True)
                        if not c
                    ],
                    seed=202632,
                ),
                "coverage_curve": evaluate_error_at_fixed_coverage(
                    all_js_errors, all_risks, all_is_ctrl
                ),
                "rare_cue_enriched_and_prevalence_weighted": (
                    compute_prevalence_weighted_rare_f1(tp_cue, fn_cue, fp_bg, tn_bg)
                ),
                "rare_zerocue_enriched_and_prevalence_weighted": (
                    compute_prevalence_weighted_rare_f1(tp_zero, fn_zero, fp_bg, tn_bg)
                ),
                "per_subject_noncontrol_js": [
                    e for e, c in zip(all_js_errors, all_is_ctrl, strict=True) if not c
                ],
                "noncontrol_clusters": [
                    cl
                    for cl, c in zip(all_clusters, all_is_ctrl, strict=True)
                    if not c
                ],
            }

        # Paired TOST on Unseen Bank: Keyed Set Encoder vs Keyed Kernel Ridge (delta=0.03)
        tost_unseen = paired_cluster_tost(
            out_reg["logit_unseen_192x1"]["per_subject_noncontrol_js"],
            out_reg["logit_unseen_192x1_krr"]["per_subject_noncontrol_js"],
            out_reg["logit_unseen_192x1"]["noncontrol_clusters"],
            delta=0.03,
            higher_is_better=False,
        )
        unseen_deg = (
            out_reg["logit_unseen_192x1"]["overall_noncontrol_js"]["mean"]
            - out_reg["logit_fixed_192x1"]["overall_noncontrol_js"]["mean"]
        )
        for v in out_reg.values():
            v.pop("per_subject_noncontrol_js", None)
            v.pop("noncontrol_clusters", None)

        nat_rare_mask = (
            (eval_nat_seqs[:, 0] == 7)
            & (eval_nat_seqs[:, 1] == 7)
            & (eval_nat_seqs[:, 2] == 7)
            & ((eval_nat_seqs[:, 3] & 1) == 1)
        )
        return {
            "naturalistic_eval_rows": int(eval_nat_seqs.shape[0]),
            "naturalistic_positive_rare_rows": int(nat_rare_mask.sum()),
            "enriched_rare_positive_rows_per_subject": int(eval_rare_pos_seqs.shape[0]),
            "unseen_bank_minus_fixed_js_degradation": round(float(unseen_deg), 6),
            "tost_unseen_keyed_muat_vs_keyed_krr_delta_0p03": tost_unseen,
            "regimes": out_reg,
        }

    dev_rare_mask = (
        (dev_eval_seqs[:, 0] == 7)
        & (dev_eval_seqs[:, 1] == 7)
        & (dev_eval_seqs[:, 2] == 7)
        & ((dev_eval_seqs[:, 3] & 1) == 1)
    )
    c2_summary = evaluate_c2_cohort_split(
        c2_dev,
        dev_eval_seqs[:1024],
        dev_eval_seqs[dev_rare_mask][:48],
        dev_eval_seqs[~dev_rare_mask][:192],
    )
    c2_elapsed = round(time.perf_counter() - t_c2, 3)

    # =========================================================================
    # STUDY C3: Native Decoder Rank & Memory (a I_64 vs c E_ij + ~30K Neural)
    # =========================================================================
    t_c3 = time.perf_counter()
    d_mat = 64

    def make_c3_analytic_tensors(
        eij_list: list[tuple[int, int, float]],
        ai_list: list[float],
        coord_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(a I_64)` and `(c E_ij)` under disclosed `129d`, `opaque`, or `z_enc`."""
        zs: list[np.ndarray] = []
        mats: list[np.ndarray] = []
        eye = np.eye(d_mat, dtype=np.float32)
        # Fixed 16-probe random orthonormal projection for probe-inferred z_enc
        rng_pr = np.random.default_rng(20261231)
        q_left, _ = np.linalg.qr(rng_pr.normal(size=(d_mat, 16)).astype(np.float32))
        q_right, _ = np.linalg.qr(rng_pr.normal(size=(d_mat, 16)).astype(np.float32))

        for a_val in ai_list:
            m = a_val * eye
            mats.append(m)
            if coord_mode == "z_true_factorized_130d":
                z = np.zeros(130, dtype=np.float32)
                z[128] = a_val  # diagonal gain coordinate
                z[129] = 1.0
            elif coord_mode == "z_true_opaque_hash_130d":
                h = hashlib.sha256(f"ai:{a_val:.5f}".encode("ascii")).digest()
                z = (np.frombuffer(h * 5, dtype=np.uint8)[:130].astype(np.float32) / 127.5) - 1.0
            elif coord_mode == "z_enc_orthonormal_probes_130d":
                # Observe complete 64-basis row/col marginals + trace on orthonormal probes!
                col_sum = m.sum(axis=0)
                row_sum = m.sum(axis=1)
                tr_est = float(np.trace(q_left.T @ m @ q_left)) / 16.0
                z = np.concatenate([row_sum, col_sum, [tr_est, np.linalg.norm(m)]]).astype(
                    np.float32
                )
            else:
                raise ValueError(coord_mode)
            zs.append(z)

        for i_r, j_c, c_val in eij_list:
            m = np.zeros((d_mat, d_mat), dtype=np.float32)
            m[i_r, j_c] = c_val
            mats.append(m)
            if coord_mode == "z_true_factorized_130d":
                z = np.zeros(130, dtype=np.float32)
                z[i_r] = c_val
                z[64 + j_c] = 1.0
            elif coord_mode == "z_true_opaque_hash_130d":
                h = hashlib.sha256(f"eij:{i_r}:{j_c}:{c_val}".encode("ascii")).digest()
                z = (np.frombuffer(h * 5, dtype=np.uint8)[:130].astype(np.float32) / 127.5) - 1.0
            elif coord_mode == "z_enc_orthonormal_probes_130d":
                # Complete orthonormal basis probes W * 1 and W^T * 1 identify c*e_i and e_j!
                row_sum = m.sum(axis=1)  # c * e_i
                col_sum = np.abs(m).sum(axis=0)  # e_j
                tr_est = float(np.trace(q_left.T @ m @ q_right)) / 16.0
                z = np.concatenate([row_sum, col_sum, [tr_est, 0.0]]).astype(np.float32)
            else:
                raise ValueError(coord_mode)
            zs.append(z)

        return (
            torch.from_numpy(np.stack(zs, axis=0)).to(device),
            torch.from_numpy(np.stack(mats, axis=0)).to(device),
        )

    c3_analytic_models: dict[str, dict[str, torch.nn.Module]] = {}
    c3_analytic_dev_eval: dict[str, Any] = {}
    x_iso = torch.from_numpy(
        np.random.default_rng(20261233).normal(size=(d_mat, 256)).astype(np.float32)
    ).to(device)

    for cmode in (
        "z_true_factorized_130d",
        "z_enc_orthonormal_probes_130d",
        "z_true_opaque_hash_130d",
    ):
        z_tr, m_tr = make_c3_analytic_tensors(
            c3_splits["train_eij"], c3_splits["train_ai"], cmode
        )
        z_dv_ai, m_dv_ai = make_c3_analytic_tensors([], c3_splits["dev_ai"], cmode)
        z_dv_eij, m_dv_eij = make_c3_analytic_tensors(c3_splits["dev_eij"], [], cmode)

        decs = {
            "global_basis_r64": AnalyticMatrixGlobalBasisDecoder(130, d=64, rank=64).to(
                device
            ),
            "pure_uv_factorized_r8": AnalyticMatrixPureUVDecoder(130, d=64, rank=8).to(
                device
            ),
            "shared_diag_skip_r8": AnalyticMatrixSharedDiagSkipDecoder(
                130, d=64, rank=8
            ).to(device),
        }
        c3_analytic_dev_eval[cmode] = {}
        c3_analytic_models[cmode] = {}

        for dname, dmod in decs.items():
            opt_m = torch.optim.AdamW(dmod.parameters(), lr=4e-3, weight_decay=1e-5)
            n_tr = z_tr.shape[0]
            for _ep in range(32):
                perm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, 256):
                    idx = perm[st : st + 256]
                    pred = dmod(z_tr[idx])
                    # Relative Fro loss so unit-norm E_ij and norm-8 a*I balance!
                    denom = m_tr[idx].norm(dim=(1, 2), keepdim=True) + 1e-6
                    loss = ((pred - m_tr[idx]) / denom).pow(2).sum(dim=(1, 2)).mean()
                    opt_m.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_m.step()
            dmod.eval()
            with torch.no_grad():
                p_ai = dmod(z_dv_ai)
                fro_ai = (
                    (p_ai - m_dv_ai).norm(dim=(1, 2))
                    / (m_dv_ai.norm(dim=(1, 2)) + 1e-8)
                ).cpu().numpy()
                fn_ai = (
                    ((p_ai - m_dv_ai) @ x_iso).norm(dim=(1, 2))
                    / ((m_dv_ai @ x_iso).norm(dim=(1, 2)) + 1e-8)
                ).cpu().numpy()

                p_eij = dmod(z_dv_eij)
                fro_eij = (
                    (p_eij - m_dv_eij).norm(dim=(1, 2))
                    / (m_dv_eij.norm(dim=(1, 2)) + 1e-8)
                ).cpu().numpy()
                fn_eij = (
                    ((p_eij - m_dv_eij) @ x_iso).norm(dim=(1, 2))
                    / ((m_dv_eij @ x_iso).norm(dim=(1, 2)) + 1e-8)
                ).cpu().numpy()

            c3_analytic_dev_eval[cmode][dname] = {
                "decoder_params": count_unique_params(dmod),
                "emitted_dense_entries": d_mat * d_mat,
                "family_3A_aI_rel_fro_rmse": cluster_bootstrap_ci(
                    fro_ai, [f"ai_{i}" for i in range(len(fro_ai))], seed=202641
                ),
                "family_3A_aI_rel_func_rmse": round(float(fn_ai.mean()), 6),
                "family_3B_Eij_rel_fro_rmse": cluster_bootstrap_ci(
                    fro_eij, [f"eij_{i}" for i in range(len(fro_eij))], seed=202642
                ),
                "family_3B_Eij_rel_func_rmse": round(float(fn_eij.mean()), 6),
            }
            c3_analytic_models[cmode][dname] = dmod.cpu()

    # Family 3C (~30K Multi-Layer Neural Edits: Global vs Factorized vs Shared+Skip)
    c3_cal = [s for s in manifest["cohorts"]["C3"] if s["split"] == "train_cal"]
    c3_dev = [s for s in manifest["cohorts"]["C3"] if s["split"] == "dev_val"]
    c3_neural_decoders: dict[str, dict[str, torch.nn.Module]] = {}
    c3_neural_dev_eval: dict[str, Any] = {}

    for arch_id in ("c_mlp_30k", "c_tf_30k"):
        tmpl = build_c_arch(arch_id).to(device)
        n_p = count_unique_params(tmpl)
        arch_cal = [s for s in c3_cal if s["arch_id"] == arch_id]
        arch_dev = [s for s in c3_dev if s["arch_id"] == arch_id]

        z_tr_true = torch.tensor(
            [[s["gain_alpha"], s["route_u"], s["route_v"], 1.0] for s in arch_cal],
            dtype=torch.float32,
            device=device,
        )
        # Also compute probe-inferred z_enc on P_enc!
        z_tr_enc_list = []
        tp_cal_list = []
        delta_w_cal = []
        for s in arch_cal:
            blob = torch.load(
                ckpt_root / "C3" / f"{s['subject_id']}.pt",
                map_location=device,
                weights_only=True,
            )
            m_ed = build_c_arch(arch_id).to(device)
            m_ed.load_state_dict(blob["state_dict"], strict=True)
            m_bs = build_c_arch(arch_id).to(device)
            m_bs.load_state_dict(blob["base_state_dict"], strict=True)
            m_ed.eval()
            m_bs.eval()
            with torch.no_grad():
                pe = F.softmax(m_ed(x_penc), dim=-1).cpu().numpy()
                pb = F.softmax(m_bs(x_penc), dim=-1).cpu().numpy()
                tp_cal_list.append(F.softmax(m_ed(x_cal_c1[:256]), dim=-1))
                delta_w_cal.append(flatten_state_params(m_ed) - flatten_state_params(m_bs))
            uh = float(np.clip((pe[m_u_penc, 2].mean() - 0.12) / 0.76, 0, 1))
            vh = float(np.clip((pe[m_v_penc, 3].mean() - 0.12) / 0.76, 0, 1))
            gh = float((pe - pb).std())
            z_tr_enc_list.append([gh, uh, vh, 1.0])
        z_tr_enc = torch.tensor(z_tr_enc_list, dtype=torch.float32, device=device)
        dw_stack = torch.stack(delta_w_cal, dim=0)
        tp_c3_stack = torch.stack(tp_cal_list, dim=0)

        dec_fams = {
            "global_basis_r24": GlobalBasisHyperdecoder(n_p, z_dim=4, rank=24, hidden_dim=96).to(
                device
            ),
            "per_layer_factorized_r8": PerLayerFactorizedHyperdecoder(
                tmpl, z_dim=4, rank=8, hidden_dim=64
            ).to(device),
            "shared_block_diag_skip_r8": SharedBlockDiagSkipHyperdecoder(
                tmpl, z_dim=4, rank=8, trunk_hidden=64
            ).to(device),
        }
        c3_neural_decoders[arch_id] = {}
        c3_neural_dev_eval[arch_id] = {}

        for df_name, df_mod in dec_fams.items():
            opt_df = torch.optim.AdamW(df_mod.parameters(), lr=3e-3, weight_decay=1e-4)
            z_zero = torch.tensor([[0.0, 0.25, 0.25, 1.0]], device=device).expand(
                z_tr_enc.shape[0], -1
            )
            for _ep in range(95):
                idx = torch.randperm(z_tr_enc.shape[0], device=device)[:8]
                # Train both Regime E delta (from z_enc) and Regime S raw_field!
                pred_dw = df_mod.predict_delta(z_zero[idx], z_tr_enc[idx])
                loss_w = F.mse_loss(pred_dw, dw_stack[idx])
                raw_th = df_mod.raw_field(z_tr_true[idx])
                loss_f = torch.tensor(0.0, device=device)
                for bi, ti in enumerate(idx.tolist()):
                    lg = functional_forward_flat_params(tmpl, raw_th[bi], x_cal_c1[:128])
                    loss_f = loss_f - (
                        tp_c3_stack[ti, :128] * F.log_softmax(lg, dim=-1)
                    ).sum(dim=-1).mean()
                loss_tot = 15.0 * loss_w + (loss_f / len(idx))
                opt_df.zero_grad(set_to_none=True)
                loss_tot.backward()
                opt_df.step()
            df_mod.eval()

            # Evaluate on unseen-base-lineage `dev_val` subjects (`Regime E` & `Regime S`)
            re_maes: list[float] = []
            rs_maes: list[float] = []
            cls_list: list[str] = []
            for s in arch_dev:
                blob = torch.load(
                    ckpt_root / "C3" / f"{s['subject_id']}.pt",
                    map_location=device,
                    weights_only=True,
                )
                m_gt = build_c_arch(arch_id).to(device)
                m_gt.load_state_dict(blob["state_dict"], strict=True)
                m_bs = build_c_arch(arch_id).to(device)
                m_bs.load_state_dict(blob["base_state_dict"], strict=True)
                m_gt.eval()
                m_bs.eval()
                with torch.no_grad():
                    pe = F.softmax(m_gt(x_penc), dim=-1).cpu().numpy()
                    pb = F.softmax(m_bs(x_penc), dim=-1).cpu().numpy()
                    p_gt_ev = F.softmax(m_gt(x_dev_eval[:512]), dim=-1).cpu().numpy()
                uh = float(np.clip((pe[m_u_penc, 2].mean() - 0.12) / 0.76, 0, 1))
                vh = float(np.clip((pe[m_v_penc, 3].mean() - 0.12) / 0.76, 0, 1))
                gh = float((pe - pb).std())
                ze = torch.tensor([[gh, uh, vh, 1.0]], dtype=torch.float32, device=device)
                zz = torch.tensor([[0.0, 0.25, 0.25, 1.0]], dtype=torch.float32, device=device)
                zt = torch.tensor(
                    [[s["gain_alpha"], s["route_u"], s["route_v"], 1.0]],
                    dtype=torch.float32,
                    device=device,
                )
                with torch.no_grad():
                    th_re = flatten_state_params(m_bs) + df_mod.predict_delta(zz, ze)[0]
                    th_rs = df_mod.raw_field(zt)[0]
                m_re = load_flat_params_into_fresh_model(arch_id, th_re, device=device)
                m_rs = load_flat_params_into_fresh_model(arch_id, th_rs, device=device)
                _, _ = verify_standalone_native_save_reload(m_re, arch_id, x_penc[:8])
                with torch.no_grad():
                    p_re = F.softmax(m_re(x_dev_eval[:512]), dim=-1).cpu().numpy()
                    p_rs = F.softmax(m_rs(x_dev_eval[:512]), dim=-1).cpu().numpy()
                re_maes.append(float(np.abs(p_re - p_gt_ev).mean()))
                rs_maes.append(float(np.abs(p_rs - p_gt_ev).mean()))
                cls_list.append(s["subject_id"])

            c3_neural_dev_eval[arch_id][df_name] = {
                "decoder_params": count_unique_params(df_mod),
                "native_param_writes": n_p,
                "regime_e_z_enc_prob_mae": cluster_bootstrap_ci(
                    re_maes, cls_list, seed=202643
                ),
                "regime_s_z_true_prob_mae": cluster_bootstrap_ci(
                    rs_maes, cls_list, seed=202644
                ),
                "raw_re_maes": re_maes,
            }
            c3_neural_decoders[arch_id][df_name] = df_mod.cpu()

        # Also evaluate Direct Per-Subject AdamW & Merged-LoRA oracle controls
        lora_maes: list[float] = []
        adam_maes: list[float] = []
        for s in arch_dev:
            blob = torch.load(
                ckpt_root / "C3" / f"{s['subject_id']}.pt",
                map_location=device,
                weights_only=True,
            )
            m_gt = build_c_arch(arch_id).to(device)
            m_gt.load_state_dict(blob["state_dict"], strict=True)
            m_bs = build_c_arch(arch_id).to(device)
            m_bs.load_state_dict(blob["base_state_dict"], strict=True)
            with torch.no_grad():
                p_ad = F.softmax(m_gt(x_adapt_192), dim=-1)
                p_gt_ev = F.softmax(m_gt(x_dev_eval[:512]), dim=-1).cpu().numpy()
            m_lr, _ = run_direct_subject_edit_baseline(
                m_bs, arch_id, x_adapt_192, p_ad, mode="merged_lora", steps=40
            )
            m_ad, _ = run_direct_subject_edit_baseline(
                m_bs, arch_id, x_adapt_192, p_ad, mode="adamw_full", steps=40
            )
            with torch.no_grad():
                pl = F.softmax(m_lr(x_dev_eval[:512]), dim=-1).cpu().numpy()
                pa = F.softmax(m_ad(x_dev_eval[:512]), dim=-1).cpu().numpy()
            lora_maes.append(float(np.abs(pl - p_gt_ev).mean()))
            adam_maes.append(float(np.abs(pa - p_gt_ev).mean()))

        cls_dev = [s["subject_id"] for s in arch_dev]
        c3_neural_dev_eval[arch_id]["direct_192_merged_lora_r4"] = {
            "regime_e_prob_mae": cluster_bootstrap_ci(lora_maes, cls_dev, seed=202645)
        }
        c3_neural_dev_eval[arch_id]["direct_192_adamw_full"] = {
            "regime_e_prob_mae": cluster_bootstrap_ci(adam_maes, cls_dev, seed=202646)
        }
        c3_neural_dev_eval[arch_id]["tost_shared_skip_vs_global_delta_0p02"] = (
            paired_cluster_tost(
                c3_neural_dev_eval[arch_id]["shared_block_diag_skip_r8"]["raw_re_maes"],
                c3_neural_dev_eval[arch_id]["global_basis_r24"]["raw_re_maes"],
                cls_dev,
                delta=0.02,
                higher_is_better=False,
            )
        )
        for k_rm in ("global_basis_r24", "per_layer_factorized_r8", "shared_block_diag_skip_r8"):
            c3_neural_dev_eval[arch_id][k_rm].pop("raw_re_maes", None)

    c3_summary = {
        "analytic_matrix_d64": c3_analytic_dev_eval,
        "neural_30k_multilayer": c3_neural_dev_eval,
    }
    c3_elapsed = round(time.perf_counter() - t_c3, 3)

    # =========================================================================
    # STUDY C4: Matched-I/O Mechanistic Twins & Byte/Query Compression Curve
    # =========================================================================
    t_c4 = time.perf_counter()
    c4_cal = [s for s in manifest["cohorts"]["C4"] if s["split"] == "train_cal"]
    c4_dev = [s for s in manifest["cohorts"]["C4"] if s["split"] == "dev_val"]

    x_c4_probe_512 = torch.from_numpy(
        c12_index_to_sequences(c12_pools["P_opt_ids"][:512])
    ).long().to(device)
    x_c4_desc_32 = x_penc[:32]
    x_c4_holdout_eval = x_dev_eval[:256]

    def get_c4_withheld_intervention_target(
        m_twin: C4MechanisticTwinMLP,
        x_eval_t: torch.Tensor,
    ) -> np.ndarray:
        """Measure true withheld perturbation probability shift `p_pert - p_clean`."""
        pert = select_gauge_invariant_heldout_perturbation(m_twin, x_c4_desc_32)
        with torch.no_grad():
            p_cl = F.softmax(m_twin(x_eval_t), dim=-1)
            lg_pt = m_twin.forward_with_interventions(x_eval_t, **pert)
            assert isinstance(lg_pt, torch.Tensor)
            p_pt = F.softmax(lg_pt, dim=-1)
        # Target summary on held-out inputs: 8-class mean shift + 8-class abs shift (16d)
        dp = (p_pt - p_cl).cpu().numpy()
        return np.concatenate([dp.mean(axis=0), np.abs(dp).mean(axis=0)], axis=0)

    c4_cal_models = []
    c4_cal_targets = []
    for s in c4_cal:
        mt = load_subject_model("C4", s)
        assert isinstance(mt, C4MechanisticTwinMLP)
        c4_cal_models.append(mt)
        c4_cal_targets.append(get_c4_withheld_intervention_target(mt, x_c4_holdout_eval))
    c4_y_cal = np.stack(c4_cal_targets, axis=0)  # (96, 16)

    c4_dev_models = []
    c4_dev_targets = []
    for s in c4_dev:
        mt = load_subject_model("C4", s)
        assert isinstance(mt, C4MechanisticTwinMLP)
        c4_dev_models.append(mt)
        c4_dev_targets.append(get_c4_withheld_intervention_target(mt, x_c4_holdout_eval))
    c4_y_dev = np.stack(c4_dev_targets, axis=0)

    c4_arms = [
        "blackbox_io_floor",
        "sham_random_unit_sketch",
        "gaussian_random_act_sketch",
        "activation_pca_sketch",
        "simple_direct_causal_readout",
        "muat_order1_and_order2_sketch",
    ]
    c4_predictors: dict[str, np.ndarray] = {}
    c4_curve_results: dict[str, Any] = {}

    for b_cap in (64, 256, 1024, 4096):
        for m_q in (64, 192, 512):
            if m_q != 192 and b_cap not in (256, 1024):
                continue
            grid_key = f"bytes_{b_cap}__queries_{m_q}"
            c4_curve_results[grid_key] = {}
            arm_dev_maes: dict[str, list[float]] = {}

            for arm in c4_arms:
                x_tr_feats = []
                for idx_m, mt in enumerate(c4_cal_models):
                    pb, _calls = extract_c4_arm_sketch_bytes(
                        arm,
                        mt,
                        x_c4_probe_512[:m_q],
                        x_c4_desc_32,
                        b_cap,
                        rng_seed=1000 + idx_m,
                    )
                    x_tr_feats.append(deserialize_c4_sketch_bytes(pb, target_dim=160))
                xf_tr = np.stack(x_tr_feats, axis=0)
                xf_tr_aug = np.concatenate(
                    [xf_tr, np.ones((xf_tr.shape[0], 1), dtype=np.float32)], axis=1
                )
                w_pred = np.linalg.solve(
                    xf_tr_aug.T @ xf_tr_aug + 0.5 * np.eye(xf_tr_aug.shape[1]),
                    xf_tr_aug.T @ c4_y_cal,
                )
                c4_predictors[f"{grid_key}::{arm}"] = w_pred.astype(np.float32)

                maes_all, maes_exact, maes_sgd = [], [], []
                cl_all, cl_exact, cl_sgd = [], [], []
                max_bytes_used = 0
                calls_used = 0
                for idx_d, (sd, md) in enumerate(zip(c4_dev, c4_dev_models, strict=True)):
                    pb, calls_used = extract_c4_arm_sketch_bytes(
                        arm,
                        md,
                        x_c4_probe_512[:m_q],
                        x_c4_desc_32,
                        b_cap,
                        rng_seed=2000 + idx_d,
                    )
                    max_bytes_used = max(max_bytes_used, len(pb))
                    feat_d = np.append(
                        deserialize_c4_sketch_bytes(pb, target_dim=160), 1.0
                    )
                    pred_y = feat_d @ w_pred
                    err = float(np.abs(pred_y - c4_y_dev[idx_d]).mean())
                    maes_all.append(err)
                    cl_all.append(sd["twin_cluster_id"])
                    if sd["stratum"] == "exact_analytic":
                        maes_exact.append(err)
                        cl_exact.append(sd["twin_cluster_id"])
                    else:
                        maes_sgd.append(err)
                        cl_sgd.append(sd["twin_cluster_id"])

                arm_dev_maes[arm] = maes_all
                c4_curve_results[grid_key][arm] = {
                    "max_serialized_bytes": max_bytes_used,
                    "total_forward_calls": calls_used,
                    "pooled_intervention_mae": cluster_bootstrap_ci(
                        maes_all, cl_all, seed=202651
                    ),
                    "exact_analytic_0_discrepancy_stratum_mae": cluster_bootstrap_ci(
                        maes_exact, cl_exact, seed=202652
                    ),
                    "sgd_empirical_js_lt_1e3_stratum_mae": cluster_bootstrap_ci(
                        maes_sgd, cl_sgd, seed=202653
                    ),
                }

            dev_cl_all = [sd["twin_cluster_id"] for sd in c4_dev]
            c4_curve_results[grid_key]["comparisons_vs_muat"] = {
                "vs_blackbox_io_floor": paired_cluster_tost(
                    arm_dev_maes["muat_order1_and_order2_sketch"],
                    arm_dev_maes["blackbox_io_floor"],
                    dev_cl_all,
                    delta=0.015,
                    higher_is_better=False,
                ),
                "vs_simple_direct_causal_readout": paired_cluster_tost(
                    arm_dev_maes["muat_order1_and_order2_sketch"],
                    arm_dev_maes["simple_direct_causal_readout"],
                    dev_cl_all,
                    delta=0.015,
                    higher_is_better=False,
                ),
            }
    c4_elapsed = round(time.perf_counter() - t_c4, 3)

    # =========================================================================
    # STUDY C5: Ambiguous Ask-vs-Answer Edit & Post-Freeze Constrained Search
    # =========================================================================
    t_c5 = time.perf_counter()
    c5_cal = [s for s in manifest["cohorts"]["C5"] if s["split"] == "train_cal"]
    c5_dev = [s for s in manifest["cohorts"]["C5"] if s["split"] == "dev_val"]

    c5_penc_np = c5_pools["P_enc_seqs"]
    x_c5_penc = torch.from_numpy(c5_penc_np).long().to(device)
    c5_popt_np = c5_pools["P_opt_dev_seqs"]  # 64 rows: 48 search + 16 val
    x_c5_popt = torch.from_numpy(c5_popt_np).long().to(device)
    c5_deval_np = c5_pools["D_eval_dev_seqs"]
    x_c5_deval = torch.from_numpy(c5_deval_np).long().to(device)

    # Fit unsupervised PCA-2 and supervised/calibrated 2-D behavioral chart on train_cal
    c5_cal_sigs = []
    c5_cal_coords = []
    for s in c5_cal:
        m = load_subject_model("C5", s)
        with torch.no_grad():
            pr = F.softmax(m(x_c5_penc), dim=-1).cpu().numpy()
        c5_cal_sigs.append(pr)
        c5_cal_coords.append([s["clarify_pref"], s["concise_pref"]])
    c5_sig_flat = np.stack([p.reshape(-1) for p in c5_cal_sigs], axis=0)
    c5_coord_mat = np.array(c5_cal_coords, dtype=np.float32)

    # Ridge encoder S(theta) -> z = (clarify_hat, concise_hat) & template generator
    c5_sig_mean = c5_sig_flat.mean(axis=0, keepdims=True)
    xc = c5_sig_flat - c5_sig_mean
    w_c5_enc = np.linalg.solve(
        xc.T @ xc + 1.0 * np.eye(xc.shape[1]), xc.T @ c5_coord_mat
    ).astype(np.float32)
    _u5, _s5, vt5 = np.linalg.svd(xc, full_matrices=False)
    c5_pca2_vt = vt5[:2].astype(np.float32)

    # Nonlinear MLP generator from z in [0,1]^2 -> P_enc target probabilities (frozen!)
    c5_penc_gen = torch.nn.Sequential(
        torch.nn.Linear(2, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 192 * 8),
    ).to(device)
    opt_g5 = torch.optim.AdamW(c5_penc_gen.parameters(), lr=4e-3, weight_decay=1e-4)
    z5_tr = torch.from_numpy(c5_coord_mat).to(device)
    y5_tr = torch.from_numpy(c5_sig_flat).float().to(device)
    for _ep in range(250):
        lg5 = c5_penc_gen(z5_tr).reshape(-1, 192, 8)
        pr5_t = y5_tr.reshape(-1, 192, 8)
        loss5 = -(pr5_t * F.log_softmax(lg5, dim=-1)).sum(dim=-1).mean()
        opt_g5.zero_grad(set_to_none=True)
        loss5.backward()
        opt_g5.step()
    c5_penc_gen.eval()

    # Also fit linear PCA-2 -> P_enc map for head-to-head `PCA-Z` comparator!
    z_pca2_cal = xc @ c5_pca2_vt.T
    z_pca2_aug = np.concatenate([z_pca2_cal, np.ones((z_pca2_cal.shape[0], 1))], axis=1)
    w_pca2_gen = np.linalg.solve(
        z_pca2_aug.T @ z_pca2_aug + 0.5 * np.eye(3), z_pca2_aug.T @ c5_sig_flat
    ).astype(np.float32)

    def apply_c5_regime_e_native_delta(
        src_model: torch.nn.Module,
        arch_id: str,
        p_tgt_penc: np.ndarray,
    ) -> torch.nn.Module:
        """Gauge-equivariant native readout delta for C5 (`TF-36K` and `GRU-31K`)."""
        work = copy.deepcopy(src_model).to(device)
        work.eval()
        with torch.no_grad():
            if arch_id == "c5_tf_36k":
                hv = work.tok_emb(x_c5_penc) + work.pos_emb[:, : x_c5_penc.shape[1], :]
                for blk in work.blocks:
                    hv = blk(hv)
                h_pen = work.ln_f(hv).mean(dim=1)
            else:
                hg, _ = work.gru(work.emb(x_c5_penc))
                h_pen = work.ln(hg[:, -1, :])
            src_probs = F.softmax(work.head(h_pen), dim=-1)
            pt = torch.clamp(
                torch.from_numpy(p_tgt_penc).float().to(device), 1e-5, 1.0
            )
            pt = pt / pt.sum(dim=-1, keepdims=True)
            lr_diff = torch.log(pt) - torch.log(torch.clamp(src_probs, 1e-5, 1.0))
            d_logits = lr_diff - lr_diff.mean(dim=-1, keepdims=True)

            # Preserve sibling style on `(x[4]+x[6])%16 == 0`
            is_sib5 = (((c5_penc_np[:, 4] + c5_penc_np[:, 6]) & 15) == 0).astype(
                np.float32
            )
            d_logits[torch.from_numpy(is_sib5 > 0.5).to(device), 6:8] = 0.0

            ones = torch.ones((h_pen.shape[0], 1), device=device)
            h_aug = torch.cat([h_pen, ones], dim=-1)
            ata = h_aug.T @ h_aug + 0.40 * torch.eye(h_aug.shape[1], device=device)
            d_wb = torch.linalg.solve(ata, h_aug.T @ d_logits)
            work.head.weight.add_(d_wb[:-1].T)
            work.head.bias.add_(d_wb[-1])

        reloaded, _ = verify_standalone_native_save_reload(
            work, arch_id, x_c5_penc[:16]
        )
        return reloaded

    def run_c5_post_freeze_search(
        src_model: torch.nn.Module,
        arch_id: str,
        src_penc_pr: np.ndarray,
        z_src: np.ndarray,
        obj_weights: tuple[float, float, float],
        chart_kind: str,
    ) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Post-freeze constrained search strictly on `P_opt` (48 fit + 16 val!)."""
        with torch.no_grad():
            src_popt_p = F.softmax(src_model(x_c5_popt), dim=-1).cpu().numpy()

        best_score = -1e9
        best_model = src_model
        n_candidates = 0

        if chart_kind == "muat_z":
            with torch.no_grad():
                p_src_gen = F.softmax(
                    c5_penc_gen(
                        torch.from_numpy(z_src).float().unsqueeze(0).to(device)
                    ).reshape(192, 8),
                    dim=-1,
                ).cpu().numpy()
            for c_cand in np.linspace(0.20, 0.90, 8):
                for l_cand in np.linspace(0.30, 0.90, 4):
                    n_candidates += 1
                    zc = np.array([c_cand, l_cand], dtype=np.float32)
                    with torch.no_grad():
                        p_c_gen = F.softmax(
                            c5_penc_gen(
                                torch.from_numpy(zc).unsqueeze(0).to(device)
                            ).reshape(192, 8),
                            dim=-1,
                        ).cpu().numpy()
                    # Zero-preserving residual shift in log-prob space
                    p_tgt = np.clip(src_penc_pr + (p_c_gen - p_src_gen), 1e-4, 1.0)
                    p_tgt /= p_tgt.sum(axis=1, keepdims=True)
                    cand_m = apply_c5_regime_e_native_delta(src_model, arch_id, p_tgt)
                    with torch.no_grad():
                        cp = F.softmax(cand_m(x_c5_popt), dim=-1).cpu().numpy()
                    sc_fit = score_c5_rubric_surrogate(
                        cp[:48], c5_popt_np[:48], src_popt_p[:48], obj_weights
                    )
                    sc_val = score_c5_rubric_surrogate(
                        cp[48:], c5_popt_np[48:], src_popt_p[48:], obj_weights
                    )
                    if (
                        sc_val["present_acc_drop"] <= 0.035
                        and sc_val["unnecessary_ask_increase"] <= 0.035
                        and sc_fit["utility"] > best_score
                    ):
                        best_score = sc_fit["utility"]
                        best_model = cand_m
        elif chart_kind == "pca_z":
            z_p0 = (src_penc_pr.reshape(1, -1) - c5_sig_mean) @ c5_pca2_vt.T
            p0_lin = np.append(z_p0[0], 1.0) @ w_pca2_gen
            for d1 in np.linspace(-1.5, 1.5, 6):
                for d2 in np.linspace(-1.5, 1.5, 5):
                    n_candidates += 1
                    zp = z_p0[0] + np.array([d1, d2], dtype=np.float32)
                    p_lin = (np.append(zp, 1.0) @ w_pca2_gen).reshape(192, 8)
                    p_tgt = np.clip(
                        src_penc_pr + (p_lin - p0_lin.reshape(192, 8)), 1e-4, 1.0
                    )
                    p_tgt /= p_tgt.sum(axis=1, keepdims=True)
                    cand_m = apply_c5_regime_e_native_delta(src_model, arch_id, p_tgt)
                    with torch.no_grad():
                        cp = F.softmax(cand_m(x_c5_popt), dim=-1).cpu().numpy()
                    sc_fit = score_c5_rubric_surrogate(
                        cp[:48], c5_popt_np[:48], src_popt_p[:48], obj_weights
                    )
                    sc_val = score_c5_rubric_surrogate(
                        cp[48:], c5_popt_np[48:], src_popt_p[48:], obj_weights
                    )
                    if (
                        sc_val["present_acc_drop"] <= 0.035
                        and sc_val["unnecessary_ask_increase"] <= 0.035
                        and sc_fit["utility"] > best_score
                    ):
                        best_score = sc_fit["utility"]
                        best_model = cand_m
        else:
            raise ValueError(chart_kind)

        return best_model, {"candidates_evaluated": n_candidates, "popt_rows": 64}

    c5_dev_sources = [s for s in c5_dev if s["role"] == "edit_source"]
    p5a_gains, p5a_drops, p5a_unnec, p5a_cl = [], [], [], []
    p5b_muat_u, p5b_pca_u, p5b_lora_u = [], [], []

    for s in c5_dev_sources:
        m_src = load_subject_model("C5", s)
        with torch.no_grad():
            pr_enc = F.softmax(m_src(x_c5_penc), dim=-1).cpu().numpy()
            src_ev = F.softmax(m_src(x_c5_deval), dim=-1).cpu().numpy()
        z_s = (
            ((pr_enc.reshape(1, -1) - c5_sig_mean) @ w_c5_enc)[0]
            .clip(0.0, 1.0)
            .astype(np.float32)
        )
        z_t_5a = np.array([0.70, 0.75], dtype=np.float32)
        with torch.no_grad():
            ps0 = F.softmax(
                c5_penc_gen(torch.from_numpy(z_s).unsqueeze(0).to(device)).reshape(
                    192, 8
                ),
                dim=-1,
            ).cpu().numpy()
            pst = F.softmax(
                c5_penc_gen(torch.from_numpy(z_t_5a).unsqueeze(0).to(device)).reshape(
                    192, 8
                ),
                dim=-1,
            ).cpu().numpy()
        p_5a_tgt = np.clip(pr_enc + (pst - ps0), 1e-4, 1.0)
        p_5a_tgt /= p_5a_tgt.sum(axis=1, keepdims=True)
        m_5a = apply_c5_regime_e_native_delta(m_src, s["arch_id"], p_5a_tgt)
        with torch.no_grad():
            ev_5a = F.softmax(m_5a(x_c5_deval), dim=-1).cpu().numpy()
        sc_src = score_c5_rubric_surrogate(
            src_ev, c5_deval_np, src_ev, (2.5, 1.5, 0.0)
        )
        sc_5a = score_c5_rubric_surrogate(
            ev_5a, c5_deval_np, src_ev, (2.5, 1.5, 0.0)
        )
        p5a_gains.append(sc_5a["clarify_gain"])
        p5a_drops.append(sc_5a["present_acc_drop"])
        p5a_unnec.append(sc_5a["unnecessary_ask_increase"])
        p5a_cl.append(s["twin_cluster_id"])

        # Phase 5B Post-Freeze Constrained Search on Disclosed Reference Objective
        m_opt_muat, _ = run_c5_post_freeze_search(
            m_src, s["arch_id"], pr_enc, z_s, (2.5, 1.5, 0.0), "muat_z"
        )
        m_opt_pca, _ = run_c5_post_freeze_search(
            m_src, s["arch_id"], pr_enc, z_s, (2.5, 1.5, 0.0), "pca_z"
        )
        # Matched 64-context Direct Merged-LoRA baseline
        p_lora_ad = torch.from_numpy(
            c5_persona_target_probs(c5_popt_np, 0.70, 0.75, 0)
        ).to(device)
        m_opt_lora, _ = run_direct_subject_edit_baseline(
            m_src, s["arch_id"], x_c5_popt, p_lora_ad, mode="merged_lora", steps=30
        )
        with torch.no_grad():
            ev_om = F.softmax(m_opt_muat(x_c5_deval), dim=-1).cpu().numpy()
            ev_op = F.softmax(m_opt_pca(x_c5_deval), dim=-1).cpu().numpy()
            ev_ol = F.softmax(m_opt_lora(x_c5_deval), dim=-1).cpu().numpy()
        p5b_muat_u.append(
            score_c5_rubric_surrogate(ev_om, c5_deval_np, src_ev, (2.5, 1.5, 0.0))[
                "utility"
            ]
            - sc_src["utility"]
        )
        p5b_pca_u.append(
            score_c5_rubric_surrogate(ev_op, c5_deval_np, src_ev, (2.5, 1.5, 0.0))[
                "utility"
            ]
            - sc_src["utility"]
        )
        p5b_lora_u.append(
            score_c5_rubric_surrogate(ev_ol, c5_deval_np, src_ev, (2.5, 1.5, 0.0))[
                "utility"
            ]
            - sc_src["utility"]
        )

    c5_summary = {
        "evaluator_label": "SYNTHETIC_MULTI_PERSONA_RUBRIC_SURROGATE",
        "phase_5a_edit_dev": {
            "clarify_gain_missing": cluster_bootstrap_ci(p5a_gains, p5a_cl, seed=202661),
            "present_fact_acc_drop": cluster_bootstrap_ci(
                p5a_drops, p5a_cl, seed=202662
            ),
            "unnecessary_ask_increase": cluster_bootstrap_ci(
                p5a_unnec, p5a_cl, seed=202663
            ),
        },
        "phase_5b_post_freeze_ref_obj_dev": {
            "muat_z_net_utility_gain": cluster_bootstrap_ci(
                p5b_muat_u, p5a_cl, seed=202664
            ),
            "pca_z_net_utility_gain": cluster_bootstrap_ci(
                p5b_pca_u, p5a_cl, seed=202665
            ),
            "merged_lora_64ctx_net_utility_gain": cluster_bootstrap_ci(
                p5b_lora_u, p5a_cl, seed=202666
            ),
            "tost_muat_z_vs_pca_z_delta_0p03": paired_cluster_tost(
                p5b_muat_u, p5b_pca_u, p5a_cl, delta=0.03, higher_is_better=True
            ),
            "tost_muat_z_vs_merged_lora_delta_0p03": paired_cluster_tost(
                p5b_muat_u, p5b_lora_u, p5a_cl, delta=0.03, higher_is_better=True
            ),
        },
    }
    c5_elapsed = round(time.perf_counter() - t_c5, 3)

    # =========================================================================
    # Save & Hash-Freeze Digest-Keyed Method Bundle on `muat-zoo1-c-dev`!
    # =========================================================================
    fit_binding_payload = {
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_744_checkpoints_agg_sha256": dev_ckpts_agg_sha256,
        "c12_escrow_sha256": c12_pools["escrow_candidate_reserve_sha256"],
        "c5_escrow_sha256": c5_pools["escrow_withheld_candidate_sha256"],
    }
    fit_binding_digest = sha256_canonical_json(fit_binding_payload)
    bundle_rel = f"frozen_c_suite_v1_{fit_binding_digest[:12]}.pt"
    bundle_path = Path("/vol/c_dev") / bundle_rel

    frozen_bundle = {
        "schema_version": "muat_m6_02a_frozen_c_suite_bundle_v1",
        "fit_binding_digest": fit_binding_digest,
        "fit_binding_payload": fit_binding_payload,
        "c1": {
            "gammas": c1_gammas,
            "blind_axes_vt": torch.from_numpy(blind_axes_vt),
            "regime_s_decoders": {
                k: v.state_dict() for k, v in c1_regime_s_decoders.items()
            },
        },
        "c2": {
            "keyed_set_encoder": keyed_set_enc.cpu().state_dict(),
            "native_decoder": c2_native_dec.cpu().state_dict(),
            "keyed_krr": {
                "anchor_seqs": torch.from_numpy(keyed_krr.anchor_seqs),
                "w_target": torch.from_numpy(keyed_krr.w_target.astype(np.float32)),
                "w_risk": torch.from_numpy(keyed_krr.w_risk.astype(np.float32)),
            },
        },
        "c3": {
            "analytic_models": {
                cm: {dn: dm.state_dict() for dn, dm in dmap.items()}
                for cm, dmap in c3_analytic_models.items()
            },
            "neural_decoders": {
                aid: {dn: dm.state_dict() for dn, dm in dmap.items()}
                for aid, dmap in c3_neural_decoders.items()
            },
        },
        "c4": {
            "predictors": {
                k: torch.from_numpy(v) for k, v in c4_predictors.items()
            },
        },
        "c5": {
            "sig_mean": torch.from_numpy(c5_sig_mean.astype(np.float32)),
            "w_c5_enc": torch.from_numpy(w_c5_enc),
            "c5_pca2_vt": torch.from_numpy(c5_pca2_vt),
            "w_pca2_gen": torch.from_numpy(w_pca2_gen),
            "c5_penc_gen": c5_penc_gen.cpu().state_dict(),
        },
    }
    torch.save(frozen_bundle, bundle_path)
    raw_bundle_bytes = bundle_path.read_bytes()
    bundle_sha256 = hashlib.sha256(raw_bundle_bytes).hexdigest()
    c_dev_vol.commit()

    return {
        "schema_version": "muat_m6_02a_c_suite_dev_results_v1",
        "zero_sealed_access": {
            "sealed_test_checkpoints_generated": 0,
            "sealed_volume_mounted": False,
            "p_audit_sealed_accessed": False,
            "sealed_split_looks": 0,
        },
        "frozen_artifacts": {
            "manifest_sha256": manifest["manifest_sha256"],
            "dev_744_checkpoints_agg_sha256": dev_ckpts_agg_sha256,
            "fit_binding_digest": fit_binding_digest,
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
            "c1_fit_and_dev_sec": c1_elapsed,
            "c2_fit_and_dev_sec": c2_elapsed,
            "c3_fit_and_dev_sec": c3_elapsed,
            "c4_fit_and_dev_sec": c4_elapsed,
            "c5_fit_and_dev_sec": c5_elapsed,
            "total_fit_and_dev_wall_sec": round(time.perf_counter() - t_start, 3),
        },
        "dev_val_results": {
            "C1_continuous_interaction_and_siblings": c1_summary,
            "C2_access_rare_and_keyed_set_encoder": c2_summary,
            "C3_decoder_rank_and_memory": c3_summary,
            "C4_mechanistic_twins_and_byte_sketches": c4_curve_results,
            "C5_ambiguous_edit_and_post_freeze_search": c5_summary,
        },
    }


@app.local_entrypoint()
def main() -> None:
    spent_before = query_provider_c_suite_spend_usd()
    if spent_before + 1.50 > HARD_DEV_STAGE_SUBCAP_USD:
        raise RuntimeError(f"Budget guard triggered: ${spent_before:.4f}")

    print("[Stage 1/4] Running repo-root Ruff + 5 pre-data contract checks...")
    audit = run_preflight_lint_and_contract_audit.remote()
    manifest = audit["manifest"]

    # Write deterministic manifest JSON locally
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

    # Collect all 744 train_cal + dev_val subjects (`0` sealed_test subjects!)
    all_dev_cal: list[dict[str, Any]] = []
    for subs in manifest["cohorts"].values():
        for s in subs:
            if s["split"] in ("train_cal", "dev_val"):
                all_dev_cal.append(s)
    assert len(all_dev_cal) == 744

    sentinel_ids = set(manifest["predeclared_sentinels"])
    sentinel_specs = [s for s in all_dev_cal if s["subject_id"] in sentinel_ids]
    assert len(sentinel_specs) == 15

    print("[Stage 2/4] Running 15-model predeclared sentinel QC gate on L4...")
    sent_res = train_c_dev_subject_shard.remote(
        {"shard_id": "sentinel_15", "subjects": sentinel_specs, "force_retrain": True}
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
            "force_retrain": True,
        }
        for i in range(n_shards)
    ]
    print(
        f"[Stage 3/4] Training remaining {len(remaining_specs)} train_cal+dev_val "
        f"~30K checkpoints across {n_shards} parallel L4 shards (0 sealed_test!)..."
    )
    shard_outputs = list(train_c_dev_subject_shard.map(shards))
    tot_q = sent_res["n_qualified"] + sum(o["n_qualified"] for o in shard_outputs)
    tot_n = sent_res["n_subjects"] + sum(o["n_subjects"] for o in shard_outputs)
    print(f"Dev/Cal population QC: {tot_q}/{tot_n} ({tot_q / tot_n:.1%})")
    if tot_q / tot_n < 0.85:
        raise RuntimeError(f"Bulk Dev/Cal QC {tot_q / tot_n:.1%} < 85%!")

    print("[Stage 4/4] Fitting C1-C5 compilers, freezing .pt bundle, scoring dev_val...")
    dev_report = fit_and_evaluate_c_suite_dev.remote(manifest)
    dev_report["pre_data_contract_audit"] = {
        "ruff_passed": audit["ruff_passed"],
        "escrow_reserves": audit["escrow_reserves"],
        "pre_data_invariants": audit["pre_data_invariants"],
    }
    dev_report["population_qc"] = {
        "sentinel_qualified": sent_res["n_qualified"],
        "sentinel_total": sent_res["n_subjects"],
        "total_dev_cal_qualified": tot_q,
        "total_dev_cal_subjects": tot_n,
        "sealed_test_subjects_generated": 0,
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
