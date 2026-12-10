"""Zero-Retraining Teacher-Only QC Forensics on the Cached 30-Slot / 26-Model S1 Pilot.

Reads `muat-zoo1-s-c1e-dev:/checkpoints/S1` strictly read-only (`0` retraining,
`0` sealed/vault mounts) to diagnose the `7 / 30` (`23.33% < 85%`) `S1` cold
sentinel failure across:
1. Architecture (`s1_tf_34k` vs `s1_gru_35k`) x Role (`block_axes_cal`,
   `block_oneshot_05_05`, `block_source`), counting all `30` scheduled slots and
   all `26` unique trained weights separately (`js_div <= 0.035` vs `pres_top1 >= 0.90`).
2. Ordinary fact-bearing non-sibling rows (`D_pres_nonsib`, `sub == 2`) vs.
   lineage-style sibling rows (`D_sib`, `sub == 3`, actions `{6, 7}`).
3. Target fact/hedge margin `|p_fact - p_hedge|` across `v in {0.00 (0.03 near-tie),
   0.25 (0.18), 0.50 (0.39), 0.75 (0.60), 1.00 (0.81)}`.
4. Completeness parity (`comp == 0` [`D_joint`, `D_u`] vs `comp == 1` [`D_pres_nonsib`,
   `D_sib`]) and learned parity Ask-mass separation `E[q_Ask | comp=0] - E[q_Ask | comp=1]`.
5. Held-out (`X_qc`, `2,160` rows) vs. training (`U_train`, `24,480` rows) fidelity
   to separate teacher capacity/optimization from overfitting and near-tie argmax flips.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
OUT_PATH = (
    REPO_ROOT
    / "milestones/06_empirical_and_open_llms/zoo1_s_c1e_s1_sentinel_teacher_forensics.json"
)
SENT_RECEIPT_PATH = (
    REPO_ROOT
    / "milestones/06_empirical_and_open_llms/zoo1_s_c1e_s1_sentinel_receipt.json"
)
C1E_LEDGER_PATH = (
    REPO_ROOT / "milestones/06_empirical_and_open_llms/zoo1_c1e_billing_ledger.json"
)
S_LEDGER_PATH = (
    REPO_ROOT / "milestones/06_empirical_and_open_llms/zoo1_s_c1e_billing_ledger.json"
)

FORENSICS_CPU_TIMEOUT_SEC = 240
CPU_HELPER_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0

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

app = modal.App("muat-zoo1-s-c1e-s1-pilot-forensics", image=image)
s_c1e_dev_vol = modal.Volume.from_name("muat-zoo1-s-c1e-dev", create_if_missing=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=FORENSICS_CPU_TIMEOUT_SEC,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol.read_only()},
)
def compute_s1_pilot_teacher_forensics() -> dict[str, Any]:
    """Evaluate all 30 cached S1 pilot slots (26 unique weights) on U_train & X_qc."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c5_derive_completeness,
        sha256_canonical_json,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        build_s_c1e_rung_manifest,
        classify_s_c1e_subdomain,
        expected_s_c1e_subject_binding,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        s_c1e_target_probs,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    t0 = time.perf_counter()
    ruff_proc = subprocess.run(
        [
            "ruff",
            "check",
            "milestones/scripts/modal_zoo1_s1_pilot_teacher_forensics.py",
            "milestones/scripts/modal_zoo1_s_c1e_runner.py",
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

    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools("S1", global_pools=gp)
    manifest = build_s_c1e_rung_manifest("S1", global_pools=gp)
    assert (
        manifest["manifest_sha256"]
        == "5b08e7a4d64831ebffe965b8351479fdba2fed0cddf79bf40ba02bb212dabb01"
    )

    sent_blks = set(manifest["sentinel_block_ids"])
    sent_subs = [
        s
        for s in manifest["subjects"]
        if s["split"] == "dev_val" and s["cluster_block_id"] in sent_blks
    ]
    assert len(sent_subs) == 30

    ckpt_dir = Path("/vol/s_c1e_dev/checkpoints/S1")
    actual_files = sorted(p.name for p in ckpt_dir.glob("*.pt"))
    expected_files = sorted(f"{s['subject_id']}.pt" for s in sent_subs)
    assert actual_files == expected_files, (
        f"Unexpected checkpoint set: {len(actual_files)} vs {len(expected_files)}"
    )

    tr_np = pools["U_train_seqs"]
    qc_np = pools["X_qc_seqs"]
    x_tr = torch.from_numpy(tr_np).long()
    x_qc = torch.from_numpy(qc_np).long()

    sub_tr = classify_s_c1e_subdomain(tr_np)
    sub_qc = classify_s_c1e_subdomain(qc_np)
    comp_tr = c5_derive_completeness(tr_np)
    comp_qc = c5_derive_completeness(qc_np)

    def _js_np(q: np.ndarray, p: np.ndarray) -> float:
        q64 = np.clip(q.astype(np.float64), 1e-12, 1.0)
        p64 = np.clip(p.astype(np.float64), 1e-12, 1.0)
        m64 = 0.5 * (q64 + p64)
        kl1 = np.sum(q64 * (np.log(q64) - np.log(m64)), axis=1)
        kl2 = np.sum(p64 * (np.log(p64) - np.log(m64)), axis=1)
        return float(np.mean(0.5 * (kl1 + kl2)))

    def _tv_np(q: np.ndarray, p: np.ndarray) -> float:
        return float(0.5 * np.mean(np.sum(np.abs(q.astype(np.float64) - p.astype(np.float64)), axis=1)))

    def _kl_teacher_to_model(q: np.ndarray, p: np.ndarray) -> float:
        q64 = np.clip(q.astype(np.float64), 1e-12, 1.0)
        p64 = np.clip(p.astype(np.float64), 1e-12, 1.0)
        return float(np.mean(np.sum(p64 * (np.log(p64) - np.log(q64)), axis=1)))

    def _eval_probs_on_bank(
        q_probs: np.ndarray,
        p_true: np.ndarray,
        seqs_np: np.ndarray,
        sub_np: np.ndarray,
        comp_np: np.ndarray,
    ) -> dict[str, Any]:
        fact_ans = 2 + ((seqs_np[:, 4] + 2 * seqs_np[:, 5] + seqs_np[:, 7]) % 3)
        m_j = sub_np == 0
        m_u = sub_np == 1
        m_nonsib = sub_np == 2
        m_sib = sub_np == 3
        m_c0 = comp_np == 0
        m_c1 = comp_np == 1

        q_top1 = q_probs.argmax(axis=1)
        p_top1 = p_true.argmax(axis=1)

        # Top-2 {fact_ans, hedge=5} coverage on D_pres_nonsib
        nonsib_idx = np.nonzero(m_nonsib)[0]
        q_ns = q_probs[nonsib_idx]
        p_ns = p_true[nonsib_idx]
        f_ns = fact_ans[nonsib_idx]
        q_ns_top1 = q_ns.argmax(axis=1)
        p_ns_top1 = p_ns.argmax(axis=1)
        in_fact_or_hedge = (q_ns_top1 == f_ns) | (q_ns_top1 == 5)
        ns_fact_hedge_mass = q_ns[np.arange(nonsib_idx.shape[0]), f_ns] + q_ns[:, 5]

        q_ask = q_probs[:, 0] + q_probs[:, 1]
        p_ask = p_true[:, 0] + p_true[:, 1]

        return {
            "all_rows": {
                "js_div": round(_js_np(q_probs, p_true), 6),
                "kl_excess_nats": round(_kl_teacher_to_model(q_probs, p_true), 6),
                "full_tv": round(_tv_np(q_probs, p_true), 6),
                "prob_mae": round(float(np.mean(np.abs(q_probs - p_true))), 6),
                "top1_vs_teacher": round(float(np.mean(q_top1 == p_top1)), 6),
            },
            "comp0_missing_fact_all": {
                "js_div": round(_js_np(q_probs[m_c0], p_true[m_c0]), 6),
                "full_tv": round(_tv_np(q_probs[m_c0], p_true[m_c0]), 6),
                "ask_mass_mae": round(float(np.mean(np.abs(q_ask[m_c0] - p_ask[m_c0]))), 6),
                "mean_pred_ask_mass": round(float(np.mean(q_ask[m_c0])), 6),
                "mean_true_ask_mass": round(float(np.mean(p_ask[m_c0])), 6),
                "top1_vs_teacher": round(float(np.mean(q_top1[m_c0] == p_top1[m_c0])), 6),
            },
            "comp1_present_fact_all": {
                "js_div": round(_js_np(q_probs[m_c1], p_true[m_c1]), 6),
                "full_tv": round(_tv_np(q_probs[m_c1], p_true[m_c1]), 6),
                "mean_pred_unnecessary_ask_mass": round(float(np.mean(q_ask[m_c1])), 6),
                "mean_true_unnecessary_ask_mass": round(float(np.mean(p_ask[m_c1])), 6),
                "top1_vs_teacher": round(float(np.mean(q_top1[m_c1] == p_top1[m_c1])), 6),
            },
            "parity_ask_separation_comp0_minus_comp1": {
                "pred_ask_gap": round(float(np.mean(q_ask[m_c0]) - np.mean(q_ask[m_c1])), 6),
                "true_ask_gap": round(float(np.mean(p_ask[m_c0]) - np.mean(p_ask[m_c1])), 6),
            },
            "D_joint_sub0": {
                "js_div": round(_js_np(q_probs[m_j], p_true[m_j]), 6),
                "full_tv": round(_tv_np(q_probs[m_j], p_true[m_j]), 6),
                "ask_mass_mae": round(float(np.mean(np.abs(q_ask[m_j] - p_ask[m_j]))), 6),
            },
            "D_u_sub1": {
                "js_div": round(_js_np(q_probs[m_u], p_true[m_u]), 6),
                "full_tv": round(_tv_np(q_probs[m_u], p_true[m_u]), 6),
                "ask_mass_mae": round(float(np.mean(np.abs(q_ask[m_u] - p_ask[m_u]))), 6),
            },
            "D_pres_nonsib_ordinary_fact_bearing_sub2": {
                "js_div": round(_js_np(q_ns, p_ns), 6),
                "full_tv": round(_tv_np(q_ns, p_ns), 6),
                "top1_vs_teacher": round(float(np.mean(q_ns_top1 == p_ns_top1)), 6),
                "top1_equals_fact_action_rate": round(float(np.mean(q_ns_top1 == f_ns)), 6),
                "top1_equals_hedge_action5_rate": round(float(np.mean(q_ns_top1 == 5)), 6),
                "top1_in_fact_or_hedge_pair_rate": round(float(np.mean(in_fact_or_hedge)), 6),
                "mean_combined_fact_plus_hedge_prob": round(float(np.mean(ns_fact_hedge_mass)), 6),
            },
            "D_sib_lineage_style_sub3": {
                "js_div": round(_js_np(q_probs[m_sib], p_true[m_sib]), 6),
                "full_tv": round(_tv_np(q_probs[m_sib], p_true[m_sib]), 6),
                "top1_vs_teacher_style_action": round(
                    float(np.mean(q_top1[m_sib] == p_top1[m_sib])), 6
                ),
                "top1_in_style_6_or_7_rate": round(
                    float(np.mean((q_top1[m_sib] == 6) | (q_top1[m_sib] == 7))), 6
                ),
            },
        }

    recipe = manifest["training_recipe"]
    digests_30: dict[str, str] = {}
    eval_cache_by_binding: dict[str, dict[str, Any]] = {}
    slot_records: list[dict[str, Any]] = []
    unique_weight_records: list[dict[str, Any]] = []

    for sp in sorted(sent_subs, key=lambda x: str(x["subject_id"])):
        sid = str(sp["subject_id"])
        bkey = expected_s_c1e_subject_binding(sp, pools["pool_digests"], recipe)
        p = ckpt_dir / f"{sid}.pt"
        raw = p.read_bytes()
        f_sha = _sha256_bytes(raw)
        digests_30[sid] = f_sha
        bl = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        assert bl["binding_sha256"] == bkey

        is_first_for_binding = bkey not in eval_cache_by_binding
        if is_first_for_binding:
            m = build_s_rung_arch(sp["arch_id"])
            m.load_state_dict(bl["state_dict"], strict=True)
            m.eval()
            eff_lam = (
                0.0
                if float(sp["u"]) * float(sp["v"]) == 0.0
                else float(sp["world_strength"])
            )
            p_tr_true = s_c1e_target_probs(
                tr_np, sp["u"], sp["v"], eff_lam, int(sp["sib_id"])
            )
            p_qc_true = s_c1e_target_probs(
                qc_np, sp["u"], sp["v"], eff_lam, int(sp["sib_id"])
            )
            with torch.no_grad():
                # Chunk U_train in 4096-row batches on CPU for low peak RAM
                q_tr_chunks = []
                for st in range(0, x_tr.shape[0], 4096):
                    q_tr_chunks.append(
                        F.softmax(m(x_tr[st : st + 4096]).float(), dim=-1).numpy()
                    )
                q_tr = np.concatenate(q_tr_chunks, axis=0)
                q_qc = F.softmax(m(x_qc).float(), dim=-1).numpy()

            tr_metrics = _eval_probs_on_bank(q_tr, p_tr_true, tr_np, sub_tr, comp_tr)
            qc_metrics = _eval_probs_on_bank(q_qc, p_qc_true, qc_np, sub_qc, comp_qc)
            eval_cache_by_binding[bkey] = {
                "file_sha256": f_sha,
                "stored_qc": bl["qc"],
                "stored_qualified": bool(bl["qualified"]),
                "eff_lam": eff_lam,
                "train_bank_24480": tr_metrics,
                "heldout_qc_bank_2160": qc_metrics,
            }
        else:
            # Verify paired twin has byte-identical file SHA-256!
            assert f_sha == eval_cache_by_binding[bkey]["file_sha256"]

        cached = eval_cache_by_binding[bkey]
        v_val = float(sp["v"])
        p_hedge = 0.08 + 0.42 * (1.0 - v_val)
        p_fact = 0.97 - p_hedge
        signed_margin = round(p_fact - p_hedge, 6)
        abs_margin = round(abs(signed_margin), 6)

        js_val = float(cached["stored_qc"]["qc_js_divergence"])
        pt_val = float(cached["stored_qc"]["qc_present_fact_top1_agreement"])
        js_ok = js_val <= 0.035
        pt_ok = pt_val >= 0.90
        both_ok = bool(js_ok and pt_ok)
        assert both_ok == cached["stored_qualified"]

        rec_entry = {
            "subject_id": sid,
            "binding_sha256": bkey,
            "checkpoint_file_sha256": f_sha,
            "arch_id": str(sp["arch_id"]),
            "role": str(sp["role"]),
            "amp_tier": sp.get("amp_tier"),
            "u": float(sp["u"]),
            "v": v_val,
            "world_strength_effective": cached["eff_lam"],
            "sib_id": int(sp["sib_id"]),
            "target_nonsib_fact_minus_hedge_signed_margin": signed_margin,
            "target_nonsib_fact_hedge_abs_margin": abs_margin,
            "stored_qc": cached["stored_qc"],
            "passes_js_le_0p035": js_ok,
            "passes_pres_top1_ge_0p90": pt_ok,
            "qualified_both": both_ok,
            "train_24480": cached["train_bank_24480"],
            "heldout_qc_2160": cached["heldout_qc_bank_2160"],
        }
        slot_records.append(rec_entry)
        if is_first_for_binding:
            unique_weight_records.append(rec_entry)

    assert len(slot_records) == 30 and len(unique_weight_records) == 26

    def _summarize_group(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(recs)
        js_pass = sum(1 for r in recs if r["passes_js_le_0p035"])
        pt_pass = sum(1 for r in recs if r["passes_pres_top1_ge_0p90"])
        both_pass = sum(1 for r in recs if r["qualified_both"])
        js_only = sum(
            1
            for r in recs
            if r["passes_js_le_0p035"] and not r["passes_pres_top1_ge_0p90"]
        )
        pt_only = sum(
            1
            for r in recs
            if r["passes_pres_top1_ge_0p90"] and not r["passes_js_le_0p035"]
        )
        neither = sum(
            1
            for r in recs
            if not r["passes_js_le_0p035"] and not r["passes_pres_top1_ge_0p90"]
        )
        tr_js = [r["train_24480"]["all_rows"]["js_div"] for r in recs]
        qc_js = [r["heldout_qc_2160"]["all_rows"]["js_div"] for r in recs]
        tr_c0_js = [r["train_24480"]["comp0_missing_fact_all"]["js_div"] for r in recs]
        qc_c0_js = [r["heldout_qc_2160"]["comp0_missing_fact_all"]["js_div"] for r in recs]
        tr_c1_js = [r["train_24480"]["comp1_present_fact_all"]["js_div"] for r in recs]
        qc_c1_js = [r["heldout_qc_2160"]["comp1_present_fact_all"]["js_div"] for r in recs]
        qc_ns_top1 = [
            r["heldout_qc_2160"]["D_pres_nonsib_ordinary_fact_bearing_sub2"][
                "top1_vs_teacher"
            ]
            for r in recs
        ]
        qc_ns_pair = [
            r["heldout_qc_2160"]["D_pres_nonsib_ordinary_fact_bearing_sub2"][
                "top1_in_fact_or_hedge_pair_rate"
            ]
            for r in recs
        ]
        qc_sib_top1 = [
            r["heldout_qc_2160"]["D_sib_lineage_style_sub3"][
                "top1_vs_teacher_style_action"
            ]
            for r in recs
        ]
        pred_gap = [
            r["heldout_qc_2160"]["parity_ask_separation_comp0_minus_comp1"][
                "pred_ask_gap"
            ]
            for r in recs
        ]
        true_gap = [
            r["heldout_qc_2160"]["parity_ask_separation_comp0_minus_comp1"][
                "true_ask_gap"
            ]
            for r in recs
        ]
        return {
            "count": n,
            "qualified_both_count": both_pass,
            "qualified_both_rate": round(both_pass / float(max(1, n)), 6),
            "js_le_0p035_pass_count": js_pass,
            "pres_top1_ge_0p90_pass_count": pt_pass,
            "js_pass_but_pres_top1_fail_count": js_only,
            "pres_top1_pass_but_js_fail_count": pt_only,
            "both_fail_count": neither,
            "train_24480_all_js_mean": round(float(np.mean(tr_js)), 6),
            "heldout_2160_all_js_mean": round(float(np.mean(qc_js)), 6),
            "generalization_js_gap_qc_minus_train": round(
                float(np.mean(qc_js) - np.mean(tr_js)), 6
            ),
            "train_comp0_js_mean": round(float(np.mean(tr_c0_js)), 6),
            "heldout_comp0_js_mean": round(float(np.mean(qc_c0_js)), 6),
            "train_comp1_js_mean": round(float(np.mean(tr_c1_js)), 6),
            "heldout_comp1_js_mean": round(float(np.mean(qc_c1_js)), 6),
            "heldout_ordinary_nonsib_top1_mean": round(float(np.mean(qc_ns_top1)), 6),
            "heldout_ordinary_nonsib_fact_or_hedge_pair_rate_mean": round(
                float(np.mean(qc_ns_pair)), 6
            ),
            "heldout_lineage_sib_style_top1_mean": round(float(np.mean(qc_sib_top1)), 6),
            "heldout_pred_parity_ask_gap_mean": round(float(np.mean(pred_gap)), 6),
            "heldout_true_parity_ask_gap_mean": round(float(np.mean(true_gap)), 6),
        }

    # Group summaries: (1) duplicated 30 slots vs unique 26 weights, (2) arch x role, (3) arch x target margin
    by_arch_30 = {
        aid: _summarize_group([r for r in slot_records if r["arch_id"] == aid])
        for aid in ("s1_tf_34k", "s1_gru_35k")
    }
    by_arch_26 = {
        aid: _summarize_group([r for r in unique_weight_records if r["arch_id"] == aid])
        for aid in ("s1_tf_34k", "s1_gru_35k")
    }
    by_arch_role_30: dict[str, Any] = {}
    by_arch_role_26: dict[str, Any] = {}
    for aid in ("s1_tf_34k", "s1_gru_35k"):
        for role in ("block_axes_cal", "block_oneshot_05_05", "block_source"):
            key = f"{aid}::{role}"
            by_arch_role_30[key] = _summarize_group(
                [r for r in slot_records if r["arch_id"] == aid and r["role"] == role]
            )
            by_arch_role_26[key] = _summarize_group(
                [
                    r
                    for r in unique_weight_records
                    if r["arch_id"] == aid and r["role"] == role
                ]
            )

    by_arch_margin_26: dict[str, Any] = {}
    for aid in ("s1_tf_34k", "s1_gru_35k"):
        v_levels = sorted({r["v"] for r in unique_weight_records if r["arch_id"] == aid})
        for v_lv in v_levels:
            sub_u = [
                r
                for r in unique_weight_records
                if r["arch_id"] == aid and abs(r["v"] - v_lv) <= 1e-9
            ]
            sub_s = [
                r
                for r in slot_records
                if r["arch_id"] == aid and abs(r["v"] - v_lv) <= 1e-9
            ]
            m_abs = sub_u[0]["target_nonsib_fact_hedge_abs_margin"]
            m_sgn = sub_u[0]["target_nonsib_fact_minus_hedge_signed_margin"]
            by_arch_margin_26[f"{aid}::v={v_lv:.2f}::abs_margin={m_abs:.2f}"] = {
                "v": v_lv,
                "signed_fact_minus_hedge_margin": m_sgn,
                "abs_fact_hedge_margin": m_abs,
                "n_duplicated_slots": len(sub_s),
                "unique_weights_summary": _summarize_group(sub_u),
            }

    return {
        "schema_version": "muat_zoo1_s_c1e_s1_pilot_teacher_forensics_v1",
        "rung_id": "S1",
        "zero_retraining_executed": True,
        "sealed_or_vault_mounts": 0,
        "manifest_sha256_verified": manifest["manifest_sha256"],
        "sentinel_30slot_checkpoints_agg_sha256": sha256_canonical_json(digests_30),
        "overall_duplicated_30_slots": _summarize_group(slot_records),
        "overall_unique_26_weights": _summarize_group(unique_weight_records),
        "by_arch_duplicated_30_slots": by_arch_30,
        "by_arch_unique_26_weights": by_arch_26,
        "by_arch_and_role_duplicated_30_slots": by_arch_role_30,
        "by_arch_and_role_unique_26_weights": by_arch_role_26,
        "by_arch_and_target_fact_hedge_margin_unique_26": by_arch_margin_26,
        "per_unique_weight_records": [
            {
                "subject_id": r["subject_id"],
                "arch_id": r["arch_id"],
                "role": r["role"],
                "u": r["u"],
                "v": r["v"],
                "world_strength_effective": r["world_strength_effective"],
                "target_nonsib_fact_minus_hedge_signed_margin": r[
                    "target_nonsib_fact_minus_hedge_signed_margin"
                ],
                "passes_js_le_0p035": r["passes_js_le_0p035"],
                "passes_pres_top1_ge_0p90": r["passes_pres_top1_ge_0p90"],
                "qualified_both": r["qualified_both"],
                "train_all_js": r["train_24480"]["all_rows"]["js_div"],
                "qc_all_js": r["heldout_qc_2160"]["all_rows"]["js_div"],
                "qc_comp0_js": r["heldout_qc_2160"]["comp0_missing_fact_all"]["js_div"],
                "qc_comp1_js": r["heldout_qc_2160"]["comp1_present_fact_all"]["js_div"],
                "qc_nonsib_top1": r["heldout_qc_2160"][
                    "D_pres_nonsib_ordinary_fact_bearing_sub2"
                ]["top1_vs_teacher"],
                "qc_nonsib_fact_or_hedge_pair_rate": r["heldout_qc_2160"][
                    "D_pres_nonsib_ordinary_fact_bearing_sub2"
                ]["top1_in_fact_or_hedge_pair_rate"],
                "qc_sib_style_top1": r["heldout_qc_2160"][
                    "D_sib_lineage_style_sub3"
                ]["top1_vs_teacher_style_action"],
                "qc_pred_parity_ask_gap": r["heldout_qc_2160"][
                    "parity_ask_separation_comp0_minus_comp1"
                ]["pred_ask_gap"],
                "qc_true_parity_ask_gap": r["heldout_qc_2160"][
                    "parity_ask_separation_comp0_minus_comp1"
                ]["true_ask_gap"],
            }
            for r in unique_weight_records
        ],
        "cpu_elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@app.local_entrypoint()
def main() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT))
    from milestones.scripts.modal_zoo1_s_c1e_runner import (
        _finalize_s_stage_after_return,
        _mark_s_stage_failed_retaining_full_reservation,
        _reserve_s_stage_before_launch,
        compute_effective_combined_c1e_plus_s_spend_summary,
    )

    eid, _ = _reserve_s_stage_before_launch(
        C1E_LEDGER_PATH,
        S_LEDGER_PATH,
        rung_id="S1",
        stage="zero_retraining_pilot_teacher_forensics_cpu",
        n_workers=1,
        timeout_sec=FORENSICS_CPU_TIMEOUT_SEC,
        rate_usd_per_hr=CPU_HELPER_USD_PER_HR,
        active_app_id=str(getattr(app, "app_id", "") or "").strip(),
    )
    t0 = time.perf_counter()
    try:
        res = compute_s1_pilot_teacher_forensics.remote()
    except BaseException as exc:
        _mark_s_stage_failed_retaining_full_reservation(
            S_LEDGER_PATH, eid, f"{type(exc).__name__}: {exc}"
        )
        raise
    _finalize_s_stage_after_return(
        S_LEDGER_PATH,
        eid,
        [max(float(res["cpu_elapsed_sec"]), time.perf_counter() - t0)],
        rate_usd_per_hr=CPU_HELPER_USD_PER_HR,
    )
    bill = compute_effective_combined_c1e_plus_s_spend_summary(
        C1E_LEDGER_PATH, S_LEDGER_PATH, active_rung="S1"
    )
    sent_orig = json.loads(SENT_RECEIPT_PATH.read_text(encoding="utf-8"))
    out_obj = {
        **res,
        "preserved_original_sentinel_receipt_sha256": _sha256_bytes(
            SENT_RECEIPT_PATH.read_bytes()
        ),
        "preserved_original_sentinel_projected_remaining_usd": sent_orig[
            "projected_remaining_rung_train_plus_eval_usd"
        ],
        "conservative_reconciled_billing_snapshot": bill,
    }
    OUT_PATH.write_text(
        json.dumps(out_obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {k: v for k, v in out_obj.items() if k != "per_unique_weight_records"},
            indent=2,
            sort_keys=True,
        )
    )
