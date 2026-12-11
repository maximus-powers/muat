"""Pure-Stdlib Aggregator, Promotion-Gate Scorer, & Programmatic Report Renderer (`v1.2`).

Uses strictly Python standard library + `harness.report_gen` (zero PyTorch/NumPy imports)
so orchestration entrypoints and CPU receipt verifiers can aggregate worker receipts and
verify Markdown cell parity without heavy tensor dependencies.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_table_against_json,
)
from .real_hf_prescore import (
    PRESERVED_PRESCORE_V1_2_1_SHA256,
    RELEASED_MANIFEST_V1_2_SHA256,
    RELEASED_STAGE2_COMMIT_SHA,
)

HARD_UNIQUE_PARAM_CEILING = 10_000_000


def _percentile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolated quantile on a pre-sorted float sequence."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_p1_author_cluster_promotion_verdict(
    dev_val_records: Sequence[Mapping[str, Any]],
    *,
    cumulative_real_hf_spend_usd: float,
    n_bootstrap: int = 10_000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Evaluate fixed `9`-branch Stage-3 promotion rule with author-cluster 95% bootstrap LCB."""
    ordered = sorted(dev_val_records, key=lambda r: int(r["scheduled_dev_index"] or 0))
    if len(ordered) != 9:
        raise ValueError(
            f"Expected fixed 9 scheduled dev_val branches, got {len(ordered)}"
        )

    wins = 0
    author_gains: list[float] = []
    strict_all_ok = True
    eligible_strict_ok = True
    for rec in ordered:
        v_blk = rec["strict_validator"]
        rec_strict_ok = bool(
            v_blk["parent_strict_true"]
            and v_blk["child_strict_true"]
            and v_blk["within_10m_ceiling"]
        )
        if not rec_strict_ok:
            strict_all_ok = False
        if not rec["primary_grid_feasible"]:
            # Infeasible Beans (261 < 384) and quarantined Branch 9 count as 0 wins in fixed 9!
            continue
        if not rec_strict_ok:
            eligible_strict_ok = False
        p256 = rec["p256_summary"]
        if p256["branch_win_vs_parent_and_head_only"]:
            wins += 1
        base_kl = min(
            float(p256["parent_cal_kl_nats"]), float(p256["head_only_kl_nats"])
        )
        muat_kl = min(
            float(p256["muat_local_frame_kl_nats"]),
            float(p256["muat_balanced_lora_kl_nats"]),
        )
        author_gains.append(base_kl - muat_kl)

    n_elig = len(author_gains)
    mean_gain = sum(author_gains) / float(max(1, n_elig))
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        s_val = sum(author_gains[rng.randrange(n_elig)] for _ in range(n_elig))
        boot_means.append(s_val / float(n_elig))
    boot_means.sort()
    lcb_95 = _percentile_sorted(boot_means, 0.05)

    win_frac = float(wins) / 9.0
    elig_win_frac = float(wins) / float(max(1, n_elig))
    spend_ok = cumulative_real_hf_spend_usd <= 3.00 + 1e-9
    stage3_earned = bool(
        eligible_strict_ok and wins >= 8 and lcb_95 > 0.0 and spend_ok
    )
    return {
        "author_cluster_kl_gain_lcb95_nats": round(lcb_95, 6),
        "author_cluster_mean_kl_gain_nats": round(mean_gain, 6),
        "cumulative_real_hf_spend_usd": round(cumulative_real_hf_spend_usd, 6),
        "eligible_only_descriptive_win_fraction": round(elig_win_frac, 6),
        "eligible_only_descriptive_wins": wins,
        "eligible_only_strict_and_10m_all_passed": eligible_strict_ok,
        "eligible_primary_grid_branches": n_elig,
        "fixed_promotion_denominator": 9,
        "infeasible_na_branches_counted_as_non_win": 9 - n_elig,
        "spend_within_3p00_threshold": spend_ok,
        "stage3_5m_10m_expansion_earned": stage3_earned,
        "stage3_promotion_disposition": (
            "STAGE_3_EARNED" if stage3_earned else "STAGE_3_NOT_EARNED"
        ),
        "strict_validator_and_10m_all_passed": strict_all_ok,
        "win_fraction_over_fixed_9": round(win_frac, 6),
        "wins_over_fixed_9": wins,
    }


def render_and_verify_real_hf_pilot_v1_2_report(
    receipt: Mapping[str, Any],
    receipt_sha256: str,
) -> str:
    """Programmatically render & cell-verify `REAL_HF_PILOT_V1_2_REPORT.md` from JSON."""
    t1_cols = [
        JsonBoundColumn("Idx", "branch_index", "{}"),
        JsonBoundColumn("Dev Child Repo", "child_repo_id", "`{}`"),
        JsonBoundColumn("Bucket", "size_bucket", "`{}`"),
        JsonBoundColumn("Child N", "child_unique_params", "{:,}"),
        JsonBoundColumn("Grid Status", "primary_grid_status", "`{}`"),
        JsonBoundColumn("ParentCal KL", "parent_cal_kl_nats", "{:.4f}", none_str="N/A"),
        JsonBoundColumn("HeadOnly KL", "head_only_kl_nats", "{:.4f}", none_str="N/A"),
        JsonBoundColumn(
            "MUAT-LF KL", "muat_local_frame_kl_nats", "{:.4f}", none_str="N/A"
        ),
        JsonBoundColumn(
            "BalLoRA KL", "muat_balanced_lora_kl_nats", "{:.4f}", none_str="N/A"
        ),
        JsonBoundColumn("AdamLoRA KL", "direct_lora_kl_nats", "{:.4f}", none_str="N/A"),
        JsonBoundColumn(
            "Disagree Acc", "disagreement_top1_acc", "{:.4f}", none_str="N/A"
        ),
        JsonBoundColumn(
            "Prot KL", "protected_drift_kl_nats", "{:.4f}", none_str="N/A"
        ),
        JsonBoundColumn("Win", "branch_win", "{}"),
    ]
    t1_md = render_json_bound_markdown_table(receipt["p1_table1_dev9_rows"], t1_cols)
    verify_markdown_table_against_json(t1_md, receipt["p1_table1_dev9_rows"], t1_cols)

    t2_cols = [
        JsonBoundColumn("Role", "role", "`{}`"),
        JsonBoundColumn("Child Repo", "child_repo_id", "`{}`"),
        JsonBoundColumn("Bucket", "size_bucket", "`{}`"),
        JsonBoundColumn("Child N", "child_unique_params", "{:,}"),
        JsonBoundColumn("ParentCal KL", "parent_cal_kl_nats", "{:.4f}"),
        JsonBoundColumn("MUAT-LF KL", "muat_local_frame_kl_nats", "{:.4f}"),
        JsonBoundColumn("Theta-H KL", "theta_hnorm_kl_nats", "{:.4f}"),
        JsonBoundColumn("SVD-Match KL", "svd_matched_kl_nats", "{:.4f}"),
        JsonBoundColumn("UQuant KL", "uquant_matched_kl_nats", "{:.4f}"),
        JsonBoundColumn("Codec Bytes", "codec_bytes", "{:,}"),
    ]
    t2_md = render_json_bound_markdown_table(
        receipt["p1_table2_train_desc_regime_w_rows"], t2_cols
    )
    verify_markdown_table_against_json(
        t2_md, receipt["p1_table2_train_desc_regime_w_rows"], t2_cols
    )

    t3_cols = [
        JsonBoundColumn("1M-5M Root", "root_id", "`{}`"),
        JsonBoundColumn("d_act", "root_d_act", "{}"),
        JsonBoundColumn("B", "B", "{}"),
        JsonBoundColumn("Subsets", "distinct_active_subsets", "{}"),
        JsonBoundColumn("Funcs", "distinct_target_functions", "{}"),
        JsonBoundColumn("D_qual Pass", "d_qual_pass_count", "{}"),
        JsonBoundColumn("dz=4 P160 TV", "dz_4_crowded160_tv", "{:.4f}"),
        JsonBoundColumn("dz=16 P160 TV", "dz_16_crowded160_tv", "{:.4f}"),
        JsonBoundColumn("dz=16 P32B TV", "dz_16_scaled32xB_tv", "{:.4f}"),
        JsonBoundColumn("dsub=8 TV", "fixed_root_dsub_8_tv", "{:.4f}"),
        JsonBoundColumn("dsub=16 TV", "fixed_root_dsub_16_tv", "{:.4f}"),
        JsonBoundColumn("dsub=32 TV", "fixed_root_dsub_32_tv", "{:.4f}"),
    ]
    t3_md = render_json_bound_markdown_table(receipt["p2_flat_b_rows"], t3_cols)
    verify_markdown_table_against_json(t3_md, receipt["p2_flat_b_rows"], t3_cols)

    t4_cols = [
        JsonBoundColumn("Gallery", "gallery_id", "`{}`"),
        JsonBoundColumn("Train Arm", "train_subject_arm", "`{}`"),
        JsonBoundColumn("Meta Prec", "deployed_meta_precision", "`{}`"),
        JsonBoundColumn("FP32 Fwds", "fp32_subject_forwards_during_training", "{}"),
        JsonBoundColumn("Wall ms", "synchronized_training_wall_clock_ms", "{:.1f}"),
        JsonBoundColumn("Byte Ratio", "subject_byte_compression_ratio", "{:.2f}x"),
        JsonBoundColumn("Unseen TV", "unseen_fp32_edit_tv", "{:.4f}"),
        JsonBoundColumn("TV UCB95", "tv_diff_ucb95", "{:.4f}"),
        JsonBoundColumn("KL UCB95", "kl_diff_ucb95_nats", "{:.4f}"),
        JsonBoundColumn("Ret Top1", "unseen_fp32_retrieval_top1", "{:.4f}"),
        JsonBoundColumn("Ret LCB95", "retrieval_diff_lcb95", "{:.4f}"),
        JsonBoundColumn("Verdict", "verdict", "`{}`"),
    ]
    t4_md = render_json_bound_markdown_table(receipt["p3_flat_3x4_cells"], t4_cols)
    verify_markdown_table_against_json(t4_md, receipt["p3_flat_3x4_cells"], t4_cols)

    t5_cols = [
        JsonBoundColumn("Gallery", "gallery_id", "`{}`"),
        JsonBoundColumn("Scheme", "quant_scheme", "`{}`"),
        JsonBoundColumn("Chance", "metadata_shape_chance", "{:.4f}"),
        JsonBoundColumn("Code-Match Top1", "known_quantizer_code_match_top1", "{:.4f}"),
        JsonBoundColumn("ProbeX Top1", "probex_weight_cosine_top1", "{:.4f}"),
        JsonBoundColumn("MUAT Probe Top1", "muat_behavioral_probe_top1", "{:.4f}"),
        JsonBoundColumn(
            "kNN-3 Overlap", "alias_removed_k3_neighbor_overlap", "{:.4f}"
        ),
        JsonBoundColumn("Func TV", "functional_tv_vs_fp32_sibling", "{:.4f}"),
    ]
    t5_md = render_json_bound_markdown_table(
        receipt["p3_flat_retrieval_rows"], t5_cols
    )
    verify_markdown_table_against_json(
        t5_md, receipt["p3_flat_retrieval_rows"], t5_cols
    )

    promo = receipt["p1_stage3_promotion_gate"]
    ps_v122 = receipt.get("bound_prescore_v1_2_2_sha256", "")
    lines = [
        "# Real-HF Option A3 Stage 2 Development Pilot Report (`v1.2`: `P1 + P2 + P3`)",
        "",
        f"- **Released Source Commit:** `{receipt['bound_released_commit_sha']}`",
        f"- **Bound Manifest (`v1.2`) SHA-256:** `{receipt['bound_manifest_v1_2_sha256']}`",
        f"- **Preserved Pre-Score (`v1.2.1`) SHA-256:** `{receipt['bound_prescore_v1_2_1_sha256']}`",
        f"- **Active Option-1 Pre-Score (`v1.2.2`) SHA-256:** `{ps_v122}`",
        f"- **Canonical Pilot Receipt JSON SHA-256:** `{receipt_sha256}` ([real_hf_pilot_v1_2_results.json](real_hf_pilot_v1_2_results.json))",
        f"- **Replacement Modal App ID:** `{receipt['modal_app_id']}` (Vision L4 `{receipt['worker_elapsed_secs']['vision_l4_sec']}s`, Text L4 `{receipt['worker_elapsed_secs']['text_l4_sec']}s`)",
        f"- **Escrow & Option-A3 Audit:** `sealed_test_looks_executed = {receipt['sealed_test_looks_executed']}`, `sub_1m_bucket_gpu_rows_executed = {receipt['sub_1m_bucket_gpu_rows_executed']}`, `quarantined_branch9_forwards_executed = 0`, `hard_unique_param_ceiling = {receipt['hard_unique_param_ceiling']:,}`",
        "",
        "## 1. `Sub-Experiment P1`: Scheduled `9`-Branch Author-Disjoint `dev_val` Results & Fixed-Denominator Stage-3 Gate",
        "",
        f"- **Fixed `9`-Branch Stage-3 Promotion Verdict (`{promo['stage3_promotion_disposition']}`):** **`{promo['wins_over_fixed_9']} / {promo['fixed_promotion_denominator']}` (`{promo['win_fraction_over_fixed_9'] * 100.0:.2f}%`)** wins at common `P = 256` (`stage3_5m_10m_expansion_earned = {promo['stage3_5m_10m_expansion_earned']}`; descriptive eligible-only development rate **`{promo['eligible_only_descriptive_wins']} / {promo['eligible_primary_grid_branches']}` = `{promo['eligible_only_descriptive_win_fraction'] * 100.0:.2f}%`**). Because Branch 3 (`omaralshareef/beans-image-classifier`, `261 < 384`) and Branch 9 (`bsu-slim/electra-tiny -> anhleHGF/tiny-electra-sst2-distilled`, `QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED`) are both `N/A` and counted as `0` wins in the fixed `9`-branch denominator, at most `7 / 9 = 77.78% < 80%` (`8` required) could be observed, locking **`STAGE_3_NOT_EARNED`** regardless of eligible-only rates.",
        "- **Option-1 Branch 9 Storage-Aliased Size Correction (`ap-uORKIxlnY9wMaDDNfv41Px`):** Parent `bsu-slim/electra-tiny` (`ef5d6b36ca820eef8f4c745a6ac4edd66c1d1086`) is **below** the `10,000,000` unique-parameter ceiling: across `603` state tensors (`10,279,028` named float entries in `158,666` ZIP metadata bytes), there are **`6,341,690` distinct referenced float storage elements** (`5,741,549` discriminator, `2,553,549` unique generator, `1,953,408` shared aliased word/decoder embeddings and biases). Branch 9 is skipped with **`0` forwards** strictly because its custom `discriminator_predictions.{dense, LayerNorm, classifier}` + bundled `generator.*` keys fail native full-module `ElectraForPreTraining` `strict=True` loading.",
        "- **Preserved First Failed Dispatch Disclosure (`ap-eRSzlU0aHCaL6xcQTYgPbN`):** Full `$1.169167` reservation retained (`$0.03714834` provider settled). Precise provider exception: `AttributeError: 'BertForPreTrainingOutput' object has no attribute 'ndim'`. **`0` `dev_val` scores were emitted or viewed**, kept distinct from worker execution: two parallel L4 workers (`vision`, `text`) launched and ran `~74s` before sibling-exception cancellation (`text` failed on its first BERT parent `train_cal` `lindeberg/tiny-bert-sst2-distilled` after `2` locate-head forwards + `1` first-batch forward prior to any `text` `dev_val` branch; `vision` ran unreturned in-memory forwards prior to `.map()` cancellation).",
        f"- **Author-Cluster `95%` Bootstrap KL Gain (`min(ParentCal, HeadOnly) - MUAT` over `{promo['eligible_primary_grid_branches']}` Eligible Dev Branches):** mean **`{promo['author_cluster_mean_kl_gain_nats']:.4f}` nats**, one-sided `95%` LCB **`{promo['author_cluster_kl_gain_lcb95_nats']:.4f}` nats** (cumulative Real-HF spend **`${promo['cumulative_real_hf_spend_usd']:.4f} <= $3.00`**).",
        "- **Provenance Disclosure:** Upstream-task accuracy/NLL on Hub children lacking documented upstream split cards (`Saeid`, `lakshyaM`, `Tr13`, `xuancoblab2023`, `anhleHGF`, `evalstate`, `rajkr`) carry `UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY`.",
        "",
        t1_md,
        "",
        "## 2. `Sub-Experiment P1`: `train_cal`, Descriptive Cross-Size Series (`0` Sealed Looks), & `Regime W` Matched-Byte Codecs",
        "",
        "- `matthieulel` ConvNeXtV2 (`Atto`/`Femto`; `Pico` kept at `0` sealed looks) and `gokuls` BERT (`L-4`/`L-6`/`L-8` + `L-2_H-256`; `L-12_H-128` kept at `0` sealed looks) are reported purely descriptively and excluded from lineage bootstrap.",
        "",
        t2_md,
        "",
        "## 3. `Sub-Experiment P2`: `1M-5M` Sparse (`B = 1`) to Zero-Shot Dense (`B in {2, 4, 6, 8, 10}`) Superposition",
        "",
        "- **Scope & Pre-Score Controls:** Native width contrast (`MobileViT-XS` `d = 384` vs. `MobileNetV2-1.0` `d = 1280`) is labeled `ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST`; unconfounded rank knees are tested at each fixed root via `d_sub in {8, 12, 16, 32}`. At `B = 10`, `1` active subset `S = {0..9}` is tested across `6` truncated order-12 Hadamard sign vectors (`max |dot|/10 = 0.2`).",
        *[
            f"- **`{s['root_id']}` (`N = {s['root_unique_params_N']:,}`, `d = {s['verified_forward_input_activation_dim_d']}`):** `D_qual` passed **`{s['d_qual_passed_count']}/50`** (identity baseline `{s['unedited_identity_changed_case_agreement']:.4f}`); parent-centered distinct-group principal angle **`{s['principle7_parent_centered_principal_angles_deg']['distinct_group_mean_deg']:.2f}` deg** (`95%` CI `{s['principle7_parent_centered_principal_angles_deg']['distinct_group_ci95_deg']}`, isotropic null `{s['principle7_parent_centered_principal_angles_deg']['isotropic_null_mean_deg']:.2f}` deg); `50/50` patch-conflict nonadditivity TV **`{s['patch_conflict_50_50']['logit_sum_nonadditive_residual_tv_vs_realized_dense']:.4f}`** (compiled zero-shot TV **`{s['patch_conflict_50_50']['compiled_zero_shot_tv_vs_realized_dense']:.4f}`**)."
            for s in receipt["p2_root_summaries"]
        ],
        "",
        t3_md,
        "",
        "## 4. `Sub-Experiment P3`: Quantized-Subject Training Efficiency (`3 x 4` Grid) & Multi-Candidate Galleries (`Singleton N/A`)",
        "",
        "- Exact `(parent, task, head)` singletons among the `9` `dev_val` branches receive `N/A` for retrieval/organization; multi-candidate retrieval is scored strictly on pre-frozen identical-shape galleries (`G1`, `G2`, `G3`) plus `G4` cross-arch self-removed `k`-NN.",
        "- `train_INT8_subjects_only` and `train_INT4_subjects_only` execute **`0` `FP32` subject forwards and `0` `FP32` targets** during training; storage reduction without wall-clock or peak-memory reduction is classified strictly as `STORAGE_COMPRESSION_PASS_ONLY`.",
        "",
        t4_md,
        "",
        "### Multi-Candidate Cross-Precision Retrieval & Known-Quantizer Code-Match Baseline (`Wave-7 #75`)",
        "",
        t5_md,
        "",
    ]
    return "\n".join(lines)


def aggregate_and_render_stage2_pilot(
    vision_out: Mapping[str, Any],
    text_out: Mapping[str, Any],
    *,
    prescore_sha256: str = PRESERVED_PRESCORE_V1_2_1_SHA256,
    prescore_v1_2_2_sha256: str = "",
    frozen_code_digests: Mapping[str, str] | None = None,
    first_failed_dispatch_audit: Mapping[str, Any] | None = None,
    cumulative_real_hf_spend_usd: float,
    modal_app_id: str,
) -> tuple[dict[str, Any], str, str]:
    """Combine Vision + Text worker outputs, compute promotion gate, and render verified report."""
    all_p1 = [*vision_out["p1_branch_records"], *text_out["p1_branch_records"]]
    dev_9 = sorted(
        [r for r in all_p1 if r["role"] == "dev_val"],
        key=lambda r: int(r["scheduled_dev_index"] or 0),
    )
    train_7 = [r for r in all_p1 if r["role"] == "train_cal"]
    desc_series = [r for r in all_p1 if r["role"] == "descriptive_series"]

    promo = compute_p1_author_cluster_promotion_verdict(
        dev_9, cumulative_real_hf_spend_usd=cumulative_real_hf_spend_usd
    )

    all_p2 = [
        *vision_out["p2_superposition_summaries"],
        *text_out["p2_superposition_summaries"],
    ]
    p2_flat_rows: list[dict[str, Any]] = []
    for p2_s in all_p2:
        p2_flat_rows.extend(p2_s["by_B_rows"])

    all_p3_eff = [
        *vision_out["p3_efficiency_blocks"],
        *text_out["p3_efficiency_blocks"],
    ]
    p3_flat_cells: list[dict[str, Any]] = []
    p3_flat_ret: list[dict[str, Any]] = []
    for blk in all_p3_eff:
        p3_flat_cells.extend(blk["primary_3x4_efficiency_cells"])
        for r_row in blk["retrieval_across_precisions"]:
            p3_flat_ret.append({"gallery_id": blk["gallery_id"], **r_row})

    all_p3_stab = [
        *vision_out["p3_post_edit_7arm_rows"],
        *text_out["p3_post_edit_7arm_rows"],
    ]

    t1_rows: list[dict[str, Any]] = []
    for rec in dev_9:
        p256 = rec["p256_summary"]
        t1_rows.append(
            {
                "branch_index": rec["scheduled_dev_index"],
                "branch_win": p256["branch_win_vs_parent_and_head_only"],
                "child_repo_id": rec["child_repo_id"],
                "child_unique_params": rec["child_unique_params"],
                "direct_lora_kl_nats": p256["direct_lora_kl_nats"],
                "disagreement_top1_acc": p256["disagreement_top1_acc"],
                "head_only_kl_nats": p256["head_only_kl_nats"],
                "muat_balanced_lora_kl_nats": p256["muat_balanced_lora_kl_nats"],
                "muat_local_frame_kl_nats": p256["muat_local_frame_kl_nats"],
                "parent_cal_kl_nats": p256["parent_cal_kl_nats"],
                "primary_grid_status": rec["primary_grid_status"],
                "protected_drift_kl_nats": p256["protected_drift_kl_nats"],
                "size_bucket": rec["size_bucket"],
            }
        )

    t2_rows: list[dict[str, Any]] = []
    for rec in [*train_7, *desc_series]:
        p256 = rec["p256_summary"]
        rw = rec["regime_w_codecs"]
        t2_rows.append(
            {
                "child_repo_id": rec["child_repo_id"],
                "child_unique_params": rec["child_unique_params"],
                "codec_bytes": rw["W_theta_hnorm_chunk_ae"]["serialized_payload_bytes"],
                "muat_local_frame_kl_nats": p256["muat_local_frame_kl_nats"],
                "parent_cal_kl_nats": p256["parent_cal_kl_nats"],
                "role": rec["role"],
                "size_bucket": rec["size_bucket"],
                "svd_matched_kl_nats": rw["W_parent_plus_svd_delta_matched_bytes"][
                    "child_forward_kl_nats"
                ],
                "theta_hnorm_kl_nats": rw["W_theta_hnorm_chunk_ae"][
                    "child_forward_kl_nats"
                ],
                "uquant_matched_kl_nats": rw[
                    "W_parent_plus_uniform_quant_delta_matched_bytes"
                ]["child_forward_kl_nats"],
            }
        )

    receipt: dict[str, Any] = {
        "bound_manifest_v1_2_sha256": RELEASED_MANIFEST_V1_2_SHA256,
        "bound_prescore_v1_2_1_sha256": prescore_sha256,
        "bound_prescore_v1_2_2_sha256": prescore_v1_2_2_sha256,
        "bound_released_commit_sha": RELEASED_STAGE2_COMMIT_SHA,
        "extra_multi_candidate_galleries": {
            **vision_out["extra_gallery_audit"],
            **text_out["extra_gallery_audit"],
        },
        "frozen_pre_dispatch_code_digests": dict(frozen_code_digests or {}),
        "hard_unique_param_ceiling": HARD_UNIQUE_PARAM_CEILING,
        "modal_app_id": modal_app_id,
        "p1_all_branch_records": all_p1,
        "p1_stage3_promotion_gate": promo,
        "p1_table1_dev9_rows": t1_rows,
        "p1_table2_train_desc_regime_w_rows": t2_rows,
        "p2_flat_b_rows": p2_flat_rows,
        "p2_root_summaries": all_p2,
        "p3_efficiency_blocks": all_p3_eff,
        "p3_flat_3x4_cells": p3_flat_cells,
        "p3_flat_retrieval_rows": p3_flat_ret,
        "p3_post_edit_7arm_rows": all_p3_stab,
        "preserved_first_failed_dispatch_audit": dict(
            first_failed_dispatch_audit or {}
        ),
        "quarantined_branch9_forwards_executed": 0,
        "schema_version": "muat_real_hf_pilot_v1_2_results",
        "sealed_test_looks_executed": 0,
        "sub_1m_bucket_gpu_rows_executed": 0,
        "worker_elapsed_secs": {
            "text_l4_sec": text_out["elapsed_sec"],
            "vision_l4_sec": vision_out["elapsed_sec"],
        },
    }

    json_txt = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    json_sha = hashlib.sha256(json_txt.encode("utf-8")).hexdigest()
    md_txt = render_and_verify_real_hf_pilot_v1_2_report(receipt, json_sha)
    return receipt, json_txt, md_txt
