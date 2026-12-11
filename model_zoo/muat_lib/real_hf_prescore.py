"""Deterministic Pre-Score Artifact & Invariant Verifier for Real-HF A3 Stage 2 Pilot (`v1.2.1`).

Binds Astra's bounded pre-score invariants to released commit `2b55b22f9dd815355c16e51b8f3a26ba443841d3`
(`real_hf_zoo_pilot_manifest_v1_2.json`, `c7bb824e...`):
  1. Truncated order-12 Hadamard `6 x 10` sign table at `B = 10` (`max |dot|/10 = 0.2`) plus
     frozen `(active_groups, signs, seed)` rows for `B in {1, 2, 4, 6, 8, 10}` (`50` unique functions).
  2. Per-example convex normalized target rule `p*(x) = (1 - alpha) p_0(x) + alpha e_perm(y_0(x))`
     (`alpha = 0.75`) on changed-case on-slice examples (guaranteeing new argmax and `>= 0.375`
     probability gain) with separate off-slice accounting.
  3. Pre-frozen multi-candidate same-family/task/head galleries vs. singleton `N/A` cells in `P3`.
  4. Fixed `9`-branch `dev_val` denominator (`8/9 = 88.89% >= 80%`) with `omaralshareef/beans`
     (`133 + 128 = 261 < 384`) recorded as `N/A_INFEASIBLE_UPSTREAM_SPLIT_261_LT_384` (never
     counted as a win and never shrinking the `9`-branch promotion denominator).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RELEASED_STAGE2_COMMIT_SHA = "2b55b22f9dd815355c16e51b8f3a26ba443841d3"
RELEASED_MANIFEST_V1_2_SHA256 = (
    "c7bb824e2e4e4e14e6c15505c51cac7230c9000c657f6c0e7cdf07ed174427a2"
)
PRESERVED_PRESCORE_V1_2_1_SHA256 = (
    "e769fead6db20b27186b1f9851a2263227dfa8890ed51f5b2f3f2dfa92498aad"
)
FROZEN_STAGE2_CODE_RELPATHS: tuple[str, ...] = (
    "model_zoo/muat_lib/real_hf_pilot.py",
    "model_zoo/muat_lib/real_hf_prescore.py",
    "model_zoo/muat_lib/real_hf_report.py",
    "milestones/scripts/modal_real_hf_pilot_v1_2_driver.py",
)
FROZEN_QUARANTINED_SKIP_REPOS: tuple[str, ...] = (
    "anhleHGF/tiny-electra-sst2-distilled",
    "bsu-slim/electra-tiny",
)
TARGET_MIX_ALPHA = 0.75

B10_HADAMARD12_SIGN_STRINGS: tuple[str, ...] = (
    "--+---+++-",
    "+--+---+++",
    "-+--+---++",
    "+-+--+---+",
    "++-+--+---",
    "+++-+--+--",
)
B10_SEEDS: tuple[int, ...] = (
    20261281,
    20261282,
    20261283,
    20261284,
    20261285,
    20261286,
)


def parse_sign_string(sign_str: str) -> list[int]:
    """Convert a `+/-` string into a `+1/-1` integer list."""
    out: list[int] = []
    for ch in sign_str:
        if ch == "+":
            out.append(1)
        elif ch == "-":
            out.append(-1)
        else:
            raise ValueError(f"Invalid sign character: {ch!r}")
    return out


def permute_food101_class_within_group(class_idx: int, group_id: int, sign: int) -> int:
    """Apply signed argmax-changing within-group permutation on Food-101 class `class_idx`."""
    base = 6 * group_id
    offset = class_idx - base
    if not (0 <= group_id <= 9 and 0 <= offset <= 5):
        raise ValueError(f"Class {class_idx} is not inside group {group_id}")
    if sign == 1:
        # Pairwise swap: 0<->1, 2<->3, 4<->5
        new_offset = offset ^ 1
    elif sign == -1:
        # Cyclic shift +2 mod 6
        new_offset = (offset + 2) % 6
    else:
        raise ValueError(f"Sign must be +1 or -1, got {sign}")
    return base + new_offset


def compute_convex_target_distribution(
    p0: Sequence[float],
    active_group_to_sign: dict[int, int],
    alpha: float = TARGET_MIX_ALPHA,
) -> tuple[list[float], bool, int, int]:
    """Compute normalized per-example target `p*(x)` and `(is_on_slice, y0, y_target)`.

    On-slice changed-case examples (`y0 in G_g` for `g in active_group_to_sign`):
      `p*(x) = (1 - alpha) * p0(x) + alpha * e_{perm(y0)}` (`alpha = 0.75`).
    Off-slice examples:
      `p*(x) = p0(x)`.
    """
    probs = [float(v) for v in p0]
    if len(probs) < 60:
        raise ValueError("Expected >= 60 classes for 10x6 behavior groups.")
    y0 = max(range(len(probs)), key=lambda i: probs[i])
    group_id = y0 // 6 if y0 < 60 else -1
    if group_id in active_group_to_sign:
        y_tgt = permute_food101_class_within_group(
            y0, group_id, active_group_to_sign[group_id]
        )
        p_star = [(1.0 - alpha) * v for v in probs]
        p_star[y_tgt] += alpha
        return p_star, True, y0, y_tgt
    return list(probs), False, y0, y0


def build_p2_combination_rows() -> list[dict[str, Any]]:
    """Build all 50 deterministic `(B, active_groups, signs, seed)` rows per 1M-5M root."""
    rows: list[dict[str, Any]] = []
    # B = 1: 10 groups x 2 signs = 20 rows (seeds 20261201..20261220)
    seed_b1 = 20261201
    for g in range(10):
        for s in (1, -1):
            rows.append(
                {
                    "B": 1,
                    "active_groups": [g],
                    "combo_id": f"B01_g{g}_s{'pos' if s > 0 else 'neg'}",
                    "role": "train_cal_sparse_basis",
                    "seed": seed_b1,
                    "signs": [s],
                }
            )
            seed_b1 += 1

    b_dense_specs: dict[int, list[tuple[list[int], list[int]]]] = {
        2: [
            ([0, 5], [1, -1]),
            ([1, 6], [-1, 1]),
            ([2, 7], [1, 1]),
            ([3, 8], [-1, -1]),
            ([4, 9], [1, -1]),
            ([0, 9], [-1, 1]),
        ],
        4: [
            ([0, 1, 5, 6], [1, -1, 1, -1]),
            ([2, 3, 7, 8], [-1, 1, -1, 1]),
            ([0, 4, 6, 9], [1, 1, -1, -1]),
            ([1, 3, 5, 8], [-1, -1, 1, 1]),
            ([0, 2, 4, 7], [1, -1, -1, 1]),
            ([1, 4, 8, 9], [-1, 1, 1, -1]),
        ],
        6: [
            ([0, 1, 2, 5, 6, 7], [1, -1, 1, -1, 1, -1]),
            ([2, 3, 4, 7, 8, 9], [-1, 1, -1, 1, -1, 1]),
            ([0, 1, 4, 5, 8, 9], [1, 1, -1, -1, 1, -1]),
            ([0, 3, 4, 6, 7, 9], [-1, -1, 1, 1, -1, 1]),
            ([1, 2, 3, 5, 8, 9], [1, -1, -1, 1, 1, -1]),
            ([0, 2, 4, 6, 7, 8], [-1, 1, 1, -1, -1, 1]),
        ],
        8: [
            ([0, 1, 2, 3, 4, 5, 6, 7], [1, -1, 1, -1, 1, -1, 1, -1]),
            ([2, 3, 4, 5, 6, 7, 8, 9], [-1, 1, -1, 1, -1, 1, -1, 1]),
            ([0, 1, 3, 4, 5, 6, 8, 9], [1, 1, -1, -1, 1, 1, -1, -1]),
            ([0, 2, 3, 4, 6, 7, 8, 9], [-1, -1, 1, 1, -1, -1, 1, 1]),
            ([0, 1, 2, 4, 5, 7, 8, 9], [1, -1, -1, 1, -1, 1, 1, -1]),
            ([1, 2, 3, 5, 6, 7, 8, 9], [-1, 1, 1, -1, 1, -1, -1, 1]),
        ],
    }
    seed_mid = 20261221
    for b_val in (2, 4, 6, 8):
        for idx, (grps, sgns) in enumerate(b_dense_specs[b_val]):
            rows.append(
                {
                    "B": b_val,
                    "active_groups": grps,
                    "combo_id": f"B{b_val:02d}_c{idx:02d}",
                    "role": "dev_val_heldout_dense",
                    "seed": seed_mid,
                    "signs": sgns,
                }
            )
            seed_mid += 1

    # B = 10: 1 unique subset [0..9] x 6 truncated Hadamard-12 sign vectors
    for idx, (s_str, seed_val) in enumerate(
        zip(B10_HADAMARD12_SIGN_STRINGS, B10_SEEDS, strict=True)
    ):
        rows.append(
            {
                "B": 10,
                "active_groups": list(range(10)),
                "combo_id": f"B10_had12_c{idx:02d}",
                "role": "dev_val_heldout_dense_single_subset",
                "seed": seed_val,
                "sign_string": s_str,
                "signs": parse_sign_string(s_str),
            }
        )
    return rows


def build_prescore_v1_2_1_artifact() -> dict[str, Any]:
    """Construct the versioned pre-score JSON dictionary."""
    combo_rows = build_p2_combination_rows()
    b10_vecs = [r["signs"] for r in combo_rows if r["B"] == 10]
    pairwise_dots: list[float] = []
    for i in range(len(b10_vecs)):
        for j in range(i + 1, len(b10_vecs)):
            dot = (
                sum(a * b for a, b in zip(b10_vecs[i], b10_vecs[j], strict=True))
                / 10.0
            )
            pairwise_dots.append(round(dot, 6))

    scheduled_9_dev_branches = [
        {
            "author_namespace": "saeid",
            "branch_index": 1,
            "child_repo_id": "Saeid/mobilevit-x-small-finetuned-lora-food101",
            "child_unique_params": 1971733,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "ethz/food101",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "vision",
            "num_labels": 101,
            "parent_repo_id": "apple/mobilevit-x-small",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_PRIMARY_GRID",
            "size_bucket": "1M_to_5M",
            "upstream_split_provenance": "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
        },
        {
            "author_namespace": "lakshyam",
            "branch_index": 2,
            "child_repo_id": "lakshyaM/convnextv2_femto_food101",
            "child_unique_params": 4887125,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "ethz/food101",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "vision",
            "num_labels": 101,
            "parent_repo_id": "facebook/convnextv2-femto-1k-224",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_PRIMARY_GRID",
            "size_bucket": "1M_to_5M",
            "upstream_split_provenance": "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
        },
        {
            "author_namespace": "omaralshareef",
            "branch_index": 3,
            "child_repo_id": "omaralshareef/beans-image-classifier",
            "child_unique_params": 1520931,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "AI-Lab-Makerere/beans",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "exploratory_small_split_side_grid": {
                "D_audit": 128,
                "D_fit_max": 64,
                "D_prot": 32,
                "P_probe": 32,
                "upstream_non_train_rows_available": 261,
            },
            "modality": "vision",
            "num_labels": 3,
            "parent_repo_id": "timm/mobilenetv3_small_100.lamb_in1k",
            "primary_grid_feasible": False,
            "primary_grid_status": "N/A_INFEASIBLE_UPSTREAM_SPLIT_261_LT_384_COUNTS_AS_NON_WIN_IN_9_DENOMINATOR",
            "size_bucket": "1M_to_5M",
            "upstream_split_provenance": "DECLARED_DATASET_BEANS_SMALL_SPLIT_133VAL_128TEST",
        },
        {
            "author_namespace": "tr13",
            "branch_index": 4,
            "child_repo_id": "Tr13/my_awesome_food_model",
            "child_unique_params": 5002373,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "ethz/food101",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "vision",
            "num_labels": 101,
            "parent_repo_id": "apple/mobilevit-small",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_PRIMARY_GRID",
            "size_bucket": "5M_to_10M",
            "upstream_split_provenance": "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
        },
        {
            "author_namespace": "gabrielganan",
            "branch_index": 5,
            "child_repo_id": "gabrielganan/efficientnet_b1-food101",
            "child_unique_params": 6642565,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "ethz/food101",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "vision",
            "num_labels": 101,
            "parent_repo_id": "google/efficientnet-b1",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_PRIMARY_GRID",
            "size_bucket": "5M_to_10M",
            "upstream_split_provenance": "DECLARED_DATASET_FOOD101",
        },
        {
            "author_namespace": "xuancoblab2023",
            "branch_index": 6,
            "child_repo_id": "xuancoblab2023/tiny-bert-sst2-distilled",
            "child_unique_params": 4386178,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "nyu-mll/glue::sst2",
            "exact_parent_task_head_retrieval_status": "ELIGIBLE_IN_G1_BERT_L2_H128_3CAND_2WAY_GALLERY",
            "modality": "text",
            "num_labels": 2,
            "parent_repo_id": "google/bert_uncased_L-2_H-128_A-2",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_SST2_CAPPED_P256_DAUDIT320",
            "size_bucket": "1M_to_5M",
            "upstream_split_provenance": "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
        },
        {
            "author_namespace": "gokulsrinivasagan",
            "branch_index": 7,
            "child_repo_id": "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli",
            "child_unique_params": 4782851,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "nyu-mll/glue::mnli_matched",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "text",
            "num_labels": 3,
            "parent_repo_id": "google/bert_uncased_L-4_H-128_A-2",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_PRIMARY_GRID",
            "size_bucket": "1M_to_5M",
            "upstream_split_provenance": "DECLARED_DATASET_GLUE_MNLI",
        },
        {
            "author_namespace": "ephasad",
            "branch_index": 8,
            "child_repo_id": "EphAsad/IllaryiaStories-1M",
            "child_unique_params": 3745984,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "roneneldan/TinyStories",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "text",
            "num_labels": 0,
            "parent_repo_id": "roneneldan/TinyStories-1M",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_PRIMARY_GRID",
            "size_bucket": "1M_to_5M",
            "upstream_split_provenance": "DECLARED_DATASET_TINYSTORIES",
        },
        {
            "author_namespace": "anhlehgf",
            "branch_index": 9,
            "child_repo_id": "anhleHGF/tiny-electra-sst2-distilled",
            "child_unique_params": 5741354,
            "counts_in_9branch_promotion_denominator": True,
            "dataset": "nyu-mll/glue::sst2",
            "exact_parent_task_head_retrieval_status": "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
            "modality": "text",
            "num_labels": 2,
            "parent_repo_id": "bsu-slim/electra-tiny",
            "primary_grid_feasible": True,
            "primary_grid_status": "ELIGIBLE_SST2_CAPPED_P256_DAUDIT320",
            "size_bucket": "5M_to_10M",
            "upstream_split_provenance": "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
        },
    ]

    p3_multi_candidate_galleries = [
        {
            "candidate_count": 3,
            "candidates": [
                "lindeberg/tiny-bert-sst2-distilled (4,386,178, train_cal)",
                "marklkelly/bert-tiny-injection-detector (4,386,178, train_cal, grouped root L_root_google_bert_L2_H128)",
                "xuancoblab2023/tiny-bert-sst2-distilled (4,386,178, dev_val)",
            ],
            "gallery_id": "G1_bert_L2_H128_identical_shape_2way",
            "identical_parameter_shapes": True,
            "metadata_shape_only_chance": round(1.0 / 3.0, 6),
            "num_labels": 2,
            "root_lineage_cluster": "L_root_google_bert_L2_H128",
            "valid_for_behavioral_retrieval_and_knn": True,
        },
        {
            "candidate_count": 50,
            "candidates_summary": "20 B=1 train_cal + 30 unseen B in {2,4,6,8,10} dev_val constructed checkpoints on merged Saeid/mobilevit-x-small-finetuned-lora-food101 (1,971,733)",
            "gallery_id": "G2_p2_mobilevit_xs_50ckpt_identical_shape_101way",
            "identical_parameter_shapes": True,
            "metadata_shape_only_chance": 0.02,
            "num_labels": 101,
            "unseen_dev_val_queries": 30,
            "valid_for_behavioral_retrieval_and_knn": True,
        },
        {
            "candidate_count": 50,
            "candidates_summary": "20 B=1 train_cal + 30 unseen B in {2,4,6,8,10} dev_val constructed checkpoints on rajkr/mobilenet-v2-food101 (2,353,253)",
            "gallery_id": "G3_p2_mobilenet_v2_50ckpt_identical_shape_101way",
            "identical_parameter_shapes": True,
            "metadata_shape_only_chance": 0.02,
            "num_labels": 101,
            "unseen_dev_val_queries": 30,
            "valid_for_behavioral_retrieval_and_knn": True,
        },
        {
            "candidate_count": 6,
            "candidates": [
                "evalstate/food101-mobilenet-demo (1,621,381)",
                "Saeid/mobilevit-x-small-finetuned-lora-food101 (1,971,733)",
                "rajkr/mobilenet-v2-food101 (2,353,253)",
                "lakshyaM/convnextv2_femto_food101 (4,887,125)",
                "Tr13/my_awesome_food_model (5,002,373)",
                "gabrielganan/efficientnet_b1-food101 (6,642,565)",
            ],
            "exact_id_retrieval_status": "N/A_DISTINCT_ARCH_SHAPES_TRIVIALLY_IDENTIFY_SELF",
            "gallery_id": "G4_real_hf_food101_6author_cross_arch_knn_only",
            "identical_parameter_shapes": False,
            "num_labels": 101,
            "valid_for_behavioral_retrieval_and_knn": "ALIAS_AND_SELF_REMOVED_BEHAVIORAL_KNN_ONLY",
        },
    ]

    return {
        "bound_manifest_v1_2_sha256": RELEASED_MANIFEST_V1_2_SHA256,
        "bound_released_commit_sha": RELEASED_STAGE2_COMMIT_SHA,
        "p2_b10_hadamard12_audit": {
            "max_abs_normalized_pairwise_dot": max(abs(x) for x in pairwise_dots),
            "pairwise_normalized_dots_15_pairs": pairwise_dots,
            "sign_strings": list(B10_HADAMARD12_SIGN_STRINGS),
        },
        "p2_convex_target_rule": {
            "alpha": TARGET_MIX_ALPHA,
            "formula_off_slice": "p*(x) = p_0(x) (counted and scored separately from changed-case on-slice examples)",
            "formula_on_slice": "p*(x) = 0.25 * p_0(x) + 0.75 * e_{perm(y_0(x))}",
            "guaranteed_min_target_prob_gain_on_slice": 0.375,
            "guaranteed_new_argmax_on_slice": True,
        },
        "p2_frozen_50_combinations": combo_rows,
        "p3_multi_candidate_galleries_and_singleton_na_contract": {
            "galleries": p3_multi_candidate_galleries,
            "singleton_rule": "Any exact (parent, task, head) singleton cell receives N/A and is excluded from behavioral retrieval/organization and the 3-endpoint P3 efficiency verdict.",
        },
        "scheduled_9_dev_val_branches_fixed_denominator": {
            "branches": scheduled_9_dev_branches,
            "eligible_primary_grid_branches_count": sum(
                1 for b in scheduled_9_dev_branches if b["primary_grid_feasible"]
            ),
            "fixed_promotion_denominator": 9,
            "infeasible_na_branches_count": sum(
                1 for b in scheduled_9_dev_branches if not b["primary_grid_feasible"]
            ),
            "min_wins_required_for_80pct_of_9": 8,
        },
        "schema_version": "muat_real_hf_pilot_prescore_v1_2_1",
    }


def verify_prescore_v1_2_1_invariants(artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fail-closed invariant check executed before any Stage-2 L4 score."""
    art = artifact if artifact is not None else build_prescore_v1_2_1_artifact()
    if art["bound_released_commit_sha"] != RELEASED_STAGE2_COMMIT_SHA:
        raise ValueError("Released commit SHA mismatch in prescore artifact.")
    if art["bound_manifest_v1_2_sha256"] != RELEASED_MANIFEST_V1_2_SHA256:
        raise ValueError("Manifest v1.2 SHA-256 mismatch in prescore artifact.")

    combos = art["p2_frozen_50_combinations"]
    if len(combos) != 50:
        raise ValueError(f"Expected 50 P2 combinations, got {len(combos)}")

    seen_funcs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for row in combos:
        b_val = int(row["B"])
        grps = tuple(int(g) for g in row["active_groups"])
        sgns = tuple(int(s) for s in row["signs"])
        if len(grps) != b_val or len(sgns) != b_val:
            raise ValueError(f"Length mismatch in row {row['combo_id']}")
        if len(set(grps)) != b_val or any(not (0 <= g <= 9) for g in grps):
            raise ValueError(f"Invalid active_groups in row {row['combo_id']}")
        if any(s not in (-1, 1) for s in sgns):
            raise ValueError(f"Invalid signs in row {row['combo_id']}")
        key = (grps, sgns)
        if key in seen_funcs:
            raise ValueError(f"Duplicate target function {key} in {row['combo_id']}")
        seen_funcs.add(key)

    b10_rows = [r for r in combos if r["B"] == 10]
    if len(b10_rows) != 6:
        raise ValueError("Expected 6 B=10 rows.")
    max_dot = 0.0
    for i in range(6):
        for j in range(i + 1, 6):
            d = abs(
                sum(
                    a * b
                    for a, b in zip(
                        b10_rows[i]["signs"], b10_rows[j]["signs"], strict=True
                    )
                )
                / 10.0
            )
            max_dot = max(max_dot, d)
    if abs(max_dot - 0.2) > 1e-9:
        raise ValueError(f"Expected B=10 max |dot|/10 == 0.2, got {max_dot}")

    # Check convex target rule across boundary simplex distributions (including near-tie 0.50/0.50)
    test_vectors: list[list[float]] = []
    # Uniform-ish with slight peak at class 0
    v1 = [0.005] * 101
    v1[0] = 0.50
    s1 = sum(v1)
    test_vectors.append([x / s1 for x in v1])
    # Sharp boundary 2-way tie-breaker: class 0 has 0.5001, class 1 (target under +1 swap) has 0.4999
    v2 = [0.0] * 101
    v2[0] = 0.5001
    v2[1] = 0.4999
    test_vectors.append(v2)
    # External protected argmax at class 75 (off-slice)
    v3 = [0.002] * 101
    v3[75] = 0.80
    s3 = sum(v3)
    test_vectors.append([x / s3 for x in v3])

    for vec in test_vectors:
        p_star, on_slice, y0, yt = compute_convex_target_distribution(
            vec, {0: 1, 3: -1}, alpha=TARGET_MIX_ALPHA
        )
        if abs(sum(p_star) - 1.0) > 1e-9 or any(x < -1e-12 for x in p_star):
            raise ValueError("p_star is not a valid probability simplex vector")
        if on_slice:
            new_arg = max(range(len(p_star)), key=lambda i: p_star[i])
            gain = p_star[yt] - vec[yt]
            if new_arg != yt or yt == y0:
                raise ValueError("Failed argmax change guarantee on on-slice vector")
            if gain < 0.375 - 1e-6:
                raise ValueError(f"Target probability gain {gain} < 0.375")
        else:
            if any(abs(a - b) > 1e-12 for a, b in zip(p_star, vec, strict=True)):
                raise ValueError("Off-slice vector was modified")

    dev_meta = art["scheduled_9_dev_val_branches_fixed_denominator"]
    if (
        dev_meta["fixed_promotion_denominator"] != 9
        or dev_meta["min_wins_required_for_80pct_of_9"] != 8
        or dev_meta["eligible_primary_grid_branches_count"] != 8
        or dev_meta["infeasible_na_branches_count"] != 1
    ):
        raise ValueError("9-branch denominator / Beans N/A accounting mismatch")

    return {
        "b10_max_abs_normalized_dot": max_dot,
        "fixed_promotion_denominator": 9,
        "min_wins_required": 8,
        "p2_unique_target_functions": len(seen_funcs),
        "prescore_invariants_passed": True,
    }


def write_prescore_v1_2_1_json(out_path: Path) -> str:
    """Serialize deterministic prescore v1.2.1 JSON and return its SHA-256."""
    art = build_prescore_v1_2_1_artifact()
    verify_prescore_v1_2_1_invariants(art)
    txt = json.dumps(art, indent=2, sort_keys=True) + "\n"
    out_path.write_text(txt, encoding="utf-8")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def compute_frozen_stage2_code_digests(repo_root: Path) -> dict[str, str]:
    """Compute SHA-256 digests of the frozen Stage-2 loader, prescore, report, & driver."""
    root = repo_root.resolve()
    digests: dict[str, str] = {}
    for rel in FROZEN_STAGE2_CODE_RELPATHS:
        fpath = root / rel
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen Stage-2 source file: {fpath}")
        digests[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return digests


def build_prescore_v1_2_2_artifact(
    repo_root: Path,
    *,
    bert_hook_parity_preflight: Mapping[str, Any],
) -> dict[str, Any]:
    """Build versioned `prescore_v1_2_2` implementing Astra's Option-1 replacement release."""
    base = build_prescore_v1_2_1_artifact()
    branches_v122: list[dict[str, Any]] = []
    for br in base["scheduled_9_dev_val_branches_fixed_denominator"]["branches"]:
        b_copy = dict(br)
        if int(b_copy["branch_index"]) == 9:
            b_copy["parent_distinct_referenced_float_elements"] = 6_341_690
            b_copy["parent_named_float_entries"] = 10_279_028
            b_copy["parent_within_10m_unique_ceiling"] = True
            b_copy["primary_grid_feasible"] = False
            b_copy["primary_grid_status"] = (
                "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED"
            )
            b_copy["quarantined_pair_forwards_executed"] = 0
        branches_v122.append(b_copy)

    elig_cnt = sum(1 for b in branches_v122 if b["primary_grid_feasible"])
    na_cnt = sum(1 for b in branches_v122 if not b["primary_grid_feasible"])

    return {
        "astra_replacement_release_disposition": {
            "corrected_electra_parent_storage_aliasing_size_audit": {
                "aliasing_mechanism": (
                    "Both generator word embeddings and generator decoder weight alias "
                    "the discriminator word embedding; generator decoder bias aliases "
                    "generator prediction bias."
                ),
                "below_10m_unique_parameter_ceiling": True,
                "discriminator_float_entries": 5_741_549,
                "distinct_referenced_float_storage_elements": 6_341_690,
                "generator_unique_float_elements": 2_553_549,
                "hard_unique_param_ceiling": 10_000_000,
                "independent_verifier_app_id": "ap-uORKIxlnY9wMaDDNfv41Px",
                "named_float_entries_count": 10_279_028,
                "parent_repo_id": "bsu-slim/electra-tiny",
                "parent_revision": "ef5d6b36ca820eef8f4c745a6ac4edd66c1d1086",
                "shared_aliased_float_elements_across_disc_and_gen": 1_953_408,
                "state_tensor_count": 603,
                "tensor_payloads_opened": 0,
                "why_quarantined_under_option_1": (
                    "Archive satisfies <= 10,000,000 unique parameters (6,341,690 distinct "
                    "referenced float storage elements), but publishes custom "
                    "discriminator_predictions.{dense, LayerNorm, classifier} keys plus "
                    "generator.* keys so the registered full parent module "
                    "(ElectraForPreTraining) fails native strict=True loading; Option 2 "
                    "would project the state dict to a different declared parent interface."
                ),
                "zip_central_directory_metadata_bytes_read": 158_666,
            },
            "quarantine_status": "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED",
            "quarantined_branch_index": 9,
            "quarantined_child_repo_id": "anhleHGF/tiny-electra-sst2-distilled",
            "quarantined_pair_forwards_executed_in_replacement": 0,
            "quarantined_parent_repo_id": "bsu-slim/electra-tiny",
            "quarantined_parent_revision": "ef5d6b36ca820eef8f4c745a6ac4edd66c1d1086",
            "replacement_l4_workers_authorized": 2,
            "replacement_reservation_usd": 1.169167,
            "replacement_worker_timeout_sec": 1800,
            "sealed_test_looks_authorized": 0,
            "selected_option": "Option_1_quarantine_electra_pair_one_replacement_2x1800s_L4",
        },
        "bert_mlm_hook_prediction_logits_preflight_parity": dict(
            bert_hook_parity_preflight
        ),
        "bound_manifest_v1_2_sha256": RELEASED_MANIFEST_V1_2_SHA256,
        "bound_released_commit_sha": RELEASED_STAGE2_COMMIT_SHA,
        "frozen_pre_dispatch_code_digests": compute_frozen_stage2_code_digests(
            repo_root
        ),
        "frozen_quarantined_skip_repos": list(FROZEN_QUARANTINED_SKIP_REPOS),
        "p2_b10_hadamard12_audit": base["p2_b10_hadamard12_audit"],
        "p2_convex_target_rule": base["p2_convex_target_rule"],
        "p2_frozen_50_combinations": base["p2_frozen_50_combinations"],
        "p3_multi_candidate_galleries_and_singleton_na_contract": base[
            "p3_multi_candidate_galleries_and_singleton_na_contract"
        ],
        "preserved_first_failed_dispatch_audit": {
            "emitted_or_viewed_dev_val_scores": 0,
            "modal_app_id": "ap-eRSzlU0aHCaL6xcQTYgPbN",
            "precise_provider_exception": (
                "AttributeError: 'BertForPreTrainingOutput' object has no attribute 'ndim'"
            ),
            "provider_settled_usd": 0.03714834,
            "retained_full_reservation_usd": 1.169167,
            "substantiated_worker_execution_vs_unviewed_scores": (
                "Two parallel L4 workers (vision, text) launched under .map(['vision', 'text']) "
                "and ran ~74s wall-clock before sibling-exception cancellation ($0.03714834 "
                "provider settled). Text worker failed deterministically inside "
                "forward_logits_and_penultimate on its first BERT parent branch (train_cal "
                "lindeberg/tiny-bert-sst2-distilled, parent google/bert_uncased_L-2_H-128_A-2, "
                "after 2 locate-head validation forwards + 1 first-batch forward on train_cal "
                "prior to reaching any text dev_val branch). Vision worker ran concurrently in "
                "its own container executing unreturned local forwards in memory prior to .map() "
                "cancellation; zero worker payloads, checkpoints, or dev_val scores were ever "
                "emitted, persisted, or viewed."
            ),
            "worker_modalities_launched": ["vision", "text"],
            "workers_launched_count": 2,
        },
        "preserved_prescore_v1_2_1_sha256": PRESERVED_PRESCORE_V1_2_1_SHA256,
        "scheduled_9_dev_val_branches_fixed_denominator": {
            "branches": branches_v122,
            "eligible_primary_grid_branches_count": elig_cnt,
            "fixed_promotion_denominator": 9,
            "infeasible_na_branches_count": na_cnt,
            "max_observable_win_fraction_over_fixed_9": round(elig_cnt / 9.0, 6),
            "max_observable_wins_over_fixed_9": elig_cnt,
            "min_wins_required_for_80pct_of_9": 8,
            "prospective_stage3_5m_10m_expansion_earned": False,
            "prospective_stage3_promotion_disposition": "STAGE_3_NOT_EARNED",
        },
        "schema_version": "muat_real_hf_pilot_prescore_v1_2_2",
    }


def verify_prescore_v1_2_2_invariants(
    artifact: Mapping[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Fail-closed invariant & frozen code-digest check before replacement Stage-2 L4 run."""
    root = repo_root.resolve()
    v121_path = (
        root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "real_hf_zoo_pilot_prescore_v1_2_1.json"
    )
    if v121_path.exists():
        act_v121_sha = hashlib.sha256(v121_path.read_bytes()).hexdigest()
        if act_v121_sha != PRESERVED_PRESCORE_V1_2_1_SHA256:
            raise ValueError(
                f"Preserved prescore v1.2.1 SHA mismatch: {act_v121_sha} != "
                f"{PRESERVED_PRESCORE_V1_2_1_SHA256}"
            )

    if artifact.get("schema_version") != "muat_real_hf_pilot_prescore_v1_2_2":
        raise ValueError("Invalid schema_version for prescore v1.2.2")
    if artifact.get("bound_released_commit_sha") != RELEASED_STAGE2_COMMIT_SHA:
        raise ValueError("Released commit SHA mismatch in prescore v1.2.2")
    if artifact.get("bound_manifest_v1_2_sha256") != RELEASED_MANIFEST_V1_2_SHA256:
        raise ValueError("Manifest v1.2 SHA-256 mismatch in prescore v1.2.2")
    if artifact.get("preserved_prescore_v1_2_1_sha256") != PRESERVED_PRESCORE_V1_2_1_SHA256:
        raise ValueError("Preserved prescore v1.2.1 SHA pointer mismatch in v1.2.2")

    if tuple(artifact.get("frozen_quarantined_skip_repos", ())) != FROZEN_QUARANTINED_SKIP_REPOS:
        raise ValueError("Frozen quarantined skip list mismatch in prescore v1.2.2")

    live_digests = compute_frozen_stage2_code_digests(root)
    frozen_digests = dict(artifact.get("frozen_pre_dispatch_code_digests", {}))
    if frozen_digests != live_digests:
        raise ValueError(
            f"Frozen Stage-2 code digest mismatch: frozen={frozen_digests} vs live={live_digests}"
        )

    disp = artifact["astra_replacement_release_disposition"]
    size_aud = disp["corrected_electra_parent_storage_aliasing_size_audit"]
    if (
        disp["quarantine_status"]
        != "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED"
        or int(disp["quarantined_pair_forwards_executed_in_replacement"]) != 0
        or int(size_aud["state_tensor_count"]) != 603
        or int(size_aud["named_float_entries_count"]) != 10_279_028
        or int(size_aud["distinct_referenced_float_storage_elements"]) != 6_341_690
        or int(size_aud["discriminator_float_entries"]) != 5_741_549
        or int(size_aud["generator_unique_float_elements"]) != 2_553_549
        or int(size_aud["shared_aliased_float_elements_across_disc_and_gen"]) != 1_953_408
        or size_aud["below_10m_unique_parameter_ceiling"] is not True
    ):
        raise ValueError("ELECTRA storage-aliasing size or Option-1 quarantine mismatch")

    dev_meta = artifact["scheduled_9_dev_val_branches_fixed_denominator"]
    if (
        int(dev_meta["fixed_promotion_denominator"]) != 9
        or int(dev_meta["min_wins_required_for_80pct_of_9"]) != 8
        or int(dev_meta["eligible_primary_grid_branches_count"]) != 7
        or int(dev_meta["infeasible_na_branches_count"]) != 2
        or int(dev_meta["max_observable_wins_over_fixed_9"]) != 7
        or dev_meta["prospective_stage3_5m_10m_expansion_earned"] is not False
        or dev_meta["prospective_stage3_promotion_disposition"] != "STAGE_3_NOT_EARNED"
    ):
        raise ValueError("Fixed 9-branch / 7-eligible / STAGE_3_NOT_EARNED contract mismatch")

    bert_parity = artifact["bert_mlm_hook_prediction_logits_preflight_parity"]
    parents_checked = list(bert_parity.get("parents_verified", []))
    if len(parents_checked) < 1:
        raise ValueError("prescore v1.2.2 requires >= 1 verified BertForPreTraining hook check")
    for p_row in parents_checked:
        if (
            float(p_row["pos0_max_abs_diff_vs_prediction_logits"]) > 1e-5
            or float(p_row["full_seq_max_abs_diff_vs_prediction_logits"]) > 1e-5
            or int(p_row["public_probe_validation_examples_queried"]) != 2
        ):
            raise ValueError(f"BERT prediction_logits hook parity check failed: {p_row!r}")

    return {
        "eligible_primary_grid_branches": 7,
        "fixed_promotion_denominator": 9,
        "frozen_code_files_verified": len(live_digests),
        "infeasible_na_branches": 2,
        "max_observable_wins_over_fixed_9": 7,
        "prescore_v1_2_2_invariants_passed": True,
        "prospective_stage3_disposition": "STAGE_3_NOT_EARNED",
    }


def write_prescore_v1_2_2_json(
    repo_root: Path,
    out_path: Path,
    *,
    bert_hook_parity_preflight: Mapping[str, Any],
) -> str:
    """Serialize deterministic prescore v1.2.2 JSON, verify invariants, & return SHA-256."""
    art = build_prescore_v1_2_2_artifact(
        repo_root, bert_hook_parity_preflight=bert_hook_parity_preflight
    )
    verify_prescore_v1_2_2_invariants(art, repo_root=repo_root)
    txt = json.dumps(art, indent=2, sort_keys=True) + "\n"
    out_path.write_text(txt, encoding="utf-8")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()
