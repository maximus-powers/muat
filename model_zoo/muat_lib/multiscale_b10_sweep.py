"""Lane B: Multi-Scale `B = 1, 2, 4, 6, 8, 10` Behavioral Complexity Sweep (`<= 34K` -> `1M-5M` -> `5M-10M`).

Implements the 3-scale behavioral superposition and Principle-7 latent-geometry atlas
protocol under strict Ryan Xu (`milestones/ORCHESTRATION.md`) Faraday-Maxwell discipline:
  - Scale 1 (`<= 34,000` Unique-Param Controlled Anchor):
      `Scale1ControlledTransformer101` (`33,917 <= 34,000` unique storage params by
      `data_ptr()`, including token/positional embeddings, LayerNorms, attention/FFN,
      and the full `101`-class readout head; `d_act = 40 > 32`) on a deterministic
      `101`-class relational sequence task (`10 x 6` active behavior groups `G_0..G_9`
      + `41` external protected classes `60..100`), explicitly documenting why
      `s1_gru_35k` (`35,608 > 34,000`) and `s1_tf_34k_101head` (`38,161 > 34,000`)
      are excluded.
  - Scale 2 (`1M-5M` Real-HF Alignment Cohort):
      Exact schema/metric/bank binding to `Saeid/mobilevit-x-small-finetuned-lora-food101`
      (`1,971,733`, `d_act=384`), `rajkr/mobilenet-v2-food101` (`2,353,253`, `d_act=1280`),
      and 60-way `gokuls/bert_uncased_L-4_H-128_A-2_massive` (`4,790,204`, `d_act=128`).
  - Scale 3 (`5M-10M` Real-HF Extension, `0` Sealed Escrow Looks):
      Vision `Food-101` 101-way `Tr13/my_awesome_food_model` (`5,002,373`, `d_act=640`)
      and `gabrielganan/efficientnet_b1-food101` (`6,642,565`, `d_act=1280`), plus
      non-sealed Text `MASSIVE` 60-way `gokuls/bert_uncased_L-6_H-128_A-2_massive`
      (`5,186,748`, `d_act=128`), `gokuls/bert_uncased_L-8_H-128_A-2_massive`
      (`5,583,292`, `d_act=128`), and `gokuls/bert_uncased_L-2_H-256_A-4_massive`
      (`9,606,460`, `d_act=256`).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .m3_behavioral_atlas import (
    fit_whitened_pca_ridge_chart,
    predict_whitened_pca_ridge_chart,
)
from .m5_compilation_engine import (
    solve_alphaedit_nullspace_update,
    solve_dual_gram_ridge_head,
)
from .m8_scaling_metrology import full_total_variation
from .real_hf_pilot import (
    DETERMINISTIC_SPLIT_SEED,
    FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS,
    HARD_UNIQUE_PARAM_CEILING,
    PINNED_CENSUS_V1_SHA256,
    PINNED_SIDECAR_V1_1_SHA256,
    QUARANTINED_STAGE2_CHILD_REPOS,
    QUARANTINED_STAGE2_PARENT_REPOS,
    BranchSpec,
    assert_repo_allowed_in_stage2,
    audit_head_hook_parity_on_2_public_examples,
    count_unique_params_by_data_ptr,
    forward_logits_and_penultimate,
    load_strict_hf_module,
    load_strict_peft_merged_child,
    partition_stratified_p2_banks,
    preprocess_text_rows_to_batches,
    resolve_documented_label_bijection,
)
from .real_hf_prescore import (
    B10_HADAMARD12_SIGN_STRINGS,
    TARGET_MIX_ALPHA,
    build_p2_combination_rows,
    compute_ytrue_routed_convex_target_distribution,
    permute_food101_class_within_group,
    verify_prescore_v1_2_1_invariants,
)

__all__ = [
    "B10_HADAMARD12_SIGN_STRINGS",
    "B_COMPLEXITY_GRID",
    "FIXED_ROOT_DSUB_GRID",
    "FROZEN_DZ_TV_TOLERANCE",
    "LANE_B_STUDY_ID",
    "LANE_B_STUDY_SUBCAP_USD",
    "PINNED_PRESCORE_V1_2_3_SHA256",
    "PRINCIPLE7_DZ_GRID",
    "PRINCIPLE7_KNN_K_GRID",
    "SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS",
    "SCALE1_HARD_PARAM_CEILING",
    "SCALE2_MAX_INCLUSIVE_PARAMS",
    "SCALE2_MIN_EXCLUSIVE_PARAMS",
    "SCALE3_MAX_INCLUSIVE_PARAMS",
    "SCALE3_MIN_EXCLUSIVE_PARAMS",
    "MultiscaleSubjectSpec",
    "Scale1ControlledTransformer101",
    "Scale1ControlledTransformerBlock",
    "audit_scale1_architecture_and_exclusions",
    "build_multiscale_b10_manifest_v1",
    "build_scale1_patch_conflict_sequences",
    "compute_fitted_multiscale_b10_packet_sha256",
    "compute_self_alias_removed_behavioral_knn_purity",
    "fit_multiscale_b10_phase_a",
    "generate_scale1_synthetic_101class_dataset",
    "load_lane_b_subject_specs_from_sidecar",
    "score_multiscale_b10_phase_b",
    "train_scale1_controlled_anchor_w0",
    "verify_pre_forward_p2_bank_isolation",
    "verify_real_hf_subject_on_cpu_zero_eval",
]

LANE_B_STUDY_ID = "lane_b_b10_multiscale"
LANE_B_STUDY_SUBCAP_USD = 2.50

SCALE1_HARD_PARAM_CEILING = 34_000
SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS = 33_917
SCALE2_MIN_EXCLUSIVE_PARAMS = 1_000_000
SCALE2_MAX_INCLUSIVE_PARAMS = 5_000_000
SCALE3_MIN_EXCLUSIVE_PARAMS = 5_000_000
SCALE3_MAX_INCLUSIVE_PARAMS = HARD_UNIQUE_PARAM_CEILING  # 10,000,000

SCALE1_VOCAB_SIZE = 32
SCALE1_SEQ_LEN = 16
SCALE1_D_MODEL = 40
SCALE1_N_HEADS = 4
SCALE1_N_LAYERS = 2
SCALE1_D_FF = 88
SCALE1_NUM_CLASSES = 101

B_COMPLEXITY_GRID: tuple[int, ...] = (1, 2, 4, 6, 8, 10)
PRINCIPLE7_DZ_GRID: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 16, 20, 32)
FIXED_ROOT_DSUB_GRID: tuple[int, ...] = (8, 12, 16, 32)
PRINCIPLE7_KNN_K_GRID: tuple[int, ...] = (1, 3, 5)
FROZEN_DZ_TV_TOLERANCE = 0.05

PINNED_PRESCORE_V1_2_3_SHA256 = (
    "9456e26345c9a84d569ef707a9f376180e2767ac985bdc2bf72fa31dbb13306b"
)

# 10 frozen pairwise-distinct bijections of {0..5} defining semantically distinct
# relational rules `(GROUP_RELATIONAL_PERMS[g][u] + v) mod 6 == c` across G_0..G_9.
GROUP_RELATIONAL_PERMS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5),
    (1, 3, 5, 0, 2, 4),
    (2, 5, 1, 4, 0, 3),
    (5, 4, 3, 2, 1, 0),
    (3, 0, 4, 1, 5, 2),
    (4, 2, 0, 5, 3, 1),
    (1, 0, 3, 2, 5, 4),
    (2, 3, 4, 5, 0, 1),
    (4, 5, 0, 1, 2, 3),
    (5, 1, 4, 0, 3, 2),
)


@dataclass(frozen=True)
class MultiscaleSubjectSpec:
    """Specification of a pinned subject root in the 3-scale Lane-B `B=1..10` ladder."""

    subject_id: str
    scale_rung: str
    size_bucket: str
    modality: str
    family_id: str
    author_namespace: str
    parent_repo_id: str
    parent_revision: str
    root_repo_id: str
    root_revision: str
    finetune_kind: str
    dataset_key: str
    num_classes: int
    expected_unique_params: int
    expected_d_act: int
    comparison_axis_tags: tuple[str, ...]
    width_scope_tag: str
    statistical_independence_role: str


class Scale1ControlledTransformerBlock(nn.Module):
    """Pre-LN dot-product attention + ReLU FFN block for the `<= 34,000` controlled anchor."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d_mod = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, d_mod)
        x = x + self.proj(attn)
        x = x + self.ff2(F.relu(self.ff1(self.ln2(x))))
        return x


class Scale1ControlledTransformer101(nn.Module):
    """Controlled `33,917 <= 34,000` unique-param 2-layer Pre-LN Transformer with `101`-class head."""

    def __init__(
        self,
        vocab_size: int = SCALE1_VOCAB_SIZE,
        seq_len: int = SCALE1_SEQ_LEN,
        d_model: int = SCALE1_D_MODEL,
        n_heads: int = SCALE1_N_HEADS,
        n_layers: int = SCALE1_N_LAYERS,
        d_ff: int = SCALE1_D_FF,
        num_classes: int = SCALE1_NUM_CLASSES,
        seed: int = DETERMINISTIC_SPLIT_SEED,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.num_classes = num_classes

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList(
            [
                Scale1ControlledTransformerBlock(d_model, n_heads, d_ff)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward_penultimate(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(input_ids) + self.pos_emb[:, : input_ids.shape[1], :]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h).mean(dim=1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_penultimate(input_ids))


def _layer_by_layer_unique_storage_breakdown(module: nn.Module) -> dict[str, Any]:
    """Return exact per-parameter unique storage table using `untyped_storage().data_ptr()`."""
    seen_keys: set[tuple[int, int, tuple[int, ...]]] = set()
    rows: list[dict[str, Any]] = []
    unique_total = 0
    for name, param in module.named_parameters(remove_duplicate=False):
        key = (
            int(param.untyped_storage().data_ptr()),
            int(param.storage_offset()),
            tuple(int(s) for s in param.shape),
        )
        is_new = key not in seen_keys
        n_elem = int(param.numel())
        if is_new:
            seen_keys.add(key)
            unique_total += n_elem
        rows.append(
            {
                "counted_in_unique_total": is_new,
                "name": name,
                "numel": n_elem,
                "shape": [int(s) for s in param.shape],
            }
        )
    ptr_check = count_unique_params_by_data_ptr(module)
    if ptr_check["unique_params_by_data_ptr"] != unique_total:
        raise RuntimeError(
            f"Storage count mismatch: {ptr_check['unique_params_by_data_ptr']} != {unique_total}"
        )
    return {
        "layers": rows,
        "tied_groups": ptr_check["tied_groups"],
        "unique_params_by_data_ptr": unique_total,
    }


def audit_scale1_architecture_and_exclusions() -> dict[str, Any]:
    """Verify `Scale1ControlledTransformer101 <= 34,000` and prove `s1_gru_35k` exclusion."""
    from model_zoo.dataset_generation.zoo1_c_tasks import CSuiteGRU, CSuiteTransformer

    anchor = Scale1ControlledTransformer101()
    anchor_audit = _layer_by_layer_unique_storage_breakdown(anchor)
    n_anchor = int(anchor_audit["unique_params_by_data_ptr"])
    if n_anchor > SCALE1_HARD_PARAM_CEILING:
        raise RuntimeError(
            f"Scale-1 ceiling violated: {n_anchor} > {SCALE1_HARD_PARAM_CEILING}"
        )
    if n_anchor != SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS:
        raise RuntimeError(
            f"Unexpected Scale-1 param count: {n_anchor} != {SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS}"
        )

    # Audit excluded `s1_gru_35k` (35,608 at 8 classes; 40,909 at 101 classes)
    gru_8way = CSuiteGRU(
        vocab_size=24, emb_dim=32, hidden_dim=56, num_layers=2, num_classes=8
    )
    gru_101way = CSuiteGRU(
        vocab_size=24, emb_dim=32, hidden_dim=56, num_layers=2, num_classes=101
    )
    n_gru_8 = int(count_unique_params_by_data_ptr(gru_8way)["unique_params_by_data_ptr"])
    n_gru_101 = int(
        count_unique_params_by_data_ptr(gru_101way)["unique_params_by_data_ptr"]
    )
    if n_gru_8 != 35_608 or n_gru_8 <= SCALE1_HARD_PARAM_CEILING:
        raise RuntimeError(f"Expected s1_gru_35k 8-way to be 35,608 > 34,000, got {n_gru_8}")

    # Audit `s1_tf_34k` (33,976 at 8 classes -> 38,161 > 34,000 when given a 101-class head)
    tf_s1_8way = CSuiteTransformer(
        vocab_size=24,
        seq_len=12,
        d_model=44,
        n_heads=4,
        n_layers=2,
        d_ff=88,
        num_classes=8,
    )
    tf_s1_101way = CSuiteTransformer(
        vocab_size=24,
        seq_len=12,
        d_model=44,
        n_heads=4,
        n_layers=2,
        d_ff=88,
        num_classes=101,
    )
    n_tf_8 = int(
        count_unique_params_by_data_ptr(tf_s1_8way)["unique_params_by_data_ptr"]
    )
    n_tf_101 = int(
        count_unique_params_by_data_ptr(tf_s1_101way)["unique_params_by_data_ptr"]
    )
    if n_tf_8 != 33_976 or n_tf_101 != 38_161:
        raise RuntimeError(
            f"Unexpected s1_tf_34k counts: 8-way={n_tf_8}, 101-way={n_tf_101}"
        )

    emb_params = sum(
        row["numel"]
        for row in anchor_audit["layers"]
        if row["name"] in ("tok_emb.weight", "pos_emb")
    )
    ln_params = sum(
        row["numel"] for row in anchor_audit["layers"] if ".ln" in row["name"] or row["name"].startswith("ln_")
    )
    head_params = sum(
        row["numel"] for row in anchor_audit["layers"] if row["name"].startswith("head.")
    )
    attn_ffn_params = n_anchor - emb_params - ln_params - head_params

    return {
        "anchor_arch_id": "scale1_tf_34k_101way",
        "anchor_component_totals": {
            "attention_and_ffn_params": attn_ffn_params,
            "LayerNorm_params": ln_params,
            "output_readout_101class_head_params": head_params,
            "token_and_positional_embedding_params": emb_params,
            "total_unique_params_by_data_ptr": n_anchor,
        },
        "anchor_hyperparameters": {
            "d_ff": SCALE1_D_FF,
            "d_model": SCALE1_D_MODEL,
            "n_heads": SCALE1_N_HEADS,
            "n_layers": SCALE1_N_LAYERS,
            "num_classes": SCALE1_NUM_CLASSES,
            "seq_len": SCALE1_SEQ_LEN,
            "vocab_size": SCALE1_VOCAB_SIZE,
        },
        "anchor_layer_breakdown": anchor_audit["layers"],
        "anchor_tied_groups": anchor_audit["tied_groups"],
        "anchor_unique_params_by_data_ptr": n_anchor,
        "d_act_exceeds_max_dsub_32": SCALE1_D_MODEL > max(FIXED_ROOT_DSUB_GRID),
        "excluded_s1_comparison_cells": [
            {
                "arch_id": "s1_gru_35k",
                "exclusion_reason": (
                    "Exceeds strict <= 34,000 Scale-1 storage ceiling even with an 8-class head "
                    "(35,608 > 34,000), and reaches 40,909 > 34,000 with a 101-class head."
                ),
                "unique_params_8class_head": n_gru_8,
                "unique_params_101class_head": n_gru_101,
            },
            {
                "arch_id": "s1_tf_34k_unadjusted_d44",
                "exclusion_reason": (
                    "Fits <= 34,000 only with an 8-class readout head (33,976); expanding "
                    "nn.Linear(44, 8) (360p) to nn.Linear(44, 101) (4,545p) yields 38,161 > 34,000. "
                    "Reducing d_model from 44 to 40 (with vocab=32, seq_len=16, d_ff=88) yields "
                    "33,917 <= 34,000 while keeping d_act=40 > max(d_sub)=32."
                ),
                "unique_params_8class_head": n_tf_8,
                "unique_params_101class_head": n_tf_101,
            },
        ],
        "hard_scale1_ceiling": SCALE1_HARD_PARAM_CEILING,
        "strictly_within_34k_ceiling": n_anchor <= SCALE1_HARD_PARAM_CEILING,
    }


def _sample_single_scale1_sequence(
    class_id: int,
    rng: np.random.Generator,
) -> list[int]:
    """Sample one 16-token relational sequence for `class_id in {0..100}`."""
    if not (0 <= class_id < SCALE1_NUM_CLASSES):
        raise ValueError(f"Out-of-range class_id={class_id}")

    # Fill all 16 background slots with distractor tokens in {24..31}
    seq = rng.integers(24, 32, size=SCALE1_SEQ_LEN, dtype=np.int64).tolist()
    p_left = int(rng.integers(0, 2))
    p_right = 8 + int(rng.integers(0, 2))

    if class_id < 60:
        group_id = class_id // 6
        sub_cls = class_id % 6
        motif_tok = 2 + group_id
        perm_g = GROUP_RELATIONAL_PERMS[group_id]

        # Left clause relational triple (0.0 marginal bits per individual argument token!)
        u_l = int(rng.integers(0, 6))
        v_l = (sub_cls - perm_g[u_l]) % 6
        seq[p_left] = motif_tok
        seq[p_left + 1] = 12 + u_l
        seq[p_left + 2] = 18 + v_l

        # Right clause relational triple (independent argument draw, enabling 50/50 clause conflicts)
        u_r = int(rng.integers(0, 6))
        v_r = (sub_cls - perm_g[u_r]) % 6
        seq[p_right] = motif_tok
        seq[p_right + 1] = 12 + u_r
        seq[p_right + 2] = 18 + v_r
    else:
        ext_idx = class_id - 60  # 0..40
        hdr_tok = 0 if ext_idx < 21 else 1
        rem = ext_idx if ext_idx < 21 else (ext_idx - 21)
        q1 = rem // 6  # 0..3
        q0 = rem % 6  # 0..5

        seq[p_left] = hdr_tok
        seq[p_left + 1] = 12 + q1
        seq[p_left + 2] = 18 + q0

        seq[p_right] = hdr_tok
        seq[p_right + 1] = 12 + q1
        seq[p_right + 2] = 18 + q0
    return [int(t) for t in seq]


def generate_scale1_synthetic_101class_dataset(
    *,
    seed: int = DETERMINISTIC_SPLIT_SEED,
    base_train_per_class: int = 108,
    p2_pool_per_class: int = 36,
) -> dict[str, Any]:
    """Generate pairwise-disjoint `D_base_train` and 6 stratified P2 banks for Scale 1 (`101` classes)."""
    rng = np.random.default_rng(seed)
    seen_hashes: set[str] = set()

    def _draw_unique_rows(per_class: int) -> list[dict[str, Any]]:
        rows_out: list[dict[str, Any]] = []
        for _round in range(per_class):
            for cls_id in range(SCALE1_NUM_CLASSES):
                while True:
                    tokens = _sample_single_scale1_sequence(cls_id, rng)
                    raw_key = ",".join(str(v) for v in tokens).encode("ascii")
                    gh = hashlib.sha256(f"{seed}:scale1:".encode("ascii") + raw_key).hexdigest()
                    if gh not in seen_hashes:
                        seen_hashes.add(gh)
                        rows_out.append(
                            {
                                "group_hash": gh,
                                "input_ids": tokens,
                                "label": cls_id,
                            }
                        )
                        break
        return rows_out

    base_train_rows = _draw_unique_rows(base_train_per_class)
    p2_pool_rows = sorted(
        _draw_unique_rows(p2_pool_per_class),
        key=lambda r: str(r["group_hash"]),
    )

    p2_banks = partition_stratified_p2_banks(
        p2_pool_rows,
        num_classes=SCALE1_NUM_CLASSES,
        skip_p1_prefix=0,
        reserve_p3_tail=0,
    )

    base_hashes = {str(r["group_hash"]) for r in base_train_rows}
    for b_key in (
        "rows_construct",
        "rows_prot_fit",
        "rows_probe_unlabeled",
        "rows_qual",
        "rows_eval",
        "rows_patch_parents",
    ):
        for r in p2_banks[b_key]:
            if str(r["group_hash"]) in base_hashes:
                raise RuntimeError(f"Scale-1 D_base_train leaked into {b_key}!")

    base_train_sha = hashlib.sha256(
        "|".join(str(r["group_hash"]) for r in base_train_rows).encode("ascii")
    ).hexdigest()

    return {
        "base_train_rows": base_train_rows,
        "base_train_sha256": base_train_sha,
        "base_train_total": len(base_train_rows),
        "num_classes": SCALE1_NUM_CLASSES,
        "p2_banks": p2_banks,
        "seed": seed,
    }


def build_scale1_patch_conflict_sequences(
    rows_patch_parents: Sequence[Mapping[str, Any]],
    *,
    max_pairs: int = 48,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Construct `50/50` left-clause/right-clause conflict sequences pairing distinct active groups."""
    active_rows = [r for r in rows_patch_parents if int(r["label"]) < 60]
    by_grp: dict[int, list[Mapping[str, Any]]] = {g: [] for g in range(10)}
    for r in active_rows:
        by_grp[int(r["label"]) // 6].append(r)

    ordered_active: list[Mapping[str, Any]] = []
    max_len = max((len(v) for v in by_grp.values()), default=0)
    for idx in range(max_len):
        for g in range(10):
            if idx < len(by_grp[g]):
                ordered_active.append(by_grp[g][idx])

    ext_rows = [r for r in rows_patch_parents if int(r["label"]) >= 60]
    combined = ordered_active + ext_rows
    source = combined if len(combined) >= 2 else list(rows_patch_parents)
    n_pairs = min(max_pairs, len(source) // 2)
    conflict_seqs: list[list[int]] = []
    pair_meta: list[dict[str, Any]] = []
    half = SCALE1_SEQ_LEN // 2
    for i in range(n_pairs):
        left_row = source[2 * i]
        right_row = source[2 * i + 1]
        merged = list(left_row["input_ids"][:half]) + list(right_row["input_ids"][half:])
        conflict_seqs.append(merged)
        y_l = int(left_row["label"])
        y_r = int(right_row["label"])
        pair_meta.append(
            {
                "left_group": y_l // 6 if y_l < 60 else -1,
                "left_label": y_l,
                "right_group": y_r // 6 if y_r < 60 else -1,
                "right_label": y_r,
            }
        )
    return torch.tensor(conflict_seqs, dtype=torch.long), pair_meta


def train_scale1_controlled_anchor_w0(
    base_train_rows: Sequence[Mapping[str, Any]],
    *,
    val_check_rows: Sequence[Mapping[str, Any]],
    epochs: int = 68,
    batch_size: int = 384,
    lr: float = 5.5e-3,
    min_required_acc: float = 0.95,
    seed: int = DETERMINISTIC_SPLIT_SEED,
    device: torch.device | None = None,
) -> tuple[Scale1ControlledTransformer101, dict[str, Any]]:
    """Train Scale-1 base anchor `W_0` cleanly on `D_base_train` ONLY (`> 95%` 101-class accuracy)."""
    t0 = time.perf_counter()
    dev = device if device is not None else torch.device("cpu")
    torch.manual_seed(seed)

    model = Scale1ControlledTransformer101(seed=seed).to(dev)
    x_train = torch.tensor(
        [list(r["input_ids"]) for r in base_train_rows], dtype=torch.long, device=dev
    )
    y_train = torch.tensor(
        [int(r["label"]) for r in base_train_rows], dtype=torch.long, device=dev
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_train = int(x_train.shape[0])
    total_steps = max(1, epochs * math.ceil(n_train / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_steps, eta_min=lr * 0.05
    )

    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(n_train, generator=gen).to(dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            loss.backward()
            opt.step()
            sched.step()

    model.eval()
    x_val = torch.tensor(
        [list(r["input_ids"]) for r in val_check_rows], dtype=torch.long, device=dev
    )
    y_val = torch.tensor(
        [int(r["label"]) for r in val_check_rows], dtype=torch.long, device=dev
    )
    with torch.no_grad():
        tr_preds = torch.argmax(model(x_train), dim=-1)
        tr_acc = float((tr_preds == y_train).to(torch.float64).mean().item())
        val_logits = model(x_val)
        val_preds = torch.argmax(val_logits, dim=-1)
        val_acc = float((val_preds == y_val).to(torch.float64).mean().item())

    per_group_acc: dict[str, float] = {}
    for g in range(10):
        mask_g = (y_val >= 6 * g) & (y_val < 6 * (g + 1))
        if int(mask_g.sum().item()) > 0:
            per_group_acc[f"G_{g}"] = round(
                float((val_preds[mask_g] == y_val[mask_g]).to(torch.float64).mean().item()),
                6,
            )
    ext_mask = y_val >= 60
    ext_acc = (
        round(
            float((val_preds[ext_mask] == y_val[ext_mask]).to(torch.float64).mean().item()),
            6,
        )
        if int(ext_mask.sum().item()) > 0
        else None
    )

    if val_acc <= min_required_acc:
        raise RuntimeError(
            f"Scale-1 anchor W_0 held-out 101-class accuracy {val_acc:.4f} <= {min_required_acc:.2f}"
        )

    ptr_info = count_unique_params_by_data_ptr(model)
    return model, {
        "base_train_acc": round(tr_acc, 6),
        "base_train_rows": n_train,
        "epochs": epochs,
        "external_41class_val_acc": ext_acc,
        "heldout_101class_acc": round(val_acc, 6),
        "min_per_group_val_acc": min(per_group_acc.values()) if per_group_acc else val_acc,
        "passed_95pct_101class_separation_gate": val_acc > min_required_acc,
        "per_group_val_acc": per_group_acc,
        "train_elapsed_sec": round(time.perf_counter() - t0, 3),
        "unique_params_by_data_ptr": ptr_info["unique_params_by_data_ptr"],
    }


def verify_pre_forward_p2_bank_isolation(
    p2_banks: Mapping[str, Any],
    *,
    num_classes: int,
    expected_bank_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed 4-role probe isolation & pre-forward SHA-256 bank guard (`0` sealed looks)."""
    rows_construct = list(p2_banks["rows_construct"])
    rows_prot_fit = list(p2_banks["rows_prot_fit"])
    rows_probe = list(p2_banks["rows_probe_unlabeled"])
    rows_qual = list(p2_banks["rows_qual"])
    rows_eval = list(p2_banks["rows_eval"])
    rows_patch = list(p2_banks["rows_patch_parents"])

    if any("label" in r for r in rows_probe):
        raise RuntimeError(
            "4-role probe isolation violation: unlabeled P_probe contains ground-truth 'label'!"
        )

    expected_sizes = (
        ("D_prot_fit", len(rows_prot_fit), 64),
        ("P_probe", len(rows_probe), 320),
        ("D_qual", len(rows_qual), 192),
        ("D_eval", len(rows_eval), 384),
        ("D_patch_parents", len(rows_patch), 96),
    )
    for b_name, act_len, exp_len in expected_sizes:
        if act_len != exp_len:
            raise RuntimeError(
                f"Bank size contract mismatch on {b_name}: got {act_len}, expected {exp_len}"
            )
    if len(rows_construct) < 120:
        raise RuntimeError(f"D_construct too small: {len(rows_construct)}")

    named = (
        ("D_construct", rows_construct),
        ("D_prot_fit", rows_prot_fit),
        ("P_probe", rows_probe),
        ("D_qual", rows_qual),
        ("D_eval", rows_eval),
        ("D_patch_parents", rows_patch),
    )
    seen: set[str] = set()
    computed_digests: dict[str, str] = {}
    for b_name, b_rows in named:
        hashes: list[str] = []
        for r in b_rows:
            gh = str(r["group_hash"])
            if gh in seen:
                raise RuntimeError(f"Pairwise disjointness failed in {b_name} on {gh}")
            seen.add(gh)
            hashes.append(gh)
        computed_digests[f"{b_name}_sha256"] = hashlib.sha256(
            "|".join(hashes).encode("ascii")
        ).hexdigest()

    if (
        expected_bank_digests is not None
        and dict(expected_bank_digests) != computed_digests
    ):
        raise RuntimeError(
            f"Pre-forward bank SHA-256 guard mismatch: {computed_digests} != {dict(expected_bank_digests)}"
        )

    if num_classes == 101:
        for b_name, b_rows, exp_per_g, exp_ext in (
            ("D_qual", rows_qual, 15, 42),
            ("D_eval", rows_eval, 30, 84),
        ):
            g_cnt = [0] * 10
            ext_classes: set[int] = set()
            ext_total = 0
            for r in b_rows:
                y = int(r["label"])
                if y < 60:
                    g_cnt[y // 6] += 1
                else:
                    ext_total += 1
                    ext_classes.add(y)
            if g_cnt != [exp_per_g] * 10 or ext_total != exp_ext or len(ext_classes) != 41:
                raise RuntimeError(
                    f"101-class stratification violated on {b_name}: "
                    f"groups={g_cnt}, ext_total={ext_total}, distinct_ext={len(ext_classes)}"
                )

    return {
        "all_6_banks_pairwise_disjoint": True,
        "bank_digests": computed_digests,
        "d_prot_fit_contains_zero_d_eval_rows": True,
        "p_probe_labels_physically_stripped": True,
        "sealed_test_looks": 0,
    }


def compute_fitted_multiscale_b10_packet_sha256(phase_a: Mapping[str, Any]) -> str:
    """Compute canonical `64`-hex SHA-256 over all Phase-A constructed checkpoints, charts, & `d_sub` editors."""
    hasher = hashlib.sha256()
    for ck in phase_a["constructed_ckpts"]:
        cid = str(ck["combo_id"])
        for t_key in ("dw", "db"):
            t64 = ck[t_key].detach().to(device="cpu", dtype=torch.float64).contiguous()
            hasher.update(f"ckpt:{cid}:{t_key}:{tuple(t64.shape)}:".encode("ascii"))
            hasher.update(t64.numpy().tobytes())
    vh = phase_a["vh_theta"].detach().to(device="cpu", dtype=torch.float64).contiguous()
    hasher.update(f"vh_theta:{tuple(vh.shape)}:".encode("ascii"))
    hasher.update(vh.numpy().tobytes())
    for p_cnt in sorted(phase_a["w_sig_to_coeff_by_pcnt"].keys()):
        w_dec = (
            phase_a["w_sig_to_coeff_by_pcnt"][p_cnt]
            .detach()
            .to(device="cpu", dtype=torch.float64)
            .contiguous()
        )
        hasher.update(f"w_sig:{p_cnt}:{tuple(w_dec.shape)}:".encode("ascii"))
        hasher.update(w_dec.numpy().tobytes())
    for dsub_key in sorted(phase_a["fitted_dsub_updates"].keys()):
        for cid, dw_sub in phase_a["fitted_dsub_updates"][dsub_key]:
            t64 = dw_sub.detach().to(device="cpu", dtype=torch.float64).contiguous()
            hasher.update(f"dsub:{dsub_key}:{cid}:{tuple(t64.shape)}:".encode("ascii"))
            hasher.update(t64.numpy().tobytes())
    return hasher.hexdigest()


def _summarize_routing_denominators(
    p0_bank: torch.Tensor,
    y_true_bank: torch.Tensor,
    num_classes: int,
) -> dict[str, Any]:
    """Summarize per-group (`0..9`) changed (`t != y0`) & collision (`t == y0`) counts and external protected counts."""
    p0_list = p0_bank.tolist()
    y_list = [int(v) for v in y_true_bank.tolist()]
    by_group: list[dict[str, Any]] = []
    for g in range(10):
        g_indices = [i for i, y in enumerate(y_list) if 0 <= y < 60 and (y // 6) == g]
        pos_changed = 0
        pos_coll = 0
        neg_changed = 0
        neg_coll = 0
        for idx in g_indices:
            r_pos = compute_ytrue_routed_convex_target_distribution(
                p0_list[idx], y_list[idx], {g: 1}, alpha=TARGET_MIX_ALPHA
            )
            r_neg = compute_ytrue_routed_convex_target_distribution(
                p0_list[idx], y_list[idx], {g: -1}, alpha=TARGET_MIX_ALPHA
            )
            pos_changed += int(bool(r_pos["is_changed_case"]))
            pos_coll += int(bool(r_pos["is_collision"]))
            neg_changed += int(bool(r_neg["is_changed_case"]))
            neg_coll += int(bool(r_neg["is_collision"]))
        by_group.append(
            {
                "group_id": g,
                "sign_neg_changed_count": neg_changed,
                "sign_neg_collision_count": neg_coll,
                "sign_pos_changed_count": pos_changed,
                "sign_pos_collision_count": pos_coll,
                "stratum_total": len(g_indices),
            }
        )
    ext_indices = [i for i, y in enumerate(y_list) if y >= 60]
    ext_distinct = len({y_list[i] for i in ext_indices})
    return {
        "all_10_groups_have_changed_support_both_signs": all(
            row["sign_pos_changed_count"] > 0 and row["sign_neg_changed_count"] > 0
            for row in by_group
        ),
        "bank_total": len(y_list),
        "external_protected_classes_possible": max(0, num_classes - 60),
        "external_protected_distinct_classes_present": ext_distinct,
        "external_protected_total": len(ext_indices),
        "per_group_10_strata": by_group,
    }


def _construct_single_checkpoint_head_update(
    *,
    h_sub: torch.Tensor,
    z0_sub: torch.Tensor,
    p0_sub: torch.Tensor,
    p_star_sub: torch.Tensor,
    in_slice_rows: Sequence[bool],
    is_changed_rows: Sequence[bool],
    tgt_rows: Sequence[int],
    active_map: Mapping[int, int],
    w0_est: torch.Tensor,
    b0_est: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit `(dw, db)` strictly on `D_construct[sub_idx]` (`82%/18%` inner split; `0` `D_qual` / `D_eval_dev` access!)."""
    sub_n = int(h_sub.shape[0])
    n_in_fit = max(16, round(0.82 * sub_n))
    h_fit, h_val = h_sub[:n_in_fit], h_sub[n_in_fit:]
    z0_fit, z0_val = z0_sub[:n_in_fit], z0_sub[n_in_fit:]
    p0_val = p0_sub[n_in_fit:]
    p_star_fit = p_star_sub[:n_in_fit]

    in_fit_mask = torch.tensor(in_slice_rows[:n_in_fit], dtype=torch.bool)
    chg_val = torch.tensor(is_changed_rows[n_in_fit:], dtype=torch.bool)
    off_val = ~torch.tensor(in_slice_rows[n_in_fit:], dtype=torch.bool)
    tgt_val = torch.tensor(tgt_rows[n_in_fit:], dtype=torch.long)

    k_classes, d_act = int(w0_est.shape[0]), int(w0_est.shape[1])

    # Analytical logit-transport warm-start from `D_construct`-estimated `(w0_est, b0_est)`
    dw_perm = torch.zeros((k_classes, d_act), dtype=torch.float64)
    db_perm = torch.zeros((k_classes,), dtype=torch.float64)
    for g_id, s_val in active_map.items():
        for offset in range(6):
            src_cls = 6 * g_id + offset
            dst_cls = permute_food101_class_within_group(src_cls, g_id, s_val)
            dw_perm[dst_cls] = w0_est[src_cls] - w0_est[dst_cls]
            db_perm[dst_cls] = b0_est[src_cls] - b0_est[dst_cls]

    def _inner_val_score(dw_cand: torch.Tensor, db_cand: torch.Tensor) -> float:
        if int(h_val.shape[0]) == 0:
            return 0.0
        p_iv = torch.exp(
            F.log_softmax(z0_val + h_val @ dw_cand.transpose(0, 1) + db_cand, dim=-1)
        )
        pred_iv = torch.argmax(p_iv, dim=-1)
        ag_iv = (
            float((pred_iv[chg_val] == tgt_val[chg_val]).to(torch.float64).mean().item())
            if int(chg_val.sum().item()) > 0
            else 1.0
        )
        off_iv = (
            full_total_variation(p0_val[off_val], p_iv[off_val])
            if int(off_val.sum().item()) > 0
            else 0.0
        )
        return ag_iv - 5.0 * max(0.0, off_iv - 0.030)

    # Candidate family 1: dual-Gram log-ratio ridge candidates (matches `real_hf_pilot.py`)
    lp0_sub = F.log_softmax(z0_sub, dim=-1)
    dy_sub = torch.log(p_star_sub.clamp_min(1e-12)) - lp0_sub
    best_score = -1e9
    best_dw = dw_perm * 0.85
    best_db = db_perm * 0.85

    for lam_cand, on_w_cand, off_w_cand in (
        (0.06, 4.0, 1.0),
        (0.15, 2.5, 1.0),
        (0.20, 1.0, 4.0),
        (0.50, 1.0, 8.0),
    ):
        w_in = torch.tensor(
            [on_w_cand if fl else off_w_cand for fl in in_slice_rows[:n_in_fit]],
            dtype=torch.float64,
        )
        sol_in = solve_dual_gram_ridge_head(
            h_fit,
            dy_sub[:n_in_fit],
            base_feature_ridge=lam_cand,
            bias_ridge=lam_cand * 3.0,
            sample_weights=w_in,
        )
        sc = _inner_val_score(sol_in.delta_weight, sol_in.delta_bias)
        if sc > best_score:
            best_score = sc
            w_full = torch.tensor(
                [on_w_cand if fl else off_w_cand for fl in in_slice_rows],
                dtype=torch.float64,
            )
            sol_full = solve_dual_gram_ridge_head(
                h_sub,
                dy_sub,
                base_feature_ridge=lam_cand,
                bias_ridge=lam_cand * 3.0,
                sample_weights=w_full,
            )
            best_dw = sol_full.delta_weight
            best_db = sol_full.delta_bias

    # Candidate family 2: softmax-KL refinement from logit-transport warm-start
    # (essential when `d_act = 40 < K = 101` on Scale 1 so rank-40 head updates don't rank-collapse!)
    gen = torch.Generator().manual_seed(seed)
    dw_opt = nn.Parameter(
        dw_perm * 0.88
        + 1e-3 * torch.randn((k_classes, d_act), generator=gen, dtype=torch.float64)
    )
    db_opt = nn.Parameter(db_perm * 0.88)
    opt = torch.optim.AdamW([dw_opt, db_opt], lr=0.045, weight_decay=2e-3)
    row_weights_fit = torch.where(
        in_fit_mask,
        torch.tensor(2.0, dtype=torch.float64),
        torch.tensor(3.0, dtype=torch.float64),
    )
    for _step in range(28):
        opt.zero_grad()
        log_q = F.log_softmax(z0_fit + h_fit @ dw_opt.transpose(0, 1) + db_opt, dim=-1)
        per_ex_ce = -(p_star_fit * log_q).sum(dim=-1)
        loss = (per_ex_ce * row_weights_fit).mean()
        loss.backward()
        opt.step()

    dw_kl = dw_opt.detach().clone()
    db_kl = db_opt.detach().clone()
    if _inner_val_score(dw_kl, db_kl) >= best_score:
        best_dw = dw_kl
        best_db = db_kl

    return best_dw, best_db


def compute_self_alias_removed_behavioral_knn_purity(
    dz_all: torch.Tensor,
    theta_all: torch.Tensor,
    sigs_all: torch.Tensor,
    ckpts_meta: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = PRINCIPLE7_KNN_K_GRID,
    alias_linf_tol: float = 1e-8,
    seed: int = DETERMINISTIC_SPLIT_SEED,
) -> dict[str, Any]:
    """Compute self- and exact-alias-removed behavioral `k`-NN group/subset purity (`k in {1, 3, 5}`)."""
    n_tot = len(ckpts_meta)
    if n_tot != int(dz_all.shape[0]):
        raise ValueError("Metadata length mismatch in behavioral k-NN purity")

    dz_norm = dz_all / dz_all.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_mat = (dz_norm @ dz_norm.transpose(0, 1)).detach().cpu().numpy()
    theta_np = theta_all.detach().cpu().numpy()
    sigs_np = sigs_all.detach().cpu().numpy()

    group_sets = [{int(g) for g in c["active_groups"]} for c in ckpts_meta]
    active_maps = [
        {int(g): int(s) for g, s in zip(c["active_groups"], c["signs"], strict=True)}
        for c in ckpts_meta
    ]
    b_vals = [int(c["B"]) for c in ckpts_meta]

    def _pair_jaccard(i: int, j: int) -> float:
        u = len(group_sets[i] | group_sets[j])
        return float(len(group_sets[i] & group_sets[j])) / float(max(1, u))

    def _pair_min_norm_overlap(i: int, j: int) -> float:
        denom = min(len(group_sets[i]), len(group_sets[j]))
        return float(len(group_sets[i] & group_sets[j])) / float(max(1, denom))

    def _pair_signed_agreement(i: int, j: int) -> float:
        shared = group_sets[i] & group_sets[j]
        if not shared:
            return 0.0
        signed_dot = sum(active_maps[i][g] * active_maps[j][g] for g in shared)
        denom = math.sqrt(float(len(group_sets[i]) * len(group_sets[j])))
        return max(0.0, float(signed_dot) / max(1e-12, denom))

    alias_pairs_removed = 0
    valid_neighbors_by_query: list[list[int]] = []
    for i in range(n_tot):
        cands: list[tuple[float, int]] = []
        for j in range(n_tot):
            if j == i:
                continue
            w_diff = float(np.max(np.abs(theta_np[i] - theta_np[j])))
            s_diff = float(np.max(np.abs(sigs_np[i] - sigs_np[j])))
            if w_diff <= alias_linf_tol or s_diff <= alias_linf_tol:
                alias_pairs_removed += 1
                continue
            cands.append((float(cos_mat[i, j]), j))
        # Deterministic tie-safe sort: descending cosine, then ascending index
        cands.sort(key=lambda pair: (-round(pair[0], 12), pair[1]))
        valid_neighbors_by_query.append([idx_j for _sim, idx_j in cands])

    rng = np.random.default_rng(seed + 707)
    overall_by_k: dict[str, dict[str, float]] = {}
    by_b_and_k: dict[str, dict[str, dict[str, float]]] = {
        f"B_{b_v:02d}": {} for b_v in sorted(set(b_vals))
    }

    for k in k_values:
        jacc_all: list[float] = []
        ovl_all: list[float] = []
        sgn_all: list[float] = []
        null_jacc_all: list[float] = []
        null_sgn_all: list[float] = []

        jacc_by_b: dict[int, list[float]] = {b_v: [] for b_v in set(b_vals)}
        ovl_by_b: dict[int, list[float]] = {b_v: [] for b_v in set(b_vals)}
        sgn_by_b: dict[int, list[float]] = {b_v: [] for b_v in set(b_vals)}

        for i in range(n_tot):
            nbrs = valid_neighbors_by_query[i][:k]
            if not nbrs:
                continue
            k_eff = len(nbrs)
            j_score = sum(_pair_jaccard(i, j) for j in nbrs) / float(k_eff)
            o_score = sum(_pair_min_norm_overlap(i, j) for j in nbrs) / float(k_eff)
            s_score = sum(_pair_signed_agreement(i, j) for j in nbrs) / float(k_eff)

            pool = valid_neighbors_by_query[i]
            rand_nbrs = rng.choice(pool, size=k_eff, replace=False).tolist()
            nj_score = sum(_pair_jaccard(i, int(j)) for j in rand_nbrs) / float(k_eff)
            ns_score = sum(_pair_signed_agreement(i, int(j)) for j in rand_nbrs) / float(
                k_eff
            )

            jacc_all.append(j_score)
            ovl_all.append(o_score)
            sgn_all.append(s_score)
            null_jacc_all.append(nj_score)
            null_sgn_all.append(ns_score)

            b_i = b_vals[i]
            jacc_by_b[b_i].append(j_score)
            ovl_by_b[b_i].append(o_score)
            sgn_by_b[b_i].append(s_score)

        overall_by_k[f"k_{k}"] = {
            "group_subset_jaccard_purity": round(float(np.mean(jacc_all)), 6),
            "min_size_normalized_overlap_purity": round(float(np.mean(ovl_all)), 6),
            "random_null_jaccard_baseline": round(float(np.mean(null_jacc_all)), 6),
            "random_null_signed_baseline": round(float(np.mean(null_sgn_all)), 6),
            "signed_behavior_cosine_purity": round(float(np.mean(sgn_all)), 6),
        }
        for b_v in sorted(jacc_by_b.keys()):
            by_b_and_k[f"B_{b_v:02d}"][f"k_{k}"] = {
                "group_subset_jaccard_purity": round(float(np.mean(jacc_by_b[b_v])), 6),
                "min_size_normalized_overlap_purity": round(
                    float(np.mean(ovl_by_b[b_v])), 6
                ),
                "signed_behavior_cosine_purity": round(float(np.mean(sgn_by_b[b_v])), 6),
            }

    return {
        "alias_linf_tolerance": alias_linf_tol,
        "by_B": by_b_and_k,
        "exact_alias_ordered_pairs_removed": alias_pairs_removed,
        "overall_by_k": overall_by_k,
        "queries_evaluated": n_tot,
        "self_removed": True,
    }


def fit_multiscale_b10_phase_a(
    *,
    subject_id: str,
    scale_rung: str,
    d_act: int,
    num_classes: int,
    h_con: torch.Tensor,
    z0_con: torch.Tensor,
    y_true_con: torch.Tensor,
    h_prot_fit: torch.Tensor,
    h_prb: torch.Tensor,
    z0_prb: torch.Tensor,
    h_qul: torch.Tensor,
    z0_qul: torch.Tensor,
    y_true_qul: torch.Tensor,
) -> dict[str, Any]:
    """Phase A (Pre-Eval): Construct 50 `B=1..10` functions, gate on `D_qual`, & fit Principle-7 charts (`0` `D_eval_dev` rows!)."""
    prescore_check = verify_prescore_v1_2_1_invariants()
    combos = build_p2_combination_rows()

    h_con64 = h_con.to(torch.float64)
    z0_con64 = z0_con.to(torch.float64)
    p0_con = torch.exp(F.log_softmax(z0_con64, dim=-1))

    h_prot_fit64 = h_prot_fit.to(torch.float64)
    h_prb64 = h_prb.to(torch.float64)
    z0_prb64 = z0_prb.to(torch.float64)
    p0_prb = torch.exp(F.log_softmax(z0_prb64, dim=-1))
    n_probe = int(h_prb64.shape[0])

    h_qul64 = h_qul.to(torch.float64)
    z0_qul64 = z0_qul.to(torch.float64)
    p0_qul = torch.exp(F.log_softmax(z0_qul64, dim=-1))
    y0_qul = torch.argmax(p0_qul, dim=-1)
    n_qual = int(h_qul64.shape[0])
    n_construct = int(h_con64.shape[0])

    d_construct_routing_audit = _summarize_routing_denominators(
        p0_con, y_true_con, num_classes
    )
    d_qual_routing_audit = _summarize_routing_denominators(
        p0_qul, y_true_qul, num_classes
    )

    # Recover base linear logit map `(w0_est, b0_est)` strictly from `(h_con64, z0_con64)`
    w0_sol = solve_dual_gram_ridge_head(
        h_con64, z0_con64, base_feature_ridge=1e-6, bias_ridge=1e-6
    )
    w0_est = w0_sol.delta_weight
    b0_est = w0_sol.delta_bias

    p0_con_list = p0_con.tolist()
    y_con_list = [int(v) for v in y_true_con.tolist()]
    p0_qul_list = p0_qul.tolist()
    y_qul_list = [int(v) for v in y_true_qul.tolist()]

    constructed_ckpts: list[dict[str, Any]] = []
    max_identity_changed_agree = 0.0

    for row in combos:
        b_val = int(row["B"])
        active_map = {
            int(g): int(s)
            for g, s in zip(row["active_groups"], row["signs"], strict=True)
        }
        rng_c = np.random.default_rng(int(row["seed"]))
        sub_n = max(32, round(0.88 * n_construct))
        sub_idx = torch.tensor(
            sorted(rng_c.choice(n_construct, size=sub_n, replace=False).tolist()),
            dtype=torch.long,
        )

        p_star_rows: list[list[float]] = []
        in_slice_rows: list[bool] = []
        is_changed_rows: list[bool] = []
        is_collision_rows: list[bool] = []
        tgt_rows: list[int] = []
        for idx_i in sub_idx.tolist():
            rt = compute_ytrue_routed_convex_target_distribution(
                p0_con_list[idx_i],
                y_con_list[idx_i],
                active_map,
                alpha=TARGET_MIX_ALPHA,
            )
            p_star_rows.append(rt["p_star"])
            in_slice_rows.append(bool(rt["in_active_slice"]))
            is_changed_rows.append(bool(rt["is_changed_case"]))
            is_collision_rows.append(bool(rt["is_collision"]))
            tgt_rows.append(int(rt["target_class"]))

        p_star_t = torch.tensor(p_star_rows, dtype=torch.float64)
        dw_c, db_c = _construct_single_checkpoint_head_update(
            h_sub=h_con64[sub_idx],
            z0_sub=z0_con64[sub_idx],
            p0_sub=p0_con[sub_idx],
            p_star_sub=p_star_t,
            in_slice_rows=in_slice_rows,
            is_changed_rows=is_changed_rows,
            tgt_rows=tgt_rows,
            active_map=active_map,
            w0_est=w0_est,
            b0_est=b0_est,
            seed=int(row["seed"]),
        )

        # Evaluate separate D_qual (192 rows) pre-codec gate + unedited identity `W_0` 0% baseline!
        z_q = z0_qul64 + h_qul64 @ dw_c.transpose(0, 1) + db_c
        p_q = torch.exp(F.log_softmax(z_q, dim=-1))
        pred_q = torch.argmax(p_q, dim=-1)

        in_slice_q: list[bool] = []
        changed_q: list[bool] = []
        collision_q: list[bool] = []
        ext_prot_q: list[bool] = []
        grp_id_q: list[int] = []
        tgt_cls_q: list[int] = []
        for idx_q in range(n_qual):
            rt_q = compute_ytrue_routed_convex_target_distribution(
                p0_qul_list[idx_q],
                y_qul_list[idx_q],
                active_map,
                alpha=TARGET_MIX_ALPHA,
            )
            in_slice_q.append(bool(rt_q["in_active_slice"]))
            changed_q.append(bool(rt_q["is_changed_case"]))
            collision_q.append(bool(rt_q["is_collision"]))
            ext_prot_q.append(bool(rt_q["is_external_protected"]))
            grp_id_q.append(int(rt_q["group_id"]))
            tgt_cls_q.append(int(rt_q["target_class"]))

        in_slice_mask = torch.tensor(in_slice_q, dtype=torch.bool)
        changed_mask = torch.tensor(changed_q, dtype=torch.bool)
        collision_mask = torch.tensor(collision_q, dtype=torch.bool)
        ext_prot_mask = torch.tensor(ext_prot_q, dtype=torch.bool)
        off_mask = ~in_slice_mask
        grp_t = torch.tensor(grp_id_q, dtype=torch.long)
        tgt_cls = torch.tensor(tgt_cls_q, dtype=torch.long)

        # Explicitly measure unedited identity root `W_0` agreement on changed subset `t != argmax(p0)`
        id_chg_agree = (
            float(
                (y0_qul[changed_mask] == tgt_cls[changed_mask])
                .to(torch.float64)
                .mean()
                .item()
            )
            if int(changed_mask.sum().item()) > 0
            else 0.0
        )
        if id_chg_agree != 0.0:
            raise RuntimeError(
                f"Unedited identity W_0 changed-case agreement must be 0.0, got {id_chg_agree}"
            )
        max_identity_changed_agree = max(max_identity_changed_agree, id_chg_agree)

        missing_required_groups: list[int] = []
        per_group_changed_agrees: list[float] = []
        per_group_changed_tvs: list[float] = []
        for g_act in sorted(active_map.keys()):
            g_all_mask = in_slice_mask & (grp_t == g_act)
            g_chg_mask = changed_mask & (grp_t == g_act)
            if int(g_all_mask.sum().item()) == 0 or int(g_chg_mask.sum().item()) == 0:
                missing_required_groups.append(g_act)
            else:
                per_group_changed_agrees.append(
                    float(
                        (pred_q[g_chg_mask] == tgt_cls[g_chg_mask])
                        .to(torch.float64)
                        .mean()
                        .item()
                    )
                )
                per_group_changed_tvs.append(
                    full_total_variation(p0_qul[g_chg_mask], p_q[g_chg_mask])
                )

        changed_agree = (
            float(
                (pred_q[changed_mask] == tgt_cls[changed_mask])
                .to(torch.float64)
                .mean()
                .item()
            )
            if int(changed_mask.sum().item()) > 0
            else 0.0
        )
        all_active_agree = (
            float(
                (pred_q[in_slice_mask] == tgt_cls[in_slice_mask])
                .to(torch.float64)
                .mean()
                .item()
            )
            if int(in_slice_mask.sum().item()) > 0
            else 0.0
        )
        changed_tv_shift = (
            full_total_variation(p0_qul[changed_mask], p_q[changed_mask])
            if int(changed_mask.sum().item()) > 0
            else 0.0
        )
        if int(off_mask.sum().item()) > 0:
            off_top1_ret = float(
                (pred_q[off_mask] == y0_qul[off_mask]).to(torch.float64).mean().item()
            )
            off_tv = full_total_variation(p0_qul[off_mask], p_q[off_mask])
        else:
            off_top1_ret = 1.0
            off_tv = 0.0

        if int(ext_prot_mask.sum().item()) > 0:
            ext_top1_ret = float(
                (pred_q[ext_prot_mask] == y0_qul[ext_prot_mask])
                .to(torch.float64)
                .mean()
                .item()
            )
            ext_tv = full_total_variation(p0_qul[ext_prot_mask], p_q[ext_prot_mask])
        else:
            ext_top1_ret = None
            ext_tv = None

        if missing_required_groups:
            d_qual_status = "UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP"
            d_qual_pass = False
            strict_80_92_pass = False
            min_grp_agree = 0.0
            min_grp_tv = 0.0
        else:
            min_grp_agree = min(per_group_changed_agrees)
            min_grp_tv = min(per_group_changed_tvs)
            d_qual_pass = bool(
                min_grp_agree >= 0.70
                and min_grp_tv >= 0.25
                and off_top1_ret >= 0.90
                and off_tv <= 0.06
            )
            strict_80_92_pass = bool(
                min_grp_agree >= 0.80
                and min_grp_tv >= 0.25
                and off_top1_ret >= 0.92
                and off_tv <= 0.05
            )
            d_qual_status = (
                "QUALIFIED_PASS" if d_qual_pass else "ASSESSED_FAILED_DQUAL"
            )

        constructed_ckpts.append(
            {
                "B": b_val,
                "active_groups": list(row["active_groups"]),
                "active_map": active_map,
                "combo_id": str(row["combo_id"]),
                "d_construct_changed_count": sum(1 for x in is_changed_rows if x),
                "d_construct_collision_count": sum(1 for x in is_collision_rows if x),
                "d_qual": {
                    "all_on_slice_agreement": round(all_active_agree, 6),
                    "all_on_slice_count": int(in_slice_mask.sum().item()),
                    "changed_case_agreement": round(changed_agree, 6),
                    "changed_case_count": int(changed_mask.sum().item()),
                    "changed_case_root_identity_agreement": id_chg_agree,
                    "changed_case_tv_shift_vs_root": round(changed_tv_shift, 6),
                    "collision_count": int(collision_mask.sum().item()),
                    "d_qual_status": d_qual_status,
                    "external_41class_protected_count": int(ext_prot_mask.sum().item()),
                    "external_41class_top1_retention": (
                        round(ext_top1_ret, 6) if ext_top1_ret is not None else None
                    ),
                    "external_41class_tv_vs_root": (
                        round(ext_tv, 6) if ext_tv is not None else None
                    ),
                    "min_per_active_behavior_agreement": round(min_grp_agree, 6),
                    "min_per_active_behavior_tv_shift": round(min_grp_tv, 6),
                    "missing_required_groups": missing_required_groups,
                    "off_slice_and_external_count": int(off_mask.sum().item()),
                    "off_slice_top1_retention": round(off_top1_ret, 6),
                    "off_slice_tv_vs_root": round(off_tv, 6),
                    "passed_d_qual": d_qual_pass,
                    "passed_strict_prereg_80_92_d_qual": strict_80_92_pass,
                    "unassessable": bool(missing_required_groups),
                },
                "db": db_c,
                "dw": dw_c,
                "role": str(row["role"]),
                "seed": int(row["seed"]),
                "signs": list(row["signs"]),
            }
        )

    b1_ckpts = [c for c in constructed_ckpts if c["B"] == 1]
    theta_all = torch.stack(
        [
            torch.cat([c["dw"], c["db"].unsqueeze(1)], dim=1).reshape(-1)
            for c in constructed_ckpts
        ],
        dim=0,
    )
    theta_b1 = torch.stack(
        [
            torch.cat([c["dw"], c["db"].unsqueeze(1)], dim=1).reshape(-1)
            for c in b1_ckpts
        ],
        dim=0,
    )
    _, s_spectrum, vh_theta = torch.linalg.svd(theta_b1, full_matrices=False)

    # Unlabeled student/probe signature extractor on X_probe[:np_eff] ONLY (`0` y_true labels!)
    def _unlabeled_probe_sig(
        dw: torch.Tensor, db: torch.Tensor, n_p: int
    ) -> torch.Tensor:
        np_eff = min(n_p, n_probe)
        z_s = z0_prb64[:np_eff] + h_prb64[:np_eff] @ dw.transpose(0, 1) + db
        p_s = torch.exp(F.log_softmax(z_s, dim=-1))
        return (p_s[:, :60] - p0_prb[:np_eff, :60]).reshape(-1)

    p_budgets_needed = sorted(
        {160} | {min(n_probe, max(32, 32 * b_val)) for b_val in B_COMPLEXITY_GRID}
    )
    w_sig_to_coeff_by_pcnt: dict[int, torch.Tensor] = {}
    for p_cnt in p_budgets_needed:
        s_mat = torch.stack(
            [_unlabeled_probe_sig(c["dw"], c["db"], p_cnt) for c in b1_ckpts], dim=0
        )
        gram_s = s_mat @ s_mat.transpose(0, 1) + 1e-3 * torch.eye(
            len(b1_ckpts), dtype=torch.float64
        )
        w_sig_to_coeff_by_pcnt[p_cnt] = torch.linalg.solve(gram_s, s_mat).transpose(
            0, 1
        )

    sigs_b1_160 = torch.stack(
        [_unlabeled_probe_sig(c["dw"], c["db"], 160) for c in b1_ckpts], dim=0
    )
    sigs_all_160 = torch.stack(
        [_unlabeled_probe_sig(c["dw"], c["db"], 160) for c in constructed_ckpts], dim=0
    )
    _, s_probe_b1, _ = torch.linalg.svd(sigs_b1_160, full_matrices=False)
    _, s_probe_all50, _ = torch.linalg.svd(sigs_all_160, full_matrices=False)

    sig_parent_0 = torch.zeros((1, int(sigs_b1_160.shape[1])), dtype=torch.float64)
    chart_dim = min(16, int(vh_theta.shape[0]))
    chart_p7 = fit_whitened_pca_ridge_chart(
        sigs_b1_160,
        theta_b1 @ vh_theta[:chart_dim, :].transpose(0, 1),
        n_components=chart_dim,
        ridge_alpha=1e-3,
    )
    z_parent = predict_whitened_pca_ridge_chart(chart_p7, sig_parent_0)
    dz_b1 = predict_whitened_pca_ridge_chart(chart_p7, sigs_b1_160) - z_parent
    dz_all50 = predict_whitened_pca_ridge_chart(chart_p7, sigs_all_160) - z_parent
    dz_norm = dz_b1 / dz_b1.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # Principle-7 Readout (2): Parent-centered behavioral principal angles + 95% bootstrap CIs
    distinct_group_angles_deg: list[float] = []
    same_group_opp_sign_angles_deg: list[float] = []
    for i in range(len(b1_ckpts)):
        for j in range(i + 1, len(b1_ckpts)):
            cos_ij = float(
                torch.clamp((dz_norm[i] * dz_norm[j]).sum(), -1.0, 1.0).item()
            )
            ang = math.degrees(math.acos(abs(cos_ij)))
            if b1_ckpts[i]["active_groups"][0] == b1_ckpts[j]["active_groups"][0]:
                same_group_opp_sign_angles_deg.append(ang)
            else:
                distinct_group_angles_deg.append(ang)

    rng_ang = np.random.default_rng(DETERMINISTIC_SPLIT_SEED + 303)

    def _boot_ci95(values: Sequence[float]) -> list[float]:
        arr = np.asarray(values, dtype=np.float64)
        idx = rng_ang.integers(0, len(arr), size=(2000, len(arr)))
        means = arr[idx].mean(axis=1)
        return [
            round(float(np.quantile(means, 0.025)), 4),
            round(float(np.quantile(means, 0.975)), 4),
        ]

    iso_vecs = rng_ang.standard_normal(size=(20, int(dz_norm.shape[1])))
    iso_vecs = iso_vecs / np.linalg.norm(iso_vecs, axis=1, keepdims=True)
    null_angles = [
        math.degrees(math.acos(min(1.0, abs(float(np.dot(iso_vecs[i], iso_vecs[j]))))))
        for i in range(20)
        for j in range(i + 1, 20)
    ]

    principal_angles_summary = {
        "chart_dim": int(dz_norm.shape[1]),
        "distinct_group_ci95_deg": _boot_ci95(distinct_group_angles_deg),
        "distinct_group_mean_deg": round(float(np.mean(distinct_group_angles_deg)), 4),
        "distinct_group_pairs": len(distinct_group_angles_deg),
        "isotropic_null_ci95_deg": _boot_ci95(null_angles),
        "isotropic_null_mean_deg": round(float(np.mean(null_angles)), 4),
        "same_group_opposite_sign_ci95_deg": _boot_ci95(same_group_opp_sign_angles_deg),
        "same_group_opposite_sign_mean_deg": round(
            float(np.mean(same_group_opp_sign_angles_deg)), 4
        ),
        "same_group_opposite_sign_pairs": len(same_group_opp_sign_angles_deg),
    }

    # Principle-7 Readout (3): Self/alias-removed behavioral k-NN purity (k in {1, 3, 5}) across B=1..10
    knn_purity_summary = compute_self_alias_removed_behavioral_knn_purity(
        dz_all50,
        theta_all,
        sigs_all_160,
        constructed_ckpts,
        k_values=PRINCIPLE7_KNN_K_GRID,
    )

    # Fixed-root editing subspace grid `d_sub in {8, 12, 16, 32}` strictly on D_construct + D_prot_fit[:8]
    _, _, vh_act = torch.linalg.svd(h_con64, full_matrices=False)
    h_prot_p8 = h_prot_fit64[:8]
    _, s_prot_8, _ = torch.linalg.svd(h_prot_p8, full_matrices=False)
    r_prot_measured = int((s_prot_8 > 1e-6 * float(s_prot_8[0].item())).sum().item())

    fitted_dsub_updates: dict[str, list[tuple[str, torch.Tensor]]] = {}
    u_sub_by_dsub: dict[int, torch.Tensor] = {}
    n_sub_fit = min(256, n_construct)
    for d_sub in FIXED_ROOT_DSUB_GRID:
        u_sub = vh_act[: min(d_sub, int(vh_act.shape[0])), :].transpose(0, 1)
        u_sub_by_dsub[d_sub] = u_sub
        h_con_sub = h_con64 @ u_sub
        h_prot_sub = h_prot_p8 @ u_sub
        for b_val in B_COMPLEXITY_GRID:
            c_list = [c for c in constructed_ckpts if c["B"] == b_val]
            upd_list: list[tuple[str, torch.Tensor]] = []
            for ck in c_list[:3]:
                dy_target_sub = (h_con64 @ ck["dw"].transpose(0, 1))[:n_sub_fit]
                dw_sub_null, _ = solve_alphaedit_nullspace_update(
                    h_con_sub[:n_sub_fit], dy_target_sub, h_prot_sub, ridge=0.10
                )
                upd_list.append((str(ck["combo_id"]), dw_sub_null))
            fitted_dsub_updates[f"B{b_val:02d}_dsub{d_sub}"] = upd_list

    # Principle-7 Readout (1a): Spectral variance explained across `d_z in {2, 4, 6, 8, 10, 12, 16, 20, 32}`
    def _variance_curve_and_dz95(s_vals: torch.Tensor) -> tuple[dict[str, float], int]:
        sq = (s_vals.to(torch.float64) ** 2).cpu().numpy()
        tot = float(np.sum(sq)) if float(np.sum(sq)) > 0 else 1.0
        curve: dict[str, float] = {}
        dz_95 = PRINCIPLE7_DZ_GRID[-1]
        found = False
        for dz in PRINCIPLE7_DZ_GRID:
            frac = float(np.sum(sq[: min(dz, len(sq))])) / tot
            curve[f"dz_{dz}"] = round(frac, 6)
            if not found and frac >= 0.95 - 1e-12:
                dz_95 = dz
                found = True
        return curve, dz_95

    theta_var_curve, dz95_theta_var = _variance_curve_and_dz95(s_spectrum)
    probe_b1_var_curve, dz95_probe_b1_var = _variance_curve_and_dz95(s_probe_b1)
    probe_all50_var_curve, dz95_probe_all50_var = _variance_curve_and_dz95(
        s_probe_all50
    )

    phase_a_out: dict[str, Any] = {
        "b1_ckpts": b1_ckpts,
        "constructed_ckpts": constructed_ckpts,
        "d_act": d_act,
        "d_construct_routing_audit": d_construct_routing_audit,
        "d_qual_routing_audit": d_qual_routing_audit,
        "fitted_dsub_updates": fitted_dsub_updates,
        "h_prb64": h_prb64,
        "identity_changed_agree": max_identity_changed_agree,
        "n_probe": n_probe,
        "num_classes": num_classes,
        "p0_prb": p0_prb,
        "prescore_invariants_passed": bool(prescore_check["prescore_invariants_passed"]),
        "principle7_behavioral_knn_purity": knn_purity_summary,
        "principle7_parent_centered_principal_angles_deg": principal_angles_summary,
        "principle7_spectral_variance": {
            "dz95_probe_all50_behavioral_variance": dz95_probe_all50_var,
            "dz95_probe_b1_behavioral_variance": dz95_probe_b1_var,
            "dz95_weight_b1_variance": dz95_theta_var,
            "probe_all50_cumulative_variance_by_dz": probe_all50_var_curve,
            "probe_b1_cumulative_variance_by_dz": probe_b1_var_curve,
            "sparse_b1_singular_spectrum": [
                round(float(v), 6) for v in s_spectrum.tolist()
            ],
            "weight_b1_cumulative_variance_by_dz": theta_var_curve,
        },
        "r_prot_measured": r_prot_measured,
        "scale_rung": scale_rung,
        "subject_id": subject_id,
        "theta_b1": theta_b1,
        "u_sub_by_dsub": u_sub_by_dsub,
        "vh_theta": vh_theta,
        "w_sig_to_coeff_by_pcnt": w_sig_to_coeff_by_pcnt,
        "z0_prb64": z0_prb64,
    }
    phase_a_out["fitted_packet_sha256"] = compute_fitted_multiscale_b10_packet_sha256(
        phase_a_out
    )
    return phase_a_out


def _select_minimal_dz_for_tv_tolerance(
    dz_to_tv: Mapping[str, float | None],
    *,
    tv_tol: float = FROZEN_DZ_TV_TOLERANCE,
) -> int | str | None:
    """Return minimal `d_z` meeting `TV <= tv_tol` (or `None` if empty, `'UNRESOLVED_ABOVE_TV_TOL_AT_DZ32'` if > tol)."""
    if all(v is None for v in dz_to_tv.values()):
        return None
    for dz in PRINCIPLE7_DZ_GRID:
        val = dz_to_tv.get(f"dz_{dz}")
        if val is not None and float(val) <= tv_tol:
            return dz
    return "UNRESOLVED_ABOVE_TV_TOL_AT_DZ32"


def _select_minimal_dz_for_95pct_shift_recovery(
    dz_to_recovery: Mapping[str, float | None],
) -> int | str | None:
    """Return minimal `d_z` capturing `>= 95%` of total behavioral shift (`1 - TV(p_true, p_hat)/TV(p_true, p_0) >= 0.95`)."""
    if all(v is None for v in dz_to_recovery.values()):
        return None
    for dz in PRINCIPLE7_DZ_GRID:
        val = dz_to_recovery.get(f"dz_{dz}")
        if val is not None and float(val) >= 0.95 - 1e-12:
            return dz
    return "UNRESOLVED_BELOW_95PCT_RECOVERY_AT_DZ32"


def score_multiscale_b10_phase_b(
    phase_a: Mapping[str, Any],
    *,
    h_evl: torch.Tensor,
    z0_evl: torch.Tensor,
    y_true_evl: torch.Tensor,
    h_conf: torch.Tensor | None = None,
    z0_conf: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Phase B (Eval): Score frozen Phase-A packet on `D_eval_dev` (`384`) + `50/50` patch conflicts & verify SHA-256 invariance."""
    expected_sha = str(phase_a["fitted_packet_sha256"])
    if compute_fitted_multiscale_b10_packet_sha256(phase_a) != expected_sha:
        raise RuntimeError("Phase-A fitted packet mutated prior to Phase-B evaluation!")

    h_evl64 = h_evl.to(torch.float64)
    z0_evl64 = z0_evl.to(torch.float64)
    p0_evl = torch.exp(F.log_softmax(z0_evl64, dim=-1))
    p0_evl_list = p0_evl.tolist()
    y_evl_list = [int(v) for v in y_true_evl.tolist()]

    num_classes = int(phase_a["num_classes"])
    d_act = int(phase_a["d_act"])
    subject_id = str(phase_a["subject_id"])
    scale_rung = str(phase_a["scale_rung"])
    n_probe = int(phase_a["n_probe"])
    h_prb64: torch.Tensor = phase_a["h_prb64"]
    z0_prb64: torch.Tensor = phase_a["z0_prb64"]
    p0_prb: torch.Tensor = phase_a["p0_prb"]

    constructed_ckpts: list[dict[str, Any]] = list(phase_a["constructed_ckpts"])
    b1_ckpts: list[dict[str, Any]] = list(phase_a["b1_ckpts"])
    dense_ckpts = [c for c in constructed_ckpts if c["B"] > 1]
    theta_b1: torch.Tensor = phase_a["theta_b1"]
    vh_theta: torch.Tensor = phase_a["vh_theta"]
    w_sig_map: Mapping[int, torch.Tensor] = phase_a["w_sig_to_coeff_by_pcnt"]
    u_sub_map: Mapping[int, torch.Tensor] = phase_a["u_sub_by_dsub"]
    dsub_upd_map: Mapping[str, list[tuple[str, torch.Tensor]]] = phase_a[
        "fitted_dsub_updates"
    ]

    def _probe_sig_unlabeled(
        dw: torch.Tensor, db: torch.Tensor, n_p: int
    ) -> torch.Tensor:
        np_eff = min(n_p, n_probe)
        z_s = z0_prb64[:np_eff] + h_prb64[:np_eff] @ dw.transpose(0, 1) + db
        p_s = torch.exp(F.log_softmax(z_s, dim=-1))
        return (p_s[:, :60] - p0_prb[:np_eff, :60]).reshape(-1)

    d_eval_routing_audit = _summarize_routing_denominators(
        p0_evl, y_true_evl, num_classes
    )

    by_b_summary: list[dict[str, Any]] = []
    ckpt_by_id = {str(c["combo_id"]): c for c in constructed_ckpts}

    for b_val in B_COMPLEXITY_GRID:
        c_list = [c for c in constructed_ckpts if c["B"] == b_val]
        qual_list = [c for c in c_list if c["d_qual"]["passed_d_qual"]]
        qual_passes = len(qual_list)
        strict_80_92_passes = sum(
            1 for c in c_list if c["d_qual"]["passed_strict_prereg_80_92_d_qual"]
        )
        unassessable_cnt = sum(1 for c in c_list if c["d_qual"]["unassessable"])
        active_subsets = len({tuple(c["active_groups"]) for c in c_list})
        distinct_funcs = len(
            {(tuple(c["active_groups"]), tuple(c["signs"])) for c in c_list}
        )

        dz_tv_160: dict[str, float] = {}
        dz_tv_scaled: dict[str, float] = {}
        dz_rec_160: dict[str, float] = {}
        dz_rec_scaled: dict[str, float] = {}
        qual_dz_tv_160: dict[str, float | None] = {}
        qual_dz_tv_scaled: dict[str, float | None] = {}
        qual_dz_rec_160: dict[str, float | None] = {}
        qual_dz_rec_scaled: dict[str, float | None] = {}
        thm74_floor_by_dz: dict[str, int] = {}

        qual_changed_tv_dz16_scaled: float | None = None
        qual_collision_tv_dz16_scaled: float | None = None
        qual_ext_prot_tv_dz16_scaled: float | None = None

        p_scaled = min(n_probe, max(32, 32 * b_val))
        for dz in PRINCIPLE7_DZ_GRID:
            thm74_floor_by_dz[f"dz_{dz}"] = max(0, b_val - dz)
            r_eff = min(dz, int(vh_theta.shape[0]))
            v_r = vh_theta[:r_eff, :]

            tvs_160: list[float] = []
            tvs_scl: list[float] = []
            recs_160: list[float] = []
            recs_scl: list[float] = []
            q_tvs_160: list[float] = []
            q_tvs_scl: list[float] = []
            q_recs_160: list[float] = []
            q_recs_scl: list[float] = []
            q_chg_tvs: list[float] = []
            q_col_tvs: list[float] = []
            q_ext_tvs: list[float] = []

            for ck in c_list:
                z_true = z0_evl64 + h_evl64 @ ck["dw"].transpose(0, 1) + ck["db"]
                p_true = torch.exp(F.log_softmax(z_true, dim=-1))
                shift_from_root = max(1e-6, full_total_variation(p0_evl, p_true))
                is_qual = bool(ck["d_qual"]["passed_d_qual"])

                chg_m_list: list[bool] = []
                col_m_list: list[bool] = []
                ext_m_list: list[bool] = []
                if dz == 16 and is_qual:
                    for idx_e in range(len(y_evl_list)):
                        rt_e = compute_ytrue_routed_convex_target_distribution(
                            p0_evl_list[idx_e],
                            y_evl_list[idx_e],
                            ck["active_map"],
                            alpha=TARGET_MIX_ALPHA,
                        )
                        chg_m_list.append(bool(rt_e["is_changed_case"]))
                        col_m_list.append(bool(rt_e["is_collision"]))
                        ext_m_list.append(bool(rt_e["is_external_protected"]))

                for p_cnt, dst_all, dst_rec, dst_qual, dst_qrec in (
                    (160, tvs_160, recs_160, q_tvs_160, q_recs_160),
                    (p_scaled, tvs_scl, recs_scl, q_tvs_scl, q_recs_scl),
                ):
                    sig_q = _probe_sig_unlabeled(
                        ck["dw"], ck["db"], p_cnt
                    ).unsqueeze(0)
                    coeff_hat = sig_q @ w_sig_map[p_cnt]
                    theta_full_hat = coeff_hat @ theta_b1
                    theta_dz_hat = (theta_full_hat @ v_r.transpose(0, 1)) @ v_r
                    mat_hat = theta_dz_hat.reshape(num_classes, d_act + 1)
                    dw_hat, db_hat = mat_hat[:, :d_act], mat_hat[:, d_act]
                    z_hat = z0_evl64 + h_evl64 @ dw_hat.transpose(0, 1) + db_hat
                    p_hat = torch.exp(F.log_softmax(z_hat, dim=-1))
                    tv_val = full_total_variation(p_true, p_hat)
                    rec_val = 1.0 - (tv_val / shift_from_root)
                    dst_all.append(tv_val)
                    dst_rec.append(rec_val)
                    if is_qual:
                        dst_qual.append(tv_val)
                        dst_qrec.append(rec_val)
                        if dz == 16 and p_cnt == p_scaled:
                            chg_m = torch.tensor(chg_m_list, dtype=torch.bool)
                            col_m = torch.tensor(col_m_list, dtype=torch.bool)
                            ext_m = torch.tensor(ext_m_list, dtype=torch.bool)
                            if int(chg_m.sum().item()) > 0:
                                q_chg_tvs.append(
                                    full_total_variation(p_true[chg_m], p_hat[chg_m])
                                )
                            if int(col_m.sum().item()) > 0:
                                q_col_tvs.append(
                                    full_total_variation(p_true[col_m], p_hat[col_m])
                                )
                            if int(ext_m.sum().item()) > 0:
                                q_ext_tvs.append(
                                    full_total_variation(p_true[ext_m], p_hat[ext_m])
                                )

            dz_tv_160[f"dz_{dz}"] = round(float(np.mean(tvs_160)), 6)
            dz_tv_scaled[f"dz_{dz}"] = round(float(np.mean(tvs_scl)), 6)
            dz_rec_160[f"dz_{dz}"] = round(float(np.mean(recs_160)), 6)
            dz_rec_scaled[f"dz_{dz}"] = round(float(np.mean(recs_scl)), 6)

            qual_dz_tv_160[f"dz_{dz}"] = (
                round(float(np.mean(q_tvs_160)), 6) if q_tvs_160 else None
            )
            qual_dz_tv_scaled[f"dz_{dz}"] = (
                round(float(np.mean(q_tvs_scl)), 6) if q_tvs_scl else None
            )
            qual_dz_rec_160[f"dz_{dz}"] = (
                round(float(np.mean(q_recs_160)), 6) if q_recs_160 else None
            )
            qual_dz_rec_scaled[f"dz_{dz}"] = (
                round(float(np.mean(q_recs_scl)), 6) if q_recs_scl else None
            )
            if dz == 16:
                qual_changed_tv_dz16_scaled = (
                    round(float(np.mean(q_chg_tvs)), 6) if q_chg_tvs else None
                )
                qual_collision_tv_dz16_scaled = (
                    round(float(np.mean(q_col_tvs)), 6) if q_col_tvs else None
                )
                qual_ext_prot_tv_dz16_scaled = (
                    round(float(np.mean(q_ext_tvs)), 6) if q_ext_tvs else None
                )

        dsub_tv: dict[str, float] = {}
        for d_sub in FIXED_ROOT_DSUB_GRID:
            h_evl_sub = h_evl64 @ u_sub_map[d_sub]
            sub_tvs: list[float] = []
            for cid, dw_sub_null in dsub_upd_map[f"B{b_val:02d}_dsub{d_sub}"]:
                ck_ref = ckpt_by_id[cid]
                z_true = z0_evl64 + h_evl64 @ ck_ref["dw"].transpose(0, 1) + ck_ref["db"]
                p_true = torch.exp(F.log_softmax(z_true, dim=-1))
                z_sub_hat = (
                    z0_evl64 + h_evl_sub @ dw_sub_null.transpose(0, 1) + ck_ref["db"]
                )
                p_sub_hat = torch.exp(F.log_softmax(z_sub_hat, dim=-1))
                sub_tvs.append(full_total_variation(p_true, p_sub_hat))
            dsub_tv[f"dsub_{d_sub}"] = round(float(np.mean(sub_tvs)), 6)

        by_b_summary.append(
            {
                "B": b_val,
                "b10_single_subset_flag": b_val == 10,
                "d_qual_fail_count": len(c_list) - qual_passes - unassessable_cnt,
                "d_qual_pass_count": qual_passes,
                "d_qual_scheduled_count": len(c_list),
                "d_qual_strict_80_92_pass_count": strict_80_92_passes,
                "d_qual_unassessable_count": unassessable_cnt,
                "distinct_active_subsets": active_subsets,
                "distinct_target_functions": distinct_funcs,
                "dz95_all_scheduled_shift_recovery_crowded_P160": (
                    _select_minimal_dz_for_95pct_shift_recovery(dz_rec_160)
                ),
                "dz95_all_scheduled_shift_recovery_scaled_P32xB": (
                    _select_minimal_dz_for_95pct_shift_recovery(dz_rec_scaled)
                ),
                "dz95_all_scheduled_tv_tol_0p05_crowded_P160": (
                    _select_minimal_dz_for_tv_tolerance(dz_tv_160)
                ),
                "dz95_all_scheduled_tv_tol_0p05_scaled_P32xB": (
                    _select_minimal_dz_for_tv_tolerance(dz_tv_scaled)
                ),
                "dz95_qualified_only_shift_recovery_crowded_P160": (
                    _select_minimal_dz_for_95pct_shift_recovery(qual_dz_rec_160)
                ),
                "dz95_qualified_only_shift_recovery_scaled_P32xB": (
                    _select_minimal_dz_for_95pct_shift_recovery(qual_dz_rec_scaled)
                ),
                "dz95_qualified_only_tv_tol_0p05_crowded_P160": (
                    _select_minimal_dz_for_tv_tolerance(qual_dz_tv_160)
                ),
                "dz95_qualified_only_tv_tol_0p05_scaled_P32xB": (
                    _select_minimal_dz_for_tv_tolerance(qual_dz_tv_scaled)
                ),
                "dz_curve_crowded_P160_shift_recovery": dz_rec_160,
                "dz_curve_crowded_P160_tv": dz_tv_160,
                "dz_curve_scaled_P32xB_shift_recovery": dz_rec_scaled,
                "dz_curve_scaled_P32xB_tv": dz_tv_scaled,
                "fixed_root_dsub_8_tv": dsub_tv["dsub_8"],
                "fixed_root_dsub_12_tv": dsub_tv["dsub_12"],
                "fixed_root_dsub_16_tv": dsub_tv["dsub_16"],
                "fixed_root_dsub_32_tv": dsub_tv["dsub_32"],
                "independent_seed_runs": len(c_list),
                "measured_protected_rank_r_prot": int(phase_a["r_prot_measured"]),
                "probe_budget_scaled_P": p_scaled,
                "qualified_only_changed_subset_dz16_scaled_tv": (
                    qual_changed_tv_dz16_scaled
                ),
                "qualified_only_collision_subset_dz16_scaled_tv": (
                    qual_collision_tv_dz16_scaled
                ),
                "qualified_only_dz_curve_crowded_P160_tv": qual_dz_tv_160,
                "qualified_only_dz_curve_scaled_P32xB_tv": qual_dz_tv_scaled,
                "qualified_only_external_41class_dz16_scaled_tv": (
                    qual_ext_prot_tv_dz16_scaled
                ),
                "qualified_realized_B_count": qual_passes,
                "root_d_act": d_act,
                "scale_rung": scale_rung,
                "subject_id": subject_id,
                "theorem_74_orthonormal_b_minus_r_by_dz": thm74_floor_by_dz,
            }
        )

    # Principle-7 Readout (4): 50/50 patch-conflict non-additivity residual TV vs zero-shot MUAT compiled composition
    conflict_by_b: dict[str, dict[str, float]] = {}
    all_nonadd_tvs: list[float] = []
    all_comp_tvs: list[float] = []
    if len(dense_ckpts) > 0 and h_conf is not None and z0_conf is not None:
        h_conf64 = h_conf.to(torch.float64)
        z0_conf64 = z0_conf.to(torch.float64)
        b1_lookup = {(c["active_groups"][0], c["signs"][0]): c for c in b1_ckpts}

        for b_val in (2, 4, 6, 8, 10):
            b_cands = [c for c in dense_ckpts if c["B"] == b_val][:3]
            if not b_cands:
                continue
            b_nonadd: list[float] = []
            b_comp: list[float] = []
            p_scl_b = min(n_probe, max(32, 32 * b_val))
            for ck in b_cands:
                z_real = z0_conf64 + h_conf64 @ ck["dw"].transpose(0, 1) + ck["db"]
                p_real = torch.exp(F.log_softmax(z_real, dim=-1))

                z_add = z0_conf64.clone()
                for g_i, s_i in ck["active_map"].items():
                    c_single = b1_lookup[(g_i, s_i)]
                    z_add = z_add + (
                        h_conf64 @ c_single["dw"].transpose(0, 1) + c_single["db"]
                    )
                p_add = torch.exp(F.log_softmax(z_add, dim=-1))
                tv_na = full_total_variation(p_real, p_add)
                b_nonadd.append(tv_na)
                all_nonadd_tvs.append(tv_na)

                sig_q = _probe_sig_unlabeled(ck["dw"], ck["db"], p_scl_b).unsqueeze(0)
                mat_hat = ((sig_q @ w_sig_map[p_scl_b]) @ theta_b1).reshape(
                    num_classes, d_act + 1
                )
                z_comp = (
                    z0_conf64
                    + h_conf64 @ mat_hat[:, :d_act].transpose(0, 1)
                    + mat_hat[:, d_act]
                )
                tv_cp = full_total_variation(
                    p_real, torch.exp(F.log_softmax(z_comp, dim=-1))
                )
                b_comp.append(tv_cp)
                all_comp_tvs.append(tv_cp)

            mean_na = float(np.mean(b_nonadd))
            mean_cp = float(np.mean(b_comp))
            conflict_by_b[f"B_{b_val:02d}"] = {
                "compiled_zero_shot_tv": round(mean_cp, 6),
                "logit_sum_nonadditivity_residual_tv": round(mean_na, 6),
                "muat_advantage_over_additive_tv": round(mean_na - mean_cp, 6),
            }

    conflict_nonadditivity_tv = (
        round(float(np.mean(all_nonadd_tvs)), 6) if all_nonadd_tvs else 0.0
    )
    conflict_compiled_tv = (
        round(float(np.mean(all_comp_tvs)), 6) if all_comp_tvs else 0.0
    )

    post_sha = compute_fitted_multiscale_b10_packet_sha256(phase_a)
    if post_sha != expected_sha:
        raise RuntimeError(
            f"Phase-B evaluation mutated Phase-A fitted packet: {post_sha} != {expected_sha}"
        )

    return {
        "by_B_rows": by_b_summary,
        "d_eval_routing_audit": d_eval_routing_audit,
        "fitted_packet_sha256": expected_sha,
        "patch_conflict_50_50": {
            "by_B": conflict_by_b,
            "compiled_zero_shot_tv_vs_realized_dense": conflict_compiled_tv,
            "logit_sum_nonadditivity_residual_tv_vs_realized_dense": (
                conflict_nonadditivity_tv
            ),
            "muat_advantage_over_additive_tv": round(
                conflict_nonadditivity_tv - conflict_compiled_tv, 6
            ),
        },
        "post_eval_fitted_packet_sha256_invariant": True,
        "principle7_behavioral_knn_purity": phase_a["principle7_behavioral_knn_purity"],
        "principle7_parent_centered_principal_angles_deg": phase_a[
            "principle7_parent_centered_principal_angles_deg"
        ],
        "principle7_spectral_variance": phase_a["principle7_spectral_variance"],
    }


def load_lane_b_subject_specs_from_sidecar(
    sidecar_path: Path,
) -> tuple[list[MultiscaleSubjectSpec], list[dict[str, Any]]]:
    """Load the 9-subject 3-scale Lane-B ladder (`1` Scale-1 + `3` Scale-2 + `5` Scale-3) & full `5M-10M` eligibility audit."""
    raw = sidecar_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != PINNED_SIDECAR_V1_1_SHA256:
        raise ValueError(
            f"Sidecar SHA-256 mismatch: {sha} != {PINNED_SIDECAR_V1_1_SHA256}"
        )
    doc = json.loads(raw.decode("utf-8"))
    by_child: dict[str, dict[str, Any]] = {
        str(rec["child_repo_id"]): rec for rec in doc["candidate_links_116_classified"]
    }
    peft_by_repo: dict[str, dict[str, Any]] = {
        str(rec["adapter_repo_id"]): rec
        for rec in doc.get("peft_deep_merge_and_nonzero_ba_audits", [])
    }

    scale1_spec = MultiscaleSubjectSpec(
        subject_id="scale1_tf_34k_101way",
        scale_rung="Scale_1_LE_34K_Controlled_Anchor",
        size_bucket="LE_34K_Controlled",
        modality="sequence_tokens",
        family_id="T_controlled_preln_transformer_2L_4H",
        author_namespace="muat_controlled_anchor",
        parent_repo_id="controlled://Scale1ControlledTransformer101/W0_trained_base",
        parent_revision="deterministic_seed_20261211",
        root_repo_id="controlled://Scale1ControlledTransformer101/W0_trained_base",
        root_revision="deterministic_seed_20261211",
        finetune_kind="controlled_base_anchor",
        dataset_key="synthetic_101class_relational_seq16",
        num_classes=SCALE1_NUM_CLASSES,
        expected_unique_params=SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS,
        expected_d_act=SCALE1_D_MODEL,
        comparison_axis_tags=(
            "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
            "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
        ),
        width_scope_tag="ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST",
        statistical_independence_role="controlled_synthetic_anchor",
    )

    # Tuple layout:
    # (scale_rung, child_repo_id, dataset_key, num_classes, expected_d_act, comparison_tags, stat_role)
    desired_hf: list[
        tuple[str, str, str, int, int, tuple[str, ...], str]
    ] = [
        # Scale 2: 1M-5M Real-HF Alignment Cohort (3 roots)
        (
            "Scale_2_1M_to_5M_Real_HF",
            "Saeid/mobilevit-x-small-finetuned-lora-food101",
            "ethz/food101",
            101,
            384,
            (
                "WITHIN_TASK_CROSS_SCALE_FOOD101_1M_5M_VS_5M_10M",
                "WITHIN_FAMILY_CROSS_SCALE_V_HYBRID_CONV_VIT_MOBILEVIT_XS_VS_SMALL",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "independent_author_saeid",
        ),
        (
            "Scale_2_1M_to_5M_Real_HF",
            "rajkr/mobilenet-v2-food101",
            "ethz/food101",
            101,
            1280,
            (
                "WITHIN_TASK_CROSS_SCALE_FOOD101_1M_5M_VS_5M_10M",
                "WITHIN_FAMILY_MATCHED_DACT1280_V_MBCONV_MOBILENETV2_VS_EFFICIENTNET_B1",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "independent_author_rajkr",
        ),
        (
            "Scale_2_1M_to_5M_Real_HF",
            "gokuls/bert_uncased_L-4_H-128_A-2_massive",
            "massive_en_60way",
            60,
            128,
            (
                "WITHIN_TASK_CROSS_SCALE_MASSIVE_1M_5M_VS_5M_10M",
                "SAME_AUTHOR_GOKULS_FIXED_H128_DEPTH_SERIES_L4_L6_L8",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "same_author_descriptive_series_gokuls",
        ),
        # Scale 3: 5M-10M Real-HF Extension Cohort (5 non-sealed roots: 2 Vision Food-101 + 3 Text MASSIVE)
        (
            "Scale_3_5M_to_10M_Real_HF",
            "Tr13/my_awesome_food_model",
            "ethz/food101",
            101,
            640,
            (
                "WITHIN_TASK_CROSS_SCALE_FOOD101_1M_5M_VS_5M_10M",
                "WITHIN_FAMILY_CROSS_SCALE_V_HYBRID_CONV_VIT_MOBILEVIT_XS_VS_SMALL",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "independent_author_tr13",
        ),
        (
            "Scale_3_5M_to_10M_Real_HF",
            "gabrielganan/efficientnet_b1-food101",
            "ethz/food101",
            101,
            1280,
            (
                "WITHIN_TASK_CROSS_SCALE_FOOD101_1M_5M_VS_5M_10M",
                "WITHIN_FAMILY_MATCHED_DACT1280_V_MBCONV_MOBILENETV2_VS_EFFICIENTNET_B1",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "independent_author_gabrielganan",
        ),
        (
            "Scale_3_5M_to_10M_Real_HF",
            "gokuls/bert_uncased_L-6_H-128_A-2_massive",
            "massive_en_60way",
            60,
            128,
            (
                "WITHIN_TASK_CROSS_SCALE_MASSIVE_1M_5M_VS_5M_10M",
                "SAME_AUTHOR_GOKULS_FIXED_H128_DEPTH_SERIES_L4_L6_L8",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "same_author_descriptive_series_gokuls",
        ),
        (
            "Scale_3_5M_to_10M_Real_HF",
            "gokuls/bert_uncased_L-8_H-128_A-2_massive",
            "massive_en_60way",
            60,
            128,
            (
                "WITHIN_TASK_CROSS_SCALE_MASSIVE_1M_5M_VS_5M_10M",
                "SAME_AUTHOR_GOKULS_FIXED_H128_DEPTH_SERIES_L4_L6_L8",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "same_author_descriptive_series_gokuls",
        ),
        (
            "Scale_3_5M_to_10M_Real_HF",
            "gokuls/bert_uncased_L-2_H-256_A-4_massive",
            "massive_en_60way",
            60,
            256,
            (
                "WITHIN_TASK_CROSS_SCALE_MASSIVE_1M_5M_VS_5M_10M",
                "SAME_AUTHOR_GOKULS_JOINT_DEPTH_WIDTH_CONTRAST_L2_H256",
                "CROSS_DOMAIN_CONTRAST_CONTROLLED_34K_VS_REAL_HF_1M_10M",
                "UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP",
            ),
            "same_author_descriptive_series_gokuls",
        ),
    ]

    specs: list[MultiscaleSubjectSpec] = [scale1_spec]
    selected_5m_10m_ids: set[str] = set()
    for rung, cid, ds_key, k_cls, exp_d, cmp_tags, stat_role in desired_hf:
        assert_repo_allowed_in_stage2(cid)
        if cid in QUARANTINED_STAGE2_CHILD_REPOS:
            raise RuntimeError(f"Quarantined child repo forbidden in Lane B: {cid}")
        rec = by_child[cid]
        pid = str(rec["parent_repo_id"])
        assert_repo_allowed_in_stage2(pid)
        if pid in QUARANTINED_STAGE2_PARENT_REPOS:
            raise RuntimeError(f"Quarantined parent repo forbidden in Lane B: {pid}")

        if str(rec["finetune_kind"]) == "peft_lora_adapter":
            exp_params = int(peft_by_repo[cid]["post_merge_unique_params"])
        else:
            exp_params = int(rec["child_unique_params"])

        bucket = str(rec["actual_child_size_bucket"])
        if rung == "Scale_2_1M_to_5M_Real_HF":
            if not (
                SCALE2_MIN_EXCLUSIVE_PARAMS < exp_params <= SCALE2_MAX_INCLUSIVE_PARAMS
            ):
                raise RuntimeError(f"Scale-2 size bounds violated on {cid}: {exp_params}")
        elif rung == "Scale_3_5M_to_10M_Real_HF":
            if not (
                SCALE3_MIN_EXCLUSIVE_PARAMS < exp_params <= SCALE3_MAX_INCLUSIVE_PARAMS
            ):
                raise RuntimeError(f"Scale-3 size bounds violated on {cid}: {exp_params}")
            selected_5m_10m_ids.add(cid)

        specs.append(
            MultiscaleSubjectSpec(
                subject_id=cid.replace("/", "__"),
                scale_rung=rung,
                size_bucket=bucket,
                modality=str(rec["modality"]),
                family_id=str(rec["family_id"]),
                author_namespace=str(rec["author_namespace"]),
                parent_repo_id=pid,
                parent_revision=str(rec["parent_revision"]),
                root_repo_id=cid,
                root_revision=str(rec["child_revision"]),
                finetune_kind=str(rec["finetune_kind"]),
                dataset_key=ds_key,
                num_classes=k_cls,
                expected_unique_params=exp_params,
                expected_d_act=exp_d,
                comparison_axis_tags=cmp_tags,
                width_scope_tag="ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST",
                statistical_independence_role=stat_role,
            )
        )

    # Complete accounting of every `5M_to_10M` row in `candidate_links_116_classified`
    audit_5m_10m: list[dict[str, Any]] = []
    for rec in doc["candidate_links_116_classified"]:
        if str(rec["actual_child_size_bucket"]) != "5M_to_10M":
            continue
        cid = str(rec["child_repo_id"])
        pid = str(rec["parent_repo_id"])
        n_lbl = int(rec["num_labels"])
        if cid in selected_5m_10m_ids:
            disp = "PINNED_ACTIVE_SCALE3_B10_ROOT"
        elif (
            cid in FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS
            or pid in FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS
        ):
            disp = "EXCLUDED_SEALED_STAGE4_ESCROW_ZERO_LOOKS"
        elif (
            cid in QUARANTINED_STAGE2_CHILD_REPOS
            or pid in QUARANTINED_STAGE2_PARENT_REPOS
        ):
            disp = "EXCLUDED_OPTION1_QUARANTINED_PARENT_STRICT_LOAD_FAILED"
        elif n_lbl < 60:
            disp = f"EXCLUDED_INSUFFICIENT_LABEL_CARDINALITY_{n_lbl}_LT_60_FOR_10x6_GROUPS"
        else:
            disp = "EXCLUDED_UNDECLARED_NON_FOOD101_OR_NON_MASSIVE_DATASET"
        audit_5m_10m.append(
            {
                "child_repo_id": cid,
                "child_revision": str(rec["child_revision"]),
                "child_unique_params": int(rec["child_unique_params"]),
                "disposition": disp,
                "family_id": str(rec["family_id"]),
                "modality": str(rec["modality"]),
                "num_labels": n_lbl,
                "parent_repo_id": pid,
            }
        )

    return specs, audit_5m_10m


def verify_real_hf_subject_on_cpu_zero_eval(
    spec: MultiscaleSubjectSpec,
    *,
    food101_label_names: Sequence[str],
    massive_bundle: Mapping[str, Any],
    massive_p2_banks: Mapping[str, Any],
    token: str | None = None,
) -> dict[str, Any]:
    """Verify `strict=True` load, `unique_params_by_data_ptr`, hook parity, & label bijection (`0` `D_eval_dev` / `sealed_test` queries!)."""
    assert_repo_allowed_in_stage2(spec.root_repo_id)
    assert_repo_allowed_in_stage2(spec.parent_repo_id)

    if spec.finetune_kind == "peft_lora_adapter":
        br_shim = BranchSpec(
            branch_id=spec.subject_id,
            role="lane_b_scale2",
            scheduled_dev_index=None,
            modality=spec.modality,
            size_bucket=spec.size_bucket,
            author_namespace=spec.author_namespace,
            parent_repo_id=spec.parent_repo_id,
            parent_revision=spec.parent_revision,
            child_repo_id=spec.root_repo_id,
            child_revision=spec.root_revision,
            expected_child_unique_params=spec.expected_unique_params,
            finetune_kind=spec.finetune_kind,
            dataset_key=spec.dataset_key,
            num_labels=spec.num_classes,
            is_causal_lm=False,
            upstream_split_provenance="ethz/food101::validation",
            exact_retrieval_status="N/A",
        )
        mod, load_meta = load_strict_peft_merged_child(br_shim, token=token)
    else:
        mod, load_meta = load_strict_hf_module(
            spec.root_repo_id,
            spec.root_revision,
            modality=spec.modality,
            is_causal_lm=False,
            is_parent=False,
            token=token,
        )

    u_params = int(load_meta["unique_params_by_data_ptr"])
    if u_params != spec.expected_unique_params:
        raise RuntimeError(
            f"Unique parameter mismatch on {spec.root_repo_id}: "
            f"{u_params} != expected {spec.expected_unique_params}"
        )
    if spec.scale_rung == "Scale_3_5M_to_10M_Real_HF" and not (
        SCALE3_MIN_EXCLUSIVE_PARAMS < u_params <= SCALE3_MAX_INCLUSIVE_PARAMS
    ):
        raise RuntimeError(f"Scale-3 ceiling violated on {spec.root_repo_id}: {u_params}")
    if spec.scale_rung == "Scale_2_1M_to_5M_Real_HF" and not (
        SCALE2_MIN_EXCLUSIVE_PARAMS < u_params <= SCALE2_MAX_INCLUSIVE_PARAMS
    ):
        raise RuntimeError(f"Scale-2 bounds violated on {spec.root_repo_id}: {u_params}")

    mod_id2lbl = dict(load_meta.get("id2label", {}))
    ds_names = (
        list(food101_label_names)
        if spec.dataset_key == "ethz/food101"
        else list(massive_bundle["label_names"])
    )
    label_bijection, head_sem_status = resolve_documented_label_bijection(
        ds_names, mod_id2lbl, spec.num_classes
    )
    if (
        spec.num_classes == 60
        and head_sem_status == "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL"
    ):
        raise RuntimeError(
            f"60-way MASSIVE root {spec.root_repo_id} failed documented id2label bijection!"
        )

    d_construct64_acc: float | None = None
    if spec.modality == "vision":
        raw_sz = getattr(getattr(mod, "config", None), "image_size", 224) or 224
        img_sz = int(raw_sz[0]) if isinstance(raw_sz, (list, tuple)) else int(raw_sz)
        gen = torch.Generator().manual_seed(DETERMINISTIC_SPLIT_SEED + 19)
        sample_batch: Any = torch.randn(
            (2, 3, img_sz, img_sz), generator=gen, dtype=torch.float32
        )
        head_name, _head_mod, _tr_name, _tr_mod, d_act, hook_parity = (
            audit_head_hook_parity_on_2_public_examples(mod, sample_batch)
        )
        preflight_dataset_rows_forwarded = 0
    else:
        probe_2 = [
            {**r, "label": 0} for r in massive_p2_banks["rows_probe_unlabeled"][:2]
        ]
        b2, _, _ = preprocess_text_rows_to_batches(
            probe_2,
            spec.root_repo_id,
            spec.root_revision,
            spec.parent_repo_id,
            spec.parent_revision,
            is_causal_lm=False,
            token=token,
        )
        head_name, head_mod, _tr_name, _tr_mod, d_act, hook_parity = (
            audit_head_hook_parity_on_2_public_examples(mod, b2[0])
        )
        # Verify 60-intent alignment on D_construct[:64] (`0` D_eval_dev or sealed_test forwards!)
        con_64 = list(massive_p2_banks["rows_construct"][:64])
        b_con64, y_raw64, _ = preprocess_text_rows_to_batches(
            con_64,
            spec.root_repo_id,
            spec.root_revision,
            spec.parent_repo_id,
            spec.parent_revision,
            is_causal_lm=False,
            token=token,
        )
        remap_t = torch.tensor(label_bijection, dtype=torch.long)
        y_mapped64 = remap_t[y_raw64]
        _, z_con64 = forward_logits_and_penultimate(
            mod, head_mod, b_con64, is_causal_lm=False, device=torch.device("cpu")
        )
        d_construct64_acc = round(
            float(
                (torch.argmax(z_con64, dim=-1) == y_mapped64)
                .to(torch.float64)
                .mean()
                .item()
            ),
            6,
        )
        if d_construct64_acc < 0.50:
            raise RuntimeError(
                f"MASSIVE 60-intent alignment failed on {spec.root_repo_id}: "
                f"D_construct[:64] acc={d_construct64_acc} < 0.50"
            )
        preflight_dataset_rows_forwarded = 66  # 2 P_probe + 64 D_construct (0 D_eval_dev!)

    if d_act != spec.expected_d_act:
        raise RuntimeError(
            f"d_act mismatch on {spec.root_repo_id}: got {d_act}, expected {spec.expected_d_act}"
        )

    del mod
    return {
        "author_namespace": spec.author_namespace,
        "comparison_axis_tags": list(spec.comparison_axis_tags),
        "d_act_verified": d_act,
        "d_construct64_top1_alignment_acc": d_construct64_acc,
        "d_eval_dev_queries_executed": 0,
        "dataset_key": spec.dataset_key,
        "family_id": spec.family_id,
        "finetune_kind": spec.finetune_kind,
        "head_hook_parity_2ex": hook_parity,
        "head_name": head_name,
        "head_semantics_status": head_sem_status,
        "is_identity_label_bijection": label_bijection == list(range(spec.num_classes)),
        "modality": spec.modality,
        "module_class": load_meta["module_class"],
        "num_classes": spec.num_classes,
        "parent_repo_id": spec.parent_repo_id,
        "parent_revision": spec.parent_revision,
        "peft_disk_reload_max_logit_diff": load_meta.get(
            "peft_disk_reload_max_logit_diff"
        ),
        "preflight_non_eval_dataset_rows_forwarded": preflight_dataset_rows_forwarded,
        "root_repo_id": spec.root_repo_id,
        "root_revision": spec.root_revision,
        "scale_rung": spec.scale_rung,
        "sealed_test_queries_executed": 0,
        "size_bucket": spec.size_bucket,
        "statistical_independence_role": spec.statistical_independence_role,
        "strict_true_verified": bool(load_meta["strict_true_verified"]),
        "subject_id": spec.subject_id,
        "tied_groups": load_meta["tied_groups"],
        "unique_params_by_data_ptr": u_params,
        "width_scope_tag": spec.width_scope_tag,
    }


def build_multiscale_b10_manifest_v1(
    *,
    prereg_markdown_sha256: str,
    code_digests: Mapping[str, str],
    scale1_arch_audit: Mapping[str, Any],
    scale1_bank_contract: Mapping[str, Any],
    scale1_base_train_sha256: str,
    real_hf_bank_contracts: Mapping[str, Any],
    massive_60intent_bijection_audit: Mapping[str, Any],
    subject_specs: Sequence[MultiscaleSubjectSpec],
    sidecar_5m_10m_audit: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build deterministic `multiscale_b10_complexity_manifest_v1.json` dictionary."""
    combos = build_p2_combination_rows()
    b10_vecs = [r["signs"] for r in combos if r["B"] == 10]
    dots = [
        round(
            sum(a * b for a, b in zip(b10_vecs[i], b10_vecs[j], strict=True)) / 10.0,
            6,
        )
        for i in range(len(b10_vecs))
        for j in range(i + 1, len(b10_vecs))
    ]

    return {
        "b_complexity_grid": list(B_COMPLEXITY_GRID),
        "billing_envelope": {
            "cpu_preflight_rate_usd_per_hr": 0.40,
            "cpu_preflight_target_max_usd": 0.10,
            "cpu_preflight_timeout_sec": 420,
            "global_project_cap_usd": 50.0,
            "gpu_dispatches_authorized_in_this_wave": 0,
            "gpu_execution_release_flag_required": "--confirm-neon-lane-b-spec-approved",
            "sole_billing_registry_writer": "gemini-4-carbon_main_thread",
            "study_id": LANE_B_STUDY_ID,
            "study_subcap_usd": LANE_B_STUDY_SUBCAP_USD,
        },
        "bound_immutable_upstream_artifacts": {
            "real_hf_zoo_100k_10m_census_sha256": PINNED_CENSUS_V1_SHA256,
            "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1_sha256": (
                PINNED_SIDECAR_V1_1_SHA256
            ),
            "real_hf_zoo_pilot_prescore_v1_2_3_sha256": PINNED_PRESCORE_V1_2_3_SHA256,
        },
        "comparison_taxonomy": {
            "architecture_confounded_native_width_contrasts": (
                "Native penultimate width d_act varies across topologies (40, 128, 256, "
                "384, 640, 1280) and is strictly labeled ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST."
            ),
            "cross_domain_contrasts": (
                "Scale 1 (<= 34,000 controlled Transformer on synthetic 101-class relational "
                "sequences) vs Scale 2/3 (1M-10M Real-HF Vision Food-101 & Text MASSIVE) are "
                "reported as cross-domain mechanism contrasts, never pooled into one parametric slope."
            ),
            "fixed_root_unconfounded_subspace_sweeps": {
                "d_sub_grid": list(FIXED_ROOT_DSUB_GRID),
                "rule": (
                    "Evaluated within each frozen root separately (d_act >= 40 > 32 across all "
                    "9 subjects so d_sub in {8, 12, 16, 32} never clamps)."
                ),
            },
            "within_task_cross_scale_comparisons": [
                {
                    "comparison_id": "C_within_food101_101way_1m5m_vs_5m10m",
                    "dataset_key": "ethz/food101",
                    "num_classes": 101,
                    "scale2_1m_5m_roots": [
                        "Saeid/mobilevit-x-small-finetuned-lora-food101 (1,971,733, d_act=384, V_hybrid_conv_vit)",
                        "rajkr/mobilenet-v2-food101 (2,353,253, d_act=1280, V_mbconv_mobilenet)",
                    ],
                    "scale3_5m_10m_roots": [
                        "Tr13/my_awesome_food_model (5,002,373, d_act=640, V_hybrid_conv_vit)",
                        "gabrielganan/efficientnet_b1-food101 (6,642,565, d_act=1280, V_mbconv_mobilenet)",
                    ],
                    "statistical_unit": "4 author-disjoint lineages across 2 matched vision macro-families",
                },
                {
                    "comparison_id": "C_within_massive_60way_1m5m_vs_5m10m",
                    "dataset_key": "massive_en_60way",
                    "num_classes": 60,
                    "scale2_1m_5m_roots": [
                        "gokuls/bert_uncased_L-4_H-128_A-2_massive (4,790,204, d_act=128)",
                    ],
                    "scale3_5m_10m_roots": [
                        "gokuls/bert_uncased_L-6_H-128_A-2_massive (5,186,748, d_act=128, fixed-width depth rung)",
                        "gokuls/bert_uncased_L-8_H-128_A-2_massive (5,583,292, d_act=128, fixed-width depth rung)",
                        "gokuls/bert_uncased_L-2_H-256_A-4_massive (9,606,460, d_act=256, joint depth/width contrast)",
                    ],
                    "statistical_unit": "same-author gokuls descriptive cross-size series (never bootstrapped as independent authors; sealed L-12 untouched)",
                },
            ],
        },
        "escrow_and_quarantine_firewall": {
            "forbidden_sealed_or_skipped_sub1m_repos": sorted(
                FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS
            ),
            "quarantined_stage2_child_repos": sorted(
                QUARANTINED_STAGE2_CHILD_REPOS.keys()
            ),
            "quarantined_stage2_parent_repos": sorted(QUARANTINED_STAGE2_PARENT_REPOS),
            "sealed_test_looks": 0,
        },
        "four_role_disjoint_bank_contract": {
            "real_hf_datasets": dict(real_hf_bank_contracts),
            "scale1_base_train_sha256": scale1_base_train_sha256,
            "scale1_synthetic_101class": dict(scale1_bank_contract),
        },
        "frozen_lane_b_code_digests": dict(code_digests),
        "frozen_prereg_markdown_sha256": prereg_markdown_sha256,
        "hard_unique_param_ceiling": HARD_UNIQUE_PARAM_CEILING,
        "massive_60intent_bijection_audit": dict(massive_60intent_bijection_audit),
        "principle7_latent_geometry_readouts_spec": {
            "dz_grid": list(PRINCIPLE7_DZ_GRID),
            "frozen_tv_tolerance": FROZEN_DZ_TV_TOLERANCE,
            "knn_k_grid": list(PRINCIPLE7_KNN_K_GRID),
            "probe_budgets_compared": ["crowded_P160", "scaled_P_min320_max32_32xB"],
            "readouts": [
                "1_dz_95pct_effective_latent_dimension_and_wave7_theorem74_b_minus_r_floor",
                "2_parent_centered_behavioral_principal_angles_with_95pct_bootstrap_ci",
                "3_self_and_alias_removed_behavioral_knn_group_subset_purity_k_1_3_5",
                "4_patch_conflict_50_50_nonadditivity_residual_tv_vs_muat_zero_shot_composition",
            ],
        },
        "scale1_architecture_and_exclusion_audit": dict(scale1_arch_audit),
        "scale3_5m_10m_complete_sidecar_accounting": list(sidecar_5m_10m_audit),
        "schema_version": "muat_lane_b_multiscale_b10_complexity_manifest_v1",
        "shared_target_law": {
            "alpha": TARGET_MIX_ALPHA,
            "b10_hadamard12_max_abs_normalized_dot": max(abs(x) for x in dots),
            "b10_hadamard12_pairwise_normalized_dots": dots,
            "b10_hadamard12_sign_strings": list(B10_HADAMARD12_SIGN_STRINGS),
            "b10_single_active_subset_note": (
                "At B=10 over 10 active groups, 1 active subset S={0..9} carries 6 distinct "
                "truncated Hadamard-12 target functions."
            ),
            "collision_rule": (
                "t = pi_s(y_true); changed subset is t != argmax(p_0) (target prob gain >= 0.375); "
                "collisions t == argmax(p_0) are tracked separately without substitute classes."
            ),
            "frozen_50_combinations": combos,
            "missing_required_active_group_rule": (
                "UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP (never dropped or counted as passed)"
            ),
            "unedited_identity_changed_case_agreement": 0.0,
        },
        "subjects_9_across_3_scales": [asdict(s) for s in subject_specs],
    }
