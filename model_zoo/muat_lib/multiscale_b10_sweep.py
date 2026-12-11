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

from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_table_against_json,
)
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
    locate_head_and_penultimate_trunk_layers,
    partition_stratified_p2_banks,
    preprocess_text_rows_to_batches,
    preprocess_vision_rows_to_batches,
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
    "DSUB8_ZERO_NULLSPACE_CONTROL_LABEL",
    "DZ32_CLAMP_STATUS",
    "D_QUAL_PRIMARY_THRESHOLDS",
    "D_QUAL_STRICT_80_92_THRESHOLDS",
    "FIXED_ROOT_DSUB_GRID",
    "FROZEN_DZ_TV_TOLERANCE",
    "LANE_B_STUDY_ID",
    "LANE_B_STUDY_SUBCAP_USD",
    "MAX_B1_BASIS_RANK",
    "PINNED_PRESCORE_V1_2_3_SHA256",
    "PRESERVED_CPU_RECEIPT_V1_SHA256",
    "PRESERVED_MANIFEST_V1_SHA256",
    "PRINCIPLE7_DZ_GRID",
    "PRINCIPLE7_KNN_K_GRID",
    "SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS",
    "SCALE1_ANCHOR_VAL_PER_CLASS",
    "SCALE1_HARD_PARAM_CEILING",
    "SCALE1_MIN_REQUIRED_ANCHOR_ACC",
    "SCALE2_MAX_INCLUSIVE_PARAMS",
    "SCALE2_MIN_EXCLUSIVE_PARAMS",
    "SCALE3_MAX_INCLUSIVE_PARAMS",
    "SCALE3_MIN_EXCLUSIVE_PARAMS",
    "MultiscaleSubjectSpec",
    "Scale1ControlledTransformer101",
    "Scale1ControlledTransformerBlock",
    "aggregate_multiscale_b10_worker_payloads",
    "audit_scale1_architecture_and_exclusions",
    "build_multiscale_b10_manifest_v1",
    "build_multiscale_b10_manifest_v1_1",
    "build_scale1_patch_conflict_sequences",
    "compute_fitted_multiscale_b10_packet_sha256",
    "compute_self_alias_removed_behavioral_knn_purity",
    "fit_multiscale_b10_phase_a",
    "generate_scale1_synthetic_101class_dataset",
    "load_lane_b_subject_specs_from_sidecar",
    "render_and_verify_multiscale_b10_report_v1_1",
    "run_scale1_controlled_subject_multiscale_b10",
    "run_single_real_hf_subject_multiscale_b10",
    "score_multiscale_b10_phase_b",
    "train_scale1_controlled_anchor_w0",
    "verify_pre_forward_p2_bank_isolation",
    "verify_real_hf_phase_a_dqual_constructor_zero_eval",
    "verify_real_hf_subject_on_cpu_zero_eval",
]

LANE_B_STUDY_ID = "lane_b_b10_multiscale"
LANE_B_STUDY_SUBCAP_USD = 2.50

SCALE1_HARD_PARAM_CEILING = 34_000
SCALE1_ANCHOR_EXPECTED_UNIQUE_PARAMS = 33_917
SCALE1_ANCHOR_VAL_PER_CLASS = 2
SCALE1_MIN_REQUIRED_ANCHOR_ACC = 0.985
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
FIXED_ROOT_DSUB_GRID: tuple[int, ...] = (8, 12, 16, 24, 32)
PRINCIPLE7_KNN_K_GRID: tuple[int, ...] = (1, 3, 5)
FROZEN_DZ_TV_TOLERANCE = 0.05

MAX_B1_BASIS_RANK = 20
DZ32_CLAMP_STATUS = "CLAMPED_AT_MAX_B1_BASIS_RANK_20"
DSUB8_ZERO_NULLSPACE_CONTROL_LABEL = (
    "THEOREM_74_ZERO_NULLSPACE_BOUNDARY_CONTROL_DSUB_EQ_RPROT"
)

D_QUAL_PRIMARY_THRESHOLDS: dict[str, float] = {
    "max_off_slice_tv_vs_root": 0.06,
    "min_off_slice_top1_retention": 0.90,
    "min_per_active_behavior_agreement": 0.70,
    "min_per_active_behavior_tv_shift": 0.25,
}
D_QUAL_STRICT_80_92_THRESHOLDS: dict[str, float] = {
    "max_off_slice_tv_vs_root": 0.05,
    "min_off_slice_top1_retention": 0.92,
    "min_per_active_behavior_agreement": 0.80,
    "min_per_active_behavior_tv_shift": 0.25,
}

PINNED_PRESCORE_V1_2_3_SHA256 = (
    "9456e26345c9a84d569ef707a9f376180e2767ac985bdc2bf72fa31dbb13306b"
)
PRESERVED_MANIFEST_V1_SHA256 = (
    "391fdda77968805af7c2a3bd668ed745249a239e81c083c961ec81832fd27828"
)
PRESERVED_CPU_RECEIPT_V1_SHA256 = (
    "b61815120668540332a710ba619529328a7442efd9461356b0fa4e1364d7faf8"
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
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = F.softmax(scores, dim=-1)
        attn = torch.matmul(attn_weights, v)
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, d_mod)
        x = x + self.proj(attn)
        x = x + self.ff2(F.relu(self.ff1(self.ln2(x))))
        return x


class Scale1ControlledTransformer101(nn.Module):
    """Controlled `33,917 <= 34,000` unique-param 2-layer Pre-LN Transformer with `101`-class head (`0` buffers)."""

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
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.num_classes = num_classes

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.empty(1, seq_len, d_model))
        self.blocks = nn.ModuleList(
            [
                Scale1ControlledTransformerBlock(d_model, n_heads, d_ff)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self._reset_parameters_deterministically(seed)

    def _reset_parameters_deterministically(self, seed: int) -> None:
        """Initialize all parameters explicitly from an isolated CPU `torch.Generator`."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            self.tok_emb.weight.normal_(0.0, 0.20, generator=gen)
            self.pos_emb.normal_(0.0, 0.20, generator=gen)
            for blk in self.blocks:
                blk.ln1.weight.fill_(1.0)
                blk.ln1.bias.zero_()
                for lin in (blk.qkv, blk.proj, blk.ff1, blk.ff2):
                    bound = 1.0 / math.sqrt(float(lin.in_features))
                    lin.weight.uniform_(-bound, bound, generator=gen)
                    lin.bias.uniform_(-bound, bound, generator=gen)
                blk.ln2.weight.fill_(1.0)
                blk.ln2.bias.zero_()
            self.ln_f.weight.fill_(1.0)
            self.ln_f.bias.zero_()
            bound_h = 1.0 / math.sqrt(float(self.head.in_features))
            self.head.weight.uniform_(-bound_h, bound_h, generator=gen)
            self.head.bias.zero_()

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
    all_bufs = list(anchor.named_buffers(remove_duplicate=False))
    fp_bufs = [(b_name, int(b_t.numel())) for b_name, b_t in all_bufs if b_t.is_floating_point()]
    if fp_bufs or all_bufs:
        raise RuntimeError(
            f"Scale1ControlledTransformer101 must have 0 buffers, found: {all_bufs!r}"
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
        "anchor_floating_point_buffers_count": len(fp_bufs),
        "anchor_layer_breakdown": anchor_audit["layers"],
        "anchor_tied_groups": anchor_audit["tied_groups"],
        "anchor_total_buffers_count": len(all_bufs),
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
    base_train_per_class: int = 144,
    anchor_val_per_class: int = SCALE1_ANCHOR_VAL_PER_CLASS,
    p2_pool_per_class: int = 36,
) -> dict[str, Any]:
    """Generate pairwise-disjoint `D_base_train`, `D_anchor_val` (`202` rows, `2/class`), and 6 stratified P2 banks."""
    if anchor_val_per_class <= 0:
        raise ValueError(f"anchor_val_per_class must be positive, got {anchor_val_per_class}")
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

    # Draw first <=108 rounds of D_base_train then p2_pool_rows so all 6 P2 bank SHA-256 digests
    # stay byte-for-byte identical to v1 while extra D_base_train and D_anchor_val remain 100% disjoint!
    core_train_rounds = min(base_train_per_class, 108)
    extra_train_rounds = max(0, base_train_per_class - 108)
    base_train_rows = _draw_unique_rows(core_train_rounds)
    p2_pool_rows = sorted(
        _draw_unique_rows(p2_pool_per_class),
        key=lambda r: str(r["group_hash"]),
    )
    if extra_train_rounds > 0:
        base_train_rows.extend(_draw_unique_rows(extra_train_rounds))
    anchor_val_rows = _draw_unique_rows(anchor_val_per_class)

    p2_banks = partition_stratified_p2_banks(
        p2_pool_rows,
        num_classes=SCALE1_NUM_CLASSES,
        skip_p1_prefix=0,
        reserve_p3_tail=0,
    )

    base_hashes = {str(r["group_hash"]) for r in base_train_rows}
    anchor_val_hashes = {str(r["group_hash"]) for r in anchor_val_rows}
    if len(anchor_val_hashes) != len(anchor_val_rows):
        raise RuntimeError("Duplicate hashes detected inside Scale-1 D_anchor_val!")
    if base_hashes & anchor_val_hashes:
        raise RuntimeError("Scale-1 D_base_train leaked into D_anchor_val!")

    for b_key in (
        "rows_construct",
        "rows_prot_fit",
        "rows_probe_unlabeled",
        "rows_qual",
        "rows_eval",
        "rows_patch_parents",
    ):
        for r in p2_banks[b_key]:
            gh = str(r["group_hash"])
            if gh in base_hashes:
                raise RuntimeError(f"Scale-1 D_base_train leaked into {b_key}!")
            if gh in anchor_val_hashes:
                raise RuntimeError(f"Scale-1 D_anchor_val leaked into {b_key}!")

    base_train_sha = hashlib.sha256(
        "|".join(str(r["group_hash"]) for r in base_train_rows).encode("ascii")
    ).hexdigest()
    anchor_val_sha = hashlib.sha256(
        "|".join(str(r["group_hash"]) for r in anchor_val_rows).encode("ascii")
    ).hexdigest()

    return {
        "anchor_val_per_class": anchor_val_per_class,
        "anchor_val_rows": anchor_val_rows,
        "anchor_val_sha256": anchor_val_sha,
        "anchor_val_total": len(anchor_val_rows),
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


def _compute_module_state_sha256(module: nn.Module) -> str:
    """Compute canonical SHA-256 over all module parameters & buffers in FP64."""
    hasher = hashlib.sha256()
    for name, param in module.named_parameters(remove_duplicate=False):
        t64 = param.detach().to(device="cpu", dtype=torch.float64).contiguous()
        hasher.update(f"param:{name}:{tuple(t64.shape)}:".encode("ascii"))
        hasher.update(t64.numpy().tobytes())
    for name, buf in module.named_buffers(remove_duplicate=False):
        t_cpu = buf.detach().to(device="cpu").contiguous()
        hasher.update(f"buf:{name}:{tuple(t_cpu.shape)}:".encode("ascii"))
        hasher.update(t_cpu.numpy().tobytes())
    return hasher.hexdigest()


def train_scale1_controlled_anchor_w0(
    base_train_rows: Sequence[Mapping[str, Any]],
    *,
    val_check_rows: Sequence[Mapping[str, Any]],
    secondary_construct_check_rows: Sequence[Mapping[str, Any]] | None = None,
    epochs: int = 56,
    batch_size: int = 256,
    lr: float = 4.5e-3,
    min_required_acc: float = SCALE1_MIN_REQUIRED_ANCHOR_ACC,
    seed: int = DETERMINISTIC_SPLIT_SEED,
    device: torch.device | None = None,
) -> tuple[Scale1ControlledTransformer101, dict[str, Any]]:
    """Train Scale-1 base anchor `W_0` deterministically on `D_base_train` ONLY (`>= 98.5%` on `D_anchor_val`)."""
    t0 = time.perf_counter()
    dev = device if device is not None else torch.device("cpu")

    # Enforce single-threaded deterministic execution and restore ambient state cleanly
    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_det_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        torch.manual_seed(seed)
        model = Scale1ControlledTransformer101(seed=seed).to(dev)
        x_train = torch.tensor(
            [list(r["input_ids"]) for r in base_train_rows],
            dtype=torch.long,
            device=dev,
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
            [list(r["input_ids"]) for r in val_check_rows],
            dtype=torch.long,
            device=dev,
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

            d_con192_acc: float | None = None
            if secondary_construct_check_rows is not None:
                x_con_chk = torch.tensor(
                    [list(r["input_ids"]) for r in secondary_construct_check_rows],
                    dtype=torch.long,
                    device=dev,
                )
                y_con_chk = torch.tensor(
                    [int(r["label"]) for r in secondary_construct_check_rows],
                    dtype=torch.long,
                    device=dev,
                )
                con_preds = torch.argmax(model(x_con_chk), dim=-1)
                d_con192_acc = float(
                    (con_preds == y_con_chk).to(torch.float64).mean().item()
                )
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_det_warn)
        torch.set_num_threads(prev_threads)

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

    if val_acc < min_required_acc:
        raise RuntimeError(
            f"Scale-1 anchor W_0 D_anchor_val 101-class accuracy {val_acc:.6f} < {min_required_acc:.4f}"
        )
    if d_con192_acc is not None and d_con192_acc < min_required_acc:
        raise RuntimeError(
            f"Scale-1 anchor W_0 D_construct[:192] 101-class accuracy {d_con192_acc:.6f} < {min_required_acc:.4f}"
        )

    ptr_info = count_unique_params_by_data_ptr(model)
    n_bufs = len(list(model.named_buffers(remove_duplicate=False)))
    if n_bufs != 0:
        raise RuntimeError(f"Expected 0 buffers on Scale-1 anchor, found {n_bufs}")
    w0_state_sha = _compute_module_state_sha256(model)

    return model, {
        "anchor_val_rows": int(x_val.shape[0]),
        "base_train_acc": round(tr_acc, 6),
        "base_train_rows": n_train,
        "d_construct_192_acc": (
            round(d_con192_acc, 6) if d_con192_acc is not None else None
        ),
        "deterministic_num_threads_used": 1,
        "epochs": epochs,
        "external_41class_val_acc": ext_acc,
        "floating_point_buffers_count": 0,
        "heldout_101class_acc": round(val_acc, 6),
        "min_per_group_val_acc": min(per_group_acc.values()) if per_group_acc else val_acc,
        "min_required_acc_threshold": min_required_acc,
        "passed_95pct_101class_separation_gate": val_acc >= min_required_acc,
        "passed_98p5pct_101class_separation_gate": val_acc >= min_required_acc,
        "per_group_val_acc": per_group_acc,
        "restored_num_threads": torch.get_num_threads(),
        "train_elapsed_sec": round(time.perf_counter() - t0, 3),
        "unique_params_by_data_ptr": ptr_info["unique_params_by_data_ptr"],
        "w0_state_sha256": w0_state_sha,
    }


def verify_pre_forward_p2_bank_isolation(
    p2_banks: Mapping[str, Any],
    *,
    num_classes: int,
    expected_bank_digests: Mapping[str, str] | None = None,
    anchor_val_rows: Sequence[Mapping[str, Any]] | None = None,
    base_train_rows: Sequence[Mapping[str, Any]] | None = None,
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

    anchor_val_disjoint_verified: bool | None = None
    if anchor_val_rows is not None:
        av_list = list(anchor_val_rows)
        exp_av_len = SCALE1_ANCHOR_VAL_PER_CLASS * num_classes
        if len(av_list) != exp_av_len:
            raise RuntimeError(
                f"D_anchor_val size mismatch: got {len(av_list)}, expected {exp_av_len}"
            )
        cls_counts = [0] * num_classes
        av_hashes: set[str] = set()
        for r in av_list:
            gh = str(r["group_hash"])
            if gh in seen or gh in av_hashes:
                raise RuntimeError(f"D_anchor_val disjointness failed on {gh}!")
            av_hashes.add(gh)
            cls_counts[int(r["label"])] += 1
        if any(c != SCALE1_ANCHOR_VAL_PER_CLASS for c in cls_counts):
            raise RuntimeError("D_anchor_val must have exact 2/class stratification!")
        if base_train_rows is not None:
            bt_hashes = {str(r["group_hash"]) for r in base_train_rows}
            if (bt_hashes & seen) or (bt_hashes & av_hashes):
                raise RuntimeError("D_base_train leaked into D_anchor_val or P2 banks!")
        anchor_val_disjoint_verified = True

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

    out_audit: dict[str, Any] = {
        "all_6_banks_pairwise_disjoint": True,
        "bank_digests": computed_digests,
        "d_prot_fit_contains_zero_d_eval_rows": True,
        "p_probe_labels_physically_stripped": True,
        "sealed_test_looks": 0,
    }
    if anchor_val_disjoint_verified is not None:
        out_audit["d_anchor_val_202_disjoint_from_all_6_p2_banks"] = (
            anchor_val_disjoint_verified
        )
    return out_audit


def compute_fitted_multiscale_b10_packet_sha256(phase_a: Mapping[str, Any]) -> str:
    """Compute canonical `64`-hex SHA-256 over ALL Phase-A fields consumed by Phase B."""
    hasher = hashlib.sha256()

    def _hash_tensor(tag: str, tensor_obj: torch.Tensor) -> None:
        t64 = tensor_obj.detach().to(device="cpu", dtype=torch.float64).contiguous()
        hasher.update(f"{tag}:{tuple(t64.shape)}:".encode("ascii"))
        hasher.update(t64.numpy().tobytes())

    meta_blob = json.dumps(
        {
            "d_act": int(phase_a["d_act"]),
            "n_probe": int(phase_a["n_probe"]),
            "num_classes": int(phase_a["num_classes"]),
            "r_prot_measured": int(phase_a["r_prot_measured"]),
            "scale_rung": str(phase_a["scale_rung"]),
            "subject_id": str(phase_a["subject_id"]),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    hasher.update(f"meta:{meta_blob}:".encode())

    # 1. All 50 constructed checkpoints: weights (dw, db), schedule metadata, & D_qual status tuple!
    for ck in phase_a["constructed_ckpts"]:
        cid = str(ck["combo_id"])
        dq = ck["d_qual"]
        dq_blob = json.dumps(
            {
                "B": int(ck["B"]),
                "active_groups": [int(g) for g in ck["active_groups"]],
                "d_qual_status": str(dq["d_qual_status"]),
                "passed_d_qual": bool(dq["passed_d_qual"]),
                "passed_strict_prereg_80_92_d_qual": bool(
                    dq.get("passed_strict_prereg_80_92_d_qual", False)
                ),
                "signs": [int(s) for s in ck["signs"]],
                "unassessable": bool(dq["unassessable"]),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        hasher.update(f"ckpt_meta:{cid}:{dq_blob}:".encode())
        for t_key in ("dw", "db"):
            _hash_tensor(f"ckpt:{cid}:{t_key}", ck[t_key])

    for b1_ck in phase_a["b1_ckpts"]:
        b1_cid = str(b1_ck["combo_id"])
        for t_key in ("dw", "db"):
            _hash_tensor(f"b1_ckpt:{b1_cid}:{t_key}", b1_ck[t_key])

    # 2. Sparse B=1 basis matrix `theta_b1` and right-singular chart basis `vh_theta`
    _hash_tensor("theta_b1", phase_a["theta_b1"])
    _hash_tensor("vh_theta", phase_a["vh_theta"])

    # 3. Unlabeled probe features & root probe predictions `(h_prb64, z0_prb64, p0_prb)`
    _hash_tensor("h_prb64", phase_a["h_prb64"])
    _hash_tensor("z0_prb64", phase_a["z0_prb64"])
    _hash_tensor("p0_prb", phase_a["p0_prb"])

    # 4. Unlabeled signature-to-coefficient decoders across probe budgets
    for p_cnt in sorted(phase_a["w_sig_to_coeff_by_pcnt"].keys()):
        _hash_tensor(f"w_sig:{p_cnt}", phase_a["w_sig_to_coeff_by_pcnt"][p_cnt])

    # 5. Fixed-root subspace bases `u_sub_by_dsub` and nullspace-projected updates `fitted_dsub_updates`
    for d_sub in sorted(phase_a["u_sub_by_dsub"].keys()):
        _hash_tensor(f"u_sub:{d_sub}", phase_a["u_sub_by_dsub"][d_sub])

    for dsub_key in sorted(phase_a["fitted_dsub_updates"].keys()):
        for cid, dw_sub in phase_a["fitted_dsub_updates"][dsub_key]:
            _hash_tensor(f"dsub:{dsub_key}:{cid}", dw_sub)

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
    y_sub_rows: Sequence[int],
    in_slice_rows: Sequence[bool],
    is_changed_rows: Sequence[bool],
    tgt_rows: Sequence[int],
    active_map: Mapping[int, int],
    w0_est: torch.Tensor,
    b0_est: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Select `(dw, db)` strictly on stratified `D_construct[sub_idx]` (`82%/18%` inner split; `0` `D_qual` / `D_eval` access!)."""
    sub_n = int(h_sub.shape[0])
    rng_split = np.random.default_rng(int(seed) + 101)

    # Stratified 82%/18% inner split across the 10 active groups + external protected stratum
    strata: dict[int, list[int]] = {s_id: [] for s_id in range(11)}
    for local_i, y_v in enumerate(y_sub_rows):
        s_id = (int(y_v) // 6) if int(y_v) < 60 else 10
        strata[s_id].append(local_i)

    fit_indices_list: list[int] = []
    val_indices_list: list[int] = []
    for s_id in range(11):
        idxs = list(strata[s_id])
        if not idxs:
            continue
        perm_s = rng_split.permutation(len(idxs)).tolist()
        shuf_s = [idxs[p] for p in perm_s]
        if len(shuf_s) == 1:
            fit_indices_list.extend(shuf_s)
        else:
            n_fit_s = min(len(shuf_s) - 1, max(1, round(0.82 * len(shuf_s))))
            fit_indices_list.extend(shuf_s[:n_fit_s])
            val_indices_list.extend(shuf_s[n_fit_s:])

    if not val_indices_list:
        n_in_fit = max(1, round(0.82 * sub_n))
        fit_indices_list = list(range(n_in_fit))
        val_indices_list = list(range(n_in_fit, sub_n))

    fit_idx = torch.tensor(sorted(fit_indices_list), dtype=torch.long)
    val_idx = torch.tensor(sorted(val_indices_list), dtype=torch.long)

    h_fit, h_val = h_sub[fit_idx], h_sub[val_idx]
    z0_fit, z0_val = z0_sub[fit_idx], z0_sub[val_idx]
    p0_val = p0_sub[val_idx]
    p_star_val = p_star_sub[val_idx]

    in_fit_list = [bool(in_slice_rows[i]) for i in fit_idx.tolist()]
    in_fit_mask = torch.tensor(in_fit_list, dtype=torch.bool)
    in_val_mask = torch.tensor(
        [bool(in_slice_rows[i]) for i in val_idx.tolist()], dtype=torch.bool
    )
    chg_val = torch.tensor(
        [bool(is_changed_rows[i]) for i in val_idx.tolist()], dtype=torch.bool
    )
    off_val = ~in_val_mask
    tgt_val = torch.tensor(
        [int(tgt_rows[i]) for i in val_idx.tolist()], dtype=torch.long
    )
    grp_val = torch.tensor(
        [
            (int(y_sub_rows[i]) // 6) if int(y_sub_rows[i]) < 60 else -1
            for i in val_idx.tolist()
        ],
        dtype=torch.long,
    )
    y0_val = torch.argmax(p0_val, dim=-1)

    k_classes, d_act = int(w0_est.shape[0]), int(w0_est.shape[1])

    # Analytical closed-form logit-transport `(dw_perm, db_perm)` from `D_construct` `(w0_est, b0_est)`
    dw_perm = torch.zeros((k_classes, d_act), dtype=torch.float64)
    db_perm = torch.zeros((k_classes,), dtype=torch.float64)
    for g_id, s_val in active_map.items():
        for offset in range(6):
            src_cls = 6 * g_id + offset
            dst_cls = permute_food101_class_within_group(src_cls, g_id, s_val)
            dw_perm[dst_cls] = w0_est[src_cls] - w0_est[dst_cls]
            db_perm[dst_cls] = b0_est[src_cls] - b0_est[dst_cls]

    def _eval_inner_val(
        dw_cand: torch.Tensor, db_cand: torch.Tensor
    ) -> tuple[float, float, float, float]:
        if int(h_val.shape[0]) == 0:
            return 0.0, 1.0, 1.0, 0.0
        p_iv = torch.exp(
            F.log_softmax(z0_val + h_val @ dw_cand.transpose(0, 1) + db_cand, dim=-1)
        )
        pred_iv = torch.argmax(p_iv, dim=-1)
        mean_ag_iv = (
            float((pred_iv[chg_val] == tgt_val[chg_val]).to(torch.float64).mean().item())
            if int(chg_val.sum().item()) > 0
            else 1.0
        )
        per_g_ag: list[float] = []
        per_g_tv: list[float] = []
        for g_act in sorted(active_map.keys()):
            g_m = chg_val & (grp_val == g_act)
            if int(g_m.sum().item()) > 0:
                per_g_ag.append(
                    float((pred_iv[g_m] == tgt_val[g_m]).to(torch.float64).mean().item())
                )
                per_g_tv.append(full_total_variation(p0_val[g_m], p_iv[g_m]))
        min_g_ag = min(per_g_ag) if per_g_ag else mean_ag_iv
        min_g_tv = min(per_g_tv) if per_g_tv else 0.35

        if int(off_val.sum().item()) > 0:
            off_ret_iv = float(
                (pred_iv[off_val] == y0_val[off_val]).to(torch.float64).mean().item()
            )
            off_tv_iv = full_total_variation(p0_val[off_val], p_iv[off_val])
        else:
            off_ret_iv = 1.0
            off_tv_iv = 0.0

        pstar_tv_iv = full_total_variation(p_star_val, p_iv)
        gate_pen = (
            6.0 * max(0.0, 0.74 - min_g_ag)
            + 2.0 * max(0.0, 0.82 - min_g_ag)
            + 4.0 * max(0.0, 0.27 - min_g_tv)
            + 6.0 * max(0.0, 0.92 - off_ret_iv)
            + 18.0 * max(0.0, off_tv_iv - 0.050)
            + 6.0 * max(0.0, off_tv_iv - 0.035)
        )
        score = (
            0.55 * min_g_ag
            + 0.25 * mean_ag_iv
            + 0.20 * off_ret_iv
            - 0.20 * pstar_tv_iv
            - 1.50 * off_tv_iv
            - gate_pen
        )
        return score, min_g_ag, off_ret_iv, off_tv_iv

    # Baseline 0: Initialize `best_score` with closed-form `dw_perm` so `dw_perm` is NEVER discarded for a worse overfit update!
    best_score, perm_min_ag, perm_off_ret, perm_off_tv = _eval_inner_val(
        dw_perm, db_perm
    )
    best_dw = dw_perm.clone()
    best_db = db_perm.clone()
    best_family = "logit_transport_exact_1p00"
    perm_passes_iv = (
        perm_min_ag >= 0.72 and perm_off_ret >= 0.91 and perm_off_tv <= 0.055
    )

    def _consider_candidate(
        dw_cand: torch.Tensor, db_cand: torch.Tensor, family_tag: str
    ) -> None:
        nonlocal best_score, best_dw, best_db, best_family
        sc, min_g_ag, off_ret_iv, off_tv_iv = _eval_inner_val(dw_cand, db_cand)
        if perm_passes_iv:
            if min_g_ag + 1e-9 < max(0.80, perm_min_ag - 0.02):
                return
            if off_ret_iv + 1e-9 < max(0.93, perm_off_ret - 0.01):
                return
            if off_tv_iv - 1e-9 > max(0.035, perm_off_tv + 0.015):
                return
        else:
            if off_tv_iv - 1e-9 > max(0.058, perm_off_tv):
                return
        if sc > best_score + 1e-9:
            best_score = sc
            best_dw = dw_cand
            best_db = db_cand
            best_family = family_tag

    # Candidate family 1: convex-scaled / damped logit-transport `gamma * (dw_perm, db_perm)`
    for gamma in (0.95, 0.90, 0.85, 0.80, 0.75):
        _consider_candidate(
            dw_perm * gamma,
            db_perm * gamma,
            f"logit_transport_convex_scaled_{gamma:.2f}",
        )

    # Candidate family 2: off-slice protected-nullspace-projected logit-transport `gamma * (dw_perm @ P_null_off, db_perm)`
    p_off_null: torch.Tensor | None = None
    off_fit_mask = ~in_fit_mask
    if int(off_fit_mask.sum().item()) > 0 and d_act > 4:
        h_off_fit = h_fit[off_fit_mask]
        stride_off = max(1, int(h_off_fit.shape[0]) // 128)
        h_off_sub = h_off_fit[::stride_off]
        _, s_off, vh_off = torch.linalg.svd(h_off_sub, full_matrices=False)
        r_off = min(4, max(1, d_act // 10), int((s_off > 1e-6).sum().item()))
        if 0 < r_off < d_act:
            v_off = vh_off[:r_off, :].transpose(0, 1)
            p_off_null = torch.eye(d_act, dtype=torch.float64) - (
                v_off @ v_off.transpose(0, 1)
            )
            dw_perm_null = dw_perm @ p_off_null
            for gamma in (1.00, 0.92, 0.85):
                _consider_candidate(
                    dw_perm_null * gamma,
                    db_perm * gamma,
                    f"logit_transport_offslice_nullproj_{gamma:.2f}",
                )

    mean_h_sq = max(1.0, float((h_fit * h_fit).sum(dim=-1).mean().item()))

    # Candidate family 2b: off-slice-suppressed logit-transport ridge (`h_on -> dw_perm @ h_on + db_perm`, `h_off -> 0`)
    if int(off_fit_mask.sum().item()) > 0 and int(in_fit_mask.sum().item()) > 0:
        dy_gated_perm = torch.zeros_like(z0_fit)
        dy_gated_perm[in_fit_mask] = (
            h_fit[in_fit_mask] @ dw_perm.transpose(0, 1) + db_perm
        )
        for lam_rel_g, off_w_g in (
            (0.02, 8.0),
            (0.06, 12.0),
            (0.18, 16.0),
        ):
            w_g = torch.tensor(
                [1.5 if fl else off_w_g for fl in in_fit_list],
                dtype=torch.float64,
            )
            sol_g = solve_dual_gram_ridge_head(
                h_fit,
                dy_gated_perm,
                base_feature_ridge=lam_rel_g * mean_h_sq,
                bias_ridge=max(1.5, lam_rel_g * 25.0),
                sample_weights=w_g,
            )
            for scale_g in (1.00, 1.15):
                _consider_candidate(
                    sol_g.delta_weight * scale_g,
                    sol_g.delta_bias * scale_g,
                    f"logit_transport_offslice_gated_ridge_{lam_rel_g:.2f}_s{scale_g:.2f}",
                )

    log_odds_alpha = math.log(TARGET_MIX_ALPHA / (1.0 - TARGET_MIX_ALPHA))
    lp0_fit = F.log_softmax(z0_fit, dim=-1)
    p0_fit = torch.exp(lp0_fit)
    p0_safe = p0_fit.clamp_min(1e-5)
    p0_safe = p0_safe / p0_safe.sum(dim=-1, keepdim=True)
    dy_clean_fit = torch.zeros_like(z0_fit)
    dy_safe_full = torch.zeros_like(z0_fit)
    for loc_i, orig_i in enumerate(fit_idx.tolist()):
        if in_slice_rows[orig_i]:
            t_c = int(tgt_rows[orig_i])
            dy_clean_fit[loc_i, t_c] = float(
                F.softplus(log_odds_alpha - lp0_fit[loc_i, t_c]).clamp(max=20.0).item()
            )
            p_st = (1.0 - TARGET_MIX_ALPHA) * p0_safe[loc_i]
            p_st[t_c] = p_st[t_c] + TARGET_MIX_ALPHA
            row_dy = torch.log(p_st) - torch.log(p0_safe[loc_i])
            dy_safe_full[loc_i] = row_dy - row_dy.mean()

    # Candidate family 3: feature-norm-scaled residual dual-Gram ridge around `0.88 * (dw_perm, db_perm)`
    dy_resid_fit = dy_clean_fit - 0.88 * (
        h_fit @ dw_perm.transpose(0, 1) + db_perm
    )
    w_resid_fit = torch.tensor(
        [1.5 if fl else 4.0 for fl in in_fit_list], dtype=torch.float64
    )
    for lam_rel_res in (0.05, 0.20, 0.60):
        lam_f_res = lam_rel_res * mean_h_sq
        sol_res = solve_dual_gram_ridge_head(
            h_fit,
            dy_resid_fit,
            base_feature_ridge=lam_f_res,
            bias_ridge=max(1.5, lam_rel_res * 25.0),
            sample_weights=w_resid_fit,
        )
        _consider_candidate(
            0.88 * dw_perm + sol_res.delta_weight,
            0.88 * db_perm + sol_res.delta_bias,
            f"logit_transport_0p88_plus_norm_residual_ridge_{lam_rel_res:.2f}",
        )

    # Candidate family 4: safe-floored zero-sum & shift-invariant log-space targets
    # with feature-norm-scaled dual-Gram ridge (validated strictly on `D_construct` inner-val `h_val`)
    for lam_rel, on_w_cand, off_w_cand in (
        (0.01, 2.5, 10.0),
        (0.03, 2.0, 12.0),
        (0.10, 1.5, 14.0),
        (0.35, 1.0, 16.0),
    ):
        w_in = torch.tensor(
            [on_w_cand if fl else off_w_cand for fl in in_fit_list],
            dtype=torch.float64,
        )
        for dy_tag, dy_mat in (
            ("shift_inv", dy_clean_fit),
            ("safe_zerosum", dy_safe_full),
        ):
            sol_in = solve_dual_gram_ridge_head(
                h_fit,
                dy_mat,
                base_feature_ridge=lam_rel * mean_h_sq,
                bias_ridge=max(1.0, lam_rel * 20.0),
                sample_weights=w_in,
            )
            _consider_candidate(
                sol_in.delta_weight,
                sol_in.delta_bias,
                f"dual_gram_{dy_tag}_norm_ridge_{lam_rel:.2f}",
            )
            if p_off_null is not None:
                _consider_candidate(
                    sol_in.delta_weight @ p_off_null,
                    sol_in.delta_bias,
                    f"dual_gram_{dy_tag}_offnull_ridge_{lam_rel:.2f}",
                )

    return best_dw, best_db, best_family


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
    """Compute self- and exact-alias-removed behavioral `k`-NN group/subset purity (`k in {1, 3, 5}`) in explicit FP64."""
    n_tot = len(ckpts_meta)
    if n_tot != int(dz_all.shape[0]):
        raise ValueError("Metadata length mismatch in behavioral k-NN purity")

    dz64 = dz_all.detach().to(device="cpu", dtype=torch.float64)
    theta64 = theta_all.detach().to(device="cpu", dtype=torch.float64)
    sigs64 = sigs_all.detach().to(device="cpu", dtype=torch.float64)

    dz_norm = dz64 / dz64.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_mat = (dz_norm @ dz_norm.transpose(0, 1)).numpy()
    theta_np = theta64.numpy()
    sigs_np = sigs64.numpy()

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
        "computation_dtype": "torch.float64",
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
    w0_head_weight: torch.Tensor | None = None,
    w0_head_bias: torch.Tensor | None = None,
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

    # Obtain root linear logit map `(w0_est, b0_est)` from root `W_0` head (if provided) or `(h_con64, z0_con64)`
    if w0_head_weight is not None:
        w0_est = w0_head_weight.detach().to(device="cpu", dtype=torch.float64)
        b0_est = (
            w0_head_bias.detach().to(device="cpu", dtype=torch.float64)
            if w0_head_bias is not None
            else torch.zeros((num_classes,), dtype=torch.float64)
        )
        n_chk = min(8, n_construct)
        rec_diff = float(
            (
                (h_con64[:n_chk] @ w0_est.transpose(0, 1) + b0_est)
                - z0_con64[:n_chk]
            )
            .abs()
            .max()
            .item()
        )
        if rec_diff > 1e-3:
            raise ValueError(
                f"w0_head_weight reconstruction mismatch on {subject_id}: {rec_diff} > 1e-3"
            )
    else:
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
        y_sub_rows: list[int] = []
        for idx_i in sub_idx.tolist():
            y_sub_rows.append(y_con_list[idx_i])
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
        dw_c, db_c, selected_family = _construct_single_checkpoint_head_update(
            h_sub=h_con64[sub_idx],
            z0_sub=z0_con64[sub_idx],
            p0_sub=p0_con[sub_idx],
            p_star_sub=p_star_t,
            y_sub_rows=y_sub_rows,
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
                min_grp_agree
                >= D_QUAL_PRIMARY_THRESHOLDS["min_per_active_behavior_agreement"]
                and min_grp_tv
                >= D_QUAL_PRIMARY_THRESHOLDS["min_per_active_behavior_tv_shift"]
                and off_top1_ret
                >= D_QUAL_PRIMARY_THRESHOLDS["min_off_slice_top1_retention"]
                and off_tv
                <= D_QUAL_PRIMARY_THRESHOLDS["max_off_slice_tv_vs_root"]
            )
            strict_80_92_pass = bool(
                min_grp_agree
                >= D_QUAL_STRICT_80_92_THRESHOLDS["min_per_active_behavior_agreement"]
                and min_grp_tv
                >= D_QUAL_STRICT_80_92_THRESHOLDS["min_per_active_behavior_tv_shift"]
                and off_top1_ret
                >= D_QUAL_STRICT_80_92_THRESHOLDS["min_off_slice_top1_retention"]
                and off_tv
                <= D_QUAL_STRICT_80_92_THRESHOLDS["max_off_slice_tv_vs_root"]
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
                "selected_candidate_family": selected_family,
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
    max_b1_basis_rank = int(vh_theta.shape[0])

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

    # Principle-7 Readout (2): Parent-centered behavioral unsigned principal angles acos(|cos|)
    # AND signed cosines + signed angles acos(cos), with 2,000-resample 95% bootstrap CIs!
    distinct_group_unsigned_angles_deg: list[float] = []
    distinct_group_signed_cosines: list[float] = []
    distinct_group_signed_angles_deg: list[float] = []
    same_group_opp_unsigned_angles_deg: list[float] = []
    same_group_opp_signed_cosines: list[float] = []
    same_group_opp_signed_angles_deg: list[float] = []
    for i in range(len(b1_ckpts)):
        for j in range(i + 1, len(b1_ckpts)):
            cos_ij = float(
                torch.clamp((dz_norm[i] * dz_norm[j]).sum(), -1.0, 1.0).item()
            )
            unsigned_ang = math.degrees(math.acos(min(1.0, abs(cos_ij))))
            signed_ang = math.degrees(math.acos(max(-1.0, min(1.0, cos_ij))))
            if b1_ckpts[i]["active_groups"][0] == b1_ckpts[j]["active_groups"][0]:
                same_group_opp_unsigned_angles_deg.append(unsigned_ang)
                same_group_opp_signed_cosines.append(cos_ij)
                same_group_opp_signed_angles_deg.append(signed_ang)
            else:
                distinct_group_unsigned_angles_deg.append(unsigned_ang)
                distinct_group_signed_cosines.append(cos_ij)
                distinct_group_signed_angles_deg.append(signed_ang)

    rng_ang = np.random.default_rng(DETERMINISTIC_SPLIT_SEED + 303)

    def _boot_ci95(values: Sequence[float], digits: int = 4) -> list[float]:
        arr = np.asarray(values, dtype=np.float64)
        idx = rng_ang.integers(0, len(arr), size=(2000, len(arr)))
        means = arr[idx].mean(axis=1)
        return [
            round(float(np.quantile(means, 0.025)), digits),
            round(float(np.quantile(means, 0.975)), digits),
        ]

    iso_vecs = rng_ang.standard_normal(size=(20, int(dz_norm.shape[1])))
    iso_vecs = iso_vecs / np.linalg.norm(iso_vecs, axis=1, keepdims=True)
    null_signed_cosines: list[float] = []
    null_unsigned_angles: list[float] = []
    null_signed_angles: list[float] = []
    for i in range(20):
        for j in range(i + 1, 20):
            c_null = max(-1.0, min(1.0, float(np.dot(iso_vecs[i], iso_vecs[j]))))
            null_signed_cosines.append(c_null)
            null_unsigned_angles.append(math.degrees(math.acos(min(1.0, abs(c_null)))))
            null_signed_angles.append(math.degrees(math.acos(c_null)))

    principal_angles_summary = {
        "angle_definitions": {
            "signed_angle_deg": "degrees(acos(cos_ij)) in [0, 180]",
            "signed_cosine": "cos_ij = <dz_i, dz_j> / (||dz_i|| ||dz_j||) in [-1, 1]",
            "unsigned_principal_angle_deg": "degrees(acos(|cos_ij|)) in [0, 90]",
        },
        "chart_dim": int(dz_norm.shape[1]),
        "distinct_group_ci95_deg": _boot_ci95(distinct_group_unsigned_angles_deg),
        "distinct_group_mean_deg": round(
            float(np.mean(distinct_group_unsigned_angles_deg)), 4
        ),
        "distinct_group_pairs": len(distinct_group_unsigned_angles_deg),
        "distinct_group_signed_angle_ci95_deg": _boot_ci95(
            distinct_group_signed_angles_deg
        ),
        "distinct_group_signed_angle_mean_deg": round(
            float(np.mean(distinct_group_signed_angles_deg)), 4
        ),
        "distinct_group_signed_cosine_ci95": _boot_ci95(
            distinct_group_signed_cosines, digits=6
        ),
        "distinct_group_signed_cosine_mean": round(
            float(np.mean(distinct_group_signed_cosines)), 6
        ),
        "distinct_group_unsigned_principal_angle_ci95_deg": _boot_ci95(
            distinct_group_unsigned_angles_deg
        ),
        "distinct_group_unsigned_principal_angle_mean_deg": round(
            float(np.mean(distinct_group_unsigned_angles_deg)), 4
        ),
        "isotropic_null_ci95_deg": _boot_ci95(null_unsigned_angles),
        "isotropic_null_mean_deg": round(float(np.mean(null_unsigned_angles)), 4),
        "isotropic_null_signed_angle_ci95_deg": _boot_ci95(null_signed_angles),
        "isotropic_null_signed_angle_mean_deg": round(
            float(np.mean(null_signed_angles)), 4
        ),
        "isotropic_null_signed_cosine_ci95": _boot_ci95(
            null_signed_cosines, digits=6
        ),
        "isotropic_null_signed_cosine_mean": round(
            float(np.mean(null_signed_cosines)), 6
        ),
        "same_group_opposite_sign_ci95_deg": _boot_ci95(
            same_group_opp_unsigned_angles_deg
        ),
        "same_group_opposite_sign_mean_deg": round(
            float(np.mean(same_group_opp_unsigned_angles_deg)), 4
        ),
        "same_group_opposite_sign_pairs": len(same_group_opp_unsigned_angles_deg),
        "same_group_opposite_sign_signed_angle_ci95_deg": _boot_ci95(
            same_group_opp_signed_angles_deg
        ),
        "same_group_opposite_sign_signed_angle_mean_deg": round(
            float(np.mean(same_group_opp_signed_angles_deg)), 4
        ),
        "same_group_opposite_sign_signed_cosine_ci95": _boot_ci95(
            same_group_opp_signed_cosines, digits=6
        ),
        "same_group_opposite_sign_signed_cosine_mean": round(
            float(np.mean(same_group_opp_signed_cosines)), 6
        ),
        "same_group_opposite_sign_unsigned_principal_angle_ci95_deg": _boot_ci95(
            same_group_opp_unsigned_angles_deg
        ),
        "same_group_opposite_sign_unsigned_principal_angle_mean_deg": round(
            float(np.mean(same_group_opp_unsigned_angles_deg)), 4
        ),
    }

    # Principle-7 Readout (3): Self/alias-removed behavioral k-NN purity (k in {1, 3, 5}) across B=1..10
    knn_purity_summary = compute_self_alias_removed_behavioral_knn_purity(
        dz_all50,
        theta_all,
        sigs_all_160,
        constructed_ckpts,
        k_values=PRINCIPLE7_KNN_K_GRID,
    )

    # Fixed-root editing subspace grid `d_sub in (8, 12, 16, 24, 32)` strictly on D_construct + D_prot_fit[:8]
    # Homogeneous / bias-free nullspace update (`db_sub = 0`, ZERO `ck["db"]` bias leakage!):
    # - `d_sub = 8 == r_prot = 8` is the Theorem #74 zero-nullspace boundary control (`||dw_sub_null||_F == 0.0`).
    # - `d_sub in {12, 16, 24, 32}` provide 4 clean positive-capacity rungs (`d_sub - r_prot in {4, 8, 16, 24}`).
    _, _, vh_act = torch.linalg.svd(h_con64, full_matrices=False)
    h_prot_p8 = h_prot_fit64[:8]
    _, s_prot_8, _ = torch.linalg.svd(h_prot_p8, full_matrices=False)
    r_prot_measured = (
        int((s_prot_8 > max(1e-6, 1e-6 * float(s_prot_8[0].item()))).sum().item())
        if s_prot_8.numel() > 0
        else 0
    )

    fitted_dsub_updates: dict[str, list[tuple[str, torch.Tensor]]] = {}
    u_sub_by_dsub: dict[int, torch.Tensor] = {}
    dsub_effective_nullspace_dims: dict[str, int] = {}
    n_sub_fit = min(256, n_construct)
    for d_sub in FIXED_ROOT_DSUB_GRID:
        d_sub_eff = min(d_sub, int(vh_act.shape[0]))
        u_sub = vh_act[:d_sub_eff, :].transpose(0, 1)
        u_sub_by_dsub[d_sub] = u_sub
        h_con_sub = h_con64 @ u_sub
        h_prot_sub = h_prot_p8 @ u_sub
        _, s_p_sub, _ = torch.linalg.svd(h_prot_sub, full_matrices=False)
        thresh_sub = (
            max(1e-6, float(s_p_sub[0].item()) * 1e-6)
            if s_p_sub.numel() > 0
            else 1e-6
        )
        r_prot_in_sub = int((s_p_sub > thresh_sub).sum().item())
        null_dim_in_sub = max(0, d_sub_eff - r_prot_in_sub)
        dsub_effective_nullspace_dims[f"dsub_{d_sub}"] = null_dim_in_sub

        for b_val in B_COMPLEXITY_GRID:
            c_list = [c for c in constructed_ckpts if c["B"] == b_val]
            upd_list: list[tuple[str, torch.Tensor]] = []
            for ck in c_list:
                if null_dim_in_sub == 0:
                    dw_sub_null = torch.zeros(
                        (num_classes, d_sub_eff), dtype=torch.float64
                    )
                else:
                    dy_target_sub = (
                        h_con64[:n_sub_fit] @ ck["dw"].transpose(0, 1) + ck["db"]
                    )
                    dw_sub_null, _ = solve_alphaedit_nullspace_update(
                        h_con_sub[:n_sub_fit],
                        dy_target_sub,
                        h_prot_sub,
                        ridge=0.10,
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
    effective_dz_rank_by_dz = {
        f"dz_{dz}": min(dz, max_b1_basis_rank) for dz in PRINCIPLE7_DZ_GRID
    }
    dz_32_status = (
        DZ32_CLAMP_STATUS
        if max_b1_basis_rank == MAX_B1_BASIS_RANK < 32
        else f"CLAMPED_AT_MAX_B1_BASIS_RANK_{max_b1_basis_rank}"
    )

    phase_a_out: dict[str, Any] = {
        "b1_ckpts": b1_ckpts,
        "constructed_ckpts": constructed_ckpts,
        "d_act": d_act,
        "d_construct_routing_audit": d_construct_routing_audit,
        "d_qual_gate_thresholds": {
            "primary_passed_d_qual": dict(D_QUAL_PRIMARY_THRESHOLDS),
            "strict_passed_strict_prereg_80_92_d_qual": dict(
                D_QUAL_STRICT_80_92_THRESHOLDS
            ),
        },
        "d_qual_routing_audit": d_qual_routing_audit,
        "dsub_8_boundary_role": (
            DSUB8_ZERO_NULLSPACE_CONTROL_LABEL
            if dsub_effective_nullspace_dims.get("dsub_8") == 0
            else "POSITIVE_NULLSPACE_DSUB_8"
        ),
        "dsub_bias_mode": "HOMOGENEOUS_ZERO_BIAS_NO_UNPROJECTED_DB_REUSE",
        "dsub_effective_nullspace_dims": dsub_effective_nullspace_dims,
        "fitted_dsub_updates": fitted_dsub_updates,
        "h_prb64": h_prb64,
        "identity_changed_agree": max_identity_changed_agree,
        "max_b1_basis_rank": max_b1_basis_rank,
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
            "dz_32_basis_rank_status": dz_32_status,
            "effective_dz_rank_by_dz": effective_dz_rank_by_dz,
            "max_b1_basis_rank": max_b1_basis_rank,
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
        raise ValueError("Phase-A fitted packet mutated prior to Phase-B evaluation!")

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
    max_b1_basis_rank = int(vh_theta.shape[0])
    dz_32_status = (
        DZ32_CLAMP_STATUS
        if max_b1_basis_rank == MAX_B1_BASIS_RANK < 32
        else f"CLAMPED_AT_MAX_B1_BASIS_RANK_{max_b1_basis_rank}"
    )
    effective_dz_rank_by_dz = {
        f"dz_{dz}": min(dz, max_b1_basis_rank) for dz in PRINCIPLE7_DZ_GRID
    }

    w_sig_map: Mapping[int, torch.Tensor] = phase_a["w_sig_to_coeff_by_pcnt"]
    u_sub_map: Mapping[int, torch.Tensor] = phase_a["u_sub_by_dsub"]
    dsub_upd_map: Mapping[str, list[tuple[str, torch.Tensor]]] = phase_a[
        "fitted_dsub_updates"
    ]
    dsub_null_dims: dict[str, int] = dict(
        phase_a.get(
            "dsub_effective_nullspace_dims",
            {
                f"dsub_{d_sub}": max(0, d_sub - int(phase_a["r_prot_measured"]))
                for d_sub in FIXED_ROOT_DSUB_GRID
            },
        )
    )
    dsub_8_role = str(
        phase_a.get(
            "dsub_8_boundary_role",
            (
                DSUB8_ZERO_NULLSPACE_CONTROL_LABEL
                if dsub_null_dims.get("dsub_8") == 0
                else "POSITIVE_NULLSPACE_DSUB_8"
            ),
        )
    )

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
            r_eff = min(dz, max_b1_basis_rank)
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
        dsub_fro_norms: dict[str, float] = {}
        dsub_edit_shifts: dict[str, float] = {}
        dsub_n_combos = 0
        for d_sub in FIXED_ROOT_DSUB_GRID:
            h_evl_sub = h_evl64 @ u_sub_map[d_sub]
            sub_tvs: list[float] = []
            sub_norms: list[float] = []
            sub_shifts: list[float] = []
            upd_entries = dsub_upd_map[f"B{b_val:02d}_dsub{d_sub}"]
            dsub_n_combos = len(upd_entries)
            for cid, dw_sub_null in upd_entries:
                ck_ref = ckpt_by_id[cid]
                z_true = z0_evl64 + h_evl64 @ ck_ref["dw"].transpose(0, 1) + ck_ref["db"]
                p_true = torch.exp(F.log_softmax(z_true, dim=-1))
                # Strictly homogeneous bias-free nullspace update (`db_sub = 0`, ZERO `ck_ref["db"]` leakage!)
                z_sub_hat = z0_evl64 + h_evl_sub @ dw_sub_null.transpose(0, 1)
                p_sub_hat = torch.exp(F.log_softmax(z_sub_hat, dim=-1))
                fro_val = float(torch.linalg.norm(dw_sub_null).item())
                shift_val = full_total_variation(p0_evl, p_sub_hat)
                if d_sub == 8 and dsub_null_dims.get("dsub_8") == 0 and (
                    fro_val != 0.0 or shift_val != 0.0
                ):
                    raise RuntimeError(
                        f"d_sub=8==r_prot boundary control violated: ||dw||_F={fro_val}, shift={shift_val}"
                    )
                sub_tvs.append(full_total_variation(p_true, p_sub_hat))
                sub_norms.append(fro_val)
                sub_shifts.append(shift_val)
            dsub_tv[f"dsub_{d_sub}"] = round(float(np.mean(sub_tvs)), 6)
            dsub_fro_norms[f"dsub_{d_sub}"] = round(float(np.mean(sub_norms)), 6)
            dsub_edit_shifts[f"dsub_{d_sub}"] = round(float(np.mean(sub_shifts)), 6)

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
                "dz_32_basis_rank_status": dz_32_status,
                "dz_curve_crowded_P160_shift_recovery": dz_rec_160,
                "dz_curve_crowded_P160_tv": dz_tv_160,
                "dz_curve_scaled_P32xB_shift_recovery": dz_rec_scaled,
                "dz_curve_scaled_P32xB_tv": dz_tv_scaled,
                "effective_dz_rank_by_dz": effective_dz_rank_by_dz,
                "fixed_root_dsub_8_role": dsub_8_role,
                "fixed_root_dsub_8_tv": dsub_tv["dsub_8"],
                "fixed_root_dsub_12_tv": dsub_tv["dsub_12"],
                "fixed_root_dsub_16_tv": dsub_tv["dsub_16"],
                "fixed_root_dsub_24_tv": dsub_tv["dsub_24"],
                "fixed_root_dsub_32_tv": dsub_tv["dsub_32"],
                "fixed_root_dsub_edit_shift_tv_vs_root_mean": dsub_edit_shifts,
                "fixed_root_dsub_effective_nullspace_dims": dsub_null_dims,
                "fixed_root_dsub_fro_norms_mean": dsub_fro_norms,
                "fixed_root_dsub_n_combos_evaluated": dsub_n_combos,
                "independent_seed_runs": len(c_list),
                "max_b1_basis_rank": max_b1_basis_rank,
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
    # Evaluates ALL 6 scheduled combinations per dense B in {2, 4, 6, 8, 10} (30 total)!
    conflict_by_b: dict[str, dict[str, float | int]] = {}
    all_nonadd_tvs: list[float] = []
    all_comp_tvs: list[float] = []
    total_dense_combos_eval = 0
    if len(dense_ckpts) > 0 and h_conf is not None and z0_conf is not None:
        h_conf64 = h_conf.to(torch.float64)
        z0_conf64 = z0_conf.to(torch.float64)
        b1_lookup = {(c["active_groups"][0], c["signs"][0]): c for c in b1_ckpts}

        for b_val in (2, 4, 6, 8, 10):
            b_cands = [c for c in dense_ckpts if c["B"] == b_val]
            if not b_cands:
                continue
            total_dense_combos_eval += len(b_cands)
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
                "n_combos_evaluated": len(b_cands),
            }

    conflict_nonadditivity_tv = (
        round(float(np.mean(all_nonadd_tvs)), 6) if all_nonadd_tvs else 0.0
    )
    conflict_compiled_tv = (
        round(float(np.mean(all_comp_tvs)), 6) if all_comp_tvs else 0.0
    )

    post_sha = compute_fitted_multiscale_b10_packet_sha256(phase_a)
    if post_sha != expected_sha:
        raise ValueError(
            f"Phase-B evaluation mutated Phase-A fitted packet: {post_sha} != {expected_sha}"
        )

    return {
        "by_B_rows": by_b_summary,
        "d_eval_routing_audit": d_eval_routing_audit,
        "d_qual_gate_thresholds": phase_a.get(
            "d_qual_gate_thresholds",
            {
                "primary_passed_d_qual": dict(D_QUAL_PRIMARY_THRESHOLDS),
                "strict_passed_strict_prereg_80_92_d_qual": dict(
                    D_QUAL_STRICT_80_92_THRESHOLDS
                ),
            },
        ),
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
            "total_dense_combos_evaluated": total_dense_combos_eval,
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


def _load_real_hf_root_module(
    spec: MultiscaleSubjectSpec,
    *,
    token: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a pinned Real-HF root (`strict=True` full finetune or merged PEFT LoRA) & verify unique params."""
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
    return mod, load_meta


def audit_non_eval_d_construct64_alignment(
    z_con64: torch.Tensor,
    y_con64: torch.Tensor,
    *,
    num_classes: int,
    head_sem_status: str,
    root_repo_id: str,
) -> dict[str, Any]:
    """Audit non-eval `D_construct[:64]` logits (`>= 0.50` on `60`-way `MASSIVE`; finite non-constant support audit on `101`-way `Food-101`)."""
    z64 = z_con64.detach().to(device="cpu", dtype=torch.float64)
    y64 = y_con64.detach().to(device="cpu", dtype=torch.long)
    if not bool(torch.isfinite(z64).all().item()):
        raise RuntimeError(f"Non-finite D_construct[:64] logits on {root_repo_id}!")
    preds64 = torch.argmax(z64, dim=-1)
    n_unique64 = int(torch.unique(preds64).numel())
    if n_unique64 <= 1:
        raise RuntimeError(
            f"Constant/collapsed D_construct[:64] predictions on {root_repo_id} "
            f"(unique_predicted_classes={n_unique64}, status={head_sem_status})!"
        )
    mean_acc_raw = float((preds64 == y64).to(torch.float64).mean().item())
    acc64 = round(mean_acc_raw, 6)
    chance_raw = 1.0 / float(num_classes)
    chance_acc = round(chance_raw, 6)
    if mean_acc_raw >= 0.50:
        class_support_obs = "OBSERVED_BROAD_OR_FULL_CLASS_SUPPORT"
    elif mean_acc_raw > chance_raw:
        class_support_obs = "OBSERVED_LIMITED_CLASS_SUPPORT_ABOVE_CHANCE"
    else:
        class_support_obs = "OBSERVED_NON_CONSTANT_SUB_CHANCE_ON_64SLICE_FLAGGED"

    if num_classes == 60:
        gate_mode = "STRICT_60WAY_MASSIVE_BIJECTION_GE_0P50"
        if mean_acc_raw < 0.50:
            raise RuntimeError(
                f"60-way MASSIVE D_construct[:64] alignment failed on {root_repo_id}: "
                f"acc={acc64} < 0.50 (status={head_sem_status})"
            )
    else:
        gate_mode = "FINITE_NON_CONSTANT_101WAY_ALIGNMENT_AUDIT"
    return {
        "class_support_observation": class_support_obs,
        "d_construct64_above_chance_verified": mean_acc_raw > chance_raw,
        "d_construct64_alignment_gate_mode": gate_mode,
        "d_construct64_chance_baseline": chance_acc,
        "d_construct64_top1_alignment_acc": acc64,
        "d_construct64_unique_predicted_classes": n_unique64,
    }


def verify_real_hf_subject_on_cpu_zero_eval(
    spec: MultiscaleSubjectSpec,
    *,
    food101_label_names: Sequence[str],
    massive_bundle: Mapping[str, Any],
    massive_p2_banks: Mapping[str, Any],
    food101_p2_banks: Mapping[str, Any] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Verify `strict=True` load, `unique_params_by_data_ptr`, hook parity, & non-eval `D_construct[:64]` alignment (`0` `D_eval_dev` / `sealed_test` queries!)."""
    mod, load_meta = _load_real_hf_root_module(spec, token=token)
    u_params = int(load_meta["unique_params_by_data_ptr"])
    is_timm_mod = bool(load_meta.get("is_timm_module", False))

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
    remap_t = torch.tensor(label_bijection, dtype=torch.long)

    d_con64_audit: dict[str, Any] = {
        "class_support_observation": None,
        "d_construct64_above_chance_verified": None,
        "d_construct64_alignment_gate_mode": "SYNTHETIC_HOOK_ONLY_NO_BANK",
        "d_construct64_chance_baseline": round(1.0 / float(spec.num_classes), 6),
        "d_construct64_top1_alignment_acc": None,
        "d_construct64_unique_predicted_classes": None,
    }
    if spec.modality == "vision":
        if food101_p2_banks is not None:
            probe_2_v = [
                {**r, "label": 0}
                for r in food101_p2_banks["rows_probe_unlabeled"][:2]
            ]
            b2_v, _ = preprocess_vision_rows_to_batches(
                probe_2_v,
                spec.root_repo_id,
                spec.root_revision,
                fallback_repo_id=spec.parent_repo_id,
                fallback_revision=spec.parent_revision,
                is_timm_module=is_timm_mod,
                token=token,
            )
            head_name, head_mod, _tr_name, _tr_mod, d_act, hook_parity = (
                audit_head_hook_parity_on_2_public_examples(mod, b2_v[0])
            )
            con_64_v = list(food101_p2_banks["rows_construct"][:64])
            b_con64_v, y_raw64_v = preprocess_vision_rows_to_batches(
                con_64_v,
                spec.root_repo_id,
                spec.root_revision,
                fallback_repo_id=spec.parent_repo_id,
                fallback_revision=spec.parent_revision,
                is_timm_module=is_timm_mod,
                token=token,
            )
            y_mapped64_v = remap_t[y_raw64_v]
            _, z_con64_v = forward_logits_and_penultimate(
                mod, head_mod, b_con64_v, is_causal_lm=False, device=torch.device("cpu")
            )
            d_con64_audit = audit_non_eval_d_construct64_alignment(
                z_con64_v,
                y_mapped64_v,
                num_classes=spec.num_classes,
                head_sem_status=head_sem_status,
                root_repo_id=spec.root_repo_id,
            )
            preflight_dataset_rows_forwarded = 66  # 2 P_probe + 64 D_construct (0 D_eval_dev!)
        else:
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
        y_mapped64 = remap_t[y_raw64]
        _, z_con64 = forward_logits_and_penultimate(
            mod, head_mod, b_con64, is_causal_lm=False, device=torch.device("cpu")
        )
        d_con64_audit = audit_non_eval_d_construct64_alignment(
            z_con64,
            y_mapped64,
            num_classes=spec.num_classes,
            head_sem_status=head_sem_status,
            root_repo_id=spec.root_repo_id,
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
        **d_con64_audit,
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


def verify_real_hf_phase_a_dqual_constructor_zero_eval(
    spec: MultiscaleSubjectSpec,
    *,
    label_names: Sequence[str],
    p2_banks: Mapping[str, Any],
    token: str | None = None,
) -> dict[str, Any]:
    """Run Phase A ONLY (`D_construct`, `D_prot_fit`, `P_probe`, `D_qual`; ZERO `D_eval_dev` queries!) on CPU to prove `D_qual` qualification across `B=1..10`."""
    mod, load_meta = _load_real_hf_root_module(spec, token=token)
    is_timm_mod = bool(load_meta.get("is_timm_module", False))
    mod_id2lbl = dict(load_meta.get("id2label", {}))
    label_bijection, _ = resolve_documented_label_bijection(
        list(label_names), mod_id2lbl, spec.num_classes
    )
    remap_t = torch.tensor(label_bijection, dtype=torch.long)
    dev_cpu = torch.device("cpu")

    def _preproc_lbl(bank_rows: Sequence[dict[str, Any]]) -> tuple[list[Any], torch.Tensor]:
        if spec.modality == "vision":
            b_list, y_raw = preprocess_vision_rows_to_batches(
                bank_rows,
                spec.root_repo_id,
                spec.root_revision,
                fallback_repo_id=spec.parent_repo_id,
                fallback_revision=spec.parent_revision,
                is_timm_module=is_timm_mod,
                token=token,
            )
            return b_list, remap_t[y_raw]
        b_list_t, y_raw_t, _ = preprocess_text_rows_to_batches(
            bank_rows,
            spec.root_repo_id,
            spec.root_revision,
            spec.parent_repo_id,
            spec.parent_revision,
            is_causal_lm=False,
            token=token,
        )
        return b_list_t, remap_t[y_raw_t]

    rows_probe_unlabeled = list(p2_banks["rows_probe_unlabeled"])
    if any("label" in r for r in rows_probe_unlabeled):
        raise RuntimeError("Unlabeled P_probe leaked ground-truth label!")
    padded_prb = [{**r, "label": 0} for r in rows_probe_unlabeled]
    b_prb, _ = _preproc_lbl(padded_prb)
    b_con, y_con = _preproc_lbl(list(p2_banks["rows_construct"]))
    b_prot, _ = _preproc_lbl(list(p2_banks["rows_prot_fit"]))
    b_qul, y_qul = _preproc_lbl(list(p2_banks["rows_qual"]))

    _h_name, head_mod, _t_name, _t_mod, d_act = locate_head_and_penultimate_trunk_layers(
        mod, b_prb[0]
    )
    h_con, z0_con = forward_logits_and_penultimate(
        mod, head_mod, b_con, is_causal_lm=False, device=dev_cpu
    )
    h_prot, _ = forward_logits_and_penultimate(
        mod, head_mod, b_prot, is_causal_lm=False, device=dev_cpu
    )
    h_prb, z0_prb = forward_logits_and_penultimate(
        mod, head_mod, b_prb, is_causal_lm=False, device=dev_cpu
    )
    h_qul, z0_qul = forward_logits_and_penultimate(
        mod, head_mod, b_qul, is_causal_lm=False, device=dev_cpu
    )

    head_w0 = head_mod.weight.detach().to(device="cpu", dtype=torch.float64)
    head_b0 = (
        head_mod.bias.detach().to(device="cpu", dtype=torch.float64)
        if head_mod.bias is not None
        else torch.zeros((spec.num_classes,), dtype=torch.float64)
    )
    phase_a = fit_multiscale_b10_phase_a(
        subject_id=spec.subject_id,
        scale_rung=spec.scale_rung,
        d_act=d_act,
        num_classes=spec.num_classes,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=y_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul,
        z0_qul=z0_qul,
        y_true_qul=y_qul,
        w0_head_weight=head_w0,
        w0_head_bias=head_b0,
    )
    del mod

    base_d_construct_acc = round(
        float((torch.argmax(z0_con, dim=-1) == y_con).to(torch.float64).mean().item()),
        6,
    )
    by_b_qual: list[dict[str, Any]] = []
    for b_val in B_COMPLEXITY_GRID:
        c_list = [c for c in phase_a["constructed_ckpts"] if c["B"] == b_val]
        q_pass = sum(1 for c in c_list if c["d_qual"]["passed_d_qual"])
        s_pass = sum(
            1 for c in c_list if c["d_qual"]["passed_strict_prereg_80_92_d_qual"]
        )
        unass = sum(1 for c in c_list if c["d_qual"]["unassessable"])
        if unass > 0:
            raise RuntimeError(
                f"Real-HF Phase-A D_qual had {unass} UNASSESSABLE combos at B={b_val} on {spec.root_repo_id}!"
            )
        min_ag_vals = [
            float(c["d_qual"]["min_per_active_behavior_agreement"]) for c in c_list
        ]
        off_tv_vals = [
            float(c["d_qual"]["off_slice_tv_vs_root"]) for c in c_list
        ]
        by_b_qual.append(
            {
                "B": b_val,
                "d_qual_pass_count": q_pass,
                "d_qual_scheduled_count": len(c_list),
                "d_qual_strict_80_92_pass_count": s_pass,
                "d_qual_unassessable_count": unass,
                "max_min_per_active_behavior_agreement": round(max(min_ag_vals), 6),
                "mean_min_per_active_behavior_agreement": round(
                    sum(min_ag_vals) / float(len(min_ag_vals)), 6
                ),
                "mean_off_slice_tv_vs_root": round(
                    sum(off_tv_vals) / float(len(off_tv_vals)), 6
                ),
                "non_null_qualified_only_support": q_pass > 0,
            }
        )

    total_passed = sum(int(r["d_qual_pass_count"]) for r in by_b_qual)
    dense_b_ge_4_passed = sum(
        int(r["d_qual_pass_count"]) for r in by_b_qual if int(r["B"]) >= 4
    )
    if base_d_construct_acc >= 0.50 and total_passed == 0:
        raise RuntimeError(
            f"Real-HF Phase-A D_qual constructor passed 0/50 checkpoints on "
            f"full-support root {spec.root_repo_id} (base_d_construct_acc={base_d_construct_acc})!"
        )
    if base_d_construct_acc >= 0.82 and dense_b_ge_4_passed == 0:
        raise RuntimeError(
            f"Real-HF Phase-A D_qual constructor collapsed to 0/24 across B>=4 on "
            f"high-accuracy root {spec.root_repo_id} (base_d_construct_acc={base_d_construct_acc})!"
        )

    return {
        "base_d_construct_top1_acc": base_d_construct_acc,
        "by_B_d_qual_summary": by_b_qual,
        "d_act": d_act,
        "d_eval_dev_queries_executed": 0,
        "d_qual_dense_B_ge_4_passed_of_24": dense_b_ge_4_passed,
        "d_qual_passed_total_of_50": total_passed,
        "d_qual_strict_80_92_passed_total_of_50": sum(
            int(r["d_qual_strict_80_92_pass_count"]) for r in by_b_qual
        ),
        "dataset_key": spec.dataset_key,
        "fitted_packet_sha256": phase_a["fitted_packet_sha256"],
        "non_null_qualified_support_at_all_B_4_6_8_10": all(
            int(r["d_qual_pass_count"]) > 0 for r in by_b_qual if int(r["B"]) >= 4
        ),
        "non_null_qualified_support_at_dense_B_ge_4": dense_b_ge_4_passed > 0,
        "root_repo_id": spec.root_repo_id,
        "scale_rung": spec.scale_rung,
        "sealed_test_queries_executed": 0,
        "subject_id": spec.subject_id,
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


def build_multiscale_b10_manifest_v1_1(
    *,
    prereg_markdown_sha256: str,
    code_digests: Mapping[str, str],
    scale1_arch_audit: Mapping[str, Any],
    scale1_bank_contract: Mapping[str, Any],
    scale1_base_train_sha256: str,
    scale1_anchor_val_sha256: str,
    real_hf_bank_contracts: Mapping[str, Any],
    massive_60intent_bijection_audit: Mapping[str, Any],
    subject_specs: Sequence[MultiscaleSubjectSpec],
    sidecar_5m_10m_audit: Sequence[Mapping[str, Any]],
    cpu_preflight_timeout_sec: int = 720,
    l4_worker_timeout_sec: int = 900,
    l4_worker_count: int = 2,
) -> dict[str, Any]:
    """Build deterministic `multiscale_b10_complexity_manifest_v1_1.json` dictionary."""
    base_v1 = build_multiscale_b10_manifest_v1(
        prereg_markdown_sha256=prereg_markdown_sha256,
        code_digests=code_digests,
        scale1_arch_audit=scale1_arch_audit,
        scale1_bank_contract=scale1_bank_contract,
        scale1_base_train_sha256=scale1_base_train_sha256,
        real_hf_bank_contracts=real_hf_bank_contracts,
        massive_60intent_bijection_audit=massive_60intent_bijection_audit,
        subject_specs=subject_specs,
        sidecar_5m_10m_audit=sidecar_5m_10m_audit,
    )
    cpu_ub = round(((cpu_preflight_timeout_sec + 30.0) * 1.0 * 0.40) / 3600.0, 6)
    gpu_ub = round(
        ((l4_worker_timeout_sec + 30.0) * float(l4_worker_count) * 1.15) / 3600.0, 6
    )
    base_v1["schema_version"] = "muat_lane_b_multiscale_b10_complexity_manifest_v1_1"
    base_v1["preserved_v1_frozen_artifacts"] = {
        "multiscale_b10_complexity_manifest_v1_sha256": PRESERVED_MANIFEST_V1_SHA256,
        "multiscale_b10_cpu_falsifier_receipt_v1_sha256": (
            PRESERVED_CPU_RECEIPT_V1_SHA256
        ),
    }
    base_v1["billing_envelope"] = {
        "cpu_preflight_rate_usd_per_hr": 0.40,
        "cpu_preflight_reserved_upper_bound_usd": cpu_ub,
        "cpu_preflight_target_max_usd": 0.10,
        "cpu_preflight_timeout_sec": cpu_preflight_timeout_sec,
        "global_project_cap_usd": 50.0,
        "gpu_dispatches_authorized_in_this_wave": 0,
        "gpu_execution_mode": "run-approved-multiscale-sweep",
        "gpu_execution_release_flag_required": (
            "--confirm-neon-lane-b-spec-v1-1-approved"
        ),
        "l4_gpu_rate_usd_per_hr": 1.15,
        "l4_gpu_reserved_upper_bound_usd": gpu_ub,
        "l4_gpu_worker_count": l4_worker_count,
        "l4_gpu_worker_shards": ["vision", "text_and_scale1"],
        "l4_gpu_worker_timeout_sec": l4_worker_timeout_sec,
        "sole_billing_registry_writer": "gemini-4-carbon_main_thread",
        "study_id": LANE_B_STUDY_ID,
        "study_subcap_usd": LANE_B_STUDY_SUBCAP_USD,
        "v1_prior_cpu_obligation_usd": 0.115583,
    }
    base_v1["comparison_taxonomy"]["fixed_root_unconfounded_subspace_sweeps"] = {
        "bias_treatment": "HOMOGENEOUS_ZERO_BIAS_NO_UNPROJECTED_DB_REUSE",
        "d_sub_8_boundary_control_role": DSUB8_ZERO_NULLSPACE_CONTROL_LABEL,
        "d_sub_grid": list(FIXED_ROOT_DSUB_GRID),
        "n_combos_evaluated_per_B": {
            "B_01": 20,
            "B_02": 6,
            "B_04": 6,
            "B_06": 6,
            "B_08": 6,
            "B_10": 6,
        },
        "positive_capacity_theorem74_rungs_dsub_minus_rprot8": {
            "dsub_12": 4,
            "dsub_16": 8,
            "dsub_24": 16,
            "dsub_32": 24,
        },
        "rule": (
            "Evaluated within each frozen root separately (d_act >= 40 > 32 across all 9 "
            "subjects so d_sub in {8, 12, 16, 24, 32} never clamps; d_sub=8==r_prot=8 is "
            "the zero-nullspace boundary control with ||dw_sub_null||_F == 0.0 and 0.0 edit shift)."
        ),
    }
    base_v1["four_role_disjoint_bank_contract"]["scale1_anchor_val_202_sha256"] = (
        scale1_anchor_val_sha256
    )
    base_v1["four_role_disjoint_bank_contract"]["scale1_anchor_val_contract"] = {
        "disjoint_from_all_6_p2_banks": True,
        "disjoint_from_base_train": True,
        "min_required_101class_acc": SCALE1_MIN_REQUIRED_ANCHOR_ACC,
        "per_class_count": SCALE1_ANCHOR_VAL_PER_CLASS,
        "total_rows": SCALE1_ANCHOR_VAL_PER_CLASS * SCALE1_NUM_CLASSES,
    }
    base_v1["d_qual_gate_thresholds"] = {
        "primary_passed_d_qual": dict(D_QUAL_PRIMARY_THRESHOLDS),
        "strict_passed_strict_prereg_80_92_d_qual": dict(
            D_QUAL_STRICT_80_92_THRESHOLDS
        ),
    }
    base_v1["principle7_latent_geometry_readouts_spec"].update(
        {
            "dz_32_basis_rank_status": DZ32_CLAMP_STATUS,
            "effective_dz_rank_by_dz": {
                f"dz_{dz}": min(dz, MAX_B1_BASIS_RANK) for dz in PRINCIPLE7_DZ_GRID
            },
            "knn_computation_dtype": "torch.float64",
            "max_b1_basis_rank": MAX_B1_BASIS_RANK,
            "patch_conflict_dense_combos_evaluated_per_B": 6,
            "principal_angle_metrics_reported": [
                "unsigned_principal_angle_acos_abs_cos_deg_with_2000boot_ci95",
                "signed_cosine_mean_with_2000boot_ci95",
                "signed_angle_acos_cos_deg_with_2000boot_ci95",
            ],
        }
    )
    return base_v1


def run_scale1_controlled_subject_multiscale_b10(
    spec: MultiscaleSubjectSpec,
) -> dict[str, Any]:
    """Execute Scale-1 (`<= 34,000`) controlled anchor end-to-end (deterministic CPU anchor + Phase A + Phase B)."""
    t0 = time.perf_counter()
    arch_audit = audit_scale1_architecture_and_exclusions()
    ds = generate_scale1_synthetic_101class_dataset(
        base_train_per_class=144,
        anchor_val_per_class=SCALE1_ANCHOR_VAL_PER_CLASS,
        p2_pool_per_class=36,
    )
    p2_banks = ds["p2_banks"]
    bank_iso = verify_pre_forward_p2_bank_isolation(
        p2_banks,
        num_classes=SCALE1_NUM_CLASSES,
        expected_bank_digests=p2_banks["contract_summary"]["bank_digests"],
        anchor_val_rows=ds["anchor_val_rows"],
        base_train_rows=ds["base_train_rows"],
    )
    w0_anchor, w0_train_audit = train_scale1_controlled_anchor_w0(
        ds["base_train_rows"],
        val_check_rows=ds["anchor_val_rows"],
        secondary_construct_check_rows=p2_banks["rows_construct"][:192],
        min_required_acc=SCALE1_MIN_REQUIRED_ANCHOR_ACC,
    )

    x_prb_2 = torch.tensor(
        [list(r["input_ids"]) for r in p2_banks["rows_probe_unlabeled"][:2]],
        dtype=torch.long,
    )
    head_name, _head_mod, _tr_name, _tr_mod, d_act, hook_parity = (
        audit_head_hook_parity_on_2_public_examples(w0_anchor, x_prb_2)
    )

    def _fwd_s1(
        rows: Sequence[Mapping[str, Any]], *, labeled: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not labeled and any("label" in r for r in rows):
            raise RuntimeError("Scale-1 unlabeled bank contains ground-truth label!")
        x_t = torch.tensor([list(r["input_ids"]) for r in rows], dtype=torch.long)
        with torch.no_grad():
            h_t = w0_anchor.forward_penultimate(x_t).detach().to(torch.float32)
            z_t = w0_anchor.head(h_t).detach().to(torch.float32)
        y_t = (
            torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
            if labeled
            else None
        )
        return h_t, z_t, y_t

    h_con, z0_con, y_con = _fwd_s1(p2_banks["rows_construct"], labeled=True)
    h_prot, _, _ = _fwd_s1(p2_banks["rows_prot_fit"], labeled=True)
    h_prb, z0_prb, _ = _fwd_s1(p2_banks["rows_probe_unlabeled"], labeled=False)
    h_qul, z0_qul, y_qul = _fwd_s1(p2_banks["rows_qual"], labeled=True)
    assert y_con is not None and y_qul is not None

    phase_a = fit_multiscale_b10_phase_a(
        subject_id=spec.subject_id,
        scale_rung=spec.scale_rung,
        d_act=d_act,
        num_classes=SCALE1_NUM_CLASSES,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=y_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul,
        z0_qul=z0_qul,
        y_true_qul=y_qul,
        w0_head_weight=w0_anchor.head.weight.detach(),
        w0_head_bias=w0_anchor.head.bias.detach(),
    )
    h_evl, z0_evl, y_evl = _fwd_s1(p2_banks["rows_eval"], labeled=True)
    assert y_evl is not None
    x_conf, conf_meta = build_scale1_patch_conflict_sequences(
        p2_banks["rows_patch_parents"]
    )
    with torch.no_grad():
        h_conf = w0_anchor.forward_penultimate(x_conf).detach().to(torch.float32)
        z0_conf = w0_anchor.head(h_conf).detach().to(torch.float32)

    phase_b = score_multiscale_b10_phase_b(
        phase_a,
        h_evl=h_evl,
        z0_evl=z0_evl,
        y_true_evl=y_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )
    by_b_map = {f"B_{int(r['B']):02d}": r for r in phase_b["by_B_rows"]}
    return {
        "anchor_base_training_audit": w0_train_audit,
        "architecture_and_exclusion_audit": {
            "anchor_component_totals": arch_audit["anchor_component_totals"],
            "anchor_floating_point_buffers_count": arch_audit[
                "anchor_floating_point_buffers_count"
            ],
            "anchor_hyperparameters": arch_audit["anchor_hyperparameters"],
            "anchor_unique_params_by_data_ptr": arch_audit[
                "anchor_unique_params_by_data_ptr"
            ],
            "strictly_within_34k_ceiling": arch_audit["strictly_within_34k_ceiling"],
        },
        "author_namespace": spec.author_namespace,
        "bank_isolation_audit": bank_iso,
        "by_B_map": by_b_map,
        "by_B_rows": phase_b["by_B_rows"],
        "comparison_axis_tags": list(spec.comparison_axis_tags),
        "d_act": d_act,
        "d_construct_routing_denominators": phase_a["d_construct_routing_audit"],
        "d_eval_routing_denominators": phase_b["d_eval_routing_audit"],
        "d_qual_gate_thresholds": phase_b["d_qual_gate_thresholds"],
        "d_qual_passed_total_of_50": sum(
            1 for c in phase_a["constructed_ckpts"] if c["d_qual"]["passed_d_qual"]
        ),
        "d_qual_routing_denominators": phase_a["d_qual_routing_audit"],
        "d_qual_strict_80_92_passed_total_of_50": sum(
            1
            for c in phase_a["constructed_ckpts"]
            if c["d_qual"]["passed_strict_prereg_80_92_d_qual"]
        ),
        "dataset_key": spec.dataset_key,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "family_id": spec.family_id,
        "fitted_packet_sha256": phase_b["fitted_packet_sha256"],
        "head_hook_parity_2ex": hook_parity,
        "head_name": head_name,
        "modality": spec.modality,
        "num_classes": spec.num_classes,
        "patch_conflict_50_50": phase_b["patch_conflict_50_50"],
        "patch_conflict_pairs_evaluated": len(conf_meta),
        "post_eval_fitted_packet_sha256_invariant": phase_b[
            "post_eval_fitted_packet_sha256_invariant"
        ],
        "principle7_behavioral_knn_purity": phase_b[
            "principle7_behavioral_knn_purity"
        ],
        "principle7_parent_centered_principal_angles_deg": phase_b[
            "principle7_parent_centered_principal_angles_deg"
        ],
        "principle7_spectral_variance": phase_b["principle7_spectral_variance"],
        "root_repo_id": spec.root_repo_id,
        "root_revision": spec.root_revision,
        "scale_rung": spec.scale_rung,
        "sealed_test_looks": 0,
        "statistical_independence_role": spec.statistical_independence_role,
        "subject_id": spec.subject_id,
        "unique_params_by_data_ptr": int(arch_audit["anchor_unique_params_by_data_ptr"]),
        "width_scope_tag": spec.width_scope_tag,
    }


def run_single_real_hf_subject_multiscale_b10(
    spec: MultiscaleSubjectSpec,
    *,
    ds_bundle: Mapping[str, Any],
    p2_banks: Mapping[str, Any],
    expected_bank_digests: Mapping[str, str],
    device: torch.device,
    token: str | None = None,
) -> dict[str, Any]:
    """Execute one Real-HF Scale-2 (`1M-5M`) or Scale-3 (`5M-10M`) subject root end-to-end on `device`."""
    t0 = time.perf_counter()
    bank_iso = verify_pre_forward_p2_bank_isolation(
        p2_banks,
        num_classes=spec.num_classes,
        expected_bank_digests=expected_bank_digests,
    )
    mod, load_meta = _load_real_hf_root_module(spec, token=token)
    u_params = int(load_meta["unique_params_by_data_ptr"])
    is_timm_mod = bool(load_meta.get("is_timm_module", False))

    mod_id2lbl = dict(load_meta.get("id2label", {}))
    label_bijection, head_sem_status = resolve_documented_label_bijection(
        ds_bundle.get("label_names"), mod_id2lbl, spec.num_classes
    )
    if (
        spec.num_classes == 60
        and head_sem_status == "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL"
    ):
        raise RuntimeError(
            f"MASSIVE 60-intent root {spec.root_repo_id} failed documented id2label bijection!"
        )
    remap_t = torch.tensor(label_bijection, dtype=torch.long)

    def _preproc_labeled(
        bank_rows: Sequence[dict[str, Any]]
    ) -> tuple[list[Any], torch.Tensor]:
        if spec.modality == "vision":
            b_list, y_raw = preprocess_vision_rows_to_batches(
                bank_rows,
                spec.root_repo_id,
                spec.root_revision,
                fallback_repo_id=spec.parent_repo_id,
                fallback_revision=spec.parent_revision,
                is_timm_module=is_timm_mod,
                token=token,
            )
            return b_list, remap_t[y_raw]
        b_list_t, y_raw_t, _ = preprocess_text_rows_to_batches(
            bank_rows,
            spec.root_repo_id,
            spec.root_revision,
            spec.parent_repo_id,
            spec.parent_revision,
            is_causal_lm=False,
            token=token,
        )
        return b_list_t, remap_t[y_raw_t]

    def _preproc_unlabeled(bank_rows: Sequence[dict[str, Any]]) -> list[Any]:
        if any("label" in r for r in bank_rows):
            raise RuntimeError("Unlabeled P_probe still contains ground-truth label!")
        padded = [{**r, "label": 0} for r in bank_rows]
        b_list, _ = _preproc_labeled(padded)
        return b_list

    b_con, y_con = _preproc_labeled(list(p2_banks["rows_construct"]))
    b_prot, _ = _preproc_labeled(list(p2_banks["rows_prot_fit"]))
    b_prb = _preproc_unlabeled(list(p2_banks["rows_probe_unlabeled"]))
    b_qul, y_qul = _preproc_labeled(list(p2_banks["rows_qual"]))

    mod = mod.to(device)
    head_name, head_mod, _tr_name, _tr_mod, d_act, hook_parity = (
        audit_head_hook_parity_on_2_public_examples(mod, b_prb[0])
    )
    if d_act != spec.expected_d_act:
        raise RuntimeError(
            f"d_act mismatch on {spec.root_repo_id}: got {d_act}, expected {spec.expected_d_act}"
        )

    h_con, z0_con = forward_logits_and_penultimate(
        mod, head_mod, b_con, is_causal_lm=False, device=device
    )
    d_con64_audit = audit_non_eval_d_construct64_alignment(
        z0_con[:64],
        y_con[:64],
        num_classes=spec.num_classes,
        head_sem_status=head_sem_status,
        root_repo_id=spec.root_repo_id,
    )

    h_prot, _ = forward_logits_and_penultimate(
        mod, head_mod, b_prot, is_causal_lm=False, device=device
    )
    h_prb, z0_prb = forward_logits_and_penultimate(
        mod, head_mod, b_prb, is_causal_lm=False, device=device
    )
    h_qul, z0_qul = forward_logits_and_penultimate(
        mod, head_mod, b_qul, is_causal_lm=False, device=device
    )

    head_w0 = head_mod.weight.detach().to(device="cpu", dtype=torch.float64)
    head_b0 = (
        head_mod.bias.detach().to(device="cpu", dtype=torch.float64)
        if head_mod.bias is not None
        else torch.zeros((spec.num_classes,), dtype=torch.float64)
    )
    phase_a = fit_multiscale_b10_phase_a(
        subject_id=spec.subject_id,
        scale_rung=spec.scale_rung,
        d_act=d_act,
        num_classes=spec.num_classes,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=y_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul,
        z0_qul=z0_qul,
        y_true_qul=y_qul,
        w0_head_weight=head_w0,
        w0_head_bias=head_b0,
    )

    # Phase B forwards: strictly disjoint D_eval_dev (384) and 50/50 conflict pairs (48)
    b_evl, y_evl = _preproc_labeled(list(p2_banks["rows_eval"]))
    h_evl, z0_evl = forward_logits_and_penultimate(
        mod, head_mod, b_evl, is_causal_lm=False, device=device
    )

    rows_patch = list(p2_banks["rows_patch_parents"])
    n_conf_pairs = min(48, len(rows_patch) // 2)
    if spec.modality == "vision":
        from PIL import Image

        conflict_imgs: list[dict[str, Any]] = []
        for idx_c in range(n_conf_pairs):
            im_l = rows_patch[2 * idx_c]["image"].resize((224, 224))
            im_r = rows_patch[2 * idx_c + 1]["image"].resize((224, 224))
            arr_l = np.asarray(im_l)
            arr_r = np.asarray(im_r)
            merged_arr = np.concatenate([arr_l[:, :112, :], arr_r[:, 112:, :]], axis=1)
            conflict_imgs.append({"image": Image.fromarray(merged_arr), "label": 0})
        c_batches, _ = _preproc_labeled(conflict_imgs)
    else:
        conf_txts = [
            {
                "label": 0,
                "text": f"{rows_patch[2 * i]['text']} ; {rows_patch[2 * i + 1]['text']}",
            }
            for i in range(n_conf_pairs)
        ]
        c_batches, _ = _preproc_labeled(conf_txts)

    h_conf, z0_conf = forward_logits_and_penultimate(
        mod, head_mod, c_batches, is_causal_lm=False, device=device
    )
    mod.to("cpu")
    del mod

    phase_b = score_multiscale_b10_phase_b(
        phase_a,
        h_evl=h_evl,
        z0_evl=z0_evl,
        y_true_evl=y_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )
    by_b_map = {f"B_{int(r['B']):02d}": r for r in phase_b["by_B_rows"]}
    return {
        "author_namespace": spec.author_namespace,
        "bank_isolation_audit": bank_iso,
        "by_B_map": by_b_map,
        "by_B_rows": phase_b["by_B_rows"],
        "comparison_axis_tags": list(spec.comparison_axis_tags),
        "d_act": d_act,
        **d_con64_audit,
        "d_construct_routing_denominators": phase_a["d_construct_routing_audit"],
        "d_eval_routing_denominators": phase_b["d_eval_routing_audit"],
        "d_qual_gate_thresholds": phase_b["d_qual_gate_thresholds"],
        "d_qual_passed_total_of_50": sum(
            1 for c in phase_a["constructed_ckpts"] if c["d_qual"]["passed_d_qual"]
        ),
        "d_qual_routing_denominators": phase_a["d_qual_routing_audit"],
        "d_qual_strict_80_92_passed_total_of_50": sum(
            1
            for c in phase_a["constructed_ckpts"]
            if c["d_qual"]["passed_strict_prereg_80_92_d_qual"]
        ),
        "dataset_key": spec.dataset_key,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "family_id": spec.family_id,
        "finetune_kind": spec.finetune_kind,
        "fitted_packet_sha256": phase_b["fitted_packet_sha256"],
        "head_hook_parity_2ex": hook_parity,
        "head_name": head_name,
        "head_semantics_status": head_sem_status,
        "modality": spec.modality,
        "num_classes": spec.num_classes,
        "parent_repo_id": spec.parent_repo_id,
        "parent_revision": spec.parent_revision,
        "patch_conflict_50_50": phase_b["patch_conflict_50_50"],
        "patch_conflict_pairs_evaluated": n_conf_pairs,
        "post_eval_fitted_packet_sha256_invariant": phase_b[
            "post_eval_fitted_packet_sha256_invariant"
        ],
        "principle7_behavioral_knn_purity": phase_b[
            "principle7_behavioral_knn_purity"
        ],
        "principle7_parent_centered_principal_angles_deg": phase_b[
            "principle7_parent_centered_principal_angles_deg"
        ],
        "principle7_spectral_variance": phase_b["principle7_spectral_variance"],
        "root_repo_id": spec.root_repo_id,
        "root_revision": spec.root_revision,
        "scale_rung": spec.scale_rung,
        "sealed_test_looks": 0,
        "statistical_independence_role": spec.statistical_independence_role,
        "strict_true_verified": bool(load_meta["strict_true_verified"]),
        "subject_id": spec.subject_id,
        "unique_params_by_data_ptr": u_params,
        "width_scope_tag": spec.width_scope_tag,
    }


def aggregate_multiscale_b10_worker_payloads(
    worker_payloads: Sequence[Mapping[str, Any]],
    *,
    subject_specs: Sequence[MultiscaleSubjectSpec | Mapping[str, Any]],
    manifest_v1_1_sha256: str,
    prereg_markdown_sha256: str,
    modal_app_id: str,
    local_shadow_billing_entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate 2 parallel L4 worker payloads across all 9 roots in canonical 3-scale ladder order."""
    by_sid: dict[str, dict[str, Any]] = {}
    worker_summaries: list[dict[str, Any]] = []
    for wp in worker_payloads:
        worker_summaries.append(
            {
                "elapsed_sec": float(wp["elapsed_sec"]),
                "sealed_test_looks": int(wp["sealed_test_looks"]),
                "subjects_completed": [
                    str(s["subject_id"]) for s in wp["subject_records"]
                ],
                "worker_shard": str(wp["worker_shard"]),
            }
        )
        for s_rec in wp["subject_records"]:
            sid = str(s_rec["subject_id"])
            if sid in by_sid:
                raise ValueError(f"Duplicate subject_id across workers: {sid}")
            by_sid[sid] = dict(s_rec)

    ordered_ids = [
        str(sp["subject_id"]) if isinstance(sp, Mapping) else sp.subject_id
        for sp in subject_specs
    ]
    if set(by_sid.keys()) != set(ordered_ids):
        raise ValueError(
            f"Subject coverage mismatch: got {sorted(by_sid.keys())} vs expected {sorted(ordered_ids)}"
        )

    ordered_subjects = [by_sid[sid] for sid in ordered_ids]
    flat_by_subject_and_b: list[dict[str, Any]] = []
    for s_rec in ordered_subjects:
        for b_row in s_rec["by_B_rows"]:
            flat_by_subject_and_b.append(
                {
                    **b_row,
                    "dataset_key": s_rec["dataset_key"],
                    "unique_params_by_data_ptr": s_rec["unique_params_by_data_ptr"],
                }
            )

    def _mean_b10_dz16_tv(records: Sequence[Mapping[str, Any]]) -> float:
        vals = [
            float(r["by_B_map"]["B_10"]["dz_curve_scaled_P32xB_tv"]["dz_16"])
            for r in records
        ]
        return round(sum(vals) / float(max(1, len(vals))), 6)

    food_s2 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "ethz/food101"
        and r["scale_rung"] == "Scale_2_1M_to_5M_Real_HF"
    ]
    food_s3 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "ethz/food101"
        and r["scale_rung"] == "Scale_3_5M_to_10M_Real_HF"
    ]
    mas_s2 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "massive_en_60way"
        and r["scale_rung"] == "Scale_2_1M_to_5M_Real_HF"
    ]
    mas_s3 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "massive_en_60way"
        and r["scale_rung"] == "Scale_3_5M_to_10M_Real_HF"
    ]
    s1_only = [
        r
        for r in ordered_subjects
        if r["scale_rung"] == "Scale_1_LE_34K_Controlled_Anchor"
    ]

    return {
        "comparison_summaries": {
            "cross_domain_scale1_34k_b10_dz16_scaled_tv": _mean_b10_dz16_tv(s1_only),
            "within_food101_1m5m_mean_b10_dz16_scaled_tv": _mean_b10_dz16_tv(food_s2),
            "within_food101_5m10m_mean_b10_dz16_scaled_tv": _mean_b10_dz16_tv(food_s3),
            "within_massive_gokuls_1m5m_b10_dz16_scaled_tv": _mean_b10_dz16_tv(mas_s2),
            "within_massive_gokuls_5m10m_mean_b10_dz16_scaled_tv": _mean_b10_dz16_tv(
                mas_s3
            ),
        },
        "d_qual_gate_thresholds": {
            "primary_passed_d_qual": dict(D_QUAL_PRIMARY_THRESHOLDS),
            "strict_passed_strict_prereg_80_92_d_qual": dict(
                D_QUAL_STRICT_80_92_THRESHOLDS
            ),
        },
        "dz_32_basis_rank_status": DZ32_CLAMP_STATUS,
        "flat_subject_by_B_rows_54": flat_by_subject_and_b,
        "local_shadow_billing_entry": dict(local_shadow_billing_entry),
        "manifest_v1_1_sha256": manifest_v1_1_sha256,
        "max_b1_basis_rank": MAX_B1_BASIS_RANK,
        "modal_app_id": modal_app_id,
        "prereg_markdown_sha256": prereg_markdown_sha256,
        "preserved_v1_frozen_artifacts": {
            "multiscale_b10_complexity_manifest_v1_sha256": (
                PRESERVED_MANIFEST_V1_SHA256
            ),
            "multiscale_b10_cpu_falsifier_receipt_v1_sha256": (
                PRESERVED_CPU_RECEIPT_V1_SHA256
            ),
        },
        "schema_version": "muat_lane_b_multiscale_b10_results_v1_1",
        "sealed_test_looks": sum(int(w["sealed_test_looks"]) for w in worker_summaries),
        "subject_records_9": ordered_subjects,
        "worker_summaries": worker_summaries,
    }


def render_and_verify_multiscale_b10_report_v1_1(
    results_doc: Mapping[str, Any],
    results_sha256: str,
) -> str:
    """Programmatically render & round-trip cell-verify `MULTISCALE_B10_COMPLEXITY_REPORT.md` via `harness.report_gen`."""
    subjects_9 = [dict(r) for r in results_doc["subject_records_9"]]
    b10_rows_9 = [dict(r["by_B_map"]["B_10"]) for r in subjects_9]

    t1_cols = (
        JsonBoundColumn("Subject ID", "subject_id"),
        JsonBoundColumn("Scale Rung", "scale_rung"),
        JsonBoundColumn("Dataset", "dataset_key"),
        JsonBoundColumn("Unique Params", "unique_params_by_data_ptr", fmt="{:d}"),
        JsonBoundColumn("d_act", "d_act", fmt="{:d}"),
        JsonBoundColumn("D_qual Pass / 50", "d_qual_passed_total_of_50", fmt="{:d}"),
        JsonBoundColumn(
            "Unsigned Angle Distinct (deg)",
            "principle7_parent_centered_principal_angles_deg.distinct_group_unsigned_principal_angle_mean_deg",
            fmt="{:.2f}",
        ),
        JsonBoundColumn(
            "Signed Cos Opp-Sign",
            "principle7_parent_centered_principal_angles_deg.same_group_opposite_sign_signed_cosine_mean",
            fmt="{:.4f}",
        ),
        JsonBoundColumn(
            "kNN Jaccard (k=1)",
            "principle7_behavioral_knn_purity.overall_by_k.k_1.group_subset_jaccard_purity",
            fmt="{:.4f}",
        ),
        JsonBoundColumn(
            "Conflict MUAT Adv TV",
            "patch_conflict_50_50.muat_advantage_over_additive_tv",
            fmt="{:.4f}",
        ),
    )
    t1_md = render_json_bound_markdown_table(subjects_9, t1_cols)
    verify_markdown_table_against_json(t1_md, subjects_9, t1_cols)

    t2_cols = (
        JsonBoundColumn("Subject ID", "subject_id"),
        JsonBoundColumn("B=10 Qual / 6", "d_qual_pass_count", fmt="{:d}"),
        JsonBoundColumn(
            "dz=4 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_4", fmt="{:.4f}"
        ),
        JsonBoundColumn(
            "dz=10 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_10", fmt="{:.4f}"
        ),
        JsonBoundColumn(
            "dz=16 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_16", fmt="{:.4f}"
        ),
        JsonBoundColumn(
            "dz=20 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_20", fmt="{:.4f}"
        ),
        JsonBoundColumn("d_sub=8 Control TV", "fixed_root_dsub_8_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=12 TV", "fixed_root_dsub_12_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=16 TV", "fixed_root_dsub_16_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=24 TV", "fixed_root_dsub_24_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=32 TV", "fixed_root_dsub_32_tv", fmt="{:.4f}"),
    )
    t2_md = render_json_bound_markdown_table(b10_rows_9, t2_cols)
    verify_markdown_table_against_json(t2_md, b10_rows_9, t2_cols)

    lines = [
        "# Lane-B Multi-Scale `B = 1..10` Behavioral Complexity Report (`v1.1`)",
        "",
        f"- **Results JSON (`v1.1`):** [multiscale_b10_results_v1_1.json](multiscale_b10_results_v1_1.json) · **SHA-256:** `{results_sha256}`",
        f"- **Bound Frozen Manifest (`v1.1`):** [multiscale_b10_complexity_manifest_v1_1.json](multiscale_b10_complexity_manifest_v1_1.json) · **SHA-256:** `{results_doc['manifest_v1_1_sha256']}`",
        f"- **Modal App ID:** `{results_doc['modal_app_id']}` · **Sealed Test Looks:** `{results_doc['sealed_test_looks']}`",
        f"- **Basis Rank Note:** `max_b1_basis_rank = {results_doc['max_b1_basis_rank']}` (`dz_32` status: `{results_doc['dz_32_basis_rank_status']}`)",
        "",
        "## 1. Nine-Root Multi-Scale Summary (`<= 34K` -> `1M-5M` -> `5M-10M`)",
        "",
        t1_md,
        "",
        "## 2. `B = 10` Latent Dimension & Fixed-Root `d_sub in (8, 12, 16, 24, 32)` Nullspace Ladder",
        "",
        t2_md,
        "",
    ]
    return "\n".join(lines)
