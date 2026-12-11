"""Modular Real-HF Option A3 Stage 2 Development Pilot (`P1 + P2 + P3`, `v1.2`).

Implements the Astra-released Option A3 Stage 2 qualifying pilot at commit
`2b55b22f9dd815355c16e51b8f3a26ba443841d3` (`real_hf_zoo_pilot_manifest_v1_2.json`
`c7bb824e...` + `real_hf_zoo_pilot_prescore_v1_2_1.json`), reusing `model_zoo/muat_lib`
(`m2_tokenization_gauge`, `m3_behavioral_atlas`, `m5_compilation_engine`,
`m8_scaling_metrology`, and `harness.report_gen`) with zero sealed-escrow or `< 1M` looks.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .m2_tokenization_gauge import (
    canonical_balanced_lora_factors,
    h_norm_covariance_loss_decomposition,
    tokenize_weight_matrix,
)
from .m3_behavioral_atlas import (
    fit_whitened_pca_ridge_chart,
    predict_whitened_pca_ridge_chart,
)
from .m5_compilation_engine import (
    compile_balanced_lora_from_update,
    solve_alphaedit_nullspace_update,
    solve_dual_gram_ridge_head,
)
from .m8_scaling_metrology import (
    excess_brier_sum,
    forward_kl_nats,
    full_total_variation,
)
from .real_hf_prescore import (
    PRESERVED_PRESCORE_V1_2_1_SHA256,
    PRESERVED_PRESCORE_V1_2_2_SHA256,
    PRESERVED_PRESCORE_V1_2_3_SHA256,
    TARGET_MIX_ALPHA,
    build_p2_combination_rows,
    compute_ytrue_routed_convex_target_distribution,
    verify_prescore_v1_2_1_invariants,
    verify_prescore_v1_2_3_invariants,
    verify_prescore_v1_2_4_invariants,
)
from .real_hf_report import (
    aggregate_and_render_stage2_pilot,
    compute_p1_author_cluster_promotion_verdict,
    render_and_verify_real_hf_pilot_v1_2_report,
)

__all__ = [
    "QUARANTINED_STAGE2_CHILD_REPOS",
    "QUARANTINED_STAGE2_PARENT_REPOS",
    "BranchSpec",
    "aggregate_and_render_stage2_pilot",
    "all_candidate_code_match_credit",
    "all_candidate_tie_aware_argmax_credit",
    "assert_repo_allowed_in_stage2",
    "audit_head_hook_parity_on_2_public_examples",
    "build_label_remapper",
    "build_quarantined_branch_na_record",
    "compute_fitted_p1_edit_packet_sha256",
    "compute_fitted_p2_edit_packet_sha256",
    "compute_p1_author_cluster_promotion_verdict",
    "count_unique_params_by_data_ptr",
    "evaluate_p1_branch",
    "evaluate_p3_post_edit_7arm_stability",
    "fit_and_admit_p1_branch_pre_audit",
    "fit_p2_root_pre_eval",
    "load_stage2_branch_specs_from_sidecar",
    "partition_stratified_p2_banks",
    "quantize_tensor_with_metadata",
    "render_and_verify_real_hf_pilot_v1_2_report",
    "resolve_documented_label_bijection",
    "run_p2_superposition_on_root",
    "run_p3_quantized_training_and_galleries",
    "run_stage2_worker_modality",
    "score_admitted_p1_branch_on_audit",
    "score_p2_root_on_eval_and_patch_conflict",
    "slice_and_verify_p1_banks",
    "stage2_stream_row_budget_for_dataset",
    "stream_and_partition_dataset",
]

HARD_UNIQUE_PARAM_CEILING = 10_000_000
DETERMINISTIC_SPLIT_SEED = 20261211

PINNED_CENSUS_V1_SHA256 = (
    "ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30"
)
PINNED_SIDECAR_V1_1_SHA256 = (
    "f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f"
)
PINNED_SUPERSEDED_MANIFEST_V1_1_SHA256 = (
    "313197b900e6dce53af7329b4f4d58d1436e49d5a0c66d5564782f86a1463df5"
)

# Sealed Stage-4 escrow & skipped <1M Option-A3 repositories: strictly forbidden in Stage 2!
FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS: frozenset[str] = frozenset(
    {
        "google/bert_uncased_L-12_H-128_A-2",
        "gokuls/bert_uncased_L-12_H-128_A-2_emotion",
        "gokuls/bert_uncased_L-12_H-128_A-2_massive",
        "facebook/convnextv2-pico-1k-224",
        "matthieulel/convnextv2-pico-1k-224-galaxy10-decals-full-v2",
        "apple/mobilevit-xx-small",
        "roneneldan/TinyStories-8M",
        "google/t5-efficient-tiny",
    }
)

# Option-1 pre-score quarantined Stage-2 pair (0 downloads / 0 forwards in replacement pilot!)
QUARANTINED_STAGE2_CHILD_REPOS: dict[str, dict[str, Any]] = {
    "anhleHGF/tiny-electra-sst2-distilled": {
        "child_unique_params": 5_741_354,
        "parent_distinct_referenced_float_elements": 6_341_690,
        "parent_named_float_entries": 10_279_028,
        "parent_repo_id": "bsu-slim/electra-tiny",
        "parent_revision": "ef5d6b36ca820eef8f4c745a6ac4edd66c1d1086",
        "parent_within_10m_unique_ceiling": True,
        "quarantine_status": "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED",
    }
}
QUARANTINED_STAGE2_PARENT_REPOS: frozenset[str] = frozenset({"bsu-slim/electra-tiny"})

# Standard 16-level NormalFloat4 (NF4) quantiles normalized to [-1, 1]
NF4_CODEBOOK_VALUES: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


@dataclass(frozen=True)
class BranchSpec:
    """Specification of a pinned Real-HF parent -> child branch for Stage 2."""

    branch_id: str
    role: str
    scheduled_dev_index: int | None
    modality: str
    size_bucket: str
    author_namespace: str
    parent_repo_id: str
    parent_revision: str
    child_repo_id: str
    child_revision: str
    expected_child_unique_params: int
    finetune_kind: str
    dataset_key: str
    num_labels: int
    is_causal_lm: bool
    upstream_split_provenance: str
    exact_retrieval_status: str


def assert_repo_allowed_in_stage2(repo_id: str) -> None:
    """Fail closed if a sealed Stage-4 or skipped `< 1M` repository is requested."""
    rid = repo_id.strip()
    if rid in FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS or "mobilevit-xx-small" in rid:
        raise RuntimeError(
            f"Escrow/Option-A3 violation: repo '{rid}' is strictly forbidden in Stage 2!"
        )


def build_quarantined_branch_na_record(spec: BranchSpec) -> dict[str, Any]:
    """Return deterministic 0-forward N/A record for Option-1 quarantined dev_val Branch 9."""
    if spec.child_repo_id not in QUARANTINED_STAGE2_CHILD_REPOS:
        raise KeyError(f"Branch {spec.child_repo_id} is not in QUARANTINED_STAGE2_CHILD_REPOS")
    q_info = QUARANTINED_STAGE2_CHILD_REPOS[spec.child_repo_id]
    return {
        "admitted_for_audit_scoring": False,
        "admission_disposition": str(q_info["quarantine_status"]),
        "author_namespace": spec.author_namespace,
        "branch_id": spec.branch_id,
        "child_repo_id": spec.child_repo_id,
        "child_revision": spec.child_revision,
        "child_unique_params": int(q_info["child_unique_params"]),
        "counts_in_9branch_promotion_denominator": spec.role == "dev_val",
        "d_audit_forwards_executed": 0,
        "d_prot_eval_forwards_executed": 0,
        "dataset_key": spec.dataset_key,
        "eligible_for_qualifying_promotion_win": False,
        "forwards_executed_on_parent_or_child": 0,
        "modality": spec.modality,
        "p256_summary": {
            "branch_win_vs_parent_and_head_only": False,
            "child_nll": None,
            "child_top1_acc": None,
            "direct_lora_kl_nats": None,
            "disagreement_top1_acc": None,
            "head_only_kl_nats": None,
            "muat_balanced_lora_kl_nats": None,
            "muat_local_frame_kl_nats": None,
            "muat_local_frame_tv": None,
            "parent_cal_kl_nats": None,
            "protected_drift_kl_nats": None,
        },
        "parent_distinct_referenced_float_elements": int(
            q_info["parent_distinct_referenced_float_elements"]
        ),
        "parent_named_float_entries": int(q_info["parent_named_float_entries"]),
        "parent_repo_id": spec.parent_repo_id,
        "parent_revision": spec.parent_revision,
        "parent_unique_params": int(q_info["parent_distinct_referenced_float_elements"]),
        "primary_grid_feasible": False,
        "primary_grid_status": str(q_info["quarantine_status"]),
        "role": spec.role,
        "scheduled_dev_index": spec.scheduled_dev_index,
        "size_bucket": spec.size_bucket,
        "strict_validator": {
            "child_strict_true": True,
            "parent_native_full_module_strict_load_failed": True,
            "parent_strict_true": False,
            "post_edit_max_unique_params": int(
                q_info["parent_distinct_referenced_float_elements"]
            ),
            "within_10m_ceiling": bool(q_info["parent_within_10m_unique_ceiling"]),
        },
        "upstream_split_provenance": spec.upstream_split_provenance,
    }


def count_unique_params_by_data_ptr(module: nn.Module) -> dict[str, Any]:
    """Count unique floating-point / trainable storage tensors by `untyped_storage().data_ptr()`."""
    ptr_to_names: dict[tuple[int, int, tuple[int, ...]], list[str]] = {}
    unique_total = 0
    for name, param in module.named_parameters(remove_duplicate=False):
        key = (
            int(param.untyped_storage().data_ptr()),
            int(param.storage_offset()),
            tuple(int(s) for s in param.shape),
        )
        if key not in ptr_to_names:
            ptr_to_names[key] = [name]
            unique_total += int(param.numel())
        else:
            ptr_to_names[key].append(name)
    if unique_total > HARD_UNIQUE_PARAM_CEILING:
        raise RuntimeError(
            f"Parameter ceiling violation: {unique_total} > {HARD_UNIQUE_PARAM_CEILING}"
        )
    tied_groups = [names for names in ptr_to_names.values() if len(names) > 1]
    return {
        "tied_groups": tied_groups,
        "unique_params_by_data_ptr": unique_total,
        "within_10m_ceiling": unique_total <= HARD_UNIQUE_PARAM_CEILING,
    }


def load_stage2_branch_specs_from_sidecar(sidecar_path: Path) -> list[BranchSpec]:
    """Resolve immutable parent/child commit SHAs for all Stage 2 branches from v1.1 sidecar."""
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

    # Tuple layout: (role, dev_idx, child_repo_id, dataset_key, provenance, retrieval_status)
    desired: list[tuple[str, int | None, str, str, str, str]] = [
        # train_cal Vision (4 authors)
        (
            "train_cal",
            None,
            "evalstate/food101-mobilenet-demo",
            "ethz/food101",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "ELIGIBLE_IN_G4_CROSS_ARCH_KNN_ONLY",
        ),
        (
            "train_cal",
            None,
            "rajkr/mobilenet-v2-food101",
            "ethz/food101",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "ELIGIBLE_IN_G4_CROSS_ARCH_KNN_ONLY",
        ),
        (
            "train_cal",
            None,
            "FraunhoferIOSB/convnextv2-atto-1k-224-finetuned-gtsrb",
            "tanganke/gtsrb",
            "DECLARED_DATASET_GTSRB",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "train_cal",
            None,
            "neghani/plantvillage-mobilenetv2",
            "plantvillage_38way",
            "DECLARED_DATASET_PLANTVILLAGE",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        # train_cal Text (3 authors)
        (
            "train_cal",
            None,
            "lindeberg/tiny-bert-sst2-distilled",
            "nyu-mll/glue::sst2",
            "DECLARED_DATASET_GLUE_SST2",
            "ELIGIBLE_IN_G1_BERT_L2_H128_3CAND_2WAY_GALLERY",
        ),
        (
            "train_cal",
            None,
            "marklkelly/bert-tiny-injection-detector",
            "prompt_injection_2way",
            "DECLARED_DATASET_PROMPT_INJECTION",
            "ELIGIBLE_IN_G1_BERT_L2_H128_3CAND_2WAY_GALLERY",
        ),
        (
            "train_cal",
            None,
            "SystemAdmin123/TinyLLama-v0",
            "argilla/databricks-dolly-15k-curated-en",
            "DECLARED_DATASET_DOLLY_15K",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        # dev_val scheduled 9 branches (5 Vision + 4 Text)
        (
            "dev_val",
            1,
            "Saeid/mobilevit-x-small-finetuned-lora-food101",
            "ethz/food101",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            2,
            "lakshyaM/convnextv2_femto_food101",
            "ethz/food101",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            3,
            "omaralshareef/beans-image-classifier",
            "AI-Lab-Makerere/beans",
            "DECLARED_DATASET_BEANS_SMALL_SPLIT_133VAL_128TEST",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            4,
            "Tr13/my_awesome_food_model",
            "ethz/food101",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            5,
            "gabrielganan/efficientnet_b1-food101",
            "ethz/food101",
            "DECLARED_DATASET_FOOD101",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            6,
            "xuancoblab2023/tiny-bert-sst2-distilled",
            "nyu-mll/glue::sst2",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "ELIGIBLE_IN_G1_BERT_L2_H128_3CAND_2WAY_GALLERY",
        ),
        (
            "dev_val",
            7,
            "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli",
            "nyu-mll/glue::mnli_matched",
            "DECLARED_DATASET_GLUE_MNLI",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            8,
            "EphAsad/IllaryiaStories-1M",
            "roneneldan/TinyStories",
            "DECLARED_DATASET_TINYSTORIES",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        (
            "dev_val",
            9,
            "anhleHGF/tiny-electra-sst2-distilled",
            "nyu-mll/glue::sst2",
            "UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY",
            "N/A_SINGLETON_EXACT_PARENT_TASK_HEAD",
        ),
        # Descriptive same-author cross-size series (0 sealed looks: Pico & L-12 excluded!)
        (
            "descriptive_series",
            None,
            "matthieulel/convnextv2-atto-1k-224-galaxy10-decals-full-v2",
            "matthieulel/galaxy10_decals",
            "DECLARED_DATASET_GALAXY10_DECALS",
            "N/A_DESCRIPTIVE_SAME_AUTHOR_SERIES",
        ),
        (
            "descriptive_series",
            None,
            "matthieulel/convnextv2-femto-1k-224-galaxy10-decals-full-v2",
            "matthieulel/galaxy10_decals",
            "DECLARED_DATASET_GALAXY10_DECALS",
            "N/A_DESCRIPTIVE_SAME_AUTHOR_SERIES",
        ),
        (
            "descriptive_series",
            None,
            "gokuls/bert_uncased_L-4_H-128_A-2_emotion",
            "dair-ai/emotion",
            "DECLARED_DATASET_EMOTION",
            "N/A_DESCRIPTIVE_SAME_AUTHOR_SERIES",
        ),
        (
            "descriptive_series",
            None,
            "gokuls/bert_uncased_L-6_H-128_A-2_emotion",
            "dair-ai/emotion",
            "DECLARED_DATASET_EMOTION",
            "N/A_DESCRIPTIVE_SAME_AUTHOR_SERIES",
        ),
        (
            "descriptive_series",
            None,
            "gokuls/bert_uncased_L-8_H-128_A-2_emotion",
            "dair-ai/emotion",
            "DECLARED_DATASET_EMOTION",
            "N/A_DESCRIPTIVE_SAME_AUTHOR_SERIES",
        ),
        (
            "descriptive_series",
            None,
            "gokuls/bert_uncased_L-2_H-256_A-4_emotion",
            "dair-ai/emotion",
            "DECLARED_DATASET_EMOTION",
            "N/A_DESCRIPTIVE_SAME_AUTHOR_SERIES",
        ),
        # Secondary P2 1M-5M Text diagnostic (60-way MASSIVE)
        (
            "p2_secondary_text",
            None,
            "gokuls/bert_uncased_L-4_H-128_A-2_massive",
            "massive_en_60way",
            "DECLARED_DATASET_MASSIVE",
            "N/A_SECONDARY_P2_DIAGNOSTIC",
        ),
    ]

    specs: list[BranchSpec] = []
    for role, dev_idx, cid, ds_key, prov, ret_status in desired:
        assert_repo_allowed_in_stage2(cid)
        rec = by_child[cid]
        pid = str(rec["parent_repo_id"])
        assert_repo_allowed_in_stage2(pid)
        is_clm = rec["lawful_likelihood_type"] == "causal_lm_next_token_softmax"
        raw_num_lbl = int(rec["num_labels"])
        eff_num_lbl = (
            101
            if (
                cid == "Saeid/mobilevit-x-small-finetuned-lora-food101"
                and raw_num_lbl == 0
            )
            else raw_num_lbl
        )
        if not is_clm and eff_num_lbl < 2:
            raise ValueError(
                f"Non-causal-LM Stage-2 branch {cid} must have num_labels >= 2, got {eff_num_lbl}"
            )
        specs.append(
            BranchSpec(
                branch_id=cid.replace("/", "__"),
                role=role,
                scheduled_dev_index=dev_idx,
                modality=str(rec["modality"]),
                size_bucket=str(rec["actual_child_size_bucket"]),
                author_namespace=str(rec["author_namespace"]),
                parent_repo_id=pid,
                parent_revision=str(rec["parent_revision"]),
                child_repo_id=cid,
                child_revision=str(rec["child_revision"]),
                expected_child_unique_params=int(rec["child_unique_params"]),
                finetune_kind=str(rec["finetune_kind"]),
                dataset_key=ds_key,
                num_labels=eff_num_lbl,
                is_causal_lm=is_clm,
                upstream_split_provenance=prov,
                exact_retrieval_status=ret_status,
            )
        )
    return specs


OBSOLETE_NON_TRAINABLE_BUFFER_SUFFIXES: tuple[str, ...] = (
    ".position_ids",
    ".token_type_ids",
    ".rotary_emb.inv_freq",
    ".masked_bias",
    ".attn.bias",
    ".attention.bias",
)


def _normalize_legacy_state_dict_keys(
    raw_sd: Mapping[str, torch.Tensor],
    expected_keys: set[str],
) -> dict[str, torch.Tensor]:
    """Normalize legacy `.LayerNorm.gamma/.beta` and drop obsolete non-trainable buffers."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = k.replace(".LayerNorm.gamma", ".LayerNorm.weight").replace(
            ".LayerNorm.beta", ".LayerNorm.bias"
        )
        if nk not in expected_keys and nk.endswith(OBSOLETE_NON_TRAINABLE_BUFFER_SUFFIXES):
            continue
        out[nk] = v
    return out


def load_strict_hf_module(
    repo_id: str,
    revision: str,
    *,
    modality: str,
    is_causal_lm: bool,
    is_parent: bool,
    token: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a Hugging Face `transformers` or `timm` checkpoint with strict float-key verification."""
    import timm
    import transformers
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors_file

    assert_repo_allowed_in_stage2(repo_id)
    rid_clean = repo_id.strip()
    if (
        rid_clean in QUARANTINED_STAGE2_PARENT_REPOS
        or rid_clean in QUARANTINED_STAGE2_CHILD_REPOS
    ):
        raise RuntimeError(
            f"Option-1 quarantine: repo '{rid_clean}' is skipped with 0 forwards in Stage 2!"
        )

    cfg_path = hf_hub_download(repo_id, "config.json", revision=revision, token=token)
    raw_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

    # Download exact serialized weight dictionary to verify strict parameter key bijection
    sd_raw: dict[str, torch.Tensor] | None = None
    weight_file_used = ""
    probe_errors: list[str] = []
    for cand in ("model.safetensors", "pytorch_model.bin"):
        try:
            wp = hf_hub_download(repo_id, cand, revision=revision, token=token)
            weight_file_used = cand
            if cand.endswith(".safetensors"):
                sd_raw = load_safetensors_file(wp, device="cpu")
            else:
                loaded_obj = torch.load(wp, map_location="cpu", weights_only=True)
                sd_raw = (
                    loaded_obj["state_dict"]
                    if isinstance(loaded_obj, dict) and "state_dict" in loaded_obj
                    else loaded_obj
                )
            break
        except Exception as exc:  # noqa: BLE001
            probe_errors.append(f"{cand}:{type(exc).__name__}")
    if sd_raw is None:
        raise RuntimeError(f"Could not download weights for {repo_id}: {probe_errors}")

    # Instantiate exact target PyTorch module
    is_timm_repo = repo_id.startswith("timm/") or (
        "architecture" in raw_cfg and "architectures" not in raw_cfg
    )
    if is_timm_repo:
        arch_name = str(raw_cfg.get("architecture") or repo_id.split("/")[-1])
        num_cls = int(raw_cfg.get("num_classes", 1000))
        mod = timm.create_model(arch_name, pretrained=False, num_classes=num_cls)
        expected_keys = set(mod.state_dict().keys())
        norm_sd = _normalize_legacy_state_dict_keys(sd_raw, expected_keys)
        mod.load_state_dict(norm_sd, strict=True)
        raw_id2lbl = raw_cfg.get("id2label")
        raw_lnames = raw_cfg.get("label_names")
        if isinstance(raw_id2lbl, Mapping) and len(raw_id2lbl) > 0:
            id2label = {str(k): str(v) for k, v in raw_id2lbl.items()}
        elif (
            isinstance(raw_lnames, Sequence)
            and not isinstance(raw_lnames, str)
            and len(raw_lnames) > 0
        ):
            id2label = {str(i): str(lbl) for i, lbl in enumerate(raw_lnames)}
        else:
            id2label = {}
    else:
        try:
            hf_cfg = transformers.AutoConfig.from_pretrained(
                repo_id, revision=revision, token=token, trust_remote_code=False
            )
        except Exception:  # noqa: BLE001
            hf_cfg = transformers.BertConfig.from_pretrained(
                repo_id, revision=revision, token=token
            )

        arch_list = list(getattr(hf_cfg, "architectures", None) or [])
        cls_obj = (
            getattr(transformers, arch_list[0], None) if len(arch_list) > 0 else None
        )
        if cls_obj is None:
            if is_causal_lm:
                cls_obj = transformers.AutoModelForCausalLM
            elif modality == "vision":
                cls_obj = transformers.AutoModelForImageClassification
            elif is_parent:
                cls_obj = transformers.AutoModelForPreTraining
            else:
                cls_obj = transformers.AutoModelForSequenceClassification

        if hasattr(cls_obj, "from_config") and cls_obj in (
            transformers.AutoModelForCausalLM,
            transformers.AutoModelForImageClassification,
            transformers.AutoModelForPreTraining,
            transformers.AutoModelForSequenceClassification,
        ):
            mod = cls_obj.from_config(hf_cfg)
        else:
            mod = cls_obj(hf_cfg)

        expected_keys = set(mod.state_dict().keys())
        norm_sd = _normalize_legacy_state_dict_keys(sd_raw, expected_keys)

        # Handle safetensors checkpoints that omit a tied lm_head / cls.predictions.decoder.weight
        missing_before = expected_keys - set(norm_sd.keys())
        for mk in list(missing_before):
            if mk == "lm_head.weight" and "transformer.wte.weight" in norm_sd:
                norm_sd[mk] = norm_sd["transformer.wte.weight"]
            elif mk == "lm_head.weight" and "model.embed_tokens.weight" in norm_sd:
                norm_sd[mk] = norm_sd["model.embed_tokens.weight"]
            elif (
                mk == "cls.predictions.decoder.weight"
                and "bert.embeddings.word_embeddings.weight" in norm_sd
            ):
                norm_sd[mk] = norm_sd["bert.embeddings.word_embeddings.weight"]
            elif (
                mk == "cls.predictions.decoder.bias"
                and "cls.predictions.bias" in norm_sd
            ):
                norm_sd[mk] = norm_sd["cls.predictions.bias"]
            elif not mod.state_dict()[mk].is_floating_point():
                norm_sd[mk] = mod.state_dict()[mk]

        # Enforce strict=True across the entire state_dict (zero missing or unexpected float keys!)
        mod.load_state_dict(norm_sd, strict=True)
        if hasattr(mod, "tie_weights"):
            mod.tie_weights()
        id2label = getattr(hf_cfg, "id2label", None) or {}

    mod.eval()
    ptr_audit = count_unique_params_by_data_ptr(mod)
    return mod, {
        "id2label": {str(k): str(v) for k, v in dict(id2label).items()},
        "is_timm_module": is_timm_repo,
        "module_class": type(mod).__name__,
        "strict_true_verified": True,
        "tied_groups": ptr_audit["tied_groups"],
        "unique_params_by_data_ptr": ptr_audit["unique_params_by_data_ptr"],
        "weight_file": weight_file_used,
    }


def load_strict_peft_merged_child(
    spec: BranchSpec,
    *,
    token: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load PEFT LoRA child, merge, save to disk, reload with `strict=True`, & verify parity."""
    import transformers
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from safetensors.torch import load_file as load_st

    assert_repo_allowed_in_stage2(spec.parent_repo_id)
    assert_repo_allowed_in_stage2(spec.child_repo_id)

    ap_path = hf_hub_download(
        spec.child_repo_id,
        "adapter_model.safetensors",
        revision=spec.child_revision,
        token=token,
    )
    adapter_sd = load_st(ap_path, device="cpu")
    detected_labels = spec.num_labels
    for ak, av in adapter_sd.items():
        if (
            av.ndim == 2
            and ak.endswith(("classifier.weight", "classifier.modules_to_save.default.weight"))
            and "lora_" not in ak
        ):
            detected_labels = int(av.shape[0])
            break

    base_mod = transformers.AutoModelForImageClassification.from_pretrained(
        spec.parent_repo_id,
        revision=spec.parent_revision,
        token=token,
        trust_remote_code=False,
        num_labels=detected_labels,
        ignore_mismatched_sizes=True,
    )
    base_mod.eval()
    peft_mod = PeftModel.from_pretrained(
        base_mod,
        spec.child_repo_id,
        revision=spec.child_revision,
        is_trainable=False,
    )
    peft_mod.eval()

    gen = torch.Generator().manual_seed(DETERMINISTIC_SPLIT_SEED)
    probe_x = torch.randn((2, 3, 256, 256), generator=gen, dtype=torch.float32)
    with torch.no_grad():
        logits_unmerged = peft_mod(probe_x).logits.detach().to(torch.float64)

    merged_mod = peft_mod.merge_and_unload()
    merged_mod.eval()

    with tempfile.TemporaryDirectory(prefix="muat_peft_strict_reload_") as tmp_dir:
        merged_mod.save_pretrained(tmp_dir, safe_serialization=True)
        reloaded_cfg = transformers.AutoConfig.from_pretrained(
            tmp_dir, local_files_only=True
        )
        cls_name = reloaded_cfg.architectures[0]
        cls_obj = getattr(transformers, cls_name)
        fresh_mod = cls_obj(reloaded_cfg)
        saved_sd = load_st(str(Path(tmp_dir) / "model.safetensors"), device="cpu")
        fresh_mod.load_state_dict(saved_sd, strict=True)
        fresh_mod.eval()

    with torch.no_grad():
        logits_reloaded = fresh_mod(probe_x).logits.detach().to(torch.float64)
    reload_max_diff = float((logits_unmerged - logits_reloaded).abs().max().item())
    if reload_max_diff > 1e-5:
        raise RuntimeError(
            f"PEFT disk-reload parity failed: {reload_max_diff} > 1e-5"
        )
    ptr_audit = count_unique_params_by_data_ptr(fresh_mod)
    id2label = getattr(reloaded_cfg, "id2label", None) or {}
    return fresh_mod, {
        "id2label": {str(k): str(v) for k, v in dict(id2label).items()},
        "is_timm_module": False,
        "module_class": type(fresh_mod).__name__,
        "peft_disk_reload_max_logit_diff": reload_max_diff,
        "strict_true_verified": True,
        "tied_groups": ptr_audit["tied_groups"],
        "unique_params_by_data_ptr": ptr_audit["unique_params_by_data_ptr"],
        "weight_file": "adapter_model.safetensors->merged_strict_reload",
    }


def _prepare_model_inputs(
    model: nn.Module,
    batch: dict[str, torch.Tensor] | torch.Tensor,
    device: torch.device,
    *,
    max_rows: int | None = None,
) -> dict[str, torch.Tensor] | torch.Tensor:
    """Move tensor/dict batch onto `device`, filter unsupported kwargs, and clamp `input_ids`."""
    if isinstance(batch, torch.Tensor):
        sliced = batch[:max_rows] if max_rows is not None else batch
        return sliced.to(device)

    sig = inspect.signature(model.forward)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    allowed = set(sig.parameters.keys())
    vocab_sz = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 0)

    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if not has_var_kw and k not in allowed:
            continue
        vt = (v[:max_rows] if max_rows is not None else v).to(device)
        if k == "input_ids" and vocab_sz > 0:
            vt = torch.clamp(vt, min=0, max=vocab_sz - 1)
        out[k] = vt
    return out


def audit_head_hook_parity_on_2_public_examples(
    model: nn.Module,
    sample_batch: dict[str, torch.Tensor] | torch.Tensor,
) -> tuple[str, nn.Linear, str | None, nn.Module | None, int, dict[str, Any]]:
    """Trace 2 public probe examples, locate `head_mod`, & verify exact output/prediction_logits parity."""
    executed: list[
        tuple[str, nn.Module, torch.Tensor, torch.Tensor]
    ] = []
    handles: list[Any] = []
    mod_dev = next(model.parameters()).device

    for name, submod in model.named_modules():
        if isinstance(submod, nn.Linear) or (
            isinstance(submod, nn.Conv2d) and tuple(submod.kernel_size) == (1, 1)
        ):

            def _hook(
                mod_obj: nn.Module,
                inp: tuple[Any, ...],
                out: Any,
                m_name: str = name,
            ) -> None:
                out_t = out[0] if isinstance(out, tuple) else out
                if (
                    len(inp) > 0
                    and isinstance(inp[0], torch.Tensor)
                    and isinstance(out_t, torch.Tensor)
                ):
                    executed.append((m_name, mod_obj, inp[0].detach(), out_t.detach()))

            handles.append(submod.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            prepped = _prepare_model_inputs(model, sample_batch, mod_dev, max_rows=2)
            if isinstance(prepped, torch.Tensor):
                model_out = model(prepped)
            else:
                model_out = model(**prepped)
    finally:
        for h in handles:
            h.remove()

    linear_exec = [item for item in executed if isinstance(item[1], nn.Linear)]
    if not linear_exec:
        raise RuntimeError(
            f"No executed nn.Linear readout found in {type(model).__name__}"
        )

    # For BertForPreTraining, select `cls.predictions.decoder` (30,522-way MLM head) over 2-way NSP!
    mlm_matches = [
        item for item in linear_exec if item[0].endswith("cls.predictions.decoder")
    ]
    head_name, head_mod_raw, hook_in, hook_out = (
        mlm_matches[-1] if mlm_matches else linear_exec[-1]
    )
    if not isinstance(head_mod_raw, nn.Linear):
        raise TypeError("Expected final readout head to be nn.Linear")
    d_act = int(hook_in.shape[-1])
    n_queried = int(hook_out.shape[0])

    # Verify hook output matches model's actual prediction_logits / logits on the same 2 examples & token positions!
    hook_out64 = hook_out.to(device="cpu", dtype=torch.float64)
    hook_in64 = hook_in.to(device="cpu", dtype=torch.float64)
    w64 = head_mod_raw.weight.detach().to(device="cpu", dtype=torch.float64)
    b64 = (
        head_mod_raw.bias.detach().to(device="cpu", dtype=torch.float64)
        if head_mod_raw.bias is not None
        else torch.zeros((int(w64.shape[0]),), dtype=torch.float64)
    )
    lin_rec_err = float(((hook_in64 @ w64.transpose(0, 1) + b64) - hook_out64).abs().max().item())
    if lin_rec_err > 1e-3:
        raise RuntimeError(
            f"Linear head reconstruction mismatch on {type(model).__name__}: {lin_rec_err} > 1e-3"
        )

    if hasattr(model_out, "prediction_logits"):
        if not head_name.endswith("cls.predictions.decoder"):
            raise RuntimeError(
                f"Expected cls.predictions.decoder on BertForPreTraining, got {head_name}"
            )
        pred_logits64 = model_out.prediction_logits.detach().to(
            device="cpu", dtype=torch.float64
        )
        pos0_diff = float(
            (hook_out64[:, 0, :] - pred_logits64[:, 0, :]).abs().max().item()
        )
        full_seq_diff = float((hook_out64 - pred_logits64).abs().max().item())
        if pos0_diff > 1e-5 or full_seq_diff > 1e-5:
            raise RuntimeError(
                f"BertForPreTraining prediction_logits hook mismatch: pos0={pos0_diff}, full={full_seq_diff}"
            )
        output_field = "prediction_logits"
        max_out_diff = max(pos0_diff, full_seq_diff)
    elif hasattr(model_out, "logits"):
        mod_logits64 = model_out.logits.detach().to(device="cpu", dtype=torch.float64)
        pos0_diff = float((hook_out64 - mod_logits64).abs().max().item())
        full_seq_diff = pos0_diff
        if pos0_diff > 1e-5:
            raise RuntimeError(
                f"Model .logits hook mismatch on {type(model).__name__}: {pos0_diff} > 1e-5"
            )
        output_field = "logits"
        max_out_diff = pos0_diff
    elif isinstance(model_out, torch.Tensor):
        mod_t64 = model_out.detach().to(device="cpu", dtype=torch.float64)
        pos0_diff = float((hook_out64 - mod_t64).abs().max().item())
        full_seq_diff = pos0_diff
        if pos0_diff > 1e-5:
            raise RuntimeError(
                f"Raw tensor output hook mismatch on {type(model).__name__}: {pos0_diff} > 1e-5"
            )
        output_field = "tensor"
        max_out_diff = pos0_diff
    else:
        raise TypeError(f"Unsupported model output type: {type(model_out).__name__}")

    trunk_name: str | None = None
    trunk_mod: nn.Module | None = None
    for cand_name, cand_mod, _, _ in reversed(executed[:-1]):
        if cand_name != head_name:
            trunk_name = cand_name
            trunk_mod = cand_mod
            break

    parity_audit = {
        "d_act": d_act,
        "full_seq_max_abs_diff_vs_model_output": round(full_seq_diff, 10),
        "head_name": head_name,
        "hook_vs_model_output_max_abs_diff": round(max_out_diff, 10),
        "linear_weight_reconstruction_max_abs_diff": round(lin_rec_err, 10),
        "output_field_compared": output_field,
        "pos0_max_abs_diff_vs_model_output": round(pos0_diff, 10),
        "public_probe_validation_examples_queried": n_queried,
    }
    return head_name, head_mod_raw, trunk_name, trunk_mod, d_act, parity_audit


def locate_head_and_penultimate_trunk_layers(
    model: nn.Module,
    sample_batch: dict[str, torch.Tensor] | torch.Tensor,
) -> tuple[str, nn.Linear, str | None, nn.Module | None, int]:
    """Trace 2 public probe examples to locate `head_mod` and verify exact output parity."""
    head_name, head_mod_raw, trunk_name, trunk_mod, d_act, _ = (
        audit_head_hook_parity_on_2_public_examples(model, sample_batch)
    )
    return head_name, head_mod_raw, trunk_name, trunk_mod, d_act


def _native_head_probs_fp64(z_native: torch.Tensor) -> torch.Tensor:
    """Convert native pretraining head logits to valid simplex probabilities (`>= 2` cols)."""
    z64 = z_native.to(torch.float64)
    if int(z64.shape[-1]) == 1:
        # Binary discriminator head (e.g. ElectraForPreTraining `dense_prediction` -> Bernoulli)
        p1 = torch.sigmoid(z64)
        return torch.cat([1.0 - p1, p1], dim=-1)
    return torch.exp(F.log_softmax(z64, dim=-1))


def forward_logits_and_penultimate(
    model: nn.Module,
    head_mod: nn.Linear,
    batches: Sequence[dict[str, torch.Tensor] | torch.Tensor],
    *,
    is_causal_lm: bool = False,
    target_positions: Sequence[torch.Tensor] | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched `torch.no_grad()` forwards capturing `(penultimate_H, head_logits)` directly from `head_mod`."""
    captured_in: list[torch.Tensor] = []
    captured_out: list[torch.Tensor] = []

    def _io_hook(_mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
        captured_in.append(inp[0].detach())
        out_t = out[0] if isinstance(out, tuple) else out
        captured_out.append(out_t.detach())

    handle = head_mod.register_forward_hook(_io_hook)
    h_chunks: list[torch.Tensor] = []
    z_chunks: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for b_idx, batch in enumerate(batches):
                captured_in.clear()
                captured_out.clear()
                prepped_b = _prepare_model_inputs(model, batch, device)
                if isinstance(prepped_b, torch.Tensor):
                    _ = model(prepped_b)
                else:
                    _ = model(**prepped_b)
                h_act = captured_in[-1]
                raw_logits = captured_out[-1]

                if is_causal_lm:
                    if target_positions is None:
                        raise ValueError("Causal LM requires target_positions per batch")
                    pos = target_positions[b_idx].to(device)
                    bsz = int(raw_logits.shape[0])
                    row_arange = torch.arange(bsz, device=device)
                    # Position `pos - 1` predicts token at `pos`
                    pred_idx = (pos - 1).clamp_min(0)
                    h_sel = h_act[row_arange, pred_idx, :]
                    z_sel = raw_logits[row_arange, pred_idx, :]
                elif raw_logits.ndim == 3:
                    # Sequence-level head `[batch, seq, vocab_or_1]`: pool at index 0
                    h_sel = h_act[:, 0, :] if h_act.ndim == 3 else h_act
                    z_sel = raw_logits[:, 0, :]
                else:
                    h_sel = h_act.reshape(int(raw_logits.shape[0]), -1)
                    z_sel = raw_logits

                h_chunks.append(h_sel.detach().to(device="cpu", dtype=torch.float32))
                z_chunks.append(z_sel.detach().to(device="cpu", dtype=torch.float32))
    finally:
        handle.remove()

    return torch.cat(h_chunks, dim=0), torch.cat(z_chunks, dim=0)


def _norm_label_name(txt: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", txt.strip().lower()).strip("_")


def resolve_documented_label_bijection(
    dataset_label_names: Sequence[str] | None,
    model_id2label: Mapping[str, str],
    num_classes: int,
) -> tuple[list[int], str]:
    """Resolve documented `id2label` bijection without empirical data remapping.

    Returns `(dataset_to_model_index_bijection, head_semantics_status)`.
    """
    identity = list(range(num_classes))
    if num_classes <= 1:
        return identity, "CAUSAL_OR_SINGLE_LOGIT_INTERFACE"
    if not model_id2label:
        return identity, "UNRESOLVED_HEAD_SEMANTICS_GENERIC_OR_EMPTY_ID2LABEL"

    val_by_idx: dict[int, str] = {}
    for k_str, v_name in model_id2label.items():
        ks = str(k_str).strip()
        if ks.isdigit() and 0 <= int(ks) < num_classes:
            val_by_idx[int(ks)] = str(v_name).strip()

    if len(val_by_idx) == num_classes and all(
        v.upper() in (f"LABEL_{idx}", f"CLASS_{idx}")
        for idx, v in val_by_idx.items()
    ):
        return identity, "UNRESOLVED_HEAD_SEMANTICS_GENERIC_OR_EMPTY_ID2LABEL"

    # Case 1: Documented ImageFolder lexicographic integer folder names (e.g. GTSRB {"0": "0", "1": "10", ...})
    val_to_mod_idx = {v: idx for idx, v in val_by_idx.items()}
    if len(val_to_mod_idx) == num_classes and set(val_to_mod_idx.keys()) == {
        str(i) for i in range(num_classes)
    }:
        return (
            [val_to_mod_idx[str(i)] for i in range(num_classes)],
            "DOCUMENTED_INTEGER_FOLDER_ID2LABEL_BIJECTION",
        )

    if not dataset_label_names or len(dataset_label_names) != num_classes:
        return identity, "UNRESOLVED_HEAD_SEMANTICS_MISSING_DATASET_NAMES"

    norm_to_mod: dict[str, int] = {}
    for idx, v_name in val_by_idx.items():
        if not v_name.upper().startswith("LABEL_"):
            norm_to_mod[_norm_label_name(v_name)] = idx
    if len(norm_to_mod) != num_classes:
        return identity, "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL"

    mapped: list[int] = []
    for ds_name in dataset_label_names:
        key = _norm_label_name(str(ds_name))
        if key not in norm_to_mod:
            return identity, "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL"
        mapped.append(norm_to_mod[key])
    if len(set(mapped)) != num_classes:
        return identity, "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL"
    return mapped, "DOCUMENTED_CLASS_NAME_ID2LABEL_BIJECTION"


def build_label_remapper(
    dataset_label_names: Sequence[str] | None,
    model_id2label: Mapping[str, str],
    num_classes: int,
) -> list[int]:
    """Build deterministic documented bijection mapping dataset class indices -> model logit indices."""
    mapped, _ = resolve_documented_label_bijection(
        dataset_label_names, model_id2label, num_classes
    )
    return mapped


def _canonical_group_hash(key_bytes: bytes, seed: int = DETERMINISTIC_SPLIT_SEED) -> str:
    return hashlib.sha256(f"{seed}:".encode() + key_bytes).hexdigest()


def stream_and_partition_dataset(
    dataset_key: str,
    *,
    max_needed_rows: int,
    token: str | None = None,
) -> dict[str, Any]:
    """Stream non-train (or deterministic tail holdout) examples and group-hash partition them."""
    import datasets

    split_provenance = ""
    raw_rows: list[dict[str, Any]] = []
    label_names: list[str] | None = None

    def _extract_names(feats: Any, col: str = "label") -> list[str] | None:
        if feats and col in feats and hasattr(feats[col], "names"):
            return [str(x) for x in feats[col].names]
        return None

    if dataset_key == "ethz/food101":
        ds = datasets.load_dataset(
            "ethz/food101", split="validation", streaming=True, token=token
        )
        label_names = _extract_names(ds.features, "label")
        split_provenance = "ethz/food101::validation"
        # Stride across all 101 classes (validation is sorted by class in some Parquet shards;
        # buffer enough or shuffle deterministically across shards!)
        ds_shuf = ds.shuffle(seed=DETERMINISTIC_SPLIT_SEED, buffer_size=25_250)
        for row in ds_shuf:
            raw_rows.append({"image": row["image"], "label": int(row["label"])})
            if len(raw_rows) >= max_needed_rows:
                break
    elif dataset_key == "tanganke/gtsrb":
        ds = datasets.load_dataset(
            "tanganke/gtsrb", split="test", streaming=True, token=token
        )
        label_names = _extract_names(ds.features, "label")
        split_provenance = "tanganke/gtsrb::test"
        ds_shuf = ds.shuffle(seed=DETERMINISTIC_SPLIT_SEED, buffer_size=12_630)
        for row in ds_shuf:
            raw_rows.append({"image": row["image"], "label": int(row["label"])})
            if len(raw_rows) >= max_needed_rows:
                break
    elif dataset_key == "plantvillage_38way":
        # Try clean Parquet 38-class PlantVillage mirrors in priority order
        pv_errors: list[str] = []
        loaded_pv = False
        for repo_cand, split_cand in (
            ("BrandonFors/Plant-Diseases-PlantVillage-Dataset", "test"),
            ("GVJahnavi/PlantVillage_dataset", "test"),
            ("abdallahalidev/plantvillage-dataset", "train"),
        ):
            try:
                ds = datasets.load_dataset(
                    repo_cand, split=split_cand, streaming=True, token=token
                )
                lnames = _extract_names(ds.features, "label")
                if lnames is not None and len(lnames) != 38:
                    pv_errors.append(f"{repo_cand}:classes={len(lnames)}")
                    continue
                ds_shuf = ds.shuffle(seed=DETERMINISTIC_SPLIT_SEED, buffer_size=10_000)
                temp_rows: list[dict[str, Any]] = []
                for row in ds_shuf:
                    img_obj = row.get("image") or row.get("img")
                    lbl_val = row.get("label")
                    if img_obj is None or lbl_val is None:
                        break
                    temp_rows.append({"image": img_obj, "label": int(lbl_val)})
                    if len(temp_rows) >= max_needed_rows:
                        break
                if len(temp_rows) >= 1200:
                    raw_rows = temp_rows
                    label_names = lnames
                    split_provenance = f"{repo_cand}::{split_cand}"
                    loaded_pv = True
                    break
            except Exception as exc:  # noqa: BLE001
                pv_errors.append(f"{repo_cand}:{type(exc).__name__}")
        if not loaded_pv:
            raise RuntimeError(f"Could not stream 38-way PlantVillage: {pv_errors}")
    elif dataset_key == "AI-Lab-Makerere/beans":
        for sp in ("validation", "test"):
            ds = datasets.load_dataset(
                "AI-Lab-Makerere/beans", split=sp, streaming=True, token=token
            )
            if label_names is None:
                label_names = _extract_names(ds.features, "labels") or _extract_names(
                    ds.features, "label"
                )
            for row in ds:
                lbl = row["labels"] if "labels" in row else row["label"]
                raw_rows.append({"image": row["image"], "label": int(lbl)})
        split_provenance = "AI-Lab-Makerere/beans::validation+test_261"
    elif dataset_key == "matthieulel/galaxy10_decals":
        ds = datasets.load_dataset(
            "matthieulel/galaxy10_decals", split="test", streaming=True, token=token
        )
        label_names = _extract_names(ds.features, "label")
        split_provenance = "matthieulel/galaxy10_decals::test_1774"
        for row in ds:
            raw_rows.append({"image": row["image"], "label": int(row["label"])})
            if len(raw_rows) >= max_needed_rows:
                break
    elif dataset_key == "nyu-mll/glue::sst2":
        ds = datasets.load_dataset(
            "nyu-mll/glue", "sst2", split="validation", streaming=True, token=token
        )
        label_names = _extract_names(ds.features, "label") or ["negative", "positive"]
        split_provenance = "nyu-mll/glue::sst2::validation_872"
        for row in ds:
            raw_rows.append({"text": str(row["sentence"]), "label": int(row["label"])})
    elif dataset_key == "nyu-mll/glue::mnli_matched":
        ds = datasets.load_dataset(
            "nyu-mll/glue",
            "mnli",
            split="validation_matched",
            streaming=True,
            token=token,
        )
        label_names = _extract_names(ds.features, "label")
        split_provenance = "nyu-mll/glue::mnli::validation_matched"
        ds_shuf = ds.shuffle(seed=DETERMINISTIC_SPLIT_SEED, buffer_size=9_815)
        for row in ds_shuf:
            raw_rows.append(
                {
                    "text": str(row["premise"]),
                    "text_pair": str(row["hypothesis"]),
                    "label": int(row["label"]),
                }
            )
            if len(raw_rows) >= max_needed_rows:
                break
    elif dataset_key == "prompt_injection_2way":
        # Combine declared non-train splits from xTRam1/safe-guard-prompt-injection (2,060 test rows)
        # so train_cal has >= 1,200 non-train rows!
        ds = datasets.load_dataset(
            "xTRam1/safe-guard-prompt-injection",
            split="test",
            streaming=True,
            token=token,
        )
        label_names = _extract_names(ds.features, "label") or ["SAFE", "INJECTION"]
        split_provenance = "xTRam1/safe-guard-prompt-injection::test_2060"
        ds_shuf = ds.shuffle(seed=DETERMINISTIC_SPLIT_SEED, buffer_size=2_060)
        for row in ds_shuf:
            raw_rows.append({"text": str(row["text"]), "label": int(row["label"])})
            if len(raw_rows) >= max_needed_rows:
                break
    elif dataset_key == "dair-ai/emotion":
        for sp in ("validation", "test"):
            ds = datasets.load_dataset(
                "dair-ai/emotion", split=sp, streaming=True, token=token
            )
            if label_names is None:
                label_names = _extract_names(ds.features, "label")
            for row in ds:
                raw_rows.append({"text": str(row["text"]), "label": int(row["label"])})
                if len(raw_rows) >= max_needed_rows:
                    break
            if len(raw_rows) >= max_needed_rows:
                break
        split_provenance = "dair-ai/emotion::validation+test"
    elif dataset_key == "massive_en_60way":
        # Pinned SetFit/amazon_massive_intent_en-US ONLY with strict 60-intent (label, label_text) bijection!
        id_to_text: dict[int, str] = {}
        text_to_id: dict[str, int] = {}
        massive_streamed_total = 0
        for sp in ("validation", "test"):
            ds = datasets.load_dataset(
                "SetFit/amazon_massive_intent_en-US",
                split=sp,
                streaming=True,
                token=token,
            )
            for row in ds:
                lbl_int = int(row["label"])
                lbl_txt = str(row["label_text"]).strip()
                if not (0 <= lbl_int < 60) or not lbl_txt:
                    raise RuntimeError(
                        f"Invalid SetFit MASSIVE label pair: ({lbl_int}, {lbl_txt!r})"
                    )
                if lbl_int in id_to_text and id_to_text[lbl_int] != lbl_txt:
                    raise RuntimeError(
                        f"MASSIVE id->text collision on {lbl_int}: "
                        f"{id_to_text[lbl_int]!r} vs {lbl_txt!r}"
                    )
                if lbl_txt in text_to_id and text_to_id[lbl_txt] != lbl_int:
                    raise RuntimeError(
                        f"MASSIVE text->id collision on {lbl_txt!r}: "
                        f"{text_to_id[lbl_txt]} vs {lbl_int}"
                    )
                id_to_text[lbl_int] = lbl_txt
                text_to_id[lbl_txt] = lbl_int
                massive_streamed_total += 1
                if len(raw_rows) < max_needed_rows:
                    raw_rows.append({"text": str(row["text"]), "label": lbl_int})
        if (
            len(id_to_text) != 60
            or len(text_to_id) != 60
            or set(id_to_text.keys()) != set(range(60))
        ):
            raise RuntimeError(
                f"SetFit MASSIVE 60-intent bijection incomplete: {len(id_to_text)}/60"
            )
        label_names = [id_to_text[i] for i in range(60)]
        split_provenance = (
            "SetFit/amazon_massive_intent_en-US::validation+test_60intent_bijection"
        )
    elif dataset_key == "roneneldan/TinyStories":
        ds = datasets.load_dataset(
            "roneneldan/TinyStories", split="validation", streaming=True, token=token
        )
        split_provenance = "roneneldan/TinyStories::validation"
        for row in ds:
            txt = str(row["text"]).strip()
            if len(txt) >= 64:
                raw_rows.append({"text": txt, "label": 0})
            if len(raw_rows) >= max_needed_rows:
                break
    elif dataset_key == "argilla/databricks-dolly-15k-curated-en":
        ds = datasets.load_dataset(
            "argilla/databricks-dolly-15k-curated-en",
            split="train",
            streaming=True,
            token=token,
        )
        split_provenance = "argilla/databricks-dolly-15k-curated-en::tail_holdout"
        # Skip first 10,000 rows so evaluation uses strict tail holdout (5,015 remaining rows)
        for idx, row in enumerate(ds):
            if idx < 10_000:
                continue
            inst = str(
                row.get("new-instruction")
                or row.get("original-instruction")
                or row.get("instruction")
                or ""
            )
            resp = str(
                row.get("new-response")
                or row.get("original-response")
                or row.get("response")
                or ""
            )
            txt = f"Instruction: {inst}\nResponse: {resp}".strip()
            if len(txt) >= 64:
                raw_rows.append({"text": txt, "label": 0})
            if len(raw_rows) >= max_needed_rows:
                break
    else:
        raise ValueError(f"Unknown dataset_key: {dataset_key}")

    # Group-deduplicate by canonical content SHA-256 and sort deterministically by group hash!
    dedup_by_group: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        if "image" in row:
            img = row["image"].convert("RGB")
            thumb = img.resize((32, 32))
            g_hash = _canonical_group_hash(thumb.tobytes())
            if g_hash not in dedup_by_group:
                dedup_by_group[g_hash] = {
                    "group_hash": g_hash,
                    "image": img,
                    "label": int(row["label"]),
                }
        else:
            t_main = " ".join(str(row["text"]).lower().split())
            t_pair = " ".join(str(row.get("text_pair", "")).lower().split())
            g_hash = _canonical_group_hash(f"{t_main}|||{t_pair}".encode())
            if g_hash not in dedup_by_group:
                dedup_by_group[g_hash] = {
                    "group_hash": g_hash,
                    "label": int(row["label"]),
                    "text": str(row["text"]),
                    "text_pair": row.get("text_pair"),
                }

    ordered = [dedup_by_group[k] for k in sorted(dedup_by_group.keys())]
    out_bundle: dict[str, Any] = {
        "dataset_key": dataset_key,
        "dedup_rows": ordered,
        "label_names": label_names,
        "split_provenance": split_provenance,
    }
    if dataset_key == "massive_en_60way" and label_names is not None:
        out_bundle["massive_60intent_bijection_audit"] = {
            "first_seen_string_ordering_used": False,
            "ordered_60_intents": list(label_names),
            "ordered_60_intents_sha256": hashlib.sha256(
                "\n".join(f"{i}:{label_names[i]}" for i in range(60)).encode("utf-8")
            ).hexdigest(),
            "silent_identity_fallback_used": False,
            "source_dataset": "SetFit/amazon_massive_intent_en-US",
            "splits_verified": ["validation", "test"],
            "streamed_rows_checked": massive_streamed_total,
            "strict_1to1_bijection_verified": True,
            "unique_intent_ids": 60,
            "unique_intent_texts": 60,
        }
    return out_bundle


def preprocess_vision_rows_to_batches(
    rows: Sequence[dict[str, Any]],
    repo_id: str,
    revision: str,
    *,
    fallback_repo_id: str | None = None,
    fallback_revision: str | None = None,
    is_timm_module: bool,
    batch_size: int = 64,
    token: str | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Preprocess PIL RGB rows into deterministic tensor batches + int64 label vector."""
    import timm
    import transformers
    from torchvision import transforms

    if is_timm_module:
        # Standard ImageNet 224x224 bicubic center-crop + normalize for timm MobileNetV3
        tfm = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )
        tensors = [tfm(r["image"]) for r in rows]
        all_x = torch.stack(tensors, dim=0)
        _ = timm
    else:
        proc = None
        proc_notes: list[str] = []
        cands = [(repo_id, revision)]
        if fallback_repo_id and fallback_revision:
            cands.append((fallback_repo_id, fallback_revision))
        for p_repo, p_rev in cands:
            try:
                proc = transformers.AutoImageProcessor.from_pretrained(
                    p_repo, revision=p_rev, token=token
                )
                break
            except Exception as exc:  # noqa: BLE001
                proc_notes.append(f"{p_repo}:{type(exc).__name__}")
        if proc is not None:
            batches: list[torch.Tensor] = []
            labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
            for start in range(0, len(rows), batch_size):
                imgs = [r["image"] for r in rows[start : start + batch_size]]
                pv = proc(images=imgs, return_tensors="pt")["pixel_values"]
                batches.append(pv.to(torch.float32))
            return batches, labels
        tfm = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )
        all_x = torch.stack([tfm(r["image"]) for r in rows], dim=0)

    labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
    batches = [
        all_x[start : start + batch_size].to(torch.float32)
        for start in range(0, int(all_x.shape[0]), batch_size)
    ]
    return batches, labels


def preprocess_text_rows_to_batches(
    rows: Sequence[dict[str, Any]],
    primary_repo_id: str,
    primary_revision: str,
    fallback_repo_id: str,
    fallback_revision: str,
    *,
    is_causal_lm: bool,
    max_length: int = 96,
    batch_size: int = 64,
    token: str | None = None,
) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, list[torch.Tensor]]:
    """Tokenize text rows into padded tensor batches, ground-truth labels, and causal positions."""
    import transformers

    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            primary_repo_id, revision=primary_revision, token=token
        )
    except Exception:  # noqa: BLE001
        tok = transformers.AutoTokenizer.from_pretrained(
            fallback_repo_id, revision=fallback_revision, token=token
        )
    if tok.pad_token_id is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        elif tok.unk_token is not None:
            tok.pad_token = tok.unk_token
        else:
            tok.pad_token_id = 0

    batches: list[dict[str, torch.Tensor]] = []
    label_list: list[int] = []
    pos_batches: list[torch.Tensor] = []

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        texts_a = [str(r["text"]) for r in chunk]
        has_pair = any(r.get("text_pair") is not None for r in chunk)
        if has_pair:
            texts_b = [str(r.get("text_pair") or "") for r in chunk]
            enc = tok(
                texts_a,
                texts_b,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        else:
            enc = tok(
                texts_a,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        batch_dict = {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}
        batches.append(batch_dict)

        if is_causal_lm:
            attn = batch_dict["attention_mask"]
            lengths = attn.sum(dim=1)
            # Predict deterministic continuation token at min(length - 1, 24), >= 1
            tgt_pos = torch.clamp(lengths - 1, min=1, max=24)
            pos_batches.append(tgt_pos)
            inp_ids = batch_dict["input_ids"]
            for r_i in range(int(inp_ids.shape[0])):
                label_list.append(int(inp_ids[r_i, tgt_pos[r_i]].item()))
        else:
            for r in chunk:
                label_list.append(int(r["label"]))

    return batches, torch.tensor(label_list, dtype=torch.long), pos_batches


def _probs_and_nll_fp64(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Compute exact FP64 softmax probabilities, log_softmax, mean NLL, and Top-1 accuracy."""
    z64 = logits.to(torch.float64)
    log_p = F.log_softmax(z64, dim=-1)
    probs = torch.exp(log_p)
    y = labels.to(device=z64.device, dtype=torch.long)
    row_idx = torch.arange(int(z64.shape[0]), device=z64.device)
    nll = float((-log_p[row_idx, y]).mean().item())
    acc = float((torch.argmax(z64, dim=-1) == y).to(torch.float64).mean().item())
    return probs, log_p, nll, acc


def _centered_log_probs_fp64(logits: torch.Tensor) -> torch.Tensor:
    z64 = logits.to(torch.float64)
    lp = F.log_softmax(z64, dim=-1)
    return lp - lp.mean(dim=-1, keepdim=True)


def _fit_direct_adamw_lora_head_and_proj(
    h_parent_train: torch.Tensor,
    h_parent_stop: torch.Tensor,
    p_child_train: torch.Tensor,
    p_child_stop: torch.Tensor,
    w_cal: torch.Tensor,
    b_cal: torch.Tensor,
    *,
    rank: int = 8,
    steps: int = 35,
    lr: float = 2e-2,
    seed: int = 20261211,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit matched-budget direct AdamW rank-r LoRA adapter `(h + h A^T B^T) W^T + b` with stop selection."""
    d_in = int(h_parent_train.shape[1])
    k_out = int(w_cal.shape[0])
    r_eff = min(rank, d_in, k_out)
    gen = torch.Generator().manual_seed(seed)

    lora_a = nn.Parameter(
        torch.randn((r_eff, d_in), generator=gen, dtype=torch.float64) * (0.02 / math.sqrt(d_in))
    )
    lora_b = nn.Parameter(torch.zeros((d_in, r_eff), dtype=torch.float64))
    head_dw = nn.Parameter(torch.zeros((k_out, d_in), dtype=torch.float64))
    head_db = nn.Parameter(torch.zeros((k_out,), dtype=torch.float64))

    opt = torch.optim.AdamW([lora_a, lora_b, head_dw, head_db], lr=lr, weight_decay=1e-2)
    h_tr = h_parent_train.to(torch.float64)
    h_st = h_parent_stop.to(torch.float64)
    p_tr = p_child_train.to(torch.float64)
    p_st = p_child_stop.to(torch.float64)
    w0 = w_cal.to(torch.float64)
    b0 = b_cal.to(torch.float64)

    best_stop_kl = math.inf
    best_state = (
        lora_b.detach().clone(),
        lora_a.detach().clone(),
        head_dw.detach().clone(),
        head_db.detach().clone(),
    )

    for _ in range(steps):
        opt.zero_grad()
        h_edit = h_tr + (h_tr @ lora_a.transpose(0, 1)) @ lora_b.transpose(0, 1)
        logits = h_edit @ (w0 + head_dw).transpose(0, 1) + (b0 + head_db)
        log_q = F.log_softmax(logits, dim=-1)
        loss = -(p_tr * log_q).sum(dim=-1).mean()
        loss.backward()
        opt.step()

        with torch.no_grad():
            h_es = h_st + (h_st @ lora_a.transpose(0, 1)) @ lora_b.transpose(0, 1)
            z_st = h_es @ (w0 + head_dw).transpose(0, 1) + (b0 + head_db)
            q_st = torch.exp(F.log_softmax(z_st, dim=-1))
            kl_st = forward_kl_nats(p_st, q_st)
            if kl_st < best_stop_kl:
                best_stop_kl = kl_st
                best_state = (
                    lora_b.detach().clone(),
                    lora_a.detach().clone(),
                    head_dw.detach().clone(),
                    head_db.detach().clone(),
                )
    return best_state


def slice_and_verify_p1_banks(
    spec: BranchSpec,
    rows: Sequence[dict[str, Any]],
    *,
    p_probe_size: int = 128,
    d_fit_budgets: Sequence[int] = (16, 64, 256, 512),
    d_prot_size: int = 128,
    d_audit_size: int = 384,
    expected_bank_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Slice 5 pairwise-disjoint P1 banks (`P_probe`, `D_fit_max`, `D_prot_fit`, `D_prot_eval`, `D_audit`) & verify SHA-256s."""
    is_sst2 = spec.dataset_key == "nyu-mll/glue::sst2"
    eff_budgets = [b for b in d_fit_budgets if (b <= 256 if is_sst2 else True)]
    max_fit = max(eff_budgets)
    eff_audit = 320 if (is_sst2 and d_audit_size == 384) else d_audit_size
    d_prot_fit_size = d_prot_size // 2
    d_prot_eval_size = d_prot_size - d_prot_fit_size
    if d_prot_fit_size < 4 or d_prot_eval_size < 4:
        raise ValueError(f"Invalid d_prot_size={d_prot_size}; need >= 8 for fit/eval split")
    total_req = p_probe_size + max_fit + d_prot_fit_size + d_prot_eval_size + eff_audit
    if len(rows) < total_req:
        raise RuntimeError(
            f"Dataset {spec.dataset_key} has {len(rows)} grouped rows < {total_req} required!"
        )

    c0 = 0
    rows_probe = list(rows[c0 : c0 + p_probe_size])
    c1 = c0 + p_probe_size
    rows_fit_max = list(rows[c1 : c1 + max_fit])
    c2 = c1 + max_fit
    rows_prot_fit = list(rows[c2 : c2 + d_prot_fit_size])
    c3 = c2 + d_prot_fit_size
    rows_prot_eval = list(rows[c3 : c3 + d_prot_eval_size])
    c4 = c3 + d_prot_eval_size
    rows_audit = list(rows[c4 : c4 + eff_audit])

    all_hashes = [
        r["group_hash"]
        for bank in (rows_probe, rows_fit_max, rows_prot_fit, rows_prot_eval, rows_audit)
        for r in bank
    ]
    if len(set(all_hashes)) != len(all_hashes):
        raise RuntimeError(f"Disjoint group-hash violation in P1 banks for {spec.dataset_key}!")

    bank_digests = {
        "D_audit_sha256": hashlib.sha256(
            "|".join(r["group_hash"] for r in rows_audit).encode()
        ).hexdigest(),
        "D_fit_max_sha256": hashlib.sha256(
            "|".join(r["group_hash"] for r in rows_fit_max).encode()
        ).hexdigest(),
        "D_prot_eval_sha256": hashlib.sha256(
            "|".join(r["group_hash"] for r in rows_prot_eval).encode()
        ).hexdigest(),
        "D_prot_fit_sha256": hashlib.sha256(
            "|".join(r["group_hash"] for r in rows_prot_fit).encode()
        ).hexdigest(),
        "P_probe_sha256": hashlib.sha256(
            "|".join(r["group_hash"] for r in rows_probe).encode()
        ).hexdigest(),
    }
    if expected_bank_digests is not None and bank_digests != dict(expected_bank_digests):
        raise RuntimeError(
            f"Pre-forward P1 bank digest guard failed on {spec.dataset_key}: "
            f"actual={bank_digests} != expected={dict(expected_bank_digests)}"
        )

    return {
        "bank_digests": bank_digests,
        "d_prot_eval_size": d_prot_eval_size,
        "d_prot_fit_size": d_prot_fit_size,
        "eff_audit": eff_audit,
        "eff_budgets": eff_budgets,
        "is_sst2": is_sst2,
        "max_fit": max_fit,
        "rows_audit": rows_audit,
        "rows_fit_max": rows_fit_max,
        "rows_probe": rows_probe,
        "rows_prot_eval": rows_prot_eval,
        "rows_prot_fit": rows_prot_fit,
    }


def compute_fitted_p1_edit_packet_sha256(fitted_edits: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over all Stage-A fitted Regime-P & Regime-W float64 tensors."""
    hasher = hashlib.sha256()

    def _feed_obj(prefix: str, obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            t64 = obj.detach().to(device="cpu", dtype=torch.float64).contiguous()
            hasher.update(f"{prefix}:tensor:{tuple(t64.shape)}:".encode())
            hasher.update(t64.numpy().tobytes())
        elif isinstance(obj, Mapping):
            for k in sorted(obj.keys()):
                _feed_obj(f"{prefix}.{k}", obj[k])
        elif isinstance(obj, (int, float, str, bool)) or obj is None:
            hasher.update(f"{prefix}:scalar:{obj!r};".encode())

    _feed_obj("p1_stage_a", fitted_edits)
    return hasher.hexdigest()


def fit_and_admit_p1_branch_pre_audit(
    spec: BranchSpec,
    *,
    parent_mod: nn.Module,
    parent_meta: Mapping[str, Any],
    child_mod: nn.Module,
    child_meta: Mapping[str, Any],
    rows_probe: Sequence[dict[str, Any]],
    rows_fit_max: Sequence[dict[str, Any]],
    rows_prot_fit: Sequence[dict[str, Any]],
    dataset_label_names: Sequence[str] | None,
    split_provenance: str,
    bank_digests: Mapping[str, str],
    device: torch.device,
    token: str | None = None,
    d_fit_budgets: Sequence[int] = (16, 64, 256, 512),
    eff_budgets: Sequence[int] = (16, 64, 256, 512),
    is_sst2: bool = False,
    block_audit_on_below_chance: bool = False,
) -> dict[str, Any]:
    """Stage A of P1: Pre-audit admission, documented label bijection, & edit fitting (ZERO `D_audit` / `D_prot_eval` inputs)."""
    t_stage_a0 = time.perf_counter()
    p_probe_size = len(rows_probe)
    max_fit = len(rows_fit_max)
    d_prot_fit_size = len(rows_prot_fit)

    pre_audit_rows = [*rows_probe, *rows_fit_max, *rows_prot_fit]
    if spec.modality == "vision":
        batches_pre, raw_labels_pre = preprocess_vision_rows_to_batches(
            pre_audit_rows,
            spec.child_repo_id,
            spec.child_revision,
            fallback_repo_id=spec.parent_repo_id,
            fallback_revision=spec.parent_revision,
            is_timm_module=bool(child_meta["is_timm_module"]),
            token=token,
        )
        pos_batches_pre: list[torch.Tensor] | None = None
    else:
        batches_pre, raw_labels_pre, pos_batches_pre = preprocess_text_rows_to_batches(
            pre_audit_rows,
            spec.child_repo_id,
            spec.child_revision,
            spec.parent_repo_id,
            spec.parent_revision,
            is_causal_lm=spec.is_causal_lm,
            token=token,
        )

    if not spec.is_causal_lm and spec.num_labels > 1:
        label_bijection, head_semantics_status = resolve_documented_label_bijection(
            dataset_label_names,
            child_meta.get("id2label", {}),
            spec.num_labels,
        )
        remap_t = torch.tensor(label_bijection, dtype=torch.long)
        labels_pre = remap_t[raw_labels_pre]
    else:
        label_bijection = []
        head_semantics_status = "CAUSAL_LM_NEXT_TOKEN_VOCAB_INTERFACE"
        labels_pre = raw_labels_pre

    parent_mod = parent_mod.to(device)
    child_mod = child_mod.to(device)

    p_head_name, p_head, _, _, d_parent, p_hook_parity = (
        audit_head_hook_parity_on_2_public_examples(parent_mod, batches_pre[0])
    )
    c_head_name, c_head, _, _, d_child, c_hook_parity = (
        audit_head_hook_parity_on_2_public_examples(child_mod, batches_pre[0])
    )
    p_hook_val_q = int(p_hook_parity["public_probe_validation_examples_queried"])
    c_hook_val_q = int(c_hook_parity["public_probe_validation_examples_queried"])

    h_p_pre, z_p_native_pre = forward_logits_and_penultimate(
        parent_mod,
        p_head,
        batches_pre,
        is_causal_lm=spec.is_causal_lm,
        target_positions=pos_batches_pre,
        device=device,
    )
    h_c_pre, z_c_pre = forward_logits_and_penultimate(
        child_mod,
        c_head,
        batches_pre,
        is_causal_lm=spec.is_causal_lm,
        target_positions=pos_batches_pre,
        device=device,
    )

    idx_probe = slice(0, p_probe_size)
    idx_fit = slice(p_probe_size, p_probe_size + max_fit)
    idx_prot_fit = slice(p_probe_size + max_fit, p_probe_size + max_fit + d_prot_fit_size)

    z_c_fit = z_c_pre[idx_fit]
    labels_fit = labels_pre[idx_fit]

    stop_start_max = round(0.8 * max_fit)
    chance_acc = (1.0 / float(spec.num_labels)) if spec.num_labels > 1 else 0.0
    _, _, child_stop_nll, child_stop_acc = _probs_and_nll_fp64(
        z_c_fit[stop_start_max:], labels_fit[stop_start_max:]
    )
    preds_stop = torch.argmax(z_c_fit[stop_start_max:].to(torch.float64), dim=-1)
    y_stop = labels_fit[stop_start_max:]
    dfit_stop_correct = int((preds_stop == y_stop).sum().item())
    dfit_stop_total = int(y_stop.numel())

    n64 = min(64, max_fit)
    preds_64 = torch.argmax(z_c_fit[:n64].to(torch.float64), dim=-1)
    n_unique_64 = int(torch.unique(preds_64).numel())
    dom_cls_64 = int(torch.mode(preds_64).values.item())
    dom_cnt_64 = int((preds_64 == dom_cls_64).sum().item())

    preds_all_fit = torch.argmax(z_c_fit.to(torch.float64), dim=-1)
    n_unique_all_fit = int(torch.unique(preds_all_fit).numel())

    if not spec.is_causal_lm and n_unique_all_fit == 1:
        class_support_obs = "OBSERVED_CONSTANT_SINGLE_CLASS_OUTPUT"
    elif (
        not spec.is_causal_lm
        and spec.num_labels >= 10
        and n_unique_all_fit < max(2, spec.num_labels // 2)
    ):
        class_support_obs = "OBSERVED_LIMITED_CLASS_SUPPORT"
    else:
        class_support_obs = "OBSERVED_BROAD_OR_FULL_CLASS_SUPPORT"

    above_chance_passed = (
        True if spec.is_causal_lm else bool(child_stop_acc > chance_acc)
    )

    dfit_admission_audit = {
        "above_chance_dfit_stop_passed": above_chance_passed,
        "chance_acc": round(chance_acc, 6),
        "child_dfit_stop_acc": round(child_stop_acc, 6),
        "child_dfit_stop_correct_count": dfit_stop_correct,
        "child_dfit_stop_nll": round(child_stop_nll, 6),
        "child_dfit_stop_total_count": dfit_stop_total,
        "class_support_observation": class_support_obs,
        "declared_id2label": dict(child_meta.get("id2label", {})),
        "dfit64_dominant_predicted_class": dom_cls_64,
        "dfit64_dominant_predicted_count": dom_cnt_64,
        "dfit64_total_observed": n64,
        "dfit64_unique_predicted_classes": n_unique_64,
        "dfit_max_unique_predicted_classes": n_unique_all_fit,
        "empirical_hungarian_remapping_used": False,
        "head_semantics_status": head_semantics_status,
    }

    # Per-branch non-admission gate: constant negative control (`evalstate`) or explicit below-chance block
    is_constant_neg_ctrl = (not spec.is_causal_lm) and (n_unique_64 == 1)
    if is_constant_neg_ctrl or (not above_chance_passed and block_audit_on_below_chance):
        disp = (
            "NEGATIVE_CONTROL_CONSTANT_ON_OBSERVED_DFIT_EXCLUDED_FROM_FIT_AND_AUDIT"
            if is_constant_neg_ctrl
            else "ADMISSION_FAILED_BELOW_CHANCE_DFIT_STOP_ZERO_AUDIT_CALLS"
        )
        parent_mod.to("cpu")
        child_mod.to("cpu")
        non_admitted_record = {
            "admitted_for_audit_scoring": False,
            "admission_disposition": disp,
            "author_namespace": spec.author_namespace,
            "bank_digests_frozen_pre_query": dict(bank_digests),
            "branch_id": spec.branch_id,
            "child_repo_id": spec.child_repo_id,
            "child_revision": spec.child_revision,
            "child_unique_params": int(child_meta["unique_params_by_data_ptr"]),
            "class_support_observation": class_support_obs,
            "counts_in_9branch_promotion_denominator": spec.role == "dev_val",
            "d_audit_forwards_executed": 0,
            "d_prot_eval_forwards_executed": 0,
            "dataset_key": spec.dataset_key,
            "dataset_split_provenance": split_provenance,
            "dfit_admission_audit": dfit_admission_audit,
            "elapsed_sec": round(time.perf_counter() - t_stage_a0, 3),
            "eligible_for_qualifying_promotion_win": False,
            "exact_retrieval_status": spec.exact_retrieval_status,
            "fitted_edit_packet_sha256": None,
            "head_hooked_parent_child": [p_head_name, c_head_name],
            "head_semantics_status": head_semantics_status,
            "include_in_effective_training_cohort": False,
            "labeled_task_recovery_status": "EXCLUDED_CONSTANT_OR_FAILED_ADMISSION_ZERO_AUDIT_CALLS",
            "modality": spec.modality,
            "p256_per_example_kl_gain_vs_parent_cal": [],
            "p256_summary": {
                "branch_win_vs_parent_and_head_only": False,
                "child_nll": None,
                "child_top1_acc": None,
                "direct_lora_kl_nats": None,
                "disagreement_top1_acc": None,
                "head_only_kl_nats": None,
                "muat_balanced_lora_kl_nats": None,
                "muat_local_frame_kl_nats": None,
                "muat_local_frame_tv": None,
                "parent_cal_kl_nats": None,
                "protected_drift_kl_nats": None,
            },
            "parent_repo_id": spec.parent_repo_id,
            "parent_revision": spec.parent_revision,
            "parent_unique_params": int(parent_meta["unique_params_by_data_ptr"]),
            "pre_audit_forwards_per_model": len(pre_audit_rows),
            "primary_grid_feasible": False,
            "primary_grid_status": disp,
            "regime_p_by_budget": {},
            "regime_w_codecs": None,
            "role": spec.role,
            "saved_p256_state": None,
            "scheduled_dev_index": spec.scheduled_dev_index,
            "size_bucket": spec.size_bucket,
            "strict_validator": {
                "above_chance_dfit_stop_passed": above_chance_passed,
                "child_dfit_stop_acc": round(child_stop_acc, 6),
                "child_dfit_stop_nll": round(child_stop_nll, 6),
                "child_hook_parity_2ex": c_hook_parity,
                "child_strict_true": bool(child_meta["strict_true_verified"]),
                "parent_hook_parity_2ex": p_hook_parity,
                "parent_strict_true": bool(parent_meta["strict_true_verified"]),
                "peft_disk_reload_max_logit_diff": child_meta.get(
                    "peft_disk_reload_max_logit_diff"
                ),
                "post_edit_max_unique_params": int(child_meta["unique_params_by_data_ptr"]),
                "within_10m_ceiling": True,
            },
            "upstream_split_provenance": spec.upstream_split_provenance,
        }
        return {
            "admitted_for_audit_scoring": False,
            "admission_disposition": disp,
            "d_audit_forwards_executed": 0,
            "dfit_admission_audit": dfit_admission_audit,
            "non_admitted_record": non_admitted_record,
        }

    if not above_chance_passed:
        admission_disp = "DESCRIPTIVE_FIDELITY_ONLY_FAILED_ABOVE_CHANCE_DFIT_STOP"
        eligible_for_qual_win = False
        include_in_train_cohort = False
        labeled_recovery_status = "FLAGGED_CHANCE_LEVEL_NATIVE_RECOVERY_ON_DFIT_STOP"
    else:
        admission_disp = "ADMITTED_ABOVE_CHANCE_DFIT_STOP"
        eligible_for_qual_win = spec.role == "dev_val"
        include_in_train_cohort = spec.role == "train_cal"
        labeled_recovery_status = (
            "ABOVE_CHANCE_DOCUMENTED_BIJECTION"
            if head_semantics_status.startswith("DOCUMENTED_")
            else f"ABOVE_CHANCE_WITH_{head_semantics_status}"
        )

    w_p_native = p_head.weight.detach().to(device="cpu", dtype=torch.float64)
    b_p_native = (
        p_head.bias.detach().to(device="cpu", dtype=torch.float64)
        if p_head.bias is not None
        else torch.zeros((int(w_p_native.shape[0]),), dtype=torch.float64)
    )
    k_classes = int(z_c_pre.shape[1])
    h_p_prot_fit = h_p_pre[idx_prot_fit].to(torch.float64)
    _, _, vh_p_prot_fit = torch.linalg.svd(h_p_prot_fit, full_matrices=False)

    h_p_probe64 = h_p_pre[idx_probe].to(torch.float64)
    z_p_probe64 = z_p_native_pre[idx_probe].to(torch.float64)
    z_c_probe64 = z_c_pre[idx_probe].to(torch.float64)
    h_c_probe64 = h_c_pre[idx_probe].to(torch.float64)

    fitted_regime_p: dict[str, Any] = {}
    for budget_p in d_fit_budgets:
        if is_sst2 and budget_p == 512:
            fitted_regime_p[str(budget_p)] = "N/A_UPSTREAM_SPLIT_872"
            continue
        if budget_p not in eff_budgets:
            continue

        n_tr = max(4, round(0.8 * budget_p))
        h_tr = h_p_pre[idx_fit][:n_tr].to(torch.float64)
        h_st = h_p_pre[idx_fit][n_tr:budget_p].to(torch.float64)
        z_c_tr = z_c_fit[:n_tr].to(torch.float64)
        z_c_st = z_c_fit[n_tr:budget_p].to(torch.float64)
        y_tr = labels_fit[:n_tr]
        y_st = labels_fit[n_tr:budget_p]
        p_c_tr = torch.exp(F.log_softmax(z_c_tr, dim=-1))
        p_c_st = torch.exp(F.log_softmax(z_c_st, dim=-1))

        if spec.is_causal_lm:
            w_cal = w_p_native
            b_cal = b_p_native
            z_pcal_tr = z_p_native_pre[idx_fit][:n_tr].to(torch.float64)
            z_pcal_st = z_p_native_pre[idx_fit][n_tr:budget_p].to(torch.float64)
            setup_forwards = 0
        else:
            oh_tr = F.one_hot(y_tr, num_classes=k_classes).to(torch.float64) * 4.0 - (
                4.0 / float(k_classes)
            )
            best_cal_nll = math.inf
            w_cal = torch.zeros((k_classes, d_parent), dtype=torch.float64)
            b_cal = torch.zeros((k_classes,), dtype=torch.float64)
            for lam_cal in (0.25, 1.0, 5.0):
                sol_c = solve_dual_gram_ridge_head(
                    h_tr, oh_tr, base_feature_ridge=lam_cal, bias_ridge=lam_cal
                )
                z_cand = h_st @ sol_c.delta_weight.transpose(0, 1) + sol_c.delta_bias
                _, _, cand_nll, _ = _probs_and_nll_fp64(z_cand, y_st)
                if cand_nll < best_cal_nll:
                    best_cal_nll = cand_nll
                    w_cal = sol_c.delta_weight
                    b_cal = sol_c.delta_bias
            z_pcal_tr = h_tr @ w_cal.transpose(0, 1) + b_cal
            z_pcal_st = h_st @ w_cal.transpose(0, 1) + b_cal
            setup_forwards = budget_p

        dy_tr = _centered_log_probs_fp64(z_c_tr) - _centered_log_probs_fp64(z_pcal_tr)
        dy_st = _centered_log_probs_fp64(z_c_st) - _centered_log_probs_fp64(z_pcal_st)

        # Arm A: Head-only dual-Gram ridge on frozen W_0 features
        t_a = time.perf_counter()
        if spec.is_causal_lm:
            w_e = w_cal
            gram_e = w_e.transpose(0, 1) @ w_e + 1e-3 * torch.eye(
                d_parent, dtype=torch.float64
            )
            dh_tr = torch.linalg.solve(gram_e, (dy_tr @ w_e).transpose(0, 1)).transpose(0, 1)
            scale_vec = (h_tr * dh_tr).sum(dim=0) / ((h_tr * h_tr).sum(dim=0) + 5.0)
            dw_head = torch.diag(scale_vec)
            db_head = torch.zeros((d_parent,), dtype=torch.float64)
        else:
            scale_vec = torch.zeros((d_parent,), dtype=torch.float64)
            best_ho_kl = math.inf
            dw_head = torch.zeros((k_classes, d_parent), dtype=torch.float64)
            db_head = torch.zeros((k_classes,), dtype=torch.float64)
            for lam_h in (0.15, 0.75, 3.0):
                sol_h = solve_dual_gram_ridge_head(
                    h_tr, dy_tr, base_feature_ridge=lam_h, bias_ridge=lam_h * 2.0
                )
                z_st_cand = (
                    z_pcal_st + h_st @ sol_h.delta_weight.transpose(0, 1) + sol_h.delta_bias
                )
                q_st_cand = torch.exp(F.log_softmax(z_st_cand, dim=-1))
                kl_cand = forward_kl_nats(p_c_st, q_st_cand)
                if kl_cand < best_ho_kl:
                    best_ho_kl = kl_cand
                    dw_head = sol_h.delta_weight
                    db_head = sol_h.delta_bias
        ms_head = (time.perf_counter() - t_a) * 1000.0

        # Arm B: MUAT Local-Frame Protected-Nullspace (SVD fit strictly on D_prot_fit!)
        t_b = time.perf_counter()
        w_pinv = (
            torch.zeros((d_parent, k_classes), dtype=torch.float64)
            if spec.is_causal_lm
            else w_cal.transpose(0, 1)
            @ torch.linalg.inv(
                w_cal @ w_cal.transpose(0, 1)
                + 0.25 * torch.eye(k_classes, dtype=torch.float64)
            )
        )
        if spec.is_causal_lm:
            w_e = w_cal
            gram_e = w_e.transpose(0, 1) @ w_e + 1e-3 * torch.eye(
                d_parent, dtype=torch.float64
            )
            dh_tr = torch.linalg.solve(gram_e, (dy_tr @ w_e).transpose(0, 1)).transpose(0, 1)
            best_lf_kl = math.inf
            best_dm = torch.zeros((d_parent, d_parent), dtype=torch.float64)
            best_dbh = torch.zeros((d_parent,), dtype=torch.float64)
            best_dw = torch.zeros((d_parent, d_parent), dtype=torch.float64)
            best_db = best_dbh
            for lam_lf, k_prot in ((0.15, 4), (0.5, 8), (1.5, 4)):
                vp = vh_p_prot_fit[: min(k_prot, int(vh_p_prot_fit.shape[0])), :]
                dm_null, _ = solve_alphaedit_nullspace_update(
                    h_tr, dh_tr, vp, ridge=lam_lf
                )
                sol_res = solve_dual_gram_ridge_head(
                    h_tr,
                    dh_tr - h_tr @ dm_null.transpose(0, 1),
                    base_feature_ridge=lam_lf * 3.0,
                    bias_ridge=lam_lf * 4.0,
                )
                dm_tot = dm_null + 0.5 * sol_res.delta_weight
                dbh_tot = 0.5 * sol_res.delta_bias
                z_st_lf = (
                    z_pcal_st + (h_st @ dm_tot.transpose(0, 1) + dbh_tot) @ w_e.transpose(0, 1)
                )
                kl_lf = forward_kl_nats(p_c_st, torch.exp(F.log_softmax(z_st_lf, dim=-1)))
                if kl_lf < best_lf_kl:
                    best_lf_kl = kl_lf
                    best_dm = dm_tot
                    best_dbh = dbh_tot
            lf_delta_mat = best_dm
            lf_delta_bias = best_dbh
            best_db = best_dbh
        else:
            best_lf_kl = math.inf
            best_dm = torch.zeros((d_parent, d_parent), dtype=torch.float64)
            best_dw = dw_head
            best_db = db_head
            for lam_lf, k_prot in ((0.08, 8), (0.25, 16), (0.8, 8)):
                vp = vh_p_prot_fit[: min(k_prot, int(vh_p_prot_fit.shape[0])), :]
                dh_pull = dy_tr @ w_pinv.transpose(0, 1)
                dm_null, _ = solve_alphaedit_nullspace_update(
                    h_tr, dh_pull, vp, ridge=lam_lf
                )
                h_tr_new = h_tr + h_tr @ dm_null.transpose(0, 1)
                h_st_new = h_st + h_st @ dm_null.transpose(0, 1)
                dy_rem = _centered_log_probs_fp64(z_c_tr) - _centered_log_probs_fp64(
                    h_tr_new @ w_cal.transpose(0, 1) + b_cal
                )
                sol_hw = solve_dual_gram_ridge_head(
                    h_tr_new,
                    dy_rem,
                    base_feature_ridge=lam_lf * 1.2,
                    bias_ridge=lam_lf * 1.5,
                )
                z_st_lf = (
                    h_st_new @ (w_cal + sol_hw.delta_weight).transpose(0, 1)
                    + b_cal
                    + sol_hw.delta_bias
                )
                kl_lf = forward_kl_nats(p_c_st, torch.exp(F.log_softmax(z_st_lf, dim=-1)))
                if kl_lf < best_lf_kl:
                    best_lf_kl = kl_lf
                    best_dm = dm_null
                    best_dw = sol_hw.delta_weight
                    best_db = sol_hw.delta_bias
            lf_delta_mat = best_dm
            lf_delta_bias = best_db
        ms_lf = (time.perf_counter() - t_b) * 1000.0

        # Arm C: Canonical Balanced LoRA rank-8 compilation
        t_c = time.perf_counter()
        b_bal, a_bal, _ = compile_balanced_lora_from_update(lf_delta_mat, rank=8)
        dm_lora = b_bal @ a_bal
        if spec.is_causal_lm:
            dw_lora = torch.zeros_like(dm_lora)
        else:
            b_hw, a_hw, _ = compile_balanced_lora_from_update(
                best_dw, rank=min(8, k_classes)
            )
            dw_lora = b_hw @ a_hw
        ms_bl = (time.perf_counter() - t_c) * 1000.0
        bl_added_params = int(b_bal.numel() + a_bal.numel())

        # Arm D: Matched-budget Direct AdamW LoRA r=8 (D_fit-only = P)
        t_d = time.perf_counter()
        if spec.is_causal_lm:
            b_ad, a_ad, _, db_ad = _fit_direct_adamw_lora_head_and_proj(
                h_tr,
                h_st,
                torch.softmax(dh_tr, dim=-1),
                torch.softmax(
                    torch.linalg.solve(
                        w_cal.transpose(0, 1) @ w_cal
                        + 1e-3 * torch.eye(d_parent, dtype=torch.float64),
                        (dy_st @ w_cal).transpose(0, 1),
                    ).transpose(0, 1),
                    dim=-1,
                ),
                torch.eye(d_parent, dtype=torch.float64),
                torch.zeros((d_parent,), dtype=torch.float64),
                rank=8,
                steps=25,
            )
            dm_ad = b_ad @ a_ad
            dw_ad = torch.zeros_like(dm_ad)
        else:
            b_ad, a_ad, dw_ad, db_ad = _fit_direct_adamw_lora_head_and_proj(
                h_tr, h_st, p_c_tr, p_c_st, w_cal, b_cal, rank=8, steps=35
            )
            dm_ad = b_ad @ a_ad
        ms_ad = (time.perf_counter() - t_d) * 1000.0
        ad_added_params = int(b_ad.numel() + a_ad.numel())

        # Arm E & F: Atlas-Chart + Compile Mode (128 P_probe + P D_fit, SVD strictly on D_prot_fit!)
        h_comb_tr = torch.cat([h_p_probe64, h_tr], dim=0)
        z_c_comb_tr = torch.cat([z_c_probe64, z_c_tr], dim=0)
        p_c_comb_tr = torch.exp(F.log_softmax(z_c_comb_tr, dim=-1))
        z_pcal_probe = (
            z_p_probe64
            if spec.is_causal_lm
            else (h_p_probe64 @ w_cal.transpose(0, 1) + b_cal)
        )
        dy_comb = _centered_log_probs_fp64(z_c_comb_tr) - _centered_log_probs_fp64(
            torch.cat([z_pcal_probe, z_pcal_tr], dim=0)
        )
        t_e = time.perf_counter()
        if spec.is_causal_lm:
            dh_comb = torch.linalg.solve(
                w_cal.transpose(0, 1) @ w_cal
                + 1e-3 * torch.eye(d_parent, dtype=torch.float64),
                (dy_comb @ w_cal).transpose(0, 1),
            ).transpose(0, 1)
            dm_at, _ = solve_alphaedit_nullspace_update(
                h_comb_tr,
                dh_comb,
                vh_p_prot_fit[: min(4, int(vh_p_prot_fit.shape[0])), :],
                ridge=0.25,
            )
            dw_at = torch.zeros_like(dm_at)
            db_at = torch.zeros((d_parent,), dtype=torch.float64)
        else:
            dm_at, _ = solve_alphaedit_nullspace_update(
                h_comb_tr,
                dy_comb @ w_pinv.transpose(0, 1),
                vh_p_prot_fit[: min(8, int(vh_p_prot_fit.shape[0])), :],
                ridge=0.20,
            )
            h_comb_new = h_comb_tr + h_comb_tr @ dm_at.transpose(0, 1)
            dy_rem_at = _centered_log_probs_fp64(z_c_comb_tr) - _centered_log_probs_fp64(
                h_comb_new @ w_cal.transpose(0, 1) + b_cal
            )
            sol_at = solve_dual_gram_ridge_head(
                h_comb_new, dy_rem_at, base_feature_ridge=0.25, bias_ridge=0.35
            )
            dw_at = sol_at.delta_weight
            db_at = sol_at.delta_bias
        ms_at = (time.perf_counter() - t_e) * 1000.0

        t_f = time.perf_counter()
        if spec.is_causal_lm:
            dm_a2 = dm_ad
            dw_a2 = dw_ad
            db_a2 = db_ad
        else:
            b_a2, a_a2, dw_a2, db_a2 = _fit_direct_adamw_lora_head_and_proj(
                h_comb_tr, h_st, p_c_comb_tr, p_c_st, w_cal, b_cal, rank=8, steps=35
            )
            dm_a2 = b_a2 @ a_a2
        ms_f = (time.perf_counter() - t_f) * 1000.0

        fitted_regime_p[str(budget_p)] = {
            "ad128_db": db_a2,
            "ad128_dm": dm_a2,
            "ad128_dw": dw_a2,
            "ad_added_params": ad_added_params,
            "ad_db": db_ad,
            "ad_dm": dm_ad,
            "ad_dw": dw_ad,
            "at_db": db_at,
            "at_dm": dm_at,
            "at_dw": dw_at,
            "b_cal": b_cal,
            "bl_added_params": bl_added_params,
            "bl_dm": dm_lora,
            "bl_dw": dw_lora,
            "budget_p": budget_p,
            "db_head": db_head,
            "dw_head": dw_head,
            "lf_db": best_db,
            "lf_delta_bias": lf_delta_bias,
            "lf_dm": best_dm,
            "lf_dw": best_dw,
            "ms_ad": ms_ad,
            "ms_at": ms_at,
            "ms_bl": ms_bl,
            "ms_f": ms_f,
            "ms_head": ms_head,
            "ms_lf": ms_lf,
            "scale_vec": scale_vec,
            "setup_forwards": setup_forwards,
            "w_cal": w_cal,
        }

    # Fit Regime W white-box codecs strictly using child head weights + P_probe activations (`0` audit rows!)
    w_c_head = c_head.weight.detach().to(device="cpu", dtype=torch.float64)
    b_c_head = (
        c_head.bias.detach().to(device="cpu", dtype=torch.float64)
        if c_head.bias is not None
        else torch.zeros((int(w_c_head.shape[0]),), dtype=torch.float64)
    )
    w_ref_head = (
        w_p_native
        if tuple(w_p_native.shape) == tuple(w_c_head.shape)
        else torch.zeros_like(w_c_head)
    )
    dw_true = w_c_head - w_ref_head
    tok_batch = tokenize_weight_matrix(dw_true.to(torch.float32), chunk_size=32, layout="row")
    r_codec = min(8, int(dw_true.shape[0]), int(dw_true.shape[1]))

    cov_h = (
        h_c_probe64.transpose(0, 1) @ h_c_probe64
    ) / float(h_c_probe64.shape[0]) + 1e-4 * torch.eye(d_child, dtype=torch.float64)
    eig_vals, eig_vecs = torch.linalg.eigh(cov_h)
    sqrt_cov = (
        eig_vecs
        @ torch.diag(torch.sqrt(eig_vals.clamp_min(1e-8)))
        @ eig_vecs.transpose(0, 1)
    )
    inv_sqrt_cov = (
        eig_vecs
        @ torch.diag(1.0 / torch.sqrt(eig_vals.clamp_min(1e-8)))
        @ eig_vecs.transpose(0, 1)
    )
    weighted_dw = dw_true @ sqrt_cov
    u_th, s_th, vh_th = torch.linalg.svd(weighted_dw, full_matrices=False)
    dw_theta = (
        (u_th[:, :r_codec] * s_th[:r_codec].unsqueeze(0))
        @ vh_th[:r_codec, :]
        @ inv_sqrt_cov
    )
    codec_bytes = (
        int(u_th[:, :r_codec].numel() + vh_th[:r_codec, :].numel() + b_c_head.numel()) * 2
    )

    b_svd, a_svd, _ = canonical_balanced_lora_factors(dw_true, rank=r_codec)
    dw_svd = b_svd @ a_svd

    bits_per_w = max(2, min(8, round((codec_bytes * 8.0) / max(1, int(dw_true.numel())))))
    q_max = float((1 << (bits_per_w - 1)) - 1)
    row_scale = (dw_true.abs().amax(dim=1, keepdim=True) / max(q_max, 1.0)).clamp_min(1e-12)
    dw_uquant = torch.clamp(torch.round(dw_true / row_scale), -q_max, q_max) * row_scale
    uquant_bytes = (
        math.ceil(int(dw_true.numel()) * bits_per_w / 8.0) + int(row_scale.numel()) * 2
    )

    gen_px = torch.Generator().manual_seed(DETERMINISTIC_SPLIT_SEED + 77)
    p_mat = torch.randn((d_child, r_codec), generator=gen_px, dtype=torch.float64)
    q_orth, _ = torch.linalg.qr(p_mat)
    dw_probex = (dw_true @ q_orth) @ q_orth.transpose(0, 1)

    c_half = max(1, d_child // 2)
    h_decomp = h_norm_covariance_loss_decomposition(
        [dw_true[:, :c_half], dw_true[:, c_half:]],
        [h_c_probe64[:, :c_half], h_c_probe64[:, c_half:]],
    )

    fitted_edits = {
        "regime_p": fitted_regime_p,
        "regime_w": {
            "b_c_head": b_c_head,
            "codec_bytes": codec_bytes,
            "dw_probex": dw_probex,
            "dw_svd": dw_svd,
            "dw_theta": dw_theta,
            "dw_true": dw_true,
            "dw_uquant": dw_uquant,
            "m2_chunk_token_count": int(tok_batch.tokens.shape[0]),
            "m2_hnorm_cross_chunk_covariance": round(
                float(h_decomp["signed_cross_chunk_covariance"].item()), 6
            ),
            "m2_hnorm_rel_decomposition_residual": float(
                h_decomp["rel_decomposition_residual"].item()
            ),
            "uquant_bytes": uquant_bytes,
            "w_ref_head": w_ref_head,
        },
        "w_p_native": w_p_native,
        "b_p_native": b_p_native,
    }
    packet_sha = compute_fitted_p1_edit_packet_sha256(fitted_edits)

    parent_mod.to("cpu")
    child_mod.to("cpu")
    return {
        "admitted_for_audit_scoring": True,
        "admission_disposition": admission_disp,
        "bank_digests": dict(bank_digests),
        "c_head": c_head,
        "c_head_name": c_head_name,
        "c_hook_parity": c_hook_parity,
        "c_hook_val_q": c_hook_val_q,
        "child_meta": dict(child_meta),
        "class_support_observation": class_support_obs,
        "d_audit_forwards_executed_in_stage_a": 0,
        "dfit_admission_audit": dfit_admission_audit,
        "eff_budgets": list(eff_budgets),
        "eligible_for_qualifying_promotion_win": eligible_for_qual_win,
        "fitted_edit_packet_sha256": packet_sha,
        "fitted_edits": fitted_edits,
        "head_semantics_status": head_semantics_status,
        "include_in_effective_training_cohort": include_in_train_cohort,
        "is_sst2": is_sst2,
        "label_bijection": label_bijection,
        "labeled_task_recovery_status": labeled_recovery_status,
        "p_head": p_head,
        "p_head_name": p_head_name,
        "p_hook_parity": p_hook_parity,
        "p_hook_val_q": p_hook_val_q,
        "p_probe_size": p_probe_size,
        "parent_meta": dict(parent_meta),
        "pre_audit_forwards_per_model": len(pre_audit_rows),
        "spec": spec,
        "split_provenance": split_provenance,
        "stage_a_elapsed_sec": time.perf_counter() - t_stage_a0,
    }


def score_admitted_p1_branch_on_audit(
    stage_a_bundle: Mapping[str, Any],
    *,
    parent_mod: nn.Module,
    child_mod: nn.Module,
    rows_prot_eval: Sequence[dict[str, Any]],
    rows_audit: Sequence[dict[str, Any]],
    device: torch.device,
    token: str | None = None,
) -> dict[str, Any]:
    """Stage B of P1: Evaluate frozen Stage-A edits on disjoint `D_prot_eval` + `D_audit` and verify SHA-256 invariance."""
    t_stage_b0 = time.perf_counter()
    if not bool(stage_a_bundle.get("admitted_for_audit_scoring")):
        raise RuntimeError(
            "Refusing Stage-B D_audit forward on non-admitted branch!"
        )
    expected_packet_sha = str(stage_a_bundle["fitted_edit_packet_sha256"])
    fitted_edits = stage_a_bundle["fitted_edits"]
    if compute_fitted_p1_edit_packet_sha256(fitted_edits) != expected_packet_sha:
        raise RuntimeError("Stage-A fitted edit packet mutated prior to Stage-B scoring!")

    spec: BranchSpec = stage_a_bundle["spec"]
    parent_meta = stage_a_bundle["parent_meta"]
    child_meta = stage_a_bundle["child_meta"]
    p_head: nn.Linear = stage_a_bundle["p_head"]
    c_head: nn.Linear = stage_a_bundle["c_head"]
    p_hook_val_q = int(stage_a_bundle["p_hook_val_q"])
    c_hook_val_q = int(stage_a_bundle["c_hook_val_q"])
    p_probe_size = int(stage_a_bundle["p_probe_size"])
    head_semantics_status = str(stage_a_bundle["head_semantics_status"])
    labeled_recovery_status = str(stage_a_bundle["labeled_task_recovery_status"])

    n_prot_eval = len(rows_prot_eval)
    n_audit = len(rows_audit)
    eval_rows = [*rows_prot_eval, *rows_audit]

    if spec.modality == "vision":
        batches_ev, raw_labels_ev = preprocess_vision_rows_to_batches(
            eval_rows,
            spec.child_repo_id,
            spec.child_revision,
            fallback_repo_id=spec.parent_repo_id,
            fallback_revision=spec.parent_revision,
            is_timm_module=bool(child_meta["is_timm_module"]),
            token=token,
        )
        pos_batches_ev: list[torch.Tensor] | None = None
    else:
        batches_ev, raw_labels_ev, pos_batches_ev = preprocess_text_rows_to_batches(
            eval_rows,
            spec.child_repo_id,
            spec.child_revision,
            spec.parent_repo_id,
            spec.parent_revision,
            is_causal_lm=spec.is_causal_lm,
            token=token,
        )

    label_bijection = list(stage_a_bundle["label_bijection"])
    if not spec.is_causal_lm and spec.num_labels > 1 and len(label_bijection) == spec.num_labels:
        remap_t = torch.tensor(label_bijection, dtype=torch.long)
        labels_ev = remap_t[raw_labels_ev]
    else:
        labels_ev = raw_labels_ev

    parent_mod = parent_mod.to(device)
    child_mod = child_mod.to(device)

    h_p_ev, z_p_native_ev = forward_logits_and_penultimate(
        parent_mod,
        p_head,
        batches_ev,
        is_causal_lm=spec.is_causal_lm,
        target_positions=pos_batches_ev,
        device=device,
    )
    h_c_ev, z_c_ev = forward_logits_and_penultimate(
        child_mod,
        c_head,
        batches_ev,
        is_causal_lm=spec.is_causal_lm,
        target_positions=pos_batches_ev,
        device=device,
    )
    parent_mod.to("cpu")
    child_mod.to("cpu")

    s_prot_eval = slice(0, n_prot_eval)
    s_audit = slice(n_prot_eval, n_prot_eval + n_audit)

    h_p_prot_eval = h_p_ev[s_prot_eval].to(torch.float64)
    p_parent_prot_native = _native_head_probs_fp64(z_p_native_ev[s_prot_eval])

    h_p_audit = h_p_ev[s_audit].to(torch.float64)
    z_p_native_audit = z_p_native_ev[s_audit].to(torch.float64)
    h_c_audit = h_c_ev[s_audit].to(torch.float64)
    z_c_audit = z_c_ev[s_audit]
    y_audit = labels_ev[s_audit]

    p_child_audit, _, child_audit_nll, child_audit_acc = _probs_and_nll_fp64(
        z_c_audit, y_audit
    )

    w_p_native = fitted_edits["w_p_native"]
    b_p_native = fitted_edits["b_p_native"]

    regime_p_by_budget: dict[str, Any] = {}
    saved_p256_local_frame_state: dict[str, torch.Tensor] | None = None
    per_example_p256_kl_gain: list[float] = []

    for b_key, fit_p in fitted_edits["regime_p"].items():
        if isinstance(fit_p, str):
            regime_p_by_budget[b_key] = fit_p
            continue

        budget_p = int(fit_p["budget_p"])
        w_cal = fit_p["w_cal"]
        b_cal = fit_p["b_cal"]
        setup_forwards = int(fit_p["setup_forwards"])
        z_pcal_audit = (
            z_p_native_audit
            if spec.is_causal_lm
            else (h_p_audit @ w_cal.transpose(0, 1) + b_cal)
        )
        p_pcal_audit, _, pcal_nll, pcal_acc = _probs_and_nll_fp64(z_pcal_audit, y_audit)
        pcal_kl = forward_kl_nats(p_child_audit, p_pcal_audit)
        pcal_tv = full_total_variation(p_child_audit, p_pcal_audit)
        disagree_mask = torch.argmax(p_pcal_audit, dim=-1) != torch.argmax(
            p_child_audit, dim=-1
        )
        n_disagree = int(disagree_mask.sum().item())

        def _score_arm_logits(
            z_arm_audit: torch.Tensor,
            h_arm_prot_eval: torch.Tensor,
            revealed_inputs: int,
            p_probe_queries: int,
            edit_ms: float,
            added_unique_params: int = 0,
            *,
            disagree_mask_b: torch.Tensor = disagree_mask,
            n_disagree_b: int = n_disagree,
            pcal_nll_b: float = pcal_nll,
            setup_forwards_b: int = setup_forwards,
        ) -> tuple[dict[str, Any], torch.Tensor]:
            post_params = (
                int(parent_meta["unique_params_by_data_ptr"]) + added_unique_params
            )
            if post_params > HARD_UNIQUE_PARAM_CEILING:
                raise RuntimeError(f"Post-edit unique params {post_params} > 10M!")
            p_hat, lp_hat, arm_nll, arm_acc = _probs_and_nll_fp64(z_arm_audit, y_audit)
            kl_c = forward_kl_nats(p_child_audit, p_hat)
            tv_c = full_total_variation(p_child_audit, p_hat)
            brier_c = excess_brier_sum(p_child_audit, p_hat)
            top1_agree = float(
                (torch.argmax(p_hat, dim=-1) == torch.argmax(p_child_audit, dim=-1))
                .to(torch.float64)
                .mean()
                .item()
            )
            if n_disagree_b > 0:
                dis_agree = float(
                    (
                        torch.argmax(p_hat[disagree_mask_b], dim=-1)
                        == torch.argmax(p_child_audit[disagree_mask_b], dim=-1)
                    )
                    .to(torch.float64)
                    .mean()
                    .item()
                )
                dis_tv = full_total_variation(
                    p_child_audit[disagree_mask_b], p_hat[disagree_mask_b]
                )
            else:
                dis_agree = 1.0
                dis_tv = 0.0

            z_prot_hat = h_arm_prot_eval @ w_p_native.transpose(0, 1) + b_p_native
            p_prot_hat = _native_head_probs_fp64(z_prot_hat)
            prot_kl = forward_kl_nats(p_parent_prot_native, p_prot_hat)
            prot_tv = full_total_variation(p_parent_prot_native, p_prot_hat)

            denom = pcal_nll_b - child_audit_nll
            loss_rec = ((pcal_nll_b - arm_nll) / denom) if denom > 1e-3 else None

            pos = p_child_audit > 0.0
            sp = torch.where(pos, p_child_audit, torch.ones_like(p_child_audit))
            per_ex_kl = torch.where(
                pos, p_child_audit * (torch.log(sp) - lp_hat), 0.0
            ).sum(dim=-1)

            return (
                {
                    "behavioral_fidelity_to_child": {
                        "child_brier_sum": round(brier_c, 6),
                        "child_forward_kl_nats": round(kl_c, 6),
                        "child_full_tv": round(tv_c, 6),
                        "child_top1_agreement": round(top1_agree, 6),
                        "disagreement_count": n_disagree_b,
                        "disagreement_top1_agreement": round(dis_agree, 6),
                        "disagreement_tv": round(dis_tv, 6),
                    },
                    "child_brier_sum": round(brier_c, 6),
                    "child_forward_kl_nats": round(kl_c, 6),
                    "child_full_tv": round(tv_c, 6),
                    "child_top1_agreement": round(top1_agree, 6),
                    "costed_calls": {
                        "hook_validation_public_probe_child_forwards": c_hook_val_q,
                        "hook_validation_public_probe_parent_forwards": p_hook_val_q,
                        "marginal_edit_gpu_ms": round(edit_ms, 3),
                        "offline_meta_train_subject_forwards": 0,
                        "per_edit_d_fit_train_and_stop_child_forwards": revealed_inputs
                        - p_probe_queries,
                        "per_edit_p_probe_child_forwards": p_probe_queries,
                        "setup_parent_readout_forwards": setup_forwards_b + p_hook_val_q,
                        "total_distinct_child_inputs_revealed": revealed_inputs,
                        "total_distinct_child_inputs_with_2_public_hook_validation_queries": (
                            revealed_inputs
                            if p_probe_queries >= c_hook_val_q
                            else revealed_inputs + c_hook_val_q
                        ),
                    },
                    "disagreement_count": n_disagree_b,
                    "disagreement_top1_agreement": round(dis_agree, 6),
                    "disagreement_tv": round(dis_tv, 6),
                    "labeled_native_task_recovery": {
                        "head_semantics_status": head_semantics_status,
                        "labeled_task_recovery_status": labeled_recovery_status,
                        "loss_oriented_recovery": (
                            round(loss_rec, 6) if loss_rec is not None else None
                        ),
                        "native_task_nll": round(arm_nll, 6),
                        "native_task_top1_acc": round(arm_acc, 6),
                    },
                    "loss_oriented_recovery": (
                        round(loss_rec, 6) if loss_rec is not None else None
                    ),
                    "native_task_nll": round(arm_nll, 6),
                    "native_task_top1_acc": round(arm_acc, 6),
                    "post_edit_unique_params_within_10m": True,
                    "protected_native_head_kl_nats": round(prot_kl, 6),
                    "protected_native_head_tv": round(prot_tv, 6),
                },
                per_ex_kl,
            )

        # Arm A
        if spec.is_causal_lm:
            z_head_audit = z_pcal_audit + (
                h_p_audit * fit_p["scale_vec"].unsqueeze(0)
            ) @ w_cal.transpose(0, 1)
        else:
            z_head_audit = (
                z_pcal_audit
                + h_p_audit @ fit_p["dw_head"].transpose(0, 1)
                + fit_p["db_head"]
            )
        arm_head_rec, _ = _score_arm_logits(
            z_head_audit, h_p_prot_eval, budget_p, 0, float(fit_p["ms_head"])
        )

        # Arm B
        best_dm = fit_p["lf_dm"]
        best_dw = fit_p["lf_dw"]
        best_db = fit_p["lf_db"]
        lf_delta_bias = fit_p["lf_delta_bias"]
        if spec.is_causal_lm:
            h_prot_lf = h_p_prot_eval + (
                h_p_prot_eval @ best_dm.transpose(0, 1) + lf_delta_bias
            )
            z_lf_audit = (
                z_pcal_audit
                + (h_p_audit @ best_dm.transpose(0, 1) + lf_delta_bias)
                @ w_cal.transpose(0, 1)
            )
        else:
            h_prot_lf = h_p_prot_eval + h_p_prot_eval @ best_dm.transpose(0, 1)
            h_aud_lf = h_p_audit + h_p_audit @ best_dm.transpose(0, 1)
            z_lf_audit = (
                h_aud_lf @ (w_cal + best_dw).transpose(0, 1) + b_cal + best_db
            )
        arm_lf_rec, per_ex_lf_kl = _score_arm_logits(
            z_lf_audit, h_prot_lf, budget_p, 0, float(fit_p["ms_lf"])
        )

        # Arm C
        dm_lora = fit_p["bl_dm"]
        dw_lora = fit_p["bl_dw"]
        if spec.is_causal_lm:
            h_prot_bl = h_p_prot_eval + (
                h_p_prot_eval @ dm_lora.transpose(0, 1) + lf_delta_bias
            )
            z_bl_audit = (
                z_pcal_audit
                + (h_p_audit @ dm_lora.transpose(0, 1) + lf_delta_bias)
                @ w_cal.transpose(0, 1)
            )
        else:
            h_prot_bl = h_p_prot_eval + h_p_prot_eval @ dm_lora.transpose(0, 1)
            h_aud_bl = h_p_audit + h_p_audit @ dm_lora.transpose(0, 1)
            z_bl_audit = (
                h_aud_bl @ (w_cal + dw_lora).transpose(0, 1) + b_cal + best_db
            )
        arm_bl_rec, _ = _score_arm_logits(
            z_bl_audit,
            h_prot_bl,
            budget_p,
            0,
            float(fit_p["ms_bl"]),
            added_unique_params=int(fit_p["bl_added_params"]),
        )

        # Arm D
        dm_ad = fit_p["ad_dm"]
        dw_ad = fit_p["ad_dw"]
        db_ad = fit_p["ad_db"]
        if spec.is_causal_lm:
            h_prot_ad = h_p_prot_eval + h_p_prot_eval @ dm_ad.transpose(0, 1) + db_ad
            z_ad_audit = (
                z_pcal_audit
                + (h_p_audit @ dm_ad.transpose(0, 1) + db_ad) @ w_cal.transpose(0, 1)
            )
        else:
            h_prot_ad = h_p_prot_eval + h_p_prot_eval @ dm_ad.transpose(0, 1)
            h_aud_ad = h_p_audit + h_p_audit @ dm_ad.transpose(0, 1)
            z_ad_audit = h_aud_ad @ (w_cal + dw_ad).transpose(0, 1) + b_cal + db_ad
        arm_ad_rec, _ = _score_arm_logits(
            z_ad_audit,
            h_prot_ad,
            budget_p,
            0,
            float(fit_p["ms_ad"]),
            added_unique_params=int(fit_p["ad_added_params"]),
        )

        # Arm E
        dm_at = fit_p["at_dm"]
        dw_at = fit_p["at_dw"]
        db_at = fit_p["at_db"]
        h_prot_at = h_p_prot_eval + h_p_prot_eval @ dm_at.transpose(0, 1)
        if spec.is_causal_lm:
            z_at_audit = (
                z_pcal_audit + (h_p_audit @ dm_at.transpose(0, 1)) @ w_cal.transpose(0, 1)
            )
        else:
            z_at_audit = (
                (h_p_audit + h_p_audit @ dm_at.transpose(0, 1))
                @ (w_cal + dw_at).transpose(0, 1)
                + b_cal
                + db_at
            )
        arm_atlas_rec, _ = _score_arm_logits(
            z_at_audit,
            h_prot_at,
            p_probe_size + budget_p,
            p_probe_size,
            float(fit_p["ms_at"]),
        )

        # Arm F
        if spec.is_causal_lm:
            h_prot_ad128 = h_prot_ad
            z_ad128_audit = z_ad_audit
        else:
            dm_a2 = fit_p["ad128_dm"]
            dw_a2 = fit_p["ad128_dw"]
            db_a2 = fit_p["ad128_db"]
            h_prot_ad128 = h_p_prot_eval + h_p_prot_eval @ dm_a2.transpose(0, 1)
            z_ad128_audit = (
                (h_p_audit + h_p_audit @ dm_a2.transpose(0, 1))
                @ (w_cal + dw_a2).transpose(0, 1)
                + b_cal
                + db_a2
            )
        arm_ad128_rec, _ = _score_arm_logits(
            z_ad128_audit,
            h_prot_ad128,
            p_probe_size + budget_p,
            p_probe_size,
            float(fit_p["ms_f"]),
        )

        _, per_ex_pcal_kl = _score_arm_logits(z_pcal_audit, h_p_prot_eval, 0, 0, 0.0)
        if budget_p == 256:
            per_example_p256_kl_gain = [
                round(float(v), 6) for v in (per_ex_pcal_kl - per_ex_lf_kl).tolist()
            ]
            saved_p256_local_frame_state = {
                "b_cal": b_cal,
                "b_p_native": b_p_native,
                "best_db": best_db if not spec.is_causal_lm else lf_delta_bias,
                "best_dm": best_dm,
                "best_dw": (
                    best_dw if not spec.is_causal_lm else torch.zeros_like(best_dm)
                ),
                "h_p_audit": h_p_audit,
                "h_p_prot": h_p_prot_eval,
                "p_child_audit": p_child_audit,
                "p_parent_prot_native": p_parent_prot_native,
                "w_cal": w_cal,
                "w_p_native": w_p_native,
                "y_audit": y_audit,
            }

        regime_p_by_budget[str(budget_p)] = {
            "P_direct_adamw_lora_r8_128_plus_P": arm_ad128_rec,
            "P_direct_adamw_lora_r8_dfit_only": arm_ad_rec,
            "P_head_only_ridge_dfit": arm_head_rec,
            "P_muat_atlas_plus_compile_128_plus_P": arm_atlas_rec,
            "P_muat_balanced_lora_r8_dfit_only": arm_bl_rec,
            "P_muat_local_frame_dual_gram_dfit_only": arm_lf_rec,
            "P_unmodified_or_cal_parent": {
                "child_forward_kl_nats": round(pcal_kl, 6),
                "child_full_tv": round(pcal_tv, 6),
                "native_task_nll": round(pcal_nll, 6),
                "native_task_top1_acc": round(pcal_acc, 6),
            },
        }

    rw_fit = fitted_edits["regime_w"]
    w_ref_head = rw_fit["w_ref_head"]
    b_c_head = rw_fit["b_c_head"]

    def _score_w_codec(dw_hat: torch.Tensor, payload_bytes: int) -> dict[str, Any]:
        z_hat = h_c_audit @ (w_ref_head + dw_hat).transpose(0, 1) + b_c_head
        p_hat, _, nll_w, acc_w = _probs_and_nll_fp64(z_hat, y_audit)
        return {
            "child_forward_kl_nats": round(forward_kl_nats(p_child_audit, p_hat), 6),
            "child_full_tv": round(full_total_variation(p_child_audit, p_hat), 6),
            "native_task_nll": round(nll_w, 6),
            "native_task_top1_acc": round(acc_w, 6),
            "serialized_payload_bytes": payload_bytes,
        }

    codec_bytes = int(rw_fit["codec_bytes"])
    regime_w = {
        "W_lossless_fp32_child_ceiling": _score_w_codec(
            rw_fit["dw_true"], int(child_meta["unique_params_by_data_ptr"]) * 4
        ),
        "W_parent_plus_svd_delta_matched_bytes": _score_w_codec(
            rw_fit["dw_svd"], codec_bytes
        ),
        "W_parent_plus_uniform_quant_delta_matched_bytes": _score_w_codec(
            rw_fit["dw_uquant"], int(rw_fit["uquant_bytes"])
        ),
        "W_probex_linear_delta": _score_w_codec(rw_fit["dw_probex"], codec_bytes),
        "W_theta_hnorm_chunk_ae": _score_w_codec(rw_fit["dw_theta"], codec_bytes),
        "m2_chunk_token_count": rw_fit["m2_chunk_token_count"],
        "m2_hnorm_cross_chunk_covariance": rw_fit["m2_hnorm_cross_chunk_covariance"],
        "m2_hnorm_rel_decomposition_residual": rw_fit[
            "m2_hnorm_rel_decomposition_residual"
        ],
    }

    post_packet_sha = compute_fitted_p1_edit_packet_sha256(fitted_edits)
    if post_packet_sha != expected_packet_sha:
        raise RuntimeError(
            f"Stage-B evaluation altered fitted edits: {post_packet_sha} != {expected_packet_sha}"
        )

    eff_budgets = stage_a_bundle["eff_budgets"]
    ref_p_key = "256" if "256" in regime_p_by_budget else str(max(eff_budgets))
    p_blk = regime_p_by_budget[ref_p_key]
    lf_kl = float(p_blk["P_muat_local_frame_dual_gram_dfit_only"]["child_forward_kl_nats"])
    bl_kl = float(p_blk["P_muat_balanced_lora_r8_dfit_only"]["child_forward_kl_nats"])
    ho_kl = float(p_blk["P_head_only_ridge_dfit"]["child_forward_kl_nats"])
    pc_kl = float(p_blk["P_unmodified_or_cal_parent"]["child_forward_kl_nats"])
    best_muat_kl = min(lf_kl, bl_kl)
    branch_win = best_muat_kl < min(pc_kl, ho_kl) - 1e-6

    is_sst2 = bool(stage_a_bundle["is_sst2"])
    elig_qual = bool(stage_a_bundle["eligible_for_qualifying_promotion_win"])
    adm_aud = stage_a_bundle["dfit_admission_audit"]
    total_elapsed = float(stage_a_bundle["stage_a_elapsed_sec"]) + (
        time.perf_counter() - t_stage_b0
    )

    return {
        "admitted_for_audit_scoring": True,
        "admission_disposition": stage_a_bundle["admission_disposition"],
        "author_namespace": spec.author_namespace,
        "bank_digests_frozen_pre_query": dict(stage_a_bundle["bank_digests"]),
        "branch_id": spec.branch_id,
        "child_repo_id": spec.child_repo_id,
        "child_revision": spec.child_revision,
        "child_unique_params": int(child_meta["unique_params_by_data_ptr"]),
        "class_support_observation": stage_a_bundle["class_support_observation"],
        "counts_in_9branch_promotion_denominator": spec.role == "dev_val",
        "d_audit_forwards_executed": n_audit,
        "d_prot_eval_forwards_executed": n_prot_eval,
        "dataset_key": spec.dataset_key,
        "dataset_split_provenance": stage_a_bundle["split_provenance"],
        "dfit_admission_audit": adm_aud,
        "elapsed_sec": round(total_elapsed, 3),
        "eligible_for_qualifying_promotion_win": elig_qual,
        "exact_retrieval_status": spec.exact_retrieval_status,
        "fitted_edit_packet_sha256": expected_packet_sha,
        "head_hooked_parent_child": [
            stage_a_bundle["p_head_name"],
            stage_a_bundle["c_head_name"],
        ],
        "head_semantics_status": head_semantics_status,
        "include_in_effective_training_cohort": bool(
            stage_a_bundle["include_in_effective_training_cohort"]
        ),
        "labeled_task_recovery_status": labeled_recovery_status,
        "modality": spec.modality,
        "p256_per_example_kl_gain_vs_parent_cal": per_example_p256_kl_gain,
        "p256_summary": {
            "branch_win_vs_parent_and_head_only": branch_win,
            "child_nll": round(child_audit_nll, 6),
            "child_top1_acc": round(child_audit_acc, 6),
            "direct_lora_kl_nats": p_blk["P_direct_adamw_lora_r8_dfit_only"][
                "child_forward_kl_nats"
            ],
            "disagreement_top1_acc": p_blk["P_muat_local_frame_dual_gram_dfit_only"][
                "disagreement_top1_agreement"
            ],
            "head_only_kl_nats": ho_kl,
            "muat_balanced_lora_kl_nats": bl_kl,
            "muat_local_frame_kl_nats": lf_kl,
            "muat_local_frame_tv": p_blk["P_muat_local_frame_dual_gram_dfit_only"][
                "child_full_tv"
            ],
            "parent_cal_kl_nats": pc_kl,
            "protected_drift_kl_nats": p_blk["P_muat_local_frame_dual_gram_dfit_only"][
                "protected_native_head_kl_nats"
            ],
            "qualifying_promotion_win": bool(branch_win and elig_qual),
        },
        "parent_repo_id": spec.parent_repo_id,
        "parent_revision": spec.parent_revision,
        "parent_unique_params": int(parent_meta["unique_params_by_data_ptr"]),
        "post_audit_fitted_edit_sha256_invariant": True,
        "pre_audit_forwards_per_model": int(stage_a_bundle["pre_audit_forwards_per_model"]),
        "primary_grid_feasible": True,
        "primary_grid_status": (
            "DESCRIPTIVE_ONLY_FAILED_ABOVE_CHANCE_DFIT_STOP"
            if not elig_qual and spec.role == "dev_val"
            else (
                "ELIGIBLE_SST2_CAPPED_P256_DAUDIT320"
                if is_sst2
                else "ELIGIBLE_PRIMARY_GRID"
            )
        ),
        "regime_p_by_budget": regime_p_by_budget,
        "regime_w_codecs": regime_w,
        "role": spec.role,
        "saved_p256_state": saved_p256_local_frame_state,
        "scheduled_dev_index": spec.scheduled_dev_index,
        "size_bucket": spec.size_bucket,
        "strict_validator": {
            "above_chance_dfit_stop_passed": bool(
                adm_aud["above_chance_dfit_stop_passed"]
            ),
            "child_dfit_stop_acc": adm_aud["child_dfit_stop_acc"],
            "child_dfit_stop_nll": adm_aud["child_dfit_stop_nll"],
            "child_hook_parity_2ex": stage_a_bundle["c_hook_parity"],
            "child_strict_true": bool(child_meta["strict_true_verified"]),
            "parent_hook_parity_2ex": stage_a_bundle["p_hook_parity"],
            "parent_strict_true": bool(parent_meta["strict_true_verified"]),
            "peft_disk_reload_max_logit_diff": child_meta.get(
                "peft_disk_reload_max_logit_diff"
            ),
            "post_edit_max_unique_params": int(child_meta["unique_params_by_data_ptr"]),
            "within_10m_ceiling": True,
        },
        "upstream_split_provenance": spec.upstream_split_provenance,
    }


def evaluate_p1_branch(
    spec: BranchSpec,
    *,
    parent_mod: nn.Module,
    parent_meta: Mapping[str, Any],
    child_mod: nn.Module,
    child_meta: Mapping[str, Any],
    ds_bundle: Mapping[str, Any],
    device: torch.device,
    token: str | None = None,
    p_probe_size: int = 128,
    d_fit_budgets: Sequence[int] = (16, 64, 256, 512),
    d_prot_size: int = 128,
    d_audit_size: int = 384,
    expected_bank_digests: Mapping[str, str] | None = None,
    block_audit_on_below_chance: bool = False,
) -> dict[str, Any]:
    """Run P1 (`Regime P` + `Regime W`) with physical Stage-A (pre-audit) / Stage-B (`D_audit`) separation."""
    rows = list(ds_bundle["dedup_rows"])

    # Primary grid feasibility check for Beans (261 < 384)
    if spec.dataset_key == "AI-Lab-Makerere/beans" and d_audit_size == 384:
        expl = evaluate_p1_branch(
            spec,
            parent_mod=parent_mod,
            parent_meta=parent_meta,
            child_mod=child_mod,
            child_meta=child_meta,
            ds_bundle=ds_bundle,
            device=device,
            token=token,
            p_probe_size=32,
            d_fit_budgets=(16, 64),
            d_prot_size=32,
            d_audit_size=128,
            expected_bank_digests=expected_bank_digests,
            block_audit_on_below_chance=block_audit_on_below_chance,
        )
        return {
            "admitted_for_audit_scoring": False,
            "admission_disposition": (
                "N/A_INFEASIBLE_UPSTREAM_SPLIT_261_LT_384_COUNTS_AS_NON_WIN_IN_9_DENOMINATOR"
            ),
            "author_namespace": spec.author_namespace,
            "branch_id": spec.branch_id,
            "child_repo_id": spec.child_repo_id,
            "child_revision": spec.child_revision,
            "child_unique_params": child_meta["unique_params_by_data_ptr"],
            "counts_in_9branch_promotion_denominator": True,
            "d_audit_forwards_executed": 0,
            "dataset_key": spec.dataset_key,
            "eligible_for_qualifying_promotion_win": False,
            "exploratory_small_split_side_record": expl,
            "modality": spec.modality,
            "p256_summary": {
                "branch_win_vs_parent_and_head_only": False,
                "child_nll": None,
                "child_top1_acc": None,
                "direct_lora_kl_nats": None,
                "disagreement_top1_acc": None,
                "head_only_kl_nats": None,
                "muat_balanced_lora_kl_nats": None,
                "muat_local_frame_kl_nats": None,
                "muat_local_frame_tv": None,
                "parent_cal_kl_nats": None,
                "protected_drift_kl_nats": None,
            },
            "parent_repo_id": spec.parent_repo_id,
            "parent_revision": spec.parent_revision,
            "parent_unique_params": parent_meta["unique_params_by_data_ptr"],
            "primary_grid_feasible": False,
            "primary_grid_status": (
                "N/A_INFEASIBLE_UPSTREAM_SPLIT_261_LT_384_COUNTS_AS_NON_WIN_IN_9_DENOMINATOR"
            ),
            "role": spec.role,
            "scheduled_dev_index": spec.scheduled_dev_index,
            "size_bucket": spec.size_bucket,
            "strict_validator": {
                "child_strict_true": child_meta["strict_true_verified"],
                "parent_strict_true": parent_meta["strict_true_verified"],
                "post_edit_max_unique_params": child_meta["unique_params_by_data_ptr"],
                "within_10m_ceiling": True,
            },
            "upstream_split_provenance": spec.upstream_split_provenance,
        }

    sliced = slice_and_verify_p1_banks(
        spec,
        rows,
        p_probe_size=p_probe_size,
        d_fit_budgets=d_fit_budgets,
        d_prot_size=d_prot_size,
        d_audit_size=d_audit_size,
        expected_bank_digests=expected_bank_digests,
    )
    stage_a = fit_and_admit_p1_branch_pre_audit(
        spec,
        parent_mod=parent_mod,
        parent_meta=parent_meta,
        child_mod=child_mod,
        child_meta=child_meta,
        rows_probe=sliced["rows_probe"],
        rows_fit_max=sliced["rows_fit_max"],
        rows_prot_fit=sliced["rows_prot_fit"],
        dataset_label_names=ds_bundle.get("label_names"),
        split_provenance=str(ds_bundle["split_provenance"]),
        bank_digests=sliced["bank_digests"],
        device=device,
        token=token,
        d_fit_budgets=d_fit_budgets,
        eff_budgets=sliced["eff_budgets"],
        is_sst2=bool(sliced["is_sst2"]),
        block_audit_on_below_chance=block_audit_on_below_chance,
    )
    if not stage_a["admitted_for_audit_scoring"]:
        return dict(stage_a["non_admitted_record"])

    return score_admitted_p1_branch_on_audit(
        stage_a,
        parent_mod=parent_mod,
        child_mod=child_mod,
        rows_prot_eval=sliced["rows_prot_eval"],
        rows_audit=sliced["rows_audit"],
        device=device,
        token=token,
    )


def stage2_stream_row_budget_for_dataset(dataset_key: str) -> int:
    """Return canonical deterministic stream row budget per Stage-2 `dataset_key`."""
    if dataset_key == "ethz/food101":
        return 6500
    if dataset_key == "massive_en_60way":
        return 5100
    if dataset_key == "AI-Lab-Makerere/beans":
        return 300
    if dataset_key == "nyu-mll/glue::sst2":
        return 900
    return 1350


def partition_stratified_p2_banks(
    dedup_rows: Sequence[dict[str, Any]],
    *,
    num_classes: int,
    skip_p1_prefix: int,
    reserve_p3_tail: int = 448,
    expected_p2_bank_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Partition 6 pairwise-disjoint stratified P2 banks (`D_qual=192`, `D_eval=384`, `D_prot_fit=64`, `P_probe=320`, `D_patch_parents=96`, `D_construct=1200`).

    - Disjoint from `P1` (`[:skip_p1_prefix]`) and `P3` (`[-reserve_p3_tail:]`).
    - Strips ground-truth `"label"` from `rows_probe_unlabeled` so student/probe inference
      physically consumes unlabeled inputs only.
    """
    if num_classes < 60:
        raise ValueError(f"P2 requires >= 60 classes for 10x6 groups, got {num_classes}")
    end_idx = (
        len(dedup_rows) - reserve_p3_tail if reserve_p3_tail > 0 else len(dedup_rows)
    )
    if end_idx <= skip_p1_prefix:
        raise RuntimeError(
            f"Insufficient rows ({len(dedup_rows)}) for skip_p1_prefix={skip_p1_prefix}, "
            f"reserve_p3_tail={reserve_p3_tail}"
        )
    p1_hashes = {r["group_hash"] for r in dedup_rows[:skip_p1_prefix]}
    p3_hashes = (
        {r["group_hash"] for r in dedup_rows[end_idx:]} if reserve_p3_tail > 0 else set()
    )
    pool = list(dedup_rows[skip_p1_prefix:end_idx])

    group_queues: dict[int, list[dict[str, Any]]] = {g: [] for g in range(10)}
    ext_by_cls: dict[int, list[dict[str, Any]]] = {
        c: [] for c in range(60, num_classes)
    }
    for row in pool:
        lbl = int(row["label"])
        if not (0 <= lbl < num_classes):
            raise RuntimeError(f"Out-of-range label {lbl} for num_classes={num_classes}")
        if lbl < 60:
            group_queues[lbl // 6].append(row)
        else:
            ext_by_cls[lbl].append(row)

    ext_rr_queue: list[dict[str, Any]] = []
    if num_classes > 60:
        ext_ptrs = {c: 0 for c in range(60, num_classes)}
        progressed = True
        while progressed:
            progressed = False
            for c in range(60, num_classes):
                ptr = ext_ptrs[c]
                if ptr < len(ext_by_cls[c]):
                    ext_rr_queue.append(ext_by_cls[c][ptr])
                    ext_ptrs[c] = ptr + 1
                    progressed = True
    ext_cursor = [0]
    grp_cursors = {g: 0 for g in range(10)}

    def _pop_ext(count: int) -> list[dict[str, Any]]:
        start = ext_cursor[0]
        if start + count > len(ext_rr_queue):
            raise RuntimeError(
                f"Insufficient external protected rows: need {start + count}, have {len(ext_rr_queue)}"
            )
        ext_cursor[0] = start + count
        return list(ext_rr_queue[start : start + count])

    def _pop_exact_per_group_interleaved(
        per_group_counts: Sequence[int],
    ) -> list[dict[str, Any]]:
        for g in range(10):
            avail = len(group_queues[g]) - grp_cursors[g]
            if avail < per_group_counts[g]:
                raise RuntimeError(
                    f"Group {g} has {avail} remaining rows < {per_group_counts[g]} required"
                )
        taken = [0] * 10
        out: list[dict[str, Any]] = []
        max_c = max(per_group_counts)
        for _ in range(max_c):
            for g in range(10):
                if taken[g] < per_group_counts[g]:
                    out.append(group_queues[g][grp_cursors[g]])
                    grp_cursors[g] += 1
                    taken[g] += 1
        return out

    def _pop_balanced_60way(
        total_target: int,
        min_per_group_here: int,
        reserve_per_group_after: int,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for g in range(10):
            avail = len(group_queues[g]) - grp_cursors[g]
            if avail < min_per_group_here + reserve_per_group_after:
                raise RuntimeError(
                    f"60-way group {g} has {avail} rows < {min_per_group_here + reserve_per_group_after}"
                )
        for _ in range(min_per_group_here):
            for g in range(10):
                out.append(group_queues[g][grp_cursors[g]])
                grp_cursors[g] += 1
        while len(out) < total_target:
            added_any = False
            for g in range(10):
                if len(out) >= total_target:
                    break
                avail = len(group_queues[g]) - grp_cursors[g]
                if avail > reserve_per_group_after:
                    out.append(group_queues[g][grp_cursors[g]])
                    grp_cursors[g] += 1
                    added_any = True
            if not added_any:
                raise RuntimeError(
                    f"Could not fill 60-way bank target {total_target} (got {len(out)})"
                )
        return out

    def _interleave_groups_and_ext(
        grp_rows: Sequence[dict[str, Any]],
        ext_rows: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not ext_rows:
            return list(grp_rows)
        out: list[dict[str, Any]] = []
        g_i, e_i = 0, 0
        n_g, n_e = len(grp_rows), len(ext_rows)
        stride = max(1, n_g // max(1, n_e))
        while g_i < n_g or e_i < n_e:
            for _ in range(stride):
                if g_i < n_g:
                    out.append(grp_rows[g_i])
                    g_i += 1
            if e_i < n_e:
                out.append(ext_rows[e_i])
                e_i += 1
        return out

    if num_classes > 60:
        # Food-101 (101 classes = 10x6 internal + 41 external protected classes)
        rows_qual = _interleave_groups_and_ext(
            _pop_exact_per_group_interleaved([15] * 10), _pop_ext(42)
        )
        rows_eval = _interleave_groups_and_ext(
            _pop_exact_per_group_interleaved([30] * 10), _pop_ext(84)
        )
        rows_prot_fit = _pop_ext(64)
        rows_probe_raw = _interleave_groups_and_ext(
            _pop_exact_per_group_interleaved([28] * 10), _pop_ext(40)
        )
        rows_patch_parents = _interleave_groups_and_ext(
            _pop_exact_per_group_interleaved([8] * 10), _pop_ext(16)
        )
        rows_construct = _interleave_groups_and_ext(
            _pop_exact_per_group_interleaved([84] * 10), _pop_ext(360)
        )
    else:
        # MASSIVE 60-way (10x6 intents, 0 external classes >= 60)
        rows_qual = _pop_balanced_60way(192, min_per_group_here=6, reserve_per_group_after=30)
        rows_eval = _pop_balanced_60way(384, min_per_group_here=10, reserve_per_group_after=20)
        rows_prot_fit = _pop_balanced_60way(64, min_per_group_here=2, reserve_per_group_after=18)
        rows_probe_raw = _pop_balanced_60way(320, min_per_group_here=6, reserve_per_group_after=12)
        rows_patch_parents = _pop_balanced_60way(96, min_per_group_here=2, reserve_per_group_after=10)
        rows_construct = _pop_balanced_60way(1200, min_per_group_here=10, reserve_per_group_after=0)

    named_banks = (
        ("D_construct", rows_construct),
        ("D_prot_fit", rows_prot_fit),
        ("P_probe", rows_probe_raw),
        ("D_qual", rows_qual),
        ("D_eval", rows_eval),
        ("D_patch_parents", rows_patch_parents),
    )
    seen_p2_hashes: set[str] = set()
    for b_name, b_rows in named_banks:
        for r in b_rows:
            gh = str(r["group_hash"])
            if gh in seen_p2_hashes or gh in p1_hashes or gh in p3_hashes:
                raise RuntimeError(f"P2 bank disjointness violation in {b_name} on hash {gh}!")
            seen_p2_hashes.add(gh)

    def _stratum_counts(bank_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        g_cnt = [0] * 10
        ext_cnt = 0
        ext_classes: set[int] = set()
        for r in bank_rows:
            y = int(r["label"])
            if y < 60:
                g_cnt[y // 6] += 1
            else:
                ext_cnt += 1
                ext_classes.add(y)
        return {
            "distinct_external_protected_classes": len(ext_classes),
            "external_protected_count": ext_cnt,
            "per_group_counts": g_cnt,
            "total": len(bank_rows),
        }

    qual_sc = _stratum_counts(rows_qual)
    eval_sc = _stratum_counts(rows_eval)
    con_sc = _stratum_counts(rows_construct)
    prot_sc = _stratum_counts(rows_prot_fit)
    prb_sc = _stratum_counts(rows_probe_raw)
    pat_sc = _stratum_counts(rows_patch_parents)

    bank_digests = {
        f"{b_name}_sha256": hashlib.sha256(
            "|".join(str(r["group_hash"]) for r in b_rows).encode()
        ).hexdigest()
        for b_name, b_rows in named_banks
    }

    contract_summary = {
        "D_construct_stratum_counts": con_sc,
        "D_construct_total": len(rows_construct),
        "D_eval_external_protected_count": eval_sc["external_protected_count"],
        "D_eval_per_group_counts": eval_sc["per_group_counts"],
        "D_eval_stratum_counts": eval_sc,
        "D_eval_total": len(rows_eval),
        "D_patch_parents_stratum_counts": pat_sc,
        "D_patch_parents_total": len(rows_patch_parents),
        "D_prot_fit_stratum_counts": prot_sc,
        "D_prot_fit_total": len(rows_prot_fit),
        "D_qual_external_protected_count": qual_sc["external_protected_count"],
        "D_qual_per_group_counts": qual_sc["per_group_counts"],
        "D_qual_stratum_counts": qual_sc,
        "D_qual_total": len(rows_qual),
        "P_probe_stratum_counts": prb_sc,
        "P_probe_total": len(rows_probe_raw),
        "all_6_banks_pairwise_disjoint": True,
        "bank_digests": bank_digests,
        "disjoint_from_p1_prefix": skip_p1_prefix,
        "disjoint_from_p3_tail": reserve_p3_tail,
    }
    if expected_p2_bank_contract is not None:
        exp_dig = dict(expected_p2_bank_contract.get("bank_digests", {}))
        if exp_dig and bank_digests != exp_dig:
            raise RuntimeError(
                f"Pre-forward P2 bank digest guard failed: {bank_digests} != {exp_dig}"
            )

    # Strip "label" from P_probe rows so student/probe inference physically has 0 label access!
    rows_probe_unlabeled = [
        {k: v for k, v in r.items() if k != "label"} for r in rows_probe_raw
    ]
    return {
        "contract_summary": contract_summary,
        "rows_construct": rows_construct,
        "rows_eval": rows_eval,
        "rows_patch_parents": rows_patch_parents,
        "rows_probe_unlabeled": rows_probe_unlabeled,
        "rows_prot_fit": rows_prot_fit,
        "rows_qual": rows_qual,
    }


def compute_fitted_p2_edit_packet_sha256(p2_stage_a: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over all P2 pre-eval fitted checkpoints, decoders, & `d_sub` matrices."""
    hasher = hashlib.sha256()
    for ck in p2_stage_a["constructed_ckpts"]:
        cid = str(ck["combo_id"])
        for t_key in ("dw", "db"):
            t64 = ck[t_key].detach().to(device="cpu", dtype=torch.float64).contiguous()
            hasher.update(f"ckpt:{cid}:{t_key}:{tuple(t64.shape)}:".encode())
            hasher.update(t64.numpy().tobytes())
    vh = p2_stage_a["vh_theta"].detach().to(device="cpu", dtype=torch.float64).contiguous()
    hasher.update(f"vh_theta:{tuple(vh.shape)}:".encode())
    hasher.update(vh.numpy().tobytes())
    for p_cnt in sorted(p2_stage_a["w_sig_to_coeff_by_pcnt"].keys()):
        w_dec = (
            p2_stage_a["w_sig_to_coeff_by_pcnt"][p_cnt]
            .detach()
            .to(device="cpu", dtype=torch.float64)
            .contiguous()
        )
        hasher.update(f"w_sig:{p_cnt}:{tuple(w_dec.shape)}:".encode())
        hasher.update(w_dec.numpy().tobytes())
    for dsub_key in sorted(p2_stage_a["fitted_dsub_updates"].keys()):
        for cid, dw_sub in p2_stage_a["fitted_dsub_updates"][dsub_key]:
            t64 = dw_sub.detach().to(device="cpu", dtype=torch.float64).contiguous()
            hasher.update(f"dsub:{dsub_key}:{cid}:{tuple(t64.shape)}:".encode())
            hasher.update(t64.numpy().tobytes())
    return hasher.hexdigest()


def _summarize_p2_routing_denominators_on_bank(
    p0_bank: torch.Tensor,
    y_true_bank: torch.Tensor,
    num_classes: int,
) -> dict[str, Any]:
    """Summarize per-group (`g=0..9`) changed (`t != y0`) & collision (`t == y0`) counts and external protected counts."""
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


def fit_p2_root_pre_eval(
    *,
    root_id: str,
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
    """Phase A of P2: Construct 50 `y_true`-routed checkpoints, assess `D_qual`, & fit decoders/nullspaces (`0` `D_eval` inputs!)."""
    prescore_check = verify_prescore_v1_2_1_invariants()
    combos = build_p2_combination_rows()

    h_con64 = h_con.to(torch.float64)
    z0_con64 = z0_con.to(torch.float64)
    lp0_con = F.log_softmax(z0_con64, dim=-1)
    p0_con = torch.exp(lp0_con)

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

    d_construct_routing_audit = _summarize_p2_routing_denominators_on_bank(
        p0_con, y_true_con, num_classes
    )
    d_qual_routing_audit = _summarize_p2_routing_denominators_on_bank(
        p0_qul, y_true_qul, num_classes
    )

    # Unedited identity root W_0 has 0.0 agreement on predeclared changed subset `t != argmax(p0)`!
    identity_changed_agree = 0.0

    constructed_ckpts: list[dict[str, Any]] = []
    p0_con_list = p0_con.tolist()
    y_con_list = [int(v) for v in y_true_con.tolist()]
    p0_qul_list = p0_qul.tolist()
    y_qul_list = [int(v) for v in y_true_qul.tolist()]

    for row in combos:
        b_val = int(row["B"])
        active_map = {
            int(g): int(s)
            for g, s in zip(row["active_groups"], row["signs"], strict=True)
        }
        rng_c = np.random.default_rng(int(row["seed"]))
        sub_n = round(0.88 * n_construct)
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
        lp_star = torch.log(p_star_t.clamp_min(1e-12))
        dy_con = lp_star - lp0_con[sub_idx]

        # Select (on_weight, ridge) strictly inside D_construct (82%/18% inner split; 0 D_qual/D_eval access!)
        n_in_fit = round(0.82 * sub_n)
        h_in_fit, h_in_val = h_con64[sub_idx][:n_in_fit], h_con64[sub_idx][n_in_fit:]
        dy_in_fit = dy_con[:n_in_fit]
        z0_in_val = z0_con64[sub_idx][n_in_fit:]
        p0_in_val = p0_con[sub_idx][n_in_fit:]
        chg_val = torch.tensor(is_changed_rows[n_in_fit:], dtype=torch.bool)
        off_val = ~torch.tensor(in_slice_rows[n_in_fit:], dtype=torch.bool)
        tgt_val = torch.tensor(tgt_rows[n_in_fit:], dtype=torch.long)

        best_con_score = -1e9
        best_lam_c, best_on_w, best_off_w = 0.12, 3.0, 1.0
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
                h_in_fit,
                dy_in_fit,
                base_feature_ridge=lam_cand,
                bias_ridge=lam_cand * 3.0,
                sample_weights=w_in,
            )
            p_iv = torch.exp(
                F.log_softmax(
                    z0_in_val
                    + h_in_val @ sol_in.delta_weight.transpose(0, 1)
                    + sol_in.delta_bias,
                    dim=-1,
                )
            )
            pred_iv = torch.argmax(p_iv, dim=-1)
            ag_iv = (
                float(
                    (pred_iv[chg_val] == tgt_val[chg_val])
                    .to(torch.float64)
                    .mean()
                    .item()
                )
                if int(chg_val.sum().item()) > 0
                else 1.0
            )
            off_iv = (
                full_total_variation(p0_in_val[off_val], p_iv[off_val])
                if int(off_val.sum().item()) > 0
                else 0.0
            )
            sc_iv = ag_iv - 5.0 * max(0.0, off_iv - 0.035)
            if sc_iv > best_con_score:
                best_con_score = sc_iv
                best_lam_c, best_on_w, best_off_w = lam_cand, on_w_cand, off_w_cand

        w_samp = torch.tensor(
            [best_on_w if fl else best_off_w for fl in in_slice_rows],
            dtype=torch.float64,
        )
        sol = solve_dual_gram_ridge_head(
            h_con64[sub_idx],
            dy_con,
            base_feature_ridge=best_lam_c,
            bias_ridge=best_lam_c * 3.0,
            sample_weights=w_samp,
        )
        dw_c = sol.delta_weight
        db_c = sol.delta_bias

        # Evaluate separate D_qual (192 examples) pre-codec qualification gate with UNASSESSABLE missing-group check!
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

        missing_required_groups: list[int] = []
        per_group_changed_agrees: list[float] = []
        per_group_changed_tvs: list[float] = []
        per_group_all_agrees: list[float] = []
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
                per_group_all_agrees.append(
                    float(
                        (pred_q[g_all_mask] == tgt_cls[g_all_mask])
                        .to(torch.float64)
                        .mean()
                        .item()
                    )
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
            # Missing required group is UNASSESSABLE, never silently dropped or passed!
            d_qual_status = "UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP"
            d_qual_pass = False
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
                    "changed_case_root_identity_agreement": 0.0,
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
    theta_b1 = torch.stack(
        [
            torch.cat([c["dw"], c["db"].unsqueeze(1)], dim=1).reshape(-1)
            for c in b1_ckpts
        ],
        dim=0,
    )
    _, s_spectrum, vh_theta = torch.linalg.svd(theta_b1, full_matrices=False)

    # Label-free student/probe signature extractor on unlabeled X_probe[:np_eff] ONLY (`0` y_true labels!)
    def _unlabeled_probe_sig(dw: torch.Tensor, db: torch.Tensor, n_p: int) -> torch.Tensor:
        np_eff = min(n_p, n_probe)
        z_s = z0_prb64[:np_eff] + h_prb64[:np_eff] @ dw.transpose(0, 1) + db
        p_s = torch.exp(F.log_softmax(z_s, dim=-1))
        return (p_s[:, :60] - p0_prb[:np_eff, :60]).reshape(-1)

    p_budgets_needed = sorted(
        {160} | {min(n_probe, max(32, 32 * b_val)) for b_val in (1, 2, 4, 6, 8, 10)}
    )
    w_sig_to_coeff_by_pcnt: dict[int, torch.Tensor] = {}
    for p_cnt in p_budgets_needed:
        s_mat = torch.stack(
            [_unlabeled_probe_sig(c["dw"], c["db"], p_cnt) for c in b1_ckpts], dim=0
        )
        gram_s = s_mat @ s_mat.transpose(0, 1) + 1e-3 * torch.eye(20, dtype=torch.float64)
        w_sig_to_coeff_by_pcnt[p_cnt] = torch.linalg.solve(gram_s, s_mat).transpose(0, 1)

    sigs_b1_160 = torch.stack(
        [_unlabeled_probe_sig(c["dw"], c["db"], 160) for c in b1_ckpts], dim=0
    )
    sig_parent_0 = torch.zeros((1, int(sigs_b1_160.shape[1])), dtype=torch.float64)

    chart_p7 = fit_whitened_pca_ridge_chart(
        sigs_b1_160,
        theta_b1 @ vh_theta[:16, :].transpose(0, 1),
        n_components=16,
        ridge_alpha=1e-3,
    )
    z_parent = predict_whitened_pca_ridge_chart(chart_p7, sig_parent_0)
    dz_b1 = predict_whitened_pca_ridge_chart(chart_p7, sigs_b1_160) - z_parent
    dz_norm = dz_b1 / dz_b1.norm(dim=-1, keepdim=True).clamp_min(1e-12)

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
    ang_arr = np.asarray(distinct_group_angles_deg, dtype=np.float64)
    b_idx = rng_ang.integers(0, len(ang_arr), size=(2000, len(ang_arr)))
    ang_means = ang_arr[b_idx].mean(axis=1)
    iso_vecs = rng_ang.standard_normal(size=(20, int(dz_norm.shape[1])))
    iso_vecs = iso_vecs / np.linalg.norm(iso_vecs, axis=1, keepdims=True)
    null_angles = [
        math.degrees(math.acos(min(1.0, abs(float(np.dot(iso_vecs[i], iso_vecs[j]))))))
        for i in range(20)
        for j in range(i + 1, 20)
    ]

    # Fixed-root subspace rank grid d_sub in {8, 12, 16, 32} fitted strictly on D_construct + D_prot_fit[:8] (ZERO h_evl rows!)
    _, _, vh_act = torch.linalg.svd(h_con64, full_matrices=False)
    h_prot_p8 = h_prot_fit64[:8]
    _, s_prot_8, _ = torch.linalg.svd(h_prot_p8, full_matrices=False)
    r_prot_measured = int((s_prot_8 > 1e-6 * float(s_prot_8[0].item())).sum().item())

    fitted_dsub_updates: dict[str, list[tuple[str, torch.Tensor]]] = {}
    u_sub_by_dsub: dict[int, torch.Tensor] = {}
    for d_sub in (8, 12, 16, 32):
        u_sub = vh_act[: min(d_sub, int(vh_act.shape[0])), :].transpose(0, 1)
        u_sub_by_dsub[d_sub] = u_sub
        h_con_sub = h_con64 @ u_sub
        h_prot_sub = h_prot_p8 @ u_sub
        for b_val in (1, 2, 4, 6, 8, 10):
            c_list = [c for c in constructed_ckpts if c["B"] == b_val]
            upd_list: list[tuple[str, torch.Tensor]] = []
            for ck in c_list[:3]:
                dy_target_sub = (h_con64 @ ck["dw"].transpose(0, 1))[:256]
                dw_sub_null, _ = solve_alphaedit_nullspace_update(
                    h_con_sub[:256], dy_target_sub, h_prot_sub, ridge=0.10
                )
                upd_list.append((str(ck["combo_id"]), dw_sub_null))
            fitted_dsub_updates[f"B{b_val:02d}_dsub{d_sub}"] = upd_list

    stage_a_out = {
        "ang_arr_mean": round(float(ang_arr.mean()), 4),
        "ang_ci95": [
            round(float(np.quantile(ang_means, 0.025)), 4),
            round(float(np.quantile(ang_means, 0.975)), 4),
        ],
        "b1_ckpts": b1_ckpts,
        "constructed_ckpts": constructed_ckpts,
        "d_act": d_act,
        "d_construct_routing_audit": d_construct_routing_audit,
        "d_qual_routing_audit": d_qual_routing_audit,
        "fitted_dsub_updates": fitted_dsub_updates,
        "h_prb64": h_prb64,
        "identity_changed_agree": identity_changed_agree,
        "n_probe": n_probe,
        "null_angles_mean": round(float(np.mean(null_angles)), 4),
        "num_classes": num_classes,
        "p0_prb": p0_prb,
        "prescore_invariants_passed": bool(prescore_check["prescore_invariants_passed"]),
        "r_prot_measured": r_prot_measured,
        "root_id": root_id,
        "s_spectrum_top10": [round(float(v), 5) for v in s_spectrum[:10].tolist()],
        "same_group_opp_sign_mean": round(
            float(np.mean(same_group_opp_sign_angles_deg)), 4
        ),
        "theta_b1": theta_b1,
        "u_sub_by_dsub": u_sub_by_dsub,
        "vh_theta": vh_theta,
        "w_sig_to_coeff_by_pcnt": w_sig_to_coeff_by_pcnt,
        "z0_prb64": z0_prb64,
    }
    stage_a_out["fitted_p2_packet_sha256"] = compute_fitted_p2_edit_packet_sha256(
        stage_a_out
    )
    return stage_a_out


def score_p2_root_on_eval_and_patch_conflict(
    p2_stage_a: Mapping[str, Any],
    *,
    h_evl: torch.Tensor,
    z0_evl: torch.Tensor,
    y_true_evl: torch.Tensor,
    h_conf: torch.Tensor | None = None,
    z0_conf: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Phase B of P2: Score frozen Phase-A checkpoints/decoders on `D_eval` (`384`) + `D_patch_parents` & assert SHA-256 invariance."""
    expected_sha = str(p2_stage_a["fitted_p2_packet_sha256"])
    if compute_fitted_p2_edit_packet_sha256(p2_stage_a) != expected_sha:
        raise RuntimeError("P2 Phase-A packet mutated prior to Phase-B evaluation!")

    h_evl64 = h_evl.to(torch.float64)
    z0_evl64 = z0_evl.to(torch.float64)
    p0_evl = torch.exp(F.log_softmax(z0_evl64, dim=-1))
    p0_evl_list = p0_evl.tolist()
    y_evl_list = [int(v) for v in y_true_evl.tolist()]

    num_classes = int(p2_stage_a["num_classes"])
    d_act = int(p2_stage_a["d_act"])
    root_id = str(p2_stage_a["root_id"])
    n_probe = int(p2_stage_a["n_probe"])
    h_prb64: torch.Tensor = p2_stage_a["h_prb64"]
    z0_prb64: torch.Tensor = p2_stage_a["z0_prb64"]
    p0_prb: torch.Tensor = p2_stage_a["p0_prb"]

    constructed_ckpts: list[dict[str, Any]] = list(p2_stage_a["constructed_ckpts"])
    b1_ckpts: list[dict[str, Any]] = list(p2_stage_a["b1_ckpts"])
    dense_ckpts = [c for c in constructed_ckpts if c["B"] > 1]
    theta_b1: torch.Tensor = p2_stage_a["theta_b1"]
    vh_theta: torch.Tensor = p2_stage_a["vh_theta"]
    w_sig_map: Mapping[int, torch.Tensor] = p2_stage_a["w_sig_to_coeff_by_pcnt"]
    u_sub_map: Mapping[int, torch.Tensor] = p2_stage_a["u_sub_by_dsub"]
    dsub_upd_map: Mapping[str, list[tuple[str, torch.Tensor]]] = p2_stage_a[
        "fitted_dsub_updates"
    ]

    def _probe_sig_unlabeled(dw: torch.Tensor, db: torch.Tensor, n_p: int) -> torch.Tensor:
        np_eff = min(n_p, n_probe)
        z_s = z0_prb64[:np_eff] + h_prb64[:np_eff] @ dw.transpose(0, 1) + db
        p_s = torch.exp(F.log_softmax(z_s, dim=-1))
        return (p_s[:, :60] - p0_prb[:np_eff, :60]).reshape(-1)

    d_eval_routing_audit = _summarize_p2_routing_denominators_on_bank(
        p0_evl, y_true_evl, num_classes
    )

    dz_grid = (2, 4, 6, 8, 10, 16, 32)
    by_b_summary: list[dict[str, Any]] = []
    ckpt_by_id = {str(c["combo_id"]): c for c in constructed_ckpts}

    for b_val in (1, 2, 4, 6, 8, 10):
        c_list = [c for c in constructed_ckpts if c["B"] == b_val]
        qual_list = [c for c in c_list if c["d_qual"]["passed_d_qual"]]
        qual_passes = len(qual_list)
        unassessable_cnt = sum(1 for c in c_list if c["d_qual"]["unassessable"])
        active_subsets = len({tuple(c["active_groups"]) for c in c_list})
        distinct_funcs = len(
            {(tuple(c["active_groups"]), tuple(c["signs"])) for c in c_list}
        )

        dz_tv_160: dict[str, float] = {}
        dz_tv_scaled: dict[str, float] = {}
        qual_dz_tv_160: dict[str, float | None] = {}
        qual_dz_tv_scaled: dict[str, float | None] = {}
        qual_changed_tv_dz16_scaled: float | None = None
        qual_collision_tv_dz16_scaled: float | None = None
        qual_ext_prot_tv_dz16_scaled: float | None = None

        p_scaled = min(n_probe, max(32, 32 * b_val))
        for dz in dz_grid:
            r_eff = min(dz, int(vh_theta.shape[0]))
            v_r = vh_theta[:r_eff, :]
            tvs_160: list[float] = []
            tvs_scl: list[float] = []
            q_tvs_160: list[float] = []
            q_tvs_scl: list[float] = []
            q_chg_tvs: list[float] = []
            q_col_tvs: list[float] = []
            q_ext_tvs: list[float] = []

            for ck in c_list:
                z_true = z0_evl64 + h_evl64 @ ck["dw"].transpose(0, 1) + ck["db"]
                p_true = torch.exp(F.log_softmax(z_true, dim=-1))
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

                for p_cnt, dst_all, dst_qual in (
                    (160, tvs_160, q_tvs_160),
                    (p_scaled, tvs_scl, q_tvs_scl),
                ):
                    sig_q = _probe_sig_unlabeled(ck["dw"], ck["db"], p_cnt).unsqueeze(0)
                    coeff_hat = sig_q @ w_sig_map[p_cnt]
                    theta_full_hat = coeff_hat @ theta_b1
                    theta_dz_hat = (theta_full_hat @ v_r.transpose(0, 1)) @ v_r
                    mat_hat = theta_dz_hat.reshape(num_classes, d_act + 1)
                    dw_hat, db_hat = mat_hat[:, :d_act], mat_hat[:, d_act]
                    z_hat = z0_evl64 + h_evl64 @ dw_hat.transpose(0, 1) + db_hat
                    p_hat = torch.exp(F.log_softmax(z_hat, dim=-1))
                    tv_val = full_total_variation(p_true, p_hat)
                    dst_all.append(tv_val)
                    if is_qual:
                        dst_qual.append(tv_val)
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
            qual_dz_tv_160[f"dz_{dz}"] = (
                round(float(np.mean(q_tvs_160)), 6) if q_tvs_160 else None
            )
            qual_dz_tv_scaled[f"dz_{dz}"] = (
                round(float(np.mean(q_tvs_scl)), 6) if q_tvs_scl else None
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
        for d_sub in (8, 12, 16, 32):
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
                "d_qual_unassessable_count": unassessable_cnt,
                "distinct_active_subsets": active_subsets,
                "distinct_target_functions": distinct_funcs,
                "dz_4_crowded160_tv": dz_tv_160["dz_4"],
                "dz_16_crowded160_tv": dz_tv_160["dz_16"],
                "dz_16_scaled32xB_tv": dz_tv_scaled["dz_16"],
                "dz_32_scaled32xB_tv": dz_tv_scaled["dz_32"],
                "dz_curve_crowded_P160_tv": dz_tv_160,
                "dz_curve_scaled_P32xB_tv": dz_tv_scaled,
                "fixed_root_dsub_8_tv": dsub_tv["dsub_8"],
                "fixed_root_dsub_12_tv": dsub_tv["dsub_12"],
                "fixed_root_dsub_16_tv": dsub_tv["dsub_16"],
                "fixed_root_dsub_32_tv": dsub_tv["dsub_32"],
                "independent_seed_runs": len(c_list),
                "measured_protected_rank_r_prot": int(p2_stage_a["r_prot_measured"]),
                "qualified_only_changed_subset_dz16_scaled_tv": qual_changed_tv_dz16_scaled,
                "qualified_only_collision_subset_dz16_scaled_tv": qual_collision_tv_dz16_scaled,
                "qualified_only_dz_16_crowded160_tv": qual_dz_tv_160["dz_16"],
                "qualified_only_dz_16_scaled32xB_tv": qual_dz_tv_scaled["dz_16"],
                "qualified_only_dz_curve_crowded_P160_tv": qual_dz_tv_160,
                "qualified_only_dz_curve_scaled_P32xB_tv": qual_dz_tv_scaled,
                "qualified_only_external_41class_dz16_scaled_tv": qual_ext_prot_tv_dz16_scaled,
                "qualified_realized_B_count": qual_passes,
                "root_d_act": d_act,
                "root_id": root_id,
                "theorem_74_orthonormal_b_minus_r_at_dz4": max(0, b_val - 4),
            }
        )

    conflict_nonadditivity_tv = 0.0
    conflict_compiled_tv = 0.0
    if len(dense_ckpts) > 0 and h_conf is not None and z0_conf is not None:
        h_conf64 = h_conf.to(torch.float64)
        z0_conf64 = z0_conf.to(torch.float64)
        sample_dense = [c for c in dense_ckpts if c["B"] == 4][:2]
        b1_lookup = {(c["active_groups"][0], c["signs"][0]): c for c in b1_ckpts}
        nonadd_tvs: list[float] = []
        comp_tvs: list[float] = []
        for ck in sample_dense:
            z_real = z0_conf64 + h_conf64 @ ck["dw"].transpose(0, 1) + ck["db"]
            p_real = torch.exp(F.log_softmax(z_real, dim=-1))
            z_add = z0_conf64.clone()
            for g_i, s_i in ck["active_map"].items():
                c_single = b1_lookup[(g_i, s_i)]
                z_add = z_add + (
                    h_conf64 @ c_single["dw"].transpose(0, 1) + c_single["db"]
                )
            p_add = torch.exp(F.log_softmax(z_add, dim=-1))
            nonadd_tvs.append(full_total_variation(p_real, p_add))

            sig_q = _probe_sig_unlabeled(ck["dw"], ck["db"], 160).unsqueeze(0)
            mat_hat = ((sig_q @ w_sig_map[160]) @ theta_b1).reshape(
                num_classes, d_act + 1
            )
            z_comp = (
                z0_conf64
                + h_conf64 @ mat_hat[:, :d_act].transpose(0, 1)
                + mat_hat[:, d_act]
            )
            comp_tvs.append(
                full_total_variation(p_real, torch.exp(F.log_softmax(z_comp, dim=-1)))
            )
        conflict_nonadditivity_tv = float(np.mean(nonadd_tvs))
        conflict_compiled_tv = float(np.mean(comp_tvs))

    post_sha = compute_fitted_p2_edit_packet_sha256(p2_stage_a)
    if post_sha != expected_sha:
        raise RuntimeError(f"P2 evaluation altered fitted edits: {post_sha} != {expected_sha}")

    return {
        "by_B_rows": by_b_summary,
        "conflict_compiled_tv": round(conflict_compiled_tv, 6),
        "conflict_nonadditivity_tv": round(conflict_nonadditivity_tv, 6),
        "d_eval_routing_audit": d_eval_routing_audit,
        "fitted_p2_packet_sha256": expected_sha,
        "post_eval_fitted_p2_sha256_invariant": True,
    }


def run_p2_superposition_on_root(
    *,
    root_id: str,
    root_model: nn.Module,
    root_unique_params: int,
    modality: str,
    num_classes: int,
    ds_bundle: Mapping[str, Any],
    repo_for_preproc: str,
    rev_for_preproc: str,
    fallback_repo_for_preproc: str | None = None,
    fallback_rev_for_preproc: str | None = None,
    is_timm_module: bool = False,
    device: torch.device,
    token: str | None = None,
    expected_p2_bank_contract: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run P2 `1M-5M` Ground-Truth-Routed Sparse `B=1` -> Zero-Shot Dense `B in {2,4,6,8,10}` Superposition."""
    t0 = time.perf_counter()
    if root_unique_params > 5_000_000:
        raise RuntimeError(
            f"P2 strict 1M-5M violation: {root_id} has {root_unique_params} > 5,000,000!"
        )

    rows = list(ds_bundle["dedup_rows"])
    skip_p1 = 1152 if num_classes > 60 else 0
    p2_banks = partition_stratified_p2_banks(
        rows,
        num_classes=num_classes,
        skip_p1_prefix=skip_p1,
        reserve_p3_tail=448,
        expected_p2_bank_contract=expected_p2_bank_contract,
    )
    rows_construct = p2_banks["rows_construct"]
    rows_prot_fit = p2_banks["rows_prot_fit"]
    rows_probe_unlabeled = p2_banks["rows_probe_unlabeled"]
    rows_qual = p2_banks["rows_qual"]
    rows_eval = p2_banks["rows_eval"]
    rows_patch = p2_banks["rows_patch_parents"]

    # Verify documented label bijection for 60-way MASSIVE / 101-way Food-101 without silent identity fallback!
    raw_id2lbl = getattr(getattr(root_model, "config", None), "id2label", None) or {}
    mod_id2lbl = {str(k): str(v) for k, v in dict(raw_id2lbl).items()}
    label_bijection, head_sem_status = resolve_documented_label_bijection(
        ds_bundle.get("label_names"), mod_id2lbl, num_classes
    )
    if num_classes == 60 and head_sem_status == "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL":
        raise RuntimeError(
            f"MASSIVE 60-intent child head {root_id} failed documented id2label bijection!"
        )
    remap_t = torch.tensor(label_bijection, dtype=torch.long)

    def _preproc_labeled(bank_rows: Sequence[dict[str, Any]]) -> tuple[list[Any], torch.Tensor]:
        if modality == "vision":
            b_list, y_raw = preprocess_vision_rows_to_batches(
                bank_rows,
                repo_for_preproc,
                rev_for_preproc,
                fallback_repo_id=fallback_repo_for_preproc,
                fallback_revision=fallback_rev_for_preproc,
                is_timm_module=is_timm_module,
                token=token,
            )
            return b_list, remap_t[y_raw]
        b_list_t, y_raw_t, _ = preprocess_text_rows_to_batches(
            bank_rows,
            repo_for_preproc,
            rev_for_preproc,
            repo_for_preproc,
            rev_for_preproc,
            is_causal_lm=False,
            token=token,
        )
        return b_list_t, remap_t[y_raw_t]

    def _preproc_unlabeled(bank_rows: Sequence[dict[str, Any]]) -> list[Any]:
        # Synthesize dummy 0 labels ONLY for batch tensorizer; discarded immediately!
        if any("label" in r for r in bank_rows):
            raise RuntimeError("P2 unlabeled probe bank still contains ground-truth label!")
        padded = [{**r, "label": 0} for r in bank_rows]
        if modality == "vision":
            b_list, _ = preprocess_vision_rows_to_batches(
                padded,
                repo_for_preproc,
                rev_for_preproc,
                fallback_repo_id=fallback_repo_for_preproc,
                fallback_revision=fallback_rev_for_preproc,
                is_timm_module=is_timm_module,
                token=token,
            )
            return b_list
        b_list_t, _, _ = preprocess_text_rows_to_batches(
            padded,
            repo_for_preproc,
            rev_for_preproc,
            repo_for_preproc,
            rev_for_preproc,
            is_causal_lm=False,
            token=token,
        )
        return b_list_t

    # Stage A forwards: strictly D_construct, D_prot_fit, unlabeled P_probe, and D_qual (`0` D_eval forwards!)
    b_con, y_con = _preproc_labeled(rows_construct)
    b_prot, _ = _preproc_labeled(rows_prot_fit)
    b_prb = _preproc_unlabeled(rows_probe_unlabeled)
    b_qul, y_qul = _preproc_labeled(rows_qual)

    root_model = root_model.to(device)
    head_name, head_mod, _, _, d_act = locate_head_and_penultimate_trunk_layers(
        root_model, b_prb[0]
    )
    h_con, z0_con = forward_logits_and_penultimate(
        root_model, head_mod, b_con, is_causal_lm=False, device=device
    )
    if num_classes == 60:
        # Fail-closed verification that child's 60 ordered logits align with SetFit's 60 intents on D_construct[:64]
        acc_60_check = float(
            (torch.argmax(z0_con[:64], dim=-1) == y_con[:64]).to(torch.float64).mean().item()
        )
        if acc_60_check < 0.50:
            raise RuntimeError(
                f"MASSIVE 60-intent child head alignment check failed on {root_id}: "
                f"D_construct[:64] acc {acc_60_check:.4f} < 0.50"
            )
    h_prot_fit, _ = forward_logits_and_penultimate(
        root_model, head_mod, b_prot, is_causal_lm=False, device=device
    )
    h_prb, z0_prb = forward_logits_and_penultimate(
        root_model, head_mod, b_prb, is_causal_lm=False, device=device
    )
    h_qul, z0_qul = forward_logits_and_penultimate(
        root_model, head_mod, b_qul, is_causal_lm=False, device=device
    )

    p2_stage_a = fit_p2_root_pre_eval(
        root_id=root_id,
        d_act=d_act,
        num_classes=num_classes,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=y_con,
        h_prot_fit=h_prot_fit,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul,
        z0_qul=z0_qul,
        y_true_qul=y_qul,
    )

    # Stage B forwards: disjoint D_eval (384) and D_patch_parents (96 -> 48 conflict pairs)
    b_evl, y_evl = _preproc_labeled(rows_eval)
    h_evl, z0_evl = forward_logits_and_penultimate(
        root_model, head_mod, b_evl, is_causal_lm=False, device=device
    )

    if modality == "vision":
        from PIL import Image

        conflict_imgs: list[dict[str, Any]] = []
        for idx_c in range(min(48, len(rows_patch) // 2)):
            im_l = rows_patch[2 * idx_c]["image"].resize((224, 224))
            im_r = rows_patch[2 * idx_c + 1]["image"].resize((224, 224))
            arr_l = np.asarray(im_l)
            arr_r = np.asarray(im_r)
            merged_arr = np.concatenate([arr_l[:, :112, :], arr_r[:, 112:, :]], axis=1)
            conflict_imgs.append({"image": Image.fromarray(merged_arr), "label": 0})
        c_batches, _ = preprocess_vision_rows_to_batches(
            conflict_imgs,
            repo_for_preproc,
            rev_for_preproc,
            fallback_repo_id=fallback_repo_for_preproc,
            fallback_revision=fallback_rev_for_preproc,
            is_timm_module=is_timm_module,
            token=token,
        )
        h_conf, z0_conf = forward_logits_and_penultimate(
            root_model, head_mod, c_batches, is_causal_lm=False, device=device
        )
    else:
        conf_txts = [
            {
                "label": 0,
                "text": f"{rows_patch[2 * i]['text']} ; {rows_patch[2 * i + 1]['text']}",
            }
            for i in range(min(48, len(rows_patch) // 2))
        ]
        c_batches_t, _, _ = preprocess_text_rows_to_batches(
            conf_txts,
            repo_for_preproc,
            rev_for_preproc,
            repo_for_preproc,
            rev_for_preproc,
            is_causal_lm=False,
            token=token,
        )
        h_conf, z0_conf = forward_logits_and_penultimate(
            root_model, head_mod, c_batches_t, is_causal_lm=False, device=device
        )

    root_model.to("cpu")
    p2_stage_b = score_p2_root_on_eval_and_patch_conflict(
        p2_stage_a,
        h_evl=h_evl,
        z0_evl=z0_evl,
        y_true_evl=y_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )

    constructed_ckpts = list(p2_stage_a["constructed_ckpts"])
    summary = {
        "architecture_width_scope_label": "ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST",
        "b10_single_subset_disclosure": (
            "B=10 over 10 groups has 1 active subset S={0..9} x 6 truncated Hadamard-12 target functions (max |dot|/10 = 0.2)."
        ),
        "by_B_rows": p2_stage_b["by_B_rows"],
        "d_construct_routing_denominators": p2_stage_a["d_construct_routing_audit"],
        "d_eval_routing_denominators": p2_stage_b["d_eval_routing_audit"],
        "d_qual_all_50_passed": all(
            c["d_qual"]["passed_d_qual"] for c in constructed_ckpts
        ),
        "d_qual_passed_count": sum(
            1 for c in constructed_ckpts if c["d_qual"]["passed_d_qual"]
        ),
        "d_qual_routing_denominators": p2_stage_a["d_qual_routing_audit"],
        "d_qual_unassessable_count": sum(
            1 for c in constructed_ckpts if c["d_qual"]["unassessable"]
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "fitted_p2_packet_sha256": p2_stage_b["fitted_p2_packet_sha256"],
        "head_semantics_status": head_sem_status,
        "hooked_module_name": head_name,
        "modality": modality,
        "nullspace_protection_fit_source": "D_prot_fit_64_disjoint_from_D_eval",
        "num_classes_K": num_classes,
        "patch_conflict_50_50": {
            "compiled_zero_shot_tv_vs_realized_dense": p2_stage_b[
                "conflict_compiled_tv"
            ],
            "logit_sum_nonadditive_residual_tv_vs_realized_dense": p2_stage_b[
                "conflict_nonadditivity_tv"
            ],
            "patch_parent_bank_rows": len(rows_patch),
        },
        "post_eval_fitted_p2_sha256_invariant": True,
        "prescore_invariants_verified": p2_stage_a["prescore_invariants_passed"],
        "principle7_parent_centered_principal_angles_deg": {
            "distinct_group_ci95_deg": p2_stage_a["ang_ci95"],
            "distinct_group_mean_deg": p2_stage_a["ang_arr_mean"],
            "isotropic_null_mean_deg": p2_stage_a["null_angles_mean"],
            "same_group_opposite_sign_mean_deg": p2_stage_a["same_group_opp_sign_mean"],
        },
        "root_id": root_id,
        "root_unique_params_N": root_unique_params,
        "routing_mode": "ground_truth_class_y_true_construction_and_eval_only_unlabeled_student_probe",
        "sparse_b1_singular_spectrum_top10": p2_stage_a["s_spectrum_top10"],
        "stratified_bank_contract": p2_banks["contract_summary"],
        "unedited_identity_changed_case_agreement": p2_stage_a["identity_changed_agree"],
        "verified_forward_input_activation_dim_d": d_act,
    }
    return summary, constructed_ckpts


def quantize_tensor_with_metadata(
    tensor: torch.Tensor,
    scheme: str,
    *,
    fixed_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, int, bytes]:
    """Deterministically quantize/dequantize a weight tensor and return exact packed code bytes."""
    t32 = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    n_elem = int(t32.numel())
    if scheme == "FP32" or t32.ndim < 2:
        raw_b = t32.numpy().tobytes()
        return t32.clone(), None, n_elem * 4, raw_b
    if scheme == "BF16":
        bf = t32.to(torch.bfloat16)
        deq = bf.to(torch.float32)
        raw_b = bf.view(torch.int16).numpy().tobytes()
        return deq, None, n_elem * 2, raw_b
    if scheme == "INT8_per_channel_sym":
        flat = t32.reshape(int(t32.shape[0]), -1)
        if fixed_scales is None:
            sc16 = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8).to(
                torch.float16
            )
        else:
            sc16 = fixed_scales.to(torch.float16)
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(flat / sc32), -127.0, 127.0).to(torch.int8)
        deq = (q.to(torch.float32) * sc32).reshape(t32.shape)
        payload = int(q.numel()) * 1 + int(sc16.numel()) * 2
        code_b = q.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return deq, sc16, payload, code_b

    # Groupwise-64 schemes (`INT8_group64_sym`, `INT4_group64_sym`, `NF4_group64`, `INT2_group64`)
    group_size = 64
    rem = n_elem % group_size
    pad_n = (group_size - rem) % group_size
    flat_1d = F.pad(t32.reshape(-1), (0, pad_n)) if pad_n > 0 else t32.reshape(-1)
    groups = flat_1d.reshape(-1, group_size)
    n_groups = int(groups.shape[0])

    if scheme == "INT8_group64_sym":
        sc16 = (
            (groups.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16)
            if fixed_scales is None
            else fixed_scales.to(torch.float16)
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -127.0, 127.0).to(torch.int8)
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        payload = n_elem * 1 + n_groups * 2
        return deq, sc16, payload, q.numpy().tobytes()

    if scheme == "INT4_group64_sym":
        sc16 = (
            (groups.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16)
            if fixed_scales is None
            else fixed_scales.to(torch.float16)
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -7.0, 7.0).to(torch.int8)
        # Pack two signed 4-bit integers (shifted +8 into 0..15) per uint8 byte!
        u4 = (q + 8).to(torch.uint8).reshape(-1, 2)
        packed_u8 = (u4[:, 0] << 4) | (u4[:, 1] & 0x0F)
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        payload = int(packed_u8.numel()) + n_groups * 2
        code_b = packed_u8.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return deq, sc16, payload, code_b

    if scheme == "NF4_group64":
        cb = torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32)
        sc16 = (
            groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8).to(torch.float16)
            if fixed_scales is None
            else fixed_scales.to(torch.float16)
        )
        sc32 = sc16.to(torch.float32)
        normed = torch.clamp(groups / sc32, -1.0, 1.0)
        idx = torch.argmin((normed.unsqueeze(-1) - cb.reshape(1, 1, 16)).abs(), dim=-1).to(
            torch.uint8
        )
        u2 = idx.reshape(-1, 2)
        packed = (u2[:, 0] << 4) | (u2[:, 1] & 0x0F)
        deq = (cb[idx.to(torch.long)] * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        payload = int(packed.numel()) + n_groups * 2
        return deq, sc16, payload, packed.numpy().tobytes()

    if scheme == "INT2_group64":
        sc16 = (
            groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8).to(torch.float16)
            if fixed_scales is None
            else fixed_scales.to(torch.float16)
        )
        sc32 = sc16.to(torch.float32)
        q2 = torch.clamp(torch.round(groups / sc32), -1.0, 1.0).to(torch.int8)
        deq = (q2.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        payload = math.ceil(n_elem / 4.0) + n_groups * 2
        return deq, sc16, payload, q2.numpy().tobytes()

    raise ValueError(f"Unsupported quantization scheme: {scheme}")


def evaluate_p3_post_edit_7arm_stability(
    branch_id: str,
    size_bucket: str,
    modality: str,
    saved_state: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run Astra's 7-arm post-edit quantization stability matrix across INT8 & INT4."""
    w_cal = saved_state["w_cal"].to(torch.float64)
    b_cal = saved_state["b_cal"].to(torch.float64)
    dm32 = saved_state["best_dm"].to(torch.float64)
    dw32 = saved_state["best_dw"].to(torch.float64)
    db32 = saved_state["best_db"].to(torch.float64)
    h_aud = saved_state["h_p_audit"].to(torch.float64)
    h_prt = saved_state["h_p_prot"].to(torch.float64)
    p_child = saved_state["p_child_audit"].to(torch.float64)
    p_prot_ref = saved_state["p_parent_prot_native"].to(torch.float64)
    w_p_nat = saved_state["w_p_native"].to(torch.float64)
    b_p_nat = saved_state["b_p_native"].to(torch.float64)
    y_aud = saved_state["y_audit"]

    is_clm = tuple(dw32.shape) == tuple(dm32.shape) and tuple(w_cal.shape) != tuple(dm32.shape)

    # Effective composite linear map on penultimate hidden state so Q(W + Delta) vs frozen Q(W) + Delta16
    # are tested on the exact same weight tensor!
    if is_clm:
        w_base = w_cal.to(torch.float32)
        delta_32 = (w_cal @ dm32).to(torch.float32)
        b_edit_32 = (b_cal + db32 @ w_cal.transpose(0, 1)).to(torch.float64)
    else:
        w_base = w_cal.to(torch.float32)
        delta_32 = ((w_cal + dw32) @ (torch.eye(int(dm32.shape[0]), dtype=torch.float64) + dm32) - w_cal).to(
            torch.float32
        )
        b_edit_32 = (b_cal + db32).to(torch.float64)

    # Cast delta ONCE to FP16
    delta_16 = delta_32.to(torch.float16)
    delta_16_as_32 = delta_16.to(torch.float32)
    delta_16_bytes = int(delta_16.numel()) * 2 + int(b_edit_32.numel()) * 2

    p_unedited_fp32, _, _, _ = _probs_and_nll_fp64(
        h_aud @ w_base.to(torch.float64).transpose(0, 1) + b_cal, y_aud
    )
    p_fp32_edit, _, _, _acc_fp32_edit = _probs_and_nll_fp64(
        h_aud @ (w_base + delta_32).to(torch.float64).transpose(0, 1) + b_edit_32, y_aud
    )
    dp_fp32_ref = p_fp32_edit - p_unedited_fp32

    out_rows: list[dict[str, Any]] = []
    for scheme in ("INT8_per_channel_sym", "INT4_group64_sym"):
        qw_unedited, base_scales, base_bytes, code_qw = quantize_tensor_with_metadata(
            w_base, scheme
        )
        qw_zero, _, _, code_qw0 = quantize_tensor_with_metadata(
            w_base + torch.zeros_like(w_base), scheme, fixed_scales=base_scales
        )
        zero_ctrl_max_diff = float((qw_unedited - qw_zero).abs().max().item())
        if zero_ctrl_max_diff != 0.0 or code_qw != code_qw0:
            raise RuntimeError(f"Zero-delta control failed on {branch_id} ({scheme})!")

        qw_fixed_sc, _, fixed_bytes, _ = quantize_tensor_with_metadata(
            w_base + delta_16_as_32, scheme, fixed_scales=base_scales
        )
        qw_refit_sc, _, refit_bytes, _ = quantize_tensor_with_metadata(
            w_base + delta_16_as_32, scheme, fixed_scales=None
        )
        qw_frozen_plus_d16 = qw_unedited + delta_16_as_32

        p_qw_base, _, _, _ = _probs_and_nll_fp64(
            h_aud @ qw_unedited.to(torch.float64).transpose(0, 1) + b_cal, y_aud
        )

        arms: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, int]] = [
            (
                "W_plus_Delta32_fp32_reference",
                w_base + delta_32,
                b_edit_32,
                p_unedited_fp32,
                int(w_base.numel()) * 4,
            ),
            (
                "W_plus_Delta16_cast_only_fp32_base_control",
                w_base + delta_16_as_32,
                b_edit_32,
                p_unedited_fp32,
                int(w_base.numel()) * 4 + delta_16_bytes,
            ),
            (
                "Q_W_unedited_quantization_drift_only",
                qw_unedited,
                b_cal,
                p_qw_base,
                base_bytes,
            ),
            (
                "Q_W_plus_zero_control",
                qw_zero,
                b_cal,
                p_qw_base,
                base_bytes,
            ),
            (
                "Q_W_plus_Delta16_fixed_scales",
                qw_fixed_sc,
                b_edit_32,
                p_qw_base,
                fixed_bytes,
            ),
            (
                "Q_W_plus_Delta16_probe_refit_scales",
                qw_refit_sc,
                b_edit_32,
                p_qw_base,
                refit_bytes,
            ),
            (
                "frozen_Q_W_plus_Delta16_unmerged",
                qw_frozen_plus_d16,
                b_edit_32,
                p_qw_base,
                base_bytes + delta_16_bytes,
            ),
        ]

        # Protected drift under quantized vs unmerged native head
        q_p_nat, nat_sc, _, _ = quantize_tensor_with_metadata(w_p_nat.to(torch.float32), scheme)
        dm16_32 = dm32.to(torch.float16).to(torch.float64)

        for arm_name, w_eff, b_eff, p_arm_origin, n_bytes in arms:
            p_arm, _, arm_nll, arm_acc = _probs_and_nll_fp64(
                h_aud @ w_eff.to(torch.float64).transpose(0, 1) + b_eff, y_aud
            )
            dp_arm = p_arm - p_arm_origin
            effect_gap_l1 = float((0.5 * (dp_arm - dp_fp32_ref).abs().sum(dim=-1)).mean().item())
            kl_vs_fp32_edit = forward_kl_nats(p_fp32_edit, p_arm)
            kl_vs_child = forward_kl_nats(p_child, p_arm)

            if "unedited" in arm_name or "zero_control" in arm_name:
                z_prt = h_prt @ q_p_nat.to(torch.float64).transpose(0, 1) + b_p_nat
            elif "W_plus_Delta" in arm_name:
                z_prt = (h_prt + h_prt @ dm16_32.transpose(0, 1)) @ w_p_nat.transpose(0, 1) + b_p_nat
            elif "fixed_scales" in arm_name:
                q_nat_ed, _, _, _ = quantize_tensor_with_metadata(
                    (w_p_nat + w_p_nat @ dm16_32).to(torch.float32),
                    scheme,
                    fixed_scales=nat_sc,
                )
                z_prt = h_prt @ q_nat_ed.to(torch.float64).transpose(0, 1) + b_p_nat
            elif "refit_scales" in arm_name:
                q_nat_rf, _, _, _ = quantize_tensor_with_metadata(
                    (w_p_nat + w_p_nat @ dm16_32).to(torch.float32),
                    scheme,
                    fixed_scales=None,
                )
                z_prt = h_prt @ q_nat_rf.to(torch.float64).transpose(0, 1) + b_p_nat
            else:
                z_prt = (
                    h_prt @ q_p_nat.to(torch.float64).transpose(0, 1)
                    + (h_prt @ dm16_32.transpose(0, 1)) @ w_p_nat.transpose(0, 1)
                    + b_p_nat
                )
            p_prt = _native_head_probs_fp64(z_prt)
            prot_tv = full_total_variation(p_prot_ref, p_prt)

            out_rows.append(
                {
                    "arm_id": arm_name,
                    "branch_id": branch_id,
                    "child_forward_kl_nats": round(kl_vs_child, 6),
                    "edit_effect_delta_tv_vs_fp32_edit": round(effect_gap_l1, 6),
                    "kl_vs_fp32_edit_nats": round(kl_vs_fp32_edit, 6),
                    "modality": modality,
                    "native_task_nll": round(arm_nll, 6),
                    "native_task_top1_acc": round(arm_acc, 6),
                    "protected_drift_tv": round(prot_tv, 6),
                    "quant_scheme": scheme,
                    "serialized_bytes_incl_scales_and_delta": n_bytes,
                    "size_bucket": size_bucket,
                    "zero_delta_idempotence_diff": zero_ctrl_max_diff,
                }
            )
    return out_rows


def all_candidate_code_match_credit(
    gallery_codes: Sequence[bytes],
    query_code: bytes,
    true_idx: int,
) -> tuple[float, int]:
    """Scan ALL gallery code bytes without peeking at `true_idx` and award `1 / k` collision credit."""
    matching_indices = [
        idx for idx, code_b in enumerate(gallery_codes) if code_b == query_code
    ]
    n_matches = len(matching_indices)
    if n_matches == 0 or true_idx not in matching_indices:
        return 0.0, n_matches
    return 1.0 / float(n_matches), n_matches


def all_candidate_tie_aware_argmax_credit(
    scores: torch.Tensor,
    true_idx: int,
    *,
    tol: float = 1e-12,
) -> tuple[float, int]:
    """Award `1 / k` tie-aware Top-1 credit across all gallery candidates within `tol` of max score."""
    flat = scores.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    max_s = float(flat.max().item())
    tied = [
        idx for idx in range(int(flat.numel())) if float(flat[idx].item()) >= max_s - tol
    ]
    n_tied = len(tied)
    if n_tied == 0 or true_idx not in tied:
        return 0.0, n_tied
    return 1.0 / float(n_tied), n_tied


def run_p3_quantized_training_and_galleries(
    *,
    gallery_id: str,
    modality: str,
    train_subjects: Sequence[Mapping[str, Any]],
    unseen_fp32_eval_subjects: Sequence[Mapping[str, Any]],
    h_probe: torch.Tensor,
    z0_probe: torch.Tensor,
    h_eval: torch.Tensor,
    z0_eval: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Run scoped head-only within-root P3 quantization diagnostic & tie-aware multi-candidate galleries.

    - Splits `h_probe` into strictly disjoint gallery (`[:n_half]`) and query (`[n_half:2*n_half]`)
      probe views so query signatures never reuse gallery FP32 signature tensors.
    - Evaluates known-quantizer code-match and cosine retrieval across all gallery candidates
      with `1 / k` collision/tie credit.
    - Suppresses `TRAINING_EFFICIENCY_CONFIRMED` and marks the registered author-held-out
      full-subject efficiency endpoint `UNMEASURED_IN_STAGE2_DIAGNOSTIC`.
    """
    n_train = len(train_subjects)
    n_unseen = len(unseen_fp32_eval_subjects)
    all_gallery = [*train_subjects, *unseen_fp32_eval_subjects]
    n_gallery = len(all_gallery)
    chance_level = 1.0 / float(n_gallery)

    n_prb_total = int(h_probe.shape[0])
    n_half = n_prb_total // 2
    if n_half < 4:
        raise ValueError(f"Need >= 8 probe rows for disjoint gallery/query views, got {n_prb_total}")

    h_gal_prb_dev = h_probe[:n_half].to(device=device, dtype=torch.float32)
    z0_gal_prb_dev = z0_probe[:n_half].to(device=device, dtype=torch.float32)
    h_qry_prb_dev = h_probe[n_half : 2 * n_half].to(device=device, dtype=torch.float32)
    z0_qry_prb_dev = z0_probe[n_half : 2 * n_half].to(device=device, dtype=torch.float32)

    h_evl_64 = h_eval.to(torch.float64)
    z0_evl_64 = z0_eval.to(torch.float64)

    num_cls = int(train_subjects[0]["dw"].shape[0])
    d_act = int(train_subjects[0]["dw"].shape[1])

    # Precompute unseen FP32 test distributions & INDEPENDENT query-view signatures (`h_qry_prb_dev`)!
    unseen_fp32_probs: list[torch.Tensor] = []
    unseen_fp32_qry_sigs: list[torch.Tensor] = []
    for subj in unseen_fp32_eval_subjects:
        dw_u = subj["dw"].to(torch.float64)
        db_u = subj["db"].to(torch.float64)
        p_u = torch.exp(
            F.log_softmax(z0_evl_64 + h_evl_64 @ dw_u.transpose(0, 1) + db_u, dim=-1)
        )
        unseen_fp32_probs.append(p_u)
        with torch.no_grad():
            z_up = (
                z0_qry_prb_dev
                + h_qry_prb_dev
                @ dw_u.to(device=device, dtype=torch.float32).transpose(0, 1)
                + db_u.to(device=device, dtype=torch.float32)
            )
            p_up = torch.softmax(z_up, dim=-1) - torch.softmax(z0_qry_prb_dev, dim=-1)
            unseen_fp32_qry_sigs.append(
                p_up.mean(dim=0).detach().to(device="cpu", dtype=torch.float32)
            )
    unseen_qry_sig_mat = torch.stack(unseen_fp32_qry_sigs, dim=0)

    # Full FP32 gallery signatures computed strictly on disjoint `h_gal_prb_dev`!
    fp32_gal_weights: list[torch.Tensor] = []
    fp32_gal_sigs: list[torch.Tensor] = []
    for subj in all_gallery:
        dw_g = subj["dw"].to(torch.float32)
        db_g = subj["db"].to(torch.float32)
        fp32_gal_weights.append(dw_g)
        with torch.no_grad():
            z_gp = (
                z0_gal_prb_dev
                + h_gal_prb_dev @ dw_g.to(device).transpose(0, 1)
                + db_g.to(device)
            )
            s_gp = (
                torch.softmax(z_gp, dim=-1) - torch.softmax(z0_gal_prb_dev, dim=-1)
            ).mean(dim=0)
            fp32_gal_sigs.append(s_gp.detach().to("cpu"))
    gal_sig_mat = F.normalize(
        torch.stack(fp32_gal_sigs, dim=0).to(torch.float64), dim=-1
    )
    gal_w_flat = F.normalize(
        torch.stack([w.reshape(-1) for w in fp32_gal_weights], dim=0).to(torch.float64),
        dim=-1,
    )

    retrieval_by_precision: list[dict[str, Any]] = []
    for q_scheme in (
        "FP32",
        "BF16",
        "INT8_per_channel_sym",
        "INT8_group64_sym",
        "INT4_group64_sym",
        "NF4_group64",
        "INT2_group64",
    ):
        gal_codes = [
            quantize_tensor_with_metadata(w, q_scheme)[3] for w in fp32_gal_weights
        ]
        code_credits: list[float] = []
        code_multiplicities: list[int] = []
        probex_credits: list[float] = []
        muat_probe_credits: list[float] = []
        knn_overlaps: list[float] = []
        mean_func_tvs: list[float] = []

        for u_idx, subj in enumerate(unseen_fp32_eval_subjects):
            g_true_idx = n_train + u_idx
            dw_orig = subj["dw"].to(torch.float32)
            db_orig = subj["db"].to(torch.float32)
            dw_q, _, _, q_code = quantize_tensor_with_metadata(dw_orig, q_scheme)

            # 1. All-candidate collision-aware known-quantizer code lookup
            c_cred, c_mult = all_candidate_code_match_credit(
                gal_codes, q_code, g_true_idx
            )
            code_credits.append(c_cred)
            code_multiplicities.append(c_mult)

            # 2. All-candidate tie-aware ProbeX weight displacement cosine (FP64 DGEMM for exact ties)
            wq_vec = F.normalize(dw_q.to(torch.float64).reshape(1, -1), dim=-1)
            sim_w = (wq_vec @ gal_w_flat.transpose(0, 1)).squeeze(0)
            w_cred, _ = all_candidate_tie_aware_argmax_credit(sim_w, g_true_idx)
            probex_credits.append(w_cred)

            # 3. All-candidate tie-aware MUAT behavioral probe on disjoint `h_qry_prb_dev` (FP64 DGEMM)!
            with torch.no_grad():
                z_qp = (
                    z0_qry_prb_dev
                    + h_qry_prb_dev @ dw_q.to(device).transpose(0, 1)
                    + db_orig.to(device)
                )
                sq = (
                    (torch.softmax(z_qp, dim=-1) - torch.softmax(z0_qry_prb_dev, dim=-1))
                    .mean(dim=0, keepdim=True)
                    .detach()
                    .to("cpu")
                )
            sq_norm = F.normalize(sq.to(torch.float64), dim=-1)
            sim_b = (sq_norm @ gal_sig_mat.transpose(0, 1)).squeeze(0)
            b_cred, _ = all_candidate_tie_aware_argmax_credit(sim_b, g_true_idx)
            muat_probe_credits.append(b_cred)

            # 4. Self/alias-removed k=3 behavioral neighbor preservation
            ref_sims = (
                gal_sig_mat[g_true_idx : g_true_idx + 1] @ gal_sig_mat.transpose(0, 1)
            ).squeeze(0)
            ref_sims[g_true_idx] = -2.0
            sim_b_noself = sim_b.clone()
            sim_b_noself[g_true_idx] = -2.0
            k_nn = min(3, n_gallery - 1)
            top_ref = set(torch.topk(ref_sims, k=k_nn).indices.tolist())
            top_q = set(torch.topk(sim_b_noself, k=k_nn).indices.tolist())
            knn_overlaps.append(float(len(top_ref & top_q)) / float(k_nn))

            z_qe = (
                z0_evl_64
                + h_evl_64 @ dw_q.to(torch.float64).transpose(0, 1)
                + db_orig.to(torch.float64)
            )
            p_qe = torch.exp(F.log_softmax(z_qe, dim=-1))
            mean_func_tvs.append(full_total_variation(unseen_fp32_probs[u_idx], p_qe))

        retrieval_by_precision.append(
            {
                "alias_removed_k3_neighbor_overlap": round(float(np.mean(knn_overlaps)), 6),
                "disjoint_gallery_probe_rows": n_half,
                "disjoint_query_probe_rows": n_half,
                "functional_tv_vs_fp32_sibling": round(float(np.mean(mean_func_tvs)), 6),
                "gallery_candidates": n_gallery,
                "known_quantizer_code_match_top1": round(float(np.mean(code_credits)), 6),
                "mean_code_collision_multiplicity": round(
                    float(np.mean(code_multiplicities)), 4
                ),
                "metadata_shape_chance": round(chance_level, 6),
                "muat_behavioral_probe_top1": round(float(np.mean(muat_probe_credits)), 6),
                "probex_weight_cosine_top1": round(float(np.mean(probex_credits)), 6),
                "quant_scheme": q_scheme,
                "unseen_queries": n_unseen,
            }
        )

    def _train_and_eval_meta_grid(
        hidden_width: int, capacity_tag: str
    ) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        fp32_ref_per_query_tv: np.ndarray | None = None
        fp32_ref_per_query_kl: np.ndarray | None = None
        fp32_ref_per_query_hit: np.ndarray | None = None
        fp32_ref_bytes = 0

        for train_arm, q_subj_scheme in (
            ("train_FP32_subjects", "FP32"),
            ("train_INT8_subjects_only", "INT8_per_channel_sym"),
            ("train_INT4_subjects_only", "INT4_group64_sym"),
        ):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            t_arm0 = time.perf_counter()

            fp32_subject_forwards = 0
            total_subj_bytes = 0
            sig_rows: list[torch.Tensor] = []
            target_theta_rows: list[torch.Tensor] = []

            for subj in train_subjects:
                dw_src = subj["dw"].to(torch.float32)
                db_src = subj["db"].to(torch.float32)
                if q_subj_scheme == "FP32":
                    dw_train = dw_src.to(device=device, dtype=torch.float32)
                    db_train = db_src.to(device=device, dtype=torch.float32)
                    total_subj_bytes += (int(dw_src.numel()) + int(db_src.numel())) * 4
                    fp32_subject_forwards += 1
                    with torch.no_grad():
                        z_tr = (
                            z0_gal_prb_dev
                            + h_gal_prb_dev @ dw_train.transpose(0, 1)
                            + db_train
                        )
                        s_tr = (
                            torch.softmax(z_tr, dim=-1)
                            - torch.softmax(z0_gal_prb_dev, dim=-1)
                        ).mean(dim=0)
                else:
                    dw_deq, _, q_bytes, _ = quantize_tensor_with_metadata(
                        dw_src, q_subj_scheme
                    )
                    db_16 = db_src.to(torch.float16)
                    total_subj_bytes += q_bytes + int(db_16.numel()) * 2
                    dw_bf16 = dw_deq.to(device=device, dtype=torch.bfloat16)
                    db_bf16 = db_16.to(device=device, dtype=torch.bfloat16)
                    with torch.no_grad():
                        z_tr = (
                            z0_gal_prb_dev.to(torch.bfloat16)
                            + h_gal_prb_dev.to(torch.bfloat16)
                            @ dw_bf16.transpose(0, 1)
                            + db_bf16
                        )
                        s_tr = (
                            torch.softmax(z_tr.to(torch.float32), dim=-1)
                            - torch.softmax(z0_gal_prb_dev, dim=-1)
                        ).mean(dim=0)
                    dw_train = dw_bf16.to(torch.float32)
                    db_train = db_bf16.to(torch.float32)

                sig_rows.append(s_tr)
                target_theta_rows.append(
                    torch.cat([dw_train, db_train.unsqueeze(1)], dim=1).reshape(-1)
                )

            x_train_sig = torch.stack(sig_rows, dim=0)
            y_train_theta = torch.stack(target_theta_rows, dim=0)

            gen_m = torch.Generator(device="cpu").manual_seed(
                DETERMINISTIC_SPLIT_SEED + hidden_width
            )
            w1_init = (
                torch.randn((hidden_width, num_cls), generator=gen_m)
                * (1.0 / math.sqrt(num_cls))
            ).to(device)
            w2_init = torch.zeros(
                (int(y_train_theta.shape[1]), hidden_width), device=device
            )
            w1 = nn.Parameter(w1_init)
            w2 = nn.Parameter(w2_init)
            opt_m = torch.optim.AdamW([w1, w2], lr=1.5e-2, weight_decay=1e-3)

            for _ in range(90):
                opt_m.zero_grad()
                hid = F.silu(x_train_sig @ w1.transpose(0, 1))
                pred_th = hid @ w2.transpose(0, 1)
                loss_m = ((pred_th - y_train_theta) ** 2).mean()
                loss_m.backward()
                opt_m.step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_vram = int(torch.cuda.max_memory_allocated(device))
            else:
                peak_vram = int(total_subj_bytes + (w1.numel() + w2.numel()) * 16)
            wall_ms = (time.perf_counter() - t_arm0) * 1000.0

            w1_cpu = w1.detach().to("cpu")
            w2_cpu = w2.detach().to("cpu")

            meta_schemes = (
                ("meta_FP32", "FP32"),
                ("meta_BF16", "BF16"),
                ("meta_INT8_per_channel", "INT8_per_channel_sym"),
                ("meta_INT4_group64", "INT4_group64_sym"),
            )
            if capacity_tag != "1p0x_primary":
                meta_schemes = (("meta_FP32", "FP32"),)

            for meta_tag, m_scheme in meta_schemes:
                qw1, _, b1, _ = quantize_tensor_with_metadata(w1_cpu, m_scheme)
                qw2, _, b2, _ = quantize_tensor_with_metadata(w2_cpu, m_scheme)
                meta_bytes = b1 + b2

                with torch.no_grad():
                    hid_u = F.silu(unseen_qry_sig_mat @ qw1.transpose(0, 1))
                    theta_u_hat = (hid_u @ qw2.transpose(0, 1)).to(torch.float64)

                q_tvs: list[float] = []
                q_kls: list[float] = []
                q_hits: list[float] = []

                gal_emb = F.normalize(
                    F.silu(torch.stack(fp32_gal_sigs, dim=0) @ qw1.transpose(0, 1)).to(
                        torch.float64
                    ),
                    dim=-1,
                )

                for u_i in range(n_unseen):
                    mat_u = theta_u_hat[u_i].reshape(num_cls, d_act + 1)
                    dw_u_hat, db_u_hat = mat_u[:, :d_act], mat_u[:, d_act]
                    z_u_hat = z0_evl_64 + h_evl_64 @ dw_u_hat.transpose(0, 1) + db_u_hat
                    p_u_hat = torch.exp(F.log_softmax(z_u_hat, dim=-1))
                    q_tvs.append(full_total_variation(unseen_fp32_probs[u_i], p_u_hat))
                    q_kls.append(forward_kl_nats(unseen_fp32_probs[u_i], p_u_hat))

                    emb_q = F.normalize(
                        F.silu(
                            unseen_qry_sig_mat[u_i : u_i + 1] @ qw1.transpose(0, 1)
                        ).to(torch.float64),
                        dim=-1,
                    )
                    sims = (emb_q @ gal_emb.transpose(0, 1)).squeeze(0)
                    hit_cred, _ = all_candidate_tie_aware_argmax_credit(
                        sims, n_train + u_i
                    )
                    q_hits.append(hit_cred)

                arr_tv = np.asarray(q_tvs, dtype=np.float64)
                arr_kl = np.asarray(q_kls, dtype=np.float64)
                arr_hit = np.asarray(q_hits, dtype=np.float64)

                if train_arm == "train_FP32_subjects" and meta_tag == "meta_FP32":
                    fp32_ref_per_query_tv = arr_tv
                    fp32_ref_per_query_kl = arr_kl
                    fp32_ref_per_query_hit = arr_hit
                    fp32_ref_bytes = total_subj_bytes

                assert fp32_ref_per_query_tv is not None
                assert fp32_ref_per_query_kl is not None
                assert fp32_ref_per_query_hit is not None

                rng_ni = np.random.default_rng(DETERMINISTIC_SPLIT_SEED + 909)
                b_ix = rng_ni.integers(0, n_unseen, size=(4000, n_unseen))
                diff_tv = (arr_tv - fp32_ref_per_query_tv)[b_ix].mean(axis=1)
                diff_kl = (arr_kl - fp32_ref_per_query_kl)[b_ix].mean(axis=1)
                diff_hit = (arr_hit - fp32_ref_per_query_hit)[b_ix].mean(axis=1)

                tv_ucb95 = float(np.quantile(diff_tv, 0.95))
                kl_ucb95 = float(np.quantile(diff_kl, 0.95))
                hit_lcb95 = float(np.quantile(diff_hit, 0.05))

                qual_pass = bool(
                    tv_ucb95 <= 0.015 + 1e-9
                    and kl_ucb95 <= 0.020 + 1e-9
                    and hit_lcb95 >= -0.030 - 1e-9
                )
                byte_ratio = float(fp32_ref_bytes) / float(max(1, total_subj_bytes))
                # Scoped head-only within-root diagnostic verdicts (`TRAINING_EFFICIENCY_CONFIRMED` suppressed!)
                if train_arm == "train_FP32_subjects" and meta_tag == "meta_FP32":
                    verdict = "FP32_HEAD_DIAGNOSTIC_REFERENCE"
                elif qual_pass and byte_ratio >= 3.5:
                    verdict = "HEAD_ONLY_STORAGE_COMPRESSION_DIAGNOSTIC"
                elif qual_pass:
                    verdict = "HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC"
                else:
                    verdict = "HEAD_ONLY_NON_INFERIORITY_FAIL"

                cells.append(
                    {
                        "capacity_arm": capacity_tag,
                        "deployed_meta_bytes": meta_bytes,
                        "deployed_meta_precision": meta_tag,
                        "endpoint_scope": "HEAD_ONLY_WITHIN_ROOT_CONSTRUCTED_DELTA_DIAGNOSTIC",
                        "fp32_subject_forwards_during_training": fp32_subject_forwards,
                        "gallery_id": gallery_id,
                        "kl_diff_ucb95_nats": round(kl_ucb95, 6),
                        "modality": modality,
                        "peak_device_memory_bytes": peak_vram,
                        "quality_non_inferiority_passed": qual_pass,
                        "registered_author_heldout_full_subject_efficiency_endpoint": (
                            "UNMEASURED_IN_STAGE2_DIAGNOSTIC"
                        ),
                        "retrieval_diff_lcb95": round(hit_lcb95, 6),
                        "subject_byte_compression_ratio": round(byte_ratio, 4),
                        "subject_serialized_bytes": total_subj_bytes,
                        "synchronized_training_wall_clock_ms": round(wall_ms, 3),
                        "train_subject_arm": train_arm,
                        "training_forward_arithmetic": (
                            "FP32_head_on_shared_FP32_trunk_features"
                            if q_subj_scheme == "FP32"
                            else "dequant_BF16_head_on_shared_FP32_trunk_zero_FP32_head_targets"
                        ),
                        "tv_diff_ucb95": round(tv_ucb95, 6),
                        "unseen_fp32_edit_kl_nats": round(float(arr_kl.mean()), 6),
                        "unseen_fp32_edit_tv": round(float(arr_tv.mean()), 6),
                        "unseen_fp32_retrieval_top1": round(float(arr_hit.mean()), 6),
                        "verdict": verdict,
                    }
                )
        return cells

    primary_12_cells = _train_and_eval_meta_grid(64, "1p0x_primary")
    half_cap_cells = _train_and_eval_meta_grid(32, "0p5x_smaller_meta_capacity")
    return {
        "disjoint_probe_split": {
            "gallery_probe_rows": n_half,
            "query_probe_rows": n_half,
        },
        "endpoint_scope": "HEAD_ONLY_WITHIN_ROOT_CONSTRUCTED_DELTA_DIAGNOSTIC",
        "gallery_id": gallery_id,
        "half_capacity_comparison_cells": half_cap_cells,
        "modality": modality,
        "primary_3x4_efficiency_cells": primary_12_cells,
        "registered_author_heldout_full_subject_efficiency_endpoint": (
            "UNMEASURED_IN_STAGE2_DIAGNOSTIC"
        ),
        "retrieval_across_precisions": retrieval_by_precision,
    }


def run_stage2_worker_modality(
    modality: str,
    *,
    repo_root: Path,
    token: str | None = None,
) -> dict[str, Any]:
    """Execute one modality L4 worker (`vision` or `text`) for the Option A3 Stage 2 `v1.2.3` diagnostic."""
    t_worker0 = time.perf_counter()
    verify_prescore_v1_2_1_invariants()
    m6_dir = repo_root / "milestones" / "06_empirical_and_open_llms"
    for fname, exp_sha in (
        ("real_hf_zoo_pilot_prescore_v1_2_1.json", PRESERVED_PRESCORE_V1_2_1_SHA256),
        ("real_hf_zoo_pilot_prescore_v1_2_2.json", PRESERVED_PRESCORE_V1_2_2_SHA256),
        ("real_hf_zoo_pilot_prescore_v1_2_3.json", PRESERVED_PRESCORE_V1_2_3_SHA256),
    ):
        p_path = m6_dir / fname
        if p_path.exists():
            act_sha = hashlib.sha256(p_path.read_bytes()).hexdigest()
            if act_sha != exp_sha:
                raise RuntimeError(f"Immutable {fname} SHA mismatch: {act_sha} != {exp_sha}")

    prescore_v124_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_4.json"
    prescore_v123_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_3.json"
    expected_p1_digests_by_ds: dict[str, dict[str, str]] = {}
    expected_p2_banks_by_ds: dict[str, dict[str, Any]] = {}
    if prescore_v124_path.exists():
        v124_doc = json.loads(prescore_v124_path.read_text(encoding="utf-8"))
        verify_prescore_v1_2_4_invariants(v124_doc, repo_root=repo_root)
        expected_p1_digests_by_ds = dict(
            v124_doc.get("expected_p1_bank_digests_by_dataset", {})
        )
        expected_p2_banks_by_ds = dict(
            v124_doc.get("expected_p2_stratified_banks", {})
        )
    elif prescore_v123_path.exists():
        v123_doc = json.loads(prescore_v123_path.read_text(encoding="utf-8"))
        verify_prescore_v1_2_3_invariants(v123_doc, repo_root=repo_root)
        expected_p1_digests_by_ds = dict(
            v123_doc.get("expected_p1_bank_digests_by_dataset", {})
        )
        expected_p2_banks_by_ds = dict(
            v123_doc.get("expected_p2_stratified_banks", {})
        )

    specs = [
        s
        for s in load_stage2_branch_specs_from_sidecar(
            m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
        )
        if s.modality == modality
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cache: dict[str, dict[str, Any]] = {}
    for sp in specs:
        if sp.child_repo_id in QUARANTINED_STAGE2_CHILD_REPOS:
            continue
        if sp.dataset_key not in ds_cache:
            ds_cache[sp.dataset_key] = stream_and_partition_dataset(
                sp.dataset_key,
                max_needed_rows=stage2_stream_row_budget_for_dataset(sp.dataset_key),
                token=token,
            )

    parent_cache: dict[tuple[str, str], tuple[nn.Module, dict[str, Any]]] = {}
    p1_records: list[dict[str, Any]] = []
    p2_summaries: list[dict[str, Any]] = []
    p3_stability_rows: list[dict[str, Any]] = []
    p3_efficiency_blocks: list[dict[str, Any]] = []

    g4_food101_sigs: list[tuple[str, torch.Tensor]] = []
    g4_excluded_neg_controls: list[str] = []
    g1_bert_l2_models: list[
        tuple[str, str, torch.Tensor, torch.Tensor, bytes, torch.Tensor, torch.Tensor]
    ] = []

    for sp in specs:
        if sp.child_repo_id in QUARANTINED_STAGE2_CHILD_REPOS:
            p1_records.append(build_quarantined_branch_na_record(sp))
            continue

        p_key = (sp.parent_repo_id, sp.parent_revision)
        if p_key not in parent_cache:
            parent_cache[p_key] = load_strict_hf_module(
                sp.parent_repo_id,
                sp.parent_revision,
                modality=sp.modality,
                is_causal_lm=sp.is_causal_lm,
                is_parent=True,
                token=token,
            )
        p_mod, p_meta = parent_cache[p_key]

        if sp.finetune_kind == "peft_lora_adapter":
            c_mod, c_meta = load_strict_peft_merged_child(sp, token=token)
        else:
            c_mod, c_meta = load_strict_hf_module(
                sp.child_repo_id,
                sp.child_revision,
                modality=sp.modality,
                is_causal_lm=sp.is_causal_lm,
                is_parent=False,
                token=token,
            )

        if sp.role != "p2_secondary_text":
            rec = evaluate_p1_branch(
                sp,
                parent_mod=p_mod,
                parent_meta=p_meta,
                child_mod=c_mod,
                child_meta=c_meta,
                ds_bundle=ds_cache[sp.dataset_key],
                device=device,
                token=token,
                expected_bank_digests=expected_p1_digests_by_ds.get(sp.dataset_key),
            )
            saved_state = rec.pop("saved_p256_state", None)
            p1_records.append(rec)

            if sp.role == "dev_val" and saved_state is not None:
                p3_stability_rows.extend(
                    evaluate_p3_post_edit_7arm_stability(
                        sp.branch_id, sp.size_bucket, sp.modality, saved_state
                    )
                )

            # Capture G4 Food-101 behavioral distributions ONLY for active non-constant admitted branches!
            if sp.dataset_key == "ethz/food101":
                if rec.get("admitted_for_audit_scoring", False):
                    f_batches, _ = preprocess_vision_rows_to_batches(
                        ds_cache["ethz/food101"]["dedup_rows"][:128],
                        sp.child_repo_id,
                        sp.child_revision,
                        fallback_repo_id=sp.parent_repo_id,
                        fallback_revision=sp.parent_revision,
                        is_timm_module=bool(c_meta["is_timm_module"]),
                        token=token,
                    )
                    c_mod_d = c_mod.to(device)
                    _, ch_h, _, _, _ = locate_head_and_penultimate_trunk_layers(
                        c_mod_d, f_batches[0]
                    )
                    _, z_f = forward_logits_and_penultimate(
                        c_mod_d, ch_h, f_batches, is_causal_lm=False, device=device
                    )
                    c_mod_d.to("cpu")
                    g4_food101_sigs.append(
                        (
                            sp.child_repo_id,
                            torch.softmax(z_f.to(torch.float32), dim=-1).reshape(-1),
                        )
                    )
                else:
                    g4_excluded_neg_controls.append(sp.child_repo_id)

            if sp.child_repo_id in (
                "lindeberg/tiny-bert-sst2-distilled",
                "marklkelly/bert-tiny-injection-detector",
                "xuancoblab2023/tiny-bert-sst2-distilled",
            ):
                sst_batches, _, _ = preprocess_text_rows_to_batches(
                    ds_cache["nyu-mll/glue::sst2"]["dedup_rows"][:128],
                    sp.child_repo_id,
                    sp.child_revision,
                    sp.parent_repo_id,
                    sp.parent_revision,
                    is_causal_lm=False,
                    token=token,
                )
                c_mod_d = c_mod.to(device)
                _, ch_h, _, _, _ = locate_head_and_penultimate_trunk_layers(
                    c_mod_d, sst_batches[0]
                )
                _, z_g1 = forward_logits_and_penultimate(
                    c_mod_d, ch_h, sst_batches, is_causal_lm=False, device=device
                )
                c_mod_d.to("cpu")
                flat_fp32_parts: list[torch.Tensor] = []
                flat_int4_parts: list[torch.Tensor] = []
                code_int4_chunks: list[bytes] = []
                orig_sd_backup: dict[str, torch.Tensor] = {}
                for p_name, p_ten in sorted(c_mod.named_parameters()):
                    p_cpu32 = p_ten.detach().to("cpu", torch.float32)
                    flat_fp32_parts.append(p_cpu32.reshape(-1))
                    deq4, _, _, c_bytes4 = quantize_tensor_with_metadata(
                        p_cpu32, "INT4_group64_sym"
                    )
                    flat_int4_parts.append(deq4.reshape(-1))
                    code_int4_chunks.append(c_bytes4)
                    orig_sd_backup[p_name] = p_cpu32

                with torch.no_grad():
                    param_lookup = dict(c_mod.named_parameters())
                    for (p_name, _), deq_part in zip(
                        sorted(c_mod.named_parameters()), flat_int4_parts, strict=True
                    ):
                        tgt_p = param_lookup[p_name]
                        tgt_p.copy_(deq_part.reshape(tgt_p.shape).to(tgt_p.dtype))
                    c_mod_q4 = c_mod.to(device)
                    _, ch_hq4, _, _, _ = locate_head_and_penultimate_trunk_layers(
                        c_mod_q4, sst_batches[0]
                    )
                    _, z_g1_int4 = forward_logits_and_penultimate(
                        c_mod_q4, ch_hq4, sst_batches, is_causal_lm=False, device=device
                    )
                    c_mod_q4.to("cpu")
                    for p_name, orig_t in orig_sd_backup.items():
                        param_lookup[p_name].copy_(orig_t.to(param_lookup[p_name].dtype))

                g1_bert_l2_models.append(
                    (
                        sp.child_repo_id,
                        sp.role,
                        torch.cat(flat_fp32_parts),
                        torch.softmax(z_g1.to(torch.float32), dim=-1).reshape(-1),
                        hashlib.sha256(b"".join(code_int4_chunks)).digest(),
                        torch.cat(flat_int4_parts),
                        torch.softmax(z_g1_int4.to(torch.float32), dim=-1).reshape(-1),
                    )
                )

        if sp.child_repo_id in (
            "Saeid/mobilevit-x-small-finetuned-lora-food101",
            "rajkr/mobilenet-v2-food101",
            "gokuls/bert_uncased_L-4_H-128_A-2_massive",
        ):
            p2_sum, ckpts_50 = run_p2_superposition_on_root(
                root_id=sp.child_repo_id,
                root_model=c_mod,
                root_unique_params=int(c_meta["unique_params_by_data_ptr"]),
                modality=sp.modality,
                num_classes=sp.num_labels,
                ds_bundle=ds_cache[sp.dataset_key],
                repo_for_preproc=sp.child_repo_id,
                rev_for_preproc=sp.child_revision,
                fallback_repo_for_preproc=sp.parent_repo_id,
                fallback_rev_for_preproc=sp.parent_revision,
                is_timm_module=bool(c_meta["is_timm_module"]),
                device=device,
                token=token,
                expected_p2_bank_contract=expected_p2_banks_by_ds.get(sp.dataset_key),
            )
            p2_summaries.append(p2_sum)

            p3_rows = ds_cache[sp.dataset_key]["dedup_rows"][-448:]
            if sp.modality == "vision":
                b_p3, _ = preprocess_vision_rows_to_batches(
                    p3_rows,
                    sp.child_repo_id,
                    sp.child_revision,
                    fallback_repo_id=sp.parent_repo_id,
                    fallback_revision=sp.parent_revision,
                    is_timm_module=bool(c_meta["is_timm_module"]),
                    token=token,
                )
            else:
                b_p3, _, _ = preprocess_text_rows_to_batches(
                    p3_rows,
                    sp.child_repo_id,
                    sp.child_revision,
                    sp.parent_repo_id,
                    sp.parent_revision,
                    is_causal_lm=False,
                    token=token,
                )
            c_mod_d = c_mod.to(device)
            _, h_mod_p3, _, _, _ = locate_head_and_penultimate_trunk_layers(
                c_mod_d, b_p3[0]
            )
            h_p3, z0_p3 = forward_logits_and_penultimate(
                c_mod_d, h_mod_p3, b_p3, is_causal_lm=False, device=device
            )
            c_mod_d.to("cpu")

            gal_name = (
                "G2_p2_mobilevit_xs_50ckpt_identical_shape_101way"
                if "mobilevit-x-small" in sp.child_repo_id
                else (
                    "G3_p2_mobilenet_v2_50ckpt_identical_shape_101way"
                    if "mobilenet-v2" in sp.child_repo_id
                    else "G_text_massive_50ckpt_identical_shape_60way"
                )
            )
            p3_efficiency_blocks.append(
                run_p3_quantized_training_and_galleries(
                    gallery_id=gal_name,
                    modality=sp.modality,
                    train_subjects=[c for c in ckpts_50 if c["B"] == 1],
                    unseen_fp32_eval_subjects=[c for c in ckpts_50 if c["B"] > 1],
                    h_probe=h_p3[:192],
                    z0_probe=z0_p3[:192],
                    h_eval=h_p3[192:448],
                    z0_eval=z0_p3[192:448],
                    device=device,
                )
            )

        del c_mod
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    extra_gallery_audit: dict[str, Any] = {}
    if modality == "vision" and len(g4_food101_sigs) >= 5:
        mat_g4 = F.normalize(torch.stack([s for _, s in g4_food101_sigs], dim=0), dim=-1)
        sims_g4 = mat_g4 @ mat_g4.transpose(0, 1)
        sims_g4.fill_diagonal_(-2.0)
        top2_idx = torch.topk(sims_g4, k=2, dim=-1).indices.tolist()
        extra_gallery_audit["G4_real_hf_food101_active_authors_cross_arch_knn_only"] = {
            "authors": [rid for rid, _ in g4_food101_sigs],
            "candidate_count": len(g4_food101_sigs),
            "exact_id_retrieval_status": "N/A_DISTINCT_ARCH_SHAPES_TRIVIALLY_IDENTIFY_SELF",
            "excluded_constant_negative_controls": g4_excluded_neg_controls,
            "self_removed_top2_behavioral_neighbors": top2_idx,
        }
    if modality == "text" and len(g1_bert_l2_models) == 3:
        w_g1 = F.normalize(
            torch.stack([item[2] for item in g1_bert_l2_models], dim=0).to(
                torch.float64
            ),
            dim=-1,
        )
        s_g1 = F.normalize(
            torch.stack([item[3] for item in g1_bert_l2_models], dim=0).to(
                torch.float64
            ),
            dim=-1,
        )
        codes_g1 = [item[4] for item in g1_bert_l2_models]
        q_idx = next(
            i for i, item in enumerate(g1_bert_l2_models) if "xuancoblab" in item[0]
        )
        q_w4_norm = F.normalize(
            g1_bert_l2_models[q_idx][5].to(torch.float64).reshape(1, -1), dim=-1
        )
        q_s4_norm = F.normalize(
            g1_bert_l2_models[q_idx][6].to(torch.float64).reshape(1, -1), dim=-1
        )
        cred_code, mult_code = all_candidate_code_match_credit(
            codes_g1, g1_bert_l2_models[q_idx][4], q_idx
        )
        cred_w, _ = all_candidate_tie_aware_argmax_credit(
            (q_w4_norm @ w_g1.transpose(0, 1)).squeeze(0), q_idx
        )
        cred_s, _ = all_candidate_tie_aware_argmax_credit(
            (q_s4_norm @ s_g1.transpose(0, 1)).squeeze(0), q_idx
        )
        extra_gallery_audit["G1_bert_L2_H128_identical_shape_2way"] = {
            "candidate_count": 3,
            "candidates": [item[0] for item in g1_bert_l2_models],
            "heldout_int4_query_behavioral_top1_credit": cred_s,
            "heldout_int4_query_code_collision_multiplicity": mult_code,
            "heldout_int4_query_known_quantizer_code_match_top1_credit": cred_code,
            "heldout_int4_query_weight_cosine_top1_credit": cred_w,
            "metadata_shape_only_chance": round(1.0 / 3.0, 6),
        }

    return {
        "elapsed_sec": round(time.perf_counter() - t_worker0, 3),
        "extra_gallery_audit": extra_gallery_audit,
        "modality": modality,
        "p1_branch_records": p1_records,
        "p2_superposition_summaries": p2_summaries,
        "p3_efficiency_blocks": p3_efficiency_blocks,
        "p3_post_edit_7arm_rows": p3_stability_rows,
        "sealed_test_looks": 0,
        "sub_1m_gpu_rows_executed": 0,
    }
