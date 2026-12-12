"""Flagship 1 Stage-1C: Text-to-LoRA medium swap + static 1.5B generalist pilot.

Experiment 1 (`T2L` representation swap, arXiv:2506.06105 contract):
  * `T2LHyperModulator` pinned to `factorized=True, pred_z_score=True` on every
    trained arm, a fixed `PINNED_TASK_EMB_DIM = 1024` input width before the
    `TaskEncoder` (`Linear -> LayerNorm`), and frozen train-only orthonormal
    projections (`requires_grad=False` buffers) for every arm whose raw feature
    width differs from 1024, so trainable parameter counts are bit-identical.
  * Arms `A` (gte text), `C` (passive parent, FLOP-matched to `B`), `B` (active
    probe contrast), nulls `N1` (deranged), `N2` (constant mean code) and `N0`
    (exact no-op), with strata `1A`, `1A_supp`, `1B` (adapter-in-hand
    reconstruction/compression, never zero-shot) and the `1C_loss` follow-up.
  * Pre-benchmark anti-collapse gate on the cross-cosine matrix
    `M_ij = cos_Sigma(dW_hat(c_i), dW_j)` with exact paired permutation tests.

Experiment 2 (8 packs x 8 states single-backbone static generalist):
  * Exact rank-`r` protected operator `E_prot = (sB) X^T` with
    `(Sigma_d + tau Sigma_prot + lambda I) X = Sigma_d A^T` (FP64 Cholesky, no SVD
    truncation), raw endpoint and norm-matched scalar shrinkage control.
  * Locked 8-fold pack protocol with permanently blind balanced references,
    convex-hull projected targets with the matched-coefficient `Static-Hull-Sum`
    deconfounder, `KnOTS` / TIES / DARE-TIES merges and a single static BF16
    export.
  * `LiveCodeBench` dual interface grading (`stdin/stdout` and function
    interface), generation cap accounting, fresh panel deduplication and a
    hierarchical paired bootstrap intersection-union test at `alpha = 0.01`.

Pure-stdlib sections (statistics, splits, folds, hull, ridge, accounting) are
kept free of tensor code so they can be audited without a tensor runtime.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import pickle
import random
import re
import statistics
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Locked constants
# ---------------------------------------------------------------------------

STAGE1C_STUDY_ID = "flagship1_stage1c_t2l_generalist"
STAGE1C_SCHEMA_VERSION = "muat_flagship1_stage1c_v1"
PINNED_TASK_EMB_DIM = 1024
MAX_UNGATED_GPU_PARAMS = 2_000_000_000

QWEN_PARENT_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MISTRAL_LOL_PARENT_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.2"
GTE_TEXT_ENCODER_REPO_ID = "Alibaba-NLP/gte-large-en-v1.5"
GTE_TEXT_EMB_DIM = 1024
EXTERNAL_CHALLENGER_REPO_IDS: tuple[str, ...] = (
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "Qwen/Qwen3-1.7B",
)
STAGE1B_ONE_WAY_EXCLUSION_INDEX_SHA256 = (
    "e6a1cb9fb9bd2447edb69dbda442edc76f482ccdcb1f6eb39f4500c34022806d"
)

ARM_A_GTE_TEXT = "A_gte_text"
ARM_C_PASSIVE_PARENT = "C_passive_parent"
ARM_B_MUAT_ACTIVE_PROBE = "B_muat_active_probe"
ARM_N1_TASK_SHUFFLED = "N1_task_shuffled"
ARM_N2_CONSTANT_MEAN_CODE = "N2_constant_mean_code"
ARM_N0_ORIGIN_NOOP = "N0_origin_noop"
PRIMARY_TRAINED_ARMS: tuple[str, ...] = (
    ARM_A_GTE_TEXT,
    ARM_C_PASSIVE_PARENT,
    ARM_B_MUAT_ACTIVE_PROBE,
    ARM_N1_TASK_SHUFFLED,
    ARM_N2_CONSTANT_MEAN_CODE,
)
ALL_EXP1_ARMS: tuple[str, ...] = (*PRIMARY_TRAINED_ARMS, ARM_N0_ORIGIN_NOOP)
MEDIUM_ARMS: tuple[str, ...] = (
    ARM_A_GTE_TEXT,
    ARM_C_PASSIVE_PARENT,
    ARM_B_MUAT_ACTIVE_PROBE,
)

STRATUM_1A = "1A_descriptions_only"
STRATUM_1A_SUPP = "1A_supp_descriptions_plus_8_external_support"
STRATUM_1B = "1B_adapter_in_hand_reconstruction_compression"
STRATUM_1C_LOSS = "1C_loss_fixed_medium_loss_followup"
STRATUM_1B_ACCESS_REGIME = "adapter_in_hand_reconstruction_compression"
STRATUM_ACCESS_REGIMES: dict[str, str] = {
    STRATUM_1A: "descriptions_only_zero_target_adapter_zero_test_prompt",
    STRATUM_1A_SUPP: "descriptions_plus_8_disjoint_external_support_prompts",
    STRATUM_1B: STRATUM_1B_ACCESS_REGIME,
    STRATUM_1C_LOSS: "descriptions_only_fixed_winning_medium",
}
N_SUPPORT_PROMPTS_1A_SUPP = 8

BUCKET_SEEN_TASKS_UNSEEN_DESC = "seen_tasks_unseen_descriptions"
BUCKET_TASK_DISJOINT_VAL = "task_disjoint_val"
BUCKET_SOURCE_GROUP_DISJOINT = "source_group_disjoint_heldout"
BUCKET_SEALED_DOWNSTREAM = "sealed_downstream_benchmarks"
EVAL_BUCKETS: tuple[str, ...] = (
    BUCKET_SEEN_TASKS_UNSEEN_DESC,
    BUCKET_TASK_DISJOINT_VAL,
    BUCKET_SOURCE_GROUP_DISJOINT,
    BUCKET_SEALED_DOWNSTREAM,
)

LOSS_RAW_ZSCORE_FACTOR_L1 = "raw_zscore_factor_l1"
LOSS_EFFECTIVE_BA_MSE_IDENTITY = "effective_ba_mse_identity"
LOSS_EFFECTIVE_BA_MSE_FIT_COV = "effective_ba_mse_fit_cov"
STAGE1C_LOSSES: tuple[str, ...] = (
    LOSS_RAW_ZSCORE_FACTOR_L1,
    LOSS_EFFECTIVE_BA_MSE_IDENTITY,
    LOSS_EFFECTIVE_BA_MSE_FIT_COV,
)

ANTI_COLLAPSE_ALPHA = 0.01
COLLAPSE_OFFDIAG_COS_THRESHOLD = 0.95
COLLAPSE_DIAG_NEAR_ZERO_TOL = 0.05

PILLARS: tuple[str, ...] = (
    "coding",
    "science_math",
    "general_knowledge",
    "knowledge_work_if",
)
N_PACKS = 8
STATE_KINDS: tuple[str, ...] = (
    "single_code",
    "single_math",
    "single_gk",
    "single_if",
    "pair_code_math",
    "pair_gk_if",
    "skewed_4skill",
    "balanced_4skill_blind",
)
BLIND_STATE_KIND = "balanced_4skill_blind"
SKEWED_BASE_WEIGHTS: tuple[float, ...] = (0.45, 0.35, 0.10, 0.10)
BALANCED_WEIGHTS: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
GATE0_RETENTION_FRACTION = 0.95
GATE0_RELIABLE_GAIN_MIN = 0.05
GATE0_ABS_TOLERANCE = 0.02
TRUST_REGION_ETA_GRID: tuple[float, ...] = (0.5, 0.75, 1.0)

IUT_ALPHA = 0.01
IUT_BOOTSTRAP_DRAWS = 4000
COMPOSITE_CLAIM_THRESHOLD = 0.30

GENERATION_TOKEN_CAPS: dict[str, int] = {
    "GSM8K": 512,
    "MATH-500": 512,
    "TheoremQA": 512,
    "LiveCodeBench": 512,
    "HumanEval": 384,
    "MBPP": 384,
    "IFEval": 384,
    "MMLU-Pro": 192,
    "ARC": 192,
    "BBH": 192,
}
SUBBENCHMARK_PILLAR: dict[str, str] = {
    "LiveCodeBench": "coding",
    "HumanEval": "coding",
    "MBPP": "coding",
    "GSM8K": "science_math",
    "MATH-500": "science_math",
    "TheoremQA": "science_math",
    "MMLU-Pro": "general_knowledge",
    "ARC": "general_knowledge",
    "BBH": "knowledge_work_if",
    "IFEval": "knowledge_work_if",
}

LCB_INTERFACE_STDIN = "stdin_stdout"
LCB_INTERFACE_FUNCTION = "function_interface"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class LoraRecipe:
    """One frozen LoRA recipe shared by every adapter in a bank."""

    parent_repo_id: str
    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    label: str

    @property
    def scale(self) -> float:
        """PEFT scaling `alpha / r` (no rsLoRA)."""
        return float(self.alpha) / float(self.rank)


QWEN_SAME_RECIPE = LoraRecipe(
    parent_repo_id=QWEN_PARENT_REPO_ID,
    rank=8,
    alpha=16.0,
    target_modules=("q_proj", "v_proj"),
    label="same_parent_same_recipe_qwen2p5_1p5b",
)
MISTRAL_LOL_ADAPTED_RECIPE = LoraRecipe(
    parent_repo_id=MISTRAL_LOL_PARENT_REPO_ID,
    rank=16,
    alpha=32.0,
    target_modules=("q_proj", "k_proj", "v_proj"),
    label="adapted_public_lol_trial",
)


# ---------------------------------------------------------------------------
# Hashing and text normalization (pure stdlib)
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    """SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    """SHA-256 of canonical (sorted, compact, NaN-free) JSON."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_text(raw)


def normalize_text_for_dedup(text: str) -> str:
    """Lower-case word-token normalization (parity with the Stage-1B index)."""
    return " ".join(_WORD_TOKEN_RE.findall(text.lower()))


def _ngram_hashes(tokens: Sequence[str], n: int) -> frozenset[str]:
    if len(tokens) < n:
        return frozenset()
    return frozenset(
        hashlib.sha256("\x1f".join(tokens[i : i + n]).encode("utf-8")).hexdigest()
        for i in range(len(tokens) - n + 1)
    )


@dataclass(frozen=True)
class TextFingerprint:
    """One-way fingerprints of one text (no raw strings retained)."""

    raw_sha256: str
    norm_sha256: str
    ngram8: frozenset[str]
    ngram13: frozenset[str]


def fingerprint_text(text: str) -> TextFingerprint:
    """Compute raw/normalized SHA-256 and hashed 8-/13-gram sets."""
    norm = normalize_text_for_dedup(text)
    toks = norm.split()
    return TextFingerprint(
        raw_sha256=sha256_text(text),
        norm_sha256=sha256_text(norm),
        ngram8=_ngram_hashes(toks, 8),
        ngram13=_ngram_hashes(toks, 13),
    )


def build_one_way_digest_index(texts: Iterable[str]) -> dict[str, Any]:
    """Build a hashes-only exclusion index compatible with the Stage-1B schema."""
    raw: set[str] = set()
    norm: set[str] = set()
    g8: set[str] = set()
    g13: set[str] = set()
    for text in texts:
        fp = fingerprint_text(text)
        raw.add(fp.raw_sha256)
        norm.add(fp.norm_sha256)
        g8 |= fp.ngram8
        g13 |= fp.ngram13
    return {
        "schema_version": "muat_one_way_text_index_v1",
        "text_digests": {
            "ngram13_sha256": sorted(g13),
            "ngram8_sha256": sorted(g8),
            "norm_sha256": sorted(norm),
            "raw_sha256": sorted(raw),
        },
    }


def _index_sets(index: Mapping[str, Any]) -> dict[str, frozenset[str]]:
    td = index.get("text_digests", index.get("text"))
    if not isinstance(td, Mapping):
        raise ValueError("Exclusion index lacks a text_digests mapping.")
    out: dict[str, frozenset[str]] = {}
    for key in ("raw_sha256", "norm_sha256", "ngram8_sha256", "ngram13_sha256"):
        vals = frozenset(str(v) for v in td.get(key, ()))
        bad = [v for v in vals if not _SHA256_HEX_RE.fullmatch(v)]
        if bad:
            raise ValueError(f"Non-SHA256 entry in exclusion index field {key!r}.")
        out[key] = vals
    return out


def verify_pinned_stage1b_exclusion_index(raw_bytes: bytes) -> dict[str, Any]:
    """Fail closed unless the Stage-1B one-way index bytes match the pinned hash."""
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != STAGE1B_ONE_WAY_EXCLUSION_INDEX_SHA256:
        raise ValueError(
            f"Stage-1B exclusion index SHA-256 {digest} != pinned "
            f"{STAGE1B_ONE_WAY_EXCLUSION_INDEX_SHA256}"
        )
    doc = json.loads(raw_bytes.decode("utf-8"))
    sets = _index_sets(doc)
    return {
        "sha256": digest,
        "n_digests": {k: len(v) for k, v in sorted(sets.items())},
    }


REQUIRED_D_TEST_1C_EXCLUSION_INDICES: tuple[str, ...] = (
    "stage1b_one_way",
    "p_probe",
    "d_fit",
    "d_val",
)


def deduplicate_d_test_1c(
    candidates: Sequence[Mapping[str, Any]],
    exclusion_indices: Mapping[str, Mapping[str, Any]],
    *,
    coding_subbenchmarks: Sequence[str] = ("LiveCodeBench", "HumanEval", "MBPP"),
) -> dict[str, Any]:
    """SHA-256 + normalized-text + n-gram deduplication of the fresh panel.

    Every candidate needs `item_id`, `sub_benchmark` and `text`. Items are
    dropped on a raw or normalized hash hit, any shared hashed 13-gram, any
    shared hashed 8-gram for coding items, or an intra-panel normalized
    duplicate. All four exclusion indices are mandatory.
    """
    missing = [
        k for k in REQUIRED_D_TEST_1C_EXCLUSION_INDICES if k not in exclusion_indices
    ]
    if missing:
        raise ValueError(f"Missing mandatory exclusion indices: {missing}")
    sets = {name: _index_sets(idx) for name, idx in exclusion_indices.items()}
    coding = set(coding_subbenchmarks)
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    seen_norm: dict[str, str] = {}
    seen_ids: set[str] = set()
    per_index_hits = {name: 0 for name in sorted(sets)}
    for cand in candidates:
        item_id = str(cand["item_id"])
        if item_id in seen_ids:
            raise ValueError(f"Duplicate item_id {item_id!r} in candidate panel.")
        seen_ids.add(item_id)
        fp = fingerprint_text(str(cand["text"]))
        reasons: list[str] = []
        for name in sorted(sets):
            s = sets[name]
            hit = False
            if fp.raw_sha256 in s["raw_sha256"]:
                reasons.append(f"raw_sha256:{name}")
                hit = True
            if fp.norm_sha256 in s["norm_sha256"]:
                reasons.append(f"norm_sha256:{name}")
                hit = True
            if fp.ngram13 & s["ngram13_sha256"]:
                reasons.append(f"ngram13:{name}")
                hit = True
            if str(cand["sub_benchmark"]) in coding and fp.ngram8 & s["ngram8_sha256"]:
                reasons.append(f"ngram8_coding:{name}")
                hit = True
            if hit:
                per_index_hits[name] += 1
        if fp.norm_sha256 in seen_norm:
            reasons.append(f"intra_panel_duplicate_of:{seen_norm[fp.norm_sha256]}")
        if reasons:
            dropped.append({"item_id": item_id, "reasons": reasons})
            continue
        seen_norm[fp.norm_sha256] = item_id
        kept.append(item_id)
    return {
        "dropped": dropped,
        "kept_item_ids": kept,
        "n_candidates": len(candidates),
        "n_dropped": len(dropped),
        "n_kept": len(kept),
        "per_index_hits": per_index_hits,
    }


# ---------------------------------------------------------------------------
# Experiment 1 split hygiene (pure stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskRecord:
    """One bank task: id, upstream source group, descriptions, example texts."""

    task_id: str
    source_group_id: str
    descriptions: tuple[str, ...]
    example_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalBuckets:
    """Explicit Experiment 1 evaluation buckets."""

    train_task_ids: tuple[str, ...]
    seen_tasks_unseen_descriptions: tuple[tuple[str, int], ...]
    task_disjoint_val: tuple[str, ...]
    task_disjoint_val_family_overlaps: tuple[str, ...]
    source_group_disjoint_heldout: tuple[str, ...]
    heldout_source_groups: tuple[str, ...]
    sealed_downstream_benchmarks: tuple[str, ...]
    n_train_descriptions: int
    content_overlap_audit: Mapping[str, Any] = field(default_factory=dict)


def _derivative_closure(
    groups: Iterable[str], derivative_links: Mapping[str, Sequence[str]]
) -> set[str]:
    adj: dict[str, set[str]] = {}
    for a, bs in derivative_links.items():
        for b in bs:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    out = set(groups)
    frontier = list(out)
    while frontier:
        g = frontier.pop()
        for nb in adj.get(g, ()):
            if nb not in out:
                out.add(nb)
                frontier.append(nb)
    return out


def assign_exp1_eval_buckets(
    tasks: Sequence[TaskRecord],
    *,
    task_disjoint_val_ids: Sequence[str],
    heldout_source_groups: Sequence[str],
    derivative_links: Mapping[str, Sequence[str]],
    sealed_downstream_benchmarks: Sequence[str],
    n_train_descriptions: int = 1,
) -> EvalBuckets:
    """Assign the four buckets and run the content-overlap check before dev.

    Held-out source groups are closed under `derivative_links` (for example a
    benchmark derived from a held-out family is excluded together). Any 13-gram
    or normalized-hash overlap between held-out-group texts and training texts
    fails closed.
    """
    by_id = {t.task_id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("Duplicate task_id in bank.")
    closure = _derivative_closure(heldout_source_groups, derivative_links)
    val_ids = set(task_disjoint_val_ids)
    unknown = val_ids - set(by_id)
    if unknown:
        raise ValueError(f"Unknown task_disjoint_val ids: {sorted(unknown)}")
    heldout_ids = sorted(t.task_id for t in tasks if t.source_group_id in closure)
    if val_ids & set(heldout_ids):
        raise ValueError("task_disjoint_val overlaps source_group_disjoint tasks.")
    train_ids = sorted(
        t.task_id
        for t in tasks
        if t.task_id not in val_ids and t.source_group_id not in closure
    )
    if not train_ids:
        raise ValueError("Empty training task set.")
    train_groups = {by_id[i].source_group_id for i in train_ids}
    if train_groups & closure:
        raise AssertionError("Held-out source group leaked into training.")
    overlaps = sorted({by_id[i].source_group_id for i in val_ids} & train_groups)
    train_desc_norm: set[str] = set()
    train_g13: set[str] = set()
    for tid in train_ids:
        rec = by_id[tid]
        for text in (*rec.descriptions[:n_train_descriptions], *rec.example_texts):
            fp = fingerprint_text(text)
            train_desc_norm.add(fp.norm_sha256)
            train_g13 |= fp.ngram13
    seen_unseen: list[tuple[str, int]] = []
    for tid in train_ids:
        for j, desc in enumerate(by_id[tid].descriptions):
            if j < n_train_descriptions:
                continue
            if fingerprint_text(desc).norm_sha256 in train_desc_norm:
                continue
            seen_unseen.append((tid, j))
    contaminated: list[str] = []
    for tid in heldout_ids:
        rec = by_id[tid]
        for text in (*rec.descriptions, *rec.example_texts):
            fp = fingerprint_text(text)
            if fp.norm_sha256 in train_desc_norm or fp.ngram13 & train_g13:
                contaminated.append(tid)
                break
    if contaminated:
        raise ValueError(
            "Content overlap between held-out source groups and training: "
            f"{sorted(set(contaminated))}"
        )
    return EvalBuckets(
        train_task_ids=tuple(train_ids),
        seen_tasks_unseen_descriptions=tuple(seen_unseen),
        task_disjoint_val=tuple(sorted(val_ids)),
        task_disjoint_val_family_overlaps=tuple(overlaps),
        source_group_disjoint_heldout=tuple(heldout_ids),
        heldout_source_groups=tuple(sorted(closure)),
        sealed_downstream_benchmarks=tuple(sealed_downstream_benchmarks),
        n_train_descriptions=int(n_train_descriptions),
        content_overlap_audit={
            "heldout_tasks_checked": len(heldout_ids),
            "ngram13_train_hashes": len(train_g13),
            "contaminated_tasks": 0,
        },
    )


def compose_stratum_condition_text(
    description: str,
    stratum: str,
    *,
    support_prompts: Sequence[str] = (),
    test_prompt_fingerprints: Iterable[str] = (),
) -> str:
    """Return the identical conditioning string handed to arms A, C and B."""
    if stratum in (STRATUM_1A, STRATUM_1C_LOSS):
        if support_prompts:
            raise ValueError("Stratum 1A receives descriptions only.")
        return description
    if stratum != STRATUM_1A_SUPP:
        raise ValueError(f"Stratum {stratum!r} has no text condition.")
    if len(support_prompts) != N_SUPPORT_PROMPTS_1A_SUPP:
        raise ValueError("Stratum 1A_supp needs exactly 8 support prompts.")
    banned = set(test_prompt_fingerprints)
    for sp in support_prompts:
        if fingerprint_text(sp).norm_sha256 in banned:
            raise ValueError("Support prompt collides with a test prompt.")
    lines = [description, "", "Examples:"]
    lines += [f"- {sp}" for sp in support_prompts]
    return "\n".join(lines)


def build_stratum_record(stratum: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Attach the access regime label; Stratum 1B can never be called zero-shot."""
    if stratum not in STRATUM_ACCESS_REGIMES:
        raise ValueError(f"Unknown stratum {stratum!r}")
    rec = dict(payload)
    regime = STRATUM_ACCESS_REGIMES[stratum]
    if "access_regime" in rec and rec["access_regime"] != regime:
        raise ValueError("access_regime label mismatch for stratum.")
    if stratum == STRATUM_1B:
        blob = json.dumps(rec, sort_keys=True, default=str).lower()
        if "zero-shot" in blob or "zero_shot" in blob or "zeroshot" in blob:
            raise ValueError("Stratum 1B may never be labeled zero-shot.")
    rec["stratum"] = stratum
    rec["access_regime"] = regime
    return rec


def assert_no_automatic_full_eval(config: Mapping[str, Any]) -> None:
    """Refuse any training config that would score downstream benchmarks."""
    for key in ("full_eval", "eval_on_benchmarks", "benchmark_eval_during_training"):
        if bool(config.get(key, False)):
            raise ValueError(f"Automatic downstream evaluation flag {key!r} is set.")


def assert_gpu_model_authorized(
    repo_id: str, n_params: int, *, confirm_over_2b: bool
) -> dict[str, Any]:
    """Fail closed for any parent above 2.0B params without explicit approval."""
    if int(n_params) <= 0:
        raise ValueError("n_params must be positive.")
    over = int(n_params) > MAX_UNGATED_GPU_PARAMS
    if over and not confirm_over_2b:
        raise PermissionError(
            f"{repo_id} has {n_params} params > 2.0B; requires "
            "--confirm-max-over-2b-gpu-approved."
        )
    return {"n_params": int(n_params), "over_2b": over, "repo_id": repo_id}


_LORA_KEY_RE = re.compile(
    r"layers\.(\d+)\.self_attn\.([qkv])_proj\.lora_([AB])(?:\.[A-Za-z0-9_]+)?\.weight$"
)


def verify_lol_qkv_modules_preserved(
    adapter_keys: Iterable[str], *, n_layers: int
) -> dict[str, Any]:
    """Every layer must carry q/k/v LoRA A and B factors (no silent k_proj drop)."""
    seen: set[tuple[int, str, str]] = set()
    for key in adapter_keys:
        m = _LORA_KEY_RE.search(key)
        if m:
            seen.add((int(m.group(1)), m.group(2), m.group(3)))
    missing = [
        f"layer{layer}.{mod}_proj.lora_{fac}"
        for layer in range(n_layers)
        for mod in ("q", "k", "v")
        for fac in ("A", "B")
        if (layer, mod, fac) not in seen
    ]
    if missing:
        k_missing = any(".k_proj." in m for m in missing)
        tag = "SILENT_K_PROJ_DROP" if k_missing else "MISSING_QKV_FACTOR"
        raise ValueError(f"{tag}: {missing[:6]} (n={len(missing)})")
    return {"label": MISTRAL_LOL_ADAPTED_RECIPE.label, "n_factors": len(seen)}


def verify_arm_module_sets_identical(
    module_sets_by_arm: Mapping[str, Iterable[str]],
) -> dict[str, Any]:
    """All arms must predict exactly the same module set."""
    sets = {arm: tuple(sorted(set(mods))) for arm, mods in module_sets_by_arm.items()}
    distinct = set(sets.values())
    if len(distinct) != 1:
        raise ValueError(f"Arm module sets differ: {sets}")
    return {"module_set": list(next(iter(distinct))), "n_arms": len(sets)}


# ---------------------------------------------------------------------------
# Permutation, bootstrap and power statistics (pure stdlib)
# ---------------------------------------------------------------------------


def deterministic_derangement(n: int, seed: int) -> list[int]:
    """Sattolo cyclic permutation: guaranteed `pi(i) != i` for every i."""
    if n < 2:
        raise ValueError("A derangement needs n >= 2.")
    perm = list(range(n))
    rng = random.Random(seed)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    if any(perm[i] == i for i in range(n)):
        raise AssertionError("Sattolo produced a fixed point.")
    return perm


def exact_paired_permutation_pvalue(
    diffs: Sequence[float],
    *,
    max_exact_n: int = 20,
    n_monte_carlo: int = 100_000,
    seed: int = 0,
) -> dict[str, Any]:
    """One-sided paired sign-flip permutation test of `mean(diffs) > 0`.

    Exact enumeration of all `2^N` sign patterns for `N <= max_exact_n`;
    otherwise a seeded Monte Carlo with the `(1 + hits) / (1 + draws)` rule.
    """
    d = [float(x) for x in diffs]
    n = len(d)
    if n == 0:
        raise ValueError("No paired differences.")
    if any(not math.isfinite(x) for x in d):
        raise ValueError("Non-finite paired difference.")
    total = math.fsum(d)
    scale = max(1.0, math.fsum(abs(x) for x in d))
    tol = 1e-12 * scale
    if n <= max_exact_n:
        sums = [0.0]
        for x in d:
            sums = sums + [s + x for s in sums]
        hits = sum(1 for s in sums if total - 2.0 * s >= total - tol)
        p = hits / float(len(sums))
        method = "exact_sign_flip"
        n_perm = len(sums)
    else:
        rng = random.Random(seed)
        hits = 0
        for _ in range(n_monte_carlo):
            stat = math.fsum(x if rng.random() < 0.5 else -x for x in d)
            if stat >= total - tol:
                hits += 1
        p = (1.0 + hits) / (1.0 + n_monte_carlo)
        method = "monte_carlo_sign_flip"
        n_perm = n_monte_carlo
    return {
        "mean_diff": total / n,
        "method": method,
        "n": n,
        "n_permutations": n_perm,
        "p_one_sided": p,
    }


def quantile_type7(values: Sequence[float], q: float) -> float:
    """Hyndman-Fan type-7 quantile of a sample."""
    if not values:
        raise ValueError("Empty sample.")
    v = sorted(float(x) for x in values)
    h = (len(v) - 1) * float(q)
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


@dataclass(frozen=True)
class ScoredItem:
    """One panel item scored by every arm (paired design)."""

    item_id: str
    pillar: str
    cluster_id: str
    scores: Mapping[str, float]


def composite_score(items: Sequence[ScoredItem], arm: str) -> float:
    """Equal-weight mean over pillars of within-pillar item means."""
    by_pillar: dict[str, list[float]] = {}
    for it in items:
        by_pillar.setdefault(it.pillar, []).append(float(it.scores[arm]))
    if not by_pillar:
        raise ValueError("No items.")
    return math.fsum(math.fsum(v) / len(v) for v in by_pillar.values()) / len(
        by_pillar
    )


def hierarchical_paired_bootstrap_iut(
    items: Sequence[ScoredItem],
    candidate_arm: str,
    comparator_arms: Sequence[str],
    *,
    n_boot: int = IUT_BOOTSTRAP_DRAWS,
    alpha: float = IUT_ALPHA,
    claim_threshold: float = COMPOSITE_CLAIM_THRESHOLD,
    seed: int = 20261212,
    allow_smoke_draws: bool = False,
) -> dict[str, Any]:
    """Intersection-union test over every comparator at level `alpha`.

    Paired two-stage bootstrap stratified by pillar: clusters are resampled
    within each pillar, then items within each drawn cluster. For comparator c,
    `p_c = (1 + #{Delta*_c <= 0}) / (B + 1)` and `LCB_c` is the `alpha`
    quantile. The IUT rejects only if `max_c p_c < alpha` and
    `min_c LCB_c > 0`. A population `> claim_threshold` claim is `CONFIRMED`
    only if the observed composite and its one-sided lower bound both exceed it.
    """
    if not comparator_arms:
        raise ValueError("At least one comparator is required.")
    if candidate_arm in comparator_arms:
        raise ValueError("Candidate cannot be its own comparator.")
    confirmatory = n_boot >= IUT_BOOTSTRAP_DRAWS
    if not confirmatory and not allow_smoke_draws:
        raise ValueError(f"Confirmatory IUT needs n_boot >= {IUT_BOOTSTRAP_DRAWS}.")
    arms = [candidate_arm, *comparator_arms]
    ids = [it.item_id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate item ids in paired panel.")
    rows: list[tuple[float, ...]] = []
    for it in items:
        missing = [a for a in arms if a not in it.scores]
        if missing:
            raise ValueError(f"Item {it.item_id} lacks paired scores for {missing}")
        row = tuple(float(it.scores[a]) for a in arms)
        if any(not math.isfinite(x) for x in row):
            raise ValueError(f"Non-finite score on item {it.item_id}")
        rows.append(row)
    structure: dict[str, dict[str, list[int]]] = {}
    for idx, it in enumerate(items):
        structure.setdefault(it.pillar, {}).setdefault(it.cluster_id, []).append(idx)
    pillars = sorted(structure)
    clusters = [[structure[p][c] for c in sorted(structure[p])] for p in pillars]
    n_arms = len(arms)
    obs = [composite_score(items, a) for a in arms]
    rng = random.Random(seed)
    boot: list[list[float]] = [[] for _ in range(n_arms)]
    for _ in range(n_boot):
        comp = [0.0] * n_arms
        for clus in clusters:
            k = len(clus)
            tot = [0.0] * n_arms
            cnt = 0
            for _c in range(k):
                members = clus[rng.randrange(k)]
                m = len(members)
                for _i in range(m):
                    row = rows[members[rng.randrange(m)]]
                    for a in range(n_arms):
                        tot[a] += row[a]
                cnt += m
            for a in range(n_arms):
                comp[a] += tot[a] / cnt
        for a in range(n_arms):
            boot[a].append(comp[a] / len(clusters))
    per_comp: dict[str, dict[str, float]] = {}
    for j, arm in enumerate(comparator_arms, start=1):
        deltas = [boot[0][b] - boot[j][b] for b in range(n_boot)]
        n_le0 = sum(1 for x in deltas if x <= 0.0)
        per_comp[arm] = {
            "delta_observed": obs[0] - obs[j],
            "lcb": quantile_type7(deltas, alpha),
            "p_one_sided": (1.0 + n_le0) / (n_boot + 1.0),
        }
    max_p = max(v["p_one_sided"] for v in per_comp.values())
    min_lcb = min(v["lcb"] for v in per_comp.values())
    cand_lcb = quantile_type7(boot[0], alpha)
    claim_ok = obs[0] > claim_threshold and cand_lcb > claim_threshold
    return {
        "alpha": alpha,
        "candidate_arm": candidate_arm,
        "candidate_composite_lcb": cand_lcb,
        "candidate_composite_observed": obs[0],
        "claim_threshold": claim_threshold,
        "composite_claim_status": "CONFIRMED" if claim_ok else "NOT_CONFIRMED",
        "confirmatory": confirmatory,
        "iut_max_p": max_p,
        "iut_min_lcb": min_lcb,
        "iut_rejects_all_nulls": bool(max_p < alpha and min_lcb > 0.0),
        "n_boot": n_boot,
        "n_items": len(items),
        "per_comparator": per_comp,
        "pillars": pillars,
    }


def paired_binary_sd_from_discordance(p10: float, p01: float) -> float:
    """SD of a paired 0/1 difference from dev discordance rates."""
    if p10 < 0 or p01 < 0 or p10 + p01 > 1:
        raise ValueError("Invalid discordance rates.")
    var = p10 + p01 - (p10 - p01) ** 2
    return math.sqrt(max(var, 0.0))


def compute_cluster_aware_power_and_mde(
    *,
    n_items: int,
    mean_cluster_size: float,
    icc: float,
    sd_paired_diff: float,
    alpha: float = IUT_ALPHA,
    power: float = 0.8,
) -> dict[str, float]:
    """One-sided paired MDE with a design effect `1 + (m - 1) * ICC`.

    An IUT needs no multiplicity correction: each comparator is tested at alpha.
    """
    if n_items <= 0 or mean_cluster_size < 1 or not 0 <= icc <= 1:
        raise ValueError("Invalid power inputs.")
    deff = 1.0 + (float(mean_cluster_size) - 1.0) * float(icc)
    n_eff = float(n_items) / deff
    nd = statistics.NormalDist()
    z = nd.inv_cdf(1.0 - alpha) + nd.inv_cdf(power)
    return {
        "alpha": alpha,
        "design_effect": deff,
        "mde": z * float(sd_paired_diff) / math.sqrt(n_eff),
        "n_effective": n_eff,
        "power": power,
    }


# ---------------------------------------------------------------------------
# Experiment 2: 8-pack x 8-state design and locked 8-fold protocol (stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceFamily:
    """One firewalled training source family belonging to exactly one pillar."""

    family_id: str
    pillar: str
    source_group_id: str


@dataclass(frozen=True)
class PackStateSpec:
    """One adapter state; siblings point at their parent and add 0 to N."""

    state_id: str
    pack: int
    kind: str
    weights: tuple[float, ...]
    is_blind_reference: bool
    parent_state_id: str | None = None

    @property
    def independent_unit(self) -> str:
        """Identifier counted toward independent N."""
        return self.parent_state_id or self.state_id


@dataclass(frozen=True)
class PackDesign:
    """Disjoint pack design with honest effective counts."""

    packs: tuple[tuple[SourceFamily, ...], ...]
    states: tuple[PackStateSpec, ...]
    n_packs_effective: int
    n_families_effective: int
    families_available_per_pillar: Mapping[str, int]
    fully_powered: bool
    shortfall_reason: str


def _rotate(weights: Sequence[float], k: int) -> tuple[float, ...]:
    n = len(weights)
    out = [0.0] * n
    for i, w in enumerate(weights):
        out[(i + k) % n] = float(w)
    return tuple(out)


def build_pack_states(pack: int) -> tuple[PackStateSpec, ...]:
    """The 8 states of one pack in `PILLARS` order of mixture weights."""
    weights = {
        "single_code": (1.0, 0.0, 0.0, 0.0),
        "single_math": (0.0, 1.0, 0.0, 0.0),
        "single_gk": (0.0, 0.0, 1.0, 0.0),
        "single_if": (0.0, 0.0, 0.0, 1.0),
        "pair_code_math": (0.5, 0.5, 0.0, 0.0),
        "pair_gk_if": (0.0, 0.0, 0.5, 0.5),
        "skewed_4skill": _rotate(SKEWED_BASE_WEIGHTS, pack % 4),
        BLIND_STATE_KIND: BALANCED_WEIGHTS,
    }
    return tuple(
        PackStateSpec(
            state_id=f"p{pack}:{kind}",
            pack=pack,
            kind=kind,
            weights=weights[kind],
            is_blind_reference=kind == BLIND_STATE_KIND,
        )
        for kind in STATE_KINDS
    )


def build_eight_pack_design(
    families: Sequence[SourceFamily], *, n_packs: int = N_PACKS
) -> PackDesign:
    """Assign one disjoint family per pillar per pack; never duplicate.

    With fewer than `n_packs` families in some pillar, the design shrinks to the
    exact effective pack count and reports the shortfall honestly.
    """
    ids = [f.family_id for f in families]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate family_id.")
    groups = [f.source_group_id for f in families]
    if len(set(groups)) != len(groups):
        raise ValueError("Source families must have disjoint source groups.")
    by_pillar: dict[str, list[SourceFamily]] = {p: [] for p in PILLARS}
    for fam in families:
        if fam.pillar not in by_pillar:
            raise ValueError(f"Unknown pillar {fam.pillar!r}")
        by_pillar[fam.pillar].append(fam)
    for p in PILLARS:
        by_pillar[p].sort(key=lambda f: f.family_id)
    counts = {p: len(v) for p, v in by_pillar.items()}
    eff = min(min(counts.values()), n_packs)
    if eff < 3:
        raise ValueError(
            f"Only {eff} packs possible (counts {counts}); the fold protocol "
            "needs >= 3."
        )
    packs = tuple(tuple(by_pillar[p][k] for p in PILLARS) for k in range(eff))
    states = tuple(s for k in range(eff) for s in build_pack_states(k))
    full = eff == n_packs
    reason = (
        ""
        if full
        else f"effective {eff} packs / {4 * eff} families (< {n_packs} per pillar)"
    )
    return PackDesign(
        packs=packs,
        states=states,
        n_packs_effective=eff,
        n_families_effective=4 * eff,
        families_available_per_pillar=counts,
        fully_powered=full,
        shortfall_reason=reason,
    )


def make_sibling_state(parent: PackStateSpec, tag: str) -> PackStateSpec:
    """A tau/mask/seed sibling grouped with its parent pack (adds +0 to N)."""
    return PackStateSpec(
        state_id=f"{parent.state_id}::{tag}",
        pack=parent.pack,
        kind=parent.kind,
        weights=parent.weights,
        is_blind_reference=parent.is_blind_reference,
        parent_state_id=parent.state_id,
    )


def count_independent_n(states: Iterable[PackStateSpec]) -> dict[str, int]:
    """Independent units (siblings collapse onto parents) and packs."""
    st = list(states)
    return {
        "n_independent_states": len({s.independent_unit for s in st}),
        "n_packs": len({s.pack for s in st}),
        "n_rows": len(st),
    }


@dataclass(frozen=True)
class FoldSpec:
    """One locked outer fold: 6 train packs, 1 dev pack, 1 test pack."""

    fold: int
    train_packs: tuple[int, ...]
    dev_pack: int
    test_pack: int
    train_state_ids: tuple[str, ...]
    dev_state_ids: tuple[str, ...]
    test_state_ids: tuple[str, ...]
    blind_test_state_id: str
    all_blind_state_ids: tuple[str, ...]


def build_locked_eight_fold_protocol(design: PackDesign) -> list[FoldSpec]:
    """Fold f: test pack f, dev pack f+1 (mod P), train = remaining packs."""
    n = design.n_packs_effective
    by_pack: dict[int, list[PackStateSpec]] = {}
    for s in design.states:
        by_pack.setdefault(s.pack, []).append(s)
    blinds = tuple(sorted(s.state_id for s in design.states if s.is_blind_reference))
    folds = []
    for f in range(n):
        dev = (f + 1) % n
        train = tuple(p for p in range(n) if p not in (f, dev))

        def _non_blind(p: int) -> tuple[str, ...]:
            return tuple(s.state_id for s in by_pack[p] if not s.is_blind_reference)

        blind_test = [s.state_id for s in by_pack[f] if s.is_blind_reference]
        folds.append(
            FoldSpec(
                fold=f,
                train_packs=train,
                dev_pack=dev,
                test_pack=f,
                train_state_ids=tuple(sid for p in train for sid in _non_blind(p)),
                dev_state_ids=_non_blind(dev),
                test_state_ids=_non_blind(f),
                blind_test_state_id=blind_test[0],
                all_blind_state_ids=blinds,
            )
        )
    return folds


def _base_state_id(state_id: str) -> str:
    return state_id.split("::", 1)[0]


def verify_fold_isolation(
    fold: FoldSpec,
    *,
    basis_state_ids: Iterable[str],
    decoder_state_ids: Iterable[str],
    standardizer_state_ids: Iterable[str],
    dev_selection_state_ids: Iterable[str],
) -> dict[str, Any]:
    """Fail closed on any blind, dev or test leak into fitting or selection."""
    train = set(fold.train_state_ids)
    dev = set(fold.dev_state_ids)
    blinds = set(fold.all_blind_state_ids)
    roles = {
        "basis": [_base_state_id(s) for s in basis_state_ids],
        "decoder": [_base_state_id(s) for s in decoder_state_ids],
        "standardizer": [_base_state_id(s) for s in standardizer_state_ids],
    }
    for role, ids in roles.items():
        blind_hit = sorted(set(ids) & blinds)
        if blind_hit:
            raise ValueError(f"BLIND_REFERENCE_LEAK into {role}: {blind_hit}")
        outside = sorted(set(ids) - train)
        if outside:
            raise ValueError(f"NON_TRAIN_STATE_LEAK into {role}: {outside}")
    sel = [_base_state_id(s) for s in dev_selection_state_ids]
    if set(sel) & blinds:
        raise ValueError("BLIND_REFERENCE_LEAK into dev selection.")
    if set(sel) - dev:
        raise ValueError(f"Dev selection uses non-dev states: {sorted(set(sel) - dev)}")
    return {
        "fold": fold.fold,
        "n_basis": len(roles["basis"]),
        "n_decoder": len(roles["decoder"]),
        "n_dev_selection": len(sel),
        "n_standardizer": len(roles["standardizer"]),
        "isolated": True,
    }


def classify_recovery_regime(state: PackStateSpec, fold: FoldSpec) -> str:
    """Within-span mixture (seen sources) vs unseen-source pack recovery."""
    if state.is_blind_reference:
        return "blind_balanced_reference_heldout"
    if state.pack == fold.test_pack:
        return "unseen_source_pack"
    if state.pack in fold.train_packs and state.kind not in STATE_KINDS[:4]:
        return "within_span_mixture"
    if state.pack in fold.train_packs:
        return "within_span_single_skill"
    return "dev_pack"


# ---------------------------------------------------------------------------
# Gate 0, convex hull target and eta selection (stdlib)
# ---------------------------------------------------------------------------


def evaluate_gate0_basis_retention(
    raw_gains: Mapping[str, Mapping[str, float]],
    filtered_gains: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """>= 95% retention of reliable gains (>= 0.05), else >= raw - 0.02."""
    rows = []
    for sid in sorted(raw_gains):
        for pillar in sorted(raw_gains[sid]):
            raw = float(raw_gains[sid][pillar])
            filt = float(filtered_gains[sid][pillar])
            if raw >= GATE0_RELIABLE_GAIN_MIN:
                ok = filt >= GATE0_RETENTION_FRACTION * raw
                rule = "retention_95pct"
            else:
                ok = filt >= raw - GATE0_ABS_TOLERANCE
                rule = "abs_tolerance_0p02"
            rows.append(
                {"filtered": filt, "passed": ok, "pillar": pillar, "raw": raw,
                 "rule": rule, "state_id": sid}
            )
    return {"n_checks": len(rows), "passed": all(r["passed"] for r in rows),
            "rows": rows}


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def project_simplex(v: Sequence[float]) -> list[float]:
    """Euclidean projection onto the probability simplex (sort-based)."""
    u = sorted((float(x) for x in v), reverse=True)
    css = 0.0
    theta = 0.0
    for k, uk in enumerate(u, start=1):
        css += uk
        t = (css - 1.0) / k
        if uk - t > 0:
            theta = t
    return [max(float(x) - theta, 0.0) for x in v]


def project_onto_convex_hull_with_origin(
    vertices: Sequence[Sequence[float]],
    target: Sequence[float],
    *,
    max_iter: int = 50_000,
    gap_tol: float = 1e-12,
) -> dict[str, Any]:
    """Project `target` onto `conv({v_i} U {0})` by accelerated projected gradient.

    Weights cover `[origin, v_1, ..., v_N]` and lie on the simplex; the
    Frank-Wolfe duality gap certifies `f(w) - f* <= gap`.
    """
    dim = len(target)
    verts = [[0.0] * dim] + [[float(x) for x in v] for v in vertices]
    if any(len(v) != dim for v in verts):
        raise ValueError("Vertex dimension mismatch.")
    n = len(verts)
    t = [float(x) for x in target]
    lip = 2.0 * math.fsum(_dot(v, v) for v in verts) + 1e-12
    w = [1.0 / n] * n
    y = list(w)
    tk = 1.0

    def _point(ws: Sequence[float]) -> list[float]:
        return [math.fsum(ws[i] * verts[i][k] for i in range(n)) for k in range(dim)]

    def _grad(ws: Sequence[float]) -> list[float]:
        r = [p - q for p, q in zip(_point(ws), t, strict=True)]
        return [2.0 * _dot(verts[i], r) for i in range(n)]

    gap = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        g = _grad(y)
        w_new = project_simplex([y[i] - g[i] / lip for i in range(n)])
        tk_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        mom = (tk - 1.0) / tk_new
        y = [w_new[i] + mom * (w_new[i] - w[i]) for i in range(n)]
        w, tk = w_new, tk_new
        if it % 25 == 0 or it == max_iter:
            gw = _grad(w)
            gap = _dot(gw, w) - min(gw)
            if gap <= gap_tol:
                break
    point = _point(w)
    sq = math.fsum((p - q) ** 2 for p, q in zip(point, t, strict=True))
    return {
        "fw_duality_gap": gap,
        "iterations": it,
        "origin_weight": w[0],
        "point": point,
        "sq_dist": sq,
        "weights": w[1:],
    }


def compute_training_fold_scales(vectors: Sequence[Sequence[float]]) -> list[float]:
    """Per-coordinate training-fold SD (scale only, so the origin stays fixed)."""
    if len(vectors) < 2:
        raise ValueError("Need >= 2 training vectors for scales.")
    dim = len(vectors[0])
    out = []
    for k in range(dim):
        sd = statistics.pstdev([float(v[k]) for v in vectors])
        out.append(sd if sd > 1e-12 else 1.0)
    return out


@dataclass(frozen=True)
class HullTargetPlan:
    """Convex-hull-projected behavior target and its exact coefficients."""

    state_ids: tuple[str, ...]
    weights: tuple[float, ...]
    origin_weight: float
    eta: float
    scales: tuple[float, ...]
    utopia_raw: tuple[float, ...]
    target_raw: tuple[float, ...]
    sq_dist_scaled: float
    fw_duality_gap: float

    def coefficients(self) -> dict[str, float]:
        """`eta * w_i` per training state: shared by decoder and Static-Hull-Sum."""
        return {
            sid: self.eta * w
            for sid, w in zip(self.state_ids, self.weights, strict=True)
        }


def plan_convex_hull_target(
    train_delta_b: Mapping[str, Sequence[float]], *, eta: float
) -> HullTargetPlan:
    """Utopia per-pillar max projected onto the hull of training shifts and 0."""
    if eta not in TRUST_REGION_ETA_GRID:
        raise ValueError(f"eta {eta} not in locked grid {TRUST_REGION_ETA_GRID}")
    sids = tuple(sorted(train_delta_b))
    vecs = [[float(x) for x in train_delta_b[s]] for s in sids]
    dim = len(vecs[0])
    utopia = [max(v[k] for v in vecs) for k in range(dim)]
    scales = compute_training_fold_scales(vecs)
    scaled = [[v[k] / scales[k] for k in range(dim)] for v in vecs]
    proj = project_onto_convex_hull_with_origin(
        scaled, [utopia[k] / scales[k] for k in range(dim)]
    )
    w = tuple(float(x) for x in proj["weights"])
    target = tuple(
        eta * math.fsum(w[i] * vecs[i][k] for i in range(len(sids)))
        for k in range(dim)
    )
    return HullTargetPlan(
        state_ids=sids,
        weights=w,
        origin_weight=float(proj["origin_weight"]),
        eta=float(eta),
        scales=tuple(scales),
        utopia_raw=tuple(utopia),
        target_raw=target,
        sq_dist_scaled=float(proj["sq_dist"]),
        fw_duality_gap=float(proj["fw_duality_gap"]),
    )


def verify_static_hull_sum_parity(
    plan: HullTargetPlan,
    static_coefficients: Mapping[str, float],
    decoder_target_coefficients: Mapping[str, float],
) -> dict[str, Any]:
    """Decoder target and Static-Hull-Sum must use the exact same `eta * w`."""
    ref = plan.coefficients()
    for name, got in (
        ("static_hull_sum", static_coefficients),
        ("decoder_target", decoder_target_coefficients),
    ):
        if set(got) != set(ref):
            raise ValueError(f"{name} state set differs from hull plan.")
        bad = [s for s in ref if float(got[s]) != ref[s]]
        if bad:
            raise ValueError(f"{name} coefficients differ from eta*w on {bad[:4]}")
    return {"n_states": len(ref), "parity": True, "sum_coeff": math.fsum(ref.values())}


def select_trust_region_eta_on_dev(
    dev_results: Mapping[float, Mapping[str, Any]],
) -> dict[str, Any]:
    """Pick eta on the dev pack only: max dev composite among retention passes."""
    if set(dev_results) != set(TRUST_REGION_ETA_GRID):
        raise ValueError("Dev results must cover exactly the locked eta grid.")
    ok = [
        (float(r["dev_composite"]), -eta, eta)
        for eta, r in dev_results.items()
        if bool(r["retention_ok"])
    ]
    if not ok:
        return {"eta": None, "reason": "NO_ETA_PASSES_RETENTION"}
    best = max(ok)
    return {"dev_composite": best[0], "eta": best[2], "reason": "selected_on_dev"}


# ---------------------------------------------------------------------------
# Ridge capability prediction with equal budgets (stdlib)
# ---------------------------------------------------------------------------


def _cholesky_solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("Matrix not positive definite.")
                low[i][j] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - math.fsum(low[i][k] * y[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (
            y[i] - math.fsum(low[k][i] * x[k] for k in range(i + 1, n))
        ) / low[i][i]
    return x


def ridge_fit_predict_dual(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[float],
    x_test: Sequence[Sequence[float]],
    ridge_lambda: float,
) -> list[float]:
    """Kernel-form ridge with train-only standardization and centered target."""
    if ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be > 0.")
    dim = len(x_train[0])
    mu = [statistics.fmean(r[k] for r in x_train) for k in range(dim)]
    sd = []
    for k in range(dim):
        s = statistics.pstdev([r[k] for r in x_train])
        sd.append(s if s > 1e-12 else 1.0)

    def _z(r: Sequence[float]) -> list[float]:
        return [(r[k] - mu[k]) / sd[k] for k in range(dim)]

    ztr = [_z(r) for r in x_train]
    zte = [_z(r) for r in x_test]
    ym = statistics.fmean(y_train)
    yc = [y - ym for y in y_train]
    n = len(ztr)
    kmat = [[_dot(ztr[i], ztr[j]) + (ridge_lambda if i == j else 0.0)
             for j in range(n)] for i in range(n)]
    alpha = _cholesky_solve(kmat, yc)
    return [ym + math.fsum(alpha[i] * _dot(ztr[i], z) for i in range(n)) for z in zte]


def pack_heldout_capability_prediction(
    feature_families: Mapping[str, Mapping[str, Sequence[float]]],
    targets: Mapping[str, float],
    folds: Sequence[FoldSpec],
    *,
    ridge_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> dict[str, Any]:
    """Equal-ridge-budget pack-held-out prediction vs the training-fold mean.

    Every family gets the same lambda grid, the same train-only standardization
    and the same dev-pack selection rule; test packs (including the blind
    reference) are scored once.
    """
    out: dict[str, Any] = {}
    sse_mean = 0.0
    n_test = 0
    for fold in folds:
        test_ids = [*fold.test_state_ids, fold.blind_test_state_id]
        ym = statistics.fmean(targets[s] for s in fold.train_state_ids)
        sse_mean += math.fsum((targets[s] - ym) ** 2 for s in test_ids)
        n_test += len(test_ids)
    out["training_fold_mean"] = {"test_mse": sse_mean / n_test, "r2_vs_mean": 0.0}
    for fam, feats in sorted(feature_families.items()):
        sse = 0.0
        lams = []
        for fold in folds:
            xtr = [feats[s] for s in fold.train_state_ids]
            ytr = [targets[s] for s in fold.train_state_ids]
            xdv = [feats[s] for s in fold.dev_state_ids]
            ydv = [targets[s] for s in fold.dev_state_ids]
            best = None
            for lam in ridge_grid:
                pred = ridge_fit_predict_dual(xtr, ytr, xdv, lam)
                mse = statistics.fmean(
                    (p - y) ** 2 for p, y in zip(pred, ydv, strict=True)
                )
                if best is None or mse < best[0]:
                    best = (mse, lam)
            assert best is not None
            lams.append(best[1])
            test_ids = [*fold.test_state_ids, fold.blind_test_state_id]
            xte = [feats[s] for s in test_ids]
            pred = ridge_fit_predict_dual(xtr, ytr, xte, best[1])
            sse += math.fsum(
                (p - targets[s]) ** 2 for p, s in zip(pred, test_ids, strict=True)
            )
        out[fam] = {
            "r2_vs_mean": 1.0 - sse / sse_mean if sse_mean > 0 else 0.0,
            "selected_lambdas": lams,
            "test_mse": sse / n_test,
        }
    return out


# ---------------------------------------------------------------------------
# LiveCodeBench dual interface harness (stdlib; executor injected)
# ---------------------------------------------------------------------------


class _NoGlobalsUnpickler(pickle.Unpickler):
    """Unpickler that only admits builtin primitives (no class lookups)."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Forbidden global {module}.{name}")


def safe_unpickle_primitive(raw: bytes) -> Any:
    """Decode LiveCodeBench private-test payloads without executing globals."""
    return _NoGlobalsUnpickler(io.BytesIO(raw)).load()


def parse_lcb_metadata(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return the item metadata dict (JSON string or mapping)."""
    meta = item.get("metadata") or {}
    if isinstance(meta, str):
        meta = json.loads(meta) if meta.strip() else {}
    if not isinstance(meta, Mapping):
        raise ValueError("LiveCodeBench metadata must be a mapping.")
    return dict(meta)


def lcb_function_name(item: Mapping[str, Any]) -> str:
    """Function name from `fn_name` / metadata `func_name` (empty if none)."""
    meta = parse_lcb_metadata(item)
    name = item.get("fn_name") or meta.get("func_name") or meta.get("fn_name")
    return str(name or "")


def classify_livecodebench_interface(item: Mapping[str, Any]) -> str:
    """Route by `starter_code` / `fn_name` metadata, never by default to stdin."""
    starter = str(item.get("starter_code") or "").strip()
    fn = lcb_function_name(item)
    tests = list(item.get("tests") or [])
    kinds = {str(t.get("testtype", "")) for t in tests}
    if starter or fn:
        if not fn:
            raise ValueError("Function-interface item lacks fn_name/func_name.")
        if kinds - {"functional", ""}:
            raise ValueError("Function-interface item carries stdin tests.")
        return LCB_INTERFACE_FUNCTION
    if kinds - {"stdin", ""}:
        raise ValueError("stdin item carries functional tests.")
    return LCB_INTERFACE_STDIN


def build_livecodebench_prompt(item: Mapping[str, Any]) -> str:
    """Interface-specific prompt; the full problem text is kept (no clipping)."""
    text = str(item["question_content"])
    mode = classify_livecodebench_interface(item)
    if mode == LCB_INTERFACE_STDIN:
        return (
            "Solve the following problem in Python 3. Read the input from "
            "standard input and write the answer to standard output.\n\n"
            f"{text}\n\nReturn the complete program in one ```python code block."
        )
    starter = str(item.get("starter_code") or "")
    return (
        "Solve the following problem in Python 3 by completing the given "
        "function/class signature. Do not read standard input.\n\n"
        f"{text}\n\nStarter code:\n```python\n{starter}\n```\n\n"
        "Return the completed code in one ```python code block."
    )


_CODE_BLOCK_RE = re.compile(r"```(?:python|py|Python)?[^\n]*\n(.*?)```", re.DOTALL)


def extract_python_code_block(text: str) -> tuple[str, bool]:
    """Last fenced code block; `(code, extracted)`."""
    blocks = _CODE_BLOCK_RE.findall(text)
    if not blocks:
        return "", False
    code = blocks[-1].strip("\n")
    return code, bool(code.strip())


def build_function_interface_harness(
    fn_name: str, tests: Sequence[Mapping[str, Any]]
) -> str:
    """Unit-test call harness: JSON args per line, JSON expected output."""
    cases = [[str(t["input"]), str(t["output"])] for t in tests]
    if not cases:
        raise ValueError("Function-interface item has no tests.")
    payload = json.dumps(cases)
    return (
        "import json as _j\n"
        "import math as _m\n"
        f"_cases = _j.loads({payload!r})\n"
        "if 'Solution' in globals():\n"
        f"    _fn = getattr(globals()['Solution'](), {fn_name!r})\n"
        "else:\n"
        f"    _fn = globals()[{fn_name!r}]\n"
        "def _eq(a, b):\n"
        "    if isinstance(a, bool) or isinstance(b, bool):\n"
        "        return a == b\n"
        "    if isinstance(a, (int, float)) and isinstance(b, (int, float)):\n"
        "        return _m.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)\n"
        "    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):\n"
        "        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))\n"
        "    return a == b\n"
        "for _inp, _out in _cases:\n"
        "    _args = [_j.loads(_ln) for _ln in _inp.split('\\n') if _ln.strip()]\n"
        "    _got = _fn(*_args)\n"
        "    assert _eq(_got, _j.loads(_out)), (_got, _out)\n"
    )


CodeExecutor = Callable[..., Mapping[str, Any]]


def default_sandboxed_executor() -> CodeExecutor:
    """Reuse the Flagship 1 rlimit / process-group sandbox."""
    from .hyper_tangent_flagship1 import execute_python_code_sandboxed

    return execute_python_code_sandboxed


def grade_livecodebench_item(
    candidate_code: str,
    item: Mapping[str, Any],
    *,
    executor: CodeExecutor | None = None,
    timeout_sec: float = 6.0,
) -> dict[str, Any]:
    """Score 1.0 only if every test passes under the item's own interface."""
    run = executor or default_sandboxed_executor()
    mode = classify_livecodebench_interface(item)
    tests = list(item.get("tests") or [])
    if not tests:
        raise ValueError("LiveCodeBench item has no tests.")
    if not candidate_code.strip():
        return {"interface": mode, "passed": False, "score": 0.0, "n_tests": len(tests)}
    if mode == LCB_INTERFACE_FUNCTION:
        harness = build_function_interface_harness(lcb_function_name(item), tests)
        res = run(candidate_code, harness, timeout_sec=timeout_sec)
        ok = bool(res.get("passed"))
        return {
            "interface": mode,
            "n_tests": len(tests),
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "timed_out": bool(res.get("timed_out", False)),
        }
    timed_out = False
    for t in tests:
        res = run(
            candidate_code,
            "",
            stdin_text=str(t["input"]),
            expected_stdout=str(t["output"]),
            timeout_sec=timeout_sec,
        )
        timed_out = timed_out or bool(res.get("timed_out", False))
        if not bool(res.get("passed")):
            return {"interface": mode, "n_tests": len(tests), "passed": False,
                    "score": 0.0, "timed_out": timed_out}
    return {"interface": mode, "n_tests": len(tests), "passed": True, "score": 1.0,
            "timed_out": False}


LCB_CANARY_STDIN_ITEM: dict[str, Any] = {
    "question_content": "Read two integers a and b on one line and print a + b.",
    "starter_code": "",
    "metadata": "{}",
    "tests": [
        {"input": "1 2\n", "output": "3\n", "testtype": "stdin"},
        {"input": "10 -4\n", "output": "6\n", "testtype": "stdin"},
    ],
}
LCB_CANARY_FUNCTION_ITEM: dict[str, Any] = {
    "question_content": "Return the sum of the two integers a and b.",
    "starter_code": (
        "class Solution:\n    def addTwo(self, a: int, b: int) -> int:\n        "
    ),
    "metadata": '{"func_name": "addTwo"}',
    "tests": [
        {"input": "1\n2", "output": "3", "testtype": "functional"},
        {"input": "10\n-4", "output": "6", "testtype": "functional"},
    ],
}
LCB_CANARY_PROGRAMS: dict[str, dict[str, str]] = {
    LCB_INTERFACE_STDIN: {
        "good": "a, b = map(int, input().split())\nprint(a + b)\n",
        "wrong_answer": "a, b = map(int, input().split())\nprint(a - b)\n",
        "timeout": "while True:\n    pass\n",
        "syntax_error": "def broken(:\n    pass\n",
    },
    LCB_INTERFACE_FUNCTION: {
        "good": (
            "class Solution:\n    def addTwo(self, a: int, b: int) -> int:\n"
            "        return a + b\n"
        ),
        "wrong_answer": (
            "class Solution:\n    def addTwo(self, a: int, b: int) -> int:\n"
            "        return a - b\n"
        ),
        "timeout": (
            "class Solution:\n    def addTwo(self, a: int, b: int) -> int:\n"
            "        while True:\n            pass\n"
        ),
        "syntax_error": "class Solution:\n    def addTwo(self, a, b:\n        return\n",
    },
}


def verify_livecodebench_dual_interface_canaries(
    executor: CodeExecutor | None = None, *, timeout_sec: float = 1.5
) -> dict[str, Any]:
    """Known-good must score 1.0; wrong/timeout/syntax/cross-interface score 0.0."""
    items = {
        LCB_INTERFACE_STDIN: LCB_CANARY_STDIN_ITEM,
        LCB_INTERFACE_FUNCTION: LCB_CANARY_FUNCTION_ITEM,
    }
    results: dict[str, float] = {}
    for mode, item in items.items():
        if classify_livecodebench_interface(item) != mode:
            raise AssertionError(f"Canary routing failed for {mode}")
        for label, code in LCB_CANARY_PROGRAMS[mode].items():
            res = grade_livecodebench_item(
                code, item, executor=executor, timeout_sec=timeout_sec
            )
            results[f"{mode}:{label}"] = float(res["score"])
    other = {
        LCB_INTERFACE_STDIN: LCB_INTERFACE_FUNCTION,
        LCB_INTERFACE_FUNCTION: LCB_INTERFACE_STDIN,
    }
    for mode, item in items.items():
        code = LCB_CANARY_PROGRAMS[other[mode]]["good"]
        res = grade_livecodebench_item(
            code, item, executor=executor, timeout_sec=timeout_sec
        )
        results[f"{mode}:cross_interface_good"] = float(res["score"])
    long_item = dict(LCB_CANARY_STDIN_ITEM)
    long_item["question_content"] = "x" * 5000 + " END_OF_PROBLEM_MARKER"
    if "END_OF_PROBLEM_MARKER" not in build_livecodebench_prompt(long_item):
        raise AssertionError("Problem text was clipped.")
    bad = {
        k: v
        for k, v in results.items()
        if (k.endswith(":good") and v != 1.0) or (not k.endswith(":good") and v != 0.0)
    }
    if bad:
        raise AssertionError(f"LiveCodeBench canary failure: {bad}")
    return {"all_passed": True, "no_clipping_verified": True, "scores": results}


# ---------------------------------------------------------------------------
# Generation accounting and matched comparators (stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationRecord:
    """One generated answer and its cap/extraction bookkeeping."""

    arm: str
    sub_benchmark: str
    item_id: str
    n_new_tokens: int
    max_new_tokens: int
    answer_extracted: bool


def summarize_generation_accounting(
    records: Sequence[GenerationRecord],
) -> dict[str, dict[str, Any]]:
    """Per arm x sub-benchmark `cap_hit_rate` and `answer_extraction_rate`."""
    groups: dict[str, list[GenerationRecord]] = {}
    for r in records:
        cap = GENERATION_TOKEN_CAPS.get(r.sub_benchmark)
        if cap is None:
            raise ValueError(f"Unknown sub-benchmark {r.sub_benchmark!r}")
        if r.max_new_tokens != cap:
            raise ValueError(
                f"{r.arm}/{r.sub_benchmark}: max_new_tokens {r.max_new_tokens} "
                f"!= locked cap {cap}"
            )
        if not 0 <= r.n_new_tokens <= r.max_new_tokens:
            raise ValueError(f"Invalid n_new_tokens on {r.item_id}")
        groups.setdefault(f"{r.arm}::{r.sub_benchmark}", []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        n = len(rs)
        out[key] = {
            "answer_extraction_rate": sum(r.answer_extracted for r in rs) / n,
            "cap_hit_rate": sum(r.n_new_tokens >= r.max_new_tokens for r in rs) / n,
            "max_new_tokens": rs[0].max_new_tokens,
            "n_items": n,
        }
    return out


MT_LORA_MATCH_FIELDS: tuple[str, ...] = (
    "parent_repo_id",
    "target_modules",
    "rank",
    "alpha",
    "prompt_set_sha256",
    "accepted_label_sha256",
    "teacher_distribution_sha256",
    "retention_examples_sha256",
    "token_exposure",
    "validation_set_sha256",
    "tuning_budget_trials",
)


def verify_data_matched_mt_lora(
    bank_budget: Mapping[str, Any], mt_budget: Mapping[str, Any]
) -> dict[str, Any]:
    """Direct multi-task LoRA must match the bank on every data/tuning field."""
    diffs = [
        f for f in MT_LORA_MATCH_FIELDS if bank_budget.get(f) != mt_budget.get(f)
    ]
    missing = [f for f in MT_LORA_MATCH_FIELDS if f not in bank_budget]
    if missing or diffs:
        raise ValueError(f"MT-LoRA not data-matched: missing={missing} diff={diffs}")
    return {"fields_matched": list(MT_LORA_MATCH_FIELDS), "data_matched": True}


def compute_compute_matched_mt_lora_steps(
    *,
    bank_gpu_seconds: float,
    probing_gpu_seconds: float,
    dev_search_gpu_seconds: float,
    mt_lora_seconds_per_step: float,
    data_matched_steps: int,
) -> dict[str, Any]:
    """Steps so total MT-LoRA GPU-seconds match bank + probing + dev search."""
    if mt_lora_seconds_per_step <= 0:
        raise ValueError("mt_lora_seconds_per_step must be > 0.")
    total = bank_gpu_seconds + probing_gpu_seconds + dev_search_gpu_seconds
    steps = max(int(data_matched_steps), math.ceil(total / mt_lora_seconds_per_step))
    return {
        "compute_matched_steps": steps,
        "data_matched_steps": int(data_matched_steps),
        "pipeline_gpu_seconds": total,
    }


# ---------------------------------------------------------------------------
# Eval-split guards (reuse the Flagship 1 thread-local guard)
# ---------------------------------------------------------------------------


def stage1c_fit_guard() -> contextlib.AbstractContextManager[Any]:
    """`EvalSplitAccessGuard(forbid_eval_access=True)` for fit/projection/dev."""
    from .hyper_tangent_flagship1 import EvalSplitAccessGuard

    return EvalSplitAccessGuard(forbid_eval_access=True)


def assert_sealed_access_allowed(label: str) -> None:
    """Raise `EVAL_ACCESSED_BEFORE_FREEZE` inside any active fit guard."""
    from .hyper_tangent_flagship1 import assert_eval_split_access_allowed

    assert_eval_split_access_allowed(label)


class SealedDownstreamBenchmarkVault:
    """Sealed downstream benchmarks: opened once each, only after freeze."""

    def __init__(self, loaders: Mapping[str, Callable[[], Any]]) -> None:
        self._loaders = dict(loaders)
        self._frozen_sha: str | None = None
        self._opened: list[str] = []

    def freeze(self, frozen_artifact_sha256: str) -> None:
        """Bind the frozen decoder/checkpoint digest; irreversible."""
        if not _SHA256_HEX_RE.fullmatch(frozen_artifact_sha256):
            raise ValueError("Freeze digest must be 64-hex SHA-256.")
        if self._frozen_sha is not None:
            raise RuntimeError("Vault already frozen.")
        self._frozen_sha = frozen_artifact_sha256

    def open_once(self, name: str) -> Any:
        """Open one sealed benchmark exactly once after freeze."""
        if self._frozen_sha is None:
            raise RuntimeError(f"SEALED_BEFORE_FREEZE: {name}")
        assert_sealed_access_allowed(f"stage1c_sealed:{name}")
        if name in self._opened:
            raise RuntimeError(f"SEALED_ALREADY_TOUCHED: {name}")
        if name not in self._loaders:
            raise KeyError(name)
        self._opened.append(name)
        return self._loaders[name]()

    @property
    def access_log(self) -> dict[str, Any]:
        """Freeze digest and opened benchmarks in order."""
        return {"frozen_sha256": self._frozen_sha, "opened": list(self._opened)}


# ---------------------------------------------------------------------------
# Exact low-rank algebra in a metric Sigma (FP64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LowRankDelta:
    """Exact factored update `scale * B @ A` (`B`: d_out x r, `A`: r x d_in)."""

    b: torch.Tensor
    a: torch.Tensor
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.b.dim() != 2 or self.a.dim() != 2:
            raise ValueError("LowRankDelta factors must be 2-D.")
        if self.b.shape[1] != self.a.shape[0]:
            raise ValueError("LowRankDelta inner rank mismatch.")

    @property
    def rank(self) -> int:
        """Factor rank (an upper bound on the matrix rank)."""
        return int(self.a.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        """`(d_out, d_in)`."""
        return int(self.b.shape[0]), int(self.a.shape[1])

    def dense(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Materialize `scale * B @ A` (tests and small layers only)."""
        return (float(self.scale) * self.b.to(dtype)) @ self.a.to(dtype)


Adapter = Mapping[str, LowRankDelta]


def input_cov_key(path: str) -> str:
    """Input-covariance key: q/k/v of one attention block share one input."""
    return path.rsplit(".", 1)[0]


def _sigma_for(
    sigmas: Mapping[str, torch.Tensor] | None, path: str
) -> torch.Tensor | None:
    if sigmas is None:
        return None
    if path in sigmas:
        return sigmas[path]
    return sigmas[input_cov_key(path)]


def _factor_inner(
    xb: torch.Tensor,
    xa: torch.Tensor,
    yb: torch.Tensor,
    ya: torch.Tensor,
    sigma: torch.Tensor | None = None,
) -> torch.Tensor:
    """`tr(Bx Ax Sigma Ay^T By^T)` without forming d_out x d_in (batched)."""
    core_b = yb.transpose(-1, -2) @ xb
    left = ya if sigma is None else ya @ sigma
    core_a = left @ xa.transpose(-1, -2)
    return (core_b * core_a).sum(dim=(-2, -1))


def lowrank_inner(
    x: LowRankDelta, y: LowRankDelta, sigma: torch.Tensor | None = None
) -> float:
    """`<X, Y>_Sigma = tr(X Sigma Y^T)` in FP64."""
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch {x.shape} vs {y.shape}")
    dev = x.b.device
    f64 = torch.float64
    sig = None if sigma is None else sigma.to(dev, f64)
    val = _factor_inner(
        x.b.to(dev, f64), x.a.to(dev, f64), y.b.to(dev, f64), y.a.to(dev, f64), sig
    )
    return float(x.scale) * float(y.scale) * float(val)


def adapter_inner(
    x: Adapter, y: Adapter, sigmas: Mapping[str, torch.Tensor] | None = None
) -> float:
    """Sum of per-module metric inner products."""
    if set(x) != set(y):
        raise ValueError("Adapters cover different modules.")
    return math.fsum(
        lowrank_inner(x[k], y[k], _sigma_for(sigmas, k)) for k in sorted(x)
    )


def adapter_cosine(
    x: Adapter, y: Adapter, sigmas: Mapping[str, torch.Tensor] | None = None
) -> float:
    """Metric cosine; 0.0 if either side has zero norm."""
    xx = adapter_inner(x, x, sigmas)
    yy = adapter_inner(y, y, sigmas)
    if xx <= 0.0 or yy <= 0.0:
        return 0.0
    return adapter_inner(x, y, sigmas) / math.sqrt(xx * yy)


def normalized_action_error(
    pred: Adapter, true: Adapter, sigmas: Mapping[str, torch.Tensor] | None = None
) -> float:
    """`||(P - T) Sigma^1/2||_F^2 / ||T Sigma^1/2||_F^2` (no-op gives exactly 1)."""
    tt = adapter_inner(true, true, sigmas)
    if tt <= 0.0:
        raise ValueError("True adapter has zero norm.")
    err = adapter_inner(pred, pred, sigmas) - 2.0 * adapter_inner(pred, true, sigmas)
    return max(err + tt, 0.0) / tt


def zero_adapter_like(adapter: Adapter) -> dict[str, LowRankDelta]:
    """Exact `Delta W == 0` adapter (arm N0)."""
    out = {}
    for k, d in adapter.items():
        o, i = d.shape
        out[k] = LowRankDelta(
            b=torch.zeros(o, 1, dtype=torch.float64),
            a=torch.zeros(1, i, dtype=torch.float64),
            scale=1.0,
        )
    return out


def combine_adapters(
    adapters: Sequence[Adapter], coeffs: Sequence[float]
) -> dict[str, LowRankDelta]:
    """Exact `sum_k c_k * dW_k` by factor concatenation (no truncation)."""
    if len(adapters) != len(coeffs) or not adapters:
        raise ValueError("adapters/coeffs length mismatch.")
    keys = set(adapters[0])
    if any(set(a) != keys for a in adapters):
        raise ValueError("Adapters cover different modules.")
    out: dict[str, LowRankDelta] = {}
    for k in sorted(keys):
        bs = []
        as_ = []
        for ad, c in zip(adapters, coeffs, strict=True):
            if float(c) == 0.0:
                continue
            d = ad[k]
            bs.append(float(c) * float(d.scale) * d.b.to(torch.float64))
            as_.append(d.a.to(torch.float64))
        if not bs:
            out[k] = zero_adapter_like({k: adapters[0][k]})[k]
            continue
        out[k] = LowRankDelta(b=torch.cat(bs, dim=1), a=torch.cat(as_, dim=0))
    return out


def compute_cross_cosine_matrix(
    preds: Sequence[Adapter],
    trues: Sequence[Adapter],
    sigmas: Mapping[str, torch.Tensor] | None = None,
) -> list[list[float]]:
    """`M_ij = cos_Sigma(dW_hat(c_i), dW_j)`."""
    pn = [adapter_inner(p, p, sigmas) for p in preds]
    tn = [adapter_inner(t, t, sigmas) for t in trues]
    mat = []
    for i, p in enumerate(preds):
        row = []
        for j, t in enumerate(trues):
            den = math.sqrt(pn[i] * tn[j]) if pn[i] > 0 and tn[j] > 0 else 0.0
            row.append(adapter_inner(p, t, sigmas) / den if den > 0 else 0.0)
        mat.append(row)
    return mat


def evaluate_anti_collapse_alignment_gate(
    m_matrix: Sequence[Sequence[float]],
    output_cos_matrix: Sequence[Sequence[float]],
    *,
    action_errors: Sequence[float],
    train_mean_action_errors: Sequence[float],
    functional_recovery: Mapping[str, float] | None,
    derangement: Sequence[int],
    alpha: float = ANTI_COLLAPSE_ALPHA,
    metric_label: str = "identity",
) -> dict[str, Any]:
    """Mandatory pre-benchmark gate; benchmark scoring unlocks only on PASS."""
    n = len(m_matrix)
    if n < 2 or any(len(r) != n for r in m_matrix):
        raise ValueError("M must be square with N >= 2.")
    if sorted(derangement) != list(range(n)) or any(
        derangement[i] == i for i in range(n)
    ):
        raise ValueError("derangement must be a permutation without fixed points.")
    pi = list(derangement)
    d_target = [m_matrix[i][i] - m_matrix[i][pi[i]] for i in range(n)]
    d_cond = [m_matrix[i][i] - m_matrix[pi[i]][i] for i in range(n)]
    t_res = exact_paired_permutation_pvalue(d_target)
    c_res = exact_paired_permutation_pvalue(d_cond)
    diag_mean = statistics.fmean(m_matrix[i][i] for i in range(n))
    off = [output_cos_matrix[i][j] for i in range(n) for j in range(n) if i != j]
    off_mean = statistics.fmean(off)
    collapse = off_mean > COLLAPSE_OFFDIAG_COS_THRESHOLD and abs(diag_mean) < (
        COLLAPSE_DIAG_NEAR_ZERO_TOL
    )
    err_mean = statistics.fmean(action_errors)
    tm_mean = statistics.fmean(train_mean_action_errors)
    if functional_recovery is None:
        func_ok = False
        func_note = "NOT_EVALUATED"
    else:
        func_ok = float(functional_recovery["kl_recovery"]) > 0.0
        func_note = "evaluated"
    checks = {
        "own_vs_deranged_target": (
            t_res["mean_diff"] > 0 and t_res["p_one_sided"] < alpha
        ),
        "own_vs_shuffled_condition": (
            c_res["mean_diff"] > 0 and c_res["p_one_sided"] < alpha
        ),
        "action_error_below_noop": err_mean < 1.0,
        "action_error_below_train_mean": err_mean < tm_mean,
        "functional_teacher_recovery_positive": func_ok,
        "no_constant_collapse": not collapse,
    }
    passed = all(checks.values())
    return {
        "action_error_mean": err_mean,
        "benchmark_scoring_unlocked": passed,
        "checks": checks,
        "collapse_flag": collapse,
        "diag_mean": diag_mean,
        "functional_recovery": dict(functional_recovery or {}),
        "functional_recovery_status": func_note,
        "metric": metric_label,
        "n_tasks": n,
        "output_output_offdiag_cos_mean": off_mean,
        "own_vs_deranged_target": t_res,
        "own_vs_shuffled_condition": c_res,
        "passed": passed,
        "train_mean_action_error_mean": tm_mean,
    }


def compute_functional_teacher_recovery(
    base_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    pred_logits: torch.Tensor,
) -> dict[str, float]:
    """Forward-KL and argmax-agreement recovery toward the true adapter."""
    lt = F.log_softmax(teacher_logits.double(), dim=-1)
    lb = F.log_softmax(base_logits.double(), dim=-1)
    lp = F.log_softmax(pred_logits.double(), dim=-1)
    pt = lt.exp()
    kl_b = float((pt * (lt - lb)).sum(-1).mean())
    kl_p = float((pt * (lt - lp)).sum(-1).mean())
    top = lt.argmax(-1)
    agree_b = float((lb.argmax(-1) == top).double().mean())
    agree_p = float((lp.argmax(-1) == top).double().mean())
    return {
        "accuracy_recovery": (
            (agree_p - agree_b) / (1.0 - agree_b) if agree_b < 1 else 0.0
        ),
        "agree_base": agree_b,
        "agree_pred": agree_p,
        "kl_base": kl_b,
        "kl_pred": kl_p,
        "kl_recovery": 1.0 - kl_p / kl_b if kl_b > 1e-12 else 0.0,
    }


@contextlib.contextmanager
def temporarily_merged_adapter(
    model: nn.Module, adapter: Adapter
) -> Iterator[nn.Module]:
    """Merge `W += s B A` in place and restore the exact original weights."""
    saved: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for path, d in adapter.items():
                lin = model.get_submodule(path)
                saved[path] = lin.weight.detach().clone()
                upd = d.dense(torch.float32).to(lin.weight.device)
                lin.weight.add_(upd.to(lin.weight.dtype))
        yield model
    finally:
        with torch.no_grad():
            for path, w in saved.items():
                model.get_submodule(path).weight.copy_(w)


@torch.no_grad()
def functional_recovery_on_dev_prompts(
    model: nn.Module,
    pred_adapter: Adapter,
    true_adapter: Adapter,
    dev_input_ids: torch.Tensor,
) -> dict[str, float]:
    """Teacher = parent + true adapter on disjoint dev prompts (all positions)."""

    def _logits() -> torch.Tensor:
        out = model(input_ids=dev_input_ids).logits
        return out.reshape(-1, out.shape[-1])

    base = _logits()
    with temporarily_merged_adapter(model, true_adapter):
        teacher = _logits()
    with temporarily_merged_adapter(model, pred_adapter):
        pred = _logits()
    return compute_functional_teacher_recovery(base, teacher, pred)


# ---------------------------------------------------------------------------
# Frozen train-only projection to the pinned 1024-D TaskEncoder input
# ---------------------------------------------------------------------------


class FrozenTrainOnlyProjection(nn.Module):
    """Deterministic orthonormal map to 1024-D stored as non-trainable buffers."""

    def __init__(
        self,
        mean: torch.Tensor,
        basis: torch.Tensor,
        *,
        method: str,
        fit_digest: str,
    ) -> None:
        super().__init__()
        if basis.dim() != 2 or tuple(mean.shape) != (basis.shape[0],):
            raise ValueError("Projection mean/basis shape mismatch.")
        self.register_buffer("mean", mean.detach().to(torch.float32).clone())
        self.register_buffer("basis", basis.detach().to(torch.float32).clone())
        self.method = method
        self.fit_digest = fit_digest

    @property
    def raw_dim(self) -> int:
        """Input (raw feature) width."""
        return int(self.basis.shape[0])

    @property
    def out_dim(self) -> int:
        """Output width (1024 for every Experiment 1 arm)."""
        return int(self.basis.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`(x - mean) @ basis`."""
        if x.shape[-1] != self.raw_dim:
            raise ValueError(f"Expected raw width {self.raw_dim}, got {x.shape[-1]}")
        return (x.to(self.basis.dtype) - self.mean) @ self.basis

    @classmethod
    def fit(
        cls,
        train_features: torch.Tensor,
        *,
        out_dim: int = PINNED_TASK_EMB_DIM,
        seed: int = 0,
        fit_ids: Sequence[str] = (),
    ) -> FrozenTrainOnlyProjection:
        """Fit on training-split features only.

        * raw width == out_dim: identity (native gte width, no centering);
        * raw width > out_dim: train PCA (sign-fixed) plus a seeded orthonormal
          completion when the training rank is below out_dim;
        * raw width < out_dim: seeded isometric embedding (orthonormal rows).
        """
        f64 = torch.float64
        x = train_features.detach().to(f64).cpu()
        if x.dim() != 2 or x.shape[0] < 2:
            raise ValueError("Need a 2-D training feature matrix with >= 2 rows.")
        n, d = int(x.shape[0]), int(x.shape[1])
        digest = canonical_json_sha256(
            {"d": d, "fit_ids": list(fit_ids), "n": n, "out_dim": out_dim, "seed": seed}
        )
        if d == out_dim:
            return cls(
                torch.zeros(d, dtype=f64),
                torch.eye(d, dtype=f64),
                method="identity_native_width",
                fit_digest=digest,
            )
        gen = torch.Generator().manual_seed(int(seed))
        mu = x.mean(dim=0)
        if d > out_dim:
            _u, s, vh = torch.linalg.svd(x - mu, full_matrices=False)
            tol = float(s.max()) * max(n, d) * torch.finfo(f64).eps
            k = min(int((s > tol).sum()), out_dim)
            pcs = vh[:k].T.contiguous()
            if k:
                idx = pcs.abs().argmax(dim=0)
                signs = torch.sign(pcs[idx, torch.arange(k)])
                signs[signs == 0] = 1.0
                pcs = pcs * signs
            if k < out_dim:
                g = torch.randn(d, out_dim - k, generator=gen, dtype=f64)
                for _ in range(2):
                    g = g - pcs @ (pcs.T @ g)
                q, _r = torch.linalg.qr(g)
                basis = torch.cat([pcs, q], dim=1)
            else:
                basis = pcs
            gram = basis.T @ basis
            method = "train_pca_plus_seeded_orthonormal_completion"
        else:
            g = torch.randn(out_dim, d, generator=gen, dtype=f64)
            q, _r = torch.linalg.qr(g)
            basis = q.T.contiguous()
            gram = basis @ basis.T
            method = "seeded_isometric_embedding"
        eye = torch.eye(gram.shape[0], dtype=f64)
        if float((gram - eye).abs().max()) > 1e-8:
            raise AssertionError("Projection basis is not orthonormal.")
        return cls(mu, basis, method=method, fit_digest=digest)


def count_trainable_params(module: nn.Module) -> int:
    """Number of parameters with `requires_grad=True`."""
    return sum(int(p.numel()) for p in module.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# T2L HyperModulator (factorized=True, pred_z_score=True pinned)
# ---------------------------------------------------------------------------


class T2LTaskEncoder(nn.Module):
    """Sakana `TaskEncoder`: `Linear(1024, E) -> LayerNorm(E)`."""

    def __init__(self, task_emb_size: int, encoded_task_emb_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(task_emb_size, encoded_task_emb_size)
        self.norm = nn.LayerNorm(encoded_task_emb_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode the 1024-D condition code."""
        return self.norm(self.linear(x))


class T2LHyperModulator(nn.Module):
    """T2L-style hypernetwork emitting z-scored LoRA factors in one pass.

    Contract parity with Sakana `hyper_modulator.py` / `recon_trainer.py`:
    `TaskEncoder` on a fixed 1024-D input, learned layer-depth, module-type and
    A/B-factor embeddings, an MLP mixer, per-(module, factor) linear heads,
    `factorized=True` (separate A and B heads) and `pred_z_score=True`
    (outputs live in train-only z-scored factor space). Both flags are pinned:
    the `factorized=False, pred_z_score=True` export path is refused outright.
    """

    def __init__(
        self,
        *,
        layer_indices: Sequence[int],
        module_shapes: Mapping[str, tuple[int, int]],
        rank: int,
        task_emb_size: int = PINNED_TASK_EMB_DIM,
        encoded_task_emb_size: int = 64,
        latent_size: int = 256,
        factorized: bool = True,
        pred_z_score: bool = True,
        module_path_template: str = "model.layers.{layer}.self_attn.{module}",
    ) -> None:
        super().__init__()
        if not factorized or not pred_z_score:
            raise ValueError(
                "Stage-1C pins factorized=True, pred_z_score=True on every arm."
            )
        if task_emb_size != PINNED_TASK_EMB_DIM:
            raise ValueError(f"task_emb_size must be {PINNED_TASK_EMB_DIM}.")
        self.factorized = True
        self.pred_z_score = True
        self.task_emb_size = int(task_emb_size)
        self.rank = int(rank)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.module_names = tuple(sorted(module_shapes))
        self.module_shapes = {
            m: (int(o), int(i)) for m, (o, i) in module_shapes.items()
        }
        self.module_path_template = module_path_template
        e = int(encoded_task_emb_size)
        self.task_encoder = T2LTaskEncoder(self.task_emb_size, e)
        self.depth_emb = nn.Embedding(len(self.layer_indices), e)
        self.module_emb = nn.Embedding(len(self.module_names), e)
        self.factor_emb = nn.Embedding(2, e)
        self.mixer = nn.Sequential(
            nn.Linear(3 * e, latent_size),
            nn.SiLU(),
            nn.Linear(latent_size, latent_size),
            nn.SiLU(),
        )
        self.heads = nn.ModuleDict()
        for m in self.module_names:
            d_out, d_in = self.module_shapes[m]
            self.heads[f"{m}__A"] = nn.Linear(latent_size, self.rank * d_in)
            self.heads[f"{m}__B"] = nn.Linear(latent_size, d_out * self.rank)
        self.register_buffer(
            "depth_ids", torch.arange(len(self.layer_indices)), persistent=False
        )

    def module_path(self, layer: int, module: str) -> str:
        """Model-relative module path for one (layer, module)."""
        return self.module_path_template.format(layer=layer, module=module)

    def output_paths(self) -> list[str]:
        """Every predicted module path."""
        return [
            self.module_path(layer, m)
            for m in self.module_names
            for layer in self.layer_indices
        ]

    def forward(
        self, task_codes: torch.Tensor
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Map `(n, 1024)` codes to z-scored `(A_n (n,r,d_in), B_n (n,d_out,r))`."""
        if task_codes.dim() != 2 or task_codes.shape[1] != self.task_emb_size:
            raise ValueError(f"Expected (n, {self.task_emb_size}) condition codes.")
        t = self.task_encoder(task_codes)
        n = int(t.shape[0])
        n_l = len(self.layer_indices)
        depth = self.depth_emb(self.depth_ids)
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for mi, m in enumerate(self.module_names):
            d_out, d_in = self.module_shapes[m]
            fac: dict[str, torch.Tensor] = {}
            for fi, name in enumerate(("A", "B")):
                tag = self.module_emb.weight[mi] + self.factor_emb.weight[fi]
                h = torch.cat(
                    [
                        t[:, None, :].expand(n, n_l, -1),
                        depth[None].expand(n, -1, -1),
                        tag[None, None].expand(n, n_l, -1),
                    ],
                    dim=-1,
                )
                flat = self.heads[f"{m}__{name}"](self.mixer(h))
                shape = (self.rank, d_in) if name == "A" else (d_out, self.rank)
                fac[name] = flat.reshape(n, n_l, *shape)
            for li, layer in enumerate(self.layer_indices):
                out[self.module_path(layer, m)] = (fac["A"][:, li], fac["B"][:, li])
        return out


def verify_hypermod_trainable_param_parity(
    hypermods: Mapping[str, nn.Module],
    projections: Mapping[str, nn.Module] | None = None,
) -> dict[str, Any]:
    """Bit-identical trainable counts and shapes; projections carry 0 params."""
    counts = {arm: count_trainable_params(h) for arm, h in hypermods.items()}
    shapes = {
        arm: tuple((n, tuple(p.shape)) for n, p in h.named_parameters())
        for arm, h in hypermods.items()
    }
    if len(set(counts.values())) != 1 or len(set(shapes.values())) != 1:
        raise ValueError(f"HyperModulator trainable parameter mismatch: {counts}")
    proj_counts = {
        arm: count_trainable_params(p) for arm, p in (projections or {}).items()
    }
    if any(v != 0 for v in proj_counts.values()):
        raise ValueError(f"Projection has trainable parameters: {proj_counts}")
    for arm, h in hypermods.items():
        if not (getattr(h, "factorized", False) and getattr(h, "pred_z_score", False)):
            raise ValueError(f"Arm {arm} is not factorized=True, pred_z_score=True.")
    return {
        "projection_trainable_params": proj_counts,
        "trainable_params": next(iter(counts.values())),
        "trainable_params_by_arm": counts,
    }


@dataclass(eq=False)
class ZScoreStats:
    """Per-layer, per-module factor mean/std from training-split adapters only."""

    mean_a: dict[str, torch.Tensor]
    std_a: dict[str, torch.Tensor]
    mean_b: dict[str, torch.Tensor]
    std_b: dict[str, torch.Tensor]
    scale: float
    n_train: int
    fit_digest: str


def compute_train_only_zscore_stats(
    train_adapters: Sequence[Adapter],
    *,
    fit_ids: Sequence[str],
    eps: float = 1e-6,
) -> ZScoreStats:
    """`mean_recon_target` / `std_recon_target` from training adapters only."""
    if len(train_adapters) < 2 or len(fit_ids) != len(train_adapters):
        raise ValueError("Need >= 2 training adapters with matching fit_ids.")
    keys = sorted(train_adapters[0])
    scales = {float(d.scale) for ad in train_adapters for d in ad.values()}
    if len(scales) != 1:
        raise ValueError("Training adapters must share one LoRA scale.")
    out: dict[str, dict[str, torch.Tensor]] = {
        "ma": {}, "sa": {}, "mb": {}, "sb": {}
    }
    for k in keys:
        a = torch.stack([ad[k].a.to(torch.float64) for ad in train_adapters])
        b = torch.stack([ad[k].b.to(torch.float64) for ad in train_adapters])
        out["ma"][k] = a.mean(dim=0)
        out["sa"][k] = a.std(dim=0, correction=0).clamp_min(eps)
        out["mb"][k] = b.mean(dim=0)
        out["sb"][k] = b.std(dim=0, correction=0).clamp_min(eps)
    return ZScoreStats(
        mean_a=out["ma"],
        std_a=out["sa"],
        mean_b=out["mb"],
        std_b=out["sb"],
        scale=scales.pop(),
        n_train=len(train_adapters),
        fit_digest=canonical_json_sha256(sorted(str(i) for i in fit_ids)),
    )


def normalize_adapter_targets(
    adapters: Sequence[Adapter], stats: ZScoreStats
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Stacked z-scored targets `(n, r, d_in)` and `(n, d_out, r)` in FP32."""
    out = {}
    for k in sorted(stats.mean_a):
        a = torch.stack([ad[k].a.to(torch.float64) for ad in adapters])
        b = torch.stack([ad[k].b.to(torch.float64) for ad in adapters])
        an = (a - stats.mean_a[k]) / stats.std_a[k]
        bn = (b - stats.mean_b[k]) / stats.std_b[k]
        out[k] = (an.to(torch.float32), bn.to(torch.float32))
    return out


def _denorm(
    k: str, an: torch.Tensor, bn: torch.Tensor, stats: ZScoreStats
) -> tuple[torch.Tensor, torch.Tensor]:
    a = an * stats.std_a[k].to(an) + stats.mean_a[k].to(an)
    b = bn * stats.std_b[k].to(bn) + stats.mean_b[k].to(bn)
    return a, b


@torch.no_grad()
def predict_adapters(
    hypermod: T2LHyperModulator, codes: torch.Tensor, stats: ZScoreStats
) -> list[dict[str, LowRankDelta]]:
    """De-normalized predicted adapters (FP64 factors, recipe scale)."""
    hypermod.eval()
    dev = next(hypermod.parameters()).device
    pred = hypermod(codes.to(dev, torch.float32))
    n = int(codes.shape[0])
    outs: list[dict[str, LowRankDelta]] = [{} for _ in range(n)]
    for k, (an, bn) in pred.items():
        a, b = _denorm(k, an.double(), bn.double(), stats)
        for i in range(n):
            outs[i][k] = LowRankDelta(b=b[i].cpu(), a=a[i].cpu(), scale=stats.scale)
    return outs


def stage1c_training_loss(
    loss_name: str,
    pred_norm: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    tgt_norm: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    stats: ZScoreStats,
    *,
    sigmas: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Primary z-scored factor L1 or the `1C_loss` effective `BA` losses.

    `effective_ba_mse_*` use the exact squared Frobenius norm
    `||(B_hat A_hat - B_T A_T) Sigma^1/2||_F^2` with `Sigma = I` or the
    firewalled `Sigma_fit`; a pure `BA` product loss is invariant to factor
    sign/gauge anchoring, so no anchoring effect is claimed for it.
    """
    keys = sorted(pred_norm)
    if set(keys) != set(tgt_norm):
        raise ValueError("Prediction/target module sets differ.")
    terms = []
    if loss_name == LOSS_RAW_ZSCORE_FACTOR_L1:
        for k in keys:
            pa, pb = pred_norm[k]
            ta, tb = tgt_norm[k]
            terms.append((F.l1_loss(pa, ta) + F.l1_loss(pb, tb)) / 2.0)
        return torch.stack(terms).mean()
    if loss_name not in (LOSS_EFFECTIVE_BA_MSE_IDENTITY, LOSS_EFFECTIVE_BA_MSE_FIT_COV):
        raise ValueError(f"Unknown loss {loss_name!r}")
    if loss_name == LOSS_EFFECTIVE_BA_MSE_FIT_COV and sigmas is None:
        raise ValueError("effective_ba_mse_fit_cov needs firewalled Sigma_fit.")
    s = float(stats.scale)
    for k in keys:
        pa, pb = _denorm(k, *pred_norm[k], stats)
        ta, tb = _denorm(k, *tgt_norm[k], stats)
        sig = None
        if loss_name == LOSS_EFFECTIVE_BA_MSE_FIT_COV:
            sig = _sigma_for(sigmas, k)
            assert sig is not None
            sig = sig.to(pa)
        xx = _factor_inner(s * pb, pa, s * pb, pa, sig)
        xy = _factor_inner(s * pb, pa, s * tb, ta, sig)
        yy = _factor_inner(s * tb, ta, s * tb, ta, sig)
        terms.append((xx - 2.0 * xy + yy).mean())
    return torch.stack(terms).mean()


@dataclass(frozen=True)
class HyperTrainConfig:
    """Locked HyperModulator training config (identical across arms)."""

    steps: int = 2000
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 32
    seed: int = 20261212
    loss_name: str = LOSS_RAW_ZSCORE_FACTOR_L1
    grad_clip: float = 1.0


def train_t2l_hypermodulator(
    hypermod: T2LHyperModulator,
    train_codes: torch.Tensor,
    train_adapters: Sequence[Adapter],
    stats: ZScoreStats,
    config: HyperTrainConfig,
    *,
    sigmas: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Train under `EvalSplitAccessGuard`; no downstream eval ever runs here."""
    if train_codes.shape[0] != len(train_adapters):
        raise ValueError("codes/adapters length mismatch.")
    with stage1c_fit_guard():
        dev = next(hypermod.parameters()).device
        gen = torch.Generator().manual_seed(int(config.seed))
        torch.manual_seed(int(config.seed))
        tgt = {
            k: (a.to(dev), b.to(dev))
            for k, (a, b) in normalize_adapter_targets(train_adapters, stats).items()
        }
        codes = train_codes.to(dev, torch.float32)
        opt = torch.optim.AdamW(
            hypermod.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        n = int(codes.shape[0])
        bs = min(int(config.batch_size), n)
        trace: list[float] = []
        every = max(1, config.steps // 20)
        hypermod.train()
        for step in range(int(config.steps)):
            idx = torch.randperm(n, generator=gen)[:bs].to(dev)
            pred = hypermod(codes[idx])
            batch_tgt = {k: (a[idx], b[idx]) for k, (a, b) in tgt.items()}
            loss = stage1c_training_loss(
                config.loss_name, pred, batch_tgt, stats, sigmas=sigmas
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hypermod.parameters(), config.grad_clip)
            opt.step()
            if step % every == 0 or step == config.steps - 1:
                trace.append(float(loss.detach()))
        hypermod.eval()
    return {
        "final_loss": trace[-1],
        "loss_name": config.loss_name,
        "loss_trace": trace,
        "n_train": n,
        "steps": int(config.steps),
        "trainable_params": count_trainable_params(hypermod),
    }


# ---------------------------------------------------------------------------
# PEFT adapter export / reload
# ---------------------------------------------------------------------------

_PEFT_KEY_RE = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")


def export_peft_adapter_dir(
    adapter: Adapter,
    out_dir: Path,
    *,
    recipe: LoraRecipe,
    base_model_name_or_path: str | None = None,
) -> dict[str, Any]:
    """Write `adapter_config.json` + `adapter_model.safetensors` (PEFT LoRA)."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    mods: set[str] = set()
    for path in sorted(adapter):
        d = adapter[path]
        if d.rank != recipe.rank:
            raise ValueError(f"{path}: rank {d.rank} != recipe rank {recipe.rank}")
        if not math.isclose(float(d.scale), recipe.scale, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{path}: scale {d.scale} != alpha/r {recipe.scale}")
        mods.add(path.rsplit(".", 1)[-1])
        pre = f"base_model.model.{path}"
        tensors[f"{pre}.lora_A.weight"] = d.a.detach().to(torch.float32).contiguous()
        tensors[f"{pre}.lora_B.weight"] = d.b.detach().to(torch.float32).contiguous()
    if not mods <= set(recipe.target_modules):
        raise ValueError(f"Modules {sorted(mods)} outside recipe target_modules.")
    config = {
        "base_model_name_or_path": base_model_name_or_path or recipe.parent_repo_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": recipe.alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": recipe.rank,
        "target_modules": sorted(mods),
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }
    cfg_txt = json.dumps(config, indent=2, sort_keys=True) + "\n"
    (out_dir / "adapter_config.json").write_text(cfg_txt, encoding="utf-8")
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    st_sha = hashlib.sha256(
        (out_dir / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    return {
        "adapter_config_sha256": sha256_text(cfg_txt),
        "adapter_model_sha256": st_sha,
        "n_tensors": len(tensors),
        "target_modules": sorted(mods),
    }


def load_peft_adapter_dir(path: Path) -> tuple[dict[str, LowRankDelta], dict[str, Any]]:
    """Reload an exported PEFT LoRA directory into exact factored deltas."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA" or cfg.get("use_rslora"):
        raise ValueError("Only plain PEFT LoRA adapters are supported.")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    raw = load_file(str(path / "adapter_model.safetensors"))
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for key, t in raw.items():
        m = _PEFT_KEY_RE.match(key)
        if not m:
            raise ValueError(f"Unexpected adapter key {key!r}")
        parts.setdefault(m.group(1), {})[m.group(2)] = t
    out = {}
    for mod_path, fac in sorted(parts.items()):
        if set(fac) != {"A", "B"}:
            raise ValueError(f"{mod_path}: missing LoRA factor")
        out[mod_path] = LowRankDelta(b=fac["B"], a=fac["A"], scale=scale)
    return out, cfg


def merge_adapter_into_model_weights_(
    model: nn.Module, adapter: Adapter
) -> dict[str, Any]:
    """Permanently merge `W += s B A` (FP32 accumulate, cast to weight dtype)."""
    with torch.no_grad():
        for path, d in sorted(adapter.items()):
            lin = model.get_submodule(path)
            w32 = lin.weight.detach().to(torch.float32)
            w32 = w32 + d.dense(torch.float32).to(w32.device)
            lin.weight.copy_(w32.to(lin.weight.dtype))
    return {"n_modules_merged": len(adapter)}


# ---------------------------------------------------------------------------
# Tiny synthetic causal transformer (unit tests and CPU preflight)
# ---------------------------------------------------------------------------


@dataclass
class TinyLMOutput:
    """HF-like output: `.logits` and optional `.hidden_states`."""

    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None


class _TinyAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.n_heads

        def _split(y: torch.Tensor) -> torch.Tensor:
            return y.view(b, t, h, d // h).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            _split(self.q_proj(x)),
            _split(self.k_proj(x)),
            _split(self.v_proj(x)),
            is_causal=True,
        )
        return self.o_proj(y.transpose(1, 2).reshape(b, t, d))


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.self_attn = _TinyAttention(d_model, n_heads)
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class TinyCausalTransformer(nn.Module):
    """Deterministic tiny causal LM with Qwen-style `q/k/v_proj` paths."""

    def __init__(
        self,
        *,
        vocab_size: int = 61,
        d_model: int = 16,
        n_heads: int = 2,
        n_layers: int = 2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.layers = nn.ModuleList(
                [_TinyBlock(d_model, n_heads) for _ in range(n_layers)]
            )
            self.norm = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.n_layers = n_layers
        self.d_model = d_model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> TinyLMOutput:
        """Causal forward; right padding never affects earlier positions."""
        del attention_mask
        h = self.embed_tokens(input_ids)
        hs = [h]
        for blk in self.layers:
            h = blk(h)
            hs.append(h)
        logits = self.lm_head(self.norm(h))
        states = tuple(hs) if output_hidden_states else None
        return TinyLMOutput(logits=logits, hidden_states=states)


def tiny_model_lora_paths(
    model: TinyCausalTransformer, modules: Sequence[str]
) -> list[str]:
    """`layers.{i}.self_attn.{module}` paths of the tiny model."""
    return [
        f"layers.{i}.self_attn.{m}"
        for m in sorted(modules)
        for i in range(model.n_layers)
    ]


# ---------------------------------------------------------------------------
# Conditioning media: A (gte), C (passive parent), B (active probe contrast)
# ---------------------------------------------------------------------------

DEFAULT_PROBE_SUFFIXES: tuple[str, ...] = (
    "\nInput: The quick brown fox jumps over the lazy dog.\nOutput:",
    "\nInput: 17 + 25 = ?\nOutput:",
    "\nInput: def add(a, b):\nOutput:",
    "\nInput: Is this statement true? Water boils at 100 C at sea level.\nOutput:",
    "\nInput: Summarize: The meeting moved from Monday to Tuesday.\nOutput:",
    "\nInput: Translate to French: Good morning.\nOutput:",
    "\nInput: List three primary colors.\nOutput:",
    "\nInput: Answer yes or no: Is 7 a prime number?\nOutput:",
)
NEUTRAL_BASELINE_TEXT = (
    "Read the following input carefully and produce an appropriate output. "
)
PROBE_POSITIONS_PER_SUFFIX = 4


def build_length_matched_neutral_ids(
    desc_ids: Sequence[int], neutral_ids: Sequence[int]
) -> list[int]:
    """Neutral baseline `s_0` with exactly the description's token length."""
    if not neutral_ids or not desc_ids:
        raise ValueError("Empty description or neutral ids.")
    reps = len(desc_ids) // len(neutral_ids) + 1
    return (list(neutral_ids) * reps)[: len(desc_ids)]


@torch.no_grad()
def extract_active_probe_contrast_features(
    model: nn.Module,
    desc_ids: Sequence[int],
    baseline_ids: Sequence[int],
    probe_ids_list: Sequence[Sequence[int]],
    *,
    tap_layers: Sequence[int],
    positions_per_probe: int = PROBE_POSITIONS_PER_SUFFIX,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Arm B: `h(s + q_m) - h(s_0 + q_m)` plus log-prob/entropy shifts.

    Returns the flattened `(M, K, n_tap * H + 2)` tensor, preserving the
    `(probe, probe_position)` structure before the frozen projection.
    """
    if len(desc_ids) != len(baseline_ids):
        raise ValueError("Baseline must be length-matched to the description.")
    k = int(positions_per_probe)
    feats = []
    seq_lens: list[int] = []
    hidden = 0
    for probe in probe_ids_list:
        if len(probe) < k:
            raise ValueError("Probe suffix shorter than positions_per_probe.")
        s = [*desc_ids, *probe]
        s0 = [*baseline_ids, *probe]
        ids = torch.tensor([s, s0], dtype=torch.long, device=device)
        out = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            output_hidden_states=True,
        )
        seq_lens += [len(s), len(s0)]
        hs = out.hidden_states
        hidden = int(hs[0].shape[-1])
        dh = torch.stack(
            [hs[layer][0, -k:, :] - hs[layer][1, -k:, :] for layer in tap_layers],
            dim=1,
        ).float()
        logp = F.log_softmax(out.logits.float(), dim=-1)
        n_tok = int(ids.shape[1])
        tgt = ids[:, n_tok - k :]
        lp_tok = logp[:, n_tok - k - 1 : n_tok - 1, :].gather(-1, tgt.unsqueeze(-1))
        lp_tok = lp_tok.squeeze(-1)
        tail = logp[:, n_tok - k :, :]
        ent = -(tail.exp() * tail).sum(-1)
        per_pos = torch.cat(
            [
                dh.reshape(k, -1),
                (lp_tok[0] - lp_tok[1])[:, None],
                (ent[0] - ent[1])[:, None],
            ],
            dim=1,
        )
        feats.append(per_pos)
    raw = torch.stack(feats, dim=0)
    acct = {
        "forward_passes": len(probe_ids_list),
        "hidden_width": hidden,
        "sequence_lengths": seq_lens,
        "structure": [int(x) for x in raw.shape],
        "tap_layers": [int(x) for x in tap_layers],
        "total_tokens": sum(seq_lens),
    }
    return raw.reshape(-1).cpu(), acct


@torch.no_grad()
def extract_passive_parent_features_flop_matched(
    model: nn.Module,
    desc_ids: Sequence[int],
    probe_ids_list: Sequence[Sequence[int]],
    *,
    tap_layers: Sequence[int],
    pad_token_id: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Arm C: mean-pooled description hidden states at B's tapped layers.

    Executes the identical `2M` forward schedule of arm B (same sequence
    lengths, batch shapes and tapped layers) with masked filler in place of the
    probe suffix, so C and B spend matched parent FLOPs.
    """
    n_desc = len(desc_ids)
    pooled = []
    seq_lens: list[int] = []
    hidden = 0
    for probe in probe_ids_list:
        s = [*desc_ids, *([int(pad_token_id)] * len(probe))]
        ids = torch.tensor([s, s], dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        mask[:, :n_desc] = 1
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        seq_lens += [len(s), len(s)]
        hs = out.hidden_states
        hidden = int(hs[0].shape[-1])
        pooled.append(
            torch.cat(
                [
                    hs[layer][:, :n_desc, :].float().mean(dim=(0, 1))
                    for layer in tap_layers
                ]
            )
        )
    raw = torch.stack(pooled).mean(dim=0)
    acct = {
        "forward_passes": len(probe_ids_list),
        "hidden_width": hidden,
        "sequence_lengths": seq_lens,
        "tap_layers": [int(x) for x in tap_layers],
        "total_tokens": sum(seq_lens),
    }
    return raw.cpu(), acct


def verify_matched_parent_flop_schedule(
    acct_b: Mapping[str, Any], acct_c: Mapping[str, Any]
) -> dict[str, Any]:
    """C and B must share passes, sequence lengths, tapped layers, width."""
    keys = ("forward_passes", "hidden_width", "sequence_lengths", "tap_layers")
    diff = [k for k in keys if acct_b[k] != acct_c[k]]
    if diff:
        raise ValueError(f"C/B parent compute schedule mismatch on {diff}")
    return {"matched": True, "total_tokens": int(acct_b["total_tokens"])}


@torch.no_grad()
def encode_gte_text(
    texts: Sequence[str],
    model: nn.Module,
    tokenizer: Any,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
    max_length: int = 8192,
) -> torch.Tensor:
    """Arm A: gte-large-en-v1.5 CLS embedding, L2-normalized (1024-D)."""
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            list(texts[i : i + batch_size]),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        h = model(**enc).last_hidden_state[:, 0]
        outs.append(F.normalize(h.float(), dim=-1).cpu())
    emb = torch.cat(outs, dim=0)
    if emb.shape[1] != GTE_TEXT_EMB_DIM:
        raise ValueError(f"gte width {emb.shape[1]} != {GTE_TEXT_EMB_DIM}")
    return emb


# ---------------------------------------------------------------------------
# Stratum 1B: adapter-in-hand reconstruction/compression bottleneck
# ---------------------------------------------------------------------------

_DTYPE_BITS: dict[torch.dtype, int] = {
    torch.float64: 64,
    torch.float32: 32,
    torch.bfloat16: 16,
    torch.float16: 16,
}


@dataclass(frozen=True)
class ProbePanel:
    """Common label-free probe panel shared by every 1B encoder."""

    prompt_ids: tuple[tuple[int, ...], ...]
    readout_token_ids: tuple[int, ...]
    tap_layers: tuple[int, ...]

    def sha256(self) -> str:
        """Digest binding the panel across encoders."""
        return canonical_json_sha256(
            {
                "prompt_ids": [list(p) for p in self.prompt_ids],
                "readout": list(self.readout_token_ids),
                "tap_layers": list(self.tap_layers),
            }
        )


@dataclass(frozen=True, eq=False)
class BottleneckCode:
    """The only object a 1B decoder may receive."""

    values: torch.Tensor
    encoder_id: str
    code_dim: int
    dtype_name: str
    bits: int
    requires_internal_activations: bool
    panel_sha256: str


FeatureFn = Callable[[nn.Module | None, Adapter, ProbePanel], torch.Tensor]


class AdapterCodeBottleneck:
    """Fixed code width / dtype / bit budget; raw adapter tensors never pass."""

    def __init__(
        self,
        encoder_id: str,
        feature_fn: FeatureFn,
        *,
        code_dim: int,
        requires_internal_activations: bool,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if dtype not in _DTYPE_BITS:
            raise ValueError(f"Unsupported code dtype {dtype}")
        self.encoder_id = encoder_id
        self.feature_fn = feature_fn
        self.code_dim = int(code_dim)
        self.dtype = dtype
        self.requires_internal_activations = bool(requires_internal_activations)
        self.projection: FrozenTrainOnlyProjection | None = None

    @property
    def side_information_bits(self) -> int:
        """`code_dim * bits(dtype)`."""
        return self.code_dim * _DTYPE_BITS[self.dtype]

    def fit_projection(
        self,
        origin: nn.Module | None,
        train_adapters: Sequence[Adapter],
        panel: ProbePanel,
        *,
        fit_ids: Sequence[str],
        seed: int = 0,
    ) -> None:
        """Train-only frozen projection of raw features to `code_dim`."""
        with stage1c_fit_guard():
            feats = torch.stack(
                [self.feature_fn(origin, ad, panel).reshape(-1).double()
                 for ad in train_adapters]
            )
            self.projection = FrozenTrainOnlyProjection.fit(
                feats, out_dim=self.code_dim, seed=seed, fit_ids=fit_ids
            )

    def encode(
        self, origin: nn.Module | None, adapter: Adapter, panel: ProbePanel
    ) -> BottleneckCode:
        """Encode one adapter-in-hand into a detached, budget-checked code."""
        raw = self.feature_fn(origin, adapter, panel)
        if not isinstance(raw, torch.Tensor):
            raise TypeError("Feature function must return a tensor.")
        flat = raw.reshape(1, -1)
        code = self.projection(flat) if self.projection is not None else flat
        code = code.reshape(-1)
        if code.numel() != self.code_dim:
            raise ValueError(f"Code width {code.numel()} != budget {self.code_dim}")
        adapter_bits = sum(32 * (d.a.numel() + d.b.numel()) for d in adapter.values())
        if self.side_information_bits >= adapter_bits:
            raise ValueError("Bottleneck budget must be below the raw adapter size.")
        ptrs = {t.data_ptr() for d in adapter.values() for t in (d.a, d.b)}
        vals = code.detach().to("cpu", self.dtype).clone().contiguous()
        if vals.data_ptr() in ptrs or not bool(torch.isfinite(vals.float()).all()):
            raise ValueError("Invalid bottleneck code (aliasing or non-finite).")
        return BottleneckCode(
            values=vals,
            encoder_id=self.encoder_id,
            code_dim=self.code_dim,
            dtype_name=str(self.dtype),
            bits=_DTYPE_BITS[self.dtype],
            requires_internal_activations=self.requires_internal_activations,
            panel_sha256=panel.sha256(),
        )


def require_bottleneck_code(obj: Any) -> torch.Tensor:
    """Decoder entry point: only a `BottleneckCode` is accepted."""
    if not isinstance(obj, BottleneckCode):
        raise TypeError(
            "AdapterCodeBottleneck: decoders accept BottleneckCode only; raw "
            "adapter tensors are forbidden."
        )
    return obj.values.clone()


def verify_matched_bottleneck_budgets(
    bottlenecks: Sequence[AdapterCodeBottleneck],
) -> dict[str, Any]:
    """Identical code width, dtype and side-information bits across encoders."""
    sig = {(b.code_dim, str(b.dtype), b.side_information_bits) for b in bottlenecks}
    if len(sig) != 1:
        raise ValueError(f"Bottleneck budgets differ: {sorted(sig)}")
    code_dim, dtype_name, bits = next(iter(sig))
    return {
        "code_dim": code_dim,
        "dtype": dtype_name,
        "encoders": [b.encoder_id for b in bottlenecks],
        "side_information_bits": bits,
    }


def _panel_forward(
    model: nn.Module, panel: ProbePanel, *, hidden: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    dev = next(model.parameters()).device
    lps = []
    hs = []
    for p in panel.prompt_ids:
        ids = torch.tensor([list(p)], dtype=torch.long, device=dev)
        out = model(input_ids=ids, output_hidden_states=hidden)
        lp = F.log_softmax(out.logits[0, -1].double(), dim=-1)
        lps.append(lp[list(panel.readout_token_ids)])
        if hidden:
            hs.append(
                torch.cat(
                    [out.hidden_states[t][0, -1].double() for t in panel.tap_layers]
                )
            )
    return torch.stack(lps), (torch.stack(hs) if hidden else None)


@torch.no_grad()
def blackbox_logprob_shift_features(
    origin: nn.Module | None, adapter: Adapter, panel: ProbePanel
) -> torch.Tensor:
    """Output-only log-prob shift on readout tokens (no internal activations)."""
    if origin is None:
        raise ValueError("Black-box encoder needs the origin model.")
    base, _ = _panel_forward(origin, panel, hidden=False)
    with temporarily_merged_adapter(origin, adapter):
        adapted, _ = _panel_forward(origin, panel, hidden=False)
    return (adapted - base).reshape(-1)


@torch.no_grad()
def internal_hidden_logit_shift_features(
    origin: nn.Module | None, adapter: Adapter, panel: ProbePanel
) -> torch.Tensor:
    """Hidden-state shift at tapped layers plus readout logit shift."""
    if origin is None:
        raise ValueError("Internal encoder needs the origin model.")
    lb, hb = _panel_forward(origin, panel, hidden=True)
    with temporarily_merged_adapter(origin, adapter):
        la, ha = _panel_forward(origin, panel, hidden=True)
    assert hb is not None and ha is not None
    return torch.cat([(ha - hb).reshape(-1), (la - lb).reshape(-1)])


def lowrank_singular_values(delta: LowRankDelta) -> torch.Tensor:
    """Exact singular values of `s B A` via QR cores (r x r SVD)."""
    qb_rb = torch.linalg.qr(delta.b.to(torch.float64))
    qa_ra = torch.linalg.qr(delta.a.to(torch.float64).T)
    core = float(delta.scale) * (qb_rb[1] @ qa_ra[1].T)
    return torch.linalg.svdvals(core)


def whitebox_factor_probe_features(
    origin: nn.Module | None, adapter: Adapter, panel: ProbePanel
) -> torch.Tensor:
    """ProbeX/DSProbe-style white-box summary (re-implemented statistics).

    Per module: exact singular values of `sBA`, and moments of B row norms and
    A column norms. Not the original ProbeX/DSProbe packages.
    """
    del origin, panel
    feats = []
    for k in sorted(adapter):
        d = adapter[k]
        sv = lowrank_singular_values(d)
        rows = (float(d.scale) * d.b.to(torch.float64)).norm(dim=1)
        cols = d.a.to(torch.float64).norm(dim=0)
        mom = torch.stack(
            [rows.mean(), rows.std(correction=0), rows.max(),
             cols.mean(), cols.std(correction=0), cols.max()]
        )
        feats.append(torch.cat([sv, mom]))
    return torch.cat(feats)


def make_effective_delta_w_sketch_fn(
    *, sketch_out: int = 8, sketch_in: int = 8, seed: int = 0
) -> FeatureFn:
    """Gauge-invariant random sketch `Psi (s B A) Omega` of the effective dW."""

    def _fn(
        origin: nn.Module | None, adapter: Adapter, panel: ProbePanel
    ) -> torch.Tensor:
        del origin, panel
        feats = []
        for k in sorted(adapter):
            d = adapter[k]
            d_out, d_in = d.shape
            s = (int(sha256_text(k)[:8], 16) ^ int(seed)) & 0x7FFFFFFF
            gen = torch.Generator().manual_seed(s)
            psi = torch.randn(sketch_out, d_out, generator=gen, dtype=torch.float64)
            omg = torch.randn(d_in, sketch_in, generator=gen, dtype=torch.float64)
            psi = psi / math.sqrt(sketch_out)
            omg = omg / math.sqrt(sketch_in)
            b = float(d.scale) * d.b.to(torch.float64)
            feats.append(((psi @ b) @ (d.a.to(torch.float64) @ omg)).reshape(-1))
        return torch.cat(feats)

    return _fn


# ---------------------------------------------------------------------------
# Experiment 2: exact rank-r protected operator and streaming covariances
# ---------------------------------------------------------------------------


def protected_lowrank_operator(
    delta: LowRankDelta,
    sigma_d: torch.Tensor,
    sigma_prot: torch.Tensor,
    *,
    tau: float,
    ridge_lambda: float,
) -> LowRankDelta:
    """`E_prot = (sB) X^T` with `(Sigma_d + tau Sigma_prot + lambda I) X = Sigma_d A^T`.

    Minimizes `||(E'-E) Sigma_d^1/2||^2 + tau ||E' Sigma_prot^1/2||^2 +
    lambda ||E'||^2`; the solution keeps the column factor `sB`, so its rank is
    exactly `<= r` with no SVD truncation. FP64 Cholesky.
    """
    if ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be > 0.")
    if tau < 0:
        raise ValueError("tau must be >= 0.")
    f64 = torch.float64
    dev = delta.a.device
    d_in = int(delta.a.shape[1])
    sd = sigma_d.to(dev, f64)
    sp = sigma_prot.to(dev, f64)
    eye = torch.eye(d_in, dtype=f64, device=dev)
    h = sd + float(tau) * sp + float(ridge_lambda) * eye
    h = 0.5 * (h + h.T)
    chol = torch.linalg.cholesky(h)
    x = torch.cholesky_solve(sd @ delta.a.to(dev, f64).T, chol)
    return LowRankDelta(
        b=float(delta.scale) * delta.b.to(dev, f64), a=x.T.contiguous(), scale=1.0
    )


def lowrank_fro_norm(delta: LowRankDelta) -> float:
    """Exact Frobenius norm from factors."""
    return math.sqrt(max(lowrank_inner(delta, delta), 0.0))


def norm_matched_shrinkage_control(
    raw: LowRankDelta, reference: LowRankDelta
) -> LowRankDelta:
    """`gamma * s B A` with `||gamma s B A||_F = ||reference||_F` (isotropic)."""
    rn = lowrank_fro_norm(raw)
    if rn <= 0:
        raise ValueError("Raw update has zero norm.")
    gamma = lowrank_fro_norm(reference) / rn
    return LowRankDelta(
        b=gamma * float(raw.scale) * raw.b.to(torch.float64),
        a=raw.a.to(torch.float64),
        scale=1.0,
    )


def stream_protected_operator_dictionary(
    paths: Sequence[str],
    load_layer: Callable[[str], tuple[LowRankDelta, torch.Tensor, torch.Tensor]],
    *,
    taus: Sequence[float],
    ridge_lambda: float,
) -> Iterator[dict[str, Any]]:
    """Yield raw, protected(tau) and norm-matched endpoints one layer at a time."""
    for path in paths:
        raw, sigma_d, sigma_prot = load_layer(path)
        prot = {
            float(t): protected_lowrank_operator(
                raw, sigma_d, sigma_prot, tau=float(t), ridge_lambda=ridge_lambda
            )
            for t in taus
        }
        yield {
            "norm_matched": {
                t: norm_matched_shrinkage_control(raw, p) for t, p in prot.items()
            },
            "path": path,
            "protected": prot,
            "raw": LowRankDelta(
                b=float(raw.scale) * raw.b.to(torch.float64),
                a=raw.a.to(torch.float64),
                scale=1.0,
            ),
        }
        del sigma_d, sigma_prot


class StreamingInputSecondMoment:
    """FP64 `E[x x^T]` of module inputs streamed via forward pre-hooks."""

    def __init__(self, model: nn.Module, module_paths: Sequence[str]) -> None:
        self.model = model
        self.hook_paths: dict[str, str] = {}
        for p in module_paths:
            self.hook_paths.setdefault(input_cov_key(p), p)
        self.sums: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self.token_mask: torch.Tensor | None = None
        self._handles: list[Any] = []

    def _make_hook(self, key: str) -> Callable[..., None]:
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()
            x = x.reshape(-1, x.shape[-1]).to(torch.float64)
            if self.token_mask is not None:
                x = x[self.token_mask.reshape(-1).to(x.device).bool()]
            xtx = x.T @ x
            prev = self.sums.get(key)
            self.sums[key] = xtx if prev is None else prev + xtx
            self.counts[key] = self.counts.get(key, 0) + int(x.shape[0])

        return _hook

    def __enter__(self) -> StreamingInputSecondMoment:
        for key, path in self.hook_paths.items():
            mod = self.model.get_submodule(path)
            self._handles.append(mod.register_forward_pre_hook(self._make_hook(key)))
        return self

    def __exit__(self, *exc: object) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def sigmas(self) -> dict[str, torch.Tensor]:
        """Second-moment matrices keyed by `input_cov_key`."""
        if not self.counts:
            raise ValueError("No tokens streamed.")
        return {k: self.sums[k] / float(self.counts[k]) for k in sorted(self.sums)}


# ---------------------------------------------------------------------------
# Static merges: Task Arithmetic, TIES, DARE-TIES and KnOTS joint-SVD
# ---------------------------------------------------------------------------


def _trim_top_density(x: torch.Tensor, density: float) -> torch.Tensor:
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1].")
    flat = x.reshape(-1).abs()
    keep = max(1, math.ceil(density * flat.numel()))
    if keep >= flat.numel():
        return x.clone()
    thr = torch.topk(flat, keep, largest=True, sorted=True).values[-1]
    return torch.where(x.abs() >= thr, x, torch.zeros_like(x))


def ties_merge_tensors(
    tensors: Sequence[torch.Tensor], *, density: float, lam: float = 1.0
) -> torch.Tensor:
    """TIES: trim, elect sign by summed mass, disjoint mean, scale by lambda."""
    trimmed = torch.stack([_trim_top_density(t.to(torch.float64), density)
                           for t in tensors])
    elected = torch.sign(trimmed.sum(dim=0))
    agree = (torch.sign(trimmed) == elected) & (trimmed != 0)
    num = (trimmed * agree).sum(dim=0)
    cnt = agree.sum(dim=0).clamp_min(1)
    return float(lam) * num / cnt


def dare_ties_merge_tensors(
    tensors: Sequence[torch.Tensor],
    *,
    drop_p: float,
    density: float,
    lam: float = 1.0,
    seed: int = 0,
) -> torch.Tensor:
    """DARE (drop p, rescale 1/(1-p)) followed by TIES election."""
    if not 0 <= drop_p < 1:
        raise ValueError("drop_p must be in [0, 1).")
    gen = torch.Generator().manual_seed(int(seed))
    dropped = []
    for t in tensors:
        t64 = t.to(torch.float64).cpu()
        keep = (torch.rand(t64.shape, generator=gen, dtype=torch.float64) >= drop_p)
        dropped.append(t64 * keep / (1.0 - drop_p))
    return ties_merge_tensors(dropped, density=density, lam=lam)


def task_arithmetic_merge_tensors(
    tensors: Sequence[torch.Tensor], *, lam: float
) -> torch.Tensor:
    """`lambda * sum_t dW_t`."""
    return float(lam) * torch.stack([t.to(torch.float64) for t in tensors]).sum(dim=0)


def knots_align_and_merge(
    deltas: Sequence[LowRankDelta],
    *,
    merge: str = "ties",
    lam: float = 1.0,
    density: float = 1.0,
    drop_p: float = 0.0,
    seed: int = 0,
) -> LowRankDelta:
    """KnOTS (Stoica et al., ICLR 2025) joint-SVD alignment, then merge.

    `[s_1 B_1 A_1 | ... | s_T B_T A_T] = U S [V_1 | ... | V_T]` is computed
    exactly from QR cores (no rank-16 pre-truncation), the aligned `V_t` are
    merged (TA / TIES / DARE-TIES) and `U S V_merged` is returned with rank
    `<= sum_t r_t`.
    """
    if not deltas:
        raise ValueError("No deltas.")
    shapes = {d.shape for d in deltas}
    if len(shapes) != 1:
        raise ValueError("KnOTS needs same-shape updates.")
    f64 = torch.float64
    b_cat = torch.cat([float(d.scale) * d.b.to(f64) for d in deltas], dim=1)
    qb, rb = torch.linalg.qr(b_cat)
    qas = []
    ras = []
    for d in deltas:
        qa, ra = torch.linalg.qr(d.a.to(f64).T)
        qas.append(qa)
        ras.append(ra)
    core = rb @ torch.block_diag(*ras).T
    uk, sk, vkh = torch.linalg.svd(core, full_matrices=False)
    aligned = []
    col = 0
    for qa in qas:
        r_t = int(qa.shape[1])
        aligned.append(vkh[:, col : col + r_t] @ qa.T)
        col += r_t
    if merge == "ta":
        v = task_arithmetic_merge_tensors(aligned, lam=lam)
    elif merge == "ties":
        v = ties_merge_tensors(aligned, density=density, lam=lam)
    elif merge == "dare_ties":
        v = dare_ties_merge_tensors(
            aligned, drop_p=drop_p, density=density, lam=lam, seed=seed
        )
    else:
        raise ValueError(f"Unknown KnOTS merge {merge!r}")
    return LowRankDelta(b=(qb @ uk) * sk[None, :], a=v.contiguous(), scale=1.0)


# ---------------------------------------------------------------------------
# Static standalone BF16 export (0 PEFT hooks, 0 routing)
# ---------------------------------------------------------------------------


def assert_zero_peft_hooks(model: nn.Module) -> dict[str, Any]:
    """No LoRA modules/params, no `peft_config`, no forward hooks anywhere."""
    lora_params = [n for n, _ in model.named_parameters() if "lora_" in n.lower()]
    lora_mods = [
        n for n, m in model.named_modules() if "lora" in type(m).__name__.lower()
    ]
    hooked = [
        n
        for n, m in model.named_modules()
        if m._forward_hooks or m._forward_pre_hooks
    ]
    if lora_params or lora_mods or hooked or hasattr(model, "peft_config"):
        raise ValueError(
            f"PEFT residue: params={lora_params[:3]} mods={lora_mods[:3]} "
            f"hooks={hooked[:3]}"
        )
    return {"forward_hooks": 0, "lora_modules": 0, "lora_params": 0, "peft_config": 0}


def export_static_bf16_checkpoint(
    model: nn.Module, adapter: Adapter, out_dir: Path
) -> dict[str, Any]:
    """Merge in FP32, cast once to BF16 and write ONE `model.safetensors`."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.float32)
    merge_adapter_into_model_weights_(model, adapter)
    model.to(torch.bfloat16)
    assert_zero_peft_hooks(model)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(
            str(out_dir), safe_serialization=True, max_shard_size="64GB"
        )
    else:
        state = {
            k: v.detach().to(torch.bfloat16).contiguous().clone()
            for k, v in model.state_dict().items()
        }
        save_file(state, str(out_dir / "model.safetensors"))
    st = out_dir / "model.safetensors"
    if not st.is_file():
        raise RuntimeError("Static export did not produce one model.safetensors.")
    return {
        "dtype": "bfloat16",
        "model_safetensors_sha256": hashlib.sha256(st.read_bytes()).hexdigest(),
        "n_files_safetensors": len(list(out_dir.glob("*.safetensors"))),
        "routing": "none_static",
    }


def verify_standalone_static_reload(
    out_dir: Path,
    fresh_model: nn.Module,
    reference_model: nn.Module,
    probe_input_ids: torch.Tensor,
) -> dict[str, Any]:
    """Reload BF16 weights into a fresh model (strict), 0 hooks, exact logits."""
    from safetensors.torch import load_file

    state = load_file(str(Path(out_dir) / "model.safetensors"))
    non_bf16 = [
        k
        for k, v in state.items()
        if v.is_floating_point() and v.dtype != torch.bfloat16
    ]
    if non_bf16:
        raise ValueError(f"Non-BF16 tensors in static export: {non_bf16[:3]}")
    fresh_model.to(torch.bfloat16)
    fresh_model.load_state_dict(state, strict=True)
    hooks = assert_zero_peft_hooks(fresh_model)
    with torch.no_grad():
        a = fresh_model(input_ids=probe_input_ids).logits
        b = reference_model(input_ids=probe_input_ids).logits
    if not torch.equal(a, b):
        raise AssertionError("Standalone reload logits differ from merged model.")
    return {"exact_logit_parity": True, "n_tensors": len(state), **hooks}


# ---------------------------------------------------------------------------
# Experiment 1 arm suite (A / C / B / N1 / N2 / N0) with the mandatory gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Exp1ArmInputs:
    """1024-D condition codes for one arm (post frozen projection)."""

    train_codes: torch.Tensor
    eval_codes: torch.Tensor
    raw_dim: int = PINNED_TASK_EMB_DIM
    projection: FrozenTrainOnlyProjection | None = None


def project_arm_features(
    train_raw: torch.Tensor,
    eval_raw: torch.Tensor,
    *,
    fit_ids: Sequence[str],
    seed: int = 0,
) -> Exp1ArmInputs:
    """Fit the frozen projection on training rows only, then map both splits."""
    with stage1c_fit_guard():
        proj = FrozenTrainOnlyProjection.fit(
            train_raw, out_dim=PINNED_TASK_EMB_DIM, seed=seed, fit_ids=fit_ids
        )
    with torch.no_grad():
        return Exp1ArmInputs(
            train_codes=proj(train_raw.float()),
            eval_codes=proj(eval_raw.float()),
            raw_dim=int(train_raw.shape[1]),
            projection=proj,
        )


def build_exp1_null_arm_inputs(
    base: Exp1ArmInputs, *, seed: int
) -> dict[str, Exp1ArmInputs]:
    """N1: deranged codes (pi(i) != i); N2: constant training-mean code."""
    n_tr = int(base.train_codes.shape[0])
    n_ev = int(base.eval_codes.shape[0])
    pi_tr = deterministic_derangement(n_tr, seed)
    pi_ev = deterministic_derangement(n_ev, seed + 1)
    mean = base.train_codes.mean(dim=0, keepdim=True)
    return {
        ARM_N1_TASK_SHUFFLED: Exp1ArmInputs(
            train_codes=base.train_codes[pi_tr].clone(),
            eval_codes=base.eval_codes[pi_ev].clone(),
            raw_dim=base.raw_dim,
        ),
        ARM_N2_CONSTANT_MEAN_CODE: Exp1ArmInputs(
            train_codes=mean.expand(n_tr, -1).clone(),
            eval_codes=mean.expand(n_ev, -1).clone(),
            raw_dim=base.raw_dim,
        ),
    }


def summarize_functional_recovery(
    functional_recovery_fn: Callable[[int, Adapter, Adapter], Mapping[str, float]]
    | None,
    preds: Sequence[Adapter],
    trues: Sequence[Adapter],
) -> dict[str, float] | None:
    """Mean KL / accuracy recovery over eval tasks (None if not evaluated)."""
    if functional_recovery_fn is None:
        return None
    recs = [
        functional_recovery_fn(i, p, t)
        for i, (p, t) in enumerate(zip(preds, trues, strict=True))
    ]
    return {
        "accuracy_recovery": statistics.fmean(
            float(r["accuracy_recovery"]) for r in recs
        ),
        "kl_recovery": statistics.fmean(float(r["kl_recovery"]) for r in recs),
    }


def run_exp1_arm_suite(
    *,
    arm_inputs: Mapping[str, Exp1ArmInputs],
    train_adapters: Sequence[Adapter],
    eval_adapters: Sequence[Adapter],
    train_ids: Sequence[str],
    hyper_kwargs: Mapping[str, Any],
    train_config: HyperTrainConfig,
    sigmas_fit: Mapping[str, torch.Tensor] | None = None,
    functional_recovery_fn: Callable[[int, Adapter, Adapter], Mapping[str, float]]
    | None = None,
    derangement_seed: int = 7,
    device: str | torch.device = "cpu",
    keep_models: bool = False,
) -> dict[str, Any]:
    """Train every primary arm with identical init/budget and gate each one.

    With `keep_models=True` the result also carries `_models` (trained
    HyperModulators and the train-only z-score stats) for a frozen downstream
    stage; drivers must strip it before JSON serialization.

    `functional_recovery_fn(i, pred, true)` receives the eval-task index so a
    driver can score the i-th task's own dev prompts.
    """
    missing = [a for a in PRIMARY_TRAINED_ARMS if a not in arm_inputs]
    if missing:
        raise ValueError(f"Missing arm inputs: {missing}")
    for arm in PRIMARY_TRAINED_ARMS:
        if arm_inputs[arm].train_codes.shape[1] != PINNED_TASK_EMB_DIM:
            raise ValueError(f"Arm {arm} codes are not {PINNED_TASK_EMB_DIM}-D.")
    with stage1c_fit_guard():
        stats = compute_train_only_zscore_stats(train_adapters, fit_ids=train_ids)
    hypermods: dict[str, T2LHyperModulator] = {}
    for arm in PRIMARY_TRAINED_ARMS:
        torch.manual_seed(int(train_config.seed))
        hypermods[arm] = T2LHyperModulator(**dict(hyper_kwargs)).to(device)
    projections = {
        a: inp.projection for a, inp in arm_inputs.items() if inp.projection is not None
    }
    parity = verify_hypermod_trainable_param_parity(hypermods, projections)
    modsets = verify_arm_module_sets_identical(
        {a: h.output_paths() for a, h in hypermods.items()}
    )
    n_ev = len(eval_adapters)
    pi = deterministic_derangement(n_ev, derangement_seed)
    mean_adapter = combine_adapters(
        list(train_adapters), [1.0 / len(train_adapters)] * len(train_adapters)
    )
    metrics: dict[str, Mapping[str, torch.Tensor] | None] = {"identity": None}
    if sigmas_fit is not None:
        metrics["fit_cov"] = sigmas_fit
    tm_err = {
        m: [normalized_action_error(mean_adapter, t, s) for t in eval_adapters]
        for m, s in metrics.items()
    }
    arms: dict[str, Any] = {}
    for arm in PRIMARY_TRAINED_ARMS:
        inp = arm_inputs[arm]
        summary = train_t2l_hypermodulator(
            hypermods[arm],
            inp.train_codes,
            train_adapters,
            stats,
            train_config,
            sigmas=sigmas_fit,
        )
        preds = predict_adapters(hypermods[arm], inp.eval_codes, stats)
        func = summarize_functional_recovery(
            functional_recovery_fn, preds, eval_adapters
        )
        gates = {}
        for mname, sig in metrics.items():
            errs = [
                normalized_action_error(p, t, sig)
                for p, t in zip(preds, eval_adapters, strict=True)
            ]
            gates[mname] = evaluate_anti_collapse_alignment_gate(
                compute_cross_cosine_matrix(preds, eval_adapters, sig),
                compute_cross_cosine_matrix(preds, preds, sig),
                action_errors=errs,
                train_mean_action_errors=tm_err[mname],
                functional_recovery=func,
                derangement=pi,
                metric_label=mname,
            )
        arms[arm] = {
            "benchmark_scoring_unlocked": all(
                g["benchmark_scoring_unlocked"] for g in gates.values()
            ),
            "gates": gates,
            "raw_dim": inp.raw_dim,
            "train": summary,
        }
    n0_err = [normalized_action_error(zero_adapter_like(t), t) for t in eval_adapters]
    out: dict[str, Any] = {
        "arms": arms,
        "derangement": pi,
        "module_sets": modsets,
        "n0_origin_noop": {
            "action_error_mean": statistics.fmean(n0_err),
            "delta_w_identically_zero": True,
        },
        "n_eval": n_ev,
        "n_train": len(train_adapters),
        "param_parity": parity,
        "pinned": {
            "factorized": True,
            "pred_z_score": True,
            "task_emb_dim": PINNED_TASK_EMB_DIM,
        },
        "zscore_fit_digest": stats.fit_digest,
    }
    if keep_models:
        out["_models"] = {"hypermods": hypermods, "stats": stats}
    return out


def select_winning_medium(
    suite: Mapping[str, Any], *, metric_label: str = "identity"
) -> dict[str, Any]:
    """Pick the gate-unlocked medium arm with the lowest mean action error.

    Only `MEDIUM_ARMS` that unlocked benchmark scoring are eligible; when none
    did, the result is `NO_MEDIUM_UNLOCKED` and no follow-up may run.
    """
    eligible: list[tuple[float, str]] = []
    for arm in MEDIUM_ARMS:
        rec = suite["arms"].get(arm)
        if rec is None or not rec["benchmark_scoring_unlocked"]:
            continue
        gate = rec["gates"][metric_label]
        eligible.append((float(gate["action_error_mean"]), arm))
    if not eligible:
        return {"status": "NO_MEDIUM_UNLOCKED", "winner": None, "eligible": []}
    eligible.sort()
    return {
        "eligible": [a for _e, a in eligible],
        "status": "SELECTED",
        "winner": eligible[0][1],
        "winner_action_error_mean": eligible[0][0],
    }


def run_exp1_loss_followup(
    *,
    winner_inputs: Exp1ArmInputs,
    train_adapters: Sequence[Adapter],
    eval_adapters: Sequence[Adapter],
    train_ids: Sequence[str],
    hyper_kwargs: Mapping[str, Any],
    train_config: HyperTrainConfig,
    sigmas_fit: Mapping[str, torch.Tensor] | None = None,
    functional_recovery_fn: Callable[[int, Adapter, Adapter], Mapping[str, float]]
    | None = None,
    derangement_seed: int = 7,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Stratum 1C_loss: retrain the winning medium under each pinned loss.

    Identical init seed, budget, codes and module set; only `loss_name`
    changes. The `fit_cov` losses require train-only input covariances.
    Without `functional_recovery_fn` the gate reports `NOT_EVALUATED` and
    cannot pass (weight-space checks remain readable).
    """
    with stage1c_fit_guard():
        stats = compute_train_only_zscore_stats(train_adapters, fit_ids=train_ids)
    n_ev = len(eval_adapters)
    pi = deterministic_derangement(n_ev, derangement_seed)
    mean_adapter = combine_adapters(
        list(train_adapters), [1.0 / len(train_adapters)] * len(train_adapters)
    )
    out: dict[str, Any] = {}
    for loss_name in STAGE1C_LOSSES:
        if "fit_cov" in loss_name and sigmas_fit is None:
            out[loss_name] = {"status": "SKIPPED_NO_FIT_COVARIANCE"}
            continue
        torch.manual_seed(int(train_config.seed))
        hyper = T2LHyperModulator(**dict(hyper_kwargs)).to(device)
        cfg = replace(train_config, loss_name=loss_name)
        summary = train_t2l_hypermodulator(
            hyper,
            winner_inputs.train_codes,
            train_adapters,
            stats,
            cfg,
            sigmas=sigmas_fit,
        )
        preds = predict_adapters(hyper, winner_inputs.eval_codes, stats)
        errs = [
            normalized_action_error(p, t)
            for p, t in zip(preds, eval_adapters, strict=True)
        ]
        gate = evaluate_anti_collapse_alignment_gate(
            compute_cross_cosine_matrix(preds, eval_adapters),
            compute_cross_cosine_matrix(preds, preds),
            action_errors=errs,
            train_mean_action_errors=[
                normalized_action_error(mean_adapter, t) for t in eval_adapters
            ],
            functional_recovery=summarize_functional_recovery(
                functional_recovery_fn, preds, eval_adapters
            ),
            derangement=pi,
            metric_label="identity",
        )
        out[loss_name] = {"gate": gate, "status": "TRAINED", "train": summary}
    return {"losses": out, "zscore_fit_digest": stats.fit_digest}


# ---------------------------------------------------------------------------
# Experiment 2: behavioral decoder + matched-coefficient Static-Hull-Sum
# ---------------------------------------------------------------------------


class BehavioralKernelRidgeDecoder:
    """`Psi_theta`: behavior shift -> coefficients over training states.

    `alpha(b) = (K + lambda I)^-1 k(b)` with a linear or RBF kernel on
    training-fold scaled shifts; `dW(b) = sum_i alpha_i(b) dW_i`. With a linear
    kernel the decoder is linear in `b`, which is exactly why the matched
    Static-Hull-Sum deconfounder is mandatory.
    """

    def __init__(self, *, ridge_lambda: float, kernel: str = "linear") -> None:
        if ridge_lambda <= 0 or kernel not in ("linear", "rbf"):
            raise ValueError("Invalid decoder hyperparameters.")
        self.ridge_lambda = float(ridge_lambda)
        self.kernel = kernel
        self.state_ids: tuple[str, ...] = ()
        self.scales: list[float] = []
        self._z: list[list[float]] = []
        self._kmat: list[list[float]] = []
        self.bandwidth = 1.0

    def _k(self, a: Sequence[float], b: Sequence[float]) -> float:
        if self.kernel == "linear":
            return _dot(a, b)
        sq = math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True))
        return math.exp(-sq / self.bandwidth)

    def fit(
        self, train_delta_b: Mapping[str, Sequence[float]]
    ) -> BehavioralKernelRidgeDecoder:
        """Fit on training-pack states only."""
        self.state_ids = tuple(sorted(train_delta_b))
        vecs = [[float(x) for x in train_delta_b[s]] for s in self.state_ids]
        self.scales = compute_training_fold_scales(vecs)
        self._z = [[v[k] / self.scales[k] for k in range(len(v))] for v in vecs]
        if self.kernel == "rbf":
            d2 = sorted(
                math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True))
                for i, a in enumerate(self._z)
                for b in self._z[i + 1 :]
            )
            med = statistics.median(d2) if d2 else 1.0
            self.bandwidth = med if med > 0 else 1.0
        n = len(self._z)
        self._kmat = [
            [self._k(self._z[i], self._z[j]) + (self.ridge_lambda if i == j else 0.0)
             for j in range(n)]
            for i in range(n)
        ]
        return self

    def coefficients(self, delta_b: Sequence[float]) -> dict[str, float]:
        """Dictionary coefficients for one target behavior shift."""
        z = [float(delta_b[k]) / self.scales[k] for k in range(len(self.scales))]
        kv = [self._k(zi, z) for zi in self._z]
        alpha = _cholesky_solve(self._kmat, kv)
        return dict(zip(self.state_ids, alpha, strict=True))


def build_static_hull_sum_and_decoder_adapters(
    plan: HullTargetPlan,
    train_delta_b: Mapping[str, Sequence[float]],
    decoder: BehavioralKernelRidgeDecoder,
    dictionary: Mapping[str, Adapter],
) -> dict[str, Any]:
    """Decoder output and Static-Hull-Sum from the exact same `eta * w*`."""
    coeffs = plan.coefficients()
    parity = verify_static_hull_sum_parity(plan, dict(coeffs), dict(coeffs))
    sids = list(plan.state_ids)
    dim = len(plan.target_raw)
    recon = [
        math.fsum(coeffs[s] * float(train_delta_b[s][k]) for s in sids)
        for k in range(dim)
    ]
    for k in range(dim):
        if not math.isclose(recon[k], plan.target_raw[k], rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError("Decoder target is not sum_i eta*w_i*db_i.")
    static_adapter = combine_adapters(
        [dictionary[s] for s in sids], [coeffs[s] for s in sids]
    )
    dec_coeffs = decoder.coefficients(list(plan.target_raw))
    if set(dec_coeffs) - set(dictionary):
        raise ValueError("Decoder references states outside the training dictionary.")
    dec_sids = sorted(dec_coeffs)
    decoder_adapter = combine_adapters(
        [dictionary[s] for s in dec_sids], [dec_coeffs[s] for s in dec_sids]
    )
    return {
        "decoder_adapter": decoder_adapter,
        "decoder_coefficients": dec_coeffs,
        "parity": parity,
        "static_hull_sum_adapter": static_adapter,
        "static_hull_sum_coefficients": coeffs,
    }


# ---------------------------------------------------------------------------
# Synthetic CPU smokes (shared by the unit tests and the Modal CPU preflight)
# ---------------------------------------------------------------------------


def make_synthetic_t2l_bank(
    model: TinyCausalTransformer,
    *,
    modules: Sequence[str] = ("q_proj", "v_proj"),
    rank: int = 2,
    n_tasks: int = 50,
    latent_dim: int = 3,
    seed: int = 0,
    scale: float = 2.0,
) -> dict[str, Any]:
    """Latent-task bank whose adapters and raw media are functions of `z`."""
    f64 = torch.float64
    gen = torch.Generator().manual_seed(int(seed))
    paths = tiny_model_lora_paths(model, modules)
    z = torch.randn(n_tasks, latent_dim, generator=gen, dtype=f64)
    z = z / z.norm(dim=1, keepdim=True)
    adapters: list[dict[str, LowRankDelta]] = [{} for _ in range(n_tasks)]
    shapes: dict[str, tuple[int, int]] = {}
    for p in paths:
        d_out, d_in = (int(x) for x in model.get_submodule(p).weight.shape)
        shapes[p.rsplit(".", 1)[-1]] = (d_out, d_in)
        a0 = 0.2 * torch.randn(rank, d_in, generator=gen, dtype=f64)
        b0 = 0.2 * torch.randn(d_out, rank, generator=gen, dtype=f64)
        wa = 0.2 * torch.randn(latent_dim, rank * d_in, generator=gen, dtype=f64)
        wb = 0.2 * torch.randn(latent_dim, d_out * rank, generator=gen, dtype=f64)
        for i in range(n_tasks):
            a = a0 + (z[i] @ wa).reshape(rank, d_in)
            b = b0 + (z[i] @ wb).reshape(d_out, rank)
            adapters[i][p] = LowRankDelta(b=b, a=a, scale=scale)

    def _feat(width: int) -> torch.Tensor:
        mix = torch.randn(latent_dim, width, generator=gen, dtype=f64)
        noise = 0.01 * torch.randn(n_tasks, width, generator=gen, dtype=f64)
        return (z @ mix + noise).float()

    return {
        "adapters": adapters,
        "module_shapes": shapes,
        "paths": paths,
        "raw_features": {
            ARM_A_GTE_TEXT: _feat(PINNED_TASK_EMB_DIM),
            ARM_C_PASSIVE_PARENT: _feat(96),
            ARM_B_MUAT_ACTIVE_PROBE: _feat(1536),
        },
        "task_ids": [f"task{i:03d}" for i in range(n_tasks)],
    }


def run_exp1_synthetic_smoke(
    *, steps: int = 400, n_train: int = 40, n_eval: int = 10, seed: int = 0
) -> dict[str, Any]:
    """End-to-end Experiment 1 smoke on the tiny transformer (CPU, seconds)."""
    model = TinyCausalTransformer(seed=seed)
    bank = make_synthetic_t2l_bank(model, n_tasks=n_train + n_eval, seed=seed)
    tr = slice(0, n_train)
    ev = slice(n_train, n_train + n_eval)
    train_ids = bank["task_ids"][tr]
    inputs: dict[str, Exp1ArmInputs] = {}
    for arm in MEDIUM_ARMS:
        raw = bank["raw_features"][arm]
        inputs[arm] = project_arm_features(
            raw[tr], raw[ev], fit_ids=train_ids, seed=seed
        )
    inputs.update(build_exp1_null_arm_inputs(inputs[ARM_A_GTE_TEXT], seed=seed + 11))
    gen = torch.Generator().manual_seed(seed + 3)
    dev_ids = torch.randint(0, 61, (4, 8), generator=gen)

    def _func(index: int, pred: Adapter, true: Adapter) -> Mapping[str, float]:
        del index  # all synthetic tasks share one dev prompt panel
        return functional_recovery_on_dev_prompts(model, pred, true, dev_ids)

    hyper_kwargs = {
        "encoded_task_emb_size": 16,
        "latent_size": 64,
        "layer_indices": list(range(model.n_layers)),
        "module_path_template": "layers.{layer}.self_attn.{module}",
        "module_shapes": bank["module_shapes"],
        "rank": 2,
    }
    return run_exp1_arm_suite(
        arm_inputs=inputs,
        train_adapters=bank["adapters"][tr],
        eval_adapters=bank["adapters"][ev],
        train_ids=train_ids,
        hyper_kwargs=hyper_kwargs,
        train_config=HyperTrainConfig(
            steps=steps, lr=3e-3, batch_size=n_train, seed=seed
        ),
        functional_recovery_fn=_func,
    )


def run_peft_export_roundtrip_smoke(out_dir: Path, *, seed: int = 0) -> dict[str, Any]:
    """train -> PEFT export -> reload -> exact forward parity (tiny model)."""
    model = TinyCausalTransformer(seed=seed)
    bank = make_synthetic_t2l_bank(model, n_tasks=12, seed=seed, scale=1.0)
    recipe = LoraRecipe(
        parent_repo_id="synthetic/tiny-causal-transformer",
        rank=2,
        alpha=2.0,
        target_modules=("q_proj", "v_proj"),
        label="synthetic_tiny_recipe",
    )
    torch.manual_seed(seed)
    hyper = T2LHyperModulator(
        layer_indices=list(range(model.n_layers)),
        module_shapes=bank["module_shapes"],
        rank=2,
        encoded_task_emb_size=16,
        latent_size=32,
        module_path_template="layers.{layer}.self_attn.{module}",
    )
    codes = bank["raw_features"][ARM_A_GTE_TEXT]
    with stage1c_fit_guard():
        stats = compute_train_only_zscore_stats(
            bank["adapters"][:10], fit_ids=bank["task_ids"][:10]
        )
    train_t2l_hypermodulator(
        hyper, codes[:10], bank["adapters"][:10], stats,
        HyperTrainConfig(steps=20, lr=1e-3, batch_size=10, seed=seed),
    )
    pred = predict_adapters(hyper, codes[10:11], stats)[0]
    exp = export_peft_adapter_dir(pred, Path(out_dir), recipe=recipe)
    reloaded, cfg = load_peft_adapter_dir(Path(out_dir))
    if set(reloaded) != set(pred):
        raise AssertionError("Reloaded module set differs.")
    ids = torch.randint(0, 61, (2, 7), generator=torch.Generator().manual_seed(seed))
    m_mem = copy.deepcopy(model)
    m_disk = copy.deepcopy(model)
    pred32 = {
        k: LowRankDelta(b=d.b.float(), a=d.a.float(), scale=d.scale)
        for k, d in pred.items()
    }
    merge_adapter_into_model_weights_(m_mem, pred32)
    merge_adapter_into_model_weights_(m_disk, reloaded)
    with torch.no_grad():
        exact = torch.equal(m_mem(input_ids=ids).logits, m_disk(input_ids=ids).logits)
    if not exact:
        raise AssertionError("PEFT round-trip forward parity failed.")
    return {"config": cfg, "exact_forward_parity": True, "export": exp}


def run_operator_algebra_smoke(*, seed: int = 0) -> dict[str, Any]:
    """Protected operator rank/identity checks and KnOTS-TA exactness."""
    f64 = torch.float64
    gen = torch.Generator().manual_seed(seed)
    d_out, d_in, r = 12, 10, 3
    delta = LowRankDelta(
        b=torch.randn(d_out, r, generator=gen, dtype=f64),
        a=torch.randn(r, d_in, generator=gen, dtype=f64),
        scale=0.5,
    )
    eye = torch.eye(d_in, dtype=f64)
    tau, lam = 0.7, 0.05
    iso = protected_lowrank_operator(delta, eye, eye, tau=tau, ridge_lambda=lam)
    iso_err = float((iso.dense() - delta.dense() / (1 + tau + lam)).abs().max())
    g = torch.randn(d_in, d_in, generator=gen, dtype=f64)
    sd = g @ g.T / d_in
    u = torch.linalg.qr(torch.randn(d_in, 2, generator=gen, dtype=f64))[0]
    sp = u @ u.T
    prot = protected_lowrank_operator(delta, sd, sp, tau=50.0, ridge_lambda=lam)
    shrink = norm_matched_shrinkage_control(delta, prot)
    rank_p = int(torch.linalg.matrix_rank(prot.dense()))
    leak_p = float((prot.dense() @ u).norm() / prot.dense().norm())
    leak_s = float((shrink.dense() @ u).norm() / shrink.dense().norm())
    tasks = [
        LowRankDelta(
            b=torch.randn(d_out, 2, generator=gen, dtype=f64),
            a=torch.randn(2, d_in, generator=gen, dtype=f64),
            scale=1.5,
        )
        for _ in range(3)
    ]
    kn = knots_align_and_merge(tasks, merge="ta", lam=1.0)
    ta_err = float((kn.dense() - sum(t.dense() for t in tasks)).abs().max())
    ok = iso_err < 1e-10 and rank_p <= r and ta_err < 1e-9 and leak_p < leak_s
    if not ok:
        raise AssertionError("Operator algebra smoke failed.")
    return {
        "isotropic_identity_max_err": iso_err,
        "knots_ta_exact_max_err": ta_err,
        "protected_rank": rank_p,
        "protected_relative_leak": leak_p,
        "shrinkage_relative_leak": leak_s,
        "source_rank": r,
    }


def make_synthetic_source_families(n_per_pillar: int = 8) -> list[SourceFamily]:
    """Disjoint synthetic families: one source group each."""
    return [
        SourceFamily(f"{p}_fam{k}", p, f"group_{p}_{k}")
        for p in PILLARS
        for k in range(n_per_pillar)
    ]


def run_exp2_synthetic_smoke(*, seed: int = 0, fold_index: int = 0) -> dict[str, Any]:
    """Fold isolation, blind quarantine, hull target and Static-Hull-Sum parity."""
    design = build_eight_pack_design(make_synthetic_source_families())
    folds = build_locked_eight_fold_protocol(design)
    fold = folds[fold_index]
    states = {s.state_id: s for s in design.states}
    rng = random.Random(seed)
    delta_b = {
        sid: [w * (0.3 + 0.2 * rng.random()) - 0.02 * rng.random() for w in s.weights]
        for sid, s in states.items()
    }
    model = TinyCausalTransformer(seed=seed)
    paths = tiny_model_lora_paths(model, ("q_proj", "v_proj"))
    gen = torch.Generator().manual_seed(seed)
    dictionary: dict[str, dict[str, LowRankDelta]] = {}
    for sid in fold.train_state_ids:
        dictionary[sid] = {
            p: LowRankDelta(
                b=torch.randn(16, 2, generator=gen, dtype=torch.float64),
                a=torch.randn(2, 16, generator=gen, dtype=torch.float64),
                scale=1.0,
            )
            for p in paths
        }
    iso = verify_fold_isolation(
        fold,
        basis_state_ids=fold.train_state_ids,
        decoder_state_ids=fold.train_state_ids,
        standardizer_state_ids=fold.train_state_ids,
        dev_selection_state_ids=fold.dev_state_ids,
    )
    blind_rejected = False
    try:
        verify_fold_isolation(
            fold,
            basis_state_ids=[*fold.train_state_ids, fold.blind_test_state_id],
            decoder_state_ids=fold.train_state_ids,
            standardizer_state_ids=fold.train_state_ids,
            dev_selection_state_ids=fold.dev_state_ids,
        )
    except ValueError:
        blind_rejected = True
    train_b = {sid: delta_b[sid] for sid in fold.train_state_ids}
    plan = plan_convex_hull_target(train_b, eta=1.0)
    decoder = BehavioralKernelRidgeDecoder(ridge_lambda=1e-3).fit(train_b)
    built = build_static_hull_sum_and_decoder_adapters(
        plan, train_b, decoder, dictionary
    )
    if not blind_rejected:
        raise AssertionError("Blind reference leak was not rejected.")
    return {
        "blind_leak_rejected": blind_rejected,
        "fold_isolation": iso,
        "hull_fw_gap": plan.fw_duality_gap,
        "hull_sq_dist_scaled": plan.sq_dist_scaled,
        "independent_n": count_independent_n(
            [states[s] for s in fold.train_state_ids]
        ),
        "n_folds": len(folds),
        "n_train_states": len(fold.train_state_ids),
        "parity": built["parity"],
    }


def render_iut_markdown_table(iut: Mapping[str, Any]) -> tuple[str, dict[str, int]]:
    """JSON-bound comparator table verified cell-by-cell against the result."""
    from .harness.report_gen import (
        JsonBoundColumn,
        render_json_bound_markdown_table,
        verify_markdown_table_against_json,
    )

    records = [
        {"comparator": name, **vals}
        for name, vals in sorted(dict(iut["per_comparator"]).items())
    ]
    cols = [
        JsonBoundColumn("Comparator", "comparator"),
        JsonBoundColumn("Delta (obs)", "delta_observed", "{:.4f}"),
        JsonBoundColumn("99% LCB", "lcb", "{:.4f}"),
        JsonBoundColumn("p (one-sided)", "p_one_sided", "{:.6f}"),
    ]
    table = render_json_bound_markdown_table(records, cols)
    return table, verify_markdown_table_against_json(table, records, cols)
