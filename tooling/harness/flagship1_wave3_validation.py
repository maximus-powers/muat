"""Shared standard-library checks for Wave 3 before judging."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

AA_MIRROR_PILLARS: tuple[str, ...] = (
    "coding",
    "science_math",
    "general_knowledge",
    "knowledge_work_if",
)


AA_MIRROR_SUBBENCHMARKS_BY_PILLAR: dict[str, tuple[str, ...]] = {
    "coding": (
        "LiveCodeBench-PublicIO-64",
        "HumanEval-OfficialCheck-64",
        "MBPP-TestList-64",
    ),
    "science_math": (
        "TheoremQA-64",
        "MATH-500-64",
        "GSM8K-64",
    ),
    "general_knowledge": (
        "MMLU-Pro-64",
        "ARC-Challenge-64",
    ),
    "knowledge_work_if": (
        "IFEval-64",
        "BBH-64",
    ),
}


_SUBBENCHMARK_CANONICAL_ALIASES: dict[str, str] = {
    "arc_challenge": "ARC-Challenge-64",
    "arc-challenge-64": "ARC-Challenge-64",
    "bbh": "BBH-64",
    "bbh-64": "BBH-64",
    "gsm8k": "GSM8K-64",
    "gsm8k-64": "GSM8K-64",
    "humaneval": "HumanEval-OfficialCheck-64",
    "humaneval-officialcheck-64": "HumanEval-OfficialCheck-64",
    "ifeval": "IFEval-64",
    "ifeval-64": "IFEval-64",
    "livecodebench": "LiveCodeBench-PublicIO-64",
    "livecodebench-publicio-64": "LiveCodeBench-PublicIO-64",
    "math500": "MATH-500-64",
    "math_500": "MATH-500-64",
    "math-500-64": "MATH-500-64",
    "mbpp": "MBPP-TestList-64",
    "mbpp-testlist-64": "MBPP-TestList-64",
    "mmlu_pro": "MMLU-Pro-64",
    "mmlu-pro-64": "MMLU-Pro-64",
    "theoremqa": "TheoremQA-64",
    "theoremqa_64": "TheoremQA-64",
    "theoremqa-64": "TheoremQA-64",
}


def canonicalize_aa_mirror_subbenchmark_name(name: str) -> str:
    """Resolve any sub-benchmark alias to its canonical honest `v1.4` identifier (`TheoremQA-64`)."""
    clean = name.strip()
    for subs in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.values():
        if clean in subs:
            return clean
    low = clean.lower()
    if low in _SUBBENCHMARK_CANONICAL_ALIASES:
        return _SUBBENCHMARK_CANONICAL_ALIASES[low]
    raise KeyError(f"Unknown AA-Mirror sub-benchmark name: {name!r}")


WAVE3_REQUIRED_5TUPLE_SHA256_KEYS: tuple[str, ...] = (
    "fit_bank_sha256",
    "eval_bank_sha256",
    "eval_item_manifest_sha256",
    "selected_weights_and_readouts_sha256",
    "pre_eval_freeze_sha256",
)


def _require_valid_64hex_sha256(val: Any, *, field_name: str, context: str) -> str:
    if not isinstance(val, str) or not re.fullmatch(r"[0-9a-f]{64}", val):
        raise ValueError(
            f"Missing, empty, or invalid 64-hex SHA-256 for {field_name!r} in {context}: {val!r}"
        )
    return val


def validate_eval_arm_bundles_bijection_and_order(
    arm_bundles: Sequence[Mapping[str, Any]],
    *,
    expected_n_per_subbenchmark: int = 64,
) -> dict[str, Any]:
    """Fail-closed per-bundle & cross-bundle 5-digest, item-manifest, bijection, and order validator."""
    if not arm_bundles:
        raise ValueError("arm_bundles must be non-empty")
    if expected_n_per_subbenchmark <= 0:
        raise ValueError(
            f"expected_n_per_subbenchmark must be positive, got {expected_n_per_subbenchmark}"
        )

    canonical_10_subs: tuple[str, ...] = tuple(
        s_name
        for p_name in AA_MIRROR_PILLARS
        for s_name in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[p_name]
    )
    expected_total_items = len(canonical_10_subs) * expected_n_per_subbenchmark

    canonical_5tuple: dict[str, str] | None = None
    canonical_ordered_ids: list[str] | None = None
    canonical_ordered_pairs: list[tuple[str, str]] | None = None
    seen_arm_ids: set[str] = set()
    ordered_arm_ids: list[str] = []

    for idx_b, ab in enumerate(arm_bundles):
        if not isinstance(ab, Mapping):
            raise TypeError(f"arm_bundle[{idx_b}] must be a Mapping")
        aid = str(ab.get("arm_id") or "").strip()
        if not aid:
            raise ValueError(f"arm_bundle[{idx_b}] has empty arm_id")
        if aid in seen_arm_ids:
            raise ValueError(f"Duplicate arm_id {aid!r} in arm_bundles")
        seen_arm_ids.add(aid)
        ordered_arm_ids.append(aid)

        ab_5tuple = {
            k_sha: _require_valid_64hex_sha256(
                ab.get(k_sha),
                field_name=k_sha,
                context=f"arm_bundle[{aid}]",
            )
            for k_sha in WAVE3_REQUIRED_5TUPLE_SHA256_KEYS
        }
        if canonical_5tuple is None:
            canonical_5tuple = ab_5tuple
        else:
            for k_sha in WAVE3_REQUIRED_5TUPLE_SHA256_KEYS:
                if ab_5tuple[k_sha] != canonical_5tuple[k_sha]:
                    raise ValueError(
                        f"Cross-arm {k_sha} mismatch on arm {aid!r}: "
                        f"{ab_5tuple[k_sha]} != {canonical_5tuple[k_sha]}"
                    )

        raw_ordered = ab.get("ordered_item_ids")
        if raw_ordered is None:
            raise ValueError(f"arm_bundle[{aid}] missing ordered_item_ids sequence")
        if not isinstance(raw_ordered, Sequence) or isinstance(raw_ordered, (str, bytes)):
            raise TypeError(f"arm_bundle[{aid}] ordered_item_ids must be a sequence")
        ordered_ids = [str(x) for x in raw_ordered]
        if any(not x.strip() for x in ordered_ids):
            raise ValueError(f"arm_bundle[{aid}] contains empty item_id in ordered_item_ids")
        if len(ordered_ids) != expected_total_items:
            raise ValueError(
                f"arm_bundle[{aid}] ordered_item_ids length {len(ordered_ids)} "
                f"!= expected {expected_total_items} (10 x {expected_n_per_subbenchmark})"
            )
        if len(set(ordered_ids)) != len(ordered_ids):
            raise ValueError(f"arm_bundle[{aid}] contains duplicate ordered_item_ids")

        recomputed_man_sha = hashlib.sha256(
            json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if recomputed_man_sha != ab_5tuple["eval_item_manifest_sha256"]:
            raise ValueError(
                f"arm_bundle[{aid}] recomputed ordered_item_ids SHA-256 "
                f"{recomputed_man_sha} != declared eval_item_manifest_sha256 "
                f"{ab_5tuple['eval_item_manifest_sha256']}"
            )

        raw_nonexec = ab.get("nonexec_item_results")
        raw_jobs = ab.get("coding_judge_jobs")
        if raw_nonexec is None or raw_jobs is None:
            raise ValueError(
                f"arm_bundle[{aid}] missing nonexec_item_results or coding_judge_jobs list"
            )
        if (
            not isinstance(raw_nonexec, Sequence)
            or isinstance(raw_nonexec, (str, bytes))
            or not isinstance(raw_jobs, Sequence)
            or isinstance(raw_jobs, (str, bytes))
        ):
            raise TypeError(
                f"arm_bundle[{aid}] nonexec_item_results and coding_judge_jobs must be sequences"
            )

        nonexec_ids: list[str] = []
        sub_by_id: dict[str, str] = {}
        for nr in raw_nonexec:
            if not isinstance(nr, Mapping):
                raise TypeError(
                    f"Entry in arm_bundle[{aid}].nonexec_item_results must be a Mapping"
                )
            if "item_id" not in nr or "sub_benchmark" not in nr:
                raise ValueError(
                    f"Malformed entry in arm_bundle[{aid}].nonexec_item_results"
                )
            iid = str(nr["item_id"])
            sb_raw = str(nr["sub_benchmark"])
            sb_can = canonicalize_aa_mirror_subbenchmark_name(sb_raw)
            if sb_raw != sb_can:
                raise ValueError(
                    f"Non-canonical sub_benchmark label {sb_raw!r} (expected {sb_can!r}) on {aid}:{iid}"
                )
            nonexec_ids.append(iid)
            sub_by_id[iid] = sb_can

        job_ids: list[str] = []
        for cj in raw_jobs:
            if not isinstance(cj, Mapping):
                raise TypeError(
                    f"Entry in arm_bundle[{aid}].coding_judge_jobs must be a Mapping"
                )
            if "item_id" not in cj or "sub_benchmark" not in cj:
                raise ValueError(
                    f"Malformed entry in arm_bundle[{aid}].coding_judge_jobs"
                )
            if "arm_id" in cj and str(cj["arm_id"]) != aid:
                raise ValueError(
                    f"coding_judge_jobs arm_id mismatch inside arm_bundle[{aid}]: {cj['arm_id']!r}"
                )
            iid = str(cj["item_id"])
            sb_raw = str(cj["sub_benchmark"])
            sb_can = canonicalize_aa_mirror_subbenchmark_name(sb_raw)
            if sb_raw != sb_can:
                raise ValueError(
                    f"Non-canonical sub_benchmark label {sb_raw!r} (expected {sb_can!r}) on {aid}:{iid}"
                )
            job_ids.append(iid)
            sub_by_id[iid] = sb_can

        if len(set(nonexec_ids)) != len(nonexec_ids):
            raise ValueError(
                f"Duplicate item_id in arm_bundle[{aid}].nonexec_item_results"
            )
        if len(set(job_ids)) != len(job_ids):
            raise ValueError(f"Duplicate item_id in arm_bundle[{aid}].coding_judge_jobs")
        if not set(nonexec_ids).isdisjoint(set(job_ids)):
            overlap = sorted(set(nonexec_ids) & set(job_ids))
            raise ValueError(
                f"Overlapping item_ids between nonexec_item_results and coding_judge_jobs "
                f"in arm_bundle[{aid}]: {overlap[:5]}"
            )
        if len(nonexec_ids) + len(job_ids) != len(ordered_ids) or (
            set(nonexec_ids) | set(job_ids)
        ) != set(ordered_ids):
            raise ValueError(
                f"Bijection failure in arm_bundle[{aid}]: "
                f"|nonexec|={len(nonexec_ids)} + |jobs|={len(job_ids)} vs |ordered|={len(ordered_ids)}"
            )

        sub_counts: dict[str, int] = dict.fromkeys(canonical_10_subs, 0)
        ordered_pairs: list[tuple[str, str]] = []
        for iid in ordered_ids:
            sb = sub_by_id[iid]
            if sb not in sub_counts:
                raise ValueError(f"Unexpected sub_benchmark {sb!r} in arm_bundle[{aid}]")
            sub_counts[sb] += 1
            ordered_pairs.append((iid, sb))

        bad_counts = {
            sb: cnt
            for sb, cnt in sub_counts.items()
            if cnt != expected_n_per_subbenchmark
        }
        if bad_counts:
            raise ValueError(
                f"Imbalanced sub-benchmark item counts in arm_bundle[{aid}] "
                f"(expected {expected_n_per_subbenchmark} each): {bad_counts}"
            )

        if canonical_ordered_ids is None or canonical_ordered_pairs is None:
            canonical_ordered_ids = ordered_ids
            canonical_ordered_pairs = ordered_pairs
        elif (
            ordered_ids != canonical_ordered_ids
            or ordered_pairs != canonical_ordered_pairs
        ):
            raise ValueError(
                f"Cross-arm (item_id, sub_benchmark) ordering mismatch on arm {aid!r}"
            )

    assert canonical_5tuple is not None
    assert canonical_ordered_ids is not None
    assert canonical_ordered_pairs is not None
    return {
        "canonical_5tuple_sha256": canonical_5tuple,
        "canonical_ordered_item_ids": canonical_ordered_ids,
        "canonical_ordered_item_subbenchmarks": canonical_ordered_pairs,
        "expected_n_per_subbenchmark": expected_n_per_subbenchmark,
        "n_arms_validated": len(ordered_arm_ids),
        "n_total_items_per_arm": expected_total_items,
        "ordered_arm_ids": ordered_arm_ids,
    }


def validate_wave3_cross_shard_pairing_and_roster(
    shard_outputs: Sequence[Mapping[str, Any]],
    *,
    expected_ordered_llm_arm_ids: Sequence[str],
    expected_paired_references: Mapping[str, str],
    expected_n_per_subbenchmark: int = 64,
    expected_vision_row_count: int = 14,
) -> dict[str, Any]:
    """Fail-closed pre-judge validator across Wave-3 Shards 4..6 BEFORE invoking Judge #1 or #2."""
    if not shard_outputs:
        raise ValueError("shard_outputs must be non-empty")
    if expected_vision_row_count < 0:
        raise ValueError(
            f"expected_vision_row_count must be >= 0, got {expected_vision_row_count}"
        )

    exp_ordered_arms = [str(x) for x in expected_ordered_llm_arm_ids]
    if not exp_ordered_arms or len(set(exp_ordered_arms)) != len(exp_ordered_arms):
        raise ValueError(
            "expected_ordered_llm_arm_ids must be non-empty with zero duplicate arm_ids"
        )
    exp_paired_refs = {str(k): str(v) for k, v in expected_paired_references.items()}

    all_bundles: list[Mapping[str, Any]] = []
    per_shard_arm_ids: list[list[str]] = []
    per_shard_paired_refs: list[dict[str, str]] = []
    merged_paired_refs: dict[str, str] = {}

    for sh_idx, sh in enumerate(shard_outputs):
        if not isinstance(sh, Mapping):
            raise TypeError(f"shard_outputs[{sh_idx}] must be a Mapping")
        sh_bundles = sh.get("arm_bundles")
        if sh_bundles is None:
            raise ValueError(f"shard_outputs[{sh_idx}] missing arm_bundles list")
        if not isinstance(sh_bundles, Sequence) or isinstance(sh_bundles, (str, bytes)):
            raise TypeError(f"shard_outputs[{sh_idx}].arm_bundles must be a sequence")
        if not sh_bundles:
            raise ValueError(f"shard_outputs[{sh_idx}] has empty arm_bundles")
        sh_aids: list[str] = []
        for ab in sh_bundles:
            if not isinstance(ab, Mapping):
                raise TypeError(
                    f"Non-mapping arm_bundle in shard_outputs[{sh_idx}]"
                )
            all_bundles.append(ab)
            sh_aids.append(str(ab.get("arm_id") or "").strip())
        per_shard_arm_ids.append(sh_aids)

        raw_sh_refs = sh.get("paired_reference_by_arm")
        sh_refs: dict[str, str] = {}
        if raw_sh_refs is not None:
            if not isinstance(raw_sh_refs, Mapping):
                raise TypeError(
                    f"shard_outputs[{sh_idx}].paired_reference_by_arm must be a Mapping"
                )
            for k_aid, v_ref in raw_sh_refs.items():
                aid_s = str(k_aid).strip()
                ref_s = str(v_ref).strip()
                if not aid_s or not ref_s:
                    raise ValueError(
                        f"Empty paired_reference_by_arm key/value in shard_outputs[{sh_idx}]"
                    )
                if aid_s in merged_paired_refs:
                    raise ValueError(
                        f"Duplicate paired_reference_by_arm entry across shards for {aid_s!r}"
                    )
                sh_refs[aid_s] = ref_s
                merged_paired_refs[aid_s] = ref_s
        per_shard_paired_refs.append(sh_refs)

    bundle_audit = validate_eval_arm_bundles_bijection_and_order(
        all_bundles,
        expected_n_per_subbenchmark=expected_n_per_subbenchmark,
    )
    canonical_5tuple = bundle_audit["canonical_5tuple_sha256"]

    # Also fail closed if any shard top-level 5-tuple digest field is empty, invalid, or mismatched
    for sh_idx, sh in enumerate(shard_outputs):
        for k_sha in WAVE3_REQUIRED_5TUPLE_SHA256_KEYS:
            if k_sha in sh:
                sh_val = _require_valid_64hex_sha256(
                    sh.get(k_sha),
                    field_name=k_sha,
                    context=f"shard_outputs[{sh_idx}]",
                )
                if sh_val != canonical_5tuple[k_sha]:
                    raise ValueError(
                        f"Shard-level {k_sha} mismatch in shard_outputs[{sh_idx}]: "
                        f"{sh_val} != {canonical_5tuple[k_sha]}"
                    )

    observed_ordered_arms = list(bundle_audit["ordered_arm_ids"])
    if observed_ordered_arms != exp_ordered_arms:
        missing_arms = sorted(set(exp_ordered_arms) - set(observed_ordered_arms))
        extra_arms = sorted(set(observed_ordered_arms) - set(exp_ordered_arms))
        raise ValueError(
            f"Wave-3 LLM arm roster mismatch vs expected_ordered_llm_arm_ids: "
            f"missing={missing_arms}, extra={extra_arms}, "
            f"order_equal={observed_ordered_arms == exp_ordered_arms}"
        )

    observed_arm_set = set(observed_ordered_arms)
    for aid_s, ref_s in merged_paired_refs.items():
        if aid_s not in observed_arm_set:
            raise KeyError(
                f"Paired reference target arm {aid_s!r} absent from Wave-3 roster!"
            )
        if ref_s not in observed_arm_set:
            raise KeyError(
                f"Paired reference arm {ref_s!r} (for {aid_s!r}) absent from Wave-3 roster!"
            )
    if merged_paired_refs != exp_paired_refs:
        raise ValueError(
            f"Wave-3 paired_reference_by_arm union mismatch vs expected_paired_references: "
            f"got_keys={sorted(merged_paired_refs)}, expected_keys={sorted(exp_paired_refs)}"
        )

    # Verify per-judge payload co-location: Judge #1 receives shard_outputs[0] (Shard 4),
    # while Judge #2 receives shard_outputs[1:] (Shards 5 + 6).
    judge1_arm_set = set(per_shard_arm_ids[0])
    for aid_s, ref_s in per_shard_paired_refs[0].items():
        if aid_s not in judge1_arm_set or ref_s not in judge1_arm_set:
            raise KeyError(
                f"Judge #1 paired reference ({aid_s!r} -> {ref_s!r}) not co-located in Shard-4 payload!"
            )
    if len(shard_outputs) > 1:
        judge2_arm_set = {aid for sh_aids in per_shard_arm_ids[1:] for aid in sh_aids}
        for sh_refs in per_shard_paired_refs[1:]:
            for aid_s, ref_s in sh_refs.items():
                if aid_s not in judge2_arm_set or ref_s not in judge2_arm_set:
                    raise KeyError(
                        f"Judge #2 paired reference ({aid_s!r} -> {ref_s!r}) not co-located in Shards 5+6 payload!"
                    )

    # Verify Shard-4 complete unique Vision evaluation rows
    sh4_doc = shard_outputs[0]
    for sh in shard_outputs:
        if sh.get("shard_id") == 4:
            sh4_doc = sh
            break
    vis_anchors_raw = sh4_doc.get("vision_anchor_results")
    vis_rows_raw = sh4_doc.get("vision_eval_rows")
    vis_unique_ids: list[str] = []
    if isinstance(vis_anchors_raw, Mapping):
        for v_repo in vis_anchors_raw:
            v_key = str(v_repo).strip()
            if not v_key:
                raise ValueError("Empty repo key in Shard-4 vision_anchor_results")
            vis_unique_ids.append(f"vision_anchor:{v_key}")
    elif vis_anchors_raw is not None:
        raise TypeError("Shard-4 vision_anchor_results must be a Mapping")

    if isinstance(vis_rows_raw, Sequence) and not isinstance(vis_rows_raw, (str, bytes)):
        for r_idx, v_row in enumerate(vis_rows_raw):
            if not isinstance(v_row, Mapping):
                raise TypeError(f"Shard-4 vision_eval_rows[{r_idx}] must be a Mapping")
            bb = str(v_row.get("backbone") or "").strip()
            ml = str(v_row.get("method_label") or "").strip()
            if not bb or not ml:
                raise ValueError(
                    f"Shard-4 vision_eval_rows[{r_idx}] missing backbone or method_label"
                )
            vis_unique_ids.append(f"vision_rega:{bb}:{ml}")
    elif vis_rows_raw is not None:
        raise TypeError("Shard-4 vision_eval_rows must be a Sequence")

    if len(set(vis_unique_ids)) != len(vis_unique_ids):
        raise ValueError("Duplicate Vision evaluation row IDs detected in Shard 4")
    if len(vis_unique_ids) != expected_vision_row_count:
        raise ValueError(
            f"Shard-4 Vision row count {len(vis_unique_ids)} != expected {expected_vision_row_count}"
        )

    ordered_arms_sha256 = hashlib.sha256(
        json.dumps(observed_ordered_arms, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "all_pre_judge_checks_passed": True,
        "canonical_5tuple_sha256": canonical_5tuple,
        "expected_n_per_subbenchmark": expected_n_per_subbenchmark,
        "n_paired_references_verified": len(merged_paired_refs),
        "n_total_items_per_arm": bundle_audit["n_total_items_per_arm"],
        "n_total_llm_arms_verified": len(observed_ordered_arms),
        "n_vision_rows_verified": len(vis_unique_ids),
        "ordered_llm_arm_ids": observed_ordered_arms,
        "ordered_llm_arm_ids_sha256": ordered_arms_sha256,
        "per_shard_llm_arm_counts": [len(x) for x in per_shard_arm_ids],
    }
