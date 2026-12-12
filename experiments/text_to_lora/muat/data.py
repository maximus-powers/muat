"""Split hygiene, SNI distinct-input grouping, and source registry loaders.

Implements:
- Loading and validation of `splits/lots_of_loras_490.json` (preserving
  Sakana's published 479/11 split unfiltered alongside the separately labeled
  family-disjoint decontaminated split).
- Loading and validation of `splits/multi_domain_sources.json` (32 disjoint
  source families across 4 pillars + 4 disjoint probe sources).
- Distinct normalized-input grouping for Super-NaturalInstructions (SNI) tasks
  (`>= 96` distinct normalized inputs per task -> 84 fit + 8 support + 4 dev).
- Union-Find connected-component closure across BOTH upstream source aliases
  and content/n-gram overlaps before assigning train / val / held-out splits.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PILLARS: tuple[str, ...] = (
    "coding",
    "science_math",
    "general_knowledge",
    "knowledge_work_if",
)
SOURCE_REQUIRED_FIELDS: tuple[str, ...] = (
    "dataset_id",
    "config",
    "split",
    "prompt_field",
    "response_field",
    "revision",
)
FORBIDDEN_MULTI_DOMAIN_GROUPS: frozenset[str] = frozenset(
    {
        "mmmlu",
        "openbookqa",
        "winogrande",
        "swag",
        "essential_terms_science",
        "miscellaneous_science_qa",
        "winograd_wsc",
        "mwsc",
        "winomt",
    }
)

_WORD_RE = re.compile(r"[a-z0-9_]+")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SPLITS_DIR = Path(__file__).resolve().parent.parent / "splits"


def normalize_text(text: str) -> str:
    """Lowercase alphanumeric/underscore word normalization for deduplication."""
    return " ".join(_WORD_RE.findall(text.lower()))


def sha256_text(text: str) -> str:
    """UTF-8 SHA-256 hex digest."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hashed_ngrams(tokens: Sequence[str], n: int) -> frozenset[str]:
    """Return SHA-256 digests of all contiguous `n`-grams."""
    if len(tokens) < n:
        return frozenset()
    return frozenset(
        hashlib.sha256("\x1f".join(tokens[i : i + n]).encode("utf-8")).hexdigest()
        for i in range(len(tokens) - n + 1)
    )


def assert_normalized_prompt_disjointness(
    splits_by_name: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Assert zero normalized-prompt overlap across every pair of splits."""
    norm_sets: dict[str, set[str]] = {}
    for name, prompts in splits_by_name.items():
        norm_sets[name] = {
            sha256_text(normalize_text(str(p))) for p in prompts if str(p).strip()
        }
    names = sorted(norm_sets)
    collisions: list[str] = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = norm_sets[left] & norm_sets[right]
            if overlap:
                collisions.append(f"{left}<->{right}:{len(overlap)}")
    if collisions:
        raise ValueError(
            f"Normalized-prompt overlap across splits: {', '.join(collisions)}"
        )
    return {
        "disjoint": True,
        "split_counts": {k: len(v) for k, v in sorted(norm_sets.items())},
    }


def group_sni_task_examples_by_distinct_input(
    rows: Iterable[Mapping[str, Any]],
    *,
    n_fit: int = 84,
    n_support: int = 8,
    n_dev: int = 4,
    input_key: str = "inputs",
    target_key: str = "targets",
) -> dict[str, Any] | None:
    """Group SNI rows by distinct normalized input before splitting fit/support/dev.

    Many SNI tasks repeat the identical `input` across multiple rows with
    different valid outputs. Keeping every duplicate input inside one group
    guarantees zero normalized-input overlap across `fit`, `support`, and `dev`.
    Returns `None` if fewer than `n_fit + n_support + n_dev` distinct inputs
    exist so the caller can deterministically skip/replace the task.
    """
    needed = int(n_fit) + int(n_support) + int(n_dev)
    groups: dict[str, list[dict[str, str]]] = {}
    group_order: list[str] = []

    for row in rows:
        inp = str(row.get(input_key) or "").strip()
        tgt = row.get(target_key)
        tgt_s = str(tgt[0] if isinstance(tgt, list) and tgt else tgt or "").strip()
        if not inp or not tgt_s:
            continue
        key = sha256_text(normalize_text(inp))
        if key not in groups:
            if len(group_order) >= needed:
                continue
            groups[key] = []
            group_order.append(key)
        groups[key].append({"input": inp, "target": tgt_s})

    if len(group_order) < needed:
        return None

    def _first_examples(keys: Sequence[str]) -> list[dict[str, str]]:
        return [groups[k][0] for k in keys]

    fit_keys = group_order[:n_fit]
    support_keys = group_order[n_fit : n_fit + n_support]
    dev_keys = group_order[n_fit + n_support : needed]

    fit_ex = _first_examples(fit_keys)
    support_ex = _first_examples(support_keys)
    dev_ex = _first_examples(dev_keys)
    assert_normalized_prompt_disjointness(
        {
            "fit": [x["input"] for x in fit_ex],
            "support": [x["input"] for x in support_ex],
            "dev": [x["input"] for x in dev_ex],
        }
    )
    return {
        "fit": fit_ex,
        "support": support_ex,
        "dev": dev_ex,
        "n_distinct_inputs": len(group_order),
    }


def select_sni_tasks_with_distinct_inputs(
    rows_by_task: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    target_n_tasks: int,
    n_fit: int = 84,
    n_support: int = 8,
    n_dev: int = 4,
) -> dict[str, Any]:
    """Deterministically collect `target_n_tasks` tasks with `>= 96` distinct inputs."""
    selected: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    for task_id in sorted(rows_by_task):
        if len(selected) >= target_n_tasks:
            break
        grouped = group_sni_task_examples_by_distinct_input(
            rows_by_task[task_id],
            n_fit=n_fit,
            n_support=n_support,
            n_dev=n_dev,
        )
        if grouped is None:
            skipped.append(task_id)
            continue
        selected[task_id] = grouped
    if len(selected) < target_n_tasks:
        raise RuntimeError(
            f"Only {len(selected)} < {target_n_tasks} SNI tasks met distinct-input "
            f"threshold (skipped={len(skipped)})."
        )
    return {"tasks": selected, "skipped_tasks": skipped}


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


@dataclass(frozen=True)
class TaskContentRecord:
    """Task metadata and sample texts used for connected-component splitting."""

    task_id: str
    source_group_id: str
    texts: tuple[str, ...]


def assert_zero_cross_split_overlap(
    records_by_id: Mapping[str, TaskContentRecord],
    splits: Mapping[str, Sequence[str]],
    *,
    ngram_n: int = 13,
) -> dict[str, Any]:
    """Fail closed if any normalized text or `ngram_n`-gram crosses splits."""
    norm_by_split: dict[str, set[str]] = {}
    ng_by_split: dict[str, set[str]] = {}
    for split_name, tids in splits.items():
        norms: set[str] = set()
        ngs: set[str] = set()
        for tid in tids:
            for txt in records_by_id[tid].texts:
                norm = normalize_text(txt)
                if not norm:
                    continue
                norms.add(sha256_text(norm))
                ngs |= hashed_ngrams(norm.split(), ngram_n)
        norm_by_split[split_name] = norms
        ng_by_split[split_name] = ngs

    names = sorted(splits)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            norm_hit = norm_by_split[left] & norm_by_split[right]
            ng_hit = ng_by_split[left] & ng_by_split[right]
            if norm_hit or ng_hit:
                raise ValueError(
                    f"Cross-split content overlap {left}<->{right}: "
                    f"norm_hits={len(norm_hit)}, ngram{ngram_n}_hits={len(ng_hit)}"
                )
    return {"cross_split_norm_overlaps": 0, "cross_split_ngram_overlaps": 0}


def build_connected_component_split(
    records: Sequence[TaskContentRecord],
    *,
    source_aliases: Mapping[str, Sequence[str]] = (),
    val_fraction: float = 0.15,
    heldout_fraction: float = 0.15,
    ngram_n: int = 13,
    seed: str = "muat_connected_split",
) -> dict[str, Any]:
    """Union upstream aliases AND shared input/n-gram overlaps before splitting.

    Assigns whole connected components atomically to `train`, `val`, and
    `held_out`, then verifies zero cross-split normalized or n-gram overlap.
    """
    by_id = {r.task_id: r for r in records}
    if len(by_id) != len(records) or len(records) < 3:
        raise ValueError("Need >= 3 unique TaskContentRecord entries.")

    uf = _UnionFind(by_id)
    # 1. Union tasks sharing canonical source group or derivative aliases.
    by_group: dict[str, list[str]] = {}
    for rec in records:
        by_group.setdefault(rec.source_group_id, []).append(rec.task_id)
    for tids in by_group.values():
        for tid in tids[1:]:
            uf.union(tids[0], tid)
    if isinstance(source_aliases, Mapping):
        for src, targets in source_aliases.items():
            src_tids = by_group.get(src, [])
            for tgt in targets:
                tgt_tids = by_group.get(tgt, [])
                if src_tids and tgt_tids:
                    uf.union(src_tids[0], tgt_tids[0])

    # 2. Union any pair of tasks sharing a normalized text or 13-gram.
    norm_owner: dict[str, str] = {}
    ng_owner: dict[str, str] = {}
    for rec in records:
        for txt in rec.texts:
            norm = normalize_text(txt)
            if not norm:
                continue
            nh = sha256_text(norm)
            if nh in norm_owner:
                uf.union(norm_owner[nh], rec.task_id)
            else:
                norm_owner[nh] = rec.task_id
            for gh in hashed_ngrams(norm.split(), ngram_n):
                if gh in ng_owner:
                    uf.union(ng_owner[gh], rec.task_id)
                else:
                    ng_owner[gh] = rec.task_id

    comps: dict[str, list[str]] = {}
    for tid in sorted(by_id):
        comps.setdefault(uf.find(tid), []).append(tid)

    ordered_roots = sorted(
        comps, key=lambda r: sha256_text(f"{seed}:{r}")
    )
    if len(ordered_roots) < 3:
        raise ValueError(
            f"Only {len(ordered_roots)} connected components (< 3); cannot form "
            "disjoint train/val/held_out splits."
        )
    n_comp = len(ordered_roots)
    n_val = max(1, round(n_comp * val_fraction))
    n_held = max(1, round(n_comp * heldout_fraction))
    if n_val + n_held >= n_comp:
        n_val = 1
        n_held = 1

    val_roots = ordered_roots[:n_val]
    held_roots = ordered_roots[n_val : n_val + n_held]
    train_roots = ordered_roots[n_val + n_held :]

    splits = {
        "train": sorted(t for r in train_roots for t in comps[r]),
        "val": sorted(t for r in val_roots for t in comps[r]),
        "held_out": sorted(t for r in held_roots for t in comps[r]),
    }
    audit = assert_zero_cross_split_overlap(by_id, splits, ngram_n=ngram_n)
    return {
        "n_components": n_comp,
        "splits": splits,
        "audit": audit,
    }


def load_lots_of_loras_split(
    path: Path | None = None,
) -> dict[str, Any]:
    """Load and validate `splits/lots_of_loras_490.json`."""
    target = path or (_SPLITS_DIR / "lots_of_loras_490.json")
    doc = json.loads(target.read_text(encoding="utf-8"))
    published = doc["published_split"]
    train_ids = published["train_task_ids"]
    val_ids = published["unseen_val_task_ids"]
    if len(train_ids) != 479 or len(val_ids) != 11:
        raise ValueError(
            f"Expected 479 train / 11 unseen val tasks, got "
            f"{len(train_ids)} / {len(val_ids)}."
        )
    if set(train_ids) & set(val_ids):
        raise ValueError("Published train and unseen val task IDs overlap.")
    if len(doc["adapters"]) != 490:
        raise ValueError(f"Expected 490 adapters, got {len(doc['adapters'])}.")
    clean = doc["family_disjoint_clean_split"]
    if clean["cross_split_family_overlap_count"] != 0:
        raise ValueError("Clean family-disjoint split has non-zero family overlap.")
    return doc


def validate_multi_domain_sources(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of `splits/multi_domain_sources.json`."""
    families = list(doc.get("families") or [])
    if len(families) != 32:
        raise ValueError(f"Expected 32 families (8 x 4), got {len(families)}.")
    ids = [str(f.get("family_id")) for f in families]
    groups = [str(f.get("source_group_id")) for f in families]
    if len(set(ids)) != len(ids) or len(set(groups)) != len(groups):
        raise ValueError("family_id and source_group_id must be unique.")

    per_pillar: dict[str, int] = {p: 0 for p in PILLARS}
    for fam in families:
        pillar = str(fam.get("pillar"))
        if pillar not in per_pillar:
            raise ValueError(f"Unknown pillar {pillar!r} in {fam.get('family_id')}")
        per_pillar[pillar] += 1
        grp = str(fam.get("source_group_id"))
        if grp in FORBIDDEN_MULTI_DOMAIN_GROUPS:
            raise ValueError(f"Forbidden benchmark-linked source group: {grp!r}")
        for key in SOURCE_REQUIRED_FIELDS:
            if key not in fam:
                raise ValueError(f"{fam.get('family_id')} missing required key {key!r}")
        if str(fam["split"]).lower() in ("test", "eval"):
            raise ValueError(f"{fam['family_id']} uses a test/eval split.")
        if bool(fam.get("gated", False)):
            raise ValueError(f"{fam['family_id']} is gated.")
        if not _SHA40_RE.fullmatch(str(fam["revision"])):
            raise ValueError(f"{fam['family_id']} has unpinned revision.")

    if any(count != 8 for count in per_pillar.values()):
        raise ValueError(f"Expected 8 families per pillar, got {per_pillar}.")

    probes = dict(doc.get("probe_sources") or {})
    if set(probes) != set(PILLARS):
        raise ValueError("probe_sources must cover all 4 pillars.")
    probe_groups: set[str] = set()
    for pillar, src in probes.items():
        for key in SOURCE_REQUIRED_FIELDS:
            if key not in src:
                raise ValueError(f"probe_sources[{pillar}] missing key {key!r}")
        if str(src["split"]).lower() in ("test", "eval"):
            raise ValueError(f"probe_sources[{pillar}] uses a test/eval split.")
        if bool(src.get("gated", False)):
            raise ValueError(f"probe_sources[{pillar}] is gated.")
        if not _SHA40_RE.fullmatch(str(src["revision"])):
            raise ValueError(f"probe_sources[{pillar}] has unpinned revision.")
        pgrp = str(src.get("source_group_id") or "")
        if pgrp in set(groups) or pgrp in FORBIDDEN_MULTI_DOMAIN_GROUPS:
            raise ValueError(f"probe_sources[{pillar}] overlaps forbidden/train group.")
        probe_groups.add(pgrp)

    return {
        "n_families": len(families),
        "families_per_pillar": per_pillar,
        "n_packs": 8,
        "n_probe_sources": len(probes),
        "probe_groups_disjoint": len(probe_groups) == len(PILLARS),
    }


def load_multi_domain_sources(path: Path | None = None) -> dict[str, Any]:
    """Load and validate `splits/multi_domain_sources.json`."""
    target = path or (_SPLITS_DIR / "multi_domain_sources.json")
    doc = json.loads(target.read_text(encoding="utf-8"))
    validate_multi_domain_sources(doc)
    return doc


REQUIRED_QUARANTINE_BUCKETS: tuple[str, ...] = (
    "upstream_replication_exposed",
    "prior_exposed",
    "probe",
    "fit",
    "dev",
)


def build_one_way_text_digests(texts: Iterable[str]) -> dict[str, list[str]]:
    """Build one-way raw/normalized/8-gram/13-gram SHA-256 digest sets."""
    raw_set: set[str] = set()
    norm_set: set[str] = set()
    g8_set: set[str] = set()
    g13_set: set[str] = set()
    for text in texts:
        raw_set.add(sha256_text(text))
        norm = normalize_text(text)
        norm_set.add(sha256_text(norm))
        toks = norm.split()
        g8_set |= hashed_ngrams(toks, 8)
        g13_set |= hashed_ngrams(toks, 13)
    return {
        "raw_sha256": sorted(raw_set),
        "norm_sha256": sorted(norm_set),
        "ngram8_sha256": sorted(g8_set),
        "ngram13_sha256": sorted(g13_set),
    }


def deduplicate_confirmatory_panel(
    candidates: Sequence[Mapping[str, Any]],
    exclusion_digests: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    coding_benchmarks: Sequence[str] = ("LiveCodeBench", "HumanEval", "MBPP"),
) -> dict[str, Any]:
    """Filter generalist confirmatory items against all quarantined digest sets.

    Mandatory exclusion buckets include `upstream_replication_exposed` (items
    evaluated during Sakana's 10-benchmark replication), `prior_exposed`,
    `probe`, `fit`, and `dev`, plus intra-panel normalized duplicates.
    """
    missing = [b for b in REQUIRED_QUARANTINE_BUCKETS if b not in exclusion_digests]
    if missing:
        raise ValueError(f"Missing mandatory quarantine buckets: {missing}")

    sets = {
        name: {k: frozenset(str(x) for x in vals) for k, vals in bucket.items()}
        for name, bucket in exclusion_digests.items()
    }
    coding = set(coding_benchmarks)
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    seen_norm: dict[str, str] = {}
    seen_ids: set[str] = set()
    per_bucket_hits = {name: 0 for name in sorted(sets)}

    for cand in candidates:
        item_id = str(cand["item_id"])
        if item_id in seen_ids:
            raise ValueError(f"Duplicate item_id {item_id!r} in candidate panel.")
        seen_ids.add(item_id)
        text = str(cand["text"])
        raw_h = sha256_text(text)
        norm = normalize_text(text)
        norm_h = sha256_text(norm)
        toks = norm.split()
        g8 = hashed_ngrams(toks, 8)
        g13 = hashed_ngrams(toks, 13)

        reasons: list[str] = []
        for name in sorted(sets):
            bset = sets[name]
            hit = False
            if raw_h in bset.get("raw_sha256", frozenset()):
                reasons.append(f"raw_sha256:{name}")
                hit = True
            if norm_h in bset.get("norm_sha256", frozenset()):
                reasons.append(f"norm_sha256:{name}")
                hit = True
            if g13 & bset.get("ngram13_sha256", frozenset()):
                reasons.append(f"ngram13:{name}")
                hit = True
            if str(cand.get("sub_benchmark", "")) in coding and (
                g8 & bset.get("ngram8_sha256", frozenset())
            ):
                reasons.append(f"ngram8_coding:{name}")
                hit = True
            if hit:
                per_bucket_hits[name] += 1

        if norm_h in seen_norm:
            reasons.append(f"intra_panel_duplicate:{seen_norm[norm_h]}")
        if reasons:
            dropped.append({"item_id": item_id, "reasons": reasons})
            continue
        seen_norm[norm_h] = item_id
        kept.append(item_id)

    return {
        "kept_item_ids": kept,
        "dropped": dropped,
        "n_candidates": len(candidates),
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "per_bucket_hits": per_bucket_hits,
    }
