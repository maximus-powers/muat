"""Prompt hygiene, lineage-held-out splits and stratified sampling.

Standard library only.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_WS = re.compile(r"\s+")
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")

# Official repos that must stay in the training pool (specialist teachers).
PINNED_TRAIN = frozenset(
    {
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "Qwen/Qwen2.5-Math-1.5B-Instruct",
    }
)


def normalize_prompt(text: str) -> str:
    """NFKC, casefold, collapse whitespace, strip edge punctuation."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _WS.sub(" ", text).strip()
    return _EDGE_PUNCT.sub("", text)


def prompt_digest(text: str, *, normalized: bool = True) -> str:
    body = normalize_prompt(text) if normalized else text
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def assert_disjoint(named_sets: Mapping[str, Iterable[str]]) -> dict[str, int]:
    """Raise if any two named prompt sets share an exact or normalized prompt.

    Returns the size of every set on success.
    """
    exact: dict[str, str] = {}
    norm: dict[str, str] = {}
    sizes: dict[str, int] = {}
    clashes: list[str] = []
    for name, prompts in named_sets.items():
        own_exact: set[str] = set()
        own_norm: set[str] = set()
        for prompt in prompts:
            e = prompt_digest(prompt, normalized=False)
            n = prompt_digest(prompt)
            for digest, seen, own, kind in (
                (e, exact, own_exact, "exact"),
                (n, norm, own_norm, "normalized"),
            ):
                other = seen.get(digest)
                if other is not None and other != name:
                    clashes.append(f"{kind}:{other}<->{name}:{digest[:12]}")
                if digest not in own:
                    own.add(digest)
                    seen.setdefault(digest, name)
        sizes[name] = len(own_exact)
    if clashes:
        raise ValueError(f"prompt sets overlap ({len(clashes)}): {clashes[:5]}")
    return sizes


def lineage_group(repo_id: str) -> str:
    """Namespace for community repos; model family for official Qwen repos."""
    owner, _, name = repo_id.partition("/")
    if owner != "Qwen":
        return owner.lower()
    lowered = name.lower()
    for family in ("coder", "math"):
        if family in lowered:
            return f"qwen-{family}"
    return "qwen-general"


def _unit_hash(text: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{text}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


MIN_VAL_GROUPS = 7
MIN_TEST_GROUPS = 6
MIN_TRAIN_GROUPS = 10


def assign_lineage_splits(
    repo_ids: Sequence[str],
    *,
    anchor: str,
    n_val_groups: int = MIN_VAL_GROUPS,
    n_test_groups: int = MIN_TEST_GROUPS,
    min_train_groups: int = MIN_TRAIN_GROUPS,
    seed: int = 0,
) -> dict[str, str]:
    """Assign whole lineage groups to train, val or test.

    The anchor is excluded. Splits are counted in independent lineage groups,
    not checkpoints: the validation permutation test runs over groups, and
    `G!` must exceed `1 / 0.01` with margin (`7! = 5040`). Pinned specialists
    and every multi-member group go to train, so no single group dominates
    val or test. The remaining singleton groups are ordered by a seeded hash;
    the first `n_val_groups` go to val, the next `n_test_groups` to test and
    the rest to train. Raises if train would keep fewer than
    `min_train_groups` groups.
    """
    groups: dict[str, list[str]] = {}
    for rid in repo_ids:
        if rid != anchor:
            groups.setdefault(lineage_group(rid), []).append(rid)
    pinned = {lineage_group(r) for r in PINNED_TRAIN if r in repo_ids}
    forced = pinned | {g for g, members in groups.items() if len(members) > 1}
    free = sorted((g for g in groups if g not in forced),
                  key=lambda g: (_unit_hash(g, seed), g))
    if len(free) < n_val_groups + n_test_groups:
        raise ValueError(
            f"{len(free)} singleton lineage groups < {n_val_groups} val + "
            f"{n_test_groups} test"
        )
    split_of_group = dict.fromkeys(forced, "train")
    for k, grp in enumerate(free):
        if k < n_val_groups:
            split_of_group[grp] = "val"
        elif k < n_val_groups + n_test_groups:
            split_of_group[grp] = "test"
        else:
            split_of_group[grp] = "train"
    n_train = sum(1 for s in split_of_group.values() if s == "train")
    if n_train < min_train_groups:
        raise ValueError(f"only {n_train} train lineage groups < {min_train_groups}")
    return {rid: split_of_group[g] for g, members in groups.items() for rid in members}


def split_group_counts(
    split_of: Mapping[str, str], keep: Iterable[str] | None = None
) -> dict[str, int]:
    """Distinct lineage groups per split, optionally over surviving repos only."""
    kept = set(split_of) if keep is None else set(keep) & set(split_of)
    out: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for rid in kept:
        out[split_of[rid]].add(lineage_group(rid))
    return {s: len(v) for s, v in out.items()}


def require_group_floors(
    counts: Mapping[str, int], *, val: int = 6, test: int = 5, train: int = 2
) -> None:
    """Fail closed when screening leaves too few independent groups."""
    short = {
        s: (counts.get(s, 0), need)
        for s, need in (("val", val), ("test", test), ("train", train))
        if counts.get(s, 0) < need
    }
    if short:
        raise RuntimeError(f"too few lineage groups after screening: {short}")


def allocate_largest_remainder(weights: Mapping[str, float], k: int) -> dict[str, int]:
    """Integer counts summing to `k`, proportional to non-negative weights."""
    total = sum(weights.values())
    if total <= 0 or k < 0:
        raise ValueError("weights must have positive sum and k must be >= 0")
    raw = {d: k * w / total for d, w in weights.items()}
    counts = {d: int(v) for d, v in raw.items()}
    order = sorted(raw, key=lambda d: (-(raw[d] - counts[d]), d))
    for d in order[: k - sum(counts.values())]:
        counts[d] += 1
    return counts


def stratified_sample(
    items_by_domain: Mapping[str, Sequence[Any]],
    weights: Mapping[str, float],
    k: int,
    *,
    seed: int = 0,
) -> list[tuple[str, Any]]:
    """Draw `k` items across domains in proportion to `weights`.

    Each domain is sampled without replacement from its own pool; pools are
    never concatenated and sliced.
    """
    counts = allocate_largest_remainder(weights, k)
    rng = random.Random(seed)
    out: list[tuple[str, Any]] = []
    for domain in sorted(counts):
        pool = list(items_by_domain.get(domain, ()))
        if counts[domain] > len(pool):
            raise ValueError(
                f"domain {domain} needs {counts[domain]} items, has {len(pool)}"
            )
        out += [(domain, x) for x in rng.sample(pool, counts[domain])]
    return out


def stem_digest(text: str) -> str:
    """SHA-256 of the case-folded alphanumeric characters of a problem stem.

    Wrapper-agnostic: punctuation, whitespace and markup differences between
    prompt templates do not change the digest.
    """
    body = "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if c.isalnum())
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def item_stem(item: Mapping[str, Any]) -> str:
    return str(item.get("stem") or item["prompt"])


def dedup_against_exposed(
    items: Sequence[Mapping[str, Any]],
    exposed_ids: Iterable[str],
    exposed_digests: Iterable[str] = (),
) -> tuple[list[Mapping[str, Any]], int]:
    """Drop items whose id, prompt digest or problem-stem digest was exposed."""
    ids = set(exposed_ids)
    digests = set(exposed_digests)
    kept = [
        it
        for it in items
        if it["item_id"] not in ids
        and prompt_digest(str(it["prompt"])) not in digests
        and stem_digest(item_stem(it)) not in digests
    ]
    return kept, len(items) - len(kept)


def clean_pool(
    rows: Iterable[Mapping[str, Any]],
    blocked_prompts: set[str],
    blocked_stems: set[str],
) -> list[dict[str, Any]]:
    """Drop rows whose rendered prompt or unwrapped stem is already blocked."""
    out: list[dict[str, Any]] = []
    for row in rows:
        pd = prompt_digest(str(row["prompt"]))
        sd = stem_digest(item_stem(row))
        if pd not in blocked_prompts and sd not in blocked_stems:
            blocked_prompts.add(pd)
            blocked_stems.add(sd)
            out.append(dict(row))
    return out


def assert_stem_disjoint(
    named_items: Mapping[str, Iterable[Mapping[str, Any]]]
) -> None:
    """Raise if any two named item sets share a wrapper-agnostic stem digest."""
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for name, items in named_items.items():
        own: set[str] = set()
        for item in items:
            sd = stem_digest(item_stem(item))
            other = seen.get(sd)
            if other is not None and other != name:
                clashes.append(f"stem:{other}<->{name}:{sd[:12]}")
            if sd not in own:
                own.add(sd)
                seen.setdefault(sd, name)
    if clashes:
        raise ValueError(f"stem sets overlap ({len(clashes)}): {clashes[:5]}")
