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


def assign_lineage_splits(
    repo_ids: Sequence[str],
    *,
    anchor: str,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> dict[str, str]:
    """Assign whole lineage groups to train, val or test.

    The anchor is excluded. Pinned specialists and their whole group go to
    train. Remaining groups are ordered by a seeded hash and filled greedily
    towards the target checkpoint fractions, so every group lands in exactly
    one split.
    """
    groups: dict[str, list[str]] = {}
    for rid in repo_ids:
        if rid != anchor:
            groups.setdefault(lineage_group(rid), []).append(rid)
    pinned = {lineage_group(r) for r in PINNED_TRAIN if r in repo_ids}
    total = sum(len(v) for v in groups.values())
    target = {
        "train": fractions[0] * total,
        "val": fractions[1] * total,
        "test": fractions[2] * total,
    }
    filled = {"train": 0, "val": 0, "test": 0}
    out: dict[str, str] = {}
    for grp in sorted(pinned):
        for rid in groups[grp]:
            out[rid] = "train"
        filled["train"] += len(groups[grp])
    rest = sorted(
        (g for g in groups if g not in pinned), key=lambda g: _unit_hash(g, seed)
    )
    for grp in rest:
        split = max(target, key=lambda s: (target[s] - filled[s], s == "train"))
        for rid in groups[grp]:
            out[rid] = split
        filled[split] += len(groups[grp])
    return out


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


def dedup_against_exposed(
    items: Sequence[Mapping[str, Any]],
    exposed_ids: Iterable[str],
    exposed_prompt_digests: Iterable[str] = (),
) -> tuple[list[Mapping[str, Any]], int]:
    """Drop items whose `item_id` or normalized prompt digest was exposed."""
    ids = set(exposed_ids)
    digests = set(exposed_prompt_digests)
    kept = [
        it
        for it in items
        if it["item_id"] not in ids and prompt_digest(str(it["prompt"])) not in digests
    ]
    return kept, len(items) - len(kept)
