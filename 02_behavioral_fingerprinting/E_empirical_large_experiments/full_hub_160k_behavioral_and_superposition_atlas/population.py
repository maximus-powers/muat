"""Freeze the population and component partitions before fitting or scoring."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter

from behavioral_fingerprinting import CheckpointLineage, LineageDisjointSplitBuilder

from catalog import FAMILIES, ROOT, Row
from headers import digest

SPLITS = ("fit", "val", "heldout")
TOTAL = 160000


def additional(name: str) -> list[str]:
    # Some public checkpoint cards omit direct fine-tuning edges in their tags.
    pairs = {
        "qwen/qwen2-1.5b-instruct": "qwen/qwen2-1.5b",
        "allenai/olmo-2-0425-1b-instruct": "allenai/olmo-2-0425-1b",
        "allenai/olmo-2-1124-7b-instruct": "allenai/olmo-2-1124-7b",
        "qwen/qwen2-audio-7b-instruct": "qwen/qwen2-audio-7b",
        "qwen/qwen2.5-vl-3b-instruct": "qwen/qwen2.5-3b",
        "qwen/qwen2.5-vl-7b-instruct": "qwen/qwen2.5-7b",
        "deepseek-ai/deepseek-r1-distill-llama-8b": "meta-llama/llama-3.1-8b",
        "unsloth/gemma-2-2b-it": "unsloth/gemma-2-2b",
        "huggingfacetb/smolvlm-instruct": "huggingfacetb/smolvlm-base",
        "mistralai/mistral-7b-instruct-v0.2": "mistralai/mistral-7b-v0.1",
    }
    for size in ("1.5", "7", "14", "32"):
        kind = "math-" if size in ("1.5", "7") else ""
        pairs[f"deepseek-ai/deepseek-r1-distill-qwen-{size}b"] = (
            f"qwen/qwen2.5-{kind}{size}b"
        )
    if name.startswith("meta-llama/llama-3.") and name.endswith("-instruct"):
        return [name.removesuffix("-instruct")]
    return [pairs[name]] if name in pairs else []


def lineages(rows: dict[str, Row]) -> list[CheckpointLineage]:
    first: dict[str, str] = {}
    result = []
    for key, row in rows.items():
        oid = row["lfs_oid"]
        alias = first.setdefault(oid, key)
        row["clone_alias_of"] = None if key == alias else alias
        parents = tuple(sorted(set(row["parents"] + additional(key)) - {key}))
        row["edges"] = parents
        adapter = bool(row["adapter"])
        merge = not adapter and (row["merge"] or len(parents) > 1)
        result.append(
            CheckpointLineage(
                key,
                row["family"],
                oid,
                row["clone_alias_of"],
                None if not parents or adapter or merge else parents[0],
                parents if adapter else (),
                parents if merge else (),
            )
        )
    return result


def connected(rows: list[CheckpointLineage]) -> dict[str, str]:
    links: dict[str, str] = {}

    def root(key: str) -> str:
        links.setdefault(key, key)
        while key != links[key]:
            links[key] = links[links[key]]
            key = links[key]
        return key

    oids: dict[str, str] = {}
    for row in rows:
        adjacent = list(row.parents)
        if row.lfs_oid:
            adjacent.append(oids.setdefault(row.lfs_oid, row.checkpoint))
        if row.clone_alias_of:
            adjacent.append(row.clone_alias_of)
        for p in adjacent:
            a, b = sorted([root(p), root(row.checkpoint)])
            links[b] = a
    return {r.checkpoint: root(r.checkpoint) for r in rows}


def coverage(
    split: dict[str, str], views: dict[str, list[str]]
) -> dict[str, dict[str, int]]:
    return {
        s: dict(
            Counter(
                c
                for k, charts in views.items()
                if split[k] == s and len(charts) > 1
                for c in charts
            )
        )
        for s in SPLITS
    }


def partition(
    lines: list[CheckpointLineage], views: dict[str, list[str]]
) -> tuple[dict[str, str], dict[str, str], int]:
    comp = connected(lines)
    # Preserve even connections through non-live ancestors when stratifying live blocks.
    sample = [
        CheckpointLineage(
            r.checkpoint, r.family, base_model="component/" + comp[r.checkpoint]
        )
        for r in lines
        if r.checkpoint in views
    ]
    for seed in range(46, 1046):
        live = LineageDisjointSplitBuilder(seed).build(sample)
        counts = coverage(live, views)
        if all(
            counts[s].get(c, 0) >= (3 if s == "fit" else 1)
            for c in FAMILIES
            for s in SPLITS
        ):
            break
    else:
        raise ValueError("insufficient live bridge coverage")
    fixed = {comp[k]: s for k, s in live.items()}
    other = [r for r in lines if comp[r.checkpoint] not in fixed]
    split = LineageDisjointSplitBuilder(seed).build(other) if other else {}
    split.update({k: fixed[v] for k, v in comp.items() if v in fixed})
    check: dict[str, str] = {}
    for k, v in comp.items():
        if check.setdefault(v, split[k]) != split[k]:
            raise ValueError("crossing lineage")
    return split, comp, seed


def candidates() -> dict[str, Row]:
    result: dict[str, Row] = {}
    for path in sorted((ROOT / "ranges").glob("*.json.gz")):
        for r in json.loads(gzip.decompress(path.read_bytes())):
            if "failure" in r or (r["adapter"] or r["merge"]) and not r["parents"]:
                continue
            key = r["repo"].lower()
            if key in result and result[key] != r:
                raise ValueError("inconsistent survey")
            result[key] = r
    return result


def choose(views: dict[str, list[str]], total: int = TOTAL) -> dict[str, Row]:
    pins = {}
    for path in sorted((ROOT / "pins").glob("*.json")):
        r = json.loads(path.read_bytes())
        key = r["repo"].lower()
        if key not in views and r["group"] != 6:
            continue
        if not r.get("header"):
            geom = json.loads((ROOT / "binary_headers" / path.name).read_bytes())
            if geom["revision"] != r["revision"]:
                raise ValueError("geometry revision")
            r["header"] = geom["header"]
            r["parameters"] = geom["header"]["elements"]
        pins[key] = r
    if set(views) - pins.keys():
        raise ValueError("missing pin")
    remaining = candidates()
    for k in pins:
        remaining.pop(k, None)
    order = sorted(remaining, key=digest)
    excluded: set[str] = set()
    while True:
        from itertools import islice

        selected = dict(pins)
        selected.update(
            (k, remaining[k])
            for k in islice((k for k in order if k not in excluded), total - len(pins))
        )
        if len(selected) != total:
            raise ValueError("incomplete population")
        lines = lineages(selected)
        edges: dict[str, set[str]] = defaultdict(set)

        def name(k: str) -> str:
            return selected.get(k, {}).get("clone_alias_of") or k

        for line in lines:
            key = name(line.checkpoint)
            edges[key].update(name(p) for p in line.parents if name(p) != key)
        try:
            list(TopologicalSorter(edges).static_order())
        except CycleError as e:
            cycle = set(e.args[1])
            invalid = {
                k
                for k in selected
                if k not in pins
                and name(k) in cycle
                and any(
                    name(p) in cycle and name(p) != name(k)
                    for p in selected[k]["edges"]
                )
            }
            if not invalid:
                raise
            excluded.update(invalid)
            continue
        break
    (ROOT / "excluded_cycles.json").write_text(json.dumps(sorted(excluded)) + "\n")
    return selected
