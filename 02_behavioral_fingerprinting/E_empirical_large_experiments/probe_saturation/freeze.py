"""Audit reported parents and freeze the two panels before any model is loaded."""

from __future__ import annotations

import json
import re
from collections import Counter

from prompts import specification
from roster import LIMIT, TRANSFER, prelock

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    admit,
    atomic_json,
    file_hash,
    state_dir,
)

# Metadata can miss ancestry. Conservatively pool related releases and aliases.
ALIASES = {
    r"^(?:gpt-?2|openai-community/gpt2|distilbert/distilgpt2|distilgpt2|narsil/gpt2|demo-leaderboard/gpt2-demo|bekalebendong/pendo-distilgpt2-.*)$": "openai-community/gpt2",
    r"^google/(?:function)?gemma(?:-3)?-270m": "google/gemma-3-270m",
    r"^tiiuae/falcon-h1-tiny.*90m": "tiiuae/falcon-h1-tiny-90m-base",
    r"^mrkwanzaa/functionalizer-100m-github-code-python-seed": "mrkwanzaa/functionalizer",
    r"^naveensandaruwan/gpt2-reuters-scratch": "naveensandaruwan/gpt2-reuters-scratch",
    r"^samadhitalagala/gpt2-reuters-": "samadhitalagala/gpt2-reuters",
    r"^ucl-cssb/plasmidgpt": "ucl-cssb/plasmidgpt",
    r"^mogaqu1/sigmoida-loh-50m": "mogaqu1/sigmoida-loh-50m",
    r"^ollieturnbull/p-iggen": "ollieturnbull/p-iggen",
    r"^episod/tt-tnt": "episod/tt-tnt",
    r"^notyost/claudius-purus-110m": "notyost/claudius-purus-110m",
    r"^huggingfacetb/smollm2?-360m-instruct": "huggingfacetb/smollm-360m",
    r"^liquidai/lfm2(?:\.5)?-350m": "liquidai/lfm2-350m",
    r"^ibm-granite/granite-4\.0-350m": "ibm-granite/granite-4.0-350m",
}
EXTRA = r"unpacked|[-_/]qat|[-_]init$|fresh$|ggml-org|model-attribution-challenge|^vllm/|checkpoint-\d+|^inference-optimization/|demo-leaderboard"


def canonical(name):
    return next(
        (v for k, v in ALIASES.items() if re.search(k, name.casefold())),
        name.casefold(),
    )


def audit(rows):
    primary = rows[:200]
    if (
        len(rows) != 260
        or len({x["files"]["model.safetensors"]["sha256"] for x in rows}) != 260
        or len({x["repo_id"] for x in rows}) != 260
        or len({x["parent_lineage_id"] for x in primary}) < 120
        or len({x["model_type"] for x in primary}) < 8
        or max(Counter(x["parent_lineage_id"] for x in rows).values()) > 8
        or sum(x["expected_bytes"] for x in primary) > TRANSFER
    ):
        raise ValueError("Invalid roster coverage")
    families = {}
    for i, x in enumerate(rows):
        parent = x["parent_lineage_id"]
        if (
            families.setdefault(parent, x["model_type"]) != x["model_type"]
            or not 10_000_000 <= x["parameters"] <= 500_000_000
            or not sum(v["size"] for v in x["files"].values())
            == x["expected_bytes"]
            <= LIMIT
            or x["role"] != ("primary" if i < 200 else "reserve")
            or not re.fullmatch("[a-f0-9]{40}", x["revision_sha"])
        ):
            raise ValueError("Invalid roster entry")


def main():
    state = state_dir()
    admit(16 * MIB)
    dest = state / "roster_prelock.json"
    if dest.exists() or (state / "prompt_bank.json").exists():
        raise FileExistsError("Already locked")
    source = state / "roster_filtered.json"
    if (
        file_hash(source)
        != "98d4fadab50faab3248c3625ef09ecee151c5fc6686d9b94ca1d0537dee31e35"
    ):
        raise ValueError("Candidate list changed")
    data = json.loads(source.read_text())
    counts = Counter()
    kept = []
    skipped = Counter()
    for row in data["entries"]:
        name = canonical(row["parent_lineage_id"])
        if re.search(EXTRA, row["repo_id"], re.IGNORECASE):
            skipped["extra_exclusion"] += 1
        elif counts[name] >= 8:
            skipped["lineage_cap"] += 1
        else:
            counts[name] += 1
            kept.append(
                dict(
                    row,
                    parent_lineage_id=name,
                    role="primary" if len(kept) < 200 else "reserve",
                )
            )
    seen = {r["repo_id"] for r in data["entries"]}
    pool = json.loads((state / "eligible_filtered.json").read_text())
    candidates = [
        dict(r, parent_lineage_id=canonical(r["parent_lineage_id"]))
        for r in pool
        if r["repo_id"] not in seen
        and not re.search(EXTRA, r["repo_id"], re.IGNORECASE)
    ]
    rows = prelock(candidates, tuple(kept))
    audit(rows)
    data["entries"] = rows
    data["metadata_rules"].update(
        aliases=ALIASES,
        additional_name_exclusion=EXTRA,
        additional_rejections=dict(skipped),
        source_sha256=file_hash(source),
        limitation="Public metadata cannot certify training or identify every undeclared parent. Verify actual tensor digests on load.",
    )
    data["prompt_sha256"] = atomic_json(
        state / "prompt_bank.json", dict(specification(), protocol_v2_sha256=PROTOCOL)
    )
    print(
        "locked",
        atomic_json(dest, data),
        data["prompt_sha256"],
        len(kept),
        len(rows),
        sum(r["expected_bytes"] for r in rows[:200]),
        max(r["expected_bytes"] for r in rows),
    )


if __name__ == "__main__":
    main()
