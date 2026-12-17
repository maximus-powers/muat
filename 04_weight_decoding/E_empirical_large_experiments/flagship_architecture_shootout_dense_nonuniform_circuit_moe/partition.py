"""Seeded, outcome-blind sampling with a global cross-panel exclusion set."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from banks import TARGETS, pools, read, sha
from instances import strip
from screen import features, tokenizers
from weights import ROOT

BBH = (
    "causal_judgement",
    "disambiguation_qa",
    "movie_recommendation",
    "ruin_names",
    "snarks",
    "sports_understanding",
)
AIME = ("aime24", "aime25")


def split() -> dict[str, Any]:
    data = pools()
    if (
        sha(json.dumps([t for rows in data.values() for _, t in rows]))
        != read("screen.json")["corpus_sha256"]
    ):
        raise ValueError("Unscreened question inventory")
    vectors, mapping, _, identity = torch.load(ROOT / "encoded.pt", weights_only=True)
    if identity != sha((ROOT / "texts.json").read_text()):
        raise ValueError("Unexpected semantic screen")
    tok = tokenizers()
    offsets = {}
    offset = 0
    for task, pool in data.items():
        offsets[task] = offset
        offset += len(pool)
    canaries = read("renames.json")
    base = {sha(text) for _, text in data["math_500"]}
    rng = random.Random(452026)
    selected: dict[str, dict[str, list[int]]] = {}
    strata: dict[str, dict[str, list[int]]] = {}
    # Repeated contest answer formats form large connected components.
    # Keep those components together and draw open items from isolated nodes.
    contest = {
        (k, i): set(features(tok, strip(k, g, t)))
        for k in AIME
        for i, (g, t) in enumerate(data[k])
    }
    reserved = set()
    for key, nodes in contest.items():
        if any(
            not nodes.isdisjoint(other) for pos, other in contest.items() if pos != key
        ):
            reserved.add(key)
    print("contest groups", sorted(reserved))
    for task, rows in data.items():
        groups: dict[str, list[int]] = defaultdict(list)
        for i, (label, text) in enumerate(rows):
            if i == canaries[task][0] or (task == "minerva_math" and sha(text) in base):
                continue
            if task == "leaderboard_bbh" and label not in BBH:
                continue
            groups[label].append(i)
        strata[task] = groups
        ids = []
        for group in groups.values():
            rng.shuffle(group)
            if task == "bigcodebench":
                group[:] = [i for i in group if i not in {12, 22, 29, 62, 80, 88, 132}]
            n = (
                9
                if task in AIME
                else (
                    4
                    if task == "leaderboard_bbh"
                    else (21 if task == "minerva_math" else 24) // len(groups)
                )
            )
            if task in AIME:
                required = [16, 1, 15] if task == "aime25" else []
                open_ids = required + [i for i in group if (task, i) not in reserved]
            else:
                open_ids = []
                for i in group:
                    f = set(features(tok, strip(task, *rows[i])))
                    if all(f.isdisjoint(nodes) for nodes in contest.values()):
                        open_ids.append(i)
                    if len(open_ids) == n:
                        break
            if len(open_ids) < n:
                raise ValueError(f"Not enough open items in {task}")
            ids.extend(open_ids[:n])
        if task in AIME:
            ids.append(canaries[task][0])
        selected[task] = {"open": sorted(ids), "heldout": []}
    exposed = set()
    reference = []
    for task, panels in selected.items():
        for idx in set(panels["open"]) | {canaries[task][0]}:
            reference.append(set(features(tok, strip(task, *data[task][idx]))))
            exposed.add(offsets[task] + idx)
    anchors = vectors[torch.isin(mapping, torch.tensor(sorted(exposed)))]
    maxima = torch.full((offset,), -1.0)
    for block, ids_chunk in zip(vectors.split(1024), mapping.split(1024), strict=True):
        maxima.scatter_reduce_(0, ids_chunk, (block @ anchors.T).amax(dim=1), "amax")
    audit = {}
    for task, panels in selected.items():
        groups = strata[task]
        per_group = TARGETS[task] // len(groups)
        for name, items in groups.items():
            accepted = []
            for idx in items:
                pos = offsets[task] + idx
                if pos in exposed or not -1.0001 <= maxima[pos] < 0.85:
                    continue
                current = set(features(tok, strip(task, *data[task][idx])))
                if all(
                    4 * len(current.intersection(other)) < min(len(current), len(other))
                    for other in reference
                ):
                    accepted.append(idx)
                if len(accepted) == per_group:
                    break
            if len(accepted) != per_group:
                raise ValueError(
                    f"Insufficient clean instances: {task} {name} {len(accepted)}/{per_group}"
                )
            panels["heldout"].extend(accepted)
        panels["heldout"].sort()
        if len(panels["heldout"]) != TARGETS[task]:
            raise ValueError(task)
        audit[task] = {
            "total": len(data[task]),
            "max_cosine": max(
                float(maxima[offsets[task] + i]) for i in panels["heldout"]
            ),
            "prompt_sha256": sha(json.dumps(data[task])),
        }
        print(
            task, len(panels["open"]), len(panels["heldout"]), audit[task]["max_cosine"]
        )
    return {"panels": selected, "audit": audit}


if __name__ == "__main__":
    Path("split.json").write_text(json.dumps(split(), indent=2, sort_keys=True) + "\n")
