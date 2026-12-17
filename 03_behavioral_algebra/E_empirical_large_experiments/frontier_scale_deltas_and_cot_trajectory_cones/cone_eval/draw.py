"""Draw new benchmark panels using question text alone."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from functools import cache
from pathlib import Path

from behavioral_fingerprinting.decontamination import (
    hashed_lexical_projection,
    scan_overlap,
)

from .banks import banks, prompt, records
from .custody import Row, digest, read, require, state
from .evidence import SPLITS


def draw(study: Path) -> Row:
    from tokenizers import Tokenizer  # type: ignore[import-untyped]

    meta = json.loads((study / "metadata.json").read_bytes())
    tokenizers = {}
    for i in (2, 3, 9, 11):
        path = state(study).parent / "metadata" / meta[i]["revision"] / "tokenizer.json"
        sha = meta[i]["metadata"]["tokenizer.json"]
        require(digest(path) == sha, "Tokenizer changed")
        if sha not in tokenizers:
            tokenizers[sha] = Tokenizer.from_file(str(path))

    def grams(text: str) -> set[tuple[int, ...]]:
        return {
            tuple(ids[j : j + 8])
            for t in tokenizers.values()
            for ids in [t.encode(text, add_special_tokens=False).ids]
            for j in range(len(ids) - 7)
        }

    panel = read(study / "upstream_v1/splits.json")
    fixed = banks(panel)
    embed = cache(hashed_lexical_projection)
    exposed = fixed["open"] + fixed["reserved"]
    exposed_tokens = set().union(*(grams(q) for q in exposed))
    accepted = [q for split in SPLITS[2:] for q in fixed[split]]
    seen = set().union(*(grams(q) for q in accepted))
    for task in ("gsm8k_cot", "math_500"):
        prior = {i for s in SPLITS[:2] for i in panel[s]["indices"][task]}
        pool = records(task)
        candidates = sorted(
            set(range(0, len(pool), 2)) - prior,
            key=lambda i: hashlib.sha256(f"upstream_v2/{task}/{i}".encode()).digest(),
        )
        chosen: list[int] = []
        for i in candidates:
            text = prompt(pool[i])
            tokens = grams(text)
            if len(chosen) >= 16 and (
                not tokens.isdisjoint(exposed_tokens)
                or not scan_overlap(
                    {"candidate": [text]}, {"previous": exposed}, embed=embed
                ).passed
            ):
                continue
            if (
                tokens.isdisjoint(seen)
                and scan_overlap(
                    {"candidate": [text]}, {"other": accepted}, embed=embed
                ).passed
            ):
                seen.update(tokens)
                accepted.append(text)
                chosen.append(i)
            if len(chosen) == 48:
                break
        require(len(chosen) == 48, "Insufficient clean examples")
        panel["open"]["indices"][task] = chosen[:16]
        panel["reserved"]["indices"][task] = chosen[16:]
    require(
        panel["open"]["indices"]
        == read(study / "results/before_cross_screen.json")["open"]["indices"],
        "Changed open items",
    )
    before: dict[str, list[str]] = {}
    for split in SPLITS:
        rows = (
            fixed[split]
            if split in SPLITS[2:]
            else [
                prompt(records(task)[i])
                for task, ids in panel[split]["indices"].items()
                for i in ids
            ]
        )
        if before:
            report = scan_overlap({split: rows}, before)
            require(report.passed, "Lexical overlap")
            panel[split]["screen"] = asdict(report)
        panel[split]["prompts_sha256"] = hashlib.sha256(
            json.dumps(rows).encode()
        ).hexdigest()
        before[split] = rows
    return panel
