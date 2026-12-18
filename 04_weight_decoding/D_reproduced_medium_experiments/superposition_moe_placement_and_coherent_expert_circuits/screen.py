"""Benchmark-first screening, retaining only hashes for the sealed draw."""

import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from behavioral_fingerprinting.decontamination import _syntax
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer
from weight_decoding.resilient_stage2_custody import PILLARS

from assets import CACHE, SUITES, checkpoint
from embedding import embed
from examples import passages, worked
from pools import CANARY, digest, encode

OPEN = 24
SEALED = 64


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def windows(row: Sequence[Any], n: int) -> set[int]:
    return {hash(tuple(row[i : i + n])) for i in range(len(row) - n + 1)}


def signatures(text: str, tokens: list[list[int]]) -> set[int]:
    s = norm(text)
    result = {hash(("exact", s)), *(hash(("tree", t)) for t in _syntax(text))}
    result.update(windows(s, 50))
    # Every shared 9-13 gram contains a shared 8-gram.
    result.update(windows(re.findall(r"\w+", s), 8))
    for i, row in enumerate(tokens):
        result.update(hash((i, v)) for v in windows(row, 8))
    return result


def similarity(left: list[str], right: list[str]) -> tuple[NDArray[Any], NDArray[Any]]:
    left_matrix, li = embed(left)
    r, ri = embed(right)
    cos = np.maximum.reduceat(
        np.maximum.reduceat(left_matrix @ r.T, li, axis=0), ri, axis=1
    )
    tfidf = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float64).fit_transform(
        left + right
    )
    n = len(left)
    lexical = (tfidf[:n] @ tfidf[n:].T).toarray()
    return lexical, cos


def screen() -> None:
    pools = json.loads((CACHE / "pools.json").read_bytes())
    raw = [text for bank in pools.values() for text in bank]
    candidates = [
        (role + "_" + pillar, text)
        for role in ("fit", "select")
        for pillar, text in worked(role == "fit")
    ]
    for i, source in enumerate(passages()):
        split = "cal" if i % 2 == 0 else "reserved"
        if i % 4 < 2:
            request = (
                "Summarize this passage briefly.\n"
                if split == "cal"
                else "What is the main point of this paragraph?\n"
            )
            candidates.append((split + "_chat", request + source))
        else:
            candidates.append((split + "_prose", source))
    extra = [text for _, text in candidates]
    tokenizations = [
        AutoTokenizer.from_pretrained(checkpoint(name), trust_remote_code=False)(
            [norm(text) for text in raw + extra],
            add_special_tokens=False,
            verbose=False,
        )["input_ids"]
        for name in ("encoder", "1.5B", "deduction")
    ]

    def signature(i: int, text: str) -> set[int]:
        return signatures(text, [r[i] for r in tokenizations])

    union = set()
    for i, text in enumerate(raw):
        union.update(signature(i, text))
    lexical, semantic = similarity(raw, extra)
    accepted: dict[str, list[str]] = {}
    hashes: dict[str, set[int]] = {}
    ceilings: dict[str, list[float]] = {}
    vetoes = {"exact_or_span_or_ast": 0, "lexical": 0, "semantic": 0, "cross": 0}
    for i, (key, text) in enumerate(candidates):
        target = (
            16
            if key.startswith("fit_")
            else 8
            if key.startswith("select_")
            else 128
            if key.startswith("cal_")
            else 64
        )
        if len(accepted.setdefault(key, [])) == target:
            continue
        bits = signature(i + len(raw), text)
        if union.intersection(bits):
            vetoes["exact_or_span_or_ast"] += 1
            continue
        a, b = float(lexical[:, i].max()), float(semantic[:, i].max())
        if max(a, b) >= 0.50:
            vetoes["lexical" if a >= 0.5 else "semantic"] += 1
            continue
        if any(
            bits.intersection(other) for name, other in hashes.items() if name != key
        ):
            vetoes["cross"] += 1
            continue
        accepted[key].append(text)
        hashes.setdefault(key, set()).update(bits)
        ceilings[key] = [
            max(v, prior)
            for v, prior in zip([a, b], ceilings.get(key, [0.0, 0.0]), strict=True)
        ]
    counts = {k: len(v) for k, v in accepted.items()}
    print(counts, vetoes, flush=True)
    if any(
        counts[f"{role}_{p}"] != n
        for p in PILLARS
        for role, n in (("fit", 16), ("select", 8))
    ) or any(
        counts[f"{part}_{kind}"] != n
        for part, n in (("cal", 128), ("reserved", 64))
        for kind in ("chat", "prose")
    ):
        raise ValueError("Insufficient screened candidates")
    open_ids: dict[str, list[int]] = {}
    held_ids: dict[str, list[int]] = {}
    rng = random.Random(4419)
    open_bits = set()
    open_text = []
    # Avoid shared wrappers dominating the random draw by rejecting conflicts.
    base = {
        name: sum(len(pools[k]) for k in list(pools)[: list(pools).index(name)])
        for name in pools
    }
    canaries = [pools[name][CANARY[name][0]] for name in SUITES]
    for name in SUITES:
        values = pools[name]
        order = rng.sample(range(len(values)), len(values))
        if name in ("humaneval", "mbpp", "ifeval"):
            # Rare fingerprints first on the smaller, template-heavy banks.
            bags = [signature(base[name] + j, text) for j, text in enumerate(values)]
            frequency = Counter(v for bag in bags for v in bag)
            order.sort(key=lambda j: sum(frequency[v] - 1 for v in bags[j]))
        ids = [j for j in order if j != CANARY[name][0]][:OPEN]
        open_ids[name] = ids
        for j in ids:
            open_text.append(values[j])
            open_bits.update(signature(base[name] + j, values[j]))
    comparison = open_text + canaries
    for name in SUITES:
        j = CANARY[name][0]
        open_bits.update(signature(base[name] + j, pools[name][j]))
    lex, sem = similarity(raw, comparison)
    maxima = [0.0, 0.0]
    for name in SUITES:
        values = pools[name]
        chosen = []
        for j in rng.sample(range(len(values)), len(values)):
            idx = base[name] + j
            if (
                j in open_ids[name]
                or j == CANARY[name][0]
                or signature(idx, values[j]) & open_bits
            ):
                continue
            a, b = float(lex[idx].max()), float(sem[idx].max())
            if max(a, b) >= 0.85:
                continue
            maxima = [max(maxima[0], a), max(maxima[1], b)]
            chosen.append(j)
            if len(chosen) == SEALED:
                break
        print(name, len(chosen), flush=True)
        if len(chosen) != SEALED:
            raise ValueError("Underpowered reserved panel")
        held_ids[name] = chosen
    development = {k: v for k, v in accepted.items() if not k.startswith("reserved_")}
    reservation: dict[str, Any] = {
        k: v for k, v in accepted.items() if k.startswith("reserved_")
    }
    reservation["indices"] = held_ids
    report = {
        "counts": counts,
        "vetoes": vetoes,
        "ceilings": ceilings,
        "open_indices": open_ids,
        "pool_counts": {k: len(v) for k, v in pools.items()},
        "pool_sha256": digest(encode(pools)),
        "development_sha256": digest(encode(development)),
        "reserved_sha256": digest(encode(reservation)),
        "cross_ceilings": maxima,
        "reserved_n": SEALED,
    }
    (CACHE / "development.json").write_bytes(encode(development))
    (CACHE / "reserved.json").write_bytes(encode(reservation))
    (CACHE / "screen.json").write_bytes(encode(report))
    Path("screen.json").write_bytes(encode(report))


if __name__ == "__main__":
    screen()
