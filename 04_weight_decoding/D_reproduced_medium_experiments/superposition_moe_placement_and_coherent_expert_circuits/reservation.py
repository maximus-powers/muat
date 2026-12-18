"""Tighten the unopened draw after fixing the open panels and diagnostic."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from assets import CACHE, SUITES, checkpoint
from examples import passages
from inputs import panels
from integrity import read, sha
from pools import digest, encode
from screen import SEALED, norm, signatures, similarity

TOKENIZERS = ("1.5B", "deduction", "instruction3", "encoder")
ROLES = ("reserved_chat", "reserved_prose")
Record = dict[str, Any]


def fingerprints(texts: list[str]) -> list[set[int]]:
    """Keep both original whitespace and normalized text for every tokenizer."""
    normalized = list(map(norm, texts))
    rows = []
    for name in TOKENIZERS:
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint(name), trust_remote_code=False
        )
        for corpus in (texts, normalized):
            rows.append(
                tokenizer(corpus, add_special_tokens=False, verbose=False)["input_ids"]
            )
    return [signatures(text, [r[i] for r in rows]) for i, text in enumerate(texts)]


def maxima(left: list[str], right: list[str]) -> list[tuple[float, float]]:
    lexical, semantic = similarity(left, right)
    return [
        (float(a), float(b))
        for a, b in zip(lexical.max(axis=1), semantic.max(axis=1), strict=True)
    ]


def ceiling(values: list[tuple[float, float]]) -> list[float]:
    return [max(column) for column in zip(*values, strict=True)]


def retention(
    bank: Record, public: list[str], exposed: list[str], report: Record
) -> None:
    candidates = {role: list(bank[role]) for role in ROLES}
    for i, source in enumerate(passages()):
        if i % 4 == 1:
            candidates["reserved_chat"].append(
                "What is the main point of this paragraph?\n" + source
            )
        elif i % 4 == 3:
            candidates["reserved_prose"].append(source)
    texts = list(dict.fromkeys(x for group in candidates.values() for x in group))
    forbidden = set().union(*fingerprints(public + exposed))
    bits = fingerprints(texts)
    against_public = maxima(texts, public)
    against_exposed = maxima(texts, exposed)
    index = {text: i for i, text in enumerate(texts)}
    audit: Record = {}
    for role, group in candidates.items():
        selected: list[int] = []
        for text in dict.fromkeys(group):
            j = index[text]
            if (
                bits[j].isdisjoint(forbidden)
                and max(*against_public[j], *against_exposed[j]) < 0.50
            ):
                selected.append(j)
            if len(selected) == SEALED:
                break
        if len(selected) != SEALED:
            raise ValueError(f"Insufficient clean {role} candidates")
        forbidden.update(*(bits[i] for i in selected))
        rows = [texts[i] for i in selected]
        audit[role] = {
            "replaced": len(set(bank[role]) - set(rows)),
            "public": ceiling([against_public[i] for i in selected]),
            "development": ceiling([against_exposed[i] for i in selected]),
        }
        bank[role] = rows
        report["ceilings"][role] = audit[role]["public"]
    report["retention"] = audit


def benchmarks(
    bank: Record,
    pools: Record,
    protected: list[str],
    exposed: list[str],
    report: Record,
) -> None:
    ids = bank["indices"]
    forbidden = set().union(*fingerprints(protected))
    development = set().union(*fingerprints(exposed))
    prompts = pools["humaneval"]
    bits = fingerprints(prompts)
    scores = maxima(prompts, protected)
    clean = {
        i
        for i, row in enumerate(bits)
        if row.isdisjoint(forbidden)
        and row.isdisjoint(development)
        and max(scores[i]) < 0.85
    }
    original = ids["humaneval"]
    order = random.Random(4419).sample(range(len(prompts)), len(prompts))
    extra = iter(i for i in order if i in clean and i not in original)
    ids["humaneval"] = [i if i in clean else next(extra) for i in original]
    report["humaneval"] = {
        "eligible": len(clean),
        "replaced": len(set(original) - clean),
    }
    kept = [pools[name][i] for name in SUITES for i in ids[name]]
    report["cross_ceilings"] = ceiling(maxima(kept, protected))
    if max(report["cross_ceilings"]) >= 0.85:
        raise ValueError("Benchmark similarity limit exceeded")


def audit(
    bank: Record,
    pools: Record,
    public: list[str],
    exposed: list[str],
    protected: list[str],
) -> Record:
    """Check the final rows independently of candidate order and selection."""
    kept = bank["reserved_chat"] + bank["reserved_prose"]
    benchmarks = [pools[k][i] for k in SUITES for i in bank["indices"][k]]
    conflict = set().union(*fingerprints(exposed + protected))
    tasks = sum(not row.isdisjoint(conflict) for row in fingerprints(benchmarks))
    conflict.update(*fingerprints(public))
    passages = sum(not row.isdisjoint(conflict) for row in fingerprints(kept))
    if tasks or passages:
        raise ValueError("Reserved fingerprint collision")
    result: Record = {"benchmark_collisions": tasks, "retention_collisions": passages}
    # Refit IDF on the retained panel separately for each reference corpus.
    for key, reference in (
        ("development", exposed),
        ("public", public),
        ("combined", exposed + public),
    ):
        result[key] = ceiling(maxima(kept, reference))
        if max(result[key]) >= 0.50:
            raise ValueError("Retained panel exceeds similarity limit")
    return result


def refine(*, verify: bool = False) -> None:
    report = read(Path("screen.json"))
    if not verify and any(
        (CACHE / name).exists()
        for name in (
            "approvals",
            "claims",
            "executions",
            "locks",
            "commitments",
            "tokens",
            "bindings",
        )
    ):
        raise ValueError("Custody already in use")
    if not verify and "retention" in report:
        raise ValueError("Start from the original screening pass")
    if verify and sha(CACHE / "canaries.json") != report["canaries_sha256"]:
        raise ValueError("Canary drift")
    for name, key in (
        ("development", "development"),
        ("reserved", "reserved"),
        ("pools", "pool"),
    ):
        if sha(CACHE / f"{name}.json") != report[f"{key}_sha256"]:
            raise ValueError("Screening input drift")
    bank = read(CACHE / "reserved.json")
    pools = read(CACHE / "pools.json")
    development = read(CACHE / "development.json")
    exposed = [text for group in development.values() for text in group]
    public = [text for group in pools.values() for text in group]
    canaries = read(CACHE / "canaries.json")
    twins = [pair[1] for pair in canaries.values()]
    diagnostic = read(Path("validation.json"))["ifeval"]
    protected = [
        pools[k][i] for k, group in report["open_indices"].items() for i in group
    ]
    protected.extend(pools["ifeval"][i] for i in diagnostic)
    protected.extend(text for pair in canaries.values() for text in pair)
    if verify:
        checked = audit(bank, pools, public, exposed, protected)
        if panels(bank) != report["panels"]:
            raise ValueError("Panel commitment changed")
        print(checked)
        return
    report["canaries_sha256"] = sha(CACHE / "canaries.json")
    report["initial_reserved_sha256"] = report["reserved_sha256"]
    retention(bank, public, exposed + twins, report)
    benchmarks(bank, pools, protected, exposed, report)
    report["audit"] = audit(bank, pools, public, exposed, protected)
    report["tokenizers"] = TOKENIZERS
    report["reserved_sha256"] = digest(encode(bank))
    report["panels"] = panels(bank)
    print(report["retention"], report["humaneval"], report["cross_ceilings"])
    (CACHE / "reserved.json").write_bytes(encode(bank))
    (CACHE / "screen.json").write_bytes(encode(report))
    Path("screen.json").write_bytes(encode(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Audit only, without changing the draw"
    )
    refine(verify=parser.parse_args().verify)
