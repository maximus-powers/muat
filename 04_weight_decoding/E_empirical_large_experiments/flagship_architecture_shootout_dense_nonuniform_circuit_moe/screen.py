"""Benchmark-first leakage screen. No benchmark answers or model outcomes enter."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import _normalize, _syntax
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from banks import SIZES, candidates, sha
from instances import texts
from weights import ROOT


def tokenizers() -> list[Any]:
    return [
        AutoTokenizer.from_pretrained(ROOT / "weights" / key, trust_remote_code=False)  # type: ignore[no-untyped-call]
        for key in ("3B", "llama", "mistral")
    ]


Fingerprint = tuple[str | int, object]


def features(tok: list[Any], text: str) -> Iterator[Fingerprint]:
    s = _normalize(text)
    yield ("full", s)
    for tree in _syntax(text):
        yield ("ast", tree)
    for i in range(len(s) - 49):
        yield ("50", s[i : i + 50])
    words = re.findall("[a-z0-9_]+", s)
    for i in range(len(words) - 7):
        yield ("word", tuple(words[i : i + 8]))
    for j, t in enumerate(tok):
        ids = t.encode(text, add_special_tokens=False)
        for i in range(len(ids) - 7):
            yield (j, tuple(ids[i : i + 8]))


Pair = tuple[str, int, str, str]


def forms(rows: list[Pair]) -> list[str]:
    return [s for _, _, p, a in rows for s in (p, a, p + "\n" + a)]


def check_retention(
    held: list[Pair],
    exposed: list[Pair],
    public_ids: set[tuple[str, int]],
    questions: list[str],
) -> None:
    """Index all three views together, allowing overlap only inside one item."""
    ids = {(pillar, i) for pillar, i, _, _ in held}
    if (
        len(held) != SIZES["G_heldout"]
        or len(ids) != len(held)
        or ids.intersection(public_ids)
        or ids.intersection((pillar, i) for pillar, i, _, _ in exposed)
    ):
        raise ValueError("Overlapping or incomplete retention IDs")
    tok = tokenizers()
    owners: dict[Fingerprint, int] = {}
    for i, text in enumerate(forms(held)):
        for feature in features(tok, text):
            if owners.setdefault(feature, i // 3) != i // 3:
                raise ValueError(f"Within retention collision ({feature[0]})")
    for text in forms(exposed) + questions:
        for feature in features(tok, text):
            if feature in owners:
                raise ValueError(f"Exposed retention collision ({feature[0]})")


def retention_tfidf(
    held: list[str], exposed: list[str], corpus: list[str], canaries: list[str]
) -> tuple[float, float, float]:
    """Use the public vocabulary and exclude just the same item's three views."""
    vectorizer = TfidfVectorizer(sublinear_tf=True).fit(corpus)
    query = vectorizer.transform(held)
    within = (query @ query.T).toarray()
    for i in range(0, len(held), 3):
        within[i : i + 3, i : i + 3] = 0
    return (
        float((query @ vectorizer.transform(exposed).T).max()),
        float((query @ vectorizer.transform(corpus + canaries).T).max()),
        float(within.max()),
    )


def lexical(data: dict[str, list[str]], target: Path) -> None:
    tok = tokenizers()
    docs = data["candidates"]
    bench = data["benchmark"]
    index: dict[Fingerprint, set[int]] = defaultdict(set)
    for i, text in enumerate(docs):
        for f in features(tok, text):
            index[f].add(i)
    blocked = set()
    for j, text in enumerate(bench):
        for f in features(tok, text):
            if f in index:
                blocked.update(index[f])
        if j % 5000 == 0:
            print(j, len(blocked), flush=True)
    vectorizer = TfidfVectorizer(sublinear_tf=True)
    corpus = vectorizer.fit_transform(bench)
    maxima = (
        (vectorizer.transform(docs) @ corpus.T).max(axis=1).toarray().ravel().tolist()
    )
    target.write_text(json.dumps([sorted(blocked), maxima]))


def retain(data: dict[str, list[str]], cosine: list[float], report: Path) -> None:
    hits, tfidf = json.loads(report.read_text())
    if len(tfidf) != len(cosine) or len(tfidf) != len(data["candidates"]):
        raise ValueError("Invalid screen length")
    result: dict[str, list[Pair]] = defaultdict(list)
    kept: list[int] = []
    rejected = []
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for i, (bank, pillar, item, prompt, reply) in enumerate(candidates()):
        indices = range(3 * i, 3 * i + 3)
        if any(
            j in hits or not -1.0001 <= cosine[j] < 0.50 or not 0 <= tfidf[j] < 0.50
            for j in indices
        ):
            rejected.append(i)
        elif counts[bank, pillar] < SIZES[bank]:
            counts[bank, pillar] += 1
            result[bank].append((pillar, item, prompt, reply))
            kept.extend(indices)
    print(dict(counts))
    if any(
        len(result[k]) != n * (1 if k.startswith("G") else 4) for k, n in SIZES.items()
    ):
        raise ValueError("Insufficient clean candidates")
    summary = {
        "counts": {k: len(v) for k, v in result.items()},
        "rejected": rejected,
        "corpus_sha256": sha(json.dumps(data["benchmark"])),
        "pairs": len(kept) // 3,
        "max_tfidf": max(tfidf[j] for j in kept),
        "max_minilm": max(cosine[j] for j in kept),
        "exact_or_span_or_syntax_hits": len(set(kept).intersection(hits)),
        "sources": len(data["benchmark"]),
        "raw_candidates": len(tfidf) // 3,
        "bank_sha256": {k: sha(json.dumps(v)) for k, v in result.items()},
    }
    Path("screen.json").write_text(json.dumps(summary, indent=2) + "\n")
    for bank, values in result.items():
        (ROOT / (bank + ".json")).write_text(json.dumps(values))


if __name__ == "__main__":
    dataset = texts()
    if dataset != json.loads((ROOT / "texts.json").read_text()):
        raise ValueError("Encoder inputs changed")
    target = Path("/tmp") / (sha(json.dumps(dataset)) + ".json")
    if not target.exists():
        lexical(dataset, target)
    _, _, semantic, identity = torch.load(ROOT / "encoded.pt", weights_only=True)
    if identity != sha(json.dumps(dataset)):
        raise ValueError("Stale embeddings")
    retain(dataset, semantic.tolist(), target)
