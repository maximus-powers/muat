"""Outcome-blind selection against the complete frozen exposure set."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

from banks import TARGETS, pools, read, sha, twins
from instances import strip
from score_frozen import OPEN_HASH
from screen import features, tokenizers
from semantic import ENCODER, REVISION, vectors
from weights import ROOT

BBH = (
    "causal_judgement",
    "disambiguation_qa",
    "movie_recommendation",
    "ruin_names",
    "snarks",
    "sports_understanding",
)
Pools = dict[str, list[tuple[str, str]]]
Key = tuple[str, int]


def exposure(data: Pools) -> tuple[dict[Key, str], set[Key], list[str], list[str]]:
    screen = read("screen.json")
    if (
        sha(json.dumps([t for rows in data.values() for _, t in rows]))
        != screen["corpus_sha256"]
    ):
        raise ValueError("Unscreened question inventory")
    opened = {k: v["open"] for k, v in read("split.json")["panels"].items()}
    if sha(json.dumps(opened, sort_keys=True)) != OPEN_HASH:
        raise ValueError("Changed open questions")
    instances = {
        (task, i): strip(task, g, t)
        for task, rows in data.items()
        for i, (g, t) in enumerate(rows)
    }
    excluded = {(k, i) for k in opened for i in opened[k]}
    public = [instances[key] for key in sorted(excluded)]
    indices = read("renames.json")
    for task, pair in twins(data).items():
        idx = indices[task][0]
        excluded.add((task, idx))
        public.extend(strip(task, data[task][idx][0], text) for text in pair)
    synthetic: list[str] = []
    for name, expected in sorted(screen["bank_sha256"].items()):
        pairs = json.loads((ROOT / f"{name}.json").read_bytes())
        if sha(json.dumps(pairs)) != expected:
            raise ValueError("Changed bank " + name)
        synthetic.extend(s for _, _, p, a in pairs for s in (p, a, p + "\n" + a))
    return instances, excluded, public, synthetic


def lexical(
    corpus: list[str], references: list[str], queries: list[str]
) -> tuple[list[bool], list[float]]:
    tok = tokenizers()
    anchors = {f for text in references for f in features(tok, text)}
    hits = [not anchors.isdisjoint(features(tok, text)) for text in queries]
    vectorizer = TfidfVectorizer(sublinear_tf=True).fit(corpus)
    similarity = vectorizer.transform(queries) @ vectorizer.transform(references).T
    return hits, similarity.max(axis=1).toarray().ravel().tolist()


@torch.inference_mode()
def similarities(
    queries: list[str], public: list[str], synthetic: list[str]
) -> tuple[list[float], list[float]]:
    model = AutoModel.from_pretrained(
        ENCODER, revision=REVISION, trust_remote_code=False
    ).eval()
    tok = AutoTokenizer.from_pretrained(
        ENCODER, revision=REVISION, trust_remote_code=False
    )  # type: ignore[no-untyped-call]
    anchors = [vectors(group, model, tok)[0] for group in (public, synthetic)]
    scores = [torch.full((len(queries),), -torch.inf) for _ in anchors]
    # Length buckets avoid padding short questions to the longest passages.
    order = sorted(range(len(queries)), key=lambda i: len(queries[i]))
    for offset in range(0, len(order), 256):
        ids = order[offset : offset + 256]
        block, mapping = vectors([queries[i] for i in ids], model, tok)
        for result, reference in zip(scores, anchors, strict=True):
            result.scatter_reduce_(
                0, torch.tensor(ids)[mapping], (block @ reference.T).amax(1), "amax"
            )
    if not all(torch.isfinite(v).all() for v in scores):
        raise ValueError("Missing or nonfinite similarity")
    return scores[0].tolist(), scores[1].tolist()


def candidates(data: Pools, excluded: set[Key]) -> dict[Key, str]:
    base = {sha(text) for _, text in data["math_500"]}
    return {
        (k, i): label
        for k, rows in data.items()
        for i, (label, text) in enumerate(rows)
        if (k, i) not in excluded
        and (k != "minerva_math" or sha(text) not in base)
        and (k != "leaderboard_bbh" or label in BBH)
        and (k != "bigcodebench" or i not in {12, 22, 29, 62, 80, 88, 132})
    }


def split() -> dict[str, Any]:
    data = pools()
    texts, excluded, public, synthetic = exposure(data)
    groups = candidates(data, excluded)
    keys = list(groups)
    queries = [texts[k] for k in keys]
    hits, lexical_max = lexical(list(texts.values()), public + synthetic, queries)
    public_max, bank_max = similarities(queries, public, synthetic)
    clean: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    metrics = {}
    for i, (task, idx) in enumerate(keys):
        group = clean[task][groups[(task, idx)]]
        if (
            not hits[i]
            and lexical_max[i] < 0.50
            and public_max[i] < 0.85
            and bank_max[i] < 0.50
        ):
            group.append(idx)
            metrics[task, idx] = (lexical_max[i], public_max[i], bank_max[i])
    rng = random.Random(452026)
    panels = read("split.json")["panels"]
    audit = {}
    for task, rows in data.items():
        strata = clean[task]
        selected: list[int] = []
        for items in strata.values():
            rng.shuffle(items)
            selected.extend(items[: TARGETS[task] // len(strata)])
        panels[task]["heldout"] = sorted(selected)
        tfidf, cosine, bank = zip(*(metrics[task, i] for i in selected), strict=True)
        audit[task] = {
            "total": len(rows),
            "candidate_count": sum(k == task for k, _ in keys),
            "survivors": {label: len(items) for label, items in strata.items()},
            "max_tfidf": max(tfidf),
            "max_cosine": max(cosine),
            "max_bank_cosine": max(bank),
            "prompt_sha256": sha(json.dumps(rows)),
        }
        print(task, len(selected), audit[task], flush=True)
    return {"panels": panels, "audit": audit}


if __name__ == "__main__":
    Path("split.json").write_text(json.dumps(split(), indent=2, sort_keys=True) + "\n")
