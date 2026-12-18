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

from banks import HELDOUT_PROSE, SIZES, TARGETS, pools, read, sha, twins
from instances import strip
from score_frozen import OPEN_HASH
from screen import Pair, check_retention, features, forms, retention_tfidf, tokenizers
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


def bank_rows() -> dict[str, list[Pair]]:
    hashes = read("screen.json")["bank_sha256"]
    if set(hashes) != set(SIZES):
        raise ValueError("Incomplete bank inventory")
    banks = {}
    for name, expected in sorted(hashes.items()):
        pairs = json.loads((ROOT / f"{name}.json").read_bytes())
        if sha(json.dumps(pairs)) != expected:
            raise ValueError("Changed bank " + name)
        banks[name] = [(pillar, i, p, a) for pillar, i, p, a in pairs]
    if banks["G_heldout"] != [("prose", i, p, a) for i, p, a in HELDOUT_PROSE]:
        raise ValueError("Retention passages differ from the frozen source")
    return banks


@torch.inference_mode()
def retention_cosines(
    held: list[str], exposed: list[str], questions: list[str]
) -> tuple[float, float, float]:
    model, tok = encoder()
    query, mapping = vectors(held, model, tok)
    # Each prompt, continuation and join may have several overlapping windows.
    owner = mapping // 3
    within = (query @ query.T).masked_fill(owner[:, None] == owner[None, :], -torch.inf)

    def maximum(texts: list[str]) -> float:
        ordered = sorted(texts, key=len)
        best = torch.tensor(-torch.inf)
        for i in range(0, len(ordered), 256):
            block, _ = vectors(ordered[i : i + 256], model, tok)
            best = torch.maximum(best, (block @ query.T).amax())
        return float(best)

    return maximum(exposed), maximum(questions), float(within.amax())


def question_views(
    data: Pools,
) -> tuple[list[str], dict[Key, str], list[str], list[str]]:
    raw = [t for rows in data.values() for _, t in rows]
    if (
        len(raw) != 25471
        or sha(json.dumps(raw)) != read("screen.json")["corpus_sha256"]
    ):
        raise ValueError("Unscreened question inventory")
    instances = {
        (task, i): strip(task, g, t)
        for task, rows in data.items()
        for i, (g, t) in enumerate(rows)
    }
    indices = read("renames.json")
    pairs = twins(data)
    canaries = [t for pair in pairs.values() for t in pair]
    stripped = [
        strip(task, data[task][indices[task][0]][0], text)
        for task, pair in pairs.items()
        for text in pair
    ]
    if len(canaries) != 24:
        raise ValueError("Incomplete donor canaries")
    return raw, instances, canaries, stripped


def retention_audit(data: Pools) -> dict[str, dict[str, float]]:
    """Compare unopened prose to every public row, every exposed pair and its peers."""
    raw, instances, canaries, stripped = question_views(data)
    banks = bank_rows()
    held = banks.pop("G_heldout")
    exposed = [row for bank in banks.values() for row in bank]
    clean = list(instances.values())
    questions = list(dict.fromkeys(raw + clean + canaries + stripped))
    check_retention(held, exposed, set(instances), questions)
    queries, references = forms(held), forms(exposed)
    original = retention_tfidf(queries, references, raw, canaries)
    normalized = retention_tfidf(queries, references, clean, stripped)
    cosine = retention_cosines(queries, references, questions)
    report = {}
    for name, a, b, c in zip(
        ("stage1", "public", "within"), original, normalized, cosine, strict=True
    ):
        if not (0 <= a < 0.50 and 0 <= b < 0.50 and -1.0001 <= c < 0.50):
            raise ValueError(
                f"Retention similarity too high against {name}: {a}, {b}, {c}"
            )
        report[name] = {"max_tfidf": max(a, b), "max_minilm": c}
    return report


def exposure(data: Pools) -> tuple[dict[Key, str], set[Key], list[str], list[str]]:
    _, instances, _, canaries = question_views(data)
    opened = {k: v["open"] for k, v in read("split.json")["panels"].items()}
    if sha(json.dumps(opened, sort_keys=True)) != OPEN_HASH:
        raise ValueError("Changed open questions")
    excluded = {(k, i) for k in opened for i in opened[k]}
    public = [instances[key] for key in sorted(excluded)]
    excluded.update((task, row[0]) for task, row in read("renames.json").items())
    public.extend(canaries)
    synthetic = [s for bank in bank_rows().values() for s in forms(bank)]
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


def encoder() -> tuple[Any, Any]:
    model = AutoModel.from_pretrained(
        ENCODER, revision=REVISION, trust_remote_code=False
    ).eval()
    tok = AutoTokenizer.from_pretrained(
        ENCODER, revision=REVISION, trust_remote_code=False
    )  # type: ignore[no-untyped-call]
    return model, tok


@torch.inference_mode()
def similarities(
    queries: list[str], public: list[str], synthetic: list[str]
) -> tuple[list[float], list[float]]:
    model, tok = encoder()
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
    """Draw a new panel only for a new study, never to replace frozen IDs."""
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
    # The draw predates this audit. Changing the prose cannot change the draw.
    screen = read("screen.json")
    screen["retention"] = retention_audit(pools())
    Path("screen.json").write_text(json.dumps(screen, indent=2) + "\n")
