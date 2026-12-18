"""Screen candidates against all public questions before choosing panels."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from behavioral_fingerprinting.decontamination import _normalize, _syntax
from scipy.sparse import vstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from banks import DATA, twin
from loader import load_tokenizer
from score_frozen import RESERVED, V1_PANELS, canonical, digest, read, require, sha
from sources import SUITES


def exercise(j: int, p: int, line: str, n: int) -> str:
    a, b, c = list(dict.fromkeys(re.findall(r"\b[a-z]{5,10}\b", line.lower())))[:3]
    return [
        [
            rf"Prove the {a} ledger difference \( {n + 1}^2-{n}^2 \) is odd. Expand the square. Cancellation leaves \(2\cdot {n}+1={2 * n + 1}\), hence odd.",
            f"Deduplicate {a} events in arrival order. Dictionary keys preserve order. Now collect them in a list.\n```python\n{b}_events=list(dict.fromkeys(['{a}','{c}','{a}']))\n```",
            f"{a} precedes {b}. {c} trails {b}. Determine the dispatch order. The first fact excludes {b} from first place. Transitivity puts {c} last. Therefore {a}, {b}, {c}.",
            f"Join {a} and {b} with a dot, longer string first, stable ties. Compare lengths {len(a)} and {len(b)}. Concatenate in that order after sorting. {'.'.join(sorted([a, b], key=len, reverse=True))}",
        ],
        [
            rf"Justify the {b} checksum modulo {n}. Divide \({n + 1}\) by \({n}\) to obtain remainder one. Powers preserve this remainder, since \({n + 1}^5\) reduces to unity.",
            f"For telemetry channels {a} and {b}, audit overlapping event tags. Intersect histograms and total the retained counts.\n```python\nfrom collections import Counter\n{c}_overlap=(Counter('{a}') & Counter('{b}')).total()\n```",
            f"A {b} permit requires {a} clearance. Clearance requires a {c} stamp. There is no stamp. Hence clearance is impossible. It follows that the permit is denied.",
            f"Form a CSV row from {b} and {c}. Capitalize field one and mirror field two. Transform both before inserting the comma.\n{b.capitalize()},{c[::-1]}",
        ],
        [
            rf"For a {c} tiling, prove that \( {n}({n}+1) \) is even by considering consecutive parities.",
            f"Use Python's bisect library to maintain ordered {a} timestamps after inserting {n}. Explain the search and shift.",
            f"Only one of {a}, {b} and {c} was dispatched. A missing {b} forces {c}. Given {c} never left, identify the dispatch and justify it.",
            f"Return the initial and final letters of {a} in uppercase inside square brackets, then append exactly {n % 5 + 1} dots.",
        ],
        [
            rf"Justify the {a} array bound \( ({n}+3)^2\geq 12\cdot {n} \) by completing a square.",
            f"Show a Python heapq procedure for scheduling {c} before {a} with priorities {n} and {n + 7}. Demonstrate two pops.",
            f"Either {c} or {b} is an ally. Allies always trust {a}. Anyone trusting {a} receives a badge. Can both lack badges? Derive the conclusion.",
            f"Encode the last three characters of {c} in a one-field JSON object whose key is {a}. Omit spaces.",
        ],
    ][j][p]


def signatures(text: str, tok: list[Any]) -> set[int]:
    t = _normalize(text)
    out = {hash(("full", t))}
    out.update(hash(("ast", x)) for x in _syntax(text))
    out.update(hash(("char", t[i : i + 50])) for i in range(len(t) - 49))
    # Every exact 9- through 13-gram contains an exact 8-gram.
    for j, ids in enumerate(
        [re.findall(r"\w+", t)] + [m.encode(t, add_special_tokens=False) for m in tok]
    ):
        out.update(hash((j, tuple(ids[i : i + 8]))) for i in range(len(ids) - 7))
    return out


def select_reserved(
    order: list[int],
    samples: list[tuple[str, int, str]],
    texts: list[str],
    references: dict[str, list[int]],
    gram: list[set[int]],
    lexical: Any,
    semantic: Any,
    code: list[int],
) -> tuple[dict[str, list[int]], list[int], dict[str, int], dict[str, dict[str, Any]]]:
    """Screen the public pool against fixed references, then verify the final union."""
    reference_ids = [i for ids in references.values() for i in ids]
    forbidden = set(reference_ids)
    hard = set().union(*(gram[i] for i in reference_ids))
    # Retain the two code panels in order. Screen every new prompt against
    # those panels too, without comparing a retained item with itself.
    code_hard = set().union(*(gram[i] for i in code))
    candidates = [
        i
        for i in order
        if i not in forbidden
        and gram[i].isdisjoint(hard)
        and (samples[i][0] in ("humaneval", "mbpp") or gram[i].isdisjoint(code_hard))
    ]
    clean = np.ones(len(candidates), dtype=bool)
    fresh = np.array([samples[i][0] not in ("humaneval", "mbpp") for i in candidates])
    code_lex = (lexical[candidates] @ lexical[code].T).max(axis=1).toarray().ravel()
    code_sim = (semantic[candidates] @ semantic[code].T).max(axis=1)
    clean[fresh] &= (code_lex[fresh] < 0.50) & (code_sim[fresh] < 0.85)
    similarities = {}
    for part, ids in references.items():
        lex = (lexical[candidates] @ lexical[ids].T).max(axis=1).toarray().ravel()
        sim = (semantic[candidates] @ semantic[ids].T).max(axis=1)
        similarities[part] = lex, sim
        limit = 0.85 if part in ("open", "canaries", "twins", "previous") else 0.50
        clean &= (lex < 0.50) & (sim < limit)

    # IDF changes when the corpus is restricted to the final panels. Drop
    # any additional conflicts permanently, refill in order and check again.
    while True:
        chosen: list[int] = []
        available = {}
        reserved = {}
        for s, size in RESERVED.items():
            eligible = [
                j for j, i in enumerate(candidates) if samples[i][0] == s and clean[j]
            ]
            available[s] = len(eligible)
            require(len(eligible) >= size, "Insufficient clean prompts for " + s)
            chosen.extend(eligible[:size])
            reserved[s] = [samples[candidates[j]][1] for j in eligible[:size]]
        held_rows = [candidates[j] for j in chosen]
        final = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(
            [texts[i] for i in held_rows + reference_ids]
        )
        n = len(held_rows)
        pairwise = final[:n] @ final[n:].T
        rejected = pairwise.max(axis=1).toarray().ravel() >= 0.50
        split = n - len(code)
        require(held_rows[split:] == code, "Retained code panel drift")
        cross = final[:split] @ final[split:n].T
        rejected[:split] |= cross.max(axis=1).toarray().ravel() >= 0.50
        if not rejected.any():
            break
        clean[np.asarray(chosen)[rejected]] = False

    audit = {}
    start = 0
    for part, ids in references.items():
        lex, sim = similarities[part]
        stop = start + len(ids)
        audit[part] = dict(
            prompts=len(ids),
            hard_conflicts=sum(
                not gram[i].isdisjoint(gram[k]) for i in held_rows for k in ids
            ),
            max_tfidf=float(max(lex[chosen].max(), pairwise[:, start:stop].max())),
            max_minilm=float(sim[chosen].max()),
        )
        start = stop
    audit["retained_code"] = dict(
        prompts=len(code),
        hard_conflicts=sum(
            not gram[i].isdisjoint(code_hard) for i in held_rows[:split]
        ),
        max_tfidf=float(max(code_lex[chosen[:split]].max(), cross.max())),
        max_minilm=float(code_sim[chosen[:split]].max()),
    )
    return reserved, held_rows, available, audit


def retention(
    references: dict[str, list[int]],
    texts: list[str],
    gram: list[set[int]],
    lexical: Any,
    semantic: Any,
    candidates: list[int],
    prose: list[str],
) -> dict[str, Any]:
    """Refill from the original prose pool without changing any historical bank."""
    previous = {k: references[k] for k in ("fit", "select", "cal", "prose")}
    ids = [i for bank in previous.values() for i in bank]
    hard = set().union(*(gram[i] for i in ids))
    rows = [
        i
        for i in candidates
        if gram[i].isdisjoint(hard)
        and (lexical[ids] @ lexical[i].T).max() < 0.5
        and (semantic[ids] @ semantic[i]).max() < 0.5
    ][:64]
    require(len(rows) == 64, "Insufficient disjoint prose")
    selected = {"held": references["held"], "prose_reserved": rows}
    audit: dict[str, Any] = {}
    for key, panel in selected.items():
        features = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(
            [texts[i] for i in panel + ids]
        )
        audit[key] = {}
        start = len(panel)
        for name, group in previous.items():
            stop = start + len(group)
            pairwise = features[: len(panel)] @ features[start:stop].T
            lex = max((lexical[panel] @ lexical[group].T).max(), pairwise.max())
            sim = (semantic[panel] @ semantic[group].T).max()
            require(
                set(panel).isdisjoint(group)
                and all(gram[i].isdisjoint(hard) for i in panel)
                and max(lex, sim) < 0.5,
                "Retention overlap",
            )
            audit[key][name] = dict(
                prompts=len(group),
                hard_conflicts=0,
                max_tfidf=float(lex),
                max_minilm=float(sim),
            )
            start = stop
    references["prose_reserved"] = rows
    return dict(prose_indices=[prose.index(texts[i]) for i in rows], screen=audit)


def build() -> None:
    import torch

    torch.set_num_threads(6)
    pair = json.loads(Path("sources.json").read_text())["models"][:2]
    tok = [
        load_tokenizer(m["id"], revision=m["sha"], trust_remote_code=False)
        for m in pair
    ]
    enc = SentenceTransformer(
        pair[1]["id"], revision=pair[1]["sha"], trust_remote_code=False
    )
    # Before compilation, screen.py reads these pairs and retains only pooled
    # donor decisions. The fit, sweep and open selection inputs are frozen
    # separately below. Keep every original and twin out of confirmation.
    canary_bytes = (DATA / "canaries.json").read_bytes()
    require(
        sha(canary_bytes)
        == "9d2bd9eb6b6dfa59059a46f65d4f6e6e061ab6ff9d5131d5566c117aef6a5fec",
        "Admission probes changed",
    )
    canaries = json.loads(canary_bytes)
    prose = json.loads((DATA / "prose.json").read_text())
    samples = [
        (s, i, row[spec[2]])
        for s, spec in SUITES.items()
        for i, row in enumerate(json.loads((DATA / (s + ".json")).read_text()))
    ]
    first = len(samples)
    public_ids = {(s, i): j for j, (s, i, _) in enumerate(samples)}
    blocks = {s: {r[0] for r in canaries[s]} for s in SUITES}
    originals = []
    twins = []
    for s in SUITES:
        require(len(canaries[s]) == len(blocks[s]) == 16, "Incomplete canaries")
        for i, text, variant in canaries[s]:
            j = public_ids[s, i]
            require((text, variant) == (samples[j][2], twin(text)), "Canary drift")
            originals.append(j)
            twins.append(variant)
    parts = ["fit", "select", "cal", "held", "prose", "prose_held"]
    counts = [32, 16, 32, 16, 128, 64]
    for j, part in enumerate(parts):
        if j < 4:
            for p in range(4):
                samples.extend(
                    (part, p, exercise(j, p, prose[j * 200 + i], 40 + j * 200 + i))
                    for i in range(96)
                )
        else:
            samples.extend(
                (part, 0, t) for t in prose[800 + (j - 4) * 300 : 1100 + (j - 4) * 300]
            )
    texts = [x[2] for x in samples]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    cached = Path(
        "/tmp/encoded_" + sha256(json.dumps(texts).encode()).hexdigest() + ".npy"
    )
    if cached.exists():
        Y = np.load(cached)
    else:
        Y = enc.encode(
            texts, normalize_embeddings=True, batch_size=48, show_progress_bar=False
        )
        np.save(cached, Y)
    print("Encoded", len(texts), flush=True)
    gram = [signatures(t, tok) for t in texts]
    public = set().union(*gram[:first])
    lex = (X[first:] @ X[:first].T).max(axis=1).toarray().ravel()
    sim = (Y[first:] @ Y[:first].T).max(axis=1)
    banks: dict[str, list[dict[str, Any]]] = {}
    maxima: list[tuple[float, float]] = []
    previous: list[int] = []
    prose_candidates = []

    def conflicts(i: int, others: list[int]) -> bool:
        return bool(
            any(gram[i] & gram[k] for k in others)
            or (
                others
                and (
                    np.max(Y[others] @ Y[i]) >= 0.85
                    or (X[others] @ X[i].T).max() >= 0.85
                )
            )
        )

    for j, part in enumerate(parts):
        rows: list[dict[str, Any]] = []
        for p in range(4 if j < 4 else 1):
            ids = [
                i
                for i in range(first, len(texts))
                if samples[i][:2] == (part, p)
                and lex[i - first] < 0.5
                and sim[i - first] < 0.5
                and not gram[i] & public
                and not conflicts(i, previous)
            ]
            if part == "prose_held":
                prose_candidates = ids
            ids = ids[: counts[j]]
            print(part, p, len(ids), flush=True)
            if len(ids) < counts[j]:
                candidate = [
                    i for i in range(first, len(texts)) if samples[i][:2] == (part, p)
                ]
                print(
                    "conflicts vs benchmark, lexical, semantic, previous",
                    sum(bool(gram[i] & public) for i in candidate),
                    sum(lex[i - first] >= 0.5 for i in candidate),
                    sum(sim[i - first] >= 0.5 for i in candidate),
                    sum(conflicts(i, previous) for i in candidate),
                )
                print(
                    "conflicting copies",
                    [
                        (texts[i][:55], texts[k][:55])
                        for i in candidate[:1]
                        for k in range(first)
                        if gram[i] & gram[k]
                    ][:3],
                )
            rows.extend(dict(text=texts[i], pillar=p, index=i) for i in ids)
            maxima.extend((float(lex[i - first]), float(sim[i - first])) for i in ids)
        banks[part] = rows
        previous.extend(x["index"] for x in rows)
    if any(
        len(banks[key]) != counts[i] * (4 if i < 4 else 1)
        for i, key in enumerate(parts)
    ):
        raise ValueError("Insufficient clean examples")
    bank_hash = sha256(json.dumps(banks).encode()).hexdigest()
    order = list(range(first))
    random.Random(43).shuffle(order)
    # Replay the original ID exclusion and boilerplate ordering for development.
    # Some open prompts share syntax or text with admission probes. These
    # historical measurements cannot be treated as independent confirmation.
    scarce = [
        i
        for i in order
        if samples[i][0] in ("humaneval", "mbpp")
        and samples[i][1] not in blocks[samples[i][0]]
    ]
    support = Counter(token for i in scarce for token in gram[i])
    ranked = sorted(
        order, key=lambda i: sum(support[t] - 1 for t in gram[i] if support[t] > 1)
    )
    opened = {
        s: [
            i
            for i in (ranked if s in ("humaneval", "mbpp") else order)
            if samples[i][0] == s and samples[i][1] not in blocks[s]
        ][:24]
        for s in SUITES
    }
    open_ids = {s: [samples[i][1] for i in ids] for s, ids in opened.items()}
    require(
        sha(canonical(open_ids))
        == "eff34983359741f685c9f8c26d2b866e928259f1b6e99b5c72473f3a12747c6f",
        "Open panel changed",
    )
    require(
        bank_hash == "fb30010d7033f0bd30e45ae10777b3a59c689a5fa91abfc3adca6c0a947d8366",
        "Auxiliary bank changed",
    )
    open_rows = [i for ids in opened.values() for i in ids]
    # Transform twins with the original vocabulary and IDF. Fitting again
    # would change the historical auxiliary-bank screen.
    X = vstack([X, vectorizer.transform(twins)], format="csr")
    Y = np.vstack(
        [
            Y,
            enc.encode(
                twins, normalize_embeddings=True, batch_size=48, show_progress_bar=False
            ),
        ]
    )
    gram.extend(signatures(t, tok) for t in twins)
    references = {part: [r["index"] for r in rows] for part, rows in banks.items()}
    references.update(
        open=open_rows, canaries=originals, twins=list(range(len(texts), len(gram)))
    )
    prior = Path("panels_v1.json")
    require(digest(prior) == V1_PANELS, "Historical panel drift")
    old = read(prior)["panels"]["held"]
    references["previous"] = [
        public_ids[s, i] for s in ("math", "gsm8k", "arc", "ifeval") for i in old[s]
    ]
    code = [public_ids[s, i] for s in ("humaneval", "mbpp") for i in old[s]]
    retained = retention(references, texts, gram, X, Y, prose_candidates, prose)
    reserved, held_rows, available, audit = select_reserved(
        order, samples, texts + twins, references, gram, X, Y, code
    )
    panels = dict(open=open_ids, held=reserved)
    receipt = dict(
        panels=panels,
        panels_sha256=sha256(
            json.dumps([texts[i] for i in open_rows + held_rows]).encode()
        ).hexdigest(),
        bank_sha256=bank_hash,
        canaries_sha256=sha(canary_bytes),
        reserved_screen=audit,
        retention=retained,
        eligible=available,
        max_tfidf=max(i[0] for i in maxima),
        max_minilm=max(i[1] for i in maxima),
        public=first,
        canaries={s: sorted(ids) for s, ids in blocks.items()},
    )
    Path("panels.json").write_text(json.dumps(receipt, indent=2) + "\n")
    # Reproduction may provision a fresh volume. Never replace earlier inputs.
    if not (DATA / "banks.json").exists():
        (DATA / "banks.json").write_text(json.dumps(banks))
    if not (DATA / "panels.json").exists():
        (DATA / "panels.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    build()
