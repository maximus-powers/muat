"""Screen candidates against all public questions before choosing panels."""

from __future__ import annotations

import json
import random
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from behavioral_fingerprinting.decontamination import _normalize, _syntax
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from banks import DATA
from loader import load_tokenizer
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
    blocks = {
        s: {item[0] for item in items}
        for s, items in json.loads((DATA / "canaries.json").read_text()).items()
    }
    prose = json.loads((DATA / "prose.json").read_text())
    samples = [
        (s, i, row[spec[2]])
        for s, spec in SUITES.items()
        for i, row in enumerate(json.loads((DATA / (s + ".json")).read_text()))
    ]
    first = len(samples)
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
    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts)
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
            ][: counts[j]]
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
    panels: dict[str, dict[str, list[int]]] = {}
    previous = []
    from collections import Counter

    # Protect scarce code items. Optimize prompt availability without answer fields.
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
    for part, size in (("open", 24), ("held", 64)):
        chosen = []
        panels[part] = {}
        for s in SUITES:
            selected = []
            for i in ranked if part == "open" and s in ("humaneval", "mbpp") else order:
                name, index, _ = samples[i]
                if s == name and index not in blocks[s] and not conflicts(i, previous):
                    selected.append(index)
                    chosen.append(i)
                    if len(selected) == size:
                        break
            print(part, s, len(selected))
            if len(selected) != size:
                raise ValueError(s)
            panels[part][s] = selected
        previous += chosen
    receipt = dict(
        panels=panels,
        panels_sha256=sha256(
            json.dumps([texts[i] for i in previous]).encode()
        ).hexdigest(),
        bank_sha256=bank_hash,
        max_tfidf=max(i[0] for i in maxima),
        max_minilm=max(i[1] for i in maxima),
        public=first,
        canaries={s: sorted(ids) for s, ids in blocks.items()},
    )
    Path("panels.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (DATA / "banks.json").write_text(json.dumps(banks))
    (DATA / "panels.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    build()
