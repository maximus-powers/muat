"""Open examples and fabricated bits only. No scoring calls or remote claims."""

from __future__ import annotations

import random
from typing import Any

import pytest
from analysis_plan import ARMS, METHODS, summarize
from panel import OPEN, generate, prose


def test_separation() -> None:
    seen: set[str] = set()
    for split, n in OPEN.items():
        rows = generate(split)
        assert len(rows) == 240 * n
        assert {q.family for q in rows} == set(range(80))
        for q in rows:
            assert q.prompt not in seen and 0 <= q.gold < 4
            seen.add(q.prompt)
            assert (
                len(set(q.options)) == 4
                and len({len(a.encode()) for a in q.options}) == 1
            )
        for tech in (False, True):
            texts = prose(split, tech)
            assert len(set(texts)) == 128 and seen.isdisjoint(texts)
            seen.update(texts)
    with pytest.raises(PermissionError):
        generate("closed")
    with pytest.raises(PermissionError):
        prose("closed", False)


def test_paths() -> None:
    with pytest.raises(PermissionError):
        generate("heldout")
    rows = generate("fit")
    for i, q in enumerate(rows):
        if q.family >= 40 and q.branch < 0:
            following = rows[i + 1 : i + 5]
            assert [r.branch for r in following] == list(range(4))
            assert sorted(r.gold for r in following) == list(range(4))
            assert all(
                q.options[j].split()[0] in r.prompt for j, r in enumerate(following)
            )


def synthetic() -> dict[str, Any]:
    rng = random.Random(960)
    return {
        "correct": {
            k: [
                rng.randrange(2)
                for _ in range(600 if k in ("handoff", "shuffled") else 1200)
            ]
            for k in METHODS
        },
        "mid": {k: [rng.randrange(2) for _ in range(600)] for k in METHODS},
        "prose": {
            k: {
                "general": 20,
                "technical": 30,
                "general_fires": 0,
                "technical_fires": 0,
                "task_total": 3600,
                "task_fires": 1,
                "expert_counts": [1, 0, 0, 0, 0, 0],
            }
            for k in ARMS
        },
        "changed_donors": 1,
        "domain": {},
    }


def test_contrasts() -> None:
    data = synthetic()
    data["correct"]["donor8"] = [1] * 1200
    data["correct"]["shuffled"] = [1] * 600
    data["prose"]["contrastive"]["technical_fires"] = 7
    data["prose"]["wide"]["general"] = 21
    summary = summarize(data, 15)
    assert summary["selected"] == "deep"
    contrasts = summary["contrasts"]
    assert not contrasts["B_route"]["gate"]
    assert contrasts["D"]["delta"] == pytest.approx(
        summary["accuracy"]["handoff"]["composite"] - 1
    )
    assert contrasts["C"]["delta"] == pytest.approx(
        summary["accuracy"]["lcb"]["all"] - 1
    )
    data["mid"]["base"].pop()
    with pytest.raises(ValueError):
        summarize(data, 15)


def test_robust_gates() -> None:
    data = synthetic()
    for name in ("wide", "lcb"):
        data["correct"][name] = [1] * 1200
    data["prose"]["repack"]["technical"] = 31
    rows = summarize(data, 15, "wide", bootstrap=True)["contrasts"]
    assert rows["C"]["robust_pass"]
    assert rows["A"]["lower"] > 0 and rows["A"]["paired_supplement"]["lower"] > 0
    assert not rows["A"]["paired_supplement"]["passes"]
    assert not rows["A"]["robust_pass"]
