import json
from typing import Any

import pytest

from bank import COUNTS, development, oracle, split_ids
from develop import select
from evaluation import metrics
from runtime import ARMS, ROOT, ROSTER
from seal import development_hashes


def test_disjoint() -> None:
    assignment = split_ids()
    assert {k: len(v) for k, v in assignment.items()} == COUNTS
    assert len({i for group in assignment.values() for i in group}) == sum(
        COUNTS.values()
    )
    assert len(development_hashes()) == 64 + 33 * (64 + 128 + 2048 + 128)
    with pytest.raises(ValueError):
        development("heldout")


def test_replay() -> None:
    report = json.loads((ROOT / "validation.json").read_text())
    details = json.loads((ROOT / "components.json").read_text())
    labels = {i.uid: oracle(i) for i in development("val")}
    assert select(report["table"]) == report["selected"]
    for arm in ARMS:
        rows: list[dict[str, Any]] = details[arm]
        assert len(rows) == 128
        assert {r["uid"]: r["answer"] for r in rows} == labels
        for r in rows:
            scores = r["receiver"]
            assert -scores[r["answer"]] == r["byte_nll"]
            assert int(scores.index(max(scores)) == r["answer"]) == r["correct"]
        assert metrics(rows).items() <= report["table"][arm].items()
        assert 0 < report["table"][arm]["ratio"] <= 1.01


def test_panel() -> None:
    lex = json.loads((ROOT / "lexicon.json").read_text())
    assert len(set(lex["strings"])) == 4096
    assert set(lex["ids"]) == set(ROSTER)
    for name, rev in ROSTER.items():
        assert len(rev) == 40 and int(rev, 16) > 0
        assert len(set(lex["ids"][name])) == 4096
    stream = json.loads((ROOT / "stream.json").read_text())
    assert [stream[str(n)]["rows"] for n in (256, 4096, 65536)] == [256, 4096, 65536]


def test_contrasts_ignore_common_offsets() -> None:
    import torch

    from compile_edits import branch_contrasts

    y = torch.arange(8, dtype=torch.float64).reshape(2, 4)
    observed = branch_contrasts(y, 32)
    assert torch.equal(observed, branch_contrasts(y + 10, 32))
    assert torch.equal(observed[:, :4], y - y.mean(1, keepdim=True))
    assert not observed[:, 4:].any()


def test_reserved_ids_never_render_in_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bank

    reserved = set(split_ids()["heldout"])
    seen: set[int] = set()
    original = bank.render

    def observed(uid: int) -> bank.Item:
        if uid in reserved:
            raise AssertionError("Reserved input rendered during development")
        seen.add(uid)
        return original(uid)

    monkeypatch.setattr(bank, "render", observed)
    development_hashes()
    assert len(seen) == 64 + 128 + 2048 + 128
