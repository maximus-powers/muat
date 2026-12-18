"""Separation of prose from development, public questions and other prose."""

from __future__ import annotations

import json

import pytest

from banks import HELDOUT_PROSE, HERE, candidates, pools, read, sha
from partition import retention_audit
from screen import Pair, check_retention
from weights import ROOT


def test_frozen_retention_inputs() -> None:
    report = read("screen.json")
    hashes = report["bank_sha256"].copy()
    held = [
        (tag, i, p, a) for bank, tag, i, p, a in candidates() if bank == "G_heldout"
    ]
    assert len(held) == len({p.split()[0] for _, _, p, _ in held}) == 64
    assert sha((HERE / "split.json").read_text()) == (
        "ba55453055c2d770e7258ccfe9b3cb3a588bcde9b80da13d240d41ae4ca37cbd"
    )
    assert sha(json.dumps(held)) == hashes.pop("G_heldout")
    assert sha(json.dumps(hashes, sort_keys=True)) == (
        "f8369b18ff0a582baf8734a2dcb78026a382785f7ff57edfc3560456f5ea3bb3"
    )
    assert set(report["retention"]) == {"stage1", "public", "within"}
    for scores in report["retention"].values():
        assert 0 <= scores["max_tfidf"] < 0.50
        assert -1 <= scores["max_minilm"] < 0.50


def test_retention_collisions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("screen.tokenizers", list)
    held: list[Pair] = [("prose", i, p, a) for i, p, a in HELDOUT_PROSE]
    tag, i, prompt, reply = held[0]
    check_retention(held, [], set(), [])
    with pytest.raises(ValueError, match="IDs"):
        check_retention(held, [], {(tag, i)}, [])
    with pytest.raises(ValueError, match="Within"):
        check_retention([*held[:-1], (tag, 9999, reply, "New ending.")], [], set(), [])
    with pytest.raises(ValueError, match="Exposed"):
        check_retention(held, [(tag, 1, "Another prompt.", prompt.upper())], set(), [])
    # A window crossing the join is absent from either component alone.
    bridge = " ".join(prompt.split()[-4:] + reply.split()[:4])
    with pytest.raises(ValueError, match="Exposed"):
        check_retention(held, [], set(), [bridge])


@pytest.mark.filterwarnings("ignore::SyntaxWarning")
def test_heldout_retention_decontamination() -> None:
    if not (ROOT / "weights").is_dir():
        pytest.skip("Full comparison requires the three study tokenizers and six banks")
    actual = retention_audit(pools())
    for group in ("stage1", "public", "within"):
        assert 0 <= actual[group]["max_tfidf"] < 0.50
        assert -1 <= actual[group]["max_minilm"] < 0.50
        assert actual[group] == pytest.approx(
            read("screen.json")["retention"][group], abs=1e-5
        )
