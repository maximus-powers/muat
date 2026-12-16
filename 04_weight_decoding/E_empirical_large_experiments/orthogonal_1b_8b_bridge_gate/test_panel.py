"""Stage 1 checks. Never render a reserved prompt here."""

import re
import sqlite3
from collections import Counter
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
from unittest.mock import patch

import pytest

from . import anchors, panel, verifiers


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def test_manifest_and_seal() -> None:
    counts = {"screen": 30, "probe": 60, "fit": 60, "val": 75, "heldout": 75}
    rows = panel.reservations()
    assert len({r.item_id for r in rows}) == len(rows) == 1500
    assert Counter((r.domain, r.split) for r in rows) == {
        (d, s): n for d in panel.DOMAINS for s, n in counts.items()
    }
    owners: dict[str, str] = {}
    for row in rows:
        assert owners.setdefault(row.cluster_id, row.split) == row.split
    reserved = {r.item_id for r in rows if r.split == "heldout"}
    with patch.object(panel, "_render", wraps=panel._render) as render:
        with pytest.raises(PermissionError):
            panel.load_split("heldout")
        assert not render.called
        opened = panel.load_open_splits()
        assert set(opened) == set(counts) - {"heldout"}
        assert render.call_count == 1125
        assert all(c.args[0].item_id not in reserved for c in render.call_args_list)
    assert {i.item_id for items in opened.values() for i in items} == {
        r.item_id for r in rows
    } - reserved
    assert panel.load_open_splits() == opened


def test_all_open_references() -> None:
    length_credit = Fraction()
    hashes: set[bytes] = set()
    stems: set[str] = set()
    seen: Counter[str] = Counter()
    for split, items in panel.load_open_splits().items():
        for item in items:
            seen[item.domain] += 1
            assert item.split == split
            digest = sha256(item.prompt.encode()).digest()
            assert digest not in hashes
            hashes.add(digest)
            stem = normalize(item.prompt.split("\nA) ")[0])
            assert stem not in stems
            stems.add(stem)
            assert item.choices == tuple("ABCD")
            assert len({len(x.encode()) for x in item.choices}) == 1
            assert len(set(item.options)) == 4
            assert all(
                f"\n{k}) {v}" in item.prompt
                for k, v in zip(item.choices, item.options, strict=True)
            )
            valid = [k for k in item.choices if panel.verify(item, k)]
            assert len(valid) == 1, item.item_id
            shortest = min(len(x.encode()) for x in item.choices)
            tied = [x for x in item.choices if len(x.encode()) == shortest]
            length_credit += Fraction(int(valid[0] in tied), len(tied))
            assert item.answer == (None if split == "fit" else valid[0])
            assert not panel.verify(item, "Z")
            case = panel._case(item.reservation)
            if isinstance(case, verifiers.PythonCase):
                assert len(case.examples) >= 4
                assert sum(all(case.assertions(o)) for o in item.options) == 1
            if isinstance(case, verifiers.SQLCase):
                with closing(sqlite3.connect(":memory:")) as connection:
                    case.populate(connection)
                    results = [tuple(connection.execute(o)) for o in item.options]
                assert len(set(results)) == 4
                assert results[item.choices.index(valid[0])] == case.target
            if isinstance(case, verifiers.LogicCase):
                assert case.models and 6 <= case.size <= 8
                assert sum(case.accepts(o) for o in item.options) == 1
            if item.domain == "clinical_pharmacology_qa":
                assert len({len(o.encode()) for o in item.options}) == 1
    assert length_credit / seen.total() == Fraction(1, 4)
    assert seen == {d: 225 for d in panel.DOMAINS}


def test_anchor_sets() -> None:
    groups = anchors.CALIBRATION, anchors.UNSEEN_GENERAL, anchors.UNSEEN_TECHNICAL
    assert tuple(map(len, groups)) == (64, 32, 32)
    passages = [normalize(p) for group in groups for p in group]
    assert len(set(passages)) == 128
    assert all(
        len(p.split()) >= 16 and not re.search(r"[?]|\b[abcd]\)", p) for p in passages
    )


def test_reserved_dispatch_denied() -> None:
    reserved = next(r for r in panel.reservations() if r.split == "heldout")
    with pytest.raises(PermissionError):
        panel._case(reserved)
    with patch.object(panel, "_case") as case:
        with pytest.raises(PermissionError):
            panel.load_split("heldout")
        case.assert_not_called()


def test_open_capture_inputs() -> None:
    from . import capture_open_splits as capture

    with patch.object(panel, "_render", wraps=panel._render) as render:
        items, prose = capture.inputs()
    assert len(items) == render.call_count == 1125
    assert all(
        c.args[0].split in ("screen", "probe", "fit", "val")
        for c in render.call_args_list
    )
    assert len(prose) == 128
    assert len(capture.revisions()) == 8
    assert "Qwen/Qwen2.5-7B" not in capture.revisions()


def test_full_vocabulary_probability_and_conditional_entropy() -> None:
    import torch

    from .observables import measures

    logits = torch.log(torch.tensor([[1.0, 2.0, 3.0, 4.0, 10.0]]))
    data = measures(logits, [3, 1, 0, 2], [0, 1, 2])
    probs = torch.tensor([[0.2, 0.1, 0.05, 0.15]])
    torch.testing.assert_close(data["choice_log_probs"], probs.log())
    torch.testing.assert_close(data["byte_nll"], -probs.log())
    assert data["prediction"].item() == 0
    cond = probs * 2
    torch.testing.assert_close(data["choice_entropy"], -(cond * cond.log()).sum(1))
    torch.testing.assert_close(
        data["clr"], logits[:, :3] - logits[:, :3].mean(1, keepdim=True)
    )


def test_reference_examples() -> None:
    # Independent small cases pin the conventions of the synthetic tasks.
    assert verifiers.math_case("paths", 0).target == str(3432 - 1001)
    assert verifiers.math_case("roots", 0).target == str(16 - 48 + 18 + 56)
    assert verifiers.clinical_case("clearance", 0).target == "00035/00022"
    assert verifiers.clinical_case("efficacy", 0).target == "00004/00015"
    assert verifiers.clinical_case("buffer", 0).target == "00020/00011"
    assert verifiers.sql_case("hierarchy", 0).target == ((12 * 11 + 71,),)
    with pytest.raises(ValueError):
        verifiers.python_case("heap", 0).assertions("invalid")


def test_download_allowlist_and_disk_reserve() -> None:
    import shutil
    from pathlib import Path
    from types import SimpleNamespace

    from . import capture_open_splits as capture

    with patch.object(capture, "hf_hub_download") as fetch:
        with pytest.raises(ValueError):
            capture.download(
                "Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", Path(".")
            )
        with pytest.raises(ValueError):
            capture.download(capture.CODER, "0" * 40, Path("."))
        fetch.assert_not_called()
    with patch.object(
        shutil, "disk_usage", return_value=SimpleNamespace(free=22 * 2**30 - 1)
    ):
        with pytest.raises(OSError):
            capture.reserve()


def test_domain_metrics_and_letter_bias() -> None:
    import torch

    from . import capture_open_splits as capture

    rows = [
        panel.Item(panel.Reservation("test", "val", family, i), "", (), answer)
        for i, (family, answer) in enumerate(zip("aabb", "ABCC", strict=True))
    ]
    data = {
        "byte_nll": torch.arange(16).reshape(4, 4),
        "prediction": torch.tensor([0, 0, 2, 2]),
        "choice_entropy": torch.zeros(4),
    }
    result, hits = capture.score(rows, [0, 1, 2, 3], data)
    assert hits == {0, 2, 3}
    assert result["accuracy"] == 0.75
    assert result["byte_nll"] == (0 + 5 + 10 + 14) / 4
    assert result["family_permutation_accuracy"] == 0.75
    for split in ("probe", "fit"):
        closed = panel.Item(panel.Reservation("test", split, "a", 0), "", (), None)
        with pytest.raises(ValueError):
            capture.score([closed], [0], data)


def test_specialist_overlap_and_ceiling() -> None:
    from . import capture_open_splits as c

    hits = {c.CODER: {0, 1}, c.MATH: {0, 2}, c.SMOL: {0}, c.TINY: set(range(19))}
    comparison = c.comparison(hits, 20)
    assert not comparison["below_95_percent"]
    assert comparison["specialist_leaders"] == [c.CODER, c.MATH]
    assert comparison["specialist_union_correct"] == 3
    assert comparison["specialist_unique_correct"] == {c.CODER: 1, c.MATH: 1, c.SMOL: 0}
