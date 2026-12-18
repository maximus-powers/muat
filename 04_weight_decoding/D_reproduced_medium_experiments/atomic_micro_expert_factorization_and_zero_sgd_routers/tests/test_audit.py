from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from weight_decoding import resilient_stage2_custody as resilient

import custody
import freeze
from custody import TEST_TOKEN, TOKEN, audit_record, authorization, bind
from freeze import grid, selected
from score_frozen import ZERO, canonical
from summarize import winner


def test_matching_independent_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for f in ("dev_freeze_manifest.json", "scorer_binding.json"):
        (bundle / f).write_bytes(b"unscored")
    cache = tmp_path / "cache"
    spool = tmp_path / "spool"
    (cache / "stage1").mkdir(parents=True)
    (spool / "preclaim").mkdir(parents=True)
    monkeypatch.setattr(custody, "CACHE", cache)
    monkeypatch.setattr(custody, "SPOOL", spool)
    binding = bind(bundle, False)
    target = spool / "preclaim" / (binding.claim_key + ".json")
    with pytest.raises(FileNotFoundError):
        authorization(bundle, TOKEN, False)
    row = audit_record(bundle, binding, False)
    changes: list[dict[str, Any]] = [
        {"independent": False},
        {"synthetic": True},
        {"verdict": "pending"},
    ]
    for change in changes:
        target.write_bytes(canonical({**row, **change}))
        with pytest.raises(ValueError):
            authorization(bundle, TOKEN, False)
    target.write_bytes(canonical(row))
    with pytest.raises(ValueError):
        authorization(bundle, TEST_TOKEN, False)
    with pytest.raises(ValueError):
        authorization(bundle, TEST_TOKEN, True)
    (bundle / "scorer_binding.json").write_bytes(b"changed")
    with pytest.raises(ValueError):
        authorization(bundle, TOKEN, False)
    assert list(cache.iterdir()) == [cache / "stage1"]


@pytest.mark.parametrize(
    "folder", ["tokens", "claims", "bindings", "exports", "commitments"]
)
def test_nonempty_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    monkeypatch.setattr(freeze, "VOLUME", tmp_path / "stage1")
    assert freeze.custody_state() == ZERO
    (tmp_path / folder).mkdir()
    (tmp_path / folder / "record").touch()
    with pytest.raises(ValueError):
        freeze.custody_state()


def test_selection_and_complete_contrasts() -> None:
    def result(macro: float, ppl: float, bytes_: int) -> dict[str, Any]:
        return dict(
            macro=macro, guard=dict(ppl=ppl), cost=dict(resident_expert_bytes=bytes_)
        )

    data = {
        "stock": result(0.40, 20, 0),
        "mergekit": result(0.50, 21, 500),
        "static": result(0.50, 20, 0),
        "full_width": result(0.60, 21, 400),
    }
    tracks = {}
    for family in grid():
        tracks[family] = {"selected": "stock"}
        for i in (1, 4, 8):
            data[family + "_" + str(i)] = result(0.50, 20, 100)
    lead = "aligned_512_1024_ridge_4"
    data[lead] = result(0.52, 19, 100)
    data["aligned_512_1024_shuffled_4"] = result(0.54, 19, 100)
    data["raw_512_1024_cosine_4"] = result(0.56, 19, 100)
    picks = selected(data, tracks)
    assert picks[3] == lead
    assert len(picks) == 22 and len(set(picks)) == len(picks)
    assert "aligned_512_1024_shuffled_4" in picks
    assert "raw_512_1024_cosine_8" in picks
    values = {
        "a": result(0.50, 20, 100),
        "b": result(0.50, 19, 150),
        "c": result(0.50, 19, 100),
        "d": result(0.50, 19, 100),
    }
    assert winner(values, list(reversed(values))) == "c"


def test_all_modal_timeouts_and_retry_policy() -> None:
    # Include the shared worker factory as well as decorated functions.
    tree = ast.parse((Path(__file__).parents[1] / "stage2.py").read_text())
    timeouts = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "app.function":
            continue
        options = {kw.arg: kw.value for kw in node.keywords}
        assert ast.unparse(options[None]) == "resilient.worker_options()"
        assert resilient.worker_options() == {"retries": 0, "nonpreemptible": True}
        timeout = ast.literal_eval(options["timeout"])
        assert timeout >= 3600
        assert timeout == (7200 if "max_containers" in options else 3600)
        timeouts.append(timeout)
    assert sorted(timeouts) == [3600, 3600, 7200]
