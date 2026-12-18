from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal
import pytest

import custody
import freeze
import stage2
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
    assert (
        binding.claim_key
        == "atomic_micro_expert_factorization_and_zero_sgd_routers_stage2_v2"
    )
    assert TOKEN == "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + binding.claim_key
    assert authorization(bundle, TOKEN, False)[0] == binding
    with pytest.raises(ValueError):
        authorization(bundle, TOKEN.removesuffix("_v2"), False)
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
    old = tmp_path / folder / "record"
    old.parent.mkdir()
    old.write_bytes(b"historical")
    assert freeze.custody_state() == ZERO
    (tmp_path / "v2" / folder).mkdir(parents=True)
    (tmp_path / "v2" / folder / "record").touch()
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


def test_modal_worker_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    policies: dict[str, tuple[str | None, int, int, bool]] = {}

    def capture(app: modal.App, **options: Any) -> Callable[..., Any]:
        def register(fn: Callable[..., Any]) -> Callable[..., Any]:
            name = options.get("name", fn.__name__)
            assert name not in policies
            policies[name] = (
                options.get("gpu"),
                options["timeout"],
                options["retries"],
                options["nonpreemptible"],
            )
            return fn

        return register

    monkeypatch.setattr(modal.App, "function", capture)
    stage2._build_app()
    assert policies == {
        "coordinator": (None, 7200, 0, True),
        "judge": (None, 3600, 0, True),
        "evaluate_checkpoint": ("L40S", 3600, 0, False),
        "evaluate_large_dictionary": ("L40S", 3600, 0, False),
    }
