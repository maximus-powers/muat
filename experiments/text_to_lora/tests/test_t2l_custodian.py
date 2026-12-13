"""Generalist test-label custody and exposure registry checks."""

from pathlib import Path


def test_custodian_seals_gold_until_freeze(tmp_path: Path) -> None:
    from muat.generalist_custodian import (
        LabelCustodian,
        SealedLabelError,
        load_opened_ledger,
        record_opened_items,
    )

    row = {
        "item_id": "fam:test0",
        "pillar": "science_math",
        "cluster_id": "fam",
        "sub_benchmark": "fam",
        "prompt": "2 + 3 = ?",
        "gold": {"reference": "5"},
    }
    cust = LabelCustodian([row])
    assert cust.sealed and cust.reservation[0]["scorer_kind"] == "numeric_exact"
    assert "gold" not in cust.reservation[0]
    try:
        cust.gold("fam:test0")
        raise AssertionError("gold must stay sealed before the dev freeze")
    except SealedLabelError:
        pass
    cust.unseal("a" * 64)
    assert cust.gold("fam:test0") == {"reference": "5"}
    record_opened_items(tmp_path, cust.reservation, run_label="a" * 64)
    assert load_opened_ledger(tmp_path)["item_ids"] == ["fam:test0"]


def test_exposure_index_is_committed_and_required(tmp_path: Path) -> None:
    from muat.generalist_custodian import exposed_livecodebench_ids, load_exposure_index

    index = load_exposure_index()
    assert index["n_items"] == 640
    assert len(exposed_livecodebench_ids(index)) == 64
    try:
        load_exposure_index(tmp_path / "missing.json")
        raise AssertionError("a missing exposure index must fail closed")
    except FileNotFoundError:
        pass
