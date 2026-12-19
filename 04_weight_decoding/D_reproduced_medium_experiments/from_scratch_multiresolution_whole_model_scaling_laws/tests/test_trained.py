"""Mutation checks for the fitted cohort and its exclusion decisions."""

from __future__ import annotations

import gzip
import json
from copy import deepcopy

import pytest
from confirmation import binding_for
from design import CORPORA, DEPTHS, PRIMARY, RETRIEVAL, ROSTER, SCALES, design, tasks
from metrics import Row, sha, canonical
from score_frozen import ROOT
from validation import (
    audit_check,
    fit_check,
    inventory,
    layout,
    measured,
    probes,
    provenance,
    trend,
)


@pytest.fixture(scope="module")
def dev() -> Row:
    data: Row = json.loads(gzip.decompress((ROOT / "development.json.gz").read_bytes()))
    return data


def test_grid() -> None:
    assert len(ROSTER) == len(set(ROSTER)) == 24
    assert sum(len(tasks(n)) for n in ROSTER) == 226
    assert "gsm8k" in tasks("neural-pareto")
    assert "gsm8k" not in PRIMARY and "mbpp" not in PRIMARY
    assert len(PRIMARY) == 6
    assert all("gsm8k" not in tasks(n) for n in RETRIEVAL)
    closed = [design(k) for k in RETRIEVAL if k != "open-loop"]
    for key, values in (("depth", DEPTHS), ("probes", SCALES), ("corpus", CORPORA)):
        assert {c[key] for c in closed} == set(values)
    assert all(c["sweeps"] == 4 for c in closed)
    with pytest.raises(ValueError):
        design("unlisted")


def test_scaling() -> None:
    m = {str(x): dict(retention=dict(ppl=80 / x**2)) for x in (1, 2, 8)}
    t = trend([1, 2, 8], list(m), m)
    assert t["slope"] == pytest.approx(-2.0) and t["r_squared"] == pytest.approx(1.0)


def test_immutable_controls(dev: Row) -> None:
    from full_replay import PREVIOUS_DATA

    previous = {k: v for k, v in dev.items() if k != "full1536"}
    assert sha(canonical(previous)) == PREVIOUS_DATA
    old = {k: v for k, v in previous.items() if k != "fitted"}
    old["status"] = "incomplete"
    assert (
        sha(canonical(old))
        == "b87c648b1aeef598f2cacffe063f0221126f5ef80576563670a223ac75319c68"
    )


def test_wrong_split(dev: Row) -> None:
    data = deepcopy(dev["fitted"]["fits"])
    fit_check(data, dev["atlas"])
    data["24"]["crossings"] = 1
    with pytest.raises(ValueError, match="Fit identities"):
        fit_check(data, dev["atlas"])


def test_forged_header(dev: Row) -> None:
    data = deepcopy(dev["fitted"]["inventory"])
    data["headers"][0]["config"] = [16, 64, 256]
    with pytest.raises(ValueError, match="Inventory"):
        inventory(data, dev["atlas"])


def test_provenance(dev: Row) -> None:
    r = deepcopy(dev["fitted"]["prints"]["closed"])
    r["details"]["routing"]["masks"]["mbpp"]["excluded_mass"] = 0.01
    with pytest.raises(ValueError, match="Excluded"):
        layout("closed", r, dev["atlas"])
    r["stored"]["config"]["provenance"][1][0]["block"]["eligible_suites"].append(
        "gsm8k"
    )
    with pytest.raises(ValueError, match="provenance"):
        layout("closed", r, dev["atlas"])


def test_incomplete_pass(dev: Row) -> None:
    rec = dev["fitted"]["prints"]["probe-256"]
    d = deepcopy(rec["details"])
    d["passes"][3]["counts"]["rope_phase_induction"] -= 1
    with pytest.raises(ValueError, match="sweep"):
        probes(rec["design"], d)


def test_suite(dev: Row) -> None:
    data = dev["fitted"]
    rows = deepcopy(data["measurements"]["closed"])
    split = json.loads((ROOT / "splits_manifest.json").read_bytes())
    rows["math_500"]["active_suite"] = "mbpp"
    with pytest.raises(ValueError, match="Suite"):
        measured(
            "closed", rows, rows["retention"]["checkpoint"], split, dev["installations"]
        )


def test_false_certification(dev: Row) -> None:
    data = dev["fitted"]
    record = data["prints"]["closed"]
    audit = deepcopy(data["audits"]["closed"])
    tuples = inventory(data["inventory"], dev["atlas"])
    teachers = [a["raw"] for a in data["fits"]["115060"]["decoder"]["anchors"]]
    assert not audit_check("closed", audit, record, tuples, teachers)["below_limit"]
    k = next(iter(audit["shares"]))
    audit["shares"][k] = 0.0
    with pytest.raises(ValueError, match="effect"):
        audit_check("closed", audit, record, tuples, teachers)
    audit["certificate"] = {}
    with pytest.raises(ValueError, match="rejection"):
        audit_check("closed", audit, record, tuples, teachers)
    assert binding_for(ROOT)["eligible"] is False


def test_wrong_receipt(dev: Row) -> None:
    data = dict(dev["fitted"], jobs=deepcopy(dev["fitted"]["jobs"]))
    data["jobs"][0]["split"] = "heldout"
    with pytest.raises(ValueError, match="eligibility"):
        provenance(data, dev["atlas"])


def test_true_target_and_holdout(dev: Row) -> None:
    from validation import input_check, origin_checks

    data = dev["fitted"]
    assert set(origin_checks(dev)) == {
        "neural-code",
        "neural-math",
        "neural-pareto",
        *RETRIEVAL,
    }
    v = deepcopy(data["prints"]["neural-code"]["details"])
    v["input"] = data["prints"]["neural-math"]["details"]["input"]
    with pytest.raises(ValueError, match="Fingerprint"):
        input_check("neural-code", v, dev)
    v = deepcopy(data["prints"]["blind-2.8b"]["details"])
    v["blind"]["attention_tensors"] = 1
    with pytest.raises(ValueError, match="Blind"):
        input_check("blind-2.8b", v, dev)
    altered = dict(data, components=deepcopy(data["components"]))
    altered["components"]["closed"]["in_operators"] = False
    with pytest.raises(ValueError, match="component"):
        origin_checks(dict(dev, fitted=altered))


def test_one_suite_config(dev: Row) -> None:
    from validation import runtime_check

    data = dev["fitted"]
    original = dev["prints"]["circuit-16"]["sha256"]
    model = data["prints"]["closed"]
    record = deepcopy(data["measurements"]["closed"]["math_500"])
    runtime_check("closed", model, {"math_500": record}, original)
    record["config_sha256"] = data["measurements"]["closed"]["ifeval"]["config_sha256"]
    with pytest.raises(ValueError, match="configuration"):
        runtime_check("closed", model, {"math_500": record}, original)


def test_native_receipt_binding(dev: Row) -> None:
    from artifacts import check_files, manifest

    data = dev["fitted"]
    files = dict(data["files"])
    files["logs/closed/retention/receipt.json"] = "9" * 64
    with pytest.raises(ValueError, match="Measurement receipt"):
        check_files(dict(data, files=files))
    with pytest.raises(ValueError, match="volume path"):
        manifest({"../extra": "0" * 64})
