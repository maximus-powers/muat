"""Rehearse the actual post-measurement path on an isolated synthetic catalog."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from reserved import score
from score_frozen import config, digest, emit, make_receipt, read, replay
from verify_mounts import copy_mounts, synthetic_export

ROOT = Path(__file__).resolve().parents[1]


def portable(study: Path) -> str:
    return subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py"], cwd=study, env={}, text=True
    ).strip()


def test_confirmation(tmp_path: Path) -> None:
    from diagnostics import study as atlas

    study = copy_mounts(ROOT, tmp_path)
    assert not (study.parents[2] / ".git").exists()
    assert portable(study) == "Development freeze verified. Stage 2 remains sealed."
    output = study / "heldout"
    synthetic_export(study, output)
    receipt = read(output / "heldout_receipt.json")
    (study / "heldout_commitment.sha256").write_text(
        receipt["claim_commitment_sha256"] + "\n"
    )
    assert portable(study) == "Held-out replay verified."
    payload = read(output / "heldout_vectors.json")
    rows = payload["rows"]
    assert rows[0]["chat_template_status"] == "missing_chat_template_raw_fallback"
    assert rows[100]["status"] == "infrastructure" and "eligibility" not in rows[100]
    assert len(payload["charts"]["isotropic"]["pairs"]["audio-text"]["grid"]) == 96
    measured = [r for r in rows if r["status"] == "measured"]
    assert len(measured) == 100
    for row in measured:
        cells = row["eligibility"]
        assert len(cells) == 13
        assert {cell["gap"] for cell in cells.values()} == {2.0, 3.0}
        assert all(c["eligible"] == (c["gap"] == 2.0) for c in cells.values())

    # Exercise the open retrieval and sizing diagnostics on synthetic rows only.
    headers = [
        {
            "repo": r["repo"],
            "revision": r["revision"],
            "architecture": [4, 64, 128, 2],
            "parameters": i + 1,
            "parent_eligible": True,
        }
        for i, r in enumerate(measured)
    ]
    measured[1]["fingerprint"] = measured[0]["fingerprint"]
    result = atlas(measured, headers, config(study)["cosine_distance"], set())
    assert result["open"]["recall"] == pytest.approx(1.0)
    assert result["sizing"][0]["match"] == measured[1]["repo"]
    assert result["sizing"][0]["viable"] is True

    # Even a self-consistently rehashed export must reconstruct each Min-K cell.
    payload = read(output / "heldout_vectors.json")
    cell = next(iter(payload["rows"][0]["eligibility"].values()))
    cell["eligible"] = not cell["eligible"]
    emit(output / "heldout_vectors.json", payload)
    bound = digest(study / "scorer_binding.json")
    emit(output / "heldout_receipt.json", make_receipt(output, bound))
    with pytest.raises(ValueError, match="eligibility mismatch"):
        replay(study, output, bound)


@pytest.mark.parametrize(
    ("records", "reason"),
    [
        ([], "range_http_503"),
        ([{"error": "infrastructure", "reason": "http_429"}] * 495, "http_429"),
        ([{"gate": "collapsed"}], "collapsed"),
        ([{"fingerprint": []}], "canaries required"),
        ([{"canaries": {}}], "canaries required"),
    ],
)
def test_no_donors(
    records: list[dict[str, Any]], reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = Mock()
    monkeypatch.setattr("eligibility.eligibility", matrix)
    extract = Mock()
    with pytest.raises(ValueError, match=reason):
        score(ROOT, [{"status": "range_http_503"}], records, extract)
    matrix.assert_not_called()
    extract.assert_not_called()


def test_single_donor() -> None:
    from develop import measured_donors
    from eligibility import eligibility

    row = next(
        r for r in read(ROOT / "results/open.json")["rows"] if "fingerprint" in r
    )
    donors = measured_donors([{"reason": "http_429"}, row], [])
    assert donors == [row]
    assert eligibility(donors) == {
        row["repo"]: read(ROOT / "results/eligibility.json")[row["repo"]]
    }


def test_partial_coverage_stops_before_min_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shutil import copyfile

    root = tmp_path / "domain/experiments/fixture"
    (root / "results").mkdir(parents=True)
    copyfile(ROOT / "results/development.json", root / "results/development.json")
    monkeypatch.setattr("reserved.config", lambda _: config(ROOT))
    headers = [
        {
            "repo": f"fixture/donor{i}",
            "revision": f"{i:040x}",
            "stage": 2,
            "status": "eligible" if not i else "incompatible",
        }
        for i in range(5000)
    ]
    import json

    (root / "manifest.json").write_text(json.dumps(headers))
    row = next(
        r for r in read(ROOT / "results/open.json")["rows"] if "fingerprint" in r
    )
    matrix = Mock()
    monkeypatch.setattr("eligibility.eligibility", matrix)
    extract = Mock()
    with pytest.raises(ValueError, match="reserved coverage"):
        score(root, headers, [dict(row, repo=headers[0]["repo"])], extract)
    matrix.assert_not_called()
    extract.assert_not_called()
