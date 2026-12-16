"""Synthetic preflight tests never touch the live claim or protected rows."""

from pathlib import Path

import pytest
import torch

import seal
from panel import CLAIM, keys, oracle, require_access
from seal import require_sealed
from stage2_scorer import evaluate_heldout as scorer


def test_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not CLAIM.exists()
    p = tmp_path / "claim"
    monkeypatch.setattr(seal, "CLAIM", p)
    require_sealed()
    scorer.claim_once(p, "synthetic")
    with pytest.raises(FileExistsError):
        scorer.claim_once(p, "again")
    with pytest.raises(PermissionError):
        require_sealed()
    assert p.read_text() == "synthetic\n"


def test_bad_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "binding"
    p.write_text("fixture")
    monkeypatch.setattr(scorer, "BINDING", p)
    with pytest.raises(PermissionError):
        scorer.evaluate("wrong")
    assert not CLAIM.exists()


def test_no_oracle() -> None:
    with pytest.raises(PermissionError):
        oracle(keys("fit")[0])
    with pytest.raises(PermissionError):
        require_access(("synthetic", -1))


def test_stratification() -> None:
    v = torch.arange(4, dtype=torch.double).repeat_interleave(64)
    assert scorer.paired(v) == {"estimate": 1.5, "lower": 1.5}
    with pytest.raises(ValueError):
        scorer.paired(v[:100])


def test_matched_contrast_requires_both_caps() -> None:
    win = torch.ones(256, dtype=torch.double)
    tie = torch.zeros_like(win)
    for routed, iso, ratios, expected in (
        (win, tie, (1.005, 1.005), True),
        (win, tie, (1.006, 1.0), False),
        (win, tie, (1.0, 1.006), False),
        (tie, tie, (1.0, 1.0), False),
    ):
        result = scorer.matched_contrast(routed, iso, *ratios)
        assert result["survives_matching"] is expected


def test_disk_reserve_checked_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binding = tmp_path / "binding"
    binding.write_text("fixture")
    claim = tmp_path / "claim"
    monkeypatch.setattr(scorer, "BINDING", binding)
    monkeypatch.setattr(scorer, "CLAIM", claim)
    monkeypatch.setattr(scorer, "verify", dict)
    monkeypatch.setattr(scorer, "disk", lambda: 27.0)
    with pytest.raises(OSError, match="reserve"):
        scorer.evaluate(seal.sha(binding))
    assert not claim.exists()
