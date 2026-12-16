from pathlib import Path

import pytest

from runtime import torch
from stage2_scorer.evaluate_heldout import bootstrap, claim_once


def test_exclusive_claim(tmp_path: Path) -> None:
    path = tmp_path / "temporary"
    with pytest.raises(PermissionError):
        claim_once(path, False, "sample")
    assert not path.exists()
    claim_once(path, True, "sample")
    with pytest.raises(FileExistsError):
        claim_once(path, True, "sample")


def test_stratified_constant() -> None:
    values = torch.arange(4, dtype=torch.float64).repeat_interleave(64)
    result = bootstrap(values)
    assert result == {"estimate": 1.5, "lower": 1.5}
    with pytest.raises(ValueError):
        bootstrap(values[:-1])


def test_tamper_rejected(tmp_path: Path) -> None:
    from runtime import digest
    from score_frozen import checks

    data = tmp_path / "records"
    data.write_text("fixed")
    sums = tmp_path / "checksums"
    sums.write_text(f"{digest(data)}  records\n")
    checks(sums)
    data.write_text("changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        checks(sums)
