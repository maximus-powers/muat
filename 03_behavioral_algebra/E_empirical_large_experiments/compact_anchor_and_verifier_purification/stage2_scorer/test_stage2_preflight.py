from pathlib import Path

import pytest

from score_frozen import check_files
from stage2_scorer.evaluate_heldout import authorize


def test_closed_by_default() -> None:
    with pytest.raises(PermissionError):
        authorize(None, "a" * 64)
    with pytest.raises(PermissionError):
        authorize("a" * 64, "b" * 64)


def test_tamper(tmp_path: Path) -> None:
    f = tmp_path / "record"
    f.write_text("edited")
    with pytest.raises(ValueError):
        check_files(tmp_path, {"record": "0" * 64})
