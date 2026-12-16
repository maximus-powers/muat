"""Authorization and contrast tests use synthetic metadata only."""

from pathlib import Path
from typing import Any

import pytest

from corpus import MODES, V
from law import CLOSED
from stage2_scorer.evaluate_heldout import consume, contrasts, preflight


def test_preflight(tmp_path: Path) -> None:
    c = tmp_path / "claim"
    r = tmp_path / "receipt"
    with pytest.raises(ValueError):
        preflight("", "same", "same", c, r)
    with pytest.raises(ValueError):
        preflight("approved", "wrong", "same", c, r)
    assert not c.exists()
    preflight("approved", "same", "same", c, r)
    consume(c, {"synthetic": "yes"})
    with pytest.raises(FileExistsError):
        preflight("approved", "same", "same", c, r)
    with pytest.raises(FileExistsError):
        consume(c, {})
    with pytest.raises(FileExistsError):
        preflight("approved", "same", "same", r, c)


def test_primaries() -> None:
    rows: list[dict[str, Any]] = [
        {"mode": m, "method": CLOSED, "rank": V, "probes": 65536, "kl": float(3 - i)}
        for i, m in enumerate(MODES)
    ]
    forecasts = [{**d, "point": d["kl"], "interval": [0.0, 5.0]} for d in rows]
    out = contrasts(rows, forecasts)
    assert out["r2"] == 1 and out["active_minus_scalar"] == -2
    with pytest.raises(ValueError):
        contrasts(rows[:-1], forecasts)
