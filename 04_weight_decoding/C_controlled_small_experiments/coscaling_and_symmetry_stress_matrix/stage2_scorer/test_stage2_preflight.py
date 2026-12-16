from pathlib import Path

import pytest

from stage2_scorer.evaluate_heldout import authorize, claim, replay


def test_exclusive(tmp_path: Path) -> None:
    lock = tmp_path / "synthetic.lock"
    with pytest.raises(ValueError):
        authorize("", "a" * 64, "a" * 64)
    with pytest.raises(ValueError):
        authorize("human:test", "a" * 64, "b" * 64)
    authorize("human:test", "a" * 64, "a" * 64)
    claim(lock, {"synthetic": True})
    with pytest.raises(FileExistsError):
        claim(lock, {"synthetic": True})
    rows = [
        {
            "index": i,
            "optimal": 1.0,
            "low_probes": 2.0,
            "low_rank": 4.0,
            "behavior": 0.5,
            "raw": 3.0,
        }
        for i in range(32)
    ]
    assert replay(rows)["A"]["mean"] == -2
    assert replay(rows)["B"]["mean"] == -2.5
    with pytest.raises(ValueError):
        replay(rows[:-1])


def test_synthetic_pair() -> None:
    import torch

    from circuits import draw, raw, teacher
    from matrix import hypernet
    from stage2_scorer.evaluate_heldout import components

    weights = torch.stack([raw(teacher(i)) for i in range(4)])
    net = hypernet((weights, draw(11, 4 * 128).reshape(4, -1)))
    row = components(
        0,
        91,
        160,
        {
            "optimal": [[77, 64, 1]],
            "low_probes": [[53, 110, 1]],
            "low_rank": [[101, 18, 1]],
        },
        net,
    )
    assert row["optimal"] == pytest.approx(row["behavior"], abs=1e-11)
    assert row["raw"] > 0


def test_bad_binding_never_calls_teachers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from stage2_scorer import evaluate_heldout as scoring

    fake = tmp_path / "binding.json"
    fake.write_text("{}")
    monkeypatch.setattr(scoring, "BINDING", fake)
    monkeypatch.setattr(scoring, "LOCK", tmp_path / "attempt")
    monkeypatch.setattr(
        scoring, "teacher", lambda seed: pytest.fail("Unexpected construction")
    )
    with pytest.raises(ValueError):
        scoring.score("human:test", "b" * 64)
    assert not (tmp_path / "attempt").exists()
