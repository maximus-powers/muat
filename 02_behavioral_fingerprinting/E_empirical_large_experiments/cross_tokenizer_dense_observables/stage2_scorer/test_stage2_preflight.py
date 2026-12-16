"""Synthetic only. Neither model checkpoints nor reserved examples are needed."""

from pathlib import Path

import pytest

from bank import DOMAINS
from seal import CLAIM, OUTPUT, claim, sha, write
from stage2_scorer.evaluate_heldout import bootstrap, evaluate


def test_synthetic(tmp_path: Path) -> None:
    source = tmp_path / "synthetic.json"
    write(source, {"mock": True})
    pin = sha(source)
    with pytest.raises(PermissionError):
        evaluate(pin, False)
    assert not (tmp_path / CLAIM).exists()
    claim(tmp_path, pin)
    with pytest.raises(FileExistsError):
        claim(tmp_path, pin)
    rows = [
        {
            "uid": -j - 1,
            "domain": DOMAINS[j % 4],
            "answer": 0,
            "teacher": [0.25] * 4,
            "correct": 0,
        }
        for j in range(256)
    ]
    better = [dict(r, correct=int(j % 4 == 1)) for j, r in enumerate(rows)]
    result = bootstrap(better, rows)
    assert result["draws"] == 10000 and result["interval"] == [0.25, 0.25]
    assert result["positive"] and result["estimate"] == 0.25
    assert bootstrap(rows, rows)["interval"] == [0, 0]
    with pytest.raises(ValueError):
        bootstrap(better, rows[::-1])
    write(tmp_path / OUTPUT, result)
    with pytest.raises(FileExistsError):
        write(tmp_path / OUTPUT, result)


def test_wrong_binding_fails_before_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import seal
    import stage2_scorer.evaluate_heldout as scorer

    binding = tmp_path / "binding.json"
    write(binding, {"synthetic": True})
    monkeypatch.setattr(seal, "BINDING", binding)
    monkeypatch.setattr(seal, "STATE", tmp_path)
    monkeypatch.setattr(scorer, "STATE", tmp_path)
    with pytest.raises(ValueError, match="External binding mismatch"):
        evaluate("0" * 64, True)
    assert not (tmp_path / CLAIM).exists()
    write(tmp_path / OUTPUT, {"test": True})
    with pytest.raises(FileExistsError):
        claim(tmp_path, sha(binding))
