"""Synthetic-only checks of the paired statistic and single attempt."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from integrity import check_files, sha
from stage2_scorer.evaluate_heldout import claim_once, paired


def test_stage2_preflight(tmp_path: Path) -> None:
    labels = torch.arange(256) % 4
    right = torch.eye(4)[labels]
    wrong = right.roll(1, 1)
    predictions = {
        "native": right,
        "prior": wrong,
        "small_base": wrong,
        "compact_base": wrong,
        "small_gate": right,
        "compact_gate": wrong,
    }
    ratios = {name: 1.0 for name in predictions}
    ratios["compact_gate"] = 1.006
    path = tmp_path / "unseal.lock"
    claim_once(
        path,
        "synthetic",
        lambda: paired(predictions, labels, torch.arange(256), ratios),
    )
    result = load_file(tmp_path / "paired.safetensors")
    assert result["A.delta"].tolist() == [1.0] * 256
    assert result["B.delta"].tolist() == [0.5] * 256
    assert result["A.adjusted"] == 0.00002
    assert result["B.adjusted"] == 1.0
    with pytest.raises(FileExistsError):
        claim_once(path, "synthetic", dict)
    expected = {path.name: sha(path)}
    check_files(tmp_path, expected)
    path.write_text("changed")
    with pytest.raises(ValueError):
        check_files(tmp_path, expected)


def test_failure_consumes_claim(tmp_path: Path) -> None:
    path = tmp_path / "unseal.lock"

    def fail() -> dict[str, torch.Tensor]:
        raise RuntimeError

    with pytest.raises(RuntimeError):
        claim_once(path, "synthetic", fail)
    with pytest.raises(FileExistsError):
        claim_once(path, "synthetic", fail)
