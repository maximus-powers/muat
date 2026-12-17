"""No network is needed for intervention or replay tests."""

import json
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from .score_frozen import BINDING, MANIFEST, verify

ROOT = Path(__file__).resolve().parent
COMMON = (
    ROOT.parents[2]
    / "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis"
)


def test_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(COMMON))
    impl = import_module(__package__ + ".intervention")
    rng = torch.Generator().manual_seed(24)

    def matrix(n: int, width: int) -> torch.Tensor:
        return torch.randn(n, width, dtype=torch.float64, generator=rng)

    x, z = matrix(80, 32), matrix(80, 48)
    inputs = [matrix(64, 48) for _ in impl.DONORS]
    report: dict[str, Any] = {}
    fit = [f"probe {i} on topic {i % 4}" for i in range(32)]
    delta = impl.target(x, z, inputs, fit, report)
    assert delta.shape == (32, 48) and torch.isfinite(delta).all() and delta.norm() > 0
    if impl.MULTILAYER:
        from unittest.mock import Mock

        model = Mock()
        model.get_output_embeddings.return_value.weight = matrix(48, 32)
        sites = [Mock(weight=torch.zeros(32, 64)) for _ in range(2)]
        update = impl.couple(
            sites,
            [matrix(80, 64) for _ in sites],
            x,
            z,
            inputs[0],
            list(range(48)),
            model,
            32,
        )
        assert update.norm() > 0 and all(site.weight.norm() > 0 for site in sites)


def test_archive(tmp_path: Path) -> None:
    repo = ROOT.parents[2]
    archive = tmp_path / ROOT.relative_to(repo)
    manifest_data = json.loads((ROOT / MANIFEST).read_bytes())
    for name in manifest_data["packages"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
    if ROOT != COMMON:
        shutil.copytree(
            COMMON,
            tmp_path / COMMON.relative_to(repo),
            ignore=shutil.ignore_patterns(".*", "__pycache__"),
        )
    shutil.copytree(ROOT, archive, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    actual = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py"], cwd=archive, text=True
    )
    assert actual.strip() == "Development freeze verified. Stage 2 remains sealed."
    manifest = verify(archive)
    assert manifest["study"] == ROOT.name
    assert (
        json.loads((archive / BINDING).read_bytes())["claim_key"]
        == ROOT.name + ":upstream_v1:stage2"
    )
    package = tmp_path / next(iter(manifest_data["packages"]))
    original_file = package.read_bytes()
    package.write_bytes(original_file + b" ")
    with pytest.raises(ValueError, match="Package inventory"):
        verify(archive)
    package.write_bytes(original_file)
    partial = archive / "results/heldout.json"
    partial.write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        verify(archive)
    partial.unlink()
    for file in (
        MANIFEST,
        "intervention.py",
        "results/edit.json",
        "results/screen.json",
        "results/stock_tokens.json",
    ):
        path = archive / file
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError):
            verify(archive)
        path.write_bytes(original)
