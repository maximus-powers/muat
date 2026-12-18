"""Require scored exports, independent pins and the shared source inventory."""

import shutil
from pathlib import Path

import pytest

from tooling.prescale_readiness._omnimodal_pins import FLAGSHIP, HUB_ATLAS, OMNIMODAL
from tooling.prescale_readiness.circuits import stage_pinned
from tooling.prescale_readiness.confirmations import (
    flagship_summary,
    verify_package_sources,
)
from tooling.prescale_readiness.replay import read

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("path", "name"),
    [(path, name) for path, pins in OMNIMODAL.items() for name in pins]
    + [(path, "score_frozen.py") for path in OMNIMODAL]
    + [(FLAGSHIP, "stage2_recovery/recovery_binding.json")],
)
def test_missing_or_modified_evidence(tmp_path: Path, path: Path, name: str) -> None:
    source = tmp_path / "source"
    shutil.copytree(ROOT / path, source / path)
    file = source / path / name
    file.unlink()
    with pytest.raises(FileNotFoundError):
        stage_pinned(source, path, tmp_path / "missing", OMNIMODAL[path])
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match=name):
        stage_pinned(source, path, tmp_path / "changed", OMNIMODAL[path])


def test_workspace_drift(tmp_path: Path) -> None:
    spec = read(ROOT / HUB_ATLAS / "packages.json")
    assert spec == read(ROOT / FLAGSHIP / "packages.json")
    for name in spec["files"]:
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy)
    verify_package_sources(tmp_path, spec)
    copy.write_bytes(b"changed")
    with pytest.raises(ValueError, match="package sources"):
        verify_package_sources(tmp_path, spec)


@pytest.mark.parametrize("kind", ["sealed", "synthetic"])
def test_only_production_counts(kind: str) -> None:
    with pytest.raises(ValueError, match="confirmation evidence"):
        flagship_summary({"kind": kind})
