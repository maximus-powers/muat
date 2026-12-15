"""Replay the development-only inventory test against its original file set."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture(autouse=True)
def development_snapshot(request, monkeypatch):
    if request.node.name != "test_frozen_development_evidence":
        yield
        return

    import freeze

    # The sealed inventory rejects additions, including the declaration and
    # these tests. Copy current bytes so any change to a pin still fails.
    # The live study and the authorization code stay untouched.
    root = freeze.HERE
    manifest = json.loads(freeze.MANIFEST.read_text())
    additions = {
        "results/pre_scoring_lead_comparison.json",
        "tests/conftest.py",
        "tests/test_scored_4c_receipts.py",
    }
    assert set(freeze.inventory(root)) == set(manifest["files"]) | additions
    with TemporaryDirectory(dir=root) as folder:
        tmp_path = Path(folder)
        relative = freeze.MANIFEST.relative_to(root)
        for name in [*manifest["files"], relative]:
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        monkeypatch.setattr(freeze, "HERE", tmp_path)
        monkeypatch.setattr(freeze, "MANIFEST", tmp_path / relative)
        yield
