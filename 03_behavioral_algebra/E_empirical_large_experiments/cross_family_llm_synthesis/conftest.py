"""Recreate the sealed study for tests that build their own release."""

import json
import shutil
from pathlib import Path

import pytest

from .score_frozen import MANIFEST, ROOT

COMMON = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis"
)


@pytest.fixture
def sealed_study(tmp_path: Path) -> Path:
    repo = ROOT.parents[2]
    mirror = tmp_path / "sealed"
    for source in {ROOT, repo / COMMON}:
        shutil.copytree(
            source,
            mirror / source.relative_to(repo),
            ignore=shutil.ignore_patterns("heldout.json", "__pycache__", ".*"),
        )
    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    for name in manifest["packages"]:
        target = mirror / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
    return mirror / ROOT.relative_to(repo)


@pytest.fixture(autouse=True)
def isolate_release_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = (request.path.name, request.function.__name__)
    if test == ("test_upstream.py", "test_archive"):
        study: Path = request.getfixturevalue("sealed_study")
        monkeypatch.setattr(request.module, "ROOT", study)
        monkeypatch.setattr(request.module, "COMMON", study.parents[2] / COMMON)
    elif test == ("test_custody.py", "test_synthetic_signed_release"):
        # This test derives its source directory from the module path.
        study = request.getfixturevalue("sealed_study")
        monkeypatch.setattr(request.module, "__file__", str(study / "test_custody.py"))
