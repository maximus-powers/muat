"""Offline study fixtures exclude every post-freeze export."""

import shutil
from pathlib import Path

import pytest
import score_frozen as frozen
from stage2_cli import COMMON


@pytest.fixture
def sealed_study(tmp_path: Path) -> Path:
    repo = frozen.ROOT.parents[2]
    fixture = tmp_path / frozen.ROOT.relative_to(repo)
    for directory in (COMMON, *frozen.packages(repo).values()):
        shutil.copytree(
            directory,
            tmp_path / directory.relative_to(repo),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    files = [frozen.ROOT / rel for rel in frozen.verify()["files"]]
    for path in [*files, frozen.MANIFEST, frozen.BINDING]:
        dest = fixture / path.relative_to(frozen.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    assert not list((fixture / "results").glob("heldout*"))
    return fixture
