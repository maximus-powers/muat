"""Check original paths, source identities and local image inputs offline."""

import json
import shutil
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HILL = "03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_v2"
FRAMES = "04_weight_editing/C_controlled_small_experiments/relation_frame_paraphrase_v4"
CLI = [sys.executable, "-m", "tooling.prescale_readiness", "legacy-layout"]


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    source = tmp_path / "archive"
    for name in (
        "02_behavioral_fingerprinting",
        "03_behavioral_algebra",
        "04_weight_decoding",
        "model_zoo/muat_lib",
        "spaces",
        "tooling",
    ):
        shutil.copytree(
            ROOT / name,
            source / name,
            symlinks=True,
            ignore=shutil.ignore_patterns(
                ".git", "__pycache__", ".lake", ".*_cache", "*.egg-info"
            ),
        )
    assert not (source / ".git").exists()
    return source


def test_manifest_sources_and_packages(archive: Path, tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    build = [*CLI, "--output-dir", str(root)]
    subprocess.run(build, cwd=archive, check=True)
    assert not (root / ".git").exists()
    for manifest, field, size in (
        (root / HILL / "frozen_3bv2_part1_manifest.json", "sources", 14),
        (root / FRAMES / "results/dev_4d_freeze_manifest.json", "inputs_sha256", 29),
    ):
        pins = json.loads(manifest.read_bytes())[field]
        assert len(pins) == size
        for name, digest in pins.items():
            file = root / name
            assert file.resolve() == file
            assert sha256(file.read_bytes()).hexdigest() == digest, name

    # Sorted relative names and SHA-256 values from the three original distributions.
    packages = {
        "03_weight_decoding/weight-decoding": "bfa56d77ba493338093b2222ff2589114bdb052026bf5daafd77861e4159d8e0",
        "04_weight_editing/weight-editing": "612e6009e74d1f13baa9dae61780010f79242c045fcc428c6fcd63489a3ada15",
        "05_behavioral_refinement/behavioral-refinement": "f3fd582242d38603989a9d4d7bc227c21d2a46e84f766343ae4dcb257ee7cd21",
    }
    for name, expected in packages.items():
        package = root / name
        digest = sha256()
        for file in sorted(package.rglob("*")):
            if file.is_file():
                digest.update(
                    f"{file.relative_to(package)} {sha256(file.read_bytes()).hexdigest()}\n".encode()
                )
        assert digest.hexdigest() == expected, name

    for name in ("sane", "alphaedit", "probex", "llm_weight_decoding", "text_to_lora"):
        link = root / "experiments" / name
        assert link.is_symlink() and link.resolve(strict=True).is_relative_to(root)
    repeat = subprocess.run(build, cwd=archive, capture_output=True, text=True)
    assert repeat.returncode != 0 and "empty" in repeat.stderr


def test_mounts(archive: Path, tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    result = subprocess.run(
        [*CLI, "--output-dir", str(root), "--check-mounts"],
        cwd=archive,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)["mounts"]
    assert Counter(Path(row["app"]).parent.name for row in rows) == {
        "yoneda_atlas": 3,
        "sane": 7,
        "alphaedit": 7,
        "yoneda_decode": 2,
        "yoneda_graft": 2,
        "llm_weight_decoding": 3,
    }
    for row in rows:
        assert (root / row["app"]).resolve().is_relative_to(root)
        assert (root / row["source"]).exists()
        assert row["remote_path"].startswith("/")


@pytest.mark.parametrize(
    "missing",
    [
        "spaces/surgical_editor",
        "04_weight_decoding/E_empirical_large_experiments/sequential_edits.py",
    ],
)
def test_rejects_missing_or_empty_mount(archive: Path, missing: str) -> None:
    source = archive / missing
    if source.is_dir():
        shutil.rmtree(source)
    else:
        source.write_bytes(b"")
    failed = subprocess.run(
        [*CLI, "--repo-root", str(archive), "--check-mounts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert failed.returncode != 0
    assert Path(missing).name in failed.stderr


def test_run_from_plain_tree(archive: Path) -> None:
    script = """
import os, sys
from pathlib import Path
root = Path.cwd()
print(root, flush=True)
assert not (root / '.git').exists()
paths = os.environ['PYTHONPATH'].split(os.pathsep)
assert [Path(p).parent.name for p in paths[:4]] == [
    'behavioral-fingerprinting', 'weight-decoding', 'weight-editing', 'behavioral-refinement'
]
assert paths[4] == str(root)
assert all(Path(p).is_dir() for p in paths[:4])
sys.exit(37)
"""
    result = subprocess.run(
        [*CLI, "--run", sys.executable, "-c", script],
        cwd=archive,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 37, result.stderr
    assert not Path(result.stdout.strip()).exists()


def test_historical_suites() -> None:
    if (
        not (ROOT / ".git").exists()
        or subprocess.run(
            [
                "git",
                "cat-file",
                "-e",
                "7357b3450b585b4b2c59931bb1040557c9e3d903^{commit}",
            ],
            cwd=ROOT,
        ).returncode
    ):
        pytest.skip("The relation-frame tests read historical Git objects")
    result = subprocess.run(
        [*CLI, "--", sys.executable, "-m", "pytest", "-q", HILL, FRAMES],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "34 passed" in result.stdout
