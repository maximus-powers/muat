"""Test the exact release as a plain archive, without importable project packages."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from score_frozen import read

STUDY = Path(__file__).resolve().parents[1]


def test_plain_archive(tmp_path: Path) -> None:
    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )

    shutil.copyfile(STUDY / "SHA256SUMS", tmp_path / "SHA256SUMS")
    for line in (tmp_path / "SHA256SUMS").read_text().splitlines():
        _, name = line.split("  ")
        assert Path(name).name == name
        shutil.copyfile(STUDY / name, tmp_path / name)
    assert not (tmp_path / ".git").exists()
    result = run()
    assert result.returncode == 0
    assert (
        result.stdout.strip() == "Development freeze verified. Stage 2 remains sealed."
    )
    for file in (
        "scorer_binding.json",
        "dev_freeze_manifest.json",
        "score_frozen.py",
        "comparison.md",
        "packages.json",
    ):
        path = tmp_path / file
        saved = path.read_bytes()
        path.write_bytes(saved + b"\n")
        assert run().returncode == 1
        path.write_bytes(saved)


def test_report_replays() -> None:
    from report import comparison
    from summarize import stock_sanity

    m = read(STUDY / "dev_freeze_manifest.json")
    assert comparison(m) == (STUDY / "comparison.md").read_text()
    assert stock_sanity(m["results"]["stock"]) == m["stock_standardized_differences"]
    assert m["checkpoints"]["stock"]["files"] == m["checkpoints"]["stock_32"]["files"]
    assert set(m["results"]) == set(m["checkpoints"])
    assert {m["results"][n]["guard"]["count"] for n in m["results"]} == {128}
