"""Only generated scores and temporary claims. No evaluation panel is requested."""

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import pytest

from analysis import NAMES, Record, encode, read, summary
from score_frozen import BINDING, MANIFEST, OUTPUTS, ROOT, SCORER, SUMMARY, digest
from stage2_scorer import evaluate_heldout as scorer


def synthetic() -> Record:
    groups = [
        f"{kind}/fixture-{i // 32}"
        for kind, n in [("primitive", 256), ("composition", 512), ("background", 256)]
        for i in range(n)
    ]
    return {
        "groups": groups,
        "arms": {
            name: [
                [
                    int(i % 3 == k % 3),
                    0.25 + k / 10,
                    0.5,
                    int(name == "cosine" and i % 2 == 0),
                ]
                for i in range(len(groups))
            ]
            for k, name in enumerate(NAMES)
        },
    }


def archive(dest: Path) -> None:
    for src, listing in [(ROOT, "SHA256SUMS"), (SCORER, "SHA256SUMS_STAGE2")]:
        directory = dest / src.relative_to(ROOT)
        directory.mkdir(exist_ok=True)
        shutil.copy(src / listing, directory / listing)
        for line in (src / listing).read_text().splitlines():
            name = line.split("  ")[1]
            (directory / name).parent.mkdir(exist_ok=True)
            shutil.copy(src / name, directory / name)


def replay(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-S", "score_frozen.py", "replay", "--verify"],
        cwd=root,
        capture_output=True,
        text=True,
    )


def test_single_use_and_portable_replay() -> None:
    with TemporaryDirectory(dir=ROOT) as folder:
        dest = Path(folder) / "archive"
        archive(dest)
        claim = dest / "temporary.lock"
        results = dest / "results"
        start = dict(
            binding_sha256=digest(BINDING),
            approval="human:synthetic-fixture",
            retries=0,
        )
        choices = read(MANIFEST)["selection"]

        def produce() -> Record:
            assert read(claim) == start
            return synthetic()

        scorer.execute(claim, results, start, choices, produce)
        assert all((results / p).is_file() for p in OUTPUTS)
        assert not (dest / ".git").exists()
        check = replay(dest)
        assert check.returncode == 0, check.stderr
        assert read(results / SUMMARY)["contrasts"]["C"]["passes"]
        with pytest.raises(FileExistsError):
            scorer.execute(dest / "other.lock", results, start, choices, produce)
        altered = read(results / SUMMARY)
        altered["counts"]["composition"] = 0
        (results / SUMMARY).write_bytes(encode(altered))
        assert "Result digest mismatch" in replay(dest).stderr
        (dest / "tasks.py").write_text("# changed")
        assert "Invalid checksum inventory" in replay(dest).stderr


def test_failure_consumes_attempt() -> None:
    with TemporaryDirectory(dir=ROOT) as folder:
        base = Path(folder)
        claim = base / "temporary.lock"

        def fail() -> Record:
            assert claim.exists()
            raise RuntimeError("interrupted")

        with pytest.raises(RuntimeError, match="interrupted"):
            scorer.execute(claim, base, {}, {}, fail)
        with pytest.raises(FileExistsError):
            scorer.execute(claim, base, {}, {}, fail)


def test_invalid_arguments_and_vectors() -> None:
    with pytest.raises(ValueError, match="human"):
        scorer.preflight(digest(BINDING), "")
    with pytest.raises(ValueError, match="binding"):
        scorer.preflight("0" * 64, "human:synthetic-fixture")
    data = synthetic()
    data["arms"]["cosine"].pop()
    with pytest.raises(ValueError, match="Unpaired"):
        summary(data, read(MANIFEST)["selection"])
    assert scorer.MIN_FREE == 15 * 2**30


def test_validation_reproduction() -> None:
    from measure import collect, load_models, runtime
    from develop import STATE
    from tasks import development
    from score_frozen import pack

    if not STATE.is_dir():
        pytest.skip("Local fitted states unavailable")
    assert runtime() == read(MANIFEST)["runtime"]
    vectors = collect(load_models(), development()[2])
    assert (
        pack(vectors)
        == (ROOT / "results" / "validation_paired_vectors.json").read_bytes()
    )
