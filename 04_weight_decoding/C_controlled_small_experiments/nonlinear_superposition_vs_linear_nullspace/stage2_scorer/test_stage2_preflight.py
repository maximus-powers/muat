"""Use only invented scores and an isolated, disposable claim namespace."""

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from collections.abc import Iterator
import pytest
from stage2_scorer import evaluate_heldout as evaluator
from score_frozen import ROOT, STAGE, Row, read, encoded, digest, checksums, inference


def invented(manifest: Row, state: Row) -> list[Row]:
    assert state == {}
    assert evaluator.LOCK.exists()
    assert read(evaluator.LOCK)["binding_sha256"] == digest(evaluator.BINDING)
    rows = []
    for cell in range(8):
        m = 8 * 2 ** (cell // 2)
        key = manifest["linear_choice"][str(m)]
        ref = key[7:].rsplit("_", 1)[0]
        for i in range(4):
            start = manifest["heldout_start"] + 1000 * cell
            names = (
                ["clean", "mean", "shuffled", key]
                + ["delta_" + b for b in manifest["bases"]]
                + [f"scratch_{k}" for k in (0, 4, 16, 64)]
            )
            scores = {}
            for j, name in enumerate(names):
                v = 0.01 * (j + 1 + i)
                scores[name] = dict(
                    task=v, background=v, mse=v, kl=v, drift=v, probe_drift=0.0
                )
            rows.append(
                dict(
                    seed=start + 10 * i,
                    partner=start + 10 * (i ^ 1),
                    m=m,
                    s=(0.02, 0.05)[cell % 2],
                    scores=scores,
                    diagnostics={ref: dict(clean_drift=0.01, cap=0.01)},
                    orientation={"gate_rms_cosine": 0.25},
                )
            )
    return rows


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    with TemporaryDirectory(dir=ROOT, prefix=".preflight-") as directory:
        project = Path(directory)
        root = project / "04_weight_decoding/C_controlled_small_experiments" / ROOT.name
        stage = root / STAGE.name
        for source, sums in ((ROOT, "SHA256SUMS"), (STAGE, "SHA256SUMS_STAGE2")):
            for line in (source / sums).read_text().splitlines() + ["  " + sums]:
                path = source / line.split("  ", 1)[1]
                dest = root / path.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        lock = project / "synthetic.lock"
        binding = stage / "scorer_binding.json"
        binding.write_text(encoded(read(binding) | {"lock": str(lock)}))
        (stage / "SHA256SUMS_STAGE2").write_text(checksums(stage, True))
        import score_frozen

        for module in (evaluator, score_frozen):
            monkeypatch.setattr(module, "ROOT", root)
            monkeypatch.setattr(module, "STAGE", stage)
            monkeypatch.setattr(module, "RESULTS", root / "results")
        monkeypatch.setattr(evaluator, "PROJECT", project)
        monkeypatch.setattr(evaluator, "LOCK", lock)
        monkeypatch.setattr(evaluator, "BINDING", binding)
        monkeypatch.setattr(evaluator, "runtime", lambda manifest: {})
        monkeypatch.setattr(evaluator, "score", invented)
        yield root


def args() -> list[str]:
    return [
        "--claim-binding-sha256",
        digest(evaluator.BINDING),
        "--human-authorization",
        "human:synthetic",
    ]


def test_fail_closed(isolated: Path) -> None:
    for missing in (args()[:2], args()[2:]):
        with pytest.raises(SystemExit):
            evaluator.main(missing)
    for invalid in (
        args()[:-1] + ["human: "],
        args()[:-1] + ["automatic"],
        [args()[0], "bad", *args()[2:]],
    ):
        with pytest.raises(ValueError):
            evaluator.main(invalid)
    (isolated / "blocks.py").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        evaluator.main(args())
    assert not evaluator.LOCK.exists()


def test_no_retry_after_failure(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        assert evaluator.LOCK.exists()
        raise RuntimeError("interrupted")

    monkeypatch.setattr(evaluator, "score", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluator.main(args())
    with pytest.raises(FileExistsError):
        evaluator.main(args())


def test_archive_replay(isolated: Path) -> None:
    assert not (isolated / ".git").exists()
    evaluator.main(args())
    command = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    result = subprocess.run(
        command, cwd=isolated, check=True, capture_output=True, text=True
    )
    assert result.stdout == "Held-out replay verified.\n"
    (isolated / "results/heldout_summary.json").write_text("{}")
    assert subprocess.run(command, cwd=isolated, capture_output=True).returncode != 0


def test_exact_swaps_and_bootstrap() -> None:
    stats = inference([[-1.0, 0.0, 1.0, -1.0]] * 16)
    assert stats["A"]["supported"] and not stats["B"]["supported"]
    assert not stats["C"]["supported"]
    assert stats["exact_swap_p"] == 1 / 65536


def test_numerical_path_on_invented_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    import blocks
    from generators import Generator

    torch.set_num_threads(2)
    torch.manual_seed(79)

    def fixture(start: int, count: int, base: torch.Tensor) -> blocks.Cohort:
        assert start == -1 and count == 4
        p = torch.randn(8, 128, 16).repeat_interleave(4, 0)
        x = torch.randn(32, 256, 16)
        w = base.repeat_interleave(4, 0)
        return blocks.Cohort(
            p, 0.95 * p, x, 0.95 * x, w, blocks.block(w, p[:, None]), list(range(32))
        )

    monkeypatch.setattr(blocks, "cohort", fixture)
    choices = {str(m): "linear_tangled_A_16" for m, _ in blocks.GRID}
    state = dict(
        clean=Generator(False).state_dict(),
        delta=Generator(True).state_dict(),
        retained=blocks.initial(79).expand(8, 10, -1),
        mean=torch.zeros(128, 16),
    )
    rows = evaluator.score(dict(heldout_start=-1, linear_choice=choices), state)
    assert len(rows) == 32
    for row in rows:
        assert [k for k in row["scores"] if k.startswith("linear_")] == [
            "linear_tangled_A_16"
        ]
