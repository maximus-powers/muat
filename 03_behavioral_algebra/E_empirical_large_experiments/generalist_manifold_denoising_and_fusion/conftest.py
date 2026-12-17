"""Keep each study's flat imports local and replay sealed tests in a mirror."""

import shutil
import sys
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parents[2]


@contextmanager
def _local_imports(root: Path) -> Iterator[None]:
    # The studies use the same bare module names during collection and execution.
    names = {p.stem for p in root.glob("*.py")} - {"conftest"}
    names.update({"custody", "freeze", "worker"})
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        try:
            yield
        finally:
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(saved)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    with _local_imports(STUDY):
        return (yield)


def _sealed_copy(repo: Path) -> Path:
    from score_frozen import packages

    root = repo / STUDY.relative_to(REPO)
    # The checksum inventory predates the held-out receipt.
    for line in (STUDY / "SHA256SUMS").read_text().splitlines():
        _, name = line.split("  ", 1)
        target = root / name
        assert target.resolve().is_relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STUDY / name, target)
    for source in packages(REPO).values():
        shutil.copytree(
            source,
            repo / source.relative_to(REPO),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    return root


@pytest.fixture(autouse=True)
def study_directory(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    with _local_imports(STUDY):
        if request.path.name not in {"test_freeze.py", "test_custody.py"}:
            yield
            return
        root = _sealed_copy(tmp_path / "sealed")

    # Import from the mirror so all paths derived from __file__ agree.
    with _local_imports(root):
        import score_frozen
        import stage2_cli

        monkeypatch.chdir(root)
        monkeypatch.setattr(request.module, "configure", stage2_cli.configure)
        if request.path.name == "test_freeze.py":
            monkeypatch.setattr(request.module, "frozen", score_frozen)
        else:
            monkeypatch.setattr(request.module, "BINDING", score_frozen.BINDING)
        yield
