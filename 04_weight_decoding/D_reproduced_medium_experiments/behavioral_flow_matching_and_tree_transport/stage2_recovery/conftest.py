"""Keep synthetic reservations independent of published exports."""

import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_reservation_exports(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.function.__name__ != "test_reservation":
        return

    frozen = request.module.frozen
    exports = tmp_path / "exports"
    exports.mkdir()
    shutil.copyfile(frozen.RESULTS / "validation.json", exports / "validation.json")
    monkeypatch.setattr(frozen, "RESULTS", exports)
