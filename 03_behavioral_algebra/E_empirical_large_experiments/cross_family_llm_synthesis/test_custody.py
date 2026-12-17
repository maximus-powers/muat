"""Synthetic ledger and signing tests with no remote access."""

import subprocess
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from .score_frozen import authenticate, canonical


@pytest.mark.parametrize(
    "fault", ["ok", "commit", "race", "lock", "ledger", "checkpoint"]
)
def test_closed_after_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    reserve = import_module("custody").reserve
    volume = Mock()
    ledger = Mock()
    directory = tmp_path / "reserved"
    claim = {"key": "synthetic", "binding_sha256": "a" * 64}
    ledger.contains.return_value = False
    ledger.put.return_value = fault != "race"
    ledger.get.return_value = claim if fault != "ledger" else None
    checked = Mock()

    def reload() -> None:
        if fault == "lock":
            (directory / "lock.json").unlink()
        if fault == "checkpoint":
            checked.side_effect = ValueError("Changed")

    volume.reload.side_effect = reload
    if fault == "commit":
        volume.commit.side_effect = RuntimeError("Unknown state")
    if fault == "ok":
        reserve(volume, ledger, directory, claim, checked)
        assert checked.call_count == 2
        volume.commit.assert_called_once()
        volume.reload.assert_called_once()
    else:
        with pytest.raises(
            (PermissionError, FileNotFoundError, ValueError, RuntimeError)
        ):
            reserve(volume, ledger, directory, claim, checked)
    ledger.put.assert_called_once_with("synthetic", claim, skip_if_exists=True)
    ledger.contains.return_value = True
    with pytest.raises(PermissionError):
        reserve(volume, ledger, directory, claim, checked)


def test_signature_covers_outputs_and_claim(tmp_path: Path) -> None:
    def openssl(*args: str) -> bytes:
        return subprocess.check_output(["openssl", *args], cwd=tmp_path)

    openssl("genpkey", "-algorithm", "ED25519", "-out", "key")
    public = openssl("pkey", "-in", "key", "-pubout").decode()
    body: dict[str, Any] = {
        "claim": {"key": "synthetic"},
        "outputs": {"row": "example"},
    }
    (tmp_path / "payload").write_bytes(canonical(body))
    signature = openssl(
        "pkeyutl", "-sign", "-inkey", "key", "-rawin", "-in", "payload"
    ).hex()
    authenticate(public, body, signature)
    for key in body:
        with pytest.raises(subprocess.CalledProcessError):
            authenticate(public, {**body, key: {}}, signature)
