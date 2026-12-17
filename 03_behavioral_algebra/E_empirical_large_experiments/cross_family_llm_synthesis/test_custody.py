"""Synthetic ledger and signing tests with no remote access."""

import json
import subprocess
import sys
import uuid
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from . import score_frozen
from .score_frozen import approval_record, authenticate, canonical, verify_custody

TOKEN = "human:00000000-0000-4000-8000-000000000001"
KEY = "example:upstream_v1:stage2"
MANIFEST = "d" * 64


def identity_for(approval: dict[str, Any]) -> dict[str, Any]:
    return {
        **approval,
        "owner_id": "1234567812344234a234123456789abc",
        "manifest_sha256": MANIFEST,
        "approval_sha256": sha256(canonical(approval)).hexdigest(),
    }


def mock_pin(monkeypatch: pytest.MonkeyPatch) -> str:
    pin = sha256(TOKEN.encode()).hexdigest()
    monkeypatch.setattr(import_module("custody"), "AUTHORIZED_HUMAN_TOKEN_SHA256", pin)
    monkeypatch.setattr(score_frozen, "AUTHORIZED_HUMAN_TOKEN_SHA256", pin)
    return pin


def test_random_preimage_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = Path(__file__).parent
    monkeypatch.syspath_prepend(str(root))
    runner = import_module("runner")
    custody = import_module("custody")
    token = f"human:{uuid.uuid4()}"
    monkeypatch.setenv("MUAT_HUMAN_AUTHORIZATION", token)
    lookup = Mock()
    monkeypatch.setattr(runner.modal.Dict, "from_name", lookup)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage2_cli.py",
            "score",
            "--binding-sha256",
            runner.digest(root / runner.BINDING),
        ],
    )
    with pytest.raises(
        PermissionError, match="Unauthenticated human authorization preimage"
    ):
        runner.dispatch(root, held=True)
    lookup.assert_not_called()
    ledger = Mock()
    with pytest.raises(PermissionError):
        custody.reserve(Mock(), ledger, tmp_path, {}, Mock(), token)
    ledger.put.assert_not_called()
    with pytest.raises(PermissionError):
        custody.confirm(
            root, runner.digest(root / runner.BINDING), Mock(), ledger, token
        )


def test_disclosed_pin_cannot_authorize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    custody = import_module("custody")
    pin = mock_pin(monkeypatch)
    monkeypatch.setattr(custody, "REVOKED_TOKEN_SHA256", pin)
    with pytest.raises(PermissionError):
        custody.authorization_digest(TOKEN)


def test_no_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).parent
    monkeypatch.syspath_prepend(str(root))
    runner = import_module("runner")
    for module in (runner, import_module("custody")):
        assert not hasattr(module, "register_human_approval")
    monkeypatch.setattr(sys, "argv", ["stage2_cli.py", "register-approval"])
    with pytest.raises(SystemExit) as exc:
        runner.dispatch(root, held=True)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "commit",
        "race",
        "lock",
        "owner",
        "ledger",
        "checkpoint",
        "authorization_sha256",
        "approval_binding_sha256",
        "ledger_auth",
        "ledger_binding",
    ],
)
def test_closed_after_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    reserve = import_module("custody").reserve
    volume = Mock()
    ledger = Mock()
    directory = tmp_path / "reserved"
    approval = approval_record("example", KEY, "a" * 64, mock_pin(monkeypatch))
    claim = {
        **identity_for(approval),
        "claimed_at_utc": "2026-01-01T00:00:00+00:00",
    }
    ledger.contains.return_value = False
    ledger.put.return_value = fault != "race"
    ledger.get.return_value = claim if fault != "ledger" else None
    checked = Mock()

    def reload() -> None:
        if fault in ("authorization_sha256", "approval_binding_sha256"):
            path = directory / "lock.json"
            path.write_bytes(
                canonical({**json.loads(path.read_bytes()), fault: "e" * 64})
            )
        if fault in ("ledger_auth", "ledger_binding"):
            field = (
                "authorization_sha256"
                if fault == "ledger_auth"
                else "approval_binding_sha256"
            )
            ledger.get.return_value = {**claim, field: "e" * 64}
        if fault == "owner":
            path = directory / "lock.json"
            path.write_bytes(
                canonical({**json.loads(path.read_bytes()), "owner_id": "other"})
            )
        if fault == "lock":
            (directory / "lock.json").unlink()
        if fault == "checkpoint":
            checked.side_effect = ValueError("Changed")

    volume.reload.side_effect = reload
    if fault == "commit":
        volume.commit.side_effect = RuntimeError("Unknown state")
    if fault == "ok":
        reserve(volume, ledger, directory, claim, checked, TOKEN)
        assert checked.call_count == 2
        volume.commit.assert_called_once()
        volume.reload.assert_called_once()
    else:
        with pytest.raises(
            (PermissionError, FileNotFoundError, ValueError, RuntimeError)
        ):
            reserve(volume, ledger, directory, claim, checked, TOKEN)
    ledger.put.assert_called_once_with(KEY, claim, skip_if_exists=True)
    ledger.contains.return_value = True
    with pytest.raises(PermissionError):
        reserve(volume, ledger, directory, claim, checked, TOKEN)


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


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "human:  ",
        "automatic",
        "human:synthetic",
        TOKEN.upper(),
        TOKEN.replace("8000", "7000"),
        TOKEN + "\n",
        "f" * 64,
        TOKEN.replace("4000", "1000"),
    ],
)
def test_authorization(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    authorize = import_module("custody").authorization_digest
    with pytest.raises(ValueError):
        authorize(value)
    mock_pin(monkeypatch)
    assert authorize(TOKEN) == sha256(TOKEN.encode()).hexdigest()


def test_identity_commitments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    approval = approval_record("example", KEY, "a" * 64, mock_pin(monkeypatch))
    identity = identity_for(approval)
    stamp = "2026-01-01T00:00:00+00:00"
    claim = {**identity, "claimed_at_utc": stamp}
    lock = {
        **identity,
        "locked_at_utc": stamp,
        "claim_sha256": sha256(canonical(claim)).hexdigest(),
    }
    body: dict[str, Any] = {
        **identity,
        "approval": approval,
        "claim": claim,
        "lock": lock,
        "lock_sha256": sha256(canonical(lock)).hexdigest(),
    }
    verify_custody(body, KEY, "a" * 64, MANIFEST)
    with monkeypatch.context() as patch:
        patch.setattr(
            score_frozen, "REVOKED_TOKEN_SHA256", body["authorization_sha256"]
        )
        with pytest.raises(ValueError, match="Unauthorized receipt"):
            verify_custody(body, KEY, "a" * 64, MANIFEST)
    with monkeypatch.context() as patch:
        patch.setattr(score_frozen, "AUTHORIZED_HUMAN_TOKEN_SHA256", "c" * 64)
        with pytest.raises(ValueError, match="Unauthorized receipt"):
            verify_custody(body, KEY, "a" * 64, MANIFEST)
    with pytest.raises(ValueError, match="Authorization collision"):
        verify_custody(
            {**body, "authorization_sha256": "a" * 64}, KEY, "a" * 64, MANIFEST
        )
    for key, value in [
        ("approval", {}),
        ("approval_binding_sha256", "e" * 64),
        ("approval_sha256", "e" * 64),
        ("authorization_sha256", MANIFEST),
        ("authorization_sha256", lock["claim_sha256"]),
        ("owner_id", ""),
        ("owner_id", "another"),
        ("authorization_sha256", ""),
        ("authorization_sha256", sha256(b"").hexdigest()),
        ("authorization_sha256", "c" * 64),
    ]:
        with pytest.raises(ValueError):
            verify_custody({**body, key: value}, KEY, "a" * 64, MANIFEST)
    del body["authorization_sha256"]
    with pytest.raises(ValueError):
        verify_custody(body, KEY, "a" * 64, MANIFEST)


@pytest.mark.parametrize("fault", ["reload", "gsm8k", "arc_challenge"])
def test_no_edit_after_failed_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    module = import_module("custody")
    (tmp_path / "results").mkdir()
    (tmp_path / "results/screen.json").write_text("{}")
    binding = tmp_path / module.BINDING
    binding.parent.mkdir()
    key = tmp_path.name + ":upstream_v1:stage2"
    binding.write_text(
        json.dumps(
            {
                "claim_key": key,
                "manifest_sha256": MANIFEST,
                "authorized_human_token_sha256": mock_pin(monkeypatch),
            }
        )
    )
    manifest = {
        "arms": {
            "stock": {
                "score": 0.25 if fault == "gsm8k" else 0.4,
                "checkpoint": "stock",
            },
            "edit": {"checkpoint": "edited"},
        }
    }
    monkeypatch.setattr(module, "verify", lambda study: manifest)
    reserve = Mock(
        side_effect=ValueError("Claim did not survive reload")
        if fault == "reload"
        else None
    )
    monkeypatch.setattr(module, "reserve", reserve)
    evaluate = Mock(return_value={"score": 0.24})
    monkeypatch.setattr(module, "evaluate", evaluate)
    with pytest.raises((ValueError, RuntimeError)):
        module.confirm(tmp_path, module.digest(binding), Mock(), Mock(), TOKEN)
    assert reserve.call_count == int(fault != "gsm8k")
    assert evaluate.call_count == int(fault == "arc_challenge")
    if evaluate.called:
        assert evaluate.call_args.args[0].name == "stock"


def test_synthetic_signed_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real file, ledger and signature path using synthetic inputs."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    module = import_module("custody")
    study = tmp_path / "study"
    (study / "results").mkdir(parents=True)
    (study / "results/screen.json").write_text("{}")
    exports = tmp_path / "exports"
    (exports / study.name).mkdir(parents=True)
    private = exports / study.name / "receipt.pem"
    subprocess.run(
        ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(private)],
        check=True,
    )
    public = subprocess.check_output(
        ["openssl", "pkey", "-in", str(private), "-pubout"]
    ).decode()
    monkeypatch.setattr(module, "OPEN", exports)
    monkeypatch.setattr(module, "STATE", tmp_path / "state")
    binding = study / module.BINDING
    binding.parent.mkdir()
    binding.write_text(
        json.dumps(
            {
                "claim_key": "study:upstream_v1:stage2",
                "manifest_sha256": MANIFEST,
                "verification_key": public,
                "authorized_human_token_sha256": mock_pin(monkeypatch),
            }
        )
    )
    manifest: dict[str, Any] = {
        "arms": {
            name: {"score": 0.4, "checkpoint": name, "files": {}}
            for name in ("edit", "stock")
        }
    }
    monkeypatch.setattr(module, "verify", lambda root: manifest)
    volume = Mock()
    ledger = Mock()
    ledger.contains.return_value = False
    ledger.get.side_effect = lambda key: ledger.put.call_args.args[1]
    calls = []

    def evaluate(path: Path, panel: dict[str, Any], held: bool) -> dict[str, Any]:
        assert held and volume.reload.call_count == 1
        assert (tmp_path / "state/study:upstream_v1:stage2/lock.json").is_file()
        calls.append(path.name)
        return {
            "questions": ["a", "b", "c", "d"],
            "outcomes": [1, 0, 0, 0],
            "score": 0.25,
            "started_at_utc": f"2030-01-01T00:00:0{len(calls)}+00:00",
            "evaluated_at_utc": f"2030-01-01T00:00:0{len(calls)}+00:00",
        }

    monkeypatch.setattr(module, "evaluate", evaluate)
    expected = module.digest(binding)
    result = module.confirm(study, expected, volume, ledger, TOKEN)
    assert TOKEN.encode() not in canonical(result)
    assert calls == ["stock", "edit"]
    assert volume.reload.call_count == volume.commit.call_count == 2
    body = result["body"]
    verify_custody(body, "study:upstream_v1:stage2", expected, MANIFEST)
    authenticate(public, body, result["signature"])
    assert body["paired"] == {"delta": 0, "ci95": [0, 0], "p": 1}


@pytest.mark.parametrize("held", [True, False])
def test_metric_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    upstream = import_module("upstream")
    log = tmp_path / "samples_synthetic.jsonl"
    metric, label = ("acc", "none") if held else ("exact_match", "flexible-extract")
    rows = [
        {"filter": label, "doc": {"question": q}, metric: i}
        for i, q in enumerate(("b", "a"))
    ]
    rows.append({"filter": "strict-match", "doc": {"question": "a"}, "exact_match": 0})
    log.write_text("\n".join(map(json.dumps, rows)))
    expected = [upstream.digest(q) for q in ("a", "b")]
    assert upstream.sample_outcomes(log, expected, held, 0.5) == [1, 0]
    with pytest.raises(ValueError, match="Sample mean"):
        upstream.sample_outcomes(log, expected, held, 1.0)
    log.write_text(log.read_text() + "\n" + json.dumps(rows[0]))
    with pytest.raises(ValueError, match="Unexpected scored"):
        upstream.sample_outcomes(log, expected, held, 0.5)


def test_saved_stock_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    upstream = import_module("upstream")
    checkpoints: dict[str, dict[str, str]] = {"a/edit": {}, "b/stock": {}}
    evaluate = Mock(return_value={"score": 0.25})
    monkeypatch.setattr(upstream, "evaluate", evaluate)
    with pytest.raises(RuntimeError, match="stock score"):
        upstream.refresh_open(tmp_path, checkpoints, {})
    evaluate.assert_called_once_with(tmp_path / "b/stock", {}, False)


@pytest.mark.parametrize("fault", ["missing", "binding", "study", "manifest", "owner"])
def test_reservation_checks_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    custody = import_module("custody")
    auth = mock_pin(monkeypatch)
    claim = identity_for(approval_record("example", KEY, "a" * 64, auth))
    if fault == "missing":
        claim["authorization_sha256"] = "e" * 64
    elif fault == "study":
        claim["study"] = "other"
    else:
        claim[
            {
                "owner": "owner_id",
                "manifest": "manifest_sha256",
                "binding": "binding_sha256",
            }[fault]
        ] = auth
    ledger = Mock()
    ledger.contains.return_value = False
    with pytest.raises((PermissionError, ValueError)):
        custody.reserve(Mock(), ledger, tmp_path / KEY, claim, Mock(), TOKEN)
    ledger.put.assert_not_called()
    assert not (tmp_path / KEY).exists()
