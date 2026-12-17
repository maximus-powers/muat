"""Synthetic ledger and signing tests with no remote access."""

import json
import shutil
import subprocess
import sys
import uuid
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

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


AUTH = sha256(TOKEN.encode()).hexdigest()


def registry_fixture(monkeypatch: pytest.MonkeyPatch, approval: dict[str, Any]) -> Mock:
    custody = import_module("custody")
    registry = Mock(spec_set=["get"])
    saved = {k: v for k, v in approval.items() if k != "key"}
    registry.get.side_effect = {approval["key"]: saved}.get

    def lookup(name: str, *, create_if_missing: bool) -> Mock:
        assert name == "muat-stage2-human-approvals" and create_if_missing is False
        return registry

    monkeypatch.setattr(custody.modal.Dict, "from_name", lookup)
    return registry


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "empty",
        "study",
        "binding_sha256",
        "authorization_sha256",
        "approval_binding_sha256",
        "withdrawn",
    ],
)
def test_external_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str
) -> None:
    root = Path(__file__).parent
    monkeypatch.syspath_prepend(str(root))
    runner = import_module("runner")
    custody = import_module("custody")
    token = f"human:{uuid.uuid4()}"
    monkeypatch.setenv("MUAT_HUMAN_AUTHORIZATION", token)
    binding = runner.digest(root / runner.BINDING)
    key = f"{root.name}:upstream_v1:stage2"
    approval = approval_record(
        root.name, key, binding, sha256(token.encode()).hexdigest()
    )
    registry = registry_fixture(monkeypatch, approval)
    record = registry.get(key)
    if fault == "absent":
        registry.get.side_effect = custody.modal.exception.NotFoundError("missing")
    elif fault == "empty":
        registry.get.side_effect = {}.get
    elif fault == "withdrawn":
        registry.get.side_effect = [record, None]
    else:
        record[fault] = "e" * 64
    if fault != "withdrawn":
        monkeypatch.setattr(
            sys, "argv", ["stage2_cli.py", "score", "--binding-sha256", binding]
        )
        with pytest.raises(PermissionError):
            runner.dispatch(root, held=True)
    ledger = Mock()
    ledger.contains.return_value = False
    with pytest.raises(PermissionError):
        custody.reserve(
            Mock(), ledger, tmp_path / key, identity_for(approval), Mock(), token
        )
    ledger.put.assert_not_called()
    assert not (tmp_path / key).exists()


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
    approval = approval_record("example", KEY, "a" * 64, AUTH)
    registry_fixture(monkeypatch, approval)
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
    assert authorize(TOKEN) == sha256(TOKEN.encode()).hexdigest()


def test_identity_commitments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    approval = approval_record("example", KEY, "a" * 64, AUTH)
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
    root = Path(__file__).resolve().parent
    repo = root.parents[2]
    study = tmp_path / root.relative_to(repo)
    shutil.copytree(root, study, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    manifest_path = study / "results/dev_freeze_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    for name in manifest["packages"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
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
    manifest["verification_key"] = public
    manifest_path.write_bytes(canonical(manifest))
    policy = json.loads(binding.read_bytes())
    policy.update(verification_key=public, manifest_sha256=module.digest(manifest_path))
    binding.write_bytes(canonical(policy))
    key = policy["claim_key"]
    arms = manifest["arms"]
    files = {exports / row["checkpoint"]: row["files"] for row in arms.values()}
    monkeypatch.setattr(module, "inventory", files.__getitem__)
    volume = Mock()
    ledger = Mock()
    ledger.contains.return_value = False
    ledger.get.side_effect = lambda key: ledger.put.call_args.args[1]
    calls = []

    def evaluate(path: Path, panel: dict[str, Any], held: bool) -> dict[str, Any]:
        assert held and volume.reload.call_count == 1
        assert (tmp_path / "state" / key / "lock.json").is_file()
        name = next(k for k, row in arms.items() if exports / row["checkpoint"] == path)
        calls.append(name)
        task = "arc_challenge"
        ids = sorted(map(int, panel["reserved"]))
        raw = json.dumps(
            {
                "lm_eval_version": "0.4.13",
                "n-shot": {task: 0},
                "n-samples": {task: {"effective": len(ids)}},
                "config": {
                    "gen_kwargs": {"max_gen_toks": 1536, "until": []},
                    "fewshot_seed": 1234,
                    "model_args": {"pretrained": str(path)},
                },
                "chat_template_sha": "synthetic",
                "results": {task: {"acc,none": 0.25}},
            }
        )
        argv = [
            "lm_eval",
            "run",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={path}",
            "--tasks",
            task,
            "--num_fewshot",
            "0",
            "--gen_kwargs",
            "max_gen_toks=1536",
            "until=[]",
            "--apply_chat_template",
            "--batch_size",
            "32",
            "--samples",
            json.dumps({task: ids}),
            "--log_samples",
            "--output_path",
            "/tmp/harness/synthetic",
        ]
        stamp = f"2099-01-01T00:00:0{len(calls)}+00:00"
        return {
            "receipt": {
                "upstream_package": "lm_eval",
                "upstream_version": "0.4.13",
                "cli_argv": argv,
            },
            "raw": raw,
            "json_sha256": sha256(raw.encode()).hexdigest(),
            "questions": [panel["reserved"][str(i)] for i in ids],
            "outcomes": [1, 0, 0, 0] * (len(ids) // 4),
            "metric": "acc,none",
            "score": 0.25,
            "started_at_utc": stamp,
            "evaluated_at_utc": stamp,
        }

    monkeypatch.setattr(module, "evaluate", evaluate)
    expected = module.digest(binding)
    registry_fixture(
        monkeypatch,
        approval_record(study.name, key, expected, AUTH),
    )
    result = module.confirm(study, expected, volume, ledger, TOKEN)
    assert TOKEN.encode() not in canonical(result)
    assert calls == ["stock", "edit"]
    assert volume.reload.call_count == volume.commit.call_count == 2
    body = result["body"]
    verify_custody(body, key, expected, policy["manifest_sha256"])
    (study / "results/heldout.json").write_bytes(canonical(result))
    output = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py"], cwd=study, text=True
    )
    assert output.strip() == "Held-out replay verified."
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
    auth = AUTH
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
