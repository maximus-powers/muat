"""Offline failure cases against the unmodified production schema and fabricated scores."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from score_frozen import (
    DIRECTIVE,
    SCOPE,
    SPOOL,
    canonical,
    file_sha,
    inspect,
    sha,
    verified,
)
from stage2_recovery import coordinator, run_recovery
from stage2_recovery.assembly import (
    COMMITMENT,
    RECEIPT,
    collect,
    dispatch,
    outputs,
    reservation,
    validate,
    verify,
)
from stage2_recovery.history import DIRECTORY, history
from stage2_recovery.records import (
    AUDIT,
    BINDING,
    CLAIM,
    FAILED,
    FOLDER,
    GPU,
    INDEX,
    KEY,
    NAMES,
    PREFIX,
    STUDY,
    WORKER,
    Plan,
    Record,
)
from stage2_recovery.smoke import OWNER, REPLACEMENT, exercise, payload, seed

TOKEN = f"human:{DIRECTIVE}:{KEY}"


class Volume:
    def commit(self) -> None:
        pass

    def reload(self) -> None:
        pass


class Registry(dict[str, str]):
    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


@pytest.fixture(scope="module")
def plan() -> Plan:
    return Plan.load(STUDY, file_sha(STUDY, FOLDER + "/" + BINDING))


@pytest.fixture
def state(tmp_path: Path, plan: Plan) -> tuple[Path, Path]:
    cache, audit = tmp_path / "cache", tmp_path / "referee"
    cache.mkdir()
    audit.mkdir()
    seed(cache, plan)
    (audit / AUDIT).write_bytes(plan.audit)
    return cache, audit


def test_full_export_and_single_use(tmp_path: Path, plan: Plan) -> None:
    cache, review = tmp_path / "fixture", tmp_path / "audit"
    cache.mkdir()
    review.mkdir()
    assert "One-byte tamper exit 1" in exercise(
        plan, cache, Volume(), review, Volume(), Registry()
    )


def test_locked_ledger(plan: Plan) -> None:
    assert len(set(plan.calls)) == 196
    assert plan.calls[INDEX] == FAILED and NAMES[INDEX] == WORKER
    assert [r["index"] for r in plan.workers if r["mode"] != "reattach_readonly"] == [
        INDEX
    ]
    assert sha(plan.claim) == CLAIM
    assert json.loads(plan.claim)["scope"] == SCOPE
    assert json.loads(plan.audit)["scope"] == KEY != SCOPE
    assert all(plan.workers[INDEX][name] == value for name, value in GPU.items())


def test_source_and_ledger_binding(tmp_path: Path, plan: Plan) -> None:
    root = tmp_path / "copy"
    shutil.copytree(STUDY, root, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    directory = root / FOLDER
    original = verified(directory, BINDING)
    data = json.loads(original)
    data["workers"][0]["call_id"] = REPLACEMENT
    raw = canonical(data)
    (directory / BINDING).write_bytes(raw)
    with pytest.raises(ValueError, match="Terminal ledger"):
        Plan.load(root, sha(raw))
    (directory / BINDING).write_bytes(original)
    (directory / "assembly.py").write_text("pass")
    with pytest.raises(ValueError, match="Changed recovery binding"):
        Plan.load(root, plan.pin)
    (root / "shard.py").write_text("pass")
    with pytest.raises(ValueError, match="Changed shard"):
        Plan.load(root, plan.pin)


@pytest.mark.parametrize(
    "failure",
    [
        "old_scope",
        "wrong_audit",
        "old_claim",
        "intent",
        "id",
        "partial",
        "workspace",
        "inputs",
        "registry",
    ],
)
def test_reject_before_dispatch(
    state: tuple[Path, Path], plan: Plan, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache, audit = state
    token = TOKEN
    registry = Registry()
    calls = Mock(side_effect=AssertionError("Unexpected call"))
    check = Mock()
    monkeypatch.setattr(coordinator, "inputs", check)
    match failure:
        case "old_scope":
            token = f"human:{DIRECTIVE}:{SCOPE}"
        case "wrong_audit":
            (audit / AUDIT).write_bytes(plan.audit + b" ")
        case "old_claim":
            next((cache / "claims").glob("*/plan.json")).write_bytes(b"")
        case "intent":
            (cache / SPOOL / DIRECTORY / "178.intent").write_bytes(b'"7B/live"')
        case "id":
            path = cache / SPOOL / DIRECTORY / "195.json"
            path.unlink()
            path.symlink_to(path.with_name("194.json"))
        case "workspace":
            next((cache / "lib").rglob("*.py")).write_bytes(b"")
        case "partial":
            (cache / PREFIX).mkdir()
        case "inputs":
            check.side_effect = ValueError("Input drift")
        case "registry":
            registry[KEY] = "spent"
    with pytest.raises((ValueError, PermissionError, FileExistsError)):
        coordinator.coordinate(
            plan, cache, Volume(), audit, token, OWNER, lambda: registry, calls, calls
        )
    assert not calls.called and not list((cache / PREFIX).rglob("*"))
    assert not registry or registry == {KEY: "spent"}


def test_dispatch_lost_is_spent(state: tuple[Path, Path], plan: Plan) -> None:
    cache, audit = state
    registry = Registry()
    spawn = Mock(side_effect=InterruptedError("No handle"))
    with patch.object(coordinator, "inputs"):
        for error in (InterruptedError, FileExistsError):
            with pytest.raises(error):
                coordinator.coordinate(
                    plan,
                    cache,
                    Volume(),
                    audit,
                    TOKEN,
                    OWNER,
                    lambda: registry,
                    spawn,
                    lambda cid: Mock(object_id=cid),
                )
    assert spawn.call_count == 1
    folder = cache / PREFIX / "claims" / plan.pin
    assert (folder / "178.intent").read_bytes() == canonical(WORKER)
    assert not (folder / "178.json").exists()
    assert not (cache / PREFIX / COMMITMENT).exists()
    history(cache, plan)


def test_reject_wrong_handle(state: tuple[Path, Path], plan: Plan) -> None:
    cache, audit = state
    spawn = Mock()
    with (
        patch.object(coordinator, "inputs"),
        pytest.raises(ValueError, match="reattached"),
    ):
        coordinator.coordinate(
            plan,
            cache,
            Volume(),
            audit,
            TOKEN,
            OWNER,
            Registry,
            spawn,
            lambda cid: Mock(object_id=FAILED),
        )
    assert not spawn.called
    for call in (FAILED, plan.calls[0], OWNER, "not-a-call"):
        with pytest.raises(ValueError):
            dispatch(plan, OWNER, call)


@pytest.mark.parametrize(
    "key,value",
    [("claim", "x"), ("worker", NAMES[0]), ("scores", {"oversize": "x" * 32768})],
)
def test_payload_identity(plan: Plan, key: str, value: object) -> None:
    handle = Mock()
    handle.get.return_value = {
        "claim": CLAIM,
        "worker": WORKER,
        "scores": {},
        key: value,
    }
    with pytest.raises(ValueError, match="Invalid worker"):
        collect(plan, dict.fromkeys(range(len(NAMES)), handle))


def observations() -> Record:
    manifest, _ = inspect(STUDY)
    return {name: payload(name, manifest)["scores"] for name in NAMES}


def test_reject_recommitted_below_floor(plan: Plan) -> None:
    rows = observations()
    values = rows["3B/live"]["livecodebench"]
    rows["3B/live"]["livecodebench"] = dict.fromkeys(values, 0)
    bodies = outputs(plan, OWNER, REPLACEMENT, canonical(rows))
    with pytest.raises(ValueError, match="Confirmation stock floor"):
        validate(plan, bodies)


def test_provenance_independent_of_replay(plan: Plan) -> None:
    bodies = {
        **reservation(plan, OWNER),
        **dispatch(plan, OWNER, REPLACEMENT),
        **outputs(plan, OWNER, REPLACEMENT, canonical(observations())),
    }
    anchor = sha(bodies[RECEIPT])
    assert verify(plan, bodies.__getitem__, anchor) == bodies
    swapped = json.loads(bodies[RECEIPT])
    swapped["workers"][INDEX]["call_id"] = FAILED
    bodies[RECEIPT] = canonical(swapped)
    validate(plan, bodies)
    with pytest.raises(ValueError, match="provenance digest"):
        verify(plan, bodies.__getitem__, anchor)
    with pytest.raises(ValueError, match="Changed recovery evidence"):
        verify(plan, bodies.__getitem__, sha(bodies[RECEIPT]))


def test_registration_and_frozen_subprocess(plan: Plan) -> None:
    specs: dict[str, Record] = {}

    class Recorder:
        def function(self, **kwargs: Any) -> Any:
            specs[kwargs["name"]] = kwargs
            return lambda f: f

    cache, review = Mock(), Mock()
    with patch.object(run_recovery, "cpu_image", return_value="cpu"):
        _, worker, image = run_recovery.register(Recorder(), cache, review, plan)
    assert set(specs) == {"coordinator", "recover_live"}
    cpu, live = specs["coordinator"], specs["recover_live"]
    assert cpu["gpu"] is None and cpu["nonpreemptible"] and cpu["timeout"] == 14400
    assert cpu["retries"] == live["retries"] == 0 and cpu["max_containers"] == 1
    assert cpu["volumes"] == {"/cache": cache, "/referee": review.read_only()}
    assert live["volumes"] == {"/cache": cache.read_only()}
    assert live["image"] is image and live["gpu"] == "A100-80GB"
    assert live["block_network"] and live["restrict_modal_access"]
    assert live["single_use_containers"] and not live["nonpreemptible"]
    assert not live["include_source"] and live["timeout"] == 7200
    with pytest.raises(TypeError):
        worker("3B/live", CLAIM)
    with (
        patch("subprocess.run") as invoke,
        patch.object(Path, "read_bytes", return_value=b""),
    ):
        with pytest.raises(ValueError, match="intent"):
            worker()
        invoke.assert_not_called()
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        if str(path) == f"/cache/{PREFIX}/claims/{plan.pin}/178.intent":
            return canonical(WORKER)
        if str(path) == "/cache/stage1/frozen_v2/shard.py":
            return original(STUDY / "shard.py")
        return original(path)

    def mock_run(command: list[str], **kwargs: Any) -> None:
        assert command == [
            "/opt/upstream/bin/python",
            "/cache/stage1/frozen_v2/shard.py",
            WORKER,
            CLAIM,
        ]
        assert kwargs["env"]["PYTHONPATH"] == "/cache/lib:/opt/lcb"
        (Path(kwargs["cwd"]) / "worker.json").write_bytes(b"{}")

    with (
        patch("subprocess.run", side_effect=mock_run) as invoke,
        patch.object(Path, "read_bytes", read),
    ):
        assert worker() == {}
        invoke.assert_called_once()


def test_failed_replacement_keeps_originals_closed(
    state: tuple[Path, Path], plan: Plan
) -> None:
    cache, audit = state
    registry = Registry()
    calls = {cid: Mock(object_id=cid) for cid in plan.calls if cid != FAILED}
    replacement = Mock(object_id=REPLACEMENT)
    replacement.get.return_value = {"worker": WORKER, "claim": CLAIM, "scores": {}}
    with (
        patch.object(coordinator, "inputs"),
        pytest.raises(ValueError, match="Incomplete replacement"),
    ):
        coordinator.coordinate(
            plan,
            cache,
            Volume(),
            audit,
            TOKEN,
            OWNER,
            lambda: registry,
            lambda: replacement,
            calls.__getitem__,
        )
    assert all(not call.get.called for call in calls.values())
    assert not (cache / PREFIX / "heldout").exists()
    assert (
        json.loads(verified(cache, f"{PREFIX}/claims/{plan.pin}/178.json"))[2]
        == REPLACEMENT
    )
    assert coordinator.ANCHOR not in registry


def test_export_cli_binds_external_anchor(
    plan: Plan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stage2_recovery.records import REFEREE, VOLUME

    bodies = {
        **reservation(plan, OWNER),
        **dispatch(plan, OWNER, REPLACEMENT),
        **outputs(plan, OWNER, REPLACEMENT, canonical(observations())),
    }
    anchor = sha(bodies[RECEIPT])
    claim = sha(bodies[f"claims/{plan.pin}/plan.json"])
    registry = {KEY: claim, coordinator.ANCHOR: anchor}
    referee, cache = Mock(), Mock()
    referee.read_file.return_value = [plan.audit]
    cache.read_file.side_effect = lambda path: [bodies[path.removeprefix(PREFIX + "/")]]
    dest = tmp_path / "export"
    cli = ["run_recovery", "--binding", plan.pin]
    monkeypatch.setattr("sys.argv", [*cli, "--export", str(dest)])
    with (
        patch(
            "modal.Volume.from_name",
            side_effect={VOLUME: cache, REFEREE: referee}.__getitem__,
        ),
        patch("modal.Dict.from_name", return_value=registry),
        patch(
            "modal.FunctionCall.from_id",
            side_effect=AssertionError("Reopened a result"),
        ),
    ):
        registry[coordinator.ANCHOR] = "0" * 64
        with pytest.raises(ValueError, match="Reservation mismatch"):
            run_recovery.main()
        assert not dest.exists()
        registry[coordinator.ANCHOR] = anchor
        run_recovery.main()
        with pytest.raises(FileExistsError):
            run_recovery.main()
    monkeypatch.setattr(
        "sys.argv", [*cli, "--verify", str(dest), "--receipt-sha256", anchor]
    )
    run_recovery.main()
    (dest / RECEIPT).write_bytes(bodies[RECEIPT] + b" ")
    with pytest.raises(ValueError, match="provenance digest"):
        run_recovery.main()


@pytest.mark.parametrize(
    "args",
    [
        ["--register-and-recover"],
        ["--register-and-recover", "--preflight"],
        ["--export", "dest"],
        ["--verify", "dest", "--binding", "x"],
        ["--receipt-sha256", "x", "--preflight"],
        ["--register"],
    ],
)
def test_cli_is_exclusive(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["run_recovery", *args])
    with pytest.raises(SystemExit) as error:
        run_recovery.main()
    assert error.value.code == 2
