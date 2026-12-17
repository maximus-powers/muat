"""Exercise the complete CPU path with generated receipts and local custody only."""

from __future__ import annotations

import base64
import gzip
import json
import os
import shutil
import uuid
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import modal
import pytest

from pilot.custody import RESOURCES, VERSION, A, canonical, sha
from pilot.replay import read
from reserved_coordinator import SCRATCH
from reserved_data import GROUPS, HELD_COUNTS, digest
from reserved_worker import tasks_for
from stage2_recovery import assembly, commit
from stage2_recovery import run_recovery as runner
from stage2_recovery.custody import (
    ANCHOR,
    COMMITMENT,
    EXECUTION,
    LOCK,
    MEASUREMENTS,
    RECEIPT,
    RESULTS,
    V1_LOCK,
    V1_RECEIPT,
    Registry,
    Store,
    verify_sources,
)
from stage2_recovery.records import (
    BINDING,
    HERE,
    ORIGINAL,
    RECOVERY_KEY,
    REPLAYED,
    RETIRED_APPROVAL,
    RETIRED_BINDING,
    SCOPE,
    SEALED,
    SUMS,
    V1_APPROVAL,
    V1_BINDING,
    V1_KEY,
    K,
    Plan,
    Record,
    checksums,
    inventory,
    offline,
)
from test_confirmation import disposable


class MemoryDict(dict[object, Any]):
    def contains(self, key: object) -> bool:
        return key in self

    def put(self, key: object, value: object, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


def envelope(files: dict[str, bytes]) -> bytes:
    return canonical(
        {
            k: base64.b64encode(gzip.compress(v, mtime=0)).decode("ascii")
            for k, v in files.items()
        }
    )


def transfer(handle: Record, auth: str, model: Record) -> bytes:
    arm, group = handle["arm"], handle["group"]
    stamp = "2026-01-0" + ("2" if "/" in arm else "1") + "T00:00:00Z"
    rows: Record = {}
    files = {}
    if group == "guard":
        rows["guard"] = {
            "tokens": [[1, 7]] * 64,
            "eos_token_id": 7,
            "logprobs": [[-1.0]] * 4,
        }
    else:
        files["logs/upstream.log"] = b"synthetic"
        if handle["call_id"] == "fc-test0":
            files["bigcodebench/bigcodebench.jsonl"] = b"{}\n"
        for task in tasks_for(arm, group):
            items = {digest([task, i]): 1 for i in range(HELD_COUNTS[task])}
            rows[task] = {
                "items": items,
                "raw_output_sha256": sha256(b"synthetic").hexdigest(),
            }
            if task == "minerva_math":
                rows[task]["exact_match"] = items
    files["receipt.json"] = canonical(
        dict(
            **handle,
            started_utc=stamp,
            finished_utc=stamp,
            claim_sha256=auth,
            checkpoint_sha256=digest(model),
            rows=rows,
        )
    )
    return envelope(files)


@dataclass
class Fixture:
    plan: Plan
    state: Path
    spool: Store
    registry: Registry
    volume: Mock
    approval: str

    def run(self) -> str:
        return commit.finalize(
            self.plan, self.registry, self.volume, self.state, self.spool, self.approval
        )


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Plan, Path]:
    return generate(tmp_path_factory.mktemp("fixture"))


def generate(tmp: Path) -> tuple[Plan, Path]:
    state, spool = tmp / "state", tmp / "spool"
    (state / "handles").mkdir(parents=True)
    (state / "inputs").mkdir()
    spool.mkdir()
    study = disposable(tmp)
    folder = study / "stage2_recovery"
    shutil.copytree(HERE, folder, ignore=shutil.ignore_patterns("__pycache__"))
    data = read(study / "dev_freeze_manifest.json")
    ledger = read(folder / "incident_ledger.json")
    claim = ledger["claim"]
    claim.update(owner_id="in-synthetic", call_id="fc-synthetic")
    auth = digest(claim)
    prior = ledger["recovery_v1"]
    prior["claim"]["original_claim_sha256"] = auth
    prior["execution_sha256"] = digest(prior["claim"])
    (state / V1_LOCK).write_bytes(canonical(prior["claim"]))
    for name in ledger["input_sha256"]:
        path = state / "inputs" / name
        path.write_bytes(canonical(name))
        ledger["input_sha256"][name] = sha(path)
    models = data["checkpoints"]
    workers: list[Record] = []
    tickets: Record = {}
    for arm in sorted(models):
        tickets[arm] = {}
        for group in sorted(GROUPS):
            cid = f"fc-test{len(workers)}"
            handle = {"arm": arm, "group": group, "call_id": cid}
            (state / "handles" / (cid + ".json")).write_bytes(canonical(handle))
            raw = transfer(handle, auth, models[arm])
            (spool / cid).write_bytes(raw)
            tickets[arm][group] = digest(cid)
            checksum = sha256(raw).hexdigest()
            workers.append(
                dict(
                    **handle,
                    handle_sha256=digest(handle),
                    ticket_sha256=digest(cid),
                    return_sha256=checksum,
                    spool_sha256=checksum,
                    spool_bytes=len(raw),
                    status="SUCCESS",
                    function="reserved_" + group,
                    input_id="in-" + cid,
                    configured_retries=0,
                    attempts=[{"status": "success"}],
                )
            )
    for name, value in {
        "claim.json": claim,
        "lock.json": dict(**claim, claim_sha256=auth),
        "consumed.json": {"claim_sha256": auth},
        "execution.json": {
            "claim_sha256": auth,
            "inputs": ledger["input_sha256"],
            "checkpoints": models,
            "tickets": tickets,
        },
    }.items():
        (state / name).write_bytes(canonical(value))
        ledger["state_sha256"][name] = digest(value)
    (folder / "incident_ledger.json").write_bytes(canonical(ledger))
    mapping = digest({r["call_id"]: r["return_sha256"] for r in workers})
    (folder / "worker_transfer_manifest.json").write_bytes(
        canonical({"workers": workers, "call_to_transfer_sha256": mapping})
    )
    bound = inventory(study)
    (folder / BINDING).write_bytes(canonical(bound))
    pin = sha(folder / BINDING)
    (folder / SUMS).write_bytes(checksums(bound, pin))
    return Plan.load(study, pin), tmp


@pytest.fixture
def case(
    generated: tuple[Plan, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Fixture:
    plan, base = generated
    state = shutil.copytree(base / "state", tmp_path / "state")
    spool = Store(shutil.copytree(base / "spool", tmp_path / "spool"))
    registry, approval = synthetic_registry(plan)
    monkeypatch.setattr(modal, "current_input_id", lambda: "in-recovery")
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-recovery")
    return Fixture(plan, state, spool, registry, Mock(spec=modal.Volume), approval)


def synthetic_registry(plan: Plan) -> tuple[Registry, str]:
    original = plan.ledger["claim"]
    prior = plan.ledger["recovery_v1"]
    approval = sha256(uuid.uuid4().bytes).hexdigest()
    registry = Registry(
        MemoryDict(
            {
                K: original,
                (K, "execution"): plan.auth,
                V1_KEY: prior["claim"],
                (V1_KEY, "execution"): prior["execution_sha256"],
            }
        ),
        MemoryDict(
            {
                (K, original["binding_sha256"]): ORIGINAL,
                (RECOVERY_KEY, plan.pin): approval,
                (V1_KEY, RETIRED_BINDING): RETIRED_APPROVAL,
                (V1_KEY, V1_BINDING): V1_APPROVAL,
            }
        ),
    )
    return registry, approval


@pytest.fixture
def mounts(case: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    volumes = tmp_path / "__modal/volumes"
    cache, spool = tmp_path / "cache", tmp_path / "spool"
    state = volumes / "vo-a" / VERSION / "stage2"
    state.parent.mkdir(parents=True)
    case.state.rename(state)
    spool.rename(volumes / "vo-b")
    cache.symlink_to(volumes / "vo-a")
    spool.symlink_to(volumes / "vo-b")
    case.state = state
    case.spool = Store(volumes / "vo-b")

    scratch = Mock(spec=modal.Volume)
    case.volume.hydrate.return_value.object_id = "vo-a"
    scratch.hydrate.return_value.object_id = "vo-b"
    by_name = {RESOURCES[A][0]: case.volume, SCRATCH: scratch}
    monkeypatch.setattr(modal.Volume, "from_name", by_name.__getitem__)
    monkeypatch.setattr(Registry, "live", Mock(return_value=case.registry))
    monkeypatch.setattr(runner, "REMOTE_STUDY", case.plan.study)
    monkeypatch.setattr(runner, "VOLUMES", volumes)
    monkeypatch.setattr(runner, "MOUNT", cache)
    monkeypatch.setattr(runner, "STATE", cache / VERSION / "stage2")
    monkeypatch.setattr(runner, "SPOOL", spool)
    return case


def test_mounted_preflight_and_export(
    mounts: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = mounts
    study = disposable(tmp_path)
    shutil.copytree(case.plan.study / "stage2_recovery", study / "stage2_recovery")
    monkeypatch.setattr(runner, "REMOTE_STUDY", study)
    plan = Plan.load(study, case.plan.pin)
    active = (RECOVERY_KEY, plan.pin)
    del case.registry.approvals[active]
    before = case.registry.approvals.copy()
    with monkeypatch.context() as sealed:
        sealed.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
        sealed.setattr(base64, "b64decode", Mock(side_effect=AssertionError))
        status = runner.preflight_job(plan.pin)
    assert status["verified_transfers"] == 104
    assert status["retired_approvals"] == 1
    assert not any(status["recovery"].values())
    assert case.registry.approvals == before
    assert set(case.registry.claims) == {
        K,
        (K, "execution"),
        V1_KEY,
        (V1_KEY, "execution"),
    }
    assert status["recovery_v1"] == {
        "approvals": 1,
        "claims": 1,
        "execution": 1,
        "locks": 1,
        "commitment": 0,
    }
    assert status["call_to_transfer_sha256"] == digest(case.plan.calls)
    case.volume.commit.assert_not_called()
    case.registry.approvals[active] = case.approval
    assert runner.preflight_job(plan.pin)["recovery"]["approvals"] == 1
    checksum = runner.cpu_job(plan.pin, case.approval)
    state, _ = runner.mounted_sources(case.volume)
    assert state.root == case.state
    assert commit.export(plan, case.registry, state, case.approval) == checksum
    offline(study, REPLAYED)


@pytest.mark.parametrize(
    "relative",
    [
        "cache/" + VERSION,
        "cache/" + VERSION + "/stage2",
        "cache/" + VERSION + "/stage2/inputs",
        "cache/" + VERSION + "/stage2/handles/fc-test0.json",
        "spool/fc-test0",
    ],
)
def test_link_below_mount_rejected_before_reservation(
    mounts: Fixture, tmp_path: Path, relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / relative
    saved = path.rename(tmp_path / "saved")
    path.symlink_to(saved)
    monkeypatch.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="Linked|Unsafe"):
        runner.preflight_job(mounts.plan.pin)
    with pytest.raises(ValueError, match="Linked|Unsafe"):
        runner.cpu_job(mounts.plan.pin, mounts.approval)
    assert RECOVERY_KEY not in mounts.registry.claims
    mounts.volume.commit.assert_not_called()


def test_mounted_read_rechecks_parents(mounts: Fixture, tmp_path: Path) -> None:
    state, spool = runner.mounted_sources(mounts.volume)
    handles = state.root / "handles"
    saved = handles.rename(tmp_path / "saved")
    handles.symlink_to(saved)
    with pytest.raises(ValueError, match="Linked"):
        state.read("handles/fc-test0.json")
    with pytest.raises(ValueError, match="Invalid"):
        state.read("../stage2/claim.json")
    with pytest.raises(ValueError, match="Invalid"):
        spool.read(str(state.root / "claim.json"))


@pytest.mark.parametrize("target", ["vo-b", "missing", "indirect", "file"])
def test_reject_wrong_mount(mounts: Fixture, tmp_path: Path, target: str) -> None:
    cache = tmp_path / "cache"
    cache.unlink()
    if target == "indirect":
        (runner.VOLUMES / target).symlink_to(runner.VOLUMES / "vo-a")
    elif target == "file":
        (runner.VOLUMES / target).touch()
        mounts.volume.hydrate.return_value.object_id = target
    cache.symlink_to(runner.VOLUMES / target)
    with pytest.raises(ValueError, match="Volume"):
        runner.mounted_sources(mounts.volume)


@pytest.mark.parametrize("spent", [ORIGINAL, RETIRED_APPROVAL, V1_APPROVAL])
def test_spent_approval_digest(spent: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import reserved_launch

    monkeypatch.setattr(reserved_launch, "authorization", lambda token: spent)
    with pytest.raises(PermissionError, match="spent"):
        runner.approval_digest("human:12345678-1234-4234-8000-000000000000")


@pytest.mark.parametrize("pin", [RETIRED_BINDING, V1_BINDING])
def test_retired_binding_cannot_be_reapproved(case: Fixture, pin: str) -> None:
    case.registry.approvals[(RECOVERY_KEY, pin)] = case.approval
    with pytest.raises(PermissionError):
        case.registry.authorize(pin, case.approval)


def test_full_assembly_and_export(case: Fixture, tmp_path: Path) -> None:
    study = disposable(tmp_path)
    shutil.copytree(case.plan.study / "stage2_recovery", study / "stage2_recovery")
    assert not (tmp_path / ".git").exists()
    case.plan = Plan.load(study, case.plan.pin)
    offline(study, SEALED)
    state = case.state
    artifacts = state / "artifacts"
    empty = artifacts / "fc-test1"
    empty.mkdir(parents=True)
    partial = artifacts / "fc-test0/logs/upstream.log"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"synthetic")
    inode = partial.stat().st_ino
    expected = case.run()
    assert partial.stat().st_ino == inode and (empty / "receipt.json").is_file()
    assert len(list(artifacts.glob("*/receipt.json"))) == 104
    assert case.volume.commit.call_count == 2 and case.volume.reload.call_count == 3
    assert case.registry.claims[COMMITMENT] == expected
    assert case.registry.claims[EXECUTION] == sha(state / LOCK)
    assert (state / RECEIPT).is_file()
    case.registry.original(case.plan)
    verify_sources(case.plan, Store(state), case.spool)
    with pytest.raises(FileExistsError):
        case.run()
    saved = (state / MEASUREMENTS).read_bytes()
    (state / MEASUREMENTS).write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="output mismatch"):
        commit.export(case.plan, case.registry, Store(state), case.approval)
    assert not (study / "results/stage2").exists()
    (state / MEASUREMENTS).write_bytes(saved)
    assert (
        commit.export(case.plan, case.registry, Store(state), case.approval) == expected
    )
    folder = study / "results/stage2"
    assert {p.name for p in folder.iterdir()} == set(RESULTS)
    assert all(sha(folder / n) == sha(state / n) for n in RESULTS)
    assert sha(study / ANCHOR) == sha(state / ANCHOR)
    offline(study, REPLAYED)
    print(REPLAYED)


@pytest.mark.parametrize("name", ["logs/upstream.log", "unexpected.log", "linked"])
def test_conflicts_leave_tree_untouched(case: Fixture, name: str) -> None:
    folder = case.state / "artifacts/fc-test0"
    path = folder / ("logs/upstream.log" if name == "linked" else name)
    path.parent.mkdir(parents=True)
    if name == "linked":
        path.symlink_to(case.state / "claim.json")
    else:
        path.write_bytes(b"conflict")
    with pytest.raises(ValueError):
        case.run()
    assert not (folder / "receipt.json").exists()
    assert not (case.state / MEASUREMENTS).exists()
    with pytest.raises(FileExistsError):
        case.run()


@pytest.mark.parametrize(
    "token",
    [
        "",
        "a" * 64,
        "human:" + str(uuid.UUID(int=0)),
        "human:12345678-1234-1234-8000-000000000000",
        "human:12345678-1234-4234-7000-000000000000",
        "human:12345678-1234-4234-8000-00000000000A",
    ],
)
def test_invalid_token(token: str) -> None:
    with pytest.raises(PermissionError):
        runner.approval_digest(token)


@pytest.mark.parametrize(
    "reason", ["missing", "reuse", "retired", "original", "execution", "wrong"]
)
def test_denied_before_decode(
    case: Fixture, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvals = case.registry.approvals
    key = (RECOVERY_KEY, case.plan.pin)
    if reason == "missing":
        del approvals[key]
    elif reason == "reuse":
        approvals[key] = case.approval = ORIGINAL
    elif reason == "retired":
        approvals[key] = case.approval = RETIRED_APPROVAL
    elif reason == "original":
        del approvals[(K, case.plan.ledger["claim"]["binding_sha256"])]
    elif reason == "execution":
        case.registry.claims[(K, "execution")] = "0" * 64
    else:
        approvals[key] = "a" * 64
    monkeypatch.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
    with pytest.raises(PermissionError):
        case.run()
    assert RECOVERY_KEY not in case.registry.claims and not (case.state / LOCK).exists()


@pytest.mark.parametrize(
    "entry", [RECOVERY_KEY, EXECUTION, COMMITMENT, LOCK, MEASUREMENTS, ANCHOR, RECEIPT]
)
def test_each_marker_blocks_reentry(case: Fixture, entry: object) -> None:
    if entry in (RECOVERY_KEY, EXECUTION, COMMITMENT):
        case.registry.claims[entry] = "spent"
    else:
        path = case.state / str(entry)
        path.parent.mkdir(exist_ok=True)
        path.touch()
    with pytest.raises(FileExistsError):
        case.run()
    case.volume.commit.assert_not_called()


@pytest.mark.parametrize(
    "path",
    [
        "spool",
        "missing",
        "claim.json",
        "consumed.json",
        "execution.json",
        "lock.json",
        "inputs/aime24",
        "handles/fc-test0.json",
    ],
)
def test_source_drift(
    case: Fixture, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
    if path == "missing":
        (case.spool.root / "fc-test103").unlink()
    else:
        source = (
            case.spool.root / "fc-test103" if path == "spool" else case.state / path
        )
        source.write_bytes(source.read_bytes() + b"x")
    with pytest.raises(ValueError):
        case.run()
    assert RECOVERY_KEY not in case.registry.claims


@pytest.mark.parametrize(
    "mutation",
    [
        "../upstream.log",
        "/upstream.log",
        "private/upstream.log",
        "unlisted.txt",
        "bad64",
        "arm",
        "group",
        "call_id",
        "claim_sha256",
        "checkpoint_sha256",
        "rows",
        "raw_output_sha256",
    ],
)
def test_malformed_authenticated_transfer(
    case: Fixture, mutation: str, tmp_path: Path
) -> None:
    row = case.plan.workers[0]
    path = case.spool.root / row["call_id"]
    payload = read(path)
    receipt = json.loads(gzip.decompress(base64.b64decode(payload["receipt.json"])))
    if mutation in receipt or mutation == "raw_output_sha256":
        if mutation == "rows":
            receipt["rows"].popitem()
        elif mutation == "raw_output_sha256":
            next(iter(receipt["rows"].values()))[mutation] = "a" * 64
        else:
            receipt[mutation] = "wrong"
        payload["receipt.json"] = base64.b64encode(
            gzip.compress(canonical(receipt))
        ).decode()
    elif mutation == "bad64":
        payload["receipt.json"] += "!"
    else:
        payload[mutation] = payload["logs/upstream.log"]
    path.write_bytes(canonical(payload))
    bad = dict(
        row,
        spool_bytes=path.stat().st_size,
        return_sha256=sha(path),
        spool_sha256=sha(path),
    )
    with pytest.raises(ValueError):
        assembly.unpack(case.plan, bad, case.spool, tmp_path)


def test_binding_and_frozen_scorer(tmp_path: Path) -> None:
    pin = sha(HERE / BINDING)
    study = disposable(tmp_path)
    folder = shutil.copytree(HERE, study / "stage2_recovery")
    plan = Plan.load(study, pin)
    assert len(plan.calls) == 104
    assert (
        digest(plan.calls)
        == "fbaa08ed0ca7e7a303e09e2e40638e5124cba1da09df16e3eb7b453cca5bca21"
    )
    assert (
        plan.ledger["recovery_v1"]["execution_sha256"]
        == "1ee5f3bc83af8451d8d21112637d1249521f713869e4818c07cddc0c16f86afa"
    )
    with pytest.raises(ValueError, match="inventory"):
        replace(plan, workers=plan.workers[:-1]).validate(digest(plan.calls))
    with pytest.raises(ValueError, match="binding"):
        Plan.load(study, "0" * 64)
    (folder / "extra.txt").touch()
    with pytest.raises(ValueError, match="binding"):
        Plan.load(study, pin)
    (folder / "extra.txt").unlink()
    (study / "score_frozen.py").write_bytes(b"")
    with pytest.raises(ValueError, match="Frozen source"):
        Plan.load(study, pin)


def test_approval_revoked_on_reload(
    case: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reload() -> None:
        if case.volume.commit.called:
            del case.registry.approvals[(RECOVERY_KEY, case.plan.pin)]

    case.volume.reload.side_effect = reload
    monkeypatch.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
    with pytest.raises(PermissionError, match="approval"):
        case.run()
    assert (case.state / LOCK).is_file()
    assert EXECUTION in case.registry.claims and COMMITMENT not in case.registry.claims


@pytest.mark.parametrize("gate", ["retention", "admission"])
def test_stock_gate_precedes_candidates(
    case: Fixture, gate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = assembly.unpack
    visited = []

    def stock(plan: Plan, row: Record, spool: Store, temp: Path) -> Record:
        assert "/" not in row["arm"]
        visited.append(row["call_id"])
        receipt = original(plan, row, spool, temp)
        if gate == "retention" and row["group"] == "guard":
            receipt["rows"]["guard"]["tokens"] = [[1] * 2048] * 64
        if gate == "admission" and row["group"] == "language":
            for task in receipt["rows"].values():
                task["items"] = dict.fromkeys(task["items"], 0)
        return receipt

    monkeypatch.setattr(assembly, "unpack", stock)
    with pytest.raises(ValueError, match=gate):
        case.run()
    assert len(visited) == 8
    assert not (case.state / "artifacts").exists()
    assert not (case.state / MEASUREMENTS).exists()


def test_read_only_preflight(case: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    from modal.types import FileEntryType

    from stage2_recovery import custody

    spool = Mock(spec=modal.Volume)
    spool.listdir.return_value = [
        Mock(path=p.name, type=FileEntryType.FILE) for p in case.spool.root.iterdir()
    ]
    spool.read_file.side_effect = lambda name: [case.spool.read(name)]
    monkeypatch.setattr(modal.Volume, "from_name", lambda name: spool)
    monkeypatch.setattr(custody, "remote_state", lambda: Store(case.state))
    monkeypatch.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
    monkeypatch.setattr(base64, "b64decode", Mock(side_effect=AssertionError))
    del case.registry.approvals[(RECOVERY_KEY, case.plan.pin)]
    status = custody.preflight(case.plan, case.registry)
    assert status["verified_transfers"] == spool.read_file.call_count == 104
    assert status["retired_approvals"] == 1
    assert not any(status["recovery"].values())
    assert set(case.registry.claims) == {
        K,
        (K, "execution"),
        V1_KEY,
        (V1_KEY, "execution"),
    }
    assert status["recovery_v1"] == {
        "approvals": 1,
        "claims": 1,
        "execution": 1,
        "locks": 1,
        "commitment": 0,
    }
    assert status["call_to_transfer_sha256"] == digest(case.plan.calls)
    assert not (case.state / LOCK).exists()
    spool.commit.assert_not_called()


def test_no_overwrite_during_publication(tmp_path: Path) -> None:
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.write_bytes(b"new")
    dest.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        assembly.publish(source, dest)
    assert dest.read_bytes() == b"original"


def test_scope_bound_to_single_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    import reserved_launch

    token = "human:" + str(uuid.uuid4())
    scoped = token + ":" + SCOPE
    assert runner.approval_digest(token) == sha256(token.encode()).hexdigest()
    assert runner.approval_digest(scoped) == sha256(scoped.encode()).hexdigest()
    for invalid in (
        token + ":",
        token + ":other",
        scoped + ":more",
        scoped + "\n",
        "junk:" + SCOPE,
    ):
        with pytest.raises(PermissionError):
            runner.approval_digest(invalid)
    monkeypatch.setattr(reserved_launch, "authorization", lambda token: V1_APPROVAL)
    assert runner.approval_digest(scoped) == sha256(scoped.encode()).hexdigest()
    for spent in (ORIGINAL, RETIRED_APPROVAL):
        monkeypatch.setattr(reserved_launch, "authorization", Mock(return_value=spent))
        with pytest.raises(PermissionError, match="spent"):
            runner.approval_digest(scoped)


@pytest.mark.parametrize(
    "entry",
    [
        "retired",
        "approval",
        "claim",
        "execution",
        "commitment",
        "lock",
        "receipt",
        "active",
    ],
)
def test_history_required_before_reservation(
    case: Fixture, entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stage2_recovery.custody import inspect_custody

    if entry == "retired":
        del case.registry.approvals[V1_KEY, RETIRED_BINDING]
    elif entry == "approval":
        case.registry.approvals[V1_KEY, V1_BINDING] = case.approval
    elif entry == "claim":
        case.registry.claims[V1_KEY] = dict(
            case.registry.claims[V1_KEY], call_id="other"
        )
    elif entry in ("execution", "commitment"):
        case.registry.claims[V1_KEY, entry] = "0" * 64
    elif entry == "lock":
        (case.state / V1_LOCK).write_bytes(b"{}")
    elif entry == "receipt":
        (case.state / V1_RECEIPT).touch()
    else:
        case.registry.approvals[RECOVERY_KEY, case.plan.pin] = V1_APPROVAL
    monkeypatch.setattr(gzip, "decompress", Mock(side_effect=AssertionError))
    with pytest.raises(PermissionError):
        inspect_custody(case.plan, case.registry, Store(case.state), case.spool)
    with pytest.raises(PermissionError):
        case.run()
    assert RECOVERY_KEY not in case.registry.claims
    assert not (case.state / SCOPE).exists()


def test_existing_custody_directory_blocks_reservation(case: Fixture) -> None:
    (case.state / SCOPE).mkdir()
    with pytest.raises(FileExistsError):
        case.run()
    assert RECOVERY_KEY not in case.registry.claims


@pytest.mark.parametrize("corrupt", [b"short", b"altered"])
def test_readback_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bytes
) -> None:
    from stage2_recovery import publication

    target = tmp_path / "target"
    close = os.close

    def damage(fd: int) -> None:
        close(fd)
        target.write_bytes(corrupt)

    with monkeypatch.context() as patch:
        patch.setattr(os, "close", damage)
        with pytest.raises(ValueError, match="verification failed"):
            publication.write_new(target, b"correct")
    assert target.read_bytes() == corrupt
    with pytest.raises(FileExistsError):
        publication.write_new(target, b"correct")


def test_short_writes_and_sync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stage2_recovery import publication

    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:2]))
    target = tmp_path / "target"
    publication.write_new(target, b"short writes")
    assert target.read_bytes() == b"short writes"
    failed = tmp_path / "failed"
    monkeypatch.setattr(os, "fsync", Mock(side_effect=OSError("sync failed")))
    with pytest.raises(OSError, match="sync failed"):
        publication.write_new(failed, b"spent")
    assert failed.read_bytes() == b"spent"
    with pytest.raises(FileExistsError):
        publication.write_new(failed, b"new")
