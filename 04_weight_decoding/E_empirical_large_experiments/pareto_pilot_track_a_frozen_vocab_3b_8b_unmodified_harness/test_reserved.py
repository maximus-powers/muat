"""Disposable confirmation tests. No Modal resources or benchmark data are read."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import modal
import pytest

import reserved_coordinator as coordinator
import spool
from evalplus_open import item_scores
from pilot.custody import A, key
from reserved_data import GROUPS, HELD_COUNTS, digest, selected
from reserved_guard import metrics, prompts, summarize
from reserved_language import context, light_metrics, lm_metrics
from reserved_results import add_scores, check_stock, evidence
from reserved_worker import tasks_for


class Register(dict[Any, Any]):
    def put(self, k: object, v: object, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if k in self:
            return False
        self[k] = v
        return True


class Volume:
    def commit(self) -> None:
        pass


def test_single_execution_even_on_callback_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    binding = "1" * 64
    record: dict[str, Any] = {
        "key": key(A),
        "owner_id": "in-CPU",
        "call_id": "fc-CPU",
        "binding_sha256": binding,
        "authorization_sha256": "2" * 64,
    }
    coordinator.write(
        tmp_path / "lock.json", {**record, "claim_sha256": digest(record)}
    )
    approvals = {(key(A), binding): "2" * 64}
    claims = Register({key(A): record})
    monkeypatch.setattr(coordinator, "STATE", tmp_path)
    monkeypatch.setattr(modal, "current_input_id", lambda: "in-CPU")
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-CPU")
    monkeypatch.setattr(modal.Volume, "from_name", lambda *a, **kw: Volume())
    events = []

    def opened(report: object) -> dict[str, str]:
        assert (
            claims[key(A), "execution"] == digest(record)
            and (tmp_path / "consumed.json").exists()
        )
        events.append("input")
        return {}

    def crash(*args: object) -> None:
        events.append("worker")
        raise RuntimeError("worker stopped")

    monkeypatch.setattr(coordinator, "inputs", opened)
    workers = {k: SimpleNamespace(spawn=crash) for k in GROUPS}

    def invoke() -> None:
        coordinator.confirm(
            record,
            binding,
            claims,
            approvals,
            Volume(),
            workers,
            {"checkpoints": {"3B": {}}},
            {},
        )

    with pytest.raises(PermissionError):
        coordinator.consume(record, binding, claims, {}, tmp_path)
    with pytest.raises(PermissionError):
        coordinator.consume(
            dict(record, owner_id="in-wrong"), binding, claims, approvals, tmp_path
        )
    with pytest.raises(RuntimeError, match="worker stopped"):
        invoke()
    with pytest.raises(FileExistsError, match="execution consumed"):
        invoke()
    assert events == ["input", "worker"]


def test_reserved_roster_and_context(tmp_path: Path) -> None:
    assert len(selected("aime24")["aime24"]) == 1
    assert "live" not in GROUPS
    assert HELD_COUNTS == {
        "leaderboard_bbh": 60,
        "leaderboard_musr": 24,
        "ifeval": 8,
        "mmlu_pro": 112,
        "minerva_math": 56,
        "aime24": 1,
        "aime25": 0,
        "math_500": 8,
        "humaneval": 8,
        "mbpp": 8,
        "livecodebench": 0,
        "bigcodebench": 8,
    }
    assert set(tasks_for("7B/compiled", "math")) == {"aime24"}
    assert "ifeval" not in tasks_for("3B/r1_only", "language")
    assert "ifeval" in tasks_for("3B/same_size_champion", "language")
    for n in (4096, 32768):
        (tmp_path / "config.json").write_text(
            json.dumps({"max_position_embeddings": n})
        )
        assert context(tmp_path) == min(n, 8192)


def test_two_rows_and_native_grading() -> None:
    rows = [
        {"doc": {"query": "Header\n\n" + s}, "metric": {"pass@k:k=1": i}}
        for i, s in enumerate(["one", "two"])
    ]
    expected = {
        hashlib.sha256(s.encode()).hexdigest(): i
        for s, i in zip(["one", "two"], [3, 16], strict=True)
    }
    assert list(light_metrics(rows, expected).values()) == [0.0, 1.0]
    with pytest.raises(ValueError):
        light_metrics(rows[:1], expected)
    with pytest.raises(ValueError):
        light_metrics(rows * 2, expected)
    results: dict[str, Any] = {
        "eval": {
            str(i): [
                {"base_status": "pass", "plus_status": "pass" if i < 3 else "fail"}
            ]
            for i in range(8)
        },
        "pass@1": 0.38,
    }
    assert sum(item_scores(results, list(results["eval"])).values()) == 3.0
    logs = {
        s: [
            {
                "doc_id": i,
                "doc_hash": digest([s, i]),
                "math_verify": 1,
                "exact_match": 0,
            }
            for i in ids
        ]
        for s, ids in selected("minerva_math").items()
    }
    out = lm_metrics("minerva_math", logs)
    assert sum(out["items"].values()) == 56 and not any(out["exact_match"].values())
    next(iter(logs.values())).pop()
    with pytest.raises(ValueError):
        lm_metrics("minerva_math", logs)


def test_retention_and_evidence() -> None:
    from behavioral_algebra.pareto import evaluate_natural_stop_rollouts

    assert len(set(prompts())) == 64
    record: dict[str, Any] = {
        "tokens": [[1, 2, 3, 4, 1, 2, 3, 4, 7]] * 63 + [[1] * 2048],
        "eos_token_id": 7,
        "logprobs": [[-1.0, -2.0]] * 4,
    }
    native = evaluate_natural_stop_rollouts(record["tokens"], eos_token_id=7)
    assert metrics(record)["repetition_rate"] == native.repetition_rate
    assert metrics(record)["eos_rate"] == 63 / 64
    with pytest.raises(ValueError):
        metrics(dict(record, tokens=record["tokens"][:63]))
    held: dict[str, Any] = {"3B": {}}
    calls = {g: f"fc-{g}" for g in GROUPS}
    models = {"3B": {"config.json": "0" * 64}}
    for group, tasks in GROUPS.items():
        obs = {
            task: {"items": {str(i): 1.0 for i in range(HELD_COUNTS[task])}}
            for task in tasks
        }
        report = {task: {"input_sha256": "1" * 64} for task in tasks}
        add_scores(
            held,
            {
                "arm": "3B",
                "rows": obs,
                "call_id": calls[group],
                "started_utc": "",
                "finished_utc": "",
                "checkpoint_sha256": digest(models["3B"]),
            },
            report,
        )
    records = {"3B": record}
    payload = {
        "heldout": held,
        "retention": records,
        "G_heldout": summarize(records),
        "calls": {"3B": calls},
    }
    evidence(payload, models)
    calls["guard"] = calls["math"]
    with pytest.raises(ValueError):
        evidence(payload, models)
    with pytest.raises(ValueError):
        check_stock({"3B": {"aime25": {"score": 0.0}}}, {"3B": {"aime25": 0.1}})


def test_private_tokenizer_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import reserved_code
    from pilot.custody import sha

    source = tmp_path / "3B"
    arm = source / "linear"
    arm.mkdir(parents=True)
    monkeypatch.setattr(reserved_code, "checkpoint", lambda label: tmp_path / label)
    for name in ("tokenizer.json", "config.json", "model.safetensors"):
        (arm / name).write_bytes(name.encode())
    files = {p.name: sha(p) for p in arm.iterdir()}
    for name in ("merges.txt", "vocab.json"):
        (source / name).write_bytes(name.encode())
    expected = {**files, **{p.name: sha(p) for p in source.iterdir() if p.is_file()}}
    private = reserved_code.private_model(
        "3B/linear", files, expected, tmp_path / "copy"
    )
    assert {p.name: sha(p) for p in private.iterdir()} == expected
    assert {p.name: sha(p) for p in arm.iterdir()} == files
    (source / "merges.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="vocabulary"):
        reserved_code.private_model("3B/linear", files, expected, tmp_path / "other")


def test_retention_screen_and_release_binding() -> None:
    from pilot.replay import read
    from reserved_screen import validate, verify_screen

    study = Path(__file__).resolve().parent
    verify_screen(study)
    report = read(study / "results/prompt_screen.json")
    records = read(study / "results/retention_screen.json")
    assert records["mbpp_release"]["count"] == 378
    records["mbpp_release"]["dense_max_sim"] = 0.5
    with pytest.raises(ValueError, match="mbpp_release"):
        validate(records, report)


@pytest.mark.parametrize(
    "bad",
    [
        "a" * 64,
        "human:12345678-1234-4ABC-8abc-123456789abc",
        "human:12345678-1234-1abc-8abc-123456789abc",
        "human:12345678-1234-4abc-7abc-123456789abc",
        "12345678-1234-4abc-8abc-123456789abc",
        "broken",
        "",
    ],
)
def test_authorization_before_modal(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import reserved_launch
    import stage2_cli

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Contacted Modal")

    monkeypatch.setattr(modal.Dict, "from_name", forbidden)
    monkeypatch.setattr(stage2_cli, "preflight", forbidden)
    monkeypatch.setattr(reserved_launch, "preflight", forbidden)
    monkeypatch.setattr(sys, "argv", ["stage2_cli.py", "confirm"])
    monkeypatch.setattr(stage2_cli, "getpass", lambda prompt: bad)
    with pytest.raises(PermissionError, match="UUIDv4"):
        stage2_cli.main()
    with pytest.raises(PermissionError, match="UUIDv4"):
        reserved_launch.launch(Path("."), bad)
    token = "human:12345678-1234-4abc-8abc-123456789abc"
    assert (
        reserved_launch.authorization(token)
        == hashlib.sha256(token.encode("ascii")).hexdigest()
    )


def test_mounted_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip
    from types import SimpleNamespace

    from pilot.custody import canonical

    volume = tmp_path / "volume"
    volume.mkdir()
    mount = tmp_path / "cache"
    mount.symlink_to(volume, target_is_directory=True)
    state = mount / "version/stage2"
    monkeypatch.setattr(coordinator, "MOUNT", mount)
    monkeypatch.setattr(coordinator, "STATE", state)
    call = SimpleNamespace(object_id="fc-test", get=lambda: "archive")
    receipt = {
        "arm": "3B",
        "group": "guard",
        "call_id": "fc-test",
        "claim_sha256": "claim",
        "checkpoint_sha256": digest({}),
        "rows": {"guard": {}},
    }

    def retrieve(*args: object) -> dict[str, bytes]:
        return {"receipt.json": gzip.compress(canonical(receipt))}

    monkeypatch.setattr(spool, "retrieve", retrieve)
    assert coordinator.collect(None, call, "3B", "guard", "claim", {}) == receipt
    target = tmp_path / "outside"
    target.write_bytes(b"unchanged")

    def escape(*args: object) -> dict[str, bytes]:
        (state / "artifacts/fc-escape/receipt.json").symlink_to(target)
        return retrieve()

    call.object_id = "fc-escape"
    monkeypatch.setattr(spool, "retrieve", escape)
    with pytest.raises(ValueError, match="Linked"):
        coordinator.collect(None, call, "3B", "guard", "claim", {})
    assert target.read_bytes() == b"unchanged"
    for invalid in ("../escape", "/absolute"):
        with pytest.raises(ValueError):
            coordinator.artifact_path(state, invalid)


def test_math_transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip

    import reserved_code
    import reserved_language
    import reserved_worker
    from pilot.custody import sha

    source = tmp_path / "3B"
    edited = source / "linear"
    edited.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "tokenizer.json", "merges.txt"):
        (edited / name).write_bytes(name.encode())
    (source / "vocab.json").write_text("stock")
    files = {p.name: sha(p) for p in edited.iterdir()}
    stock = {**files, "vocab.json": sha(source / "vocab.json")}
    arm = "3B/linear"
    record = {
        "claim_sha256": "claim",
        "tickets": {arm: {"math": digest("ticket")}},
        "inputs": {},
        "checkpoints": {"3B": stock, arm: files},
    }
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-test")
    monkeypatch.setattr(reserved_worker, "read", lambda p: record)
    monkeypatch.setattr(reserved_worker, "checkpoint", lambda label: tmp_path / label)
    monkeypatch.setattr(reserved_code, "checkpoint", lambda label: tmp_path / label)

    def simulate(work: Path, model: Path, tasks: list[str]) -> dict[str, Any]:
        assert not model.is_relative_to(work.parent)
        assert (model / "vocab.json").read_text() == "stock"
        assert (model / "model.safetensors").exists()
        work.mkdir()
        (work / "upstream.log").write_bytes(b"results")
        (work / "details_aime24_reserved.parquet").write_bytes(b"details")
        (work / "tokenizer.json").write_bytes(b"omit")
        return {}

    monkeypatch.setattr(reserved_language, "math_tasks", simulate)

    def emit(payload: dict[str, bytes]) -> str:
        assert set(payload) == {
            "receipt.json",
            "light/upstream.log",
            "light/details_aime24_reserved.parquet",
        }
        assert gzip.decompress(payload["light/upstream.log"]) == b"results"
        return "transfer"

    monkeypatch.setattr(spool, "emit", emit)
    assert reserved_worker.measure(arm, "math", "ticket", "claim") == "transfer"
    for ext in (".bin", ".safetensors", ".pt"):
        log = tmp_path / ("logs" + ext)
        log.mkdir()
        (log / ("model" + ext)).touch()
        with pytest.raises(ValueError, match="checkpoint"):
            reserved_worker.artifacts(log)


def test_bigcodebench_rounding_and_reference(tmp_path: Path) -> None:
    import bigcode_open
    from pilot.custody import canonical

    ids = ["a", "b", "c"]
    rows = {
        k: [{"task_id": k, "status": v}]
        for k, v in zip(ids, ("pass", "fail", "timeout"), strict=True)
    }
    (tmp_path / "bigcodebench_eval_results.json").write_bytes(canonical({"eval": rows}))
    path = tmp_path / "bigcodebench_pass_at_k.json"
    good = {"gt_pass_rate": 1, "failed_tasks": [], "pass@1": 0.333}
    path.write_bytes(canonical(good))
    assert bigcode_open.item_scores(tmp_path, ids) == {"a": 1.0, "b": 0.0, "c": 0.0}
    for change in ({"pass@1": 0.335}, {"gt_pass_rate": 0.75}, {"failed_tasks": ["c"]}):
        path.write_bytes(canonical({**good, **change}))
        with pytest.raises(ValueError):
            bigcode_open.item_scores(tmp_path, ids)
