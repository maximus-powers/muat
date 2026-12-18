"""Admission tests with no network, GPUs or production ledger."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from weight_decoding import resilient_stage2_custody as ledger

from assets import MODELS, RECEIVERS, SUITES
from capture import SPECIALISTS, eligible
from circuits import COMPUTE, matrix, residuals
from custody import STANDING, TEST_TOKEN, coordinate, fixture, synthetic_worker
from integrity import FIELDS, require_native
from plus import reduce_tasks
from pools import CANARY, encode
from routing import Router, fixed_budget, impose
from score_frozen import SCOPE, canaries, read, sha, stock_floor

ROOT = Path(__file__).resolve().parents[1]


def test_screening() -> None:
    screen = read(ROOT / "screen.json")
    assert screen["reserved_n"] == 64
    assert screen["tokenizers"] == ["1.5B", "deduction", "instruction3", "encoder"]
    assert screen["humaneval"] == {"eligible": 93, "replaced": 3}
    assert (
        screen["audit"]["retention_collisions"]
        == screen["audit"]["benchmark_collisions"]
        == 0
    )
    for reference in ("public", "development", "combined"):
        assert max(screen["audit"][reference]) < 0.50
    assert screen["panels"] == read(ROOT / "dev_freeze_manifest.json")["panels"]
    assert len(screen["open_indices"]) == 6
    for suite, indices in screen["open_indices"].items():
        assert len(set(indices)) == 24 and CANARY[suite][0] not in indices
    assert set(screen["open_indices"]) == set(SUITES)
    assert max(screen["cross_ceilings"]) < 0.85
    assert max(max(x) for x in screen["ceilings"].values()) < 0.50
    assert set(screen["open_indices"]["ifeval"]).isdisjoint(
        read(ROOT / "validation.json")["ifeval"]
    )


@pytest.mark.parametrize("name", SPECIALISTS)
def test_eligible(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    eligible(name)
    row = read(ROOT / "evidence" / f"mink-{name}.json")
    assert canaries(row) and row["revision"] == MODELS[name][1]
    row["suites"]["ifeval"]["eligible"] = False
    with pytest.raises(ValueError):
        canaries(row)


def test_preserve_rejected_donors() -> None:
    assert not canaries(read(ROOT / "evidence/mink-math.json"))
    assert not canaries(read(ROOT / "evidence/mink-instruction.json"))


@pytest.mark.parametrize(
    ("receiver", "depth"), tuple(zip(RECEIVERS, [28, 36], strict=True))
)
@pytest.mark.parametrize("width", [256, 512])
def test_exact_expert_ram(receiver: str, depth: int, width: int) -> None:
    loads = torch.arange(depth, dtype=torch.float)
    plans = [
        p
        for p in matrix()
        if p.receiver == receiver and p.width == width and p.policy == "live"
    ]
    assert len(plans) == 6 and len({p.depths(loads) for p in plans}) == 6
    assert {len(p.depths(loads)) * (p.count + 8) * width for p in plans} == {
        depth * 24 * width
    }
    assert plans[0].depths(loads) == tuple(range(depth // 2, depth))
    assert plans[1].depths(loads) == tuple(range(depth // 2))
    assert plans[2].depths(loads) == tuple(range(depth))
    assert len({(x.name, c) for x in matrix() for c in COMPUTE}) == 216


def test_matched_controls() -> None:
    h = [[13, 2, 0, 0, 0, 0, 0, 0, 5], [0, 1, 2, 3, 4, 5, 6, 7, 8]]
    allocation = fixed_budget(h)
    target = sum(sum(i * v for i, v in enumerate(row)) / sum(row) for row in h)
    assert abs(sum(allocation) - target) <= 0.5
    k = torch.arange(9)
    gate = impose(torch.randn(9, 24), k)
    assert torch.equal((gate.softmax(-1).topk(8).indices < 16).sum(1), k)
    r = Router("momentum", "sink", [])
    x = torch.ones(7, 24)
    assert torch.equal(r.apply(0, x), 0.5 * x)
    assert torch.equal(r.apply(1, x), 0.75 * x)
    assert torch.equal(r.apply(0, x), 0.5 * x)


def test_pairing_excludes_own_trajectory() -> None:
    x = torch.cat([torch.ones(4, 3), torch.zeros(4, 3)])
    donor = {"0.output": torch.randn(8, 5)}
    delta = residuals([donor], 0, 2, x)[0]
    torch.testing.assert_close(delta[:4], -torch.ones_like(x[:4]))
    torch.testing.assert_close(delta[4:], torch.ones_like(x[4:]))


def test_item_counts() -> None:
    a = {"base_status": "pass", "plus_status": "pass"}
    b = {"base_status": "pass", "plus_status": "timeout"}
    data = {"eval": {"a": [a], "b": [b]}}
    assert reduce_tasks(data, ["b", "a"]) == [0, 1]
    with pytest.raises(ValueError):
        reduce_tasks(data, ["a", "a"])
    data["eval"]["a"].append(a)
    with pytest.raises(ValueError):
        reduce_tasks(data, ["a", "b"])
    assert not stock_floor(8, 24)["passed"]
    assert stock_floor(23, 64)["passed"]


def test_reader_requires_top_level_theta(tmp_path: Path) -> None:
    a = tmp_path / "stock"
    b = tmp_path / "export"
    config = dict.fromkeys(FIELDS, 1)
    config["rope_theta"] = 1000000
    for root in (a, b):
        root.mkdir()
        (root / "generation_config.json").write_bytes(
            encode({"eos_token_id": [151645, 151643]})
        )
    (a / "config.json").write_bytes(encode(config))
    exported = dict(
        **config,
        architectures=["Qwen2MoeForCausalLM"],
        norm_topk_prob=False,
        num_experts_per_tok=8,
    )
    (b / "config.json").write_bytes(encode(exported))
    require_native(a, b)
    del exported["rope_theta"]
    exported["rope_parameters"] = {"rope_theta": 1000000}
    (b / "config.json").write_bytes(encode(exported))
    with pytest.raises(ValueError):
        require_native(a, b)


class MemoryVolume:
    def commit(self) -> None:
        pass

    def reload(self) -> None:
        pass


def test_end_to_end_without_git(tmp_path: Path) -> None:
    volume = MemoryVolume()
    root = tmp_path / "study"
    root.mkdir()
    shutil.copy(ROOT / "score_frozen.py", root / "score_frozen.py")
    fixture(root)
    for name in ("cache", "spool"):
        physical = tmp_path / f"mounted-{name}"
        physical.mkdir()
        (tmp_path / name).symlink_to(physical, target_is_directory=True)
    cache, spool = tmp_path / "cache", tmp_path / "spool"
    calls: dict[str, Any] = {}

    def spawn(worker: str) -> Any:
        key = f"fc-{len(calls)}"
        receipt = synthetic_worker(spool, worker, "run", volume)
        calls[key] = SimpleNamespace(object_id=key, get=lambda: receipt)
        return calls[key]

    def run(token: str = TEST_TOKEN, execution: str = "run") -> bytes:
        return coordinate(
            root,
            cache,
            spool,
            volume,
            volume,
            root,
            token,
            execution,
            spawn,
            calls.__getitem__,
        )

    def replay() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )

    assert not (root / ".git").exists()
    assert (
        replay().stdout.strip()
        == "Development freeze verified. Stage 2 remains sealed."
    )
    assert STANDING.endswith(SCOPE)
    with pytest.raises(ValueError):
        run(STANDING)
    assert not list(cache.iterdir())
    audit = root / "referee.json"
    original = audit.read_bytes()
    audit.write_bytes(original.replace(b'"preclaim":true', b'"preclaim":false'))
    with pytest.raises(ValueError):
        run()
    assert not list(cache.iterdir())
    audit.write_bytes(original)
    body = run()
    assert body == run() and len(calls) == 2
    with pytest.raises(ValueError):
        run(execution="second")
    (root / "heldout.json").write_bytes(body)
    (root / "heldout.sha256").write_text(sha(body))
    assert replay().stdout.strip() == "Held-out replay verified."
    data = json.loads(body)
    data["results"][0]["payload"]["scores"][0] = 1
    (root / "heldout.json").write_bytes(encode(data))
    (root / "heldout.sha256").write_text(sha(encode(data)))
    assert replay().returncode != 0
    with pytest.raises(FileExistsError):
        ledger.publish_exclusive(
            cache, Path("locks") / next((cache / "locks").iterdir()).name, b"again"
        )


def test_no_symlink_traversal(tmp_path: Path) -> None:
    (tmp_path / "bad").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        ledger.publish_exclusive(tmp_path, Path("bad/row"), b"x")
    assert not (tmp_path / "row").exists()


def test_retention_replay() -> None:
    import math
    from dataclasses import asdict

    from behavioral_algebra.pareto import evaluate_natural_stop_rollouts

    from score_frozen import retention_witness, verify_retention

    tokens = [[1, 2, 3, 4, 1, 2, 3, 4, 151645], [1, 2, 3]] * 64
    held = {"tokens": tokens, "n": 128, "logprobs": [-1.0] * 128}
    stats = asdict(evaluate_natural_stop_rollouts(tokens, eos_token_id=151645))
    summary = {**stats, **retention_witness(held), "ppl": math.e}
    verify_retention(summary)
    summary["rollouts"][0][2] -= 1
    with pytest.raises(ValueError, match="Inconsistent"):
        verify_retention(summary)


def test_inventory_order() -> None:
    from score_frozen import verify_designs

    dev = read(ROOT / "dev_freeze_manifest.json")
    verify_designs(ROOT, dev)
    dev["status"] = "frozen"
    dev["workers"] = ["1.5B/retention"]
    with pytest.raises(ValueError):
        verify_designs(ROOT, dev)


def test_no_conflicting_dispatch(tmp_path: Path) -> None:
    from custody import exclusive

    exclusive(tmp_path, "approvals/a", b"first")
    exclusive(tmp_path, "approvals/a", b"first")
    with pytest.raises(ValueError):
        exclusive(tmp_path, "approvals/a", b"second")


def test_mi_cancellation_bound() -> None:
    from score_frozen import verify_routing

    arm = "1.5B-256-high-live"
    info = read(ROOT / "evidence/checkpoints.json")[arm]
    data = read(ROOT / "dev_freeze_manifest.json")["results"][arm + "-sink"]["routing"]
    data["mi_nats"] = -3.2653618371328133e-18
    verify_routing(data, info)
    data["mi_nats"] = -1e-8
    with pytest.raises(ValueError, match="trajectory"):
        verify_routing(data, info)


def test_fixed_controls_replay() -> None:
    from score_frozen import verify_fixed

    results = read(ROOT / "dev_freeze_manifest.json")["results"]
    paired = "3B-256-high-live-"
    sink = results[paired + "sink"]["routing"]
    fixed = results[paired + "fixed"]["routing"]
    verify_fixed(sink, fixed)
    fixed["active_hist"][0] = [1] * 9
    with pytest.raises(ValueError, match="budget"):
        verify_fixed(sink, fixed)


def test_modal_worker_settings() -> None:
    from unittest.mock import MagicMock

    from remote import register

    app = MagicMock()
    register(app, MagicMock(), MagicMock(), MagicMock(), MagicMock())
    judge, gpu, leader = [entry.kwargs for entry in app.function.call_args_list]
    assert all(
        x["retries"] == 0 and x["single_use_containers"] for x in (judge, gpu, leader)
    )
    assert all(
        x["nonpreemptible"] is True and x.get("gpu") is None for x in (judge, leader)
    )
    assert leader["max_containers"] == 1
    assert (judge["timeout"], gpu["timeout"], leader["timeout"]) == (3600, 7200, 86400)
    assert judge["block_network"] and "volumes" not in judge
    assert gpu["gpu"] == "L40S" and gpu["nonpreemptible"] is False
    assert set(gpu["volumes"]) == {"/cache", "/spool"}


def test_registration_matches_scoring_code() -> None:
    receipt = read(ROOT / "evidence/preflight.json")
    registered = receipt["registration"]
    assert registered["remote_sha256"] == sha((ROOT / "remote.py").read_bytes())
    assert registered["worker_invocations"] == registered["containers"] == 0
    assert set(registered["functions"]) == {"grade", "evaluate", "leader"}
    assert registered["timeouts"] == {"grade": 3600, "evaluate": 7200, "leader": 86400}
    assert registered["python"] == receipt["synthetic"]["python"] == "3.12"
    assert receipt["synthetic"]["pre_spawn_custody_records"] == 0
    assert registered["mounts"] == receipt["synthetic"]["mounts"] == "ephemeral"
    for name, expected in receipt["synthetic"]["files"].items():
        assert sha((ROOT / name).read_bytes()) == expected
