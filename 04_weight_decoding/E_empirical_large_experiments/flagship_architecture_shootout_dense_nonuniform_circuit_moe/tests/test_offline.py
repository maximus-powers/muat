from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pytest

import custody
import offline_assets
from score_frozen import DIRECTIVE, FROZEN_PATH, SCOPE, SPOOL, STUDY, sha


def test_evaluator_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = tmp_path / "upstream"
    prefix.mkdir()
    source = prefix / offline_assets.TINY
    source.write_bytes(b"fixture")
    monkeypatch.setattr(offline_assets, "PREFIX", prefix)
    with pytest.raises(ValueError, match="Invalid tinyBenchmarks"):
        offline_assets.stage(tmp_path)
    monkeypatch.setattr(offline_assets, "TINY_SHA", sha(b"fixture"))
    offline_assets.stage(tmp_path)
    for work in (tmp_path, tmp_path / "extended_tasks/tiny_benchmarks"):
        assert (work / offline_assets.TINY).resolve() == source
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        assert offline_assets.OFFLINE[name] == "1"


def test_separate_reservations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = tmp_path / "stage1/frozen"
    original.mkdir(parents=True)
    active = tmp_path / FROZEN_PATH
    active.mkdir()
    assert active != original and SCOPE == STUDY + "_stage2_v2"
    plan = b"original reservation"
    monkeypatch.setattr(custody, "ORIGINAL_PLAN", sha(plan))
    paths = [
        tmp_path / "tokens" / sha(UUID(DIRECTIVE).bytes),
        tmp_path / "bindings" / sha((STUDY + "_stage2").encode()),
        tmp_path / "claims" / custody.ORIGINAL_CLAIM / "plan.json",
    ]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_bytes(plan)
    # An inaccessible result must have no bearing on the reservation check.
    paths[2].with_name("result").symlink_to(tmp_path / "missing")
    assert "v1 1/1/1/1/0, v2 0/0/0/0/0" in custody.check_custody(tmp_path, sealed=True)
    for path in (
        tmp_path / SPOOL / "claims",
        tmp_path / SPOOL / "locks",
        active / "heldout",
    ):
        path.mkdir(parents=True)
        with pytest.raises(ValueError, match="Active custody"):
            custody.check_custody(tmp_path, sealed=True)
        path.rmdir()
    assert all(p.read_bytes() == plan for p in paths)
    (original / "heldout").mkdir()
    commitment = original / "heldout/commitment.sha256"
    commitment.touch()
    with pytest.raises(ValueError, match="historical commitment"):
        custody.check_custody(tmp_path, sealed=False)
    commitment.unlink()
    paths[0].write_bytes(b"drift")
    with pytest.raises(ValueError, match="reservation drift"):
        custody.check_custody(tmp_path, sealed=True)


def test_reject_link_to_old_ledger(tmp_path: Path) -> None:
    (tmp_path / SPOOL).symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Linked custody"):
        custody.check_custody(tmp_path, sealed=True)


def test_worker_requires_current_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import banks
    import shard
    from score_frozen import canonical, plan

    study = tmp_path / FROZEN_PATH
    (study / "results").mkdir(parents=True)
    binding = {"freeze_manifest_sha256": "a" * 64, "scorer_binding_sha256": "b" * 64}
    manifest: dict[str, object] = {"arms": ["fixture"], "panels": {}}

    def inspect(root: Path) -> tuple[dict[str, object], dict[str, str]]:
        assert root == study
        return manifest, binding

    monkeypatch.setattr(shard, "inspect", inspect)
    monkeypatch.setattr(banks, "HERE", study)
    proof = {
        "status": "independent-pass",
        "scope": SCOPE,
        "synthetic": False,
        "binding": binding,
    }
    identity = sha(canonical({**proof, "audit_sha256": sha(canonical(proof))}))
    key = "fixture/retention"
    workers = plan(["fixture"])
    record = {
        "claim": identity,
        "execution": identity,
        "approval": {"scope": SCOPE, "binding": {"claim_key": SCOPE, **binding}},
        "workers": workers,
        "options": {"retries": 0, "nonpreemptible": True},
    }
    old = tmp_path / "claims" / identity
    old.mkdir(parents=True)
    (old / "plan.json").write_bytes(canonical(record))
    (old / f"{workers.index(key)}.intent").write_bytes(canonical(key))
    target = tmp_path / "private"
    with pytest.raises(ValueError, match="Missing evidence"):
        shard.view(tmp_path, target, key, identity)
    assert not target.exists()
    active = tmp_path / SPOOL
    current = active / "claims" / identity
    current.mkdir(parents=True)
    for path in old.iterdir():
        (current / path.name).write_bytes(path.read_bytes())
    for name in ("light_filter.py", "sources.json", "screen.json"):
        (study / name).touch()
    (study / "split.json").write_bytes(canonical({"audit": {}}))
    (study / "results/fixture.json").write_bytes(canonical({"checkpoint": {}}))
    prepared = active / "prepared" / identity
    prepared.mkdir(parents=True)
    index = {}
    for name in ("row_map.json", "open_ids.json", "code_ids.json"):
        (prepared / name).write_bytes(b"{}")
        index[name] = sha(b"{}")
    (prepared / "index.json").write_bytes(canonical(index))
    (study / "confirmation_inputs.json").write_bytes(canonical(index))
    assert shard.view(tmp_path, target, key, identity) == {}
    assert (target / "row_map.json").read_bytes() == b"{}"
