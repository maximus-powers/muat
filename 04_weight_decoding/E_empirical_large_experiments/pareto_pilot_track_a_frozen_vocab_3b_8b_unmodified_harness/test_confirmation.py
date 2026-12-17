"""Check a complete disposable export with no GPU, Modal state or Git history."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from pilot.custody import A, canonical, key, sha
from pilot.paired import paired
from pilot.replay import package_hashes, read
from reserved_data import GROUPS, digest
from reserved_guard import summarize
from reserved_panel import verify_panel
from reserved_replay import available, check_heldout, verify
from reserved_results import replay

HERE = Path(__file__).resolve().parent
Record = dict[str, Any]


def disposable(tmp: Path) -> Path:
    study = tmp / "domain" / "study" / A
    bound = read(HERE / "scorer_binding.json")
    for name in (*bound["files"], "dev_freeze_manifest.json", "scorer_binding.json"):
        target = study / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / name, target)
    for name in package_hashes(HERE.parents[2]):
        target = tmp / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE.parents[2] / name, target)
    return study


def synthetic(study: Path) -> Record:
    data = read(study / "dev_freeze_manifest.json")
    held = available(data)
    traces: Record = {}
    calls: Record = {}
    for n, (arm, tasks) in enumerate(held.items()):
        calls[arm] = {g: f"fc-test{n}{g}" for g in GROUPS}
        traces[arm] = {
            "tokens": [[1, 2, 7]] * 64,
            "eos_token_id": 7,
            "logprobs": [[-1.0]] * 4,
        }
        stamp = "2026-01-0" + ("2" if "/" in arm else "1") + "T00:00:00+00:00"
        for task, row in tasks.items():
            if row.get("status") == "quarantined_mink":
                continue
            items = {
                digest(["test", task, i]): 1.0
                for i in range(data["heldout_counts"][task])
            }
            group = next(g for g, group_tasks in GROUPS.items() if task in group_tasks)
            row.update(
                items=items,
                score=1.0,
                call_id=calls[arm][group],
                started_utc=stamp,
                finished_utc=stamp,
            )
            if task == "minerva_math":
                row["exact_match"] = items
            if "/" in arm:
                row["paired"] = paired(items, items)
    return {
        "stage": 2,
        "checkpoints": data["checkpoints"],
        "heldout": held,
        "calls": calls,
        "retention": traces,
        "G_heldout": summarize(traces),
    }


def test_export_replay_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MUAT_CLAIM_COMMITMENT_SHA256", raising=False)
    study = disposable(tmp_path)
    assert not (tmp_path / ".git").exists()
    cmd = [sys.executable, "-S", "score_frozen.py"]
    assert (
        subprocess.check_output(cmd, cwd=study, text=True).strip()
        == "Development freeze verified. Stage 2 remains sealed."
    )
    folder = study / "results/stage2"
    folder.mkdir()
    claim = {
        "key": key(A),
        "owner_id": "in-fixture",
        "call_id": "fc-fixture",
        "binding_sha256": sha(study / "scorer_binding.json"),
        "authorization_sha256": "a" * 64,
    }
    (folder / "claim.json").write_bytes(canonical(claim))
    (folder / "lock.json").write_bytes(
        canonical({**claim, "claim_sha256": digest(claim)})
    )
    output = synthetic(study)
    output["claim_sha256"] = digest(claim)
    path = folder / "measurements.json"
    path.write_bytes(canonical(output))
    anchor = study / "heldout_commitment.sha256"
    anchor.write_text(digest({p.name: sha(p) for p in folder.iterdir()}) + "\n")
    assert (
        subprocess.check_output(cmd, cwd=study, text=True).strip()
        == "Held-out replay verified."
    )
    output["retention"]["3B"]["tokens"][0] = [1, 7, 7]
    path.write_bytes(canonical(output))
    with pytest.raises(PermissionError, match="commitment"):
        verify(study)
    anchor.write_text(digest({p.name: sha(p) for p in folder.iterdir()}) + "\n")
    with pytest.raises(ValueError, match="rollout"):
        replay(study)


def test_spent_item_is_rejected(tmp_path: Path) -> None:
    study = disposable(tmp_path)
    verify_panel(study)
    path = study / "split.json"
    split = read(path)
    split["aime24"]["aime24"]["reserved"] = [21]
    path.write_bytes(canonical(split))
    audit = study / "results/confirmation_audit.json"
    audit.write_bytes(canonical({**read(audit), "split_sha256": sha(path)}))
    with pytest.raises(ValueError):
        verify_panel(study)


def test_open_only_ids_remain_excluded() -> None:
    data = read(HERE / "dev_freeze_manifest.json")
    rows = synthetic(HERE)["heldout"]
    opened = next(iter(data["open"]["3B"]["aime25"]["items"]))
    rows["3B"]["aime24"]["items"] = {opened: 1.0}
    with pytest.raises(ValueError, match="Reused development"):
        check_heldout(data, rows, read(HERE / "results/prompt_screen.json"))


def test_shared_draw_cannot_be_rebound_independently(tmp_path: Path) -> None:
    study = disposable(tmp_path)
    path = study / "results/confirmation_audit.json"
    audit = read(path)
    audit["screens"]["worked"]["open"]["lexical"] = 0.25
    path.write_bytes(canonical(audit))
    with pytest.raises(ValueError, match="shared panel"):
        verify_panel(study)
