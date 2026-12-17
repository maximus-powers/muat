"""Exercise sealed and post-export replay in disposable trees only."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parent.parent
        / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
    ),
)

from pilot.custody import A, B, canonical, key, sha
from pilot.paired import paired
from pilot.replay import read

from admission import (
    DONORS,
    GAP_THRESHOLD,
    OPEN_FLOORS,
    REUSE,
    STOCK,
    eligibility,
    retention,
)
from evidence import (
    CHAT_DIGEST,
    VERSIONS,
    Record,
    binding,
    digest,
    floors,
    identifiers,
    partition,
    verify,
)

HERE = Path(__file__).resolve().parent


def fixture_tree(tmp_path: Path) -> Path:
    study = tmp_path / "domain" / "experiments" / B
    study.mkdir(parents=True)
    for pattern in (
        "*.py",
        "PROTOCOL.md",
        "split.json",
        "light_ids.json",
        "mergekit/*/*.yaml",
        "results/*.json",
    ):
        for src in HERE.glob(pattern):
            target = study / src.relative_to(HERE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
    shutil.copytree(
        HERE.parent / A / "pilot",
        study.parent / A / "pilot",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for path in HERE.parents[2].glob("0[234]_*/*/src/**/*.py"):
        dest = tmp_path / path.relative_to(HERE.parents[2])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    return study


def synthetic_panel(data: Record, side: str) -> Record:
    panel: Record = {}
    for arm in DONORS:
        panel[arm] = {}
        for task, ok in data["eligibility"][arm].items():
            if not ok:
                continue
            if arm in REUSE:
                source = REUSE[arm]
                panel[arm][task] = {**panel[source][task], "reused_from": source}
                continue
            items = dict.fromkeys(identifiers(data["split"], task, side), 1.0)
            timestamp = (
                "2026-01-01T00:00:00+00:00"
                if arm in STOCK
                else "2026-01-02T00:00:00+00:00"
            )
            row: Record = {
                "score": 1.0,
                "calibration_retention_passed": data["guards"][arm][
                    "calibration_retention_passed"
                ],
                "items": items,
                "call_id": "fc-synthetic",
                "started_utc": timestamp,
                "finished_utc": timestamp,
                "raw_output_sha256": "2" * 64,
                "receipt_sha256": "3" * 64,
                "version": VERSIONS.get(task, "0.4.13"),
                "checkpoint_sha256": digest(data["checkpoints"][arm]),
                "accuracy_per_billion": 1e9 / data["guards"][arm]["parameters"],
            }
            if (
                task in {"humaneval", "mbpp", "bigcodebench"}
                and "vocab.json" not in data["checkpoints"][arm]
            ):
                row["native_vocab_sha256"] = data["checkpoints"]["1.5B"]["vocab.json"]
            if task == "minerva_math":
                row.update(metric="math_verify", exact_match=items)
            if arm not in STOCK:
                row["paired"] = paired(items, items)
            panel[arm][task] = row
    return panel


def synthetic_freeze(study: Path) -> Record:
    runs = read(study / "results/development_runs.json")["runs"]
    data: Record = {
        "stage": 1,
        "donor_captures": read(study / "results/donor_captures.json"),
        "minerva_metric": "math_verify",
        "key": key(B),
        "split": partition(study),
        "split_audit": read(study / "results/split_audit.json"),
        "gap_threshold": GAP_THRESHOLD,
        "screen": sha(study / "results/prompt_screen.json"),
        "stock_floors": OPEN_FLOORS,
        "eligibility": eligibility(runs),
        "guards": {},
        "checkpoints": {},
    }
    for arm in DONORS:
        cached = runs.get(REUSE.get(arm, arm).replace("/", "-"), {})
        data["checkpoints"][arm] = cached.get(
            "files",
            dict.fromkeys(
                (
                    "tokenizer.json",
                    "vocab.json",
                    "tokenizer_config.json",
                    "model.safetensors",
                    "config.json",
                ),
                "a" * 64,
            ),
        )
        baseline = runs[arm if arm in STOCK else "1.5B"]
        guard = {
            k: cached.get(k, baseline[k]) for k in ("parameters", "ppl", "rollouts")
        }
        guard.update(
            input_donors=list(DONORS[arm]),
            receipt_sha256="c" * 64,
            chat_sha256=CHAT_DIGEST,
        )
        guard["calibration_retention_passed"] = retention(baseline, guard)
        data["guards"][arm] = guard
    data["open"] = synthetic_panel(data, "open")
    data["heldout_floors"] = floors(data["open"], data["split"])
    manifest = study / "dev_freeze_manifest.json"
    manifest.write_bytes(canonical(data))
    (study / "scorer_binding.json").write_bytes(canonical(binding(study, manifest)))
    return data


def synthetic_export(study: Path, data: Record) -> None:
    claim = {
        "key": key(B),
        "binding_sha256": sha(study / "scorer_binding.json"),
        "owner_id": "in-synthetic",
        "call_id": "fc-synthetic",
        "authorization_sha256": "f" * 64,
    }
    folder = study / "results/stage2"
    folder.mkdir()
    (folder / "claim.json").write_bytes(canonical(claim))
    (folder / "lock.json").write_bytes(
        canonical(dict(**claim, claim_sha256=digest(claim)))
    )
    (folder / "measurements.json").write_bytes(
        canonical(
            {
                "stage": 2,
                "claim_sha256": digest(claim),
                "checkpoints": data["checkpoints"],
                "guards": data["guards"],
                "eligibility": data["eligibility"],
                "heldout": synthetic_panel(data, "reserved"),
            }
        )
    )
    (study / "heldout_commitment.sha256").write_text(
        digest({p.name: sha(p) for p in folder.iterdir()}) + "\n"
    )


def test_zero_flag_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUAT_CLAIM_COMMITMENT_SHA256", raising=False)
    study = fixture_tree(tmp_path)
    data = synthetic_freeze(study)
    cmd = [sys.executable, "-S", "score_frozen.py"]
    assert (
        subprocess.check_output(cmd, cwd=study, text=True)
        == "Development freeze verified. Stage 2 remains sealed.\n"
    )
    synthetic_export(study, data)
    assert (
        subprocess.check_output(cmd, cwd=study, text=True)
        == "Held-out replay verified.\n"
    )
    folder = study / "results/stage2"
    path = folder / "measurements.json"
    altered = read(path)
    altered["guards"]["1.5B/same_size_champion"]["calibration_retention_passed"] = True
    path.write_bytes(canonical(altered))
    with pytest.raises(PermissionError, match="commitment"):
        verify(study)
    (study / "heldout_commitment.sha256").write_text(
        digest({p.name: sha(p) for p in folder.iterdir()})
    )
    with pytest.raises(ValueError, match="calibration"):
        verify(study)


def test_reserved_plan_keeps_failed_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import confirmation
    from test_custody import Register, Volume

    study = fixture_tree(tmp_path)
    data = synthetic_freeze(study)
    binding_hash = sha(study / "scorer_binding.json")
    claim = {
        "key": key(B),
        "binding_sha256": binding_hash,
        "owner_id": "in-test",
        "call_id": "fc-test",
        "authorization_sha256": "a" * 64,
    }
    authenticated = digest(claim)
    root = tmp_path / "temporary"
    lock = root / "stage2" / "lock.json"
    lock.parent.mkdir(parents=True)
    lock.write_bytes(canonical({**claim, "claim_sha256": authenticated}))
    register = Register({key(B): claim})
    approvals = {(key(B), binding_hash): claim["authorization_sha256"]}
    volume = Volume()
    # Replace model bytes only. Keep claim, lock, checkpoint inventory,
    # stock admission and split checks active.
    monkeypatch.setattr("pilot.custody.verify_checkpoint", lambda path, files: None)
    rows = synthetic_panel(data, "reserved")
    seen = []

    def upstream(arm: str, path: Path, plan: dict[str, dict[str, list[int]]]) -> Record:
        seen.append(arm)
        assert plan.keys() == rows[arm].keys()
        for task, subtasks in plan.items():
            assert {f"{sub}/{i}" for sub, ids in subtasks.items() for i in ids} == rows[
                arm
            ][task]["items"].keys()
        assert path.name == arm.split("/")[-1]
        result: Record = rows[arm]
        return result

    with pytest.raises(PermissionError, match="Approval"):
        confirmation.score_reserved(
            study, root, volume, register, {}, claim, authenticated, upstream
        )
    assert not seen
    output = confirmation.score_reserved(
        study, root, volume, register, approvals, claim, authenticated, upstream
    )
    assert seen == [arm for arm in DONORS if arm not in REUSE]
    local = "1.5B/same_size_champion"
    assert not output["guards"][local]["calibration_retention_passed"]
    assert output["heldout"][local].keys() == OPEN_FLOORS.keys()
    assert "ifeval" not in output["heldout"]["1.5B/r1_only"]
    assert "minerva_math" not in output["heldout"]["1.5B/compiled"]
