"""Exercise sealed and post-export replay in disposable trees only."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(
    1,
    str(
        Path(__file__).resolve().parent.parent
        / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
    ),
)

from pilot.custody import A, B, canonical, sha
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
    source_hashes,
    verify,
)
from execution import KEY, STATE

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
    shutil.copyfile(
        HERE.parent / A / "reserved_panel.py", study.parent / A / "reserved_panel.py"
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
            if not ok or not identifiers(data["split"], task, side):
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
            if side == "reserved":
                row["input_subset_sha256"] = digest(sorted(items))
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
        "confirmation_sources": source_hashes(study),
        "donor_captures": read(study / "results/donor_captures.json"),
        "minerva_metric": "math_verify",
        "key": KEY,
        "split": partition(study),
        "split_audit": read(study / "results/confirmation_audit.json"),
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


def trace_fixture(files: Record) -> Record:
    from heldout import EOS
    from retention_bank import PROMPTS, PROSE

    return {
        "checkpoint_sha256": digest(files),
        "call_id": "fc-synthetic",
        "eos_token_id": EOS,
        "passages": [
            {"text": text, "token_ids": [1, 2, 3], "log_probs": [-1.0, -2.0]}
            for text in PROSE
        ],
        "generations": [
            {"index": i, "token_ids": [1, 1, 1, 1, 1, EOS]} for i in PROMPTS
        ],
    }


def synthetic_export(study: Path, data: Record) -> None:
    from execution import marker
    from heldout import summarize

    traces = {arm: trace_fixture(files) for arm, files in data["checkpoints"].items()}
    claim = {
        "key": KEY,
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
    (folder / "execution.json").write_bytes(
        canonical(marker(study, claim, digest(claim)))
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
                "G_heldout": traces,
                "retention": summarize(traces, data),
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


def test_single_execution_with_verified_checkpoints(tmp_path: Path) -> None:
    import confirmation
    from execution import COMMITMENT, EXECUTION, authorization, claim_once
    from reserved import Plan
    from test_custody import Register, Volume

    study = fixture_tree(tmp_path)
    root = tmp_path / "temporary"
    # Bind actual disposable files, including the cached Stage 1 inventories.
    runs_path = study / "results/development_runs.json"
    runs = read(runs_path)
    files: dict[str, str] = {}
    for arm in DONORS:
        path = root / ("sources" if arm in STOCK else "candidates") / arm
        path.mkdir(parents=True)
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
            "vocab.json",
        ):
            (path / name).write_bytes(name.encode())
            files[name] = sha(path / name)
        previous = runs["runs"].get(arm.replace("/", "-"))
        if previous and "files" in previous:
            previous["files"] = files
    runs_path.write_bytes(canonical(runs))
    data = synthetic_freeze(study)
    data["checkpoints"] = dict.fromkeys(DONORS, files)
    data["open"] = synthetic_panel(data, "open")
    manifest = study / "dev_freeze_manifest.json"
    manifest.write_bytes(canonical(data))
    bound = study / "scorer_binding.json"
    bound.write_bytes(canonical(binding(study, manifest)))
    token = "human:12345678-1234-4abc-8abc-123456789abc"
    approvals = {(KEY, sha(manifest), sha(bound)): authorization(token)}
    volume = Volume()
    register = Register()
    claim, authenticated = claim_once(
        study, root, volume, register, approvals, token, "fc-test", "in-test", files
    )
    rows = synthetic_panel(data, "reserved")
    seen = []

    def upstream(
        arm: str, path: Path, selection: Plan, record: dict[str, str]
    ) -> tuple[Record, Record]:
        assert register[EXECUTION] == record == read(root / STATE / "execution.json")
        assert selection.keys() == rows[arm].keys()
        assert path.name == arm.split("/")[-1]
        for task, subtasks in selection.items():
            assert {f"{sub}/{i}" for sub, ids in subtasks.items() for i in ids} == rows[
                arm
            ][task]["items"].keys()
        seen.append(arm)
        return rows[arm], trace_fixture(files)

    def run(registry: dict[tuple[str, str, str], str], call: str = "fc-test") -> Record:
        return confirmation.score_reserved(
            study,
            root,
            volume,
            register,
            registry,
            claim,
            authenticated,
            upstream,
            token=token,
            call=call,
            owner="in-test",
        )

    with pytest.raises(PermissionError, match="Approval"):
        run({})
    with pytest.raises(PermissionError, match="owner"):
        run(approvals, "fc-other")
    assert not seen
    output = run(approvals)
    assert seen == [arm for arm in DONORS if arm not in REUSE]
    with pytest.raises(FileExistsError, match="consumed"):
        run(approvals)
    assert len(seen) == 13
    marker = root / STATE / "execution.json"
    original = marker.read_bytes()
    marker.unlink()
    with pytest.raises(FileExistsError, match="consumed"):
        run(approvals)
    assert len(seen) == 13
    marker.write_bytes(original)
    local = "1.5B/same_size_champion"
    assert not output["guards"][local]["calibration_retention_passed"]
    assert not output["retention"][local]["retention_passed"]
    assert output["heldout"][local].keys() == OPEN_FLOORS.keys() - {
        "aime25",
        "livecodebench",
    }
    assert "ifeval" not in output["heldout"]["1.5B/r1_only"]
    assert "minerva_math" not in output["heldout"]["1.5B/compiled"]
    assert sum(map(len, output["heldout"].values())) == 134
    anchor = confirmation.publish(
        root / STATE, volume, register, approvals, claim, output
    )
    assert register[COMMITMENT] == anchor
    shutil.copytree(root / STATE, study / "results/stage2")
    (study / "heldout_commitment.sha256").write_text(anchor + "\n")
    assert verify(study)
