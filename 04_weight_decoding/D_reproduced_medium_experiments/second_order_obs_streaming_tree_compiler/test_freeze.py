"""Offline protocol tests. No call to a live claim service."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import pytest
import score_frozen as frozen
from stage2_cli import configure


def test_partitions() -> None:
    spec = frozen.read(frozen.ROOT / "splits.json")
    assert spec["claims"] == spec["token_8gram_overlap"] == 0
    assert spec["screen"]["max_sim"] < spec["screen"]["tau_decontam"]
    assert not any(v for k, v in spec["screen"].items() if k.endswith("count"))
    used: set[tuple[str, int]] = set()
    for panel in spec["splits"].values():
        for task, ids in panel["ids"].items():
            assert len(set(ids)) == len(ids) >= 64
            keys = {(task, i) for i in ids}
            assert not used.intersection(keys)
            used.update(keys)
    assert (
        spec["splits"]["open"]["ids"].keys() == spec["splits"]["reserved"]["ids"].keys()
    )


def test_sample_drift() -> None:
    arms = frozen.read(frozen.ROOT / "results/development.json")["arms"]
    frozen.validate(arms, "open")
    with pytest.raises(ValueError):
        frozen.validate(arms, "reserved")
    task = next(iter(arms["stock"]["scores"]))
    arms["stock"]["scores"][task] = float("nan")
    with pytest.raises(ValueError):
        frozen.validate(arms, "open")


def test_authenticated_replay(tmp_path: Path) -> None:
    # Substitute invented numbers and reserved indices in a temporary receipt.
    arms = copy.deepcopy(frozen.read(frozen.ROOT / "results/development.json")["arms"])
    ids = frozen.read(frozen.ROOT / "splits.json")["splits"]["reserved"]["ids"]
    for row in arms.values():
        for task, entry in row["receipts"].items():
            args = entry["process"]["cli_argv"]
            args[args.index("--samples") + 1] = json.dumps({task: ids[task]})
            if row is not arms["stock"]:
                row["scores"][task] = 0.25
    claim = {
        "binding": frozen.sha(frozen.BINDING),
        "call": "fc-example",
        "input": "in-example",
        "key": frozen.KEY,
        "approval": "human:" + str(uuid4()),
    }
    receipt = {"claim": claim, "arms": arms}
    path = tmp_path / "receipt.json"
    path.write_bytes(frozen.canonical(receipt))
    expected = frozen.commit(receipt)
    frozen.replay(path, expected)
    repo = frozen.ROOT.parents[2]
    fixture = tmp_path / frozen.ROOT.relative_to(repo)
    for directory in frozen.packages(repo).values():
        shutil.copytree(
            directory,
            tmp_path / directory.relative_to(repo),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    if not (frozen.ROOT / "upstream").exists():
        from stage2_cli import COMMON

        shutil.copytree(
            COMMON,
            tmp_path / COMMON.relative_to(repo),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    for rel in frozen.verify()["files"]:
        (fixture / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frozen.ROOT / rel, fixture / rel)
    for file in (frozen.MANIFEST, frozen.BINDING):
        (fixture / file.relative_to(frozen.ROOT)).parent.mkdir(
            parents=True, exist_ok=True
        )
        shutil.copyfile(file, fixture / file.relative_to(frozen.ROOT))
    shutil.copyfile(path, fixture / "results/heldout_receipt.json")
    cmd = [sys.executable, "-S", "score_frozen.py"]
    assert (
        subprocess.run(cmd, cwd=fixture, capture_output=True, check=False).returncode
        != 0
    )
    out = subprocess.check_output(
        cmd + ["--claim-commitment", expected], cwd=fixture, text=True
    )
    assert out == "Held-out replay verified.\n"
    claim["key"] = "incorrect"
    path.write_bytes(frozen.canonical(receipt))
    with pytest.raises(ValueError, match="commitment"):
        frozen.replay(path, expected)
    with pytest.raises(ValueError, match="identity"):
        frozen.replay(path, frozen.commit(receipt))


def test_portability() -> None:
    assert not list((frozen.ROOT / "results").glob("heldout*"))
    p = subprocess.run(
        [sys.executable, "-S", "score_frozen.py"],
        cwd=frozen.ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert p.stdout == "Development freeze verified. Stage 2 remains sealed.\n"


def test_runtime_drift() -> None:
    expected = frozen.read(frozen.MANIFEST)["runtime"]
    key = next(k for k in expected if k.endswith("/decoder_bakeoff_contract.py"))
    expected[key] = "0" * 64
    with pytest.raises(ValueError, match="Runtime drift"):
        frozen.verify_runtime(expected)


def test_stock_barrier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configure()
    worker = import_module("worker")
    freeze = import_module("freeze")
    dev = frozen.read(frozen.ROOT / "results/development.json")
    spec = frozen.read(frozen.ROOT / "splits.json")
    stock = dev["arms"]["stock"]
    calls: list[str] = []

    def benchmark(path: Path, *_: object) -> frozen.Row:
        calls.append(path.name)
        return dict(stock)

    (tmp_path / "edited").mkdir()
    monkeypatch.setattr(worker, "benchmark", benchmark)
    monkeypatch.setattr(worker, "dialogue", lambda *_: [])
    monkeypatch.setattr(
        freeze,
        "read",
        lambda path: dev if path.name == "development.json" else frozen.read(path),
    )
    monkeypatch.setattr(freeze, "verify_transfer", lambda *_: None)
    cases = [(stock["scores"], k) for k in stock["scores"]]
    if "gsm8k" in stock["scores"]:
        cases.append((stock["receipts"]["gsm8k"], "nonempty"))
    for target, key in cases:
        original = target[key]
        target[key] = 0
        with pytest.raises(ValueError, match="Stock"):
            freeze.freeze({"claims": 0, "locks": 0, "outputs": 0})
        for phase in ("open", "reserved"):
            with pytest.raises(ValueError, match="Stock"):
                frozen.validate(dev["arms"], phase)
            calls.clear()
            with pytest.raises(ValueError, match="Stock"):
                worker.evaluate(tmp_path, spec, phase, tmp_path)
            assert calls == ["stock"]
        target[key] = original
