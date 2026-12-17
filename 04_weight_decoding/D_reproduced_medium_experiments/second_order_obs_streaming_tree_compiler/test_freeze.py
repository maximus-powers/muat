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
    for phase, panel in spec["splits"].items():
        for task, ids in panel["ids"].items():
            n = frozen.SIZES.get(phase, {"dialogue": 256 if phase == "fit" else 64})[
                task
            ]
            assert len(set(ids)) == len(ids) == n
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


def test_authenticated_replay(tmp_path: Path, sealed_study: Path) -> None:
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
    fixture = sealed_study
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
    saved = fixture / "results/heldout_commitment.sha256"
    saved.write_text(expected + "\n")
    assert subprocess.check_output(cmd, cwd=fixture, text=True) == out
    assert (
        subprocess.check_output(
            cmd + ["--claim-commitment", expected], cwd=fixture, text=True
        )
        == out
    )
    for bad in ("0" * 64, "invalid", ""):
        saved.write_text(bad + "\n")
        for arguments in ([], ["--claim-commitment", expected]):
            assert (
                subprocess.run(
                    cmd + arguments, cwd=fixture, capture_output=True, check=False
                ).returncode
                != 0
            )
    claim["key"] = "incorrect"
    path.write_bytes(frozen.canonical(receipt))
    with pytest.raises(ValueError, match="commitment"):
        frozen.replay(path, expected)
    with pytest.raises(ValueError, match="identity"):
        frozen.replay(path, frozen.commit(receipt))


def test_portability(sealed_study: Path) -> None:
    assert not list((sealed_study / "results").glob("heldout*"))
    p = subprocess.run(
        [sys.executable, "-S", "score_frozen.py"],
        cwd=sealed_study,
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


def test_stock_barrier(
    tmp_path: Path, sealed_study: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure()
    worker = import_module("worker")
    freeze = import_module("freeze_study")
    monkeypatch.setattr(freeze, "ROOT", sealed_study)
    monkeypatch.setattr(
        freeze, "MANIFEST", sealed_study / "results/dev_freeze_manifest.json"
    )
    monkeypatch.setattr(
        freeze, "BINDING", sealed_study / "stage2_scorer/scorer_binding.json"
    )
    tmp_path = tmp_path / "models"
    tmp_path.mkdir()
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
    cases = [(stock["scores"], k) for k in stock["scores"]]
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


@pytest.mark.parametrize(
    "old_phase,new_phase",
    [
        ("open", "open"),
        ("open", "reserved"),
        ("reserved", "open"),
        ("reserved", "reserved"),
    ],
)
def test_prior_item_rejected(old_phase: str, new_phase: str) -> None:
    spec = frozen.read(frozen.ROOT / "splits.json")
    frozen.check_panels(spec)
    ids = spec["splits"][new_phase]["ids"]["arc_easy"]
    ids[0] = frozen.read(frozen.PRIOR)["splits"][old_phase]["ids"]["arc_easy"][0]
    ids.sort()
    with pytest.raises(ValueError, match="overlap"):
        frozen.check_panels(spec)


def test_new_panels_disjoint() -> None:
    spec = frozen.read(frozen.ROOT / "splits.json")
    panels = spec["splits"]
    panels["open"]["ids"]["dialogue"] = panels["reserved"]["ids"]["dialogue"]
    with pytest.raises(ValueError, match="overlap"):
        frozen.check_panels(spec)


def test_sampling_margin() -> None:
    import math

    for mean in [0.01, 0.30, 1 / 3, 0.375, 0.41, 0.50]:
        floor = frozen.arc_floor({"arc_easy": mean, "arc_challenge": mean})
        assert floor == max(0.0, mean - 3.5 * math.sqrt(mean * (1 - mean) / 38))
    frozen.check_stock(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        {"scores": {"arc_challenge": 0.32, "arc_easy": 0.36}},
    )


@pytest.mark.parametrize("p", [0.0, 0.01, float("nan")])
def test_stock_collapse(p: float) -> None:
    with pytest.raises(ValueError, match="Stock"):
        frozen.check_stock(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            {"scores": {"arc_challenge": p, "arc_easy": p}},
        )


def test_code_collapse(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = frozen.read(frozen.ROOT / "results/development.json")
    data = frozen.read(frozen.ROOT / "results/transfer.json")
    statuses = data["humaneval"]["stock"]["grade"]["statuses"]
    for task in statuses:
        statuses[task] = [["fail", "fail"]]
    monkeypatch.setattr(frozen, "read", lambda _: data)
    with pytest.raises(ValueError, match="Code stock collapse"):
        frozen.check_code(dev)
