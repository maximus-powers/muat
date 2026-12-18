"""Exercise the real offline CLI against a fabricated, fully paired export."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from custody import TEST_TOKEN, coordinate, fixture
from score_frozen import (
    ROOT,
    STOCK,
    SUITES,
    canonical,
    read,
    sha,
    stock_floor,
    stock_minimum,
    verify_held_retention,
)
from tests.test_study import MemoryVolume

Record = dict[str, Any]


def test_no_custody_on_input_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    volume = MemoryVolume()
    cache, spool = tmp_path / "cache", tmp_path / "spool"
    cache.mkdir()
    spool.mkdir()
    shutil.copy(ROOT / "score_frozen.py", tmp_path)
    fixture(tmp_path)

    def failure(study: Path, mount: Path, dev: Record) -> None:
        assert mount == cache and dev["workers"] == ["fixture/a", "fixture/b"]
        raise ConnectionError("input connection lost")

    def refuse(worker: str) -> None:
        pytest.fail("Unexpected dispatch")

    monkeypatch.setattr("custody.verify_inputs", failure)
    with pytest.raises(ConnectionError, match="input connection lost"):
        coordinate(
            tmp_path,
            cache,
            spool,
            volume,
            volume,
            tmp_path,
            TEST_TOKEN,
            "test",
            refuse,
            refuse,
        )
    assert list(cache.iterdir()) == list(spool.iterdir()) == []


def test_stock_diagnostics() -> None:
    dev = read(ROOT / "dev_freeze_manifest.json")
    assert dev["stock_minimum"] == dict.fromkeys(SUITES, 11)
    for n in (24, 64):
        for k in range(n + 1):
            assert stock_floor(k, n)["passed"] is (k >= stock_minimum(n))
    assert not dev["results"]["1.5B"]["floors"]["ifeval"]["passed"]


def retention() -> Record:
    return {
        "scores": [1] * 64,
        "tokens": [[9, 151645]] * 64,
        "count": 64,
        "eos_count": 64,
        "eos_rate": 1.0,
        "repetition_rate": 0.0,
        "forced_post_eos_repetition": None,
        "logprobs": [-1.0] * 64,
        "n": 64,
        "ppl": math.e,
    }


def test_finite_retention() -> None:
    for value in (math.inf, -math.inf, math.nan, None, True):
        for field in (
            "ppl",
            "eos_rate",
            "repetition_rate",
            "count",
            "eos_count",
            "n",
            "logprobs",
        ):
            row = retention()
            row[field] = value if field != "logprobs" else [value] * 64
            with pytest.raises(ValueError):
                verify_held_retention(row, {"prose_tokens": 64})


def run(root: Path, report: Record) -> subprocess.CompletedProcess[str]:
    body = canonical(report)
    (root / "heldout.json").write_bytes(body)
    (root / "heldout.sha256").write_text(sha(body))
    return subprocess.run(
        [sys.executable, "-S", "score_frozen.py"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def example(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Record]:
    root = tmp_path_factory.mktemp("offline")
    dev = read(ROOT / "dev_freeze_manifest.json")
    binding = read(ROOT / "scorer_binding.json")
    for name in {**dev["files"], **binding["files"]}:
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, root / name)
    assert not (root / ".git").exists()
    screen = read(root / "screen.json")
    # Use mock identities only. No access to private banks, models or outputs.
    panels: Record = {"retention": {"prose_tokens": 64}}
    templates: Record = {"retention": retention()}
    for suite in SUITES:
        ids = [i for i in range(1, 160) if i not in screen["open_indices"][suite]][:64]
        panels[suite] = {"indices_sha256": sha(canonical(ids))}
        payload: Record = {"indices": ids, "scores": [0] * 64}
        if suite in ("humaneval", "mbpp"):
            keys = [f"{suite}/{i}" for i in ids]
            panels[suite]["keys_sha256"] = sha(canonical(keys))
            payload["samples"] = [{"task_id": k} for k in keys]
            payload["outcomes"] = {
                k: [{"task_id": k, "base_status": "fail", "plus_status": "timeout"}]
                for k in keys
            }
        templates[suite] = payload
    dev["panels"] = screen["panels"] = panels
    (root / "screen.json").write_bytes(canonical(screen))
    dev["files"]["screen.json"] = sha(canonical(screen))
    (root / "dev_freeze_manifest.json").write_bytes(canonical(dev))
    binding["manifest_sha256"] = sha(canonical(dev))
    (root / "scorer_binding.json").write_bytes(canonical(binding))
    results = []
    for worker in dev["workers"]:
        arm, suite = worker.split("/")
        row = dict(worker=worker, execution="example", **templates[suite])
        if arm in STOCK and suite != "retention":
            row["floor"] = stock_floor(0, 64)
        results.append(
            {"worker": worker, "payload": row, "sha256": sha(canonical(row))}
        )
    report = {
        "scope": dev["scope"],
        "manifest": sha(canonical(dev)),
        "scorer": sha(canonical(binding)),
        "execution": "example",
        "results": results,
    }
    proc = run(root, report)
    assert (
        proc.returncode == 0 and proc.stdout.strip() == "Held-out replay verified."
    ), proc.stderr
    return root, report


@pytest.mark.parametrize(
    "fault",
    [
        "base_status",
        "plus_status",
        "fictional",
        "extra",
        "missing",
        "out_of_range",
        "reordered",
        "wrong_in_range",
        "count",
        "eos_count",
        "eos_rate",
        "repetition_rate",
        "ppl",
        "logprobs",
        "n",
        "inconsistent",
    ],
)
def test_rehashed_tamper(example: tuple[Path, Record], fault: str) -> None:
    root, original = example
    report = dict(original, results=list(original["results"]))
    code = fault in ("base_status", "plus_status", "fictional")
    index = fault in ("extra", "missing", "out_of_range", "reordered", "wrong_in_range")
    suite = "mbpp" if code else "gsm8k" if index else "retention"
    pos = next(
        i for i, r in enumerate(report["results"]) if r["worker"] == "1.5B/" + suite
    )
    row = report["results"][pos] = deepcopy(report["results"][pos])
    payload = row["payload"]
    if code:
        sample = payload["samples"][0]
        key = sample["task_id"]
        if fault == "fictional":
            other = "Mbpp/999999"
            sample["task_id"] = other
            payload["outcomes"][other] = payload["outcomes"].pop(key)
            payload["outcomes"][other][0]["task_id"] = other
        else:
            payload["outcomes"][key][0][fault] = "invalid-status"
    elif index:
        ids = payload["indices"]
        if fault == "extra":
            ids.append(900)
        elif fault == "missing":
            ids.pop()
        elif fault == "reordered":
            ids.reverse()
        else:
            ids[0] = 999999 if fault == "out_of_range" else 900
    elif fault == "inconsistent":
        payload["ppl"] = 4.0
    else:
        del payload[fault]
    row["sha256"] = sha(canonical(payload))
    proc = run(root, report)
    assert proc.returncode == 1 and "ValueError:" in proc.stderr
    print(fault, proc.returncode, proc.stderr.splitlines()[-1])


@pytest.mark.parametrize(("length", "expected"), [(1, 1), (511, 1), (512, 0)])
def test_rehashed_rollout_without_eos(
    example: tuple[Path, Record], length: int, expected: int
) -> None:
    root, original = example
    results = list(original["results"])
    pos = next(i for i, row in enumerate(results) if row["worker"] == "1.5B/retention")
    row = results[pos]
    payload = deepcopy(row["payload"])
    # Distinct tokens keep repetition at zero even for a truncated rollout.
    payload["tokens"][0] = list(range(length))
    payload["scores"][0] = 0
    payload.update(eos_count=63, eos_rate=63 / 64)
    results[pos] = dict(row, payload=payload, sha256=sha(canonical(payload)))
    proc = run(root, dict(original, results=results))
    assert proc.returncode == expected, proc.stderr
    if expected:
        assert "ValueError: Invalid retention rollouts" in proc.stderr


def test_rehashed_rollouts_ending_in_eos(example: tuple[Path, Record]) -> None:
    root, original = example
    results = list(original["results"])
    # Cover every allowed length in eight 64-rollout panels in one replay.
    panels = [
        i for i, row in enumerate(results) if row["worker"].endswith("/retention")
    ]
    for start, pos in zip(range(0, 512, 64), panels[:8], strict=True):
        row = results[pos]
        tokens = [[*range(n), 151645] for n in range(start, start + 64)]
        payload = dict(row["payload"], tokens=tokens)
        results[pos] = dict(row, payload=payload, sha256=sha(canonical(payload)))
    proc = run(root, dict(original, results=results))
    assert proc.returncode == 0, proc.stderr
