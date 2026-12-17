"""Open scenes and artificial score grids only. No live Modal calls."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal
import numpy as np
import pytest
from behavioral_fingerprinting.multimodal_rosetta_atlas import (
    exact_integer_paired_family_lower_bound,
)
from replay import METHODS, PAIRS, paired, witness_gap
from scenes import pairs, render
from score_frozen import (
    CONFIG,
    DEV,
    FILES,
    KEY,
    RESULTS,
    ROOT,
    STAGE,
    artifacts,
    authorize,
    input_id,
    replay,
)

REF = "human:00000000-0000-4000-8000-000000000001"


def test_open_prefix() -> None:
    with pytest.raises(ValueError, match="committed claim"):
        pairs(193, 1747)
    bank = pairs(192, 1747)
    assert bank[:128] == pairs(128, 1747)
    assert all(sum(a != b for a, b in zip(x, y)) == 1 for x, y in bank)
    views = [render(c) for pair in bank for c in pair]
    assert len({v.text for v in views}) == 384
    assert len({len(v.text) for v in views}) == 1
    for attr in ("image", "audio"):
        assert len({getattr(v, attr).tobytes() for v in views}) == 384
    for v in views:
        assert np.all(v.image.mean((0, 1)) == 128)
        assert float(np.mean(v.audio**2)) == pytest.approx(0.01, abs=1e-7)


def test_identifiers() -> None:
    for valid in ("in-abc1", "in-7AZ:17221-0"):
        input_id(valid)
    for bad in ("in-", "in-a:", "in-x:1", "in-x:1-2x", "in-_:2-0", "in-a\n"):
        with pytest.raises(ValueError):
            input_id(bad)
    for bad in (
        "",
        "human:fake",
        REF + "0",
        "human:00000000-0000-0000-0000-000000000000",
    ):
        with pytest.raises(ValueError):
            authorize(bad)


def test_witness_and_replay_bootstrap() -> None:
    assert witness_gap([[9, 7], [6, 9]], [0, 1]) == 5
    assert witness_gap([[9, 7], [6, 9]], [1, 0]) < 0
    assert paired([2, -1, 3, 0]) == exact_integer_paired_family_lower_bound(
        [2, -1, 3, 0]
    )


def synthetic() -> dict[str, Any]:
    grid = [[int(i == j) for i in range(96)] for j in range(96)]
    models = json.loads((ROOT / CONFIG).read_bytes())["roster"]
    n = 2 * (96 + len(json.loads((RESULTS / "panel.json").read_bytes())["union"]))
    receipts = {
        row["view"]: {
            "width": 64,
            "observations": n,
            "repo": row["repo"],
            "mse_drift": 0.0,
        }
        for row in models
        if row["split"] == "heldout"
    }
    ranks = {
        view: {"width": 64, "rank": 64.0, "spectrum": [0.125] * 64, "drift": 0.0}
        for view in receipts
    }
    methods = {
        m: {"grid": grid, "assignment": list(range(96)), "gap": 2} for m in METHODS
    }
    comparisons = {
        p: {
            "methods": methods,
            "native": {"linear": 1.0, "rbf": 1.0, "mutual_knn": 1.0},
        }
        for p in PAIRS
    }
    return {
        "comparisons": comparisons,
        "receipts": receipts,
        "ranks": ranks,
        "families": list(range(8)) * 12,
        "planted": {
            "widths": [4, 8, 16, 32, 64],
            "ranks": [3, 7, 15, 31, 63],
            "twin_drift": 0.0,
            "broken_drift": 1.0,
        },
    }


def test_git_free_replay(tmp_path: Path) -> None:
    dest = tmp_path / "domain" / "experiments" / "atlas"
    for name in (
        *DEV,
        "SHA256SUMS",
        *(
            "stage2_scorer/" + f
            for f in (*STAGE, "SHA256SUMS_STAGE2", "scorer_binding.json")
        ),
    ):
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest / name)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py", *args],
            cwd=dest,
            check=False,
            text=True,
            capture_output=True,
        )

    first = run()
    print(first.stdout.strip())
    assert (
        first.stdout.strip() == "Development freeze verified. Stage 2 remains sealed."
    ), first.stderr
    files = artifacts(synthetic(), REF, "in-Synthetic:1-0")
    for name, content in files.items():
        (dest / "results" / name).write_bytes(content)
    second = run("--human-authorization", REF)
    print(second.stdout.strip())
    assert second.stdout.strip() == "Held-out replay verified.", second.stderr
    assert run().returncode != 0
    with pytest.raises(ValueError):
        replay({FILES[0]: b"{}"}, REF)
    files[FILES[1]] = b"{}"
    with pytest.raises(ValueError):
        replay(files, REF)
    (dest / "stage2_scorer" / "evaluate_heldout.py").write_text("changed")
    assert run("--human-authorization", REF).returncode != 0


def test_reservation_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stage2_scorer import evaluate_heldout as gate

    events: list[str] = []
    lock = tmp_path / "lock"

    class Store:
        record: dict[str, Any] | None = None

        def put(self, key: str, value: dict[str, Any], skip_if_exists: bool) -> bool:
            assert key == KEY and skip_if_exists
            if self.record is not None:
                return False
            self.record = value
            events.append("claim")
            return True

        def get(self, key: str) -> Any:
            return self.record

        def commit(self) -> None:
            assert lock.exists()
            events.append("commit")

        def reload(self) -> None:
            events.append("reload")

    store = Store()
    monkeypatch.setattr(gate, "LOCK", lock)
    monkeypatch.setattr(gate, "VOL", store)
    monkeypatch.setattr(gate, "inspect_mount", lambda expected: None)
    monkeypatch.setattr(modal.Dict, "from_name", lambda *args, **kwargs: store)
    with pytest.raises(ValueError):
        gate.reserve("test", "invalid", "in-a")
    assert not events
    gate.reserve("test", REF, "in-a")
    assert events == ["claim", "commit", "reload"]
    with pytest.raises(ValueError):
        gate.reserve("test", REF, "in-b")
    assert events == ["claim", "commit", "reload"]
    lock.unlink()
    store.record = None

    def fail() -> None:
        raise OSError("simulated volume failure")

    monkeypatch.setattr(store, "commit", fail)
    with pytest.raises(OSError):
        gate.reserve("test", REF, "in-c")
    assert lock.exists() and store.record is not None


def test_caption_pitch_matches_first_pulse() -> None:
    for rising in (0, 1):
        for band in range(8):
            view = render((0, 0, rising, 0, 0, band, 0))
            hz = int(view.text.split(" from ")[1].split()[0])
            # The symmetric pulse window centers the linear chirp at 43.75 ms.
            peak = int(np.argmax(abs(np.fft.rfft(view.audio[:1400], n=16000))))
            assert abs(peak - (hz + (2 * rising - 1) * 21)) <= 1
