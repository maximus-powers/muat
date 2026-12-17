"""Offline checks for the paired measurement and optional pinned upstream parity."""

import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
from weight_editing.aha import loop_onset
from writing import prompts

HERE = Path(__file__).parent


def test_observations() -> None:
    observed = HERE / "observations"
    with (observed / "paired.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(r["index"]) for r in rows] == list(prompts())
    expected = json.loads((observed / "run.json").read_text())["evaluation"]
    for name in ["base", "edited"]:
        assert sum(int(r[name + "_loop"]) for r in rows) == expected[name + "_loops"]
        assert sum(int(r[name + "_stopped"]) for r in rows) == expected[name + "_stops"]
        for r in rows:
            assert int(r[name + "_exact"]) <= int(r[name + "_loop"])
            if not int(r[name + "_stopped"]):
                assert int(r[name + "_length"]) == expected["max_new_tokens"]
    assert (
        sum(r["base_loop"] < r["edited_loop"] for r in rows) == expected["gained_flags"]
    )
    assert (
        sum(r["base_loop"] > r["edited_loop"] for r in rows) == expected["lost_flags"]
    )


def test_measurement_separates_capped_answers_and_repetition() -> None:
    pytest.importorskip("safetensors")
    from score import metrics

    assert metrics([1] * 600 + [0], 0)["stopped"] == 1
    assert metrics([1] * 600 + [0], 0)["loop"] == 0
    assert metrics([1] * 600, 0)["exact"] == 1
    assert metrics(list(range(1, 601)), 0) == {
        "stopped": 0,
        "loop": 0,
        "exact": 0,
        "length": 600,
    }


def test_upstream_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    root = os.environ.get("AHA_CHECKOUT")
    if not root:
        pytest.skip("Set AHA_CHECKOUT for the pinned source comparison")
    from prepare import verify

    verify(Path(root))
    monkeypatch.syspath_prepend(str(Path(root) / "src"))
    from aha.loops import dup_mask, onset

    rng = random.Random(0)
    for period in (1, 8, 16, 64, 150):
        for suffix in (0, 90, 256, 512):
            ids = list(range(80)) + list(range(period)) * 600
            ids = ids[:680] + [rng.randrange(100000) for _ in range(suffix)]
            assert loop_onset(ids) == onset(dup_mask(np.array(ids, dtype=np.int64)))


def test_rewind_ablation_shares_only_verified_practice_answers(tmp_path: Path) -> None:
    from run import practice_hashes, reuse_practice

    original, other = tmp_path / "base", tmp_path / "earlier"
    original.mkdir()
    other.mkdir()
    for name in ("math_train", "gsm8k_train"):
        (original / f"{name}_samples.jsonl.gz").write_bytes(b"traces")
    config = {"margin": 8, "files": {"model": "a"}}
    (original / "manifest.json").write_text(
        json.dumps({**config, "practice_sha256": practice_hashes(original)})
    )
    reuse_practice(original, other, {**config, "margin": 15})
    assert practice_hashes(original) == practice_hashes(other)
    with pytest.raises(ValueError, match="models"):
        reuse_practice(original, other, {"margin": 15, "files": {"model": "b"}})
    (original / "math_train_samples.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        reuse_practice(original, other, config)
