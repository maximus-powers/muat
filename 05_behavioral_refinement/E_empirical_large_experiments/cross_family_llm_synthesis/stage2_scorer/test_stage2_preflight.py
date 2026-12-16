"""Exercise the scoring and single-use paths on invented four-choice data."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import Tensor

from algebra import Scores
from benchmark import DOMAINS, Item, Query, digest
from reporting import Record
from seal import sha
from stage2_scorer import evaluate_heldout as scorer

SMALL = "small_combined_spectral_cyclic_backfitting"
HIGH = ("high_first", "high_second")


def emissions(*weights: float) -> Tensor:
    logits = torch.tensor(weights, dtype=torch.double).log()
    return logits.repeat(2, 192, 1)


def synthetic(ratio: float = 1.01) -> Record:
    choices = ("one", "two", "three", "four")
    items = [
        Item(Query(domain, f"example {domain} {i}", choices), 0, lambda x: x == "one")
        for domain in DOMAINS
        for i in range(48)
    ]
    splits = {
        "identity": {"heldout": [digest(f"id {i}") for i in range(192)]},
        "prompt_sha256": {"heldout": [digest(item.query.prompt) for item in items]},
        "anchors": [digest(f"anchor {i}") for i in range(64)],
    }
    cfg = {
        "settings": {
            "best": "coder",
            "routes": {
                d: {"selected": "math" if d == "symbolic_math" else "coder"}
                for d in DOMAINS
            },
            "weights": [[0.25] * 4] * 4,
            "beta": dict.fromkeys(
                ("code", "combined", "math_only", "combined_same_scale_base"), 0.5
            ),
            "steps": {
                "large": {"step": 1.0, "raw": 2.0},
                "billion": {"step": 0.5, "raw": 1.5},
            },
            "tau": 2.0,
        },
        "receivers": {
            "small": {SMALL: "combined"},
            "high": dict.fromkeys(HIGH, "large"),
        },
    }
    correct = emissions(0.6, 0.2, 0.1, 0.1)
    wrong = emissions(0.1, 0.6, 0.2, 0.1)
    coder = wrong.clone()
    coder[:, ::3] = correct[:, ::3]
    # A uniform high and inverse 1:2:2:2 middle odds give 2:1:1:1 at step one.
    raw: Scores = {
        "coder": coder,
        "math": correct,
        "broad": correct,
        "tiny": wrong,
        "small": coder,
        "compact": wrong,
        "base": correct,
        "middle": emissions(0.1, 0.2, 0.2, 0.2),
        "high": emissions(0.25, 0.25, 0.25, 0.25),
        "large": emissions(0.7, 0.1, 0.1, 0.1),
        "billion": emissions(0.2, 0.5, 0.2, 0.1),
    }
    receivers = {
        key: {
            "1": (wrong, 1.0),
            "2": (coder, 1.0),
            "4": (correct, 1.0),
            "8": (pred, ratio),
        }
        for key, pred in ((SMALL, correct), (HIGH[0], correct), (HIGH[1], wrong))
    }
    result = scorer.score_from_emissions(items, splits, cfg, raw, receivers)
    assert result["splits"] == splits
    return result


def test_endpoint_forecast_separation() -> None:
    result = synthetic()
    rows = result["observed"]
    report = scorer.markdown(result)
    for name, probability, accuracy in (("large", 0.7, 1.0), ("billion", 0.2, 0.0)):
        native = rows["observed_" + name]
        assert native["accuracy"] == accuracy
        assert native["domain"] == dict.fromkeys(DOMAINS, accuracy)
        assert native["byte_nll"] == pytest.approx(-math.log(probability))
        assert native["choice_nll"] == pytest.approx(-math.log(probability))
        assert rows[name]["byte_nll"] is None
        assert rows[name]["accuracy"] == 1.0
        scale = result["scale_kl"][name]
        assert list(scale) == [
            name,
            name + "_raw",
            name + "_negative",
            name + "_temperature",
            name + "_unchanged",
            "high",
            *HIGH,
        ]
        assert scale[name] > 0
        assert scale[HIGH[0]] != scale[HIGH[1]]
        assert f"## Scale KL from observed_{name}" in report
    assert rows["large"]["choice_nll"] == pytest.approx(-math.log(0.4))
    scale = result["scale_kl"]["large"]
    directional, temperature = scale["large"], scale["large_temperature"]
    difference = result["contrasts"]["C"]["mean"]
    assert directional == pytest.approx(0.1837868974, abs=1e-10)
    assert temperature == pytest.approx(0.4458463725, abs=1e-10)
    assert difference == pytest.approx(0.2620594751, abs=1e-10)
    assert difference == pytest.approx(temperature - directional, abs=1e-12)
    for key in rows:
        assert f"| {key} |" in report
    for key, prefixes in result["receivers"].items():
        for prefix in prefixes:
            assert f"| {key} | {prefix} |" in report
    for track in "ABC":
        assert f"| {track} |" in report
    print(
        f"Directional KL {directional:.10f}, temperature KL {temperature:.10f}, C {difference:+.10f}"
    )


def test_paired_replay_and_gate() -> None:
    contrasts = json.loads(json.dumps(synthetic()))["contrasts"]
    assert (
        contrasts["A"]["diff_per_item"]
        == [0.0] * 96 + [0.0, 1.0, 1.0] * 16 + [0.0] * 48
    )
    assert contrasts["B"]["diff_per_item"] == [0.0, 1.0, 1.0] * 64
    for track in "ABC":
        row = contrasts[track]
        diff = row["diff_per_item"]
        assert len(diff) == 192
        assert diff == [
            x - y
            for x, y in zip(row["left_per_item"], row["right_per_item"], strict=True)
        ]
        for key, value in scorer.bootstrap(
            torch.tensor(diff, dtype=torch.double)
        ).items():
            assert row[key] == value
        assert row["collateral_ppl_ratio"] == (1.01 if track == "B" else None)
        assert row["passes"]
    failed = synthetic(1.0101)["contrasts"]["B"]
    assert failed["family_adjusted"][0] > 0
    assert not failed["passes"]


def test_claim_is_permanent(tmp_path: Path) -> None:
    path = tmp_path / "claim.lock"
    with scorer.claim(path, "original"):
        assert path.read_text() == "original\n"
        with pytest.raises(FileExistsError), scorer.claim(path, "second"):
            pytest.fail("Duplicate claim")
    with pytest.raises(FileExistsError), scorer.claim(path, "retry"):
        pytest.fail("Reused claim")
    assert path.read_text() == "original\n"


@pytest.fixture
def isolated_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    binding = tmp_path / "binding.json"
    manifest = tmp_path / "manifest.json"
    binding.write_text("synthetic binding")
    manifest.write_text("synthetic manifest")
    monkeypatch.setattr(scorer, "BINDING", binding)
    monkeypatch.setattr(scorer, "MANIFEST", manifest)
    monkeypatch.setattr(scorer, "LOCK", tmp_path / "claim.lock")
    monkeypatch.setattr(scorer, "STATE", tmp_path / "state")
    monkeypatch.setattr(scorer, "RESULTS", tmp_path / "results")
    (tmp_path / "state").mkdir()
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorer", "--binding-sha256", sha(binding), "--authorize-single-use"],
    )
    monkeypatch.setattr(scorer, "verify", dict)
    monkeypatch.setattr(
        scorer, "evaluate", lambda cfg: pytest.fail("Unexpected evaluation")
    )
    return tmp_path


@pytest.mark.parametrize(
    "existing",
    [
        "claim.lock",
        "state/single_use_results.json",
        "results/unseal_start_receipt.json",
        "results/heldout_summary.json",
        "results/heldout.md",
    ],
)
def test_preexisting_output_blocks_claim(isolated_run: Path, existing: str) -> None:
    path = isolated_run / existing
    path.write_text("previous")
    with pytest.raises(FileExistsError):
        scorer.main()
    assert path.read_text() == "previous"
    assert (isolated_run / "claim.lock").exists() == (
        path == (isolated_run / "claim.lock")
    )


def test_receipt_precedes_scoring(
    isolated_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binding = sha(isolated_run / "binding.json")

    def evaluate(cfg: Record) -> Record:
        assert (isolated_run / "claim.lock").read_text() == binding + "\n"
        receipt = json.loads(
            (isolated_run / "results" / "unseal_start_receipt.json").read_text()
        )
        assert receipt["binding_sha256"] == binding
        assert receipt["manifest_sha256"] == sha(isolated_run / "manifest.json")
        assert receipt["scorer_sha256"] == sha(Path(scorer.__file__))
        assert receipt["started_utc"].endswith("+00:00")
        assert not (isolated_run / "results" / "heldout_summary.json").exists()
        return synthetic()

    monkeypatch.setattr(scorer, "evaluate", evaluate)
    scorer.main()
    saved = (isolated_run / "state" / "single_use_results.json").read_bytes()
    assert saved == (isolated_run / "results" / "heldout_summary.json").read_bytes()
    result = json.loads(saved)
    assert result["binding"] == binding
    assert (isolated_run / "results" / "heldout.md").read_text() == scorer.markdown(
        result
    )
    with pytest.raises(FileExistsError):
        scorer.main()
