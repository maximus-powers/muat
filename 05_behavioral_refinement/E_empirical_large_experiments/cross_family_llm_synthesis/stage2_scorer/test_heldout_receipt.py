"""Audit the single-use receipt and reproduce the three paired decisions."""

from pathlib import Path

import pytest
import torch

import seal
from stage2_scorer.evaluate_heldout import bootstrap

MANIFEST = "c48a5580b3900a2cd2cae98cc5464b676a8cba8e3ac663c7095ecc1ae08b7002"
BINDING = "e0588db691b81ee00857de0ceff4131acefd8bc848a31489af64c9ee194a5327"
SCORER = "8af493b7c71a24e97932b6c88941df724fc5e1642fba93aede107174a61bfecb"


def test_frozen_sources_and_start_receipt() -> None:
    start = seal.read_json(seal.RESULTS / "unseal_start_receipt.json")
    assert start["manifest_sha256"] == seal.sha(seal.MANIFEST) == MANIFEST
    assert start["binding_sha256"] == seal.sha(seal.BINDING) == BINDING
    assert (
        start["scorer_sha256"]
        == seal.sha(seal.SCORER / "evaluate_heldout.py")
        == SCORER
    )
    frozen = seal.read_json(seal.MANIFEST)
    binding = seal.read_json(seal.BINDING)
    assert binding["manifest"] == MANIFEST
    assert binding["contrasts"] == frozen["contrasts"]
    for folder, files, count in (
        (seal.ROOT, frozen["sources"], 16),
        (seal.SCORER, binding["scorer"], 4),
    ):
        assert len(files) == count
        for name, pin in files.items():
            assert seal.sha(folder / name) == pin, name
    held = seal.read_json(seal.RESULTS / "heldout_summary.json")
    assert held["binding"] == BINDING
    assert held["splits"]["identity"] == frozen["splits"]["identity"]


def test_development_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Recreate only the development view. Keep the real claim and cache intact.
    frozen = seal.read_json(seal.MANIFEST)
    hub = tmp_path / "hub"
    hub.mkdir()
    for name in {Path(path).parts[0] for path in frozen["weights"]}:
        (hub / name).symlink_to(seal.HUB / name, target_is_directory=True)
    monkeypatch.setattr(seal, "HUB", hub)
    monkeypatch.setattr(seal, "LOCK", tmp_path / "claim")
    assert seal.verify() == frozen


@pytest.mark.parametrize("track", ["A", "B", "C"])
def test_paired_decision(track: str) -> None:
    held = seal.read_json(seal.RESULTS / "heldout_summary.json")
    row = held["contrasts"][track]
    left, right, diff = (
        torch.tensor(row[key + "_per_item"], dtype=torch.double)
        for key in ("left", "right", "diff")
    )
    assert left.shape == right.shape == diff.shape == (192,)
    assert torch.equal(left - right, diff)
    stats = bootstrap(diff)
    for name, value in stats.items():
        assert row[name] == value
    ratio = None
    if track == "B":
        receiver = held["receivers"]["small_combined_spectral_cyclic_backfitting"]["8"]
        ratio = receiver["ppl_ratio"]
        assert receiver["collateral_pass"] is (ratio <= 1.01)
    if track == "C":
        scale = held["scale_kl"]["large"]
        assert left.mean().item() == scale["large_temperature"]
        assert right.mean().item() == scale["large"]
        assert scale["large_temperature"] - scale["large"] == pytest.approx(
            row["mean"], abs=1e-12
        )
    assert row["collateral_ppl_ratio"] == ratio
    assert row["passes"] is (
        stats["family_adjusted"][0] > 0 and (ratio is None or ratio <= 1.01)
    )


def test_observed_endpoints_are_distinct_from_forecasts() -> None:
    observed = seal.read_json(seal.RESULTS / "heldout_summary.json")["observed"]
    for name in ("billion", "large"):
        actual = observed["observed_" + name]
        assert actual["byte_nll"] is not None
        assert observed[name]["byte_nll"] is None
        assert actual != observed[name]
