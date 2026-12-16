"""Scientific checks that never instantiate held-out teachers or use test queries."""

import json
from dataclasses import replace
from pathlib import Path

import behavioral_refinement as br
import pytest
import torch
from behavioral_refinement import (
    DualStateWeightRefiner,
    OneShotParallelStreamDecoder,
    build_hashed_split_spec,
    normalize_stream_state,
)

from tooling.prescale_readiness.replay import PACKAGE_RELEASES

from .. import protocol
from ..dataset import (
    CONFIG,
    Development,
    bank,
    identities,
    panels,
    receiver,
    tensor_digest,
)
from ..experiments import (
    ARMS,
    CELLS,
    counts,
    draws,
    model_for,
    predictions,
    refiner,
    summarize,
)
from ..exploratory import search_report, select_depth
from ..witness import (
    analytic,
    check_symmetry,
    first,
    fit_witness,
    witness_report,
    witness_stream,
)


@pytest.fixture(scope="module")
def data() -> Development:
    torch.set_num_threads(1)
    dev, hidden = panels()
    assert hidden is None
    return dev


def test_separation(data: Development) -> None:
    assert data.spec.hashes is not None
    assert list(map(len, data.spec.hashes)) == [128, 4096, 1024, 2048]
    assert data.hashes["P"] == tensor_digest(data.probes)
    assert data.hashes == panels()[0].hashes
    assert len(set(data.hashes.values())) == 5
    keys = identities()
    assert list(map(len, keys.values())) == [128, 32, 32, 16, 16]
    with pytest.raises(ValueError, match="Duplicate"):
        build_hashed_split_spec(
            [0],
            [1],
            [2],
            [3],
            data.probes[:1],
            data.fit[:1],
            data.val[:1],
            data.probes[:1],
        )


def test_planted_recovery(data: Development) -> None:
    b = bank(receiver(), data, identities()["train"], data.fit[:8])
    assert b.skill.min() >= CONFIG["screen"]["minimum_skill"]
    assert b.planted_mse[:, -1].eq(0).all()
    assert b.planted_mse.mean(0).diff().lt(0).all()


def test_training_budget() -> None:
    batches = draws(4096, 128)
    assert sorted(i for i, _ in batches) == list(range(128))
    assert torch.equal(
        torch.cat([x for _, x in batches]).sort().values, torch.arange(4096)
    )
    with pytest.raises(ValueError):
        draws(4095, 128)
    with pytest.raises(ValueError):
        model_for("unknown")


def test_factorial() -> None:
    allocated = set()
    for arm in ARMS:
        net = model_for(arm)
        allocated.add(counts(net)["allocated_parameter_count"])
        assert net.config.use_anchor_context == (arm == "dual_state_with_anchors")
        assert net.config.uses_residual_norm == (arm == "weight_tied_norm_scaled")
        assert (net.config.depth_mode == "weight_tied") == (arm in ARMS[6:])
        if arm in CELLS:
            assert net.config.conditioning_mode == arm
    assert len(allocated) == 1


def test_parallel_extension(data: Development) -> None:
    stream = receiver()
    z = bank(stream, data, identities()["val"][:2], data.val[:8]).z
    net = model_for("one_shot_parallel")
    assert isinstance(net, OneShotParallelStreamDecoder)
    short = predictions(stream, net, data.probes, z, data.val[:8], [1, 2, 4, 8])
    long = predictions(stream, net, data.probes, z, data.val[:8], [1, 2, 4, 8, 24])
    torch.testing.assert_close(short, long[:, :4])


def test_scalar_and_neural_obstruction(data: Development) -> None:
    assert analytic()["alternate_polynomial"]["minimum_mean_squared"] == "3/4"
    assert analytic()["lean"]["minimax_squared"] == 1
    p = data.probes
    h = normalize_stream_state(witness_stream().initial_state(p))
    assert not (h @ first(1).read.T).any()
    assert check_symmetry(p, data.fit)["blind_floor"] > 0
    assert torch.equal(first(1).read, first(-1).read)
    assert not torch.equal(first(1).write, first(-1).write)
    with pytest.raises(ValueError):
        first(0)
    result = witness_report(fit_witness(p, data.fit), p, data.val)
    floor = result["symmetry"]["blind_floor"]
    for arm, row in result["arms"].items():
        if refiner(arm, 0).config.uses_weights:
            assert row["swap_flips_sign"] and row["mean_mse"] < floor * 0.01
            assert row["swap_mean_mse"] > 3 * floor
        else:
            assert row["mean_mse"] == pytest.approx(floor, abs=1e-6)
            assert row["mean_mse"] == row["swap_mean_mse"]


def test_exploratory_selection_and_search(data: Development) -> None:
    assert select_depth(torch.tensor([0.98, 0.99]), 1) == 1
    assert select_depth(torch.tensor([0.2, 0.3, 0.3]), None) == 2
    x = data.val[:16]
    empty = data.fit[:0]
    # The package comparator calls its evaluation slot test. Use only validation here.
    spec = build_hashed_split_spec(
        range(128), [], [], range(128, 144), data.probes, empty, empty, x
    )
    stream = receiver()
    b = bank(stream, data, identities()["val"][:1], x)
    model = model_for("dual_state")
    assert isinstance(model, DualStateWeightRefiner)
    report = search_report(
        stream,
        model,
        replace(data, spec=spec),
        b,
        x,
        {"damping": 0.1, "collateral_weight": 0.5},
    )
    assert len(report["comparisons"]) == 7
    for row in report["comparisons"]:
        runs = row["per_teacher"][0]
        beam = runs["beam"]
        assert beam["forward_blocks"] == row["width"] * (1 + 7 * row["keep"])
        assert beam["atom_updates"] == 8 * row["keep"]
        assert len(beam["generalization_gaps"]) == 8
        if row["keep"] == 1:
            assert (
                beam["projection_flops"] == runs["iso_flop_greedy"]["projection_flops"]
            )
            assert len(runs["iso_flop_greedy"]["heldout_losses"]) == row["width"] * 8


def test_paired_bootstrap() -> None:
    x = torch.arange(32, dtype=torch.float)
    assert summarize(x - x)["ci95"] == [0, 0]
    assert summarize(x) == summarize(x)


def test_invalid_freeze_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocol, "MANIFEST", Path(__file__))
    monkeypatch.setattr(protocol, "RECEIPT", Path(__file__).with_suffix(".absent"))
    monkeypatch.setattr(protocol, "SUMMARY", Path(__file__).with_suffix(".absent"))
    with pytest.raises(ValueError, match="digest"):
        protocol.verify("bad")
    monkeypatch.setattr(protocol, "RECEIPT", Path(__file__))
    with pytest.raises(FileExistsError):
        protocol.sealed()


def test_recorded_freeze() -> None:
    assert protocol.DIGEST.read_text().split()[0] == protocol.digest(protocol.MANIFEST)
    report = json.loads(protocol.MANIFEST.read_text())
    assert report["config"]["package"] == "0.1.1"
    if br.__version__ == "0.1.1":
        sources = protocol.sources()
    else:
        root = protocol.ROOT
        sources = {p.name: protocol.digest(p) for p in root.glob("*.py")}
        config = "configs/study_config.json"
        sources[config] = protocol.digest(root / config)
        sources.update(
            {
                "behavioral_refinement/" + name: pin
                for name, pin in PACKAGE_RELEASES["0.1.1"].items()
            }
        )
    assert report["source_sha256"] == sources
    assert report["test_teachers_evaluated"] == report["test_queries_evaluated"] == 0
    for row in report["selection"].values():
        assert row["score"] == min(v["score"] for v in row["grid"])
    assert report["query_sha256"] == panels()[0].hashes


def test_heldout_interaction_and_receipt() -> None:
    receipt = json.loads(protocol.RECEIPT.read_text())
    held = json.loads(protocol.SUMMARY.read_text())
    assert (
        receipt["manifest_sha256"]
        == protocol.digest(protocol.MANIFEST)
        == held["manifest_sha256"]
    )
    assert held["teacher_ids"] == identities()["test"]
    assert min(held["competence"]) >= CONFIG["screen"]["minimum_skill"]
    rows = held["conditioning"]
    a, b, c, d = (torch.tensor(rows["mse"][arm]["teacher_values"]) for arm in CELLS)
    assert d.shape == (32, 7)
    assert summarize((d - b - c + a)[:, :4].mean(1)) == rows["primary"]
    for name, arm in held["witness"]["arms"].items():
        assert arm["swap_flips_sign"] == (name in ("weight_only", "dual_state"))
    with pytest.raises(FileExistsError):
        protocol.sealed()
