"""Independent numerical, provenance, and seed-first arithmetic checks."""

import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
OLD = HERE.with_name("transformer_lora_hillclimb_v2")
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(p) for p in (HERE, OLD, HERE.with_name("transformer_lora_synthesis"))
]
torch.set_num_threads(4)

from diagnostics import evaluate_probe_separation
from experiment import restore
from observations import MULTI, POS, grouped
from secants import CAPS, PENALTIES, accept, solve

PANELS = ("part1", "compositional")
CELLS = [f"{r}/{c}" for r, c in product((POS, MULTI), CAPS)]
EMISSIONS = HERE / "emissions_v3_manifest.json"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_active_set_kkt():
    rng = np.random.default_rng(52)
    for cap, penalty, scale in product(
        (1, 1.5, 2, 2.5, 3, 4), PENALTIES, (0, 0.05, 25)
    ):
        d = rng.normal(size=(83, 16))
        d[:, 1] = d[:, 0]
        target = scale * rng.normal(size=len(d))
        w, u, error = solve(
            d.T @ d / len(d) + penalty * np.eye(16), d.T @ target / len(d), cap
        )
        g = d.T @ (d @ w - target) / len(d) + penalty * w + u
        assert error <= 1e-9 and min(w) >= 0 and w.sum() <= cap + 1e-9
        assert u >= -1e-9 and min(g) >= -1e-9
        assert abs(u * (cap - w.sum())) <= 1e-9 and abs(g * w).max() <= 1e-9
    for cap, expected in [(1, [0.5, 0.5, 0]), (3, [1, 1, 0])]:
        w, _, _ = solve(np.eye(3), np.array([1, 1, -1]), cap)
        assert w == pytest.approx(expected)


def test_residual_and_exact_abstention_boundary():
    logits = torch.arange(40, dtype=torch.float64).repeat(2, 1)
    logits[1, 0] = 220
    ids = torch.arange(32).repeat(2, 1)
    bins = grouped(logits.log_softmax(1), ids).exp()
    torch.testing.assert_close(
        bins[:, -1], logits.softmax(1)[:, 32:].sum(1), atol=0, rtol=1e-12
    )
    torch.testing.assert_close(bins.sum(1), torch.ones(2, dtype=torch.float64))
    assert not accept(1, 1) and not accept(1, 1 - 1e-12) and accept(1, 1 - 2e-12)


def test_reconstruct_committed_operators():
    commit, restored = restore()
    for name in PANELS:
        result = read(HERE / f"{name}_v3_results.json")
        assert commit == result["emission_commit"] and result[
            "emissions_sha256"
        ] == sha(EMISSIONS)
        assert len(restored[name]) == 8 and all(
            len(a) == 7 for a in restored[name].values()
        )


@pytest.mark.parametrize("name", PANELS)
def test_train_grid_validation_and_replay(name):
    v = read(HERE / f"{name}_v3_val_manifest.json")
    old = read(OLD / f"frozen_3bv2_{name}_manifest.json")
    prior = read(OLD / f"{name}_commitment.json")["outputs"]
    outputs = read(EMISSIONS)["panels"][name]["outputs"]
    assert v["probe_sha256"] == old["probe_sha256"] and v["files"] == old["files"]
    assert v["validation_sha256"] == old["validation_sha256"]
    assert len(v["development"]) == 20 and v["development"].keys().isdisjoint(outputs)
    for k, row in (v["development"] | outputs).items():
        original = (old["development"] | prior)[k]
        for field in ("fit_sha256", "init_seed", "signature_sha256"):
            assert row[field] == original[field]
    grid = read(HERE / f"{name}_grid.json")
    assert np.shape(grid["continuation_ids"]) == (64, 6)
    for r, shape in [(POS, (64, 32)), (MULTI, (64, 6, 32))]:
        assert np.shape(grid[r]) == shape
        assert all(len(set(ids)) == 32 for ids in np.reshape(grid[r], (-1, 32)))
        for col, caps in CAPS.items():
            search = v["selection"][f"{r}/{col}"]
            history = search["history"]
            assert [(x["cap"], x["penalty"]) for x in history] == list(
                product(caps, PENALTIES)
            )
            for x in history:
                assert (
                    len(x["by_variant"]) == 4 and mean(x["by_variant"]) == x["mean_kl"]
                )
                assert x["worst_kkt"] <= 1e-9
            assert min(history, key=lambda x: x["mean_kl"]) == search["selected"]


@pytest.mark.parametrize("name", PANELS)
def test_mass_gate_and_assignment(name):
    outputs = read(EMISSIONS)["panels"][name]["outputs"]
    v = read(HERE / f"{name}_v3_val_manifest.json")
    prior = read(OLD / f"{name}_commitment.json")["outputs"]
    means = set()
    for key, item in outputs.items():
        arms = item["arms"]
        donor = item["donor"]
        assert (
            donor == prior[key]["shifted"]
            and key.split(".")[-1] == donor.split(".")[-1]
        )
        assert arms["ShuffledProbe"] == outputs[donor]["arms"][CELLS[-1]]
        means.add(arms["MeanProbe"]["operator_sha256"])
        for a in [*CELLS, "MeanProbe", "ShuffledProbe"]:
            log = arms[a]
            params = v["selection"][a if a in CELLS else CELLS[-1]]["selected"]
            assert (log["cap"], log["penalty"]) == (params["cap"], params["penalty"])
            w = log["raw_weights"]
            assert len(w) == 16 and min(w) >= 0 and sum(w) <= log["cap"] + 1e-9
            assert log["kkt_residual"] <= 1e-9 and sum(w) == pytest.approx(
                log["raw_mass"]
            )
            abstain = log["candidate_kl"] >= log["base_kl"] - 1e-12
            assert (
                abstain == log["abstained"]
                and log["probe_kl"] == log["base_kl" if abstain else "candidate_kl"]
            )
            assert log["gated_mass"] == (0 if abstain else log["raw_mass"])
            assert log["cap_active"] == (abs(sum(w) - log["cap"]) <= 1e-6)
            assert log["fraction_mass_gt_1"] == (log["gated_mass"] > 1 + 1e-6)
            if abstain:
                assert log["operator_sha256"] == arms["Base"]["operator_sha256"]
    assert len(means) == 1


@pytest.mark.parametrize("name", PANELS)
def test_finite_separation(name):
    geometry = read(HERE / "probe_separation_lmin.json")[name]
    manifest = read(HERE / f"{name}_v3_val_manifest.json")
    assert geometry == {"order": manifest["order"], **manifest["separation"]}
    profiles = np.array(geometry["profiles"])
    assert profiles.shape == (20, 4)
    rms = np.sqrt(np.mean((profiles[:, None] - profiles[None, :]) ** 2, axis=-1))
    np.testing.assert_allclose(rms, geometry["targets"]["validation_byte_nll_rms"])
    for r, count in [(POS, 64), (MULTI, 384)]:
        row = geometry["rows"][r]
        assert row["positions"] == count and row["dimensions"] == count * 33
        for n in [16, 20]:
            idx = np.triu_indices(n, 1)
            gaps = np.array(row["probe_rms"])[idx]
            for k, target in geometry["targets"].items():
                outcome = row[str(n)][k]
                assert not outcome["violations"] and not outcome["numeric_overflow"]
                assert outcome["l_min"] == pytest.approx(
                    max(np.array(target)[idx] / gaps)
                )
    collision = evaluate_probe_separation(
        [[0, 1], [1, 0]], 0, panel=np.zeros((2, 2)), tol=1e-12
    )
    assert collision.l_min == math.inf and collision.violations == ((0, 1),)


@pytest.mark.parametrize("name", PANELS)
def test_seed_first_and_paired_references(name):
    result = read(HERE / f"{name}_v3_results.json")
    old = OLD / f"{name}_results.json"
    assert sha(old) == result["v2_results_sha256"]
    prior = read(old)["rows"]
    outputs = read(EMISSIONS)["panels"][name]["outputs"]
    assert result["rows"].keys() == outputs.keys() == prior.keys()
    assert len(result["units"]) == 4
    for key, row in result["rows"].items():
        assert row["arms"] == outputs[key]["arms"]
        for arm, v2 in {
            "Base": "BaseModel-ZeroLoRA",
            "ProjectedBank": "ProjectedBank-SameMixture",
            "ConditionalPrefix": "ConditionalPrefix-Emulator",
            "CheckedLogitRidge": "LinearizedProbeLogitRidge+ProbeKLCheck",
        }.items():
            assert row["scores"][arm] == prior[key]["overall"][v2]
    for unit, table in result["units"].items():
        pair = [r for k, r in result["rows"].items() if k.startswith(unit + ".")]
        assert len(pair) == 2
        for field, single in [("scores", "scores"), ("mass", "arms")]:
            for a, values in table[field].items():
                for m, x in values.items():
                    assert x == pytest.approx(mean(r[single][a][m] for r in pair))
        for m, base in table["scores"]["Base"].items():
            a, b, c, d = [table["scores"][arm][m] for arm in CELLS]
            for label, value in {
                "cap_at_pos0": b - a,
                "cap_at_multi": d - c,
                "row_at_unit": c - a,
                "row_at_relaxed": d - b,
                "interaction": d - c - b + a,
            }.items():
                assert table["contrasts"][label][m] == pytest.approx(value)
            for arm, metrics in table["scores"].items():
                if arm != "Base":
                    assert table["contrasts"][arm + " minus Base"][m] == pytest.approx(
                        metrics[m] - base
                    )
    for field in ["scores", "mass", "contrasts"]:
        for arm, values in result[field].items():
            for m, x in values.items():
                assert x == pytest.approx(
                    mean(u[field][arm][m] for u in result["units"].values())
                )
