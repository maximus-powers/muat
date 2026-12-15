"""Synthetic tests only. No real teachers, prompts, checkpoints or device lease."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import design as d

# isort: split
from bridge import hashes
from refinement import gate, refine

import emit_and_score_frozen_5b as runner
import paired_evaluation as ev
from backbone import Model
from probes_410m import Bank, grouped, mixture
from seal import selected


def test_grouped_tail():
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.8, 0.1, 0.05, 0.05]])
    ids = torch.tensor([[3, 1], [0, 1]])
    expected = torch.tensor([[0.4, 0.2, 0.4], [0.8, 0.1, 0.1]], dtype=torch.double)
    torch.testing.assert_close(grouped(p.log(), ids).exp(), expected)


def test_exact_and_byte_pooling():
    b = SimpleNamespace(
        ids=[1, 2, 3],
        row=torch.tensor([0, 0, 1, 1, 2]),
        target=torch.zeros(5, dtype=torch.long),
        byte_count=13,
    )
    logits = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    fake = SimpleNamespace(logits=lambda batch: logits)
    metrics = Model.evaluate(fake, [b], {})
    assert metrics["exact_count"] == 1 and metrics["exact_accuracy"] == 1 / 3
    assert metrics["token_accuracy"] == 3 / 5
    assert metrics["byte_nll"] == pytest.approx(
        float(-logits.log_softmax(1)[:, 0].sum()) / 13
    )


def test_refinement_tail_and_ties():
    w = np.array([0.12] * 4 + [0.04] * 12)
    seen = []

    def objective(x):
        seen.append(x)
        return 2 - x[0]

    item = refine(w, np.arange(16), 1.0, objective, 0.0, d.STEPS[0])
    assert len(seen) == item["forwards"] <= 17
    assert item["active"] == [3, 2, 1, 0]
    assert all(np.array_equal(x[4:], w[4:]) and x.sum() <= 1 + 1e-12 for x in seen)
    assert gate(item["refined_kl"], item)["weights"] == [0.0] * 16
    worse = dict(item, refined_kl=3.0)
    assert gate(4.0, worse)["weights"] == w.tolist()


def test_selection_and_reference():
    history = {
        m: [{"params": p, "by_pair": [1.0] * 4, "mean_kl": 1.0} for p in grid]
        for m, grid in d.GRID.items()
    }
    choices = selected(history)
    assert choices[d.REF + d.TOP] == {
        "lambda": 10.0,
        "mu_kl": 0.0,
        "steps": [0.125, 0.03125],
    }
    assert choices[d.VAL + d.TOP] == d.GRID[d.TOP][0]
    history[d.TOP][0]["mean_kl"] = 0.0
    with pytest.raises(ValueError):
        selected(history)


def test_controls_gate_against_supplied_signal():
    base = torch.zeros(1, 2, dtype=torch.double).log_softmax(1)

    def observe(delta):
        return torch.stack(
            [delta["x"].double().flatten(), torch.zeros(1, dtype=torch.double)], 1
        ).log_softmax(1)

    probe = SimpleNamespace(base=base, observe=observe)
    ops = [{"x": torch.ones(1, 1)}] * 16
    own = observe(ops[0])
    donor = own.flip(1)
    bank = Bank(probe, ops, [base] * 8 + [own] * 8)
    arms = bank.arms(own, donor, d.LOCKED)
    for method in d.LOCKED:
        assert arms["ShuffledProbe/" + method]["abstained"]
        assert not arms["OwnProbe/" + method]["abstained"]
        assert (
            arms["MeanProbe/" + method]["base_kl"]
            < arms["OwnProbe/" + method]["base_kl"]
        )
        for signal in d.SIGNALS:
            r = arms[signal + "/" + method]
            assert r["probe_kl"] <= min(r["base_kl"], r["raw_kl"]) + 1e-12


@pytest.mark.parametrize(
    "w", [[0.0] * 15, [-1.0] * 16, [0.1] * 16, [float("nan")] * 16]
)
def test_infeasible(w):
    with pytest.raises(ValueError):
        mixture({"q": torch.ones(16, 2, 2)}, w)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    for name in ("FREEZE", "START", "RECEIPT", "SCORE", "RESULT"):
        monkeypatch.setattr(runner, name, tmp_path / (name + ".json"))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    frozen = {
        "files": {},
        "choices": dict(d.LOCKED, **{d.VAL + m: g[0] for m, g in d.GRID.items()}),
    }
    d.write(runner.FREEZE, frozen)
    monkeypatch.setattr(runner, "verify", lambda: frozen)
    blobs = {"FREEZE.json": runner.FREEZE.read_bytes()}

    def git(cmd, **kwargs):
        if cmd[1] == "rev-parse":
            return "abc123"
        return blobs[cmd[2].split(":")[1]]

    monkeypatch.setattr(runner.subprocess, "check_output", git)
    subjects = [
        SimpleNamespace(
            group="test", atoms=(i, i + 4), seed=j, key=str(2 * i + j), domain=str(i)
        )
        for i in range(4)
        for j in range(2)
    ]
    events = []

    def examples(s, role):
        if role == "test":
            assert runner.SCORE.exists()
        else:
            assert runner.START.exists() and not runner.SCORE.exists()
        events.append((s.key, role))
        return [("synthetic", str(s.key))]

    monkeypatch.setattr(
        ev,
        "skills",
        SimpleNamespace(roster=lambda: [None] * 20 + subjects, examples=examples),
    )
    model = SimpleNamespace(width=2, device="cpu", batches=lambda e: e)

    def evaluate(b, args):
        n = int(b[0][1])
        return {
            "byte_nll": float(n),
            "token_accuracy": 0.0,
            "exact_accuracy": 0.5,
            "exact_count": 1,
            "examples": 2,
        }

    model.evaluate = evaluate
    ops = [{"x": torch.ones(1, 1)}] * 16
    monkeypatch.setattr(ev, "training", lambda *a: ops)
    monkeypatch.setattr(
        ev,
        "train",
        lambda model, k, r, i: (
            None,
            {"init_seed": d.DESIGN["seed"] + i, "operator_sha256": hashes(ops[0])},
        ),
    )
    monkeypatch.setattr(ev, "operator", lambda *a: ops[0])
    base = torch.zeros(1, 2, dtype=torch.double).log_softmax(1)
    probe = SimpleNamespace(base=base, observe=lambda delta: base)
    monkeypatch.setattr(
        ev,
        "build",
        lambda *a: (Bank(probe, ops, [base] * 16), probe, lambda z: torch.ones(4, 2)),
    )

    def commit():
        for p in (runner.RECEIPT, runner.START):
            blobs[p.name] = p.read_bytes()

    frozen["mean_signal_sha256"] = ev.digest(
        Bank(probe, ops, [base] * 16).mean.tolist()
    )
    return lambda mode: runner.execute(mode, model, {}, ev), events, commit


def test_commit_boundary_and_one_shot(synthetic):
    run, events, commit = synthetic
    run("emit")
    assert events == [(str(i), "fit") for i in range(8)]
    rows = d.read(runner.RECEIPT)["rows"]
    assert [rows[str(i)]["donor"] for i in range(8)] == [
        str((i + 2) % 8) for i in range(8)
    ]
    with pytest.raises(FileExistsError):
        run("emit")
    with pytest.raises(KeyError):
        run("score")
    assert not runner.SCORE.exists()
    commit()
    run("score")
    result = d.read(runner.RESULT)
    assert result["summary"]["Oracle"]["byte_nll"] == 3.5
    assert result["units"]["0"]["counts"]["Oracle"] == {"exact_count": 2, "examples": 4}
    assert result["units"]["0"]["scores"]["Base"]["byte_nll"] == 0.5
    with pytest.raises(FileExistsError):
        run("score")
    assert events[8:] == [(str(i), "test") for i in range(8)]


@pytest.mark.parametrize(
    "field", ["operator", "donor", "prefix", "chain", "uncommitted"]
)
def test_reject_before_answers(synthetic, field):
    run, events, commit = synthetic
    run("emit")
    commit()
    receipt = d.read(runner.RECEIPT)
    row = receipt["rows"]["7"]
    if field == "operator":
        row["arms"]["Base"]["operator_sha256"] = "bad"
    elif field == "prefix":
        row["prefix"][0][0] = 2.0
    elif field == "donor":
        row["donor"] = "7"
    else:
        receipt["start_sha256"] = "bad"
    import json

    runner.RECEIPT.write_text(json.dumps(receipt))
    if field != "uncommitted":
        commit()
    with pytest.raises(ValueError):
        run("score")
    assert not runner.SCORE.exists() and len(events) == 8


def test_direct_factor_integrity(tmp_path, monkeypatch):
    from safetensors.torch import save
    from transformer import operators

    import teachers

    monkeypatch.setattr(teachers, "FACTORS", tmp_path)
    path = tmp_path / "synthetic.safetensors"
    tensors = {
        k + "." + suffix: torch.ones(2, 2) for k in ("q", "v", "mlp") for suffix in "AB"
    }
    path.write_bytes(save(tensors))
    record = {"factor_sha256": d.sha(path)}
    record["operator_sha256"] = hashes(operators(teachers.restore("synthetic", record)))
    model = SimpleNamespace(device="cpu")
    assert set(ev.operator(model, "synthetic", record)) == {"q", "v", "mlp"}
    with pytest.raises(ValueError, match="direct operator"):
        ev.operator(model, "synthetic", {**record, "operator_sha256": "changed"})
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="factors"):
        ev.operator(model, "synthetic", record)
