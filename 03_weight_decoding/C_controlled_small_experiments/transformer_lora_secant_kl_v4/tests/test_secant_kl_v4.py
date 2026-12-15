"""Synthetic checks only. No model download, teacher fit or real answers."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import protocol  # noqa: F401

torch.set_num_threads(4)


def test_exact_derivative_on_grouped_distribution():
    from observations import grouped

    from refinement import derivative

    x = torch.linspace(-1, 2, 384 * 36, dtype=torch.float64).reshape(384, 36)
    direction = {"q": torch.sin(5 * x)}
    ids = torch.arange(32).expand(384, -1)

    def phi(delta):
        return grouped((x + delta["q"]).log_softmax(1), ids)

    tangent, err = derivative(phi, direction)
    expected = direction["q"] - (x.softmax(1) * direction["q"]).sum(1, keepdim=True)
    torch.testing.assert_close(tangent[:, :32], expected[:, :32])
    assert tangent.shape == (384, 33) and err < 1e-6
    assert (tangent * phi({"q": 0}).exp()).sum(1).abs().max() < 1e-12


def test_fixed_tail_and_boundary():
    from refinement import refine

    start = np.array([0.2] * 4 + [0.1] * 2 + [0.0] * 10)
    seen = []

    def objective(w):
        seen.append(w.copy())
        assert (w >= 0).all() and w.sum() <= 1 + 1e-12
        np.testing.assert_array_equal(w[4:], start[4:])
        return float((w**2).sum())

    item = refine(start, np.arange(16), 1.0, objective, 0.0, [0.125, 0.03125])
    assert item["active"] == [3, 2, 1, 0]
    assert item["tail_mass"] == pytest.approx(0.2)
    assert item["forwards"] == len(seen) <= 17
    assert item["refined_kl"] < item["raw_kl"]
    np.testing.assert_array_equal(seen[0], start)
    assert item["refined_weights"][4:] == start[4:].tolist()


@pytest.mark.parametrize(
    "base,raw,refined,expected",
    [
        (2, 1, 1 - 5e-13, 1),
        (1, 1, 2, 0),
        (2, 3, 1, 2),
        (1, 3, 1 - 1e-13, 0),
    ],
)
def test_two_stage_gate(base, raw, refined, expected):
    from refinement import gate

    result = gate(
        base,
        {
            "raw_kl": raw,
            "raw_weights": [1.0],
            "refined_kl": refined,
            "refined_weights": [2.0],
        },
    )
    assert result["weights"] == [expected]
    assert result["abstained"] == (expected == 0)


def test_development_refuses_other_groups():
    from types import SimpleNamespace

    from development import dev_examples

    with pytest.raises(ValueError):
        dev_examples(None, SimpleNamespace(group="test"), "fit")
    with pytest.raises(ValueError):
        dev_examples(None, SimpleNamespace(group="train"), "val")


def test_validation_selects_equal_variant_mean_with_first_tie():
    from development import choose

    rows = [{"mean_kl": x} for x in (3, 2, 2, 4)]
    assert choose(rows) == 1


def test_scaled_check_retains_fixed_step_error():
    from refinement import derivative

    tangent, checks = derivative(
        lambda d: d["x"] * 2, {"x": torch.ones(64)}, details=True
    )
    assert checks["epsilon"] == pytest.approx(0.375)
    assert checks["relative_error"] < 1e-7
    assert checks["relative_error_at_0.001"] < 1e-7
    assert tangent.sum() == 128


def test_synthetic_stages_are_ordered_and_single_use(monkeypatch):
    import tempfile
    from types import SimpleNamespace

    import emit_and_score_frozen_v4 as stages
    from protocol import read, sha, write

    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        out = Path(scratch)
        marker, receipt = out / "start.json", out / "emissions.json"
        monkeypatch.setattr(stages, "START", marker)
        monkeypatch.setattr(stages, "RECEIPT", receipt)
        monkeypatch.setattr(stages, "OUT", out)
        freeze = out / "freeze.json"
        write(freeze, {"held_out_teachers_opened": False})
        monkeypatch.setattr(stages, "FREEZE", freeze)
        subjects = [
            SimpleNamespace(key=f"{i}/{j}", domain=str(i), seed=j, group="test")
            for i in range(4)
            for j in range(2)
        ]
        events = []

        class Data:
            def roster(self):
                return [None] * 20 + subjects

            def examples(self, s, role):
                assert marker.exists()
                if role == "test":
                    assert receipt.exists()
                events.append(role)
                return [(s.key, "x")]

        class Model:
            def fit(self, rows, seed):
                return {"q": (torch.ones(1, 1), torch.tensor([[float(seed)]]))}

            def batches(self, rows):
                return rows

            def evaluate(self, batches, args):
                unit, seed = map(int, batches[0][0].split("/"))
                return {
                    "byte_nll": unit + 2 * seed + int(bool(args)),
                    "token_accuracy": 0.5,
                    "exact_accuracy": 0.0,
                }

        class TinyBank:
            def __init__(self):
                self.ops = {"q": torch.ones(16, 1, 1, dtype=torch.double)}

            mean = torch.zeros(1)
            probe = SimpleNamespace(observe=lambda delta: delta["q"])

            def predict(self, target, signal, choice):
                return {
                    key: {"weights": [0.5] + [0.0] * 15, "abstained": False}
                    for key in stages.arm_names()
                    if key.startswith(signal + "/")
                }

        bank = TinyBank()
        monkeypatch.setattr(stages, "evaluation_data", lambda name: Data())
        monkeypatch.setattr(stages, "rebuild_bank", lambda *args: bank)
        monkeypatch.setattr(stages, "rebuild_ops", lambda *args: bank.ops)
        committed = {}

        def git_show(path):
            if committed.get(path) != path.read_bytes():
                raise RuntimeError("Uncommitted fixture")
            return "fixture-commit"

        monkeypatch.setattr(stages, "committed", git_show)
        monkeypatch.setattr(
            stages,
            "verify",
            lambda: {"choices": {name: {} for name in ("part1", "compositional")}},
        )
        with pytest.raises(RuntimeError, match="Uncommitted"):
            stages.execute("emit", Model(), {})
        assert not marker.exists() and not events
        committed[freeze] = freeze.read_bytes()
        stages.execute("emit", Model(), {})
        assert events == ["fit"] * 16
        assert read(receipt)["freeze_sha256"] == sha(freeze)
        assert read(receipt)["panels"]["part1"]["0/1"]["donor"] == "1/1"
        with pytest.raises(FileExistsError):
            stages.execute("emit", Model(), {})
        with pytest.raises(RuntimeError, match="Uncommitted"):
            stages.execute("score", Model(), {})
        assert events == ["fit"] * 16
        committed[receipt] = receipt.read_bytes()
        committed[marker] = marker.read_bytes()
        original = receipt.read_bytes()
        receipt.write_bytes(original + b" ")
        with pytest.raises(RuntimeError, match="Uncommitted"):
            stages.execute("score", Model(), {})
        import json

        bad = json.loads(original)
        bad["panels"]["compositional"]["3/1"]["arms"]["Base"]["operator_sha256"] = "bad"
        committed[receipt] = json.dumps(bad).encode()
        receipt.write_bytes(committed[receipt])
        with pytest.raises(ValueError, match="operator commitment"):
            stages.execute("score", Model(), {})
        assert events == ["fit"] * 16
        committed[receipt] = original
        receipt.write_bytes(original)
        stages.execute("score", Model(), {})
        assert events == ["fit"] * 16 + ["test"] * 16
        result = read(out / "part1_v4_results.json")
        assert result["units"]["0"]["Base"]["byte_nll"] == 1
        assert result["summary"]["Base"]["byte_nll"] == 2.5
        assert result["primary_byte_nll"] == 0


def test_freeze_rejects_mutation(monkeypatch):
    import tempfile

    import freeze
    from protocol import write

    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        path = Path(scratch) / "freeze.json"
        monkeypatch.setattr(freeze, "FREEZE", path)
        monkeypatch.setattr(freeze, "record", lambda: {"choices": {"synthetic": 1}})
        write(path, {"choices": {"synthetic": 2}})
        with pytest.raises(ValueError):
            freeze.verify()


def test_nonlinear_search_can_reject_a_regularized_improvement():
    from refinement import gate, refine

    w = np.array([0.5] + [0.0] * 15)
    item = refine(w, w, 1, lambda x: 0.1 + (x[0] - 0.5) ** 2, 1, [0.125])
    assert item["refined_mass"] == 0.375
    assert item["refined_kl"] > item["raw_kl"]
    assert gate(0.2, item)["weights"] == w.tolist()


def test_freeze_rejects_tail_truncation():
    from freeze import check_pair

    w = [0.125] * 5 + [0.0] * 11
    row = {
        "raw_weights": w,
        "active": [0, 1, 2, 3],
        "tail_mass": 0.125,
        "raw_mass": 0.625,
        "refined_weights": w,
        "refined_mass": 0.625,
        "raw_kl": 1.0,
        "refined_kl": 1.0,
        "base_kl": 2.0,
        "probe_kl": 1.0,
        "weights": w,
        "gated_mass": 0.625,
        "abstained": False,
        "improved": False,
        "cap": 1.0,
        "forwards": 1,
        "seconds": 0.25,
    }
    check_pair(row, row, 16)
    with pytest.raises(ValueError):
        check_pair(
            row, {**row, "refined_weights": w[:4] + [0.0] * 12, "refined_mass": 0.5}, 16
        )


def test_probe_assignments_use_their_own_target_and_mean_probabilities():
    from refinement import Bank

    class Probe:
        base = torch.zeros(1, 2, dtype=torch.double).log_softmax(1)

        def observe(self, delta):
            return (
                torch.stack([delta["q"].double().reshape(()), torch.tensor(0.0)])
                .view(1, 2)
                .log_softmax(1)
            )

    probe = Probe()
    ops = {"q": torch.arange(1, 17, dtype=torch.double).view(16, 1, 1) / 8}
    train = [probe.observe({"q": x}) for x in ops["q"]]
    tangents = [
        torch.tensor([[x.item() / 2, -x.item() / 2]], dtype=torch.double)
        for x in ops["q"]
    ]
    bank = Bank(probe, ops, train, tangents, 0.01)
    torch.testing.assert_close(bank.mean.exp(), torch.stack(train).exp().mean(0))
    for signal, target in (
        ("MeanProbe", bank.mean),
        ("ShuffledProbe", train[0]),
        ("OwnProbe", probe.base),
    ):
        rows = bank.predict(target, signal, {"steps": [0.125], "mu": 0.0})
        expected = (target.exp() * (target - probe.base)).sum().item()
        assert len(rows) == 8
        for key, row in rows.items():
            assert key.startswith(signal + "/") and row["base_kl"] == pytest.approx(
                expected
            )
            assert row["probe_kl"] <= expected
            if signal == "OwnProbe":
                assert row["abstained"] and row["weights"] == [0.0] * 16
            else:
                assert row["probe_kl"] < expected
