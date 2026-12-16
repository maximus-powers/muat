"""Frozen record invariants and planted numerical controls."""

import json
import math

import pytest
import torch
from behavioral_refinement import (
    active_parameter_count,
    compile_secant_extrapolation_target,
    compile_subspace_pareto_target,
    fit_temperature_scaling_control,
    verify_specialist_competence,
)

from ..artifacts import DIGEST, MANIFEST, START, SUMMARY, digest, sources
from ..metrics import fidelity, pareto_metrics, task
from ..models import Teacher, average
from ..orbits import estimate
from ..receivers import Generators, Prefix
from ..secants import compile_rows
from ..tasks import CFG, MASK, SIZES, VOCAB, answer, prompts, split_instances, with_hint
from ..transfer import only_hint


def test_payloads_before_frames() -> None:
    groups, hashes = split_instances()
    assert len(set(VOCAB)) == len(VOCAB.encode("ascii")) == 64
    assert all(c.isprintable() for c in VOCAB)
    assert set(hashes) == set(SIZES)
    assert sum(SIZES.values()) == len(set().union(*groups.values()))
    for name, n in SIZES.items():
        assert len(groups[name]) == n
        assert [sum(r.startswith(str(i)) for r in groups[name]) for i in range(4)] == [
            n // 4
        ] * 4
    panel = torch.stack([prompts(groups["P"], "cpu", i) for i in range(4)])
    assert panel.shape == (4, 256, 28)
    assert (
        len(torch.unique(panel.flatten(0, 1), dim=0))
        == CFG["probe_forward_calls"]
        == 1024
    )
    assert torch.equal(panel[:, :, 2:], panel[:1, :, 2:].expand(4, -1, -1))
    assert MASK.sum() == 4 and MASK[-4:].all()


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("012349876", "0000"),
        ("1" + "()" * 10, "1010"),
        ("2AC24", "42CA"),
        ("3" + "1000" * 4, "1010"),
    ],
)
def test_planted_answers(row: str, expected: str) -> None:
    assert answer(row) == expected


def test_answer_mask_and_regrets() -> None:
    y = torch.zeros(8, 4, dtype=torch.long)
    p = torch.full((8, 4, 64), 1 / 64)
    assert task(p, y)["byte_nll"] == pytest.approx(math.log(64))
    p[0, 0, 0], p[0, 0, 1] = 0.01, 2 / 64 - 0.01
    assert task(p, y)["exact"] == 0.875
    result = pareto_metrics(p, y, torch.full((4,), math.log(64)))
    assert result["regressions"] == 1
    assert fidelity(p, p, y)["chart_squared"] == fidelity(p, p, y)["forward_kl"] == 0
    with pytest.raises(ValueError):
        task(2 * p, y)


@pytest.mark.parametrize("conv", [True, False])
def test_causal_teacher_and_average(conv: bool) -> None:
    net = Teacher(4, 17, conv=conv)
    x = prompts(["2ABCD"], "cpu")
    perturbed = x.clone()
    perturbed[:, -1] = 1
    assert torch.equal(net.forward(x)[:, :3], net.forward(perturbed)[:, :3])
    encoder = Prefix()
    assert torch.equal(encoder.forward(x), encoder.forward(perturbed))
    assert torch.equal(net.forward(x), average([net, net]).forward(x))


def test_specialist_cannot_hide_behind_a_winner() -> None:
    table = torch.tensor([[1.0, 1.0], [2.0, 4.0]])
    baseline = torch.full((2,), math.log(64))
    with pytest.raises(ValueError, match="Specialist"):
        verify_specialist_competence(table, baseline, competence_margin=0.25)
    table[1, 1] = 0.5
    readings = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    assert compile_subspace_pareto_target(
        readings, table, baseline, competence_margin=0.25
    ).tolist() == [0.0, 3.0]


def test_zero_step_and_duplicate_ceiling() -> None:
    a = torch.tensor([[0.2, 0.8]])
    b = a.flip(1)
    fallback = compile_secant_extrapolation_target(
        a, b, 3.0, validation=(a, b, b), simplex=True
    )
    assert fallback.gamma == fallback.critical_gamma == 1 and fallback.clamped
    assert torch.equal(fallback.target, b)
    outputs, metadata = compile_rows(
        a, b, (b, a, b), {"tau": 1.0, "curvature_budget": 0.15}
    )
    assert metadata["clamped_3.0"]["duplicate_of"] == "clamped_1.25"
    assert torch.equal(outputs["clamped_3.0"], outputs["clamped_1.25"])
    assert not torch.equal(outputs["raw_3.0"], outputs["clamped_3.0"])
    assert fit_temperature_scaling_control(a.log(), a) == pytest.approx(1.0, abs=1e-5)


def test_equal_budget_framing_bias() -> None:
    clean = torch.zeros(8, 4, 4, 64)
    clean[:, 0] = 3
    clean[:, 1:] = -1
    assert estimate(clean).abs().max() == 0
    assert estimate(clean[:, :1].expand_as(clean)).min() == 3


def test_shortcut_controls() -> None:
    x = prompts(["2ABCD"] * 100, "cpu")
    y = torch.full((100, 4), 13)
    planted = with_hint(x, 2, truth=y, fraction=0.9)
    assert int((planted[:, 2] == 13).sum()) == 90
    assert not (with_hint(x, 3, truth=y, fraction=0)[:, 2] == 13).any()
    assert torch.equal(only_hint(planted)[:, 2], planted[:, 2])
    assert not only_hint(planted)[:, 3:].any()
    with pytest.raises(ValueError):
        with_hint(x, 3, fraction=0.9)


def test_decoder_capacity() -> None:
    gen = Generators()
    assert active_parameter_count(gen.dual) == active_parameter_count(gen.parallel)
    assert gen.dual.config.depth == 8


@pytest.mark.skipif(not MANIFEST.exists(), reason="Development receipt pending")
def test_frozen_sources_and_seal() -> None:
    m = json.loads(MANIFEST.read_text())
    assert m["sources"] == sources()
    assert DIGEST.read_text().split()[0] == digest(MANIFEST)
    receipt = json.loads(START.read_text())
    held = json.loads(SUMMARY.read_text())
    assert receipt["freeze_sha256"] == digest(MANIFEST) == held["freeze_sha256"]
    assert held["C"] == m["C"]
    assert sorted(map(int, held["A"])) == CFG["A"]["S_test"]
    assert sorted(map(int, held["B"])) == CFG["B"]["seeds"]
    for cohort in held["A"].values():
        assert all(cohort["gates"])
        for row in cohort["rows"].values():
            assert sum(row["byte_nll"]) == pytest.approx(row["sum"])
            assert row["macro"] == pytest.approx(row["sum"] / 4)
            regret = [
                loss - home
                for loss, home in zip(row["byte_nll"], cohort["home"], strict=True)
            ]
            assert row["regret"] == pytest.approx(regret)
            assert row["regressions"] == sum(r > 0 for r in regret)
    for seed, record in held["B"].items():
        assert record["secants"] == m["B"][seed]["secants"]
        for kind in ("compiled", "students"):
            for gamma in CFG["B"]["gammas"]:
                assert record[kind][f"clamped_{gamma}"] == record[kind]["clamped_2.0"]
    assert set(m["audit"]["framed"]) == {"P", "X_fit", "X_val", "train"}
    assert m["audit"]["scored"] == ["X_val"]
    assert all(
        depth in (1, 2, 4) and seed not in CFG["A"]["S_test"]
        for depth, seed in m["audit"]["constructed_depth_seed"]
    )
    assert len(m["training"]["weights"]) == 24
    assert len(m["A"]) == 2 and len(m["B"]) == 4
    assert all(all(cohort["gates"]) for cohort in m["A"].values())
