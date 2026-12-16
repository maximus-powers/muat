import itertools
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from .. import schedules as sch
from ..chunkings import DEPTH, FLAT, KINDS, WIDTH, Receiver, initialize
from ..splits import CFG, Subject, bind, inputs, lineage, panels, rng, subject


@pytest.fixture(scope="module")
def data() -> dict[str, Tensor]:
    torch.set_num_threads(1)
    return panels()[0]


def test_bind(data: dict[str, Tensor]) -> None:
    assert len(data) == 6 and not any(k.endswith("_test") for k in data)
    assert data["P_target"][:, 0].min() >= 0.25
    assert data["P_retention_anchor"][:, 0].max() <= -0.25
    bank = {
        k: inputs(n, 91 + i, False) for i, (k, n) in enumerate(CFG["panels"].items())
    }
    ids = {k: [f"{k}/{i}" for i in range(len(v))] for k, v in bank.items()}
    assert bind(bank, ids)["unique_ids"] == 7680
    bank["X_target_test"][0] = bank["P_target"][0]
    with pytest.raises(ValueError, match="collision"):
        bind(bank, ids)
    bank["X_target_test"][0] *= -1
    ids["X_fit"][0] = ids["P_target"][0]
    with pytest.raises(ValueError, match="collision"):
        bind(bank, ids)


def test_cohorts() -> None:
    seeds = [
        lineage(split, r, i)
        for split, n in CFG["per_regime"].items()
        for r in "AB"
        for i in range(n)
    ]
    assert len(set(seeds)) == 128 and min(torch.tensor(sorted(seeds)).diff()) >= 1000
    rows = sch.matrix()
    assert len({(c["regime"], c["schedule"], c["chunking"]) for c in rows}) == 70


@pytest.fixture(scope="module")
def subjects(data: dict[str, Tensor]) -> dict[str, Subject]:
    return {r: subject("train", r, 0, data["X_screen_and_pretrain"]) for r in "AB"}


@pytest.mark.parametrize("regime", ["A", "B"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("schedule", sch.SCHEDULES)
def test_planted_first_move(
    regime: str,
    kind: str,
    schedule: str,
    data: dict[str, Tensor],
    subjects: dict[str, Subject],
) -> None:
    s = subjects[regime]
    x = data["P_target"]
    net = initialize(kind, torch.eye(32), x, s.base)
    assert torch.equal(net(x), s.initial(x))
    assert net.blocks.shape == (8, 120)
    a, b = net.parts()
    if kind == DEPTH:
        b[0] = torch.randn(2, 30, generator=rng(5)) * 0.1
    elif kind == FLAT:
        b[:, 0] = torch.randn(24, generator=rng(5)) * 0.1
    else:
        b[:3] = torch.randn(3, 8, generator=rng(5)) * 0.1
    planted = net.with_parts(a, b)
    net = initialize(kind, torch.eye(32), x, s.base)
    q = sch.problem(s, x, torch.zeros_like(x), planted(x))
    before = q.loss(net)
    first: list[float] = []
    gate = sch.gate

    def capture(
        p: sch.Problem, old: Receiver, trial: Receiver
    ) -> tuple[float, Receiver]:
        loss, chosen = gate(p, old, trial)
        first.append(loss)
        return loss, chosen

    with patch.object(sch, "gate", capture):
        out, log = sch.run(q, net, schedule)
    if not first:
        prefix = net.blocks.clone()
        prefix[0] = out.blocks[0]
        first.append(q.loss(replace(net, blocks=prefix)))
    assert 0 <= first[0] < before and q.loss(out) < before
    assert out.inventory()["usable_delta_scalars"] == 960
    if schedule == sch.BEAM:
        assert (log["proposals"], log["retained"], log["gates"]) == (60, 16, 60)
    trace = log["trace"]
    assert all(i >= j for i, j in itertools.pairwise(trace))
    perm = torch.randperm(32, generator=rng(22))
    torch.testing.assert_close(
        out.relabel(perm, True)(x[:, perm]), out(x), atol=1e-5, rtol=1e-5
    )


def test_primary(data: dict[str, Tensor], subjects: dict[str, Subject]) -> None:
    s = subjects["A"]
    x = data["P_target"]
    net = initialize(WIDTH, torch.eye(32), x, None)
    result = {}
    for name, n in (
        (sch.GREEDY, 8),
        (sch.CYCLIC, 24),
        (sch.ORDER, 24),
        (sch.JOINT_RIDGE, 1),
    ):
        q = sch.problem(s, x, data["P_retention_anchor"], s.target(x))
        out, log = sch.run(q, net, name)
        assert log["solves"] == n
        result[name] = log
        if name == sch.JOINT_RIDGE:
            a, b = out.parts()
            h = (x @ a).tanh()
            assert (
                float((h.T @ (out(x) - s.target(x)) + CFG["ridge"] * b).abs().max())
                < 0.001
            )
    assert result[sch.GREEDY]["trace"] == result[sch.CYCLIC]["trace"][:8]


def test_gate(data: dict[str, Tensor], subjects: dict[str, Subject]) -> None:
    s = subjects["B"]
    x = data["P_target"]
    net = initialize(WIDTH, torch.eye(32), x, s.base)
    q = sch.problem(s, x, data["P_retention_anchor"], s.target(x))
    assert sch.gate(q, net, net)[1] is net
    assert sch.gate(q, net, replace(net, blocks=net.blocks * float("nan")))[1] is net
    assert q.counts.abstentions == 2 and q.counts.nonfinite == 1
    out, _ = sch.run(q, net, sch.CYCLIC)
    drift = out(q.x[256:]) - s.initial(q.x[256:])
    expected = (
        (out(x) - s.target(x)).square().mean()
        + CFG["lambda_drift"] * drift.square().mean()
        + CFG["ridge"] * out.parts()[1].square().sum() / 2048
    )
    assert float(expected) == pytest.approx(q.loss(out), abs=1e-6)


def test_selection_and_rejection() -> None:
    from ..analysis import promote, summarize

    cells = [
        {
            **c,
            "relative_mse": 0.8,
            "synthesis_ms": 1,
            "synthesis_flops": 12,
            "inference_us": 5,
            "worst_drift": 0.1,
            "drift": 0.01,
            "nonfinite": 0,
            "relabel_error": 0.0,
        }
        for c in sch.matrix()
    ]
    assert promote(cells)["outcome"] == "no_qualifier"
    for c in cells:
        c["worst_drift"] = 0.01
    selected = promote(cells)["selected"]
    assert len(selected) == 3 and selected == promote(cells[::-1])["selected"]
    with pytest.raises(ValueError, match="validation"):
        summarize([{"subject": "train/A/0"}])


def test_no_fit_dependence(
    data: dict[str, Tensor], subjects: dict[str, Subject]
) -> None:
    from ..experiments import synthesize

    s = subjects["B"]
    permitted = {k: v for k, v in data.items() if k.startswith("P_")}
    for kind in KINDS:
        net, _ = synthesize(
            s, permitted, torch.eye(32), kind, sch.GREEDY, s.target(data["P_target"])
        )
        assert net.blocks.isfinite().all()


def test_reject_unknown_configuration() -> None:
    with pytest.raises(ValueError, match="Unknown chunking"):
        initialize("missing", torch.eye(32), torch.zeros(256, 32), None)
