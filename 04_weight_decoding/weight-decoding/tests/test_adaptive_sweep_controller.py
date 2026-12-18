import json
from pathlib import Path

import pytest
from behavioral_algebra.pareto import NaturalStopMetrics, evaluate_natural_stop_rollouts
from weight_decoding.adaptive_sweep_controller import AdaptiveSweepController, Guard


def test_backoff_restores_best_and_preserves_splits() -> None:
    history: list[tuple[float, float]] = []
    cal = tuple(map(str, range(128)))

    def step(state: float, fit: tuple[str, ...], eta: float) -> float:
        assert fit == ("fit",)
        history.append((state, eta))
        return state + eta

    def residual(state: float, selection: tuple[str, ...]) -> float:
        assert selection == ("select",)
        return 2.0 - state

    def guard(state: float, panel: tuple[str, ...]) -> Guard:
        assert panel == cal
        if state == 1.0:
            return Guard(10.2, NaturalStopMetrics(128, 1.0, 0.0))
        if state == 0.7:
            return Guard(10.0, NaturalStopMetrics(128, 1.0, 0.001))
        if state > 0.25:
            return Guard(10.0, NaturalStopMetrics(128, 126 / 128, 0.0))
        return Guard(
            10.0, NaturalStopMetrics(128, 1.0 if state == 0 else 127 / 128, 0.0)
        )

    result = AdaptiveSweepController(step_grid=(1.0, 0.7, 0.5, 0.25)).run(
        0.0,
        fit=("fit",),
        p_select=("select",),
        g_cal=cal,
        step=step,
        residual=residual,
        guard=guard,
    )
    assert result.k == 1 and result.state == result.eta == 0.25
    assert history == [
        (base, eta) for base in (0.0, 0.25) for eta in (1.0, 0.7, 0.5, 0.25)
    ]
    with pytest.raises(ValueError, match="disjoint"):
        AdaptiveSweepController().run(
            0.0,
            fit=("fit",),
            p_select=("0",),
            g_cal=cal,
            step=step,
            residual=residual,
            guard=guard,
        )


@pytest.mark.parametrize(("eps", "expected"), [(0.2, 1), (0.0, 8)])
def test_stopping_and_discrete_tolerance(eps: float, expected: int) -> None:
    cal = tuple(map(str, range(64)))

    def guard(state: int, panel: tuple[str, ...]) -> Guard:
        rows = [[2, 0, 5, 5, 5, 5, 5]] * 63 + ([[3]] if state else [[0]])
        natural = evaluate_natural_stop_rollouts(rows, eos_token_id=0)
        return Guard(1.0, natural)

    result = AdaptiveSweepController(eps_conv=eps).run(
        0,
        fit=("fit",),
        p_select=("select",),
        g_cal=cal,
        step=lambda s, p, e: s + 1,
        residual=lambda s, p: 10.0 - s,
        guard=guard,
    )
    assert result.k == expected and result.schedule == (1.0,) * expected


def test_exact_identity_when_all_trials_fail() -> None:
    base = object()
    result = AdaptiveSweepController().run(
        base,
        fit=("f",),
        p_select=("s",),
        g_cal=("g",),
        step=lambda s, p, e: object(),
        residual=lambda s, p: float(s is base),
        guard=lambda s, p: Guard(
            1.0 if s is base else float("nan"), NaturalStopMetrics(1, 1.0, 0.0)
        ),
    )
    assert result.state is base and result.k == 0 and result.eta == 0.0


def test_sweep_config_limits_clean_trajectory() -> None:
    path = Path(__file__).parents[1] / "configs/adaptive_sweep_controller.json"
    settings = json.loads(path.read_text())
    budgets = settings.pop("ablate_max_sweeps")
    residuals = []
    for limit in budgets:
        result = AdaptiveSweepController(max_sweeps=limit, **settings).run(
            1.0,
            fit=("fit",),
            p_select=("selection",),
            g_cal=("guard",),
            step=lambda state, panel, eta: state * (1 - eta / 2),
            residual=lambda state, panel: state,
            guard=lambda state, panel: Guard(
                10.0, NaturalStopMetrics(len(panel), 1.0, 0.0)
            ),
        )
        assert result.schedule == (1.0,) * limit
        residuals.append(result.residual)
    assert residuals == [0.5, 1 / 16, 1 / 256]


@pytest.mark.parametrize(
    ("stock", "delta", "allowance", "accepted"),
    [
        (0.0064, 0.0008, 0.0015, True),
        (0.0064, 0.005, 0.0015, False),
        (0.0064, 0.0008, 0.0, False),
        (0.02, 0.0008, 0.0015, False),
    ],
)
def test_low_baseline_backoff(
    stock: float, delta: float, allowance: float, accepted: bool
) -> None:
    controller = AdaptiveSweepController(
        max_sweeps=1, low_baseline_max_repetition_delta=allowance
    )

    def guard(state: float, panel: tuple[str, ...]) -> Guard:
        drift = 0.0 if state == 0 else delta if state <= 0.12 else 0.005
        return Guard(10.0, NaturalStopMetrics(len(panel), 1.0, stock + drift))

    result = controller.run(
        0.0,
        fit=("fit",),
        p_select=("select",),
        g_cal=tuple(map(str, range(128))),
        step=lambda s, p, e: s + e,
        residual=lambda s, p: abs(0.12 - s),
        guard=guard,
    )
    assert result.schedule == ((0.12,) if accepted else ())


def test_invalid_damping_parameters() -> None:
    for grid in ((), (0.5, 0.5), (0.2, 0.5), (0.0,), (float("nan"),)):
        with pytest.raises(ValueError):
            AdaptiveSweepController(step_grid=grid)
    with pytest.raises(ValueError):
        AdaptiveSweepController(low_baseline_max_repetition_delta=-0.01)
