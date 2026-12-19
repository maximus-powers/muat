"""Select a damped Gauss-Seidel trajectory separately for each requested edit."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from behavioral_algebra.pareto import NaturalStopMetrics

State = TypeVar("State")
Panel = tuple[str, ...]


@dataclass(frozen=True)
class Guard:
    """Use evaluate_natural_stop_rollouts on G_cal (prefer at least 128 rows)."""

    perplexity: float
    natural: NaturalStopMetrics

    def valid(self, count: int) -> bool:
        return (
            self.natural.count == count
            and 0 < self.perplexity < math.inf
            and 0 <= self.natural.eos_rate <= 1
            and 0 <= self.natural.repetition_rate <= 1
        )


@dataclass(frozen=True)
class SweepResult(Generic[State]):
    state: State
    k: int
    eta: float
    residual: float
    schedule: tuple[float, ...]


@dataclass(frozen=True)
class AdaptiveSweepController:
    eps_conv: float = 1e-3
    max_sweeps: int = 8
    max_ppl_ratio: float = 1.005
    max_rep_delta_pp: float = 0.0
    step_grid: tuple[float, ...] = (1.0, 0.7, 0.5, 0.25, 0.12, 0.06, 0.03)
    low_baseline_repetition_cutoff: float = 0.02
    low_baseline_max_repetition_delta: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_grid", tuple(self.step_grid))
        if (
            not self.step_grid
            or any(
                type(v) not in (float, int) or not 0 < v <= 1 for v in self.step_grid
            )
            or any(a <= b for a, b in zip(self.step_grid, self.step_grid[1:]))
            or not 0 <= self.low_baseline_repetition_cutoff <= 1
            or not 0 <= self.low_baseline_max_repetition_delta <= 1
            or type(self.max_sweeps) is not int
            or not 1 <= self.max_sweeps <= 8
            or not 0 <= self.eps_conv <= 1
            or not 1 <= self.max_ppl_ratio < math.inf
            or not 0 <= self.max_rep_delta_pp <= 100
        ):
            raise ValueError("Invalid sweep or retention limits")

    def _clean(self, base: Guard, trial: Guard) -> bool:
        a, b = base.natural, trial.natural
        # Calibrate this optional noise allowance on development rollouts.
        # The low-rate setting is a fraction, the general limit is in points.
        limit = self.max_rep_delta_pp / 100
        if a.repetition_rate < self.low_baseline_repetition_cutoff:
            limit = max(limit, self.low_baseline_max_repetition_delta)
        return (
            trial.valid(a.count)
            and trial.perplexity / base.perplexity <= self.max_ppl_ratio
            and b.repetition_rate - a.repetition_rate <= limit + 1e-14
            and 100 * abs(b.eos_rate - a.eos_rate) <= max(1.0, 100.0 / a.count) + 1e-12
        )

    def run(
        self,
        base: State,
        *,
        fit: Panel,
        p_select: Panel,
        g_cal: Panel,
        step: Callable[[State, Panel, float], State],
        residual: Callable[[State, Panel], float],
        guard: Callable[[State, Panel], Guard],
    ) -> SweepResult[State]:
        """Step must return a fresh state for a complete sweep on fit only.

        Retry from the same accepted state after a veto. A sweep with no
        improvement cannot displace the incumbent, including the identity.
        """
        ids = fit + p_select + g_cal
        if (
            not fit
            or not p_select
            or not g_cal
            or not all(ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(
                "Require disjoint, nonempty fit, selection and guard panels"
            )
        baseline = guard(base, g_cal)
        initial = residual(base, p_select)
        if not baseline.valid(len(g_cal)) or not 0 <= initial < math.inf:
            raise ValueError("Invalid identity measurements")
        best = SweepResult(base, 0, 0.0, initial, ())
        for k in range(1, self.max_sweeps + 1):
            if best.residual == 0:
                break
            for eta in self.step_grid:
                trial = step(best.state, fit, eta)
                if not self._clean(baseline, guard(trial, g_cal)):
                    continue
                value = residual(trial, p_select)
                if not 0 <= value < best.residual:
                    continue
                reduction = (best.residual - value) / best.residual
                best = SweepResult(trial, k, eta, value, (*best.schedule, eta))
                if reduction < self.eps_conv:
                    return best
                break
            else:
                break
        return best
