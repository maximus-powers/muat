"""Reduced-rank variable projection and coupled group refinement."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Fit:
    coefficients: Tensor
    steps: tuple[float, ...]
    ratios: tuple[float, ...]


def _solve(x: Tensor, y: Tensor, ridge: float) -> Tensor:
    gram = x.T @ x
    gram.diagonal().add_(ridge * len(x))
    result: Tensor = torch.linalg.solve(gram, x.T @ y)
    return result


def varpro_basis(x: Tensor, y: Tensor, rank: int, ridge: float) -> Tensor:
    """Eliminate linear outputs, then optimize the input span in ridge geometry."""
    if not 0 < rank <= x.size(1) or ridge <= 0 or len(x) != len(y):
        raise ValueError("Invalid dimensions or ridge")
    gram = x.T @ x
    gram.diagonal().add_(ridge * len(x))
    chol = torch.linalg.cholesky(gram)
    cross = torch.linalg.solve_triangular(chol, x.T @ y, upper=False)
    _, vectors = torch.linalg.eigh(cross @ cross.T)
    result: Tensor = torch.linalg.solve_triangular(
        chol.T, vectors[:, -rank:], upper=True
    )
    return result


def coupled_fit(
    blocks: Sequence[Tensor],
    target: Tensor,
    anchor_ratio: Callable[[Tensor], float],
    *,
    ridge: float = 0.001,
    cap: float = 1.01,
    passes: int = 2,
    correction: Tensor | None = None,
) -> Fit:
    """Joint solve then cyclic partial residual solves with exact anchor checks.

    The callback must evaluate absolute coefficients against the untouched
    receiver. Interpolate in a fixed input span so rank cannot grow on retry.
    """
    if not blocks or ridge <= 0 or cap < 1 or passes < 0:
        raise ValueError("Invalid trust region or block list")
    x = torch.cat(list(blocks), dim=1)
    y = target if correction is None else target + correction
    coef = x.new_zeros((x.size(1), y.size(1)))
    steps: list[float] = []
    ratios: list[float] = []

    def accept(candidate: Tensor) -> None:
        nonlocal coef
        for exponent in range(25):
            step = 0.5**exponent
            trial = coef.lerp(candidate, step)
            ratio = anchor_ratio(trial)
            if 0 < ratio <= cap:
                coef = trial
                steps.append(step)
                ratios.append(ratio)
                return
        # Restore the last feasible state before reporting an infeasible block.
        anchor_ratio(coef)
        raise RuntimeError("No feasible positive step in the anchor region")

    accept(_solve(x, y, ridge * (4 if passes else 1)))
    for _ in range(passes):
        start = 0
        for block in blocks:
            part = slice(start, start + block.size(1))
            residual = y - x @ coef + block @ coef[part]
            proposal = coef.clone()
            proposal[part] = _solve(block, residual, ridge)
            accept(proposal)
            start += block.size(1)
    return Fit(coef, tuple(steps), tuple(ratios))
