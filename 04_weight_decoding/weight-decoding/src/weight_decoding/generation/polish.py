"""Disjoint-panel variable projection after generation."""

from collections.abc import Callable, Sequence
from math import isfinite

import torch
from behavioral_algebra import hash_tensor_rows
from torch import Tensor

from ..coupled_varpro import varpro_basis

Panel = tuple[Tensor, Tensor]
Forward = Callable[[Tensor, Tensor], tuple[Tensor, Sequence[Tensor]]]


def _ridge(x: Tensor, residual: Tensor, ridge: float, rank: int | None) -> Tensor:
    if rank is not None:
        basis = varpro_basis(x, residual, rank, ridge)
        return basis @ (basis.T @ (x.T @ residual))
    gram = x.T @ x
    gram.diagonal().add_(ridge * len(x))
    update: Tensor = torch.linalg.solve(gram, x.T @ residual)
    return update


def _disjoint(*inputs: Tensor) -> None:
    seen: set[str] = set()
    for x in inputs:
        if (
            x.ndim < 1
            or not x.numel()
            or x.shape[1:] != inputs[0].shape[1:]
            or not x.isfinite().all()
        ):
            raise ValueError("Expected aligned finite probe inputs")
        rows = hash_tensor_rows(x.double())
        if not seen.isdisjoint(rows):
            raise ValueError("Encoder, fit and acceptance inputs must be disjoint")
        seen.update(rows)


@torch.no_grad()
def analytic_readout(
    weight: Tensor,
    hidden: Tensor,
    targets: Tensor,
    *,
    encoder_inputs: Tensor,
    fit_inputs: Tensor,
    penalty: float,
) -> Tensor:
    """Polish a frozen trunk's [output, hidden] head on new sequences.

    Supply hidden states and target logits with matching leading axes. Use
    an unnormalized sum of squared errors and a penalty on the correction.
    Return a new output map so tied input embeddings remain untouched.
    """
    _disjoint(encoder_inputs, fit_inputs)
    if (
        weight.ndim != 2
        or hidden.ndim < 2
        or len(hidden) != len(fit_inputs)
        or targets.shape != (*hidden.shape[:-1], weight.size(0))
        or hidden.size(-1) != weight.size(1)
        or not hidden.numel()
        or not weight.numel()
        or not all(t.isfinite().all() for t in (weight, hidden, targets))
        or not isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError(
            "Expected aligned hidden states, targets and a positive penalty"
        )
    x = hidden.flatten(0, -2).double()
    residual = targets.flatten(0, -2).double() - x @ weight.double().T
    if len(x) < x.size(1):
        gram = x @ x.T
        gram.diagonal().add_(penalty)
        delta: Tensor = x.T @ torch.linalg.solve(gram, residual)
    else:
        delta = _ridge(x, residual, penalty / len(x), None)
    return weight + delta.T.to(weight)


@torch.no_grad()
def polish_readouts(
    weights: Tensor,
    forward: Forward,
    fit: Panel,
    gate: Panel,
    *,
    sweeps: int,
    encoder_inputs: Tensor | None = None,
    ridges: Sequence[float] = (0.001, 0.01, 0.1, 1.0),
    rank: int | None = None,
) -> tuple[Tensor, list[float]]:
    """Update [block, input, output] readouts, keeping all other weights fixed.

    forward(inputs, readouts) returns predictions and one design per block.
    Recompute designs after every accepted update. Zero sweeps fits the last
    block only. Supply encoder_inputs to also check generation probes.
    Gate MSE selects each step, so report on separate test data.
    """
    if (
        weights.ndim != 3
        or not weights.numel()
        or sweeps < 0
        or not ridges
        or any(not isfinite(r) or r <= 0 for r in ridges)
    ):
        raise ValueError(
            "Expected readout matrices, nonnegative sweeps and positive ridges"
        )
    for x, y in (fit, gate):
        if (
            not x.numel()
            or y.ndim < 2
            or not y.numel()
            or len(x) != len(y)
            or y.size(-1) != weights.size(-1)
            or not x.isfinite().all()
            or not y.isfinite().all()
        ):
            raise ValueError("Expected nonempty aligned inputs and targets")
    if encoder_inputs is None:
        _disjoint(fit[0], gate[0])
    else:
        _disjoint(encoder_inputs, fit[0], gate[0])

    def evaluate(panel: Panel, w: Tensor) -> tuple[Tensor, Sequence[Tensor]]:
        prediction, designs = forward(panel[0], w)
        if prediction.shape != panel[1].shape or len(designs) != len(w):
            raise ValueError("Expected aligned predictions and one design per block")
        return panel[1] - prediction, designs

    def score(w: Tensor) -> float:
        return float(evaluate(gate, w)[0].double().square().mean())

    current = weights.clone()
    history = [score(current)]
    if not isfinite(history[0]):
        raise ValueError("Nonfinite initial loss")
    for i in list(range(len(weights))) * sweeps if sweeps else [len(weights) - 1]:
        residual, designs = evaluate(fit, current)
        if designs[i].shape != (*residual.shape[:-1], weights.size(1)):
            raise ValueError("Incompatible block design")
        x = designs[i].flatten(0, -2).double()
        y = residual.flatten(0, -2).double()
        best, winner = history[-1], current
        for ridge in ridges:
            trial = current.clone()
            trial[i] += _ridge(x, y, ridge, rank).to(weights)
            loss = score(trial)
            if loss < best:
                best, winner = loss, trial
        history.append(best)
        current = winner
    return current, history
