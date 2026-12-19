"""Nested rankings of patches to a local behavioral response."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor


def sigmoid_topk(scores: Tensor, k: int, temperature: float = 1.0) -> Tensor:
    """Solve the mass constraint and differentiate its implicit threshold."""
    if (
        scores.ndim != 1
        or not scores.is_floating_point()
        or not scores.numel()
        or type(k) is not int
        or not 0 <= k <= len(scores)
        or not math.isfinite(temperature)
        or temperature <= 0
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Invalid scores, budget or temperature")
    if k in (0, len(scores)):
        return scores * 0 + float(k > 0)
    with torch.no_grad():
        anchor = scores.topk(k).values[-1].double()
        z = (scores.double() - anchor) / temperature
        # At the kth logit, +/- log(2N) brackets the root on the
        # high side. Use the next logit for the low side across large gaps.
        radius = math.log(2 * len(z))
        lo, hi = z.topk(k + 1).values[-1] - radius, z.new_tensor(radius)
        for _ in range(64):
            mid = (lo + hi) / 2
            above = (z - mid).sigmoid().sum() > k
            lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
        tau = (lo + hi) / 2
    # One Newton correction at the solved root supplies d tau / d score.
    logits = (scores.double() - anchor) / temperature - tau
    mask = logits.sigmoid()
    slope = (mask * (1 - mask)).sum().detach()
    correction = (mask.sum() - k) / slope.clamp_min(torch.finfo(mask.dtype).eps)
    return (logits - correction).sigmoid().to(scores)


@dataclass(frozen=True)
class CircuitRanking:
    order: tuple[int, ...]
    circuits: dict[int, tuple[int, ...]]
    sampled_budgets: tuple[int, ...]
    matrix_flops: int
    elapsed_seconds: float

    @property
    def steps(self) -> int:
        return len(self.sampled_budgets)

    def is_nested(self) -> bool:
        return len(set(self.order)) == len(self.order) and all(
            len(ids) == k and ids == self.order[:k] for k, ids in self.circuits.items()
        )


def _eliminate(start: int, delta: Tensor, gram: Tensor) -> Iterator[tuple[float, int]]:
    """Eliminate the cheapest constraint and compensate surviving coordinates."""
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    ids = list(range(start, start + len(delta)))
    while ids:
        cost = delta.square() / (2 * inverse.diagonal())
        j = int(cost.argmin())
        yield float(cost[j]), ids.pop(j)
        keep = torch.arange(len(delta), device=delta.device) != j
        column = inverse[keep, j]
        ratio = column / inverse[j, j]
        delta = delta[keep] - ratio * delta[j]
        inverse = inverse[keep][:, keep] - torch.outer(ratio, column)


def _obs(
    delta: Tensor, jac: Tensor, damping: float, block: int
) -> tuple[list[int], int]:
    n, rows = len(delta), len(jac)
    if block == 1:
        norm = torch.linalg.vector_norm(jac, dim=0, dtype=torch.float64)
        cost = delta.square() * (norm.square() + damping) / 2
        return list(reversed(cost.argsort(stable=True).tolist())), 2 * rows * n
    # Costs need not increase within a block. Only its next candidate may
    # enter the heap, and other blocks remain unchanged after a deletion.
    streams: list[Iterator[tuple[float, int]]] = []
    queue: list[tuple[float, int, int]] = []
    flops = 0
    for start in range(0, n, block):
        part = jac[:, start : start + block]
        gram = delta.new_zeros((part.size(1), part.size(1)))
        for chunk in torch.split(part, n):
            values = chunk.double()
            gram.addmm_(values.T, values)
        gram.diagonal().add_(damping)
        stream = _eliminate(start, delta[start : start + block], gram)
        heapq.heappush(queue, (*next(stream), len(streams)))
        streams.append(stream)
        d = len(gram)
        flops += 2 * rows * d**2 + d**3 + (d - 1) * d * (2 * d - 1) // 3
    removed = []
    while queue:
        _, index, i = heapq.heappop(queue)
        removed.append(index)
        item = next(streams[i], None)
        if item is not None:
            heapq.heappush(queue, (*item, i))
    return removed[::-1], flops


class SecondOrderMatryoshkaCircuitAttributor:
    """Rank a vector of deltas using training response derivatives.

    block_size=1 uses diagonal curvature. None requests dense elimination.
    matrix_flops counts dense products (two per multiply-add), with leading
    factorization costs for OBS. Elementwise work and external losses are
    excluded. Both learned arms build and apply equally shaped metrics.
    """

    def __init__(
        self,
        method: str = "obs_cholesky_matryoshka",
        *,
        damping: float = 1e-3,
        block_size: int | None = None,
        seed: int = 0,
        steps: int = 100,
        temperature: float = 1.0,
        learning_rate: float = 0.1,
    ) -> None:
        if (
            method
            not in {
                "obs_cholesky_matryoshka",
                "magnitude",
                "first_order_grad_act",
                "random_nested",
                "matryoshka_sigmoid_topk",
                "jacobian_preconditioned_matryoshka",
            }
            or (
                block_size is not None
                and (type(block_size) is not int or block_size < 1)
            )
            or type(steps) is not int
            or steps < 1
            or any(
                not math.isfinite(v) or v <= 0
                for v in (damping, temperature, learning_rate)
            )
        ):
            raise ValueError("Invalid method, block size or optimization settings")
        self.method, self.damping, self.block_size = method, damping, block_size
        self.seed, self.steps = seed, steps
        self.temperature, self.learning_rate = temperature, learning_rate

    def fit(
        self,
        delta: Tensor,
        jacobian: Tensor,
        budgets: Sequence[int],
        *,
        split: str,
        probabilities: Tensor | None = None,
        gradient: Tensor | None = None,
        loss: Callable[[Tensor], Tensor] | None = None,
    ) -> CircuitRanking:
        """An optional train loss receives the differentiable mask itself."""
        if split != "train":
            raise ValueError("Attribution requires train data")
        n = delta.numel()
        ks = tuple(budgets)
        if (
            not ks
            or any(type(k) is not int or not 0 <= k <= n for k in ks)
            or tuple(sorted(set(ks))) != ks
            or delta.shape != (n,)
            or jacobian.ndim != 2
            or jacobian.size(1) != n
            or not jacobian.numel()
            or delta.device != jacobian.device
            or any(
                not t.is_floating_point() or not torch.isfinite(t).all()
                for t in (delta, *torch.split(jacobian, self.block_size or n))
            )
        ):
            raise ValueError("Expected finite training tensors and increasing budgets")
        if delta.is_cuda:
            torch.cuda.synchronize(delta.device)
        start = perf_counter()
        x, j = delta.detach(), jacobian.detach()
        rng = torch.Generator().manual_seed(self.seed)
        sampled: tuple[int, ...] = ()
        flops = 0
        order: list[int]
        if self.method == "obs_cholesky_matryoshka":
            order, flops = _obs(x.double(), j, self.damping, self.block_size or n)
        elif self.method == "random_nested":
            order = torch.randperm(n, generator=rng).tolist()
        else:
            if self.method == "magnitude":
                scores = x.abs()
            elif self.method == "first_order_grad_act":
                grad = j.mean(0) if gradient is None else gradient.detach()
                if (
                    not grad.is_floating_point()
                    or grad.shape != x.shape
                    or grad.device != x.device
                    or not torch.isfinite(grad).all()
                ):
                    raise ValueError("Invalid first derivative")
                scores = (grad * x).abs()
            else:
                p = (
                    torch.ones(len(ks))
                    if probabilities is None
                    else probabilities.detach().cpu().double()
                )
                if (
                    p.shape != (len(ks),)
                    or not torch.isfinite(p).all()
                    or (p < 0).any()
                    or not p.sum() > 0
                ):
                    raise ValueError("Invalid budget distribution")
                sampled = tuple(
                    ks[i]
                    for i in torch.multinomial(
                        p, self.steps, True, generator=rng
                    ).tolist()
                )
                scores, flops = self._learn(x, j, sampled, loss)
            order = scores.argsort(descending=True, stable=True).tolist()
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        result = CircuitRanking(
            tuple(order),
            {k: tuple(order[:k]) for k in ks},
            sampled,
            flops,
            perf_counter() - start,
        )
        if not result.is_nested():
            raise RuntimeError("Invalid circuit prefixes")
        return result

    def _learn(
        self,
        x: Tensor,
        j: Tensor,
        sampled: tuple[int, ...],
        loss: Callable[[Tensor], Tensor] | None,
    ) -> tuple[Tensor, int]:
        metrics = []
        flops = 0
        for part in torch.split(j, self.block_size or len(x), dim=1):
            # R from QR of [J; sqrt(lambda) I] satisfies R.T R = H.
            # Its inverse gives the OBS metric independently of row gauge.
            d = part.size(1)
            eye = torch.eye(d, device=x.device, dtype=torch.float64)
            augmented = torch.cat((part.double(), math.sqrt(self.damping) * eye))
            r = torch.linalg.qr(augmented, mode="r").R
            r = r * r.diagonal().sign()[:, None]
            inverse = torch.cholesky_inverse(r, upper=True)
            metrics.append(
                (
                    inverse
                    if self.method == "jacobian_preconditioned_matryoshka"
                    else eye
                ).to(x)
            )
            flops += 2 * len(augmented) * d**2 + 2 * len(sampled) * d**2
        scores = torch.zeros_like(x, requires_grad=True)
        for k in sampled:
            mask = sigmoid_topk(scores, k, self.temperature)
            if loss is None:
                residual = j @ ((1 - mask) * x).to(j)
                objective = residual.square().mean() / 2
                flops += 4 * j.numel()
            else:
                objective = loss(mask)
            if objective.ndim != 0 or not torch.isfinite(objective):
                raise ValueError("Expected a finite scalar training loss")
            (grad,) = torch.autograd.grad(objective, scores)
            with torch.no_grad():
                updates = [
                    m @ g
                    for m, g in zip(
                        metrics,
                        torch.split(grad, self.block_size or len(x)),
                        strict=True,
                    )
                ]
                scores.sub_(torch.cat(updates), alpha=self.learning_rate)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite learned ranking")
        return scores.detach(), flops
