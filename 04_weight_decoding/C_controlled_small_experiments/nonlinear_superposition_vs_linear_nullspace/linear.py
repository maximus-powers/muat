"""Constrained variable projection in a Fisher-to-background basis."""

import torch
from torch import Tensor
from weight_decoding.gsvd_subspaces import gsvd, second_moment  # type: ignore[import-untyped]
from blocks import H, PROBES, features, unpack

RANKS = (1, 2, 4, 8, 16, 32, H)


def edits(base: Tensor, p: Tensor, target: Tensor, clean: Tensor) -> dict[int, Tensor]:
    h, z, down, _ = features(base.double(), p.double())
    residual = target.double() - (h + z @ down)
    background, task = z.chunk(2)
    anchor: Tensor = second_moment([background])
    fisher = second_moment([task])
    basis: Tensor = gsvd(fisher, anchor, H, 1e-4).directions
    # Cap empirical background change at the generator's probe drift.
    cap = (clean.double() - (h + z @ down))[: PROBES // 2].square().mean()
    result = {}
    for rank in RANKS:
        u = basis[:, :rank]
        design = z @ u
        gram: Tensor = second_moment([design]) + 1e-3 * (u.T @ u)
        metric = u.T @ anchor @ u
        cross = design.T @ residual / PROBES

        def solve(penalty: float) -> Tensor:
            solution: Tensor = torch.linalg.solve(gram + penalty * metric, cross)
            return solution

        def drift(c: Tensor) -> Tensor:
            return (background @ u @ c).square().mean()

        coef = solve(0)
        if cap == 0:
            coef.zero_()
        elif drift(coef) > cap:
            low, high = 0.0, 1.0
            while drift(solve(high)) > cap:
                high *= 2
            for _ in range(40):
                mid = (low + high) / 2
                if drift(solve(mid)) > cap:
                    low = mid
                else:
                    high = mid
            coef = solve(high)
        w = base.double().clone()
        unpack(w)[6].add_(u @ coef)
        result[rank] = w.float()
    return result
