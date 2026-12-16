"""A group-preserving reindexing can destroy a coordinatewise weight mean."""

import torch
from weight_decoding.from_scratch_heads import GRAPHS, student


def witness() -> dict[str, float]:
    gen = torch.Generator().manual_seed(20261215)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    graph = "Conv4-Plain"
    weights = {}
    for i, op in enumerate(GRAPHS[graph]):
        n = op.source * op.kernel**2
        kernel = rand(op.target, n) / n**0.5
        if i == 0:
            kernel[1::2] = -kernel[::2]
        weights[str(i)] = torch.cat(
            (
                kernel.flatten(),
                torch.ones(op.target, dtype=torch.double),
                torch.zeros(op.target, dtype=torch.double),
            )
        ).unsqueeze(0)
    weights["head"] = rand(1, 10, 65)
    weights["head"][:, :, -1] = 0
    permuted = {k: v.clone() for k, v in weights.items()}
    perm = torch.arange(32).reshape(-1, 2).flip(1).flatten()
    permuted["0"][:, :864] = weights["0"][:, :864].reshape(32, 27)[perm].flatten()
    permuted["1"][:, :13824] = (
        weights["1"][:, :13824].reshape(48, 32, 9)[:, perm].flatten()
    )
    images = rand(1, 24, 3, 16, 16)
    y = student(images, graph, weights)
    z = student(images, graph, permuted)
    midpoint = student(
        images, graph, {k: (v + permuted[k]) / 2 for k, v in weights.items()}
    )
    error = float((y - z).abs().max())
    if (
        not error <= 1e-6
        or not float(midpoint.abs().max()) <= 1e-9
        or not float(y.std()) > 1e-3
    ):
        raise ArithmeticError("The gauge witness failed")
    return {
        "max_logit_error": error,
        "original_std": float(y.std()),
        "midpoint_std": float(midpoint.std()),
    }
