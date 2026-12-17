"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge

DONORS = ("large",)


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    from torch.nn.functional import normalize

    n = len(fit)
    end = len(teachers[0])
    residual = teachers[0] - z[:end]
    centers = normalize(x[:n].reshape(4, -1, x.shape[1]).mean(1))
    scores = normalize(x[:n]) @ centers.T
    gates = (scores - (normalize(x[end:]) @ centers.T).amax(0)).relu()
    blocks = [
        ridge(
            x[:n], residual[:n] * gates[:, i, None] / gates[:, i].max().clamp_min(1e-6)
        )
        for i in range(4)
    ]
    beam: list[tuple[float, tuple[int, ...], Tensor]] = [
        (0.0, (), torch.zeros_like(blocks[0]))
    ]
    for _ in range(2):
        candidates = []
        for _, path, edit in beam:
            for j, block in enumerate(blocks):
                if j not in path:
                    proposal = edit + 0.25 * block
                    loss = float((x[n:end] @ proposal - residual[n:]).square().mean())
                    candidates.append((loss, path + (j,), proposal))
        beam = sorted(candidates, key=lambda p: p[0])[:2]
    report["blocks"] = list(beam[0][1])
    return beam[0][2]


MULTILAYER = False
