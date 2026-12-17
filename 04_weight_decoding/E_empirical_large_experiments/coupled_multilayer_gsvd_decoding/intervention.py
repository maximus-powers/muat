"""Study-specific compilation on open probes. No benchmark labels enter the fit."""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from cross_family_llm_synthesis.compile_transfer import ridge
else:
    from compile_transfer import ridge

DONORS = ("large",)


def directions(x: Tensor, n: int, end: int) -> Tensor:
    basis = torch.linalg.qr(torch.cat((x[:n], x[end:])).T).Q
    probe = x[:n] @ basis
    cov = x[end:] @ basis
    gram = cov.T @ cov
    gram.diagonal().add_(0.05 * gram.diagonal().mean() + 1e-6)
    white = torch.linalg.inv(torch.linalg.cholesky(gram)).T
    _, _, vt = torch.linalg.svd(probe @ white, full_matrices=False)
    span: Tensor = basis @ white @ vt[:8].T
    return span


def target(
    x: Tensor, z: Tensor, teachers: list[Tensor], fit: list[str], report: dict[str, Any]
) -> Tensor:
    n = len(fit)
    basis = directions(x, n, len(teachers[0]))
    return basis @ ridge(x[:n] @ basis, 0.25 * (teachers[0][:n] - z[:n]))


def couple(
    sites: list[Any],
    taps: list[Tensor],
    x: Tensor,
    z: Tensor,
    teacher: Tensor,
    ids: list[int],
    model: Any,
    n: int,
) -> Tensor:
    bases = [directions(t, n, len(teacher)) for t in taps + [x]]
    design = torch.cat(
        [t[:n] @ b for t, b in zip(taps + [x], bases, strict=True)], dim=1
    )
    blocks = ridge(design, 0.25 * (teacher[:n] - z[:n])).chunk(len(bases), dim=0)
    head = model.get_output_embeddings().weight[ids].cpu().double()
    inverse = ridge(head, torch.eye(len(ids), dtype=torch.float64))
    for site, b, block in zip(sites, bases[:-1], blocks[:-1], strict=True):
        update = inverse @ block.T @ b.T
        site.weight.add_(update.to(site.weight))
    return bases[-1] @ blocks[-1]


MULTILAYER = True
