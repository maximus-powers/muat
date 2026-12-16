"""All estimators in this module see only public probe coordinates and responses."""

import torch
from behavioral_fingerprinting.active import logdet_panel
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.generation import GraphTokenHypernet, analytic_readout  # type: ignore[import-untyped]

from meters import OUTPUTS, WIDTHS, D, queries, spectrum

TOL = 0.35
FIT = slice(128, 384)
TEST = slice(384, 576)


def new_net() -> GraphTokenHypernet:
    return GraphTokenHypernet(
        D + OUTPUTS, layers=1, chunks=1, rows=max(WIDTHS), columns=D, width=48
    ).double()


def normalize(y: Tensor) -> Tensor:
    return (y - y[..., FIT, :].mean(-2, keepdim=True)) / y[..., FIT, :].std(
        dim=(-2, -1), keepdim=True
    ).clamp_min(1e-8)


def design(x: Tensor, w: Tensor) -> Tensor:
    return 4 * F.silu(x @ w.transpose(-2, -1) * 0.5)


def train_prior(outputs: Tensor) -> tuple[list[int], GraphTokenHypernet]:
    torch.manual_seed(8321)
    x = queries()
    y = normalize(outputs)
    panel = logdet_panel(y[:, :128].transpose(0, 1), 64)
    net = new_net()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    tokens = torch.cat([x[panel].expand(len(y), -1, -1), y[:, panel]], -1)
    # Fit-only meta-objective. No use of the fresh evaluation queries.
    for step in range(120):
        width = WIDTHS[step % len(WIDTHS)]
        w = net(tokens)[:, 0, 0, :width]
        h = design(x[FIT], w)
        a = h[:, :192]
        beta = torch.linalg.solve(a.mT @ a + torch.eye(width), a.mT @ y[:, 128:320])
        loss = (h[:, 192:] @ beta - y[:, 320:384]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return panel, net.eval()


@torch.no_grad()
def black(
    y: Tensor, flips: Tensor, panel: list[int], net: GraphTokenHypernet
) -> dict[str, object]:
    x = queries()
    jac = ((y[panel, None] - flips[panel]) * x[panel, :, None] * 0.5).flatten(1)
    rank, _ = spectrum(jac)
    sig = torch.linalg.svdvals(jac - jac.mean(0))
    eps_rank = float((sig > 0.05 * sig[0]).sum())
    y = normalize(y)
    y = y - y[FIT].mean(0)
    scale = y[FIT].square().mean().sqrt().clamp_min(1e-9)
    y = y / scale
    tokens = torch.cat([x[panel], y[panel]], 1)
    weights = net(tokens[None])[0, 0, 0]

    def error(h: Tensor) -> float:
        start = torch.zeros(OUTPUTS, h.size(1), dtype=torch.double)
        read = analytic_readout(
            start,
            h[FIT],
            y[FIT],
            encoder_inputs=x[panel],
            fit_inputs=x[FIT],
            penalty=1.0,
        )
        return float((h[TEST] @ read.T - y[TEST]).square().mean())

    curve = [error(design(x, w)) for w in (weights[:k] for k in WIDTHS)]
    clean = curve[WIDTHS.index(D)]
    # Nullspace of four protected anchors. The retained neural base is the
    # fit-learned prior trunk, with only its readout adapted.
    protect = x[panel[:4]]
    null = torch.eye(D) - torch.linalg.pinv(protect) @ protect
    linear = error(x @ null)
    retained = error(design(x, net.prior[0, 0, :D]))
    ratio = next((k / D for k, e in zip(WIDTHS, curve, strict=True) if e <= TOL), None)
    return {
        "jac": [rank / D, eps_rank / D],
        "gaps": [linear - clean, retained - clean, clean],
        "compression": [ratio if ratio is not None else 2.0, float(ratio is None)],
        "curve": curve,
        "linear": linear,
        "retained": retained,
        "oracle": 0.0,
    }
