"""Out-of-sample capability prediction from weights or behavior.

Every feature family is scored with the same ridge budget: identical
standardisation, identical regularisation grid and identical
leave-one-lineage-group-out selection on the training split. Held-out
checkpoints are only used for the final report.

Feature families:

* `train_mean`: predicts the training mean.
* `weight_norm_metadata`: per-tensor relative delta norms plus dtype and
  interface one-hots.
* `weight_statistics`: per-tensor moments and quantiles of `W` and `delta`
  (Unterthiner et al., 2020).
* `probex`: learned probes on one weight matrix (Horwitz et al., 2025).
* `behavioral`: anchor-centred probe coordinates.
* `behavioral_qr`: the `r` probe coordinates chosen by pivoted QR.
* `hybrid`: `behavioral_qr` concatenated with `weight_norm_metadata`.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .stats import regression_report

RIDGE_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def tensor_statistics(w: torch.Tensor, delta: torch.Tensor) -> list[float]:
    """Moments and quantiles of one tensor and its delta."""
    feats: list[float] = []
    for x in (w.float().reshape(-1), delta.float().reshape(-1)):
        sample = x if x.numel() <= 1_000_000 else x[:: x.numel() // 1_000_000]
        q = torch.quantile(sample, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
        feats += [float(x.mean()), float(x.std()), *map(float, q)]
    return feats


def _standardise(x_tr: torch.Tensor, x_te: torch.Tensor):
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-12)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def ridge_fit_predict(
    x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, lam: float
) -> torch.Tensor:
    """Ridge with intercept on standardised features (dual form)."""
    x_tr = x_tr.to(torch.float64)
    x_te = x_te.to(torch.float64)
    y_tr = y_tr.to(torch.float64)
    if x_tr.shape[1] == 0:
        return torch.full((x_te.shape[0],), float(y_tr.mean()), dtype=torch.float64)
    xs_tr, xs_te = _standardise(x_tr, x_te)
    y_mu = y_tr.mean()
    kern = xs_tr @ xs_tr.T + lam * torch.eye(xs_tr.shape[0], dtype=torch.float64)
    coef = xs_tr.T @ torch.linalg.solve(kern, y_tr - y_mu)
    return xs_te @ coef + y_mu


def select_lambda(
    x: torch.Tensor, y: torch.Tensor, groups: Sequence[str], grid=RIDGE_GRID
) -> float:
    """Leave-one-group-out MSE over the shared grid; ties pick larger lambda."""
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        return max(grid)
    best = (float("inf"), 0.0)
    for lam in grid:
        err = 0.0
        for g in uniq:
            te = [i for i, gi in enumerate(groups) if gi == g]
            tr = [i for i, gi in enumerate(groups) if gi != g]
            pred = ridge_fit_predict(x[tr], y[tr], x[te], lam)
            err += float(((pred - y[te].double()) ** 2).sum())
        if err < best[0] - 1e-12 or (abs(err - best[0]) <= 1e-12 and lam > best[1]):
            best = (err, lam)
    return best[1]


def evaluate_family(
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: list[int],
    test_idx: list[int],
    groups: Sequence[str],
) -> dict[str, float]:
    """Select lambda on train by group CV, refit, report on held-out rows."""
    tr_groups = [groups[i] for i in train_idx]
    lam = select_lambda(x[train_idx], y[train_idx], tr_groups)
    pred = ridge_fit_predict(x[train_idx], y[train_idx], x[test_idx], lam)
    rep = regression_report(y[test_idx].double().tolist(), pred.tolist())
    rep["lambda"] = lam
    return rep


class ProbeX(nn.Module):
    """Single-layer weight probe: `head(relu(V^T (W U)))` with learned `U`."""

    def __init__(self, d_out: int, d_in: int, n_probes: int = 16, hidden: int = 32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.U = nn.Parameter(torch.randn(d_in, n_probes, generator=g) / d_in**0.5)
        self.V = nn.Parameter(torch.randn(d_out, hidden, generator=g) / d_out**0.5)
        self.head = nn.Linear(hidden * n_probes, 1)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        """`w`: `[n, d_out, d_in]` -> `[n]`."""
        z = torch.einsum("noi,ip->nop", w.float(), self.U)
        h = torch.relu(torch.einsum("nop,oh->nhp", z, self.V))
        return self.head(h.reshape(h.shape[0], -1)).squeeze(-1)


def fit_probex(
    w_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    weight_decay: float = 1e-2,
    steps: int = 500,
    lr: float = 1e-3,
) -> ProbeX:
    """Train ProbeX on training rows only; targets are standardised."""
    model = ProbeX(w_train.shape[1], w_train.shape[2]).to(w_train.device)
    y = y_train.to(device=w_train.device, dtype=torch.float32)
    mu, sd = y.mean(), y.std().clamp_min(1e-8)
    target = (y - mu) / sd
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(w_train) - target) ** 2).mean()
        loss.backward()
        opt.step()
    model.register_buffer("y_mu", mu.detach())
    model.register_buffer("y_sd", sd.detach())
    return model


@torch.no_grad()
def predict_probex(model: ProbeX, w: torch.Tensor) -> torch.Tensor:
    return model(w) * model.y_sd + model.y_mu


def evaluate_probex(
    w_stack: torch.Tensor,
    y: torch.Tensor,
    train_idx: list[int],
    test_idx: list[int],
    groups: Sequence[str],
) -> dict[str, float]:
    """ProbeX with weight decay chosen by the same group CV as ridge."""
    tr_groups = [groups[i] for i in train_idx]
    uniq = sorted(set(tr_groups))
    best = (float("inf"), RIDGE_GRID[0])
    for wd in RIDGE_GRID:
        err = 0.0
        for g in uniq if len(uniq) > 1 else []:
            te = [train_idx[i] for i, gi in enumerate(tr_groups) if gi == g]
            tr = [train_idx[i] for i, gi in enumerate(tr_groups) if gi != g]
            m = fit_probex(w_stack[tr], y[tr], weight_decay=wd)
            pred = predict_probex(m, w_stack[te]).cpu()
            err += float(((pred - y[te].float().cpu()) ** 2).sum())
        if err < best[0]:
            best = (err, wd)
    model = fit_probex(w_stack[train_idx], y[train_idx], weight_decay=best[1])
    pred = predict_probex(model, w_stack[test_idx]).cpu()
    rep = regression_report(y[test_idx].double().tolist(), pred.double().tolist())
    rep["weight_decay"] = best[1]
    return rep
