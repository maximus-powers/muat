"""Denoise panel and prompt codes and predict the next checkpoint."""

import math

import torch
from torch import Tensor, nn


def _seed_mean(x: Tensor, seeds: int) -> Tensor:
    grouped = x.reshape(-1, seeds, *x.shape[1:])
    return grouped.mean(1).repeat_interleave(seeds, 0)


class TrajectoryDenoiser(nn.Module):
    """Condition local [query, donor, step, choice] logits on a global panel.

    The panel has shape [donor, step, feature]. Keep seed replicas contiguous
    within each family. Fit on three checkpoints and forecast from two.
    """

    def __init__(
        self, features: int, choices: int, *, rank: int = 8, panel_rank: int = 12
    ) -> None:
        super().__init__()
        if min(features, choices, rank, panel_rank) < 1:
            raise ValueError("All dimensions must be positive")
        self.encoder = nn.Sequential(
            nn.Linear(features, 4 * panel_rank),
            nn.Tanh(),
            nn.Linear(4 * panel_rank, panel_rank),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(panel_rank, 4 * panel_rank),
            nn.GELU(),
            nn.Linear(4 * panel_rank, features),
        )
        self.local = nn.Sequential(
            nn.Linear(choices + panel_rank, 2 * rank),
            nn.Tanh(),
            nn.Linear(2 * rank, rank),
        )
        self.readout = nn.Sequential(
            nn.Linear(rank, 3 * rank), nn.GELU(), nn.Linear(3 * rank, choices)
        )
        self.dynamics = nn.Sequential(
            nn.Linear(2 * rank, 3 * rank), nn.Tanh(), nn.Linear(3 * rank, rank)
        )

    def _codes(self, panel: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        if (
            panel.ndim != 3
            or x.ndim != 4
            or panel.shape[:2] != x.shape[1:3]
            or not x.numel()
        ):
            raise ValueError("Expected matching donor and checkpoint axes")
        global_code: Tensor = self.encoder(panel)
        local: Tensor = self.local(
            torch.cat((x, global_code.expand(len(x), -1, -1, -1)), -1)
        )
        return global_code, local

    def _step(self, z: Tensor) -> Tensor:
        early, mid = z.unbind(2)
        update: Tensor = self.dynamics(torch.cat((early, mid), -1))
        return mid + update

    def forward(self, panel: Tensor, x: Tensor) -> Tensor:
        """Reconstruct denoised local logits at each supplied checkpoint."""
        result: Tensor = self.readout(self._codes(panel, x)[1])
        return result

    def forecast(self, panel: Tensor, x: Tensor) -> Tensor:
        if panel.ndim != 3 or panel.size(1) != 2:
            raise ValueError("Forecast requires only early and middle checkpoints")
        result: Tensor = self.readout(self._step(self._codes(panel, x)[1]))
        return result

    def loss(
        self, panel: Tensor, x: Tensor, *, seeds: int, noise: float = 0.1
    ) -> Tensor:
        """Train reconstruction against seed means and dynamics against late logits."""
        if (
            panel.ndim != 3
            or panel.size(1) != 3
            or seeds < 1
            or len(panel) % seeds
            or not math.isfinite(noise)
            or noise < 0
        ):
            raise ValueError(
                "Expected three steps, complete seed groups and finite noise"
            )
        code, z = self._codes(
            panel + noise * torch.randn_like(panel), x + noise * torch.randn_like(x)
        )
        forecast = self._step(z[:, :, :2])
        target = _seed_mean(x.transpose(0, 1), seeds).transpose(0, 1)
        global_pred: Tensor = self.decoder(code)
        local_pred: Tensor = self.readout(z)
        late: Tensor = self.readout(forecast)
        return (
            (global_pred - _seed_mean(panel, seeds)).square().mean()
            + (local_pred - target).square().mean()
            + (late - x[:, :, 2]).square().mean()
            + 0.2 * (forecast - z[:, :, 2].detach()).square().mean()
        )
