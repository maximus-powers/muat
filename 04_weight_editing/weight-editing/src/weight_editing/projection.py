"""Covariance projectors and matched-rank controls for weight edits."""

import time
from typing import Protocol

import torch


class SpectralSetting(Protocol):
    gamma: float | None
    power: float


class SvdTimer(Protocol):
    svd_sec: float


def project(
    cov: torch.Tensor,
    threshold: float,
    setting: SpectralSetting | None = None,
    timer: SvdTimer | None = None,
) -> tuple[torch.Tensor, int | float]:
    """Return the covariance projector and its retained or effective rank."""
    if timer is not None:
        start = clock(cov.device)
    u, s, _ = torch.linalg.svd(cov, full_matrices=False)
    if timer is not None:
        timer.svd_sec += clock(cov.device) - start
    if setting and setting.gamma is not None:
        scale = (1 + (s / setting.gamma).pow(setting.power)).reciprocal()
        return (u * scale) @ u.T, scale.sum().item()
    basis = u[:, s < threshold]
    return basis @ basis.T, basis.shape[1]


def random_project(
    size: int, rank: int, seed: int, device: torch.device | str
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(size, rank, generator=generator, device=device)
    q = torch.linalg.qr(x, mode="reduced").Q
    return q @ q.T


def leakage(p: torch.Tensor, cov: torch.Tensor) -> float:
    return ((p * cov.T).sum() / cov.trace()).item()


def clock(device: torch.device | str) -> float:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()
