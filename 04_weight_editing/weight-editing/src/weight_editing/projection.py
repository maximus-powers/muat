"""Covariance projectors and matched-rank controls for weight edits."""

import time

import torch

def project(cov, threshold, setting=None, timer=None):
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


def random_project(size, rank, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(size, rank, generator=generator, device=device)
    q = torch.linalg.qr(x, mode="reduced").Q
    return q @ q.T


def leakage(p, cov):
    return ((p * cov.T).sum() / cov.trace()).item()


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()
