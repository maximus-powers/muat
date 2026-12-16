"""Matched independent perturbations of clean teacher logits."""

import torch
from behavioral_refinement import compile_orbit_denoised_target
from torch import Tensor

from .models import Teacher, predict
from .tasks import CFG, Data


def estimate(table: Tensor) -> Tensor:
    return compile_orbit_denoised_target(table.flatten(2)).reshape(-1, 4, 64)


def denoise(data: Data, model: Teacher, seed: int) -> dict[str, object]:
    clean = torch.stack([predict(model, p) for p in data.probes], dim=1)
    repeat = torch.stack([predict(model, data.probes[0]) for _ in range(4)], dim=1)
    target = clean.mean(1)
    rng = torch.Generator(device=data.device).manual_seed(CFG["C"]["noise_seed"] + seed)
    rows = {}
    for sigma in CFG["C"]["sigmas"]:
        samples = []
        for _ in range(CFG["C"]["trials"]):
            noise = torch.randn(clean.shape, device=data.device, generator=rng) * sigma
            controls = [
                repeat[:, 0] + noise[:, 0],
                estimate(repeat + noise),
                estimate(clean + noise),
            ]
            samples.append(
                torch.stack([(p - target).square().mean() for p in controls])
            )
        values = torch.stack(samples)
        rows[str(sigma)] = {
            "mean_logit_mse": values.mean(0).tolist(),
            "trial_sd": values.std(0).tolist(),
        }
    return {
        "methods": ["single", "repeat", "orbit"],
        "calls": [256, 1024, 1024],
        "rows": rows,
    }
