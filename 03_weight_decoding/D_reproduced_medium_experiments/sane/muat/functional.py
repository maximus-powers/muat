"""Training-only calibration and functional objectives for SANE."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from weight_decoding import (
    TrainOnlyBehavioralCodeProjector,
    classifier_head_functional_kl_loss,
    functional_kl_distillation_loss,
)
from weight_decoding.conditioning import window_loss


@dataclass
class Observations:
    images: Tensor
    logits: Tensor
    projector: TrainOnlyBehavioralCodeProjector | None = None
    template: nn.Module | None = None
    penultimate: Tensor | None = None


def calibrate(subjects, arm, config, train, images, outputs, pooled):
    """Fit once, transform subsequent folds and apply controls within each fold."""
    settings = config["functional"]
    observations = Observations(images, torch.stack(outputs))
    if train is None and arm != "MUAT-RealProbes":
        if pooled:
            observations.penultimate = torch.stack(pooled)
        else:
            if len({s.config["model::nlin"] for s in subjects}) != 1:
                raise ValueError("A shared classifier requires a common activation")
            observations.template = subjects[0].network().eval().to(images.device)
    if arm == "Functional-Only":
        return observations, None

    if train is None:
        projector = TrainOnlyBehavioralCodeProjector(
            config["ae:lat_dim"], settings["code_scale"]
        ).fit(observations.logits)
    else:
        projector = train.observations.projector
    observations.projector = projector
    code = projector.transform(observations.logits)
    if arm == "Constant-Code":
        code = torch.ones_like(code)
    elif arm == "Task-Shuffled":
        epochs = len({s.epoch for s in subjects})
        if len(subjects) <= epochs:
            raise ValueError("Need at least two trajectories to shuffle")
        code = code.roll(epochs, 0)
    elif arm == "Train-Fold Mean":
        mean = code.mean(0) if train is None else train.code[0]
        code = mean.expand_as(code)
    return observations, code


def functional_penalty(module, data, indices, starts, delta):
    """Supplement the two upstream views with one clean canonical decode."""
    observations = data.observations
    settings = module.config["functional"]
    means, scales = data.stats
    pooled = observations.penultimate
    teacher = observations.logits[indices].to(module.device)
    if pooled is None:
        rows = slice(None)
    else:
        width = data.x.size(-1)
        chunks = (pooled.size(-1) + width) // width
        head_size = teacher.size(-1) * chunks
        rows = slice(-head_size, None)
        if (data.pos[:, 1] == len(means) - 1).sum() != head_size or not (
            data.pos[rows, 1] == len(means) - 1
        ).all():
            raise ValueError("Expected the complete final classifier window")

    # The projection head is fixed to the upstream contrastive window length.
    # Only the encoder and decoder participate in this auxiliary loss.
    x = data.x[indices, rows].to(module.device)
    pos = data.pos[rows].to(module.device).expand(len(indices), -1, -1)
    with torch.autocast("cuda", enabled=module.device.type == "cuda"):
        z = module.forward_encoder(x, pos)
        prediction = module.forward_decoder(z, pos).float()
    if pooled is None:
        kl = functional_kl_distillation_loss(
            prediction,
            observations.template,
            observations.images,
            teacher,
            data.pos,
            means,
            scales,
            settings["temperature"],
        )
        return settings["kl_weight"] * kl

    kl = classifier_head_functional_kl_loss(
        prediction,
        pooled[indices],
        teacher,
        means[-1],
        scales[-1],
        settings["temperature"],
    )
    pullback = window_loss(
        delta,
        data.pos,
        [data.factors[i] for i in indices],
        scales,
        starts.tolist(),
    )
    return settings["kl_weight"] * kl + settings["pullback_weight"] * pullback
