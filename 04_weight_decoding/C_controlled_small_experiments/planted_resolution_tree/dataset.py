"""Independent query panels and a nested dictionary of ridge functions."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    DisjointSplitSpec,
    RefinementBlock,
    build_hashed_split_spec,
)
from torch import Tensor

ROOT = Path(__file__).resolve().parent
CONFIG: dict[str, Any] = json.loads((ROOT / "configs/study_config.json").read_text())
STATE = Path("/vol/refinement_state/planted_resolution_tree")
RESULTS = ROOT / "results"
D = CONFIG["dimensions"]


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def tensor_digest(value: Tensor) -> str:
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class Development:
    probes: Tensor
    fit: Tensor
    val: Tensor
    screen: Tensor
    spec: DisjointSplitSpec
    hashes: dict[str, str]


def panels(*, scoring: bool = False) -> tuple[Development, Tensor | None]:
    names = ("P", "X_fit", "X_val", "X_test")
    data = [
        torch.randn(n, D["input"], generator=generator(seed))
        for n, seed in (CONFIG["panels"][name] for name in names)
    ]
    # Reserve one unseen coordinate for the null-space intervention.
    data[0][:, -1] = 0
    ids = [
        tuple((name, i) for i in range(len(x)))
        for name, x in zip(names, data, strict=True)
    ]
    spec = build_hashed_split_spec(
        ids[0], ids[1], ids[2], ids[3], data[0], data[1], data[2], data[3]
    )
    settings = CONFIG["screen"]
    screen = torch.randn(
        settings["size"], D["input"], generator=generator(settings["seed"])
    )
    if len(torch.unique(torch.cat([*data, screen]), dim=0)) != sum(
        map(len, data)
    ) + len(screen):
        raise ValueError("Screen or panel overlap")
    hashes = {name: tensor_digest(x) for name, x in zip(names, data, strict=True)}
    hashes["screen"] = tensor_digest(screen)
    return Development(data[0], data[1], data[2], screen, spec, hashes), data[
        3
    ] if scoring else None


def identities() -> dict[str, list[int]]:
    groups = {
        **CONFIG["teachers"],
        **{
            "mlp_" + name: CONFIG["prefix_depth_compression"][name]
            for name in ("val", "test")
        },
    }
    result = {name: list(range(seed, seed + n)) for name, (n, seed) in groups.items()}
    flat = [i for keys in result.values() for i in keys]
    if len(set(flat)) != len(flat):
        raise ValueError("Overlapping teacher identities")
    return result


@torch.no_grad()
def receiver() -> AnytimeResidualStream:
    stream = AnytimeResidualStream(D["input"], D["stream"], D["output"])
    for p in stream.parameters():
        p.zero_()
    stream.encoder.weight[:16].copy_(torch.eye(16))
    stream.head.weight[:, 16:20].copy_(torch.eye(4))
    return stream.requires_grad_(False)


def planted(keys: list[int]) -> tuple[RefinementBlock, ...]:
    """Four coarse axes, followed by successively sharper task-specific details."""
    parameters = torch.stack(
        [torch.rand(8, 4, 5, generator=generator(i)) * 2 - 1 for i in keys]
    )
    blocks = []
    for k in range(8):
        read = torch.zeros(len(keys), 4, 32)
        write = torch.zeros(len(keys), 32, 4)
        axes = (torch.arange(4) + 4 * k) % 15
        read[:, torch.arange(4), axes] = 0.45 * 1.45**k
        read[:, :, :4] += 0.06 * parameters[:, k, :, :4]
        strength = (
            1 + 0.45 * parameters[:, k, :, 4] if k == 0 else parameters[:, k, :, 4]
        )
        write[:, 16:20, :] = torch.diag_embed(strength)
        blocks.append(
            RefinementBlock(write, read, torch.full((len(keys),), 0.55 * 0.52**k))
        )
    return tuple(blocks)


@dataclass(frozen=True)
class Bank:
    z: Tensor
    y: Tensor
    skill: Tensor
    planted_mse: Tensor


@torch.no_grad()
def bank(
    stream: AnytimeResidualStream, data: Development, keys: list[int], x: Tensor
) -> Bank:
    blocks = planted(keys)
    # Independent shared task, scored against both constant predictors.
    reference = (
        torch.tanh(
            0.45
            * data.screen[:, :4]
            * (data.screen.square().sum(1, keepdim=True) / 32 + 1e-6).rsqrt()
        )
        * 0.55
    )
    reference = (
        reference
        * (
            (
                data.screen.square().sum(1, keepdim=True)
                + reference.square().sum(1, keepdim=True)
            )
            / 32
            + 1e-6
        ).rsqrt()
    )
    baseline = torch.minimum(
        reference.square().mean(), (reference - reference.mean(0)).square().mean()
    )
    predicted = stream.forward_prefixes(data.screen, blocks)
    skill = 1 - (predicted[8] - reference).square().mean((1, 2)) / baseline
    if not (skill >= CONFIG["screen"]["minimum_skill"]).all():
        raise ValueError(f"Teacher competence floor failed: {float(skill.min())}")
    errors = torch.stack(
        [(v - predicted[8]).square().mean((1, 2)) for v in predicted.values()], 1
    )
    return Bank(
        stream.forward(data.probes, blocks), stream.forward(x, blocks), skill, errors
    )
