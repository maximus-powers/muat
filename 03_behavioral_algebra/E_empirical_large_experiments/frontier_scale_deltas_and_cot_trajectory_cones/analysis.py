"""Project teacher changes along four aligned, teacher-forced step boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from behavioral_algebra.frontier_scale_cones import (
    CoTTrajectoryDecomposition,
    ScaleMemorizationQuotient,
    SuperpositionConeProjector,
)
from torch import Tensor

from capture import HERE, STATE
from cone_eval.harness import export, load, sha, source


def projection(receiver: int) -> tuple[Tensor, Tensor]:
    captures = {}
    scores = {}
    for i in range(2, 14):
        path = STATE / "captures" / f"{i}.pt"
        evidence = json.loads((HERE / "results" / f"capture_{i}.json").read_bytes())
        if (
            sha(path) != evidence["sha256"]
            or evidence["peak_active_bytes"] >= 1_100_000_000
        ):
            raise ValueError("Invalid capture")
        captures[i] = torch.load(path, map_location="cpu", weights_only=True)
        scores[i] = CoTTrajectoryDecomposition.from_logp(
            captures[i]["logp"].double()
        ).margins.flatten()
    x = captures[receiver]["hidden"].double()
    native = scores[receiver + 1] - scores[receiver]
    cone = SuperpositionConeProjector.fit(x, native, rank=32)
    span = ScaleMemorizationQuotient.fit(
        torch.stack([scores[i] for i in (2, 4, 6, 8, 10)]), rank=2
    )
    delta = span.residual(scores[11] - scores[10])
    direction = cone.project(x, delta)
    edit = torch.stack((direction, -direction)) / 2
    return captures[receiver]["labels"], cone.constrain(edit, x, 0.25)


@torch.inference_mode()
def checkpoint(index: int, arm: str, root: Path) -> dict[str, str]:
    if (
        index not in (2, 3, 4, 5)
        or arm not in {"base", "cone"}
        or (arm == "cone" and index % 2)
    ):
        raise ValueError("Unknown receiver")
    info = json.loads((HERE / "models.json").read_bytes())[index]
    info["weights"] = json.loads((HERE / "metadata.json").read_bytes())[index][
        "weights"
    ]
    model, tok = load(source(info))
    if arm == "cone":
        ids, edit = projection(index)
        model.config.tie_word_embeddings = False
        model.lm_head.weight = torch.nn.Parameter(
            model.lm_head.weight.detach().clone(), requires_grad=False
        )
        model.lm_head.weight[ids] += edit.to(model.lm_head.weight)
    return export(model, tok, root / arm)
