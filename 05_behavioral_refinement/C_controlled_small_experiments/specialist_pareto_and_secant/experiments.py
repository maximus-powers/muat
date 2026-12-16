"""Development cohort construction and router-free receiver evaluation."""

import math
from typing import Any

import torch
from behavioral_refinement import (
    compile_subspace_pareto_target,
    verify_specialist_competence,
)
from torch import Tensor

from .metrics import losses, pareto_metrics
from .models import Teacher, average, predict, train
from .receivers import Generators, Student
from .tasks import CFG, Data


def cohort(data: Data, seed: int) -> list[Teacher]:
    base = Teacher(4, seed)
    return [
        train(base, x, y, seed)
        for x, y in zip(data.train.chunk(4), data.answers.chunk(4), strict=True)
    ]


def readings(models: list[Teacher], x: Tensor) -> Tensor:
    return torch.stack([predict(m, x).softmax(-1).flatten(0, 1) for m in models])


def evaluate_cohort(
    data: Data, models: list[Teacher], gen: Generators, x: Tensor, y: Tensor
) -> dict[str, Any]:
    val = readings(models, data.val).reshape(4, -1, 4, 64)
    table = torch.stack([losses(p, data.truth) for p in val])
    baseline = torch.full_like(table[0], math.log(64))
    margin = CFG["A"]["margin"]
    passed = verify_specialist_competence(table, baseline, competence_margin=margin)
    best = int(table.mean(1).argmin())

    def route(values: Tensor) -> Tensor:
        return compile_subspace_pareto_target(
            values.reshape(4, 4, -1, 4, 64), table, baseline, competence_margin=margin
        ).reshape(-1, 4, 64)

    panel = route(readings(models, data.probes[0]))
    fit = route(readings(models, data.fit))
    outputs = gen.standalone(x, data.probes[0], panel)
    direct = Student(gen).to(x.device)
    direct.fit(gen, data.probes[0], panel, data.fit, fit)
    logits = torch.stack([predict(m, x) for m in models])
    probabilities = logits.softmax(-1)
    outputs.update(
        best_single_specialist=probabilities[best],
        common_init_param_average=predict(average(models), x).softmax(-1),
        uniform_prob_mixture=probabilities.mean(0),
        uniform_logit_ensemble=logits.mean(0).softmax(-1),
        direct_fit_distillation=direct.predict(gen, x),
        known_domain_router_reference=route(probabilities),
    )
    home = torch.stack([losses(p, y) for p in probabilities]).diagonal()
    return {
        "gates": passed,
        "validation_losses": table.tolist(),
        "best": best,
        "winner_map": table.argmin(0).tolist(),
        "home": home.tolist(),
        "rows": {k: pareto_metrics(p, y, home) for k, p in outputs.items()},
    }
