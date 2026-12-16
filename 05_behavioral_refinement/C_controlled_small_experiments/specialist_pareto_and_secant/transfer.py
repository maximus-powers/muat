"""Exploratory specialization transfer and shortcut subtraction."""

from typing import Any

import torch
from behavioral_refinement import (
    behavioral_subtraction_target,
    cross_family_analogy_target,
)
from torch import Tensor

from .metrics import task
from .models import Teacher, predict, train
from .receivers import Generators, Student
from .tasks import CFG, Data, with_hint

D: dict[str, Any] = CFG["D"]


def only_hint(x: Tensor) -> Tensor:
    result = torch.zeros_like(x)
    result[..., 2] = x[..., 2]
    return result


def families(data: Data) -> dict[str, Teacher]:
    seed = D["seed"]
    donor = train(Teacher(4, seed, conv=True), data.train, data.answers, seed)
    dyck = data.train.chunk(4)[1]
    rev = data.train.chunk(4)[2]
    answers = data.answers.chunk(4)
    planted = with_hint(
        rev, seed, truth=answers[2], fraction=D["shortcut_train_fraction"]
    )
    return {
        "target_base": train(Teacher(4, seed), data.train, data.answers, seed),
        "donor_base": donor,
        "donor_spec": train(donor, dyck, answers[1], seed + 1),
        "full": train(Teacher(4, seed), planted, answers[2], seed),
        "spurious": train(Teacher(4, seed), only_hint(planted), answers[2], seed),
    }


def analogy(models: dict[str, Teacher], x: Tensor) -> dict[str, Tensor]:
    base, spec, donor = (
        predict(models[name], x).softmax(-1)
        for name in ("target_base", "donor_spec", "donor_base")
    )
    return {
        "target_base": base,
        "donor_spec": spec,
        **{
            str(a): cross_family_analogy_target(base, spec, donor, a, simplex=True)
            for a in D["grid"]
        },
    }


def subtraction(models: dict[str, Teacher], x: Tensor) -> dict[str, Tensor]:
    full = predict(models["full"], x).softmax(-1)
    shortcut = predict(models["spurious"], only_hint(x)).softmax(-1)
    support = only_hint(x[:1]).repeat(16, 1)
    support[:, 2] = torch.arange(16, device=x.device)
    base = predict(models["spurious"], support).softmax(-1).mean(0).expand_as(shortcut)
    return {
        "full": full,
        "spurious": shortcut,
        **{
            str(b): behavioral_subtraction_target(full, shortcut, base, b, simplex=True)
            for b in D["grid"]
        },
    }


def report(predictions: dict[str, Tensor], y: Tensor) -> dict[str, dict[str, float]]:
    return {
        name: {
            **task(p, y),
            "first_byte_accuracy": float(
                (p[:, 0].argmax(-1) == y[:, 0]).float().mean()
            ),
        }
        for name, p in predictions.items()
    }


def develop_transfer(
    data: Data, models: dict[str, Teacher], gen: Generators
) -> tuple[dict[str, Any], Student]:
    val, truth = data.val.chunk(4), data.truth.chunk(4)
    analog = report(analogy(models, val[1]), truth[1])
    unbiased = with_hint(val[2], D["seed"] + 2)
    subtract = report(subtraction(models, unbiased), truth[2])
    alpha = min(D["grid"], key=lambda a: analog[str(a)]["byte_nll"])
    beta = min(D["grid"], key=lambda b: subtract[str(b)]["byte_nll"])
    fit = with_hint(data.fit.chunk(4)[2], D["seed"] + 3)
    # Fill the fixed panel with the full teacher outside the intervention domain.
    probes = data.probes[0].clone()
    probes.chunk(4)[2].copy_(with_hint(probes.chunk(4)[2], D["seed"] + 4))
    panel = predict(models["full"], probes).softmax(-1)
    panel.chunk(4)[2].copy_(subtraction(models, probes.chunk(4)[2])[str(beta)])
    student = Student(gen).to(data.device)
    student.fit(gen, probes, panel, fit, subtraction(models, fit)[str(beta)])
    subtract.update(report({"student": student.predict(gen, unbiased)}, truth[2]))
    return {
        "alpha": alpha,
        "beta": beta,
        "analogy": analog,
        "subtraction": subtract,
    }, student
