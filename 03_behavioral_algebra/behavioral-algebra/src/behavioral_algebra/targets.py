"""Compile aligned fingerprints and select informative probes."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log, sqrt
from typing import Literal

import torch
from torch import Tensor

from .stability import prefix_preservation_kl


def _finite(*values: Tensor) -> None:
    if any(not v.numel() or not v.isfinite().all() for v in values):
        raise ValueError("Expected finite nonempty measurements")


def _coordinates(value: Tensor, simplex: bool) -> Tensor:
    _finite(value)
    if not simplex:
        return value
    if (value <= 0).any() or not torch.allclose(
        value.sum(-1), torch.ones_like(value[..., 0])
    ):
        raise ValueError("Expected positive probability vectors")
    logs = value.log()
    return logs - logs.mean(-1, keepdim=True)


def cross_family_analogy_target(
    target_base: Tensor,
    donor_spec: Tensor,
    donor_base: Tensor,
    alpha: float = 1.0,
    *,
    simplex: bool = False,
) -> Tensor:
    if (
        not isfinite(alpha)
        or target_base.shape != donor_spec.shape
        or donor_spec.shape != donor_base.shape
    ):
        raise ValueError("Expected aligned fingerprints and finite scale")
    target, specialized, base = (
        _coordinates(x, simplex) for x in (target_base, donor_spec, donor_base)
    )
    result = target + alpha * (specialized - base)
    return result.softmax(-1) if simplex else result


def behavioral_subtraction_target(
    full: Tensor,
    spurious: Tensor,
    base: Tensor,
    beta: float = 1.0,
    *,
    simplex: bool = False,
) -> Tensor:
    return cross_family_analogy_target(full, spurious, base, -beta, simplex=simplex)


def verify_specialist_competence(
    validation_losses: Tensor,
    baseline_losses: Tensor,
    home_domains: Sequence[int] | None = None,
    *,
    competence_margin: float,
) -> tuple[bool, ...]:
    """Screen every nominated subject on its own domain before winner selection."""
    _finite(validation_losses, baseline_losses)
    if (
        validation_losses.ndim != 2
        or baseline_losses.shape != (validation_losses.size(1),)
        or not isfinite(competence_margin)
        or competence_margin < 0
    ):
        raise ValueError("Invalid domain table or margin")
    subjects, domains = validation_losses.shape
    homes = tuple(range(domains)) if home_domains is None else tuple(home_domains)
    if len(homes) != subjects or any(
        type(d) is not int or not 0 <= d < domains for d in homes
    ):
        raise ValueError("Assign one valid home domain per specialist")
    passed = tuple(
        bool(validation_losses[i, domain] < baseline_losses[domain] - competence_margin)
        for i, domain in enumerate(homes)
    )
    if not all(passed):
        raise ValueError(
            f"Specialist {passed.index(False)} fails the competence margin"
        )
    return passed


def verify_valid_alphabet_competence(
    validation_losses: Tensor,
    baseline_losses: Tensor,
    valid_alphabet_sizes: Sequence[int],
    home_domains: Sequence[int] | None = None,
    *,
    competence_margin: float,
    alphabet_margin: float = 0.05,
) -> tuple[bool, ...]:
    """Require home losses in nats to beat both the baseline and valid-answer chance."""
    if (
        baseline_losses.ndim != 1
        or len(valid_alphabet_sizes) != len(baseline_losses)
        or any(type(size) is not int or size < 2 for size in valid_alphabet_sizes)
        or not isfinite(alphabet_margin)
        or alphabet_margin < 0
    ):
        raise ValueError("Invalid valid-alphabet sizes or margin")
    verify_specialist_competence(
        validation_losses,
        baseline_losses,
        home_domains,
        competence_margin=competence_margin,
    )
    chance = torch.tensor(
        [log(size) for size in valid_alphabet_sizes],
        dtype=torch.float64,
        device=validation_losses.device,
    )
    return verify_specialist_competence(
        validation_losses, chance, home_domains, competence_margin=alphabet_margin
    )


def compile_subspace_pareto_target(
    readings: Tensor,
    validation_losses: Tensor,
    baseline_losses: Tensor,
    *,
    competence_margin: float,
) -> Tensor:
    """Select the validation winner for each domain in (subject, domain, ...)."""
    _finite(readings, validation_losses, baseline_losses)
    if (
        readings.ndim < 2
        or readings.shape[:2] != validation_losses.shape
        or baseline_losses.shape != (readings.size(1),)
        or not isfinite(competence_margin)
        or competence_margin < 0
    ):
        raise ValueError("Invalid domain table or margin")
    best, indices = validation_losses.min(0)
    if (best > baseline_losses - competence_margin).any():
        raise ValueError("At least one domain fails the competence margin")
    return readings[indices, torch.arange(len(indices), device=indices.device)]


@dataclass(frozen=True)
class SecantTarget:
    target: Tensor
    gamma: float
    critical_gamma: float
    requested_gamma: float = 1.0
    clamped: bool = False


def compile_secant_extrapolation_target(
    a: Tensor,
    b: Tensor,
    gamma: float,
    *,
    validation: tuple[Tensor, Tensor, Tensor] | None = None,
    curvature_budget: float = 0.25,
    clamp: bool = True,
    simplex: bool = False,
) -> SecantTarget:
    """Estimate curvature from three equally spaced validation readings ending at B.

    Bound the quadratic interpolation remainder gamma*(gamma-1)*||second
    difference||/2 relative to the last validation step. This is a diagnostic,
    not a bound on unknown higher derivatives.
    """
    if (
        not isfinite(gamma)
        or gamma < 1
        or not isfinite(curvature_budget)
        or curvature_budget <= 0
    ):
        raise ValueError("Expected gamma >= 1 and a positive curvature budget")
    requested = float(gamma)
    clamped = False
    critical = float("inf")
    if validation is not None:
        prev, left, right = (_coordinates(x, simplex) for x in validation)
        if prev.shape != left.shape or left.shape != right.shape:
            raise ValueError("Expected aligned validation readings")
        step = float((right - left).norm())
        curvature = float((right - 2 * left + prev).norm())
        if step == 0.0:
            critical = 1.0
            if clamp and gamma > 1.0:
                gamma, clamped = 1.0, True
        elif curvature > 0.0:
            critical = (1 + sqrt(1 + 8 * curvature_budget * step / curvature)) / 2
            if clamp and gamma >= critical:
                gamma = 1.0 if critical <= 1 else 1 + 0.99 * (critical - 1)
                clamped = True
    result = cross_family_analogy_target(b, b, a, gamma - 1, simplex=simplex)
    return SecantTarget(
        b if gamma == 1.0 else result, gamma, critical, requested, clamped
    )


def fit_temperature_scaling_control(
    logits: Tensor,
    validation_targets: Tensor,
    *,
    minimum: float = 1e-3,
    maximum: float = 1e3,
) -> float:
    """Minimize validation cross entropy by bisection on inverse temperature."""
    _finite(logits, validation_targets)
    if logits.ndim != 2 or not 0 < minimum < maximum or not isfinite(maximum):
        raise ValueError("Invalid logits or temperature bounds")
    scores = logits.double()
    if (
        validation_targets.shape == logits.shape[:-1]
        and validation_targets.dtype == torch.long
    ):
        desired = scores.gather(1, validation_targets[:, None]).mean()
    elif (
        validation_targets.shape == scores.shape
        and (validation_targets >= 0).all()
        and torch.allclose(
            validation_targets.sum(1), torch.ones_like(validation_targets[:, 0])
        )
    ):
        desired = (scores * validation_targets).sum(1).mean()
    else:
        raise ValueError("Expected class indices or probability targets")
    low, high = 1 / maximum, 1 / minimum
    for _ in range(60):
        mid = (low + high) / 2
        expected = ((mid * scores).softmax(-1) * scores).sum(1).mean()
        if expected < desired:
            low = mid
        else:
            high = mid
    return 2 / (low + high)


def compile_orbit_denoised_target(readings: Tensor) -> Tensor:
    """Average aligned (probe, orbit member, feature) readings."""
    _finite(readings)
    if readings.ndim != 3:
        raise ValueError("Expected a probe orbit table")
    return readings.mean(1)


def disagreement_probe_selection(
    readings: Tensor,
    count: int,
    *,
    method: Literal["variance", "prefix_kl"] = "variance",
    fine: Tensor | None = None,
) -> Tensor:
    """Return pool indices in descending disagreement order with stable ties."""
    _finite(readings)
    if method == "variance" and readings.ndim == 3 and len(readings) >= 2:
        scores = readings.var(0).sum(-1)
    elif method == "prefix_kl" and readings.ndim == 2 and fine is not None:
        _finite(fine)
        scores = prefix_preservation_kl(readings, fine)
    else:
        raise ValueError(
            "Supply subject by probe by feature readings or two logit matrices"
        )
    if not 1 <= count <= len(scores):
        raise ValueError("Invalid selection count")
    return scores.argsort(descending=True, stable=True)[:count]


def unobserved_kernel_operator_norm(A: Tensor, B: Tensor) -> float:
    """Spectral norm of B restricted to the numerical null space of A."""
    if A.ndim != 2 or B.ndim != 2 or A.size(1) != B.size(1) or not B.numel():
        raise ValueError("Expected matrices with matching input dimensions")
    if not len(A):
        return float(torch.linalg.matrix_norm(B, ord=2))
    _, singular, vh = torch.linalg.svd(A, full_matrices=True)
    tolerance = singular.max() * max(A.shape) * torch.finfo(singular.dtype).eps
    kernel = vh[int((singular > tolerance).sum()) :].T
    return float(torch.linalg.matrix_norm(B @ kernel, ord=2)) if kernel.size(1) else 0.0
