"""Calibration on the lower ladder and compilation from the upper endpoints."""

from typing import Any

from behavioral_refinement import (
    compile_secant_extrapolation_target,
    fit_temperature_scaling_control,
)
from torch import Tensor

from .metrics import chart_error, task
from .models import Teacher, predict
from .receivers import Generators, Student
from .tasks import CFG, Data

Triple = tuple[Tensor, Tensor, Tensor]


def select(validation: Triple, y: Tensor) -> dict[str, Any]:
    """Estimate ceilings on even rows. Predict the 4-layer odd rows from 1 and 2."""
    one, two, four = validation
    calibration = (one[::2], two[::2], four[::2])
    risks = {}
    for budget in CFG["B"]["budgets"]:
        proxy = compile_secant_extrapolation_target(
            one[1::2],
            two[1::2],
            2.0,
            validation=calibration,
            curvature_budget=budget,
            simplex=True,
        )
        risks[str(budget)] = chart_error(proxy.target, four[1::2])
    choice = min(CFG["B"]["budgets"], key=lambda b: risks[str(b)])
    tau = fit_temperature_scaling_control(four.log().reshape(-1, 64), y.flatten())
    return {"proxy_chart_squared": risks, "curvature_budget": choice, "tau": tau}


def compile_rows(
    two: Tensor, four: Tensor, validation: Triple, choice: dict[str, Any]
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    rows = {"unchanged": four, "temperature": (four.log() / choice["tau"]).softmax(-1)}
    info: dict[str, Any] = {
        "unchanged": {"requested_gamma": 1.0, "effective_gamma": 1.0, "clamped": False}
    }
    seen: dict[float, str] = {}
    for clamp in (False, True):
        for gamma in CFG["B"]["gammas"]:
            name = ("clamped_" if clamp else "raw_") + str(gamma)
            result = compile_secant_extrapolation_target(
                two,
                four,
                gamma,
                validation=validation,
                curvature_budget=choice["curvature_budget"],
                clamp=clamp,
                simplex=True,
            )
            rows[name] = result.target
            info[name] = {
                "requested_gamma": result.requested_gamma,
                "effective_gamma": result.gamma,
                "critical_gamma": result.critical_gamma,
                "clamped": result.clamped,
                "duplicate_of": seen.get(result.gamma),
            }
            seen.setdefault(result.gamma, name)
    return rows, info


def endpoint(model: Teacher, x: Tensor) -> Tensor:
    return predict(model, x).double().softmax(-1)


def validation_triple(models: list[Teacher], data: Data) -> Triple:
    a, b, c = models
    return endpoint(a, data.val), endpoint(b, data.val), endpoint(c, data.val)


def develop(
    data: Data, models: list[Teacher], gen: Generators
) -> tuple[dict[str, Any], dict[str, Student]]:
    vals = validation_triple(models, data)
    choice = select(vals, data.truth)
    rows, info = compile_rows(vals[1], vals[2], vals, choice)

    def compile_fresh(x: Tensor) -> dict[str, Tensor]:
        return compile_rows(
            endpoint(models[1], x), endpoint(models[2], x), vals, choice
        )[0]

    probes, fit = compile_fresh(data.probes[0]), compile_fresh(data.fit)
    students: dict[str, Student] = {}
    scores = {}
    for name, p in rows.items():
        duplicate = info.get(name, {}).get("duplicate_of")
        if duplicate:
            students[name] = students[duplicate]
        else:
            student = Student(gen).to(data.device)
            student.fit(
                gen, data.probes[0], probes[name].float(), data.fit, fit[name].float()
            )
            students[name] = student
        scores[name] = {
            "compiled": task(p, data.truth),
            "student": task(students[name].predict(gen, data.val), data.truth),
        }
    return {**choice, "secants": info, "rows": scores}, students
