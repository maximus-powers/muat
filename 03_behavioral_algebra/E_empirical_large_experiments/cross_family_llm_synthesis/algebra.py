"""Behavioral composition is independent of weight realization."""

import math
from typing import Any

import torch
from behavioral_refinement.targets import (
    compile_secant_extrapolation_target,
    cross_family_analogy_target,
    fit_temperature_scaling_control,
    verify_valid_alphabet_competence,
)
from torch import Tensor

from benchmark import DOMAINS, Item

SPECIALISTS = ("coder", "math", "broad", "tiny")
TASKS = {"code": ("coder",), "math_only": ("math",), "combined": ("coder", "math")}
MARGINS = (0.0, 0.01, 0.02, 0.05, 0.10)
SCALES = {"billion": 1000, "large": 1400}
Scores = dict[str, Tensor]
Settings = dict[str, Any]


def kl(p: Tensor, q: Tensor) -> Tensor:
    return (p * (p.log() - q.log())).sum(-1)


def answers(items: list[Item]) -> Tensor:
    return torch.tensor([i.a_star for i in items])


def losses(q: Tensor, items: list[Item]) -> Tensor:
    return -q.log().gather(1, answers(items)[:, None]).flatten()


def distribution(scores: Tensor, observable: int) -> Tensor:
    return scores[observable].double().softmax(-1)


def screen(scores: Scores, items: list[Item], observable: int) -> Settings:
    result: Settings = {}
    for name, raw in scores.items():
        q = distribution(raw, observable)
        y = answers(items)
        nll = losses(q, items)
        byte = -raw[1, torch.arange(len(y)), y]
        result[name] = {}
        for j, d in enumerate(DOMAINS):
            idx = slice(j * 16, (j + 1) * 16)
            loss = nll[idx].mean()
            try:
                verify_valid_alphabet_competence(
                    loss.reshape(1, 1),
                    torch.tensor([math.log(4)], dtype=torch.double),
                    [4],
                    competence_margin=0,
                    alphabet_margin=0,
                )
                passed = True
            except ValueError:
                passed = False
            result[name][d] = {
                "passed": passed,
                "nll": float(loss),
                "accuracy": float((q[idx].argmax(-1) == y[idx]).double().mean()),
                "byte_nll": float(byte[idx].mean()),
                "entropy": float(-(q[idx] * q[idx].log()).sum(-1).mean()),
            }
    return result


def analogy(
    q: Scores,
    names: tuple[str, ...],
    beta: float,
    shuffle: bool = False,
    *,
    anchor: str = "compact",
) -> Tensor:
    result = q["small"]
    for name in names:
        spec, base = q[name], q[anchor]
        if shuffle:
            spec, base = spec.roll(1, 0), base.roll(1, 0)
        result = cross_family_analogy_target(result, spec, base, beta, simplex=True)
    return result


def routing(
    probe: Scores,
    probe_items: list[Item],
    val: Scores,
    val_items: list[Item],
    gates: Settings,
    risk: Tensor,
) -> tuple[str, Settings]:
    """Nominate on pooled development data. Only the cutoff sees validation."""
    correct = {
        k: (probe[k].argmax(1) == answers(probe_items)).reshape(4, -1)
        for k in SPECIALISTS
    }
    count = {
        k: int(correct[k].sum())
        + sum(round(16 * gates[k][d]["accuracy"]) for d in DOMAINS)
        for k in SPECIALISTS
    }
    best = max(SPECIALISTS, key=count.__getitem__)
    routes: Settings = {}
    val_y = answers(val_items).reshape(4, -1)
    for i, domain in enumerate(DOMAINS):
        pooled = {
            k: (16 * gates[k][domain]["nll"] + correct[k].size(1) * float(risk[j, i]))
            / (16 + correct[k].size(1))
            for j, k in enumerate(SPECIALISTS)
        }
        admitted = [k for k in SPECIALISTS if gates[k][domain]["passed"]]
        candidate = min(admitted, key=pooled.__getitem__, default=best)
        gain = pooled[best] - pooled[candidate]

        trials = []
        for margin in MARGINS:
            selected = candidate if gain > margin else best
            pred = val[selected].argmax(1).reshape_as(val_y)[i]
            trials.append((int((pred == val_y[i]).sum()), margin, selected))
        _, threshold, selected = max(trials)
        routes[domain] = {
            "pooled_nll": pooled,
            "candidate": candidate,
            "gain": gain,
            "threshold": threshold,
            "selected": selected,
        }
    return best, routes


def tune(
    probe: Scores,
    val: Scores,
    probe_items: list[Item],
    val_items: list[Item],
    sizes: dict[str, int],
    gates: Settings,
) -> Settings:
    risk = torch.stack(
        [losses(probe[k], probe_items).reshape(4, -1).mean(1) for k in SPECIALISTS]
    )
    admitted = torch.tensor(
        [[gates[k][d]["passed"] for d in DOMAINS] for k in SPECIALISTS]
    )
    # If none passed a domain, retain an explicitly exploratory uniform mix.
    weights = (-32 * risk).masked_fill(~admitted, -torch.inf)
    weights[:, ~admitted.any(0)] = 0
    best, routes = routing(probe, probe_items, val, val_items, gates, risk)
    beta = {
        task: min(
            (0.25, 0.5, 1.0, 2.0),
            key=lambda b: float(losses(analogy(val, names, b), val_items).mean()),
        )
        for task, names in TASKS.items()
    }
    beta["combined_same_scale_base"] = min(
        (0.25, 0.5, 1.0, 2.0),
        key=lambda b: float(
            losses(analogy(val, TASKS["combined"], b, anchor="base"), val_items).mean()
        ),
    )
    a, b, c = [val[k] for k in ("low", "middle", "high")]
    tau = fit_temperature_scaling_control(b.log(), c)
    first = math.log(sizes["middle"] / sizes["low"])
    second = math.log(sizes["high"] / sizes["middle"])
    grid = {
        str(t): float(
            kl(
                c,
                compile_secant_extrapolation_target(
                    a, b, 1 + t * second / first, simplex=True
                ).target,
            ).mean()
        )
        for t in (0.0, 0.125, 0.25, 0.5, 1.0)
    }
    slope = float(min((k for k in grid if float(k) > 0), key=lambda k: grid[k]))

    def centered(x: Tensor) -> Tensor:
        return x.log() - x.log().mean(-1, keepdim=True)

    left, mid, right = map(centered, (a, b, c))
    equalized = mid + (left - mid) * second / first
    steps = {}
    for name, millions in SCALES.items():
        raw = math.log(millions * 1000000 / sizes["high"]) / second
        fitted = compile_secant_extrapolation_target(
            mid, right, 1 + slope * raw, validation=(equalized, mid, right)
        )
        steps[name] = {
            "raw": raw,
            "step": fitted.gamma - 1,
            "clamped": fitted.clamped,
            "critical": fitted.critical_gamma,
        }
    return {
        "weights": weights.softmax(0).tolist(),
        "probe_risk": risk.tolist(),
        "best": best,
        "routes": routes,
        "margin_grid": list(MARGINS),
        "beta": beta,
        "tau": tau,
        "scale_grid": grid,
        "slope": slope,
        "steps": steps,
        "temperature_kl": float(kl(c, (b.log() / tau).softmax(-1)).mean()),
    }


def compile_targets(q: Scores, cfg: Settings) -> Scores:
    stack = torch.stack([q[k] for k in SPECIALISTS])
    weights = torch.tensor(cfg["weights"], dtype=torch.double).repeat_interleave(
        stack.size(1) // 4, dim=1
    )
    out: Scores = {
        "super": torch.cat(
            [
                q[cfg["routes"][d]["selected"]].chunk(len(DOMAINS))[i]
                for i, d in enumerate(DOMAINS)
            ]
        ),
        "soft_routed_mixture": (weights[:, :, None] * stack).sum(0),
        "best_single_specialist": q[cfg["best"]],
        "uniform_prob_mixture": stack.mean(0),
        "uniform_log_opinion_pool": stack.log().mean(0).softmax(-1),
    }
    for task, names in TASKS.items():
        beta = cfg["beta"][task]
        out[task] = analogy(q, names, beta)
        out[task + "_raw"] = (
            torch.stack([q[k].log() for k in names]).mean(0).softmax(-1)
        )
        out[task + "_negative"] = analogy(q, names, -beta)
        out[task + "_shuffled"] = analogy(q, names, beta, True)
    out["combined_same_scale_base"] = analogy(
        q, TASKS["combined"], cfg["beta"]["combined_same_scale_base"], anchor="base"
    )
    for name, values in cfg["steps"].items():
        a, b = q["middle"], q["high"]
        for suffix, step in (
            ("", values["step"]),
            ("_raw", values["raw"]),
            ("_negative", -values["step"]),
        ):
            out[name + suffix] = cross_family_analogy_target(
                b, b, a, step, simplex=True
            )
        out[name + "_temperature"] = (b.log() / cfg["tau"]).softmax(-1)
        out[name + "_unchanged"] = b
    return out
