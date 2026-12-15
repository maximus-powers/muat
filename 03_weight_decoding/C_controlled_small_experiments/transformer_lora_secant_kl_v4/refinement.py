"""Exact directional columns and feasible pattern search in operator space."""

from time import perf_counter

import numpy as np
import torch
from secants import accept, kl, mix, solve

from protocol import CAPS, KINDS

EPS = 1e-3


@torch.no_grad()
def derivative(observe, direction, *, details=False):
    zero = {k: torch.zeros_like(v) for k, v in direction.items()}
    _, tangent = torch.func.jvp(observe, (zero,), (direction,))

    def at(scale):
        return observe({k: scale * v for k, v in direction.items()})

    def relative_error(step):
        centered = (at(step) - at(-step)) / (2 * step)
        return float((centered - tangent).norm() / tangent.norm())

    # Equalize first-order signal size against float32 cancellation noise.
    step = 6.0 / float(tangent.norm()) if details else EPS
    error = relative_error(step)
    if not np.isfinite(error) or error > 0.01:
        raise ArithmeticError(f"Directional relative error {error}")
    if details:
        return tangent, {
            "relative_error": error,
            "epsilon": step,
            "relative_error_at_0.001": relative_error(EPS),
        }
    return tangent, error


def refine(start, correlation, cap, objective, mu, steps):
    """Count the raw forward plus at most eight feasible probes per sweep."""
    clock = perf_counter()
    active = sorted(
        (int(i) for i in np.flatnonzero(start > 0)),
        key=lambda i: (-start[i], -correlation[i], i),
    )[:4]
    tail = float(np.delete(start, active).sum())
    w = start.copy()
    raw = value = objective(w)
    forwards = 1
    best = value + mu * (w @ w)
    for step in steps:
        center = w.copy()
        for i in active:
            room = max(0.0, cap - tail - sum(center[j] for j in active if i != j))
            for offset in (-step, step):
                trial = center.copy()
                trial[i] = min(room, max(0.0, center[i] + offset))
                if abs(trial[i] - center[i]) <= 1e-14:
                    continue
                loss = objective(trial)
                forwards += 1
                cost = loss + mu * (trial @ trial)
                if cost < best:
                    w, value, best = trial, loss, cost
    return {
        "raw_weights": start.tolist(),
        "raw_mass": float(start.sum()),
        "raw_kl": raw,
        "active": active,
        "tail_mass": tail,
        "refined_weights": w.tolist(),
        "refined_mass": float(w.sum()),
        "refined_kl": value,
        "forwards": forwards,
        "seconds": perf_counter() - clock,
    }


def gate(base, item):
    raw, refined = item["raw_kl"], item["refined_kl"]
    if not np.isfinite([base, raw, refined]).all():
        raise ArithmeticError("Invalid gate input")
    improved = accept(raw, refined)
    winner = "refined" if improved else "raw"
    take = accept(base, item[winner + "_kl"])
    weights = item[winner + "_weights"] if take else [0.0] * len(item["raw_weights"])
    return {
        **item,
        "base_kl": base,
        "improved": improved,
        "abstained": not take,
        "weights": weights,
        "gated_mass": sum(weights),
        "probe_kl": item[winner + "_kl"] if take else base,
    }


class Bank:
    def __init__(self, probe, ops, training, tangents, penalty):
        self.probe, self.ops, self.penalty = probe, ops, penalty
        self.mean = torch.stack(training).exp().mean(0).log()
        columns = ([p - probe.base for p in training], tangents)
        self.designs = {}
        for kind, vectors in zip(KINDS, columns, strict=True):
            d = torch.stack([v.flatten() for v in vectors], 1).numpy()
            self.designs[kind] = d, d.T @ d / len(d) + penalty * np.eye(len(vectors))

    @torch.no_grad()
    def predict(self, target, signal, choice):
        shift = (target - self.probe.base).flatten().numpy()
        base = kl(target, self.probe.base)
        rows = {}
        for kind, (d, h) in self.designs.items():
            b = d.T @ shift / len(shift)
            for cap in CAPS:
                w, dual, error = solve(h, b, cap)
                prefix = f"{signal}/{kind}/{cap}/"

                def loss(weights, limit=cap):
                    if weights.min() < 0 or weights.sum() > limit + 1e-12:
                        raise ArithmeticError("Infeasible mixture")
                    value = kl(target, self.probe.observe(mix(self.ops, weights)))
                    if not np.isfinite(value):
                        raise ArithmeticError("Invalid proposal KL")
                    return value

                for method, steps in (("Linear", []), ("Top4Refined", choice["steps"])):
                    item = refine(w, b, cap, loss, choice["mu"], steps)
                    rows[prefix + method] = {
                        **gate(base, item),
                        "cap": cap,
                        "penalty": self.penalty,
                        "kkt_residual": error,
                        "cap_dual": dual,
                    }
        return rows
