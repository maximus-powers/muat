"""Nonnegative ridge on finite operator secants with a total mass bound."""

from __future__ import annotations

import numpy as np
import torch

PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
CAPS = {"MassCap1": (1.0,), "MassCapGt1": (1.5, 2.0, 2.5, 3.0, 4.0)}
TOL = 1e-10


def solve(h, b, cap):
    """Minimize w'Hw/2 - b'w. An unpenalized slack completes the simplex."""
    n = len(b)
    matrix = np.zeros((n + 1, n + 1))
    matrix[:n, :n] = h
    rhs = np.append(b, 0.0)
    x = np.zeros(n + 1)
    x[n] = cap
    free = x > 0
    for _ in range(512):
        # Solve the equality-constrained problem on this face.
        block = matrix[np.ix_(free, free)]
        system = np.ones((len(block) + 1, len(block) + 1))
        system[:-1, :-1] = block
        system[-1, -1] = 0
        solution = np.linalg.solve(system, np.append(rhs[free], cap))
        y = np.zeros_like(x)
        y[free] = solution[:-1]
        if (y < 0).any():
            # Stop at the first blocking coordinate and remove it.
            idx = np.flatnonzero(y < 0)
            ratios = x[idx] / (x[idx] - y[idx])
            first = ratios.argmin()
            x = np.maximum(0.0, x + ratios[first] * (y - x))
            x[idx[first]] = 0
            free[idx[first]] = False
            continue
        x = y
        dual = solution[-1]
        reduced = matrix @ x - rhs + dual
        if reduced.min() < -TOL:
            free[reduced.argmin()] = True
            continue
        error = max(
            abs(x.sum() - cap),
            abs(reduced[free]).max(),
            -reduced.min(),
            abs(x * reduced).max(),
        )
        if error > TOL:
            raise ArithmeticError("KKT residual above tolerance")
        return x[:-1], float(dual), float(error)
    raise ArithmeticError("No converged face")


def mix(operators, w):
    """Apply coefficients to stacked full scaled BA matrices."""
    weights = torch.as_tensor(w, dtype=torch.float64)
    return {
        k: (weights @ values.flatten(1)).reshape(values.shape[1:]).float()
        for k, values in operators.items()
    }


def kl(target, prediction):
    return float((target.exp() * (target - prediction)).sum(-1).mean())


def accept(base_kl, raw_kl):
    return raw_kl < base_kl - 1e-12


class OperatorSecantBank:
    def __init__(self, probe, training, operators):
        self.probe = probe
        self.operators = operators
        self.mean = torch.stack(training).exp().mean(0).log()
        self.d = torch.stack([(p - probe.base).flatten() for p in training], 1).numpy()
        self.gram = self.d.T @ self.d / len(self.d)

    def predict(self, target, cap, penalty):
        shift = (target - self.probe.base).flatten().numpy()
        h = self.gram + penalty * np.eye(self.d.shape[1])
        w, dual, error = solve(h, self.d.T @ shift / len(shift), cap)
        base = kl(target, self.probe.base)
        candidate = kl(target, self.probe.observe(mix(self.operators, w)))
        if not np.isfinite([base, candidate]).all():
            raise ArithmeticError("Nonfinite KL")
        take = accept(base, candidate)
        mass = float(w.sum())
        gated = mass if take else 0.0
        return {
            "raw_weights": w.tolist(),
            "raw_mass": mass,
            "gated_mass": gated,
            "cap": cap,
            "penalty": penalty,
            "cap_active": abs(mass - cap) <= 1e-6,
            "fraction_mass_gt_1": gated > 1 + 1e-6,
            "abstained": gated == 0,
            "kkt_residual": error,
            "cap_dual": dual,
            "base_kl": base,
            "candidate_kl": candidate,
            "probe_kl": candidate if take else base,
        }
