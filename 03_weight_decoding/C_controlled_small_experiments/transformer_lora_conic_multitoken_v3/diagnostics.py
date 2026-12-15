"""Shared pairwise targets for finite separation on non-test adapters."""

from math import isinf, sqrt

import torch

from tooling.prescale_readiness.probe_separation import (
    separation as evaluate_probe_separation,
)


def distances(x, rms=True):
    flat = x.double().flatten(1)
    matrix = torch.cdist(flat, flat, compute_mode="donot_use_mm_for_euclid_dist")
    return matrix.numpy() / (sqrt(flat.shape[1]) if rms else 1)


def diagnostic(operators, profiles, signals):
    targets = {
        "operator_frobenius": distances(
            torch.cat([t.flatten(1) for t in operators.values()], 1), False
        ),
        "validation_byte_nll_rms": distances(
            torch.tensor(profiles, dtype=torch.float64)
        ),
    }
    result = {
        "epsilon": 0,
        "tol": 1e-12,
        "profiles": profiles,
        "targets": {k: v.tolist() for k, v in targets.items()},
        "rows": {},
    }
    for row, observations in signals.items():
        values = torch.stack(observations)
        gaps = distances(values)
        info = {
            "positions": len(values[0]),
            "dimensions": values[0].numel(),
            "probe_rms": gaps.tolist(),
        }
        for n in (16, 20):
            table = {}
            for k, delta in targets.items():
                outcome = evaluate_probe_separation(
                    delta[:n, :n], 0.0, panel=gaps[:n, :n], tol=1e-12
                )
                table[k] = {
                    "l_min": "Infinity" if isinf(outcome.l_min) else outcome.l_min,
                    "violations": outcome.violations,
                    "exact_collisions": outcome.exact_collisions,
                    "numeric_overflow": outcome.numeric_overflow,
                }
            info[str(n)] = table
        result["rows"][row] = info
    return result
