"""Supplementary validation-only latency check for a frozen positive ridge penalty."""

from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch
from development import HERE, SEEN, STATE, Development
from fit import SEAL, recover, reserve
from weight_decoding.hillclimb_v2 import ARMS, centered, ridge_head, trunk

from tooling.harness.local_study import file_hash


def triangular_head(
    h: torch.Tensor, logp: torch.Tensor, regularizer: torch.Tensor
) -> torch.Tensor:
    """Two triangular solves for positive definite X'X + lambda I."""
    y = 2 * centered(logp)
    x0, y0 = h.mean(1, True), y.mean(1, True)
    x = h - x0
    gram = x.mT @ x + regularizer
    rhs = x.mT @ (y - y0)
    lower, _ = torch.linalg.cholesky_ex(gram, check_errors=False)
    tmp = torch.linalg.solve_triangular(lower, rhs, upper=False)
    w = torch.linalg.solve_triangular(lower.mT, tmp, upper=True)
    return torch.cat([w, y0 - x0 @ w], 1).mT.contiguous()


@torch.no_grad()
def run():
    reserve()
    plan = json.loads(SEAL.read_text())
    report = json.loads((HERE / "study_summary.json").read_text())
    if file_hash(SEAL) != report["seal_sha256"]:
        raise ValueError("Study manifest changed")
    item = next(r for r in plan["conditions"] if r["file"] == plan["selected"][ARMS[3]])
    model = recover(item)
    if model.penalty <= 0:
        raise ValueError("A positive penalty is required")
    regularizer = torch.eye(64, device="mps") * model.penalty
    data = Development()
    panel = []
    errors = []
    for graph in SEEN:
        p = data.validation[graph][0]
        h = trunk(data.probe, model.filters(p, graph, False), graph)
        for x, y in zip(h.split(1), p.split(1), strict=True):
            reference = ridge_head(x, y, model.penalty)
            other = triangular_head(x, y, regularizer)
            torch.testing.assert_close(reference, other, atol=1e-4, rtol=1e-4)
            errors.append(float((other - reference).abs().max()))
            panel.append((x, y))
    times = []
    for i in range(24 * 6):
        x, y = panel[i % 24]
        torch.mps.synchronize()
        start = time.perf_counter_ns()
        triangular_head(x, y, regularizer)
        torch.mps.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
    result = {
        "scope": "Supplementary, validation only. No test scores recomputed.",
        "seal_sha256": file_hash(SEAL),
        "source_sha256": file_hash(Path(__file__)),
        "warmups": 24,
        "samples": 120,
        "max_head_error": max(errors),
        "median_ms": float(np.median(times[24:])),
        "p95_ms": float(np.percentile(times[24:], 95)),
    }
    with (HERE / "ridge_latency.json").open("x") as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print(result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    with (STATE / "mac_preflagship.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
