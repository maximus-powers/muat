"""Study paths and paired assignment diagnostics."""

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from scipy.optimize import linear_sum_assignment
from torch import Tensor

ROOT = Path(__file__).resolve().parent
STATE = Path("/vol/refinement_state/unstarved_chunked_hypernetwork_bakeoff")
RESULTS = ROOT / "results"


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p: Path, obj: object) -> None:
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def kl(t: Tensor, s: Tensor) -> Tensor:
    return (t.softmax(-1) * (t.log_softmax(-1) - s.log_softmax(-1))).sum(-1)


def shuffle(n: int) -> list[int]:
    rng = random.Random(728)
    a = list(range(n))
    if n < 2:
        raise ValueError("Need at least two subjects")
    while any(i == j for i, j in enumerate(a)):
        rng.shuffle(a)
    return a


def assignment(cost: Tensor) -> dict[str, Any]:
    # Rows are targets. Compare the inferred bijection with random labels.
    n = len(cost)
    matrix = cost.detach().cpu().double().numpy()
    if cost.shape != (n, n) or not cost.isfinite().all():
        raise ValueError("invalid cost")
    _, matched = linear_sum_assignment(matrix)
    optimum = matrix[range(n), matched].sum()
    unique = True
    for i, j in enumerate(matched):
        trial = matrix.copy()
        trial[i, j] = math.inf
        a, b = linear_sum_assignment(trial)
        if trial[a, b].sum() <= optimum + 1e-10:
            unique = False
    hits = sum(int(i == j) for i, j in enumerate(matched))
    d = [1, 0]
    for k in range(2, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    count = sum(math.comb(n, k) * d[n - k] for k in range(hits, n + 1))
    return {
        "matches": matched.tolist(),
        "correct": hits,
        "accuracy": hits / n,
        "unique": unique,
        "p": count / math.factorial(n) if unique else 1.0,
        "cost": matrix.tolist(),
    }
