"""Standard-library checks for exported paired decisions."""

from __future__ import annotations

import math
import random
from typing import Any

STREAM = "causal_error_stream"
SEARCH = "process_verified_tree"
CONTROLS = ("matched_flop_multi_sweep_s1", "matched_flop_best_of_b_s1")
COMPARATORS = (
    "weight_only_qr/" + STREAM,
    "wire/teacher_forcing",
    "shared_prior_polish",
)
FEATURES = (
    "shape_scale",
    "shape_scale_qr",
    "weight_only",
    "weight_only_qr",
    "wire",
    "wire_no_gram",
)
ARMS = (
    {f"{arm}/{s}" for arm in FEATURES for s in ("one_shot", STREAM, SEARCH)}
    | {"wire/" + s for s in (*CONTROLS, "teacher_forcing")}
    | {
        "unedited",
        "shared_prior_polish",
        "shuffled_delta_polish",
        "weight_only_qr_no_polish",
        "wire_no_polish",
    }
)


def lower(delta: tuple[int, ...]) -> int:
    rng = random.Random(34881)
    return sorted(sum(rng.choices(delta, k=len(delta))) for _ in range(10000))[99]


def assignment_gaps(rows: list[list[float]], perm: list[int]) -> tuple[int, int]:
    """Replay by shortest alternating cycle and two-best block subset costs."""
    n = len(perm)
    cost = [[round(v * 10**9) for v in row] for row in rows]
    # The best alternative differs by at least one alternating cycle.
    change = [[row[j] - row[perm[i]] for j in perm] for i, row in enumerate(cost)]
    dist = [r[:] for r in change]
    for k in range(n):
        for i in range(n):
            for j in range(n):
                dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
    gap = min(change[i][j] + dist[j][i] for i in range(n) for j in range(n) if i != j)
    if gap < 0:
        raise ValueError("Suboptimal assignment")
    gaps = []
    for label in range(2):
        ids = range(label, n, 2)
        best = {0: [0]}
        for i in ids:
            nxt: dict[int, list[int]] = {}
            for mask, values in best.items():
                for j in ids:
                    if not mask & (1 << j):
                        nxt.setdefault(mask | (1 << j), []).extend(
                            v + cost[i][j] for v in values
                        )
            best = {m: sorted(vs)[:2] for m, vs in nxt.items()}
        a, b = next(iter(best.values()))
        gaps.append(b - a)
    return gap, min(gaps)


def audit(panel: dict[str, Any], sealed: bool) -> dict[str, Any]:
    n = 16 if sealed else 8
    groups = panel["groups"]
    expected = {
        "edit",
        "Attention+SwiGLU",
        "SSM",
        "G_heldout_unseen" if sealed else "G_val_unseen",
    }
    drift = panel["twin_max"]
    if (
        set(groups) != expected
        or panel["zero_edit_exact"] is not True
        or not (
            0 <= drift["torch.float32"] < 1e-6
            and 0 <= drift["torch.float64"] < 1e-12
            and 0 < panel["active_peak_bytes"] < 2_000_000_000
        )
    ):
        raise ValueError("Invalid panel or numerical guard")
    summary = {}
    for name, g in groups.items():
        arms = g["arms"]
        flops = g["flops"]
        if (
            set(arms) != ARMS
            or set(flops) != {SEARCH, *CONTROLS}
            or len(set(flops.values())) != 1
            or type(flops[SEARCH]) is not int
            or flops[SEARCH] <= 0
        ):
            raise ValueError("Incomplete comparison")
        for arm in arms.values():
            rows = arm["cost"]
            if len(rows) != n or any(
                len(r) != n or any(not math.isfinite(x) or x < -1e-12 for x in r)
                for r in rows
            ):
                raise ValueError("Invalid KL matrix")
            hits = [
                int(row[i] == min(row) and row.count(row[i]) == 1)
                for i, row in enumerate(rows)
            ]
            if (
                hits != arm["correct"]
                or arm["kl"] != sum(row[i] for i, row in enumerate(rows)) / n
            ):
                raise ValueError("Decision drift")
            perm = arm["assignment"]
            unique = arm["global_gap"] > 0 and arm["domain_gap"] > 0
            if sorted(perm) != list(range(n)) or arm["identified"] != (
                unique and perm == list(range(n))
            ):
                raise ValueError("Invalid assignment")
            if assignment_gaps(rows, perm) != (arm["global_gap"], arm["domain_gap"]):
                raise ValueError("Assignment gap mismatch")
            for key, cap in (("calibration", 1.007), ("retention", 1.010)):
                if len(arm[key]) != n or any(not 0 < r <= cap for r in arm[key]):
                    raise ValueError("Retention violation")
        tree = arms["wire/" + SEARCH]["kl"]
        win = all(tree < arms["wire/" + c]["kl"] for c in CONTROLS)
        stream = arms["wire/" + STREAM]
        bounds = {
            c: lower(
                tuple(
                    x - y
                    for x, y in zip(stream["correct"], arms[c]["correct"], strict=True)
                )
            )
            for c in COMPARATORS
        }
        if win != g["tree_beats_both"] or bounds != g["paired_hit_lower_bound"]:
            raise ValueError("Comparison drift")
        summary[name] = {
            "tree_kl": tree,
            "stream_kl": stream["kl"],
            "hits": sum(stream["correct"]),
            "identified": stream["identified"],
            "tree_beats_both": win,
            "paired_hit_lower_bound": bounds,
            "positive_all": min(bounds.values()) > 0,
        }
    return summary
