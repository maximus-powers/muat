"""Portable outcome definitions. The unit of analysis is one paired prediction."""

from __future__ import annotations
import hashlib
import math
import json
from typing import Any

Row = dict[str, Any]
ARMS = (
    "same_family_text_only",
    "all_architecture_text_only",
    "omnimodal_10k_subset",
    "omnimodal_160k_nonlinear_full",
    "rank2_linear_stitch_bottleneck",
    "shuffled_modality_bridge",
    "direct_obs_svd_retrieval",
)
SEEDS = (49, 149, 249)
STEPS = 384
LOCKED = "f1bd44a319b01f58d2fbcd9c763aa14a184bfb394c546b588a2853c2972a5f75"
MODES = ("nonlinear_cross_attention",) * 4 + ARMS[4:]
CHARTS = (
    "causal_text_llm",
    "bidirectional_encoder",
    "vision_encoder_diffusion",
    "audio_speech",
    "vision_language_vlm",
    "ssm_recurrent",
)


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def pack(x: Any) -> bytes:
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def summary(rows: list[list[float]]) -> Row:
    need(bool(rows), "empty panel")
    n = sum(r[0] for r in rows)
    sse = math.fsum(r[1] for r in rows)
    total = math.fsum(r[2] for r in rows)
    centers = zip(*(r[4:] for r in rows), strict=True)
    centered = total - sum(math.fsum(column) ** 2 / len(rows) for column in centers)
    return dict(
        count=len(rows),
        mse=sse / n,
        r2=1 - sse / centered if centered > 1e-9 and len(rows) > 1 else None,
        cosine=math.fsum(r[3] for r in rows) / len(rows),
    )


def paired(differences: list[float]) -> Row:
    """One-sided exact paired sign test and paired bootstrap interval for the mean."""
    import random

    n = len(differences)
    need(n > 0 and all(map(math.isfinite, differences)), "paired observations")
    wins = sum(x > 0 for x in differences)
    losses = sum(x < 0 for x in differences)
    m = wins + losses
    p = sum(math.comb(m, k) for k in range(wins, m + 1)) / (1 << m)
    rng = random.Random(49)
    means = sorted(math.fsum(rng.choices(differences, k=n)) / n for _ in range(4000))
    return dict(
        n=n,
        wins=wins,
        losses=losses,
        delta=math.fsum(differences) / n,
        paired_ci95=[means[99], means[3899]],
        p_greater=p,
    )


def holm(values: dict[str, float]) -> dict[str, float]:
    adjusted = {}
    running = 0.0
    for i, name in enumerate(sorted(values, key=values.__getitem__)):
        p = values[name]
        need(0 <= p <= 1, "probability")
        running = max(running, min(1.0, (len(values) - i) * p))
        adjusted[name] = running
    return adjusted


SUITES = ("mmlu_pro", "chartqa")
RETENTION_FLOOR = 0.0


def decision(comparisons: Row, retention: Row, *, independent: bool) -> Row:
    """All primary contrasts share one family. Retention is a separate floor."""
    need(
        set(comparisons) == {*ARMS[4:], *SUITES} and set(retention) == set(SUITES),
        "comparison family",
    )
    adjusted = holm({k: v["p_greater"] for k, v in comparisons.items()})
    results = {
        k: dict(**v, holm_p=adjusted[k], passed=adjusted[k] < 0.05 and v["delta"] > 0)
        for k, v in comparisons.items()
    }
    retained = all(r["delta"] >= RETENTION_FLOOR for r in retention.values())
    passed = retained and all(results[s]["passed"] for s in SUITES)
    return dict(
        comparisons=results,
        retention=retention,
        retention_floor=RETENTION_FLOOR,
        retention_pass=retained,
        independent_behavior=independent,
        joint_behavioral_criteria_met=passed,
        confirmed_joint_behavioral_gain=independent and passed,
    )


def vector(x: Any, width: int) -> None:
    need(
        isinstance(x, list)
        and len(x) == width
        and all(type(v) in (int, float) and -1e100 < v < 1e100 for v in x),
        "finite coordinates",
    )


def fidelity(
    truth: list[list[float]], predictions: list[list[float]], width: int
) -> Row:
    n = len(truth)
    need(n > 0 and len(predictions) == n, "paired predictions")
    errors = []
    cosines = []
    for y, p in zip(truth, predictions, strict=True):
        vector(y, width)
        vector(p, width)
        dot = math.fsum(a * b for a, b in zip(y, p, strict=True))
        scale = math.sqrt(math.fsum(a * a for a in y)) * math.sqrt(
            math.fsum(b * b for b in p)
        )
        cosine = dot / scale if scale else 0.0
        need(abs(dot) <= scale * (1 + 1e-9) and abs(cosine) <= 1 + 1e-9, "cosine")
        cosines.append(cosine)
        errors.append(math.fsum((a - b) ** 2 for a, b in zip(y, p, strict=True)))
    sse = math.fsum(errors)
    center = [math.fsum(col) / n for col in zip(*truth, strict=True)]
    tss = math.fsum(
        (x - m) ** 2 for row in truth for x, m in zip(row, center, strict=True)
    )
    mse = sse / (n * width)
    need(mse >= 0 and math.isfinite(mse) and math.isfinite(tss), "residuals")
    return dict(
        sse=sse,
        mse=mse,
        cosine=math.fsum(cosines) / n,
        tss=tss,
        r2=1 - sse / tss if n > 1 and tss > 0 else None,
    )
