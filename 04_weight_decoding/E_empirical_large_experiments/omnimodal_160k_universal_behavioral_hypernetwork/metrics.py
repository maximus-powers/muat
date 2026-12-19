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
