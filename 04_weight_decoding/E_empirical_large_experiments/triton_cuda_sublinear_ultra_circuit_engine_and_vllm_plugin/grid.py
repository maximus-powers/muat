"""Workloads and GPU list prices. All durations in milliseconds."""

from __future__ import annotations

from itertools import product
from typing import Any

Row = dict[str, Any]
PRICE = {"L4": 206, "L40S": 553, "A100-80GB": 747}  # microdollars per second
PARTITIONS = {"L4": 8, "L40S": 4, "A100-80GB": 2}
WIDTH = 128
SAMPLES = 11
SKIPS = (0, 500, 788, 818, 1000)
BATCH = (1, 8, 32, 128, 512, 2048)
RANKS = (32, 64, 128)
SIDES = (64, 128, 256)
SLOTS = (0, 2, 4, 8, 16)
TYPES = ("float32", "bfloat16")
METHODS = (
    "eager",
    "compile",
    "graph",
    "peer",
    "unfolded",
    "product_router",
    "linear_router",
)
MODELS = ("7B", "14B", "32B", "70B", "ultra", "unfolded")
SEED = {"development": 48001, "heldout": 48991}


def sizes(panel: str) -> tuple[int, ...]:
    return BATCH if panel == "development" else (3, 17, 96, 384, 1024)


def context(panel: str) -> int:
    return 128 if panel == "development" else 193


def keys(panel: str, shard: int) -> list[tuple[str, int, int, int, int]]:
    return list(
        product(TYPES, SIDES, RANKS, (0, 2) if shard == 2 else (shard,), sizes(panel))
    )
