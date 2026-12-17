"""Select exact reserved questions through LightEval's native task filter."""

import hashlib
from dataclasses import replace
from functools import partial
from typing import Any

from lighteval.tasks.tasks.aime import aime24, aime25
from lighteval.tasks.tasks.math_500 import math_500

from pilot.replay import read
from reserved_data import LIGHT, PILOT, STATE


def include(row: dict[str, Any], *, keys: frozenset[str]) -> bool:
    return hashlib.sha256(row["problem"].encode()).hexdigest() in keys


TASKS_TABLE = [
    replace(
        cfg,
        name=cfg.name + "_reserved",
        hf_revision=read(PILOT / "sources.json")[cfg.name]["revision"],
        hf_filter=partial(include, keys=frozenset(read(STATE / "inputs" / cfg.name))),
    )
    for cfg in (aime24, aime25, math_500)
    if cfg.name in LIGHT
]
