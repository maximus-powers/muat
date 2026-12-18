"""Use the native LightEval tasks with a pinned dataset and question-only filter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from lighteval.tasks.tasks.aime import aime24, aime25
from lighteval.tasks.tasks.math_500 import math_500

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
OPEN = json.loads((HERE / "open_ids.json").read_text())["lighteval"]


def accepts(row: dict[str, Any], name: str) -> bool:
    return hashlib.sha256(row["problem"].encode()).hexdigest() in OPEN[name]


TASKS_TABLE = [
    replace(
        cfg,
        name=cfg.name + "_open",
        hf_revision=SOURCES[cfg.name]["revision"],
        hf_filter=partial(accepts, name=cfg.name),
    )
    for cfg in (aime24, aime25, math_500)
]
