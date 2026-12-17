"""Select pinned documents using LightEval's dataset filter, preserving all task logic."""

import hashlib
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from lighteval.tasks.tasks.aime import aime24, aime25
from lighteval.tasks.tasks.math_500 import math_500

HERE = Path(__file__).parent
SOURCES = json.loads((Path("/opt/packages/pilot/sources.json")).read_text())
RESERVED = os.environ.get("RESERVED_MAPPING")
MAPPING = json.loads(
    (Path(RESERVED) if RESERVED else HERE / "light_ids.json").read_text()
)


def selected(row: dict[str, Any], *, task: str) -> bool:
    return hashlib.sha256(row["problem"].encode()).hexdigest() in MAPPING[task]


TASKS_TABLE = [
    replace(
        cfg,
        name=cfg.name + ("_reserved" if RESERVED else "_open"),
        hf_revision=SOURCES[cfg.name]["revision"],
        hf_filter=partial(selected, task=cfg.name),
    )
    for cfg in (aime24, aime25, math_500)
    if cfg.name in MAPPING
]
