"""LightEval's built-in task with a pinned data selection and generation budget."""

import os
from dataclasses import replace
from pathlib import Path

from lighteval.tasks.tasks.math_500 import math_500

SUBSET = Path(os.environ["MATH_SUBSET"])
HAS_DEMOS = (SUBSET / "train.jsonl").is_file()

TASKS_TABLE = [
    replace(
        math_500,
        name="selected_math_500",
        hf_repo=str(SUBSET),
        generation_size=1536,
        stop_sequence=[],
        few_shots_split="train" if HAS_DEMOS else None,
        few_shots_select="sequential" if HAS_DEMOS else None,
    )
]
