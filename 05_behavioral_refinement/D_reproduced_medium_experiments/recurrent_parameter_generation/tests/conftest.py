"""Resolve the sibling experiment packages when pytest starts at the repo root."""

import sys
from pathlib import Path

study = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(study.parent),
    str(study.parents[1] / "C_controlled_small_experiments"),
]
