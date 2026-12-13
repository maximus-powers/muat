"""Import paths for the experiment package, the vendored sources, and helpers."""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = TESTS_DIR.parent

for _entry in (
    TESTS_DIR,
    EXPERIMENT_ROOT,
    EXPERIMENT_ROOT / "src",
    EXPERIMENT_ROOT / "src" / "fishfarm",
):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))
