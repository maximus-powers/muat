from __future__ import annotations

import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_ROOT / "src"
for candidate_path in (STUDY_ROOT, SRC_DIR):
    if str(candidate_path) not in sys.path:
        sys.path.insert(0, str(candidate_path))
