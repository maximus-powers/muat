"""Make the vendored source layout available to SANE's absolute imports."""

import sys
from pathlib import Path

_source = str(Path(__file__).parent / "src")
if _source not in sys.path:
    sys.path.insert(0, _source)
