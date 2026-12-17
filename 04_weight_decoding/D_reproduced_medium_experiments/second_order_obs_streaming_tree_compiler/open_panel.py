"""Evaluate the open ARC and dialogue panel in an isolated GPU process."""

import json
from pathlib import Path

from score_frozen import ROOT, read

if __name__ == "__main__":
    from worker import evaluate

    out = Path("/tmp/open")
    arms = evaluate(Path("/tmp/exports"), read(ROOT / "splits.json"), "open", out)
    (out / "arms.json").write_text(json.dumps(arms, allow_nan=False))
