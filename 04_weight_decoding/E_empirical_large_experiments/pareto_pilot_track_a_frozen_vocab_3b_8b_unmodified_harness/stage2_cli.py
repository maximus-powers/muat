"""Read-only inspection of the current reservation namespace."""

import argparse
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(
    0, str(STUDY.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness")
)

if __name__ == "__main__":
    from pilot.custody import key, preflight

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=["preflight"])
    parser.parse_args()
    state = preflight(STUDY.name)
    print(json.dumps({"key": key(STUDY.name), **state}, sort_keys=True))
    if any(state.values()):
        raise SystemExit("Existing confirmation state")
