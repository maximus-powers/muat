"""Inspect custody, run one independently authorized confirmation or export it."""

import argparse
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(
    1, str(STUDY.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness")
)

if __name__ == "__main__":
    from pilot.custody import key, preflight

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=["preflight", "confirm", "export"])
    args = parser.parse_args()
    if args.action == "confirm":
        from getpass import getpass

        from stage2_runner import launch

        print(launch(STUDY, getpass("Independent human approval token: ")))
        raise SystemExit
    if args.action == "export":
        from stage2_runner import export

        export(STUDY)
        raise SystemExit
    state = preflight(STUDY.name)
    print(json.dumps({"key": key(STUDY.name), **state}, sort_keys=True))
    if any(state.values()):
        raise SystemExit("Existing confirmation state")
