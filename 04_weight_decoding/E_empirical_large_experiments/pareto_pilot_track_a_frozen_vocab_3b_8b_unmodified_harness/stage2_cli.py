"""Check custody or launch a separately approved single-use confirmation."""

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
    parser.add_argument("action", choices=["preflight", "confirm"])
    parser.add_argument("--approval-sha256")
    args = parser.parse_args()
    if (args.action == "confirm") != bool(args.approval_sha256):
        parser.error("Only confirm requires an approval digest")
    state = preflight(STUDY.name)
    print(json.dumps({"key": key(STUDY.name), **state}, sort_keys=True))
    if any(state.values()):
        raise SystemExit("Existing confirmation state")
    if args.action == "confirm":
        from reserved_launch import launch

        print(launch(STUDY, args.approval_sha256))
