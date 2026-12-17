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
    from execution import APPROVALS, KEY, preflight

    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        epilog="confirm prompts without echo for human:<uuidv4> (canonical lowercase RFC 4122 UUIDv4, including the human: prefix).",
    )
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
    import modal

    state = preflight()
    approvals = modal.Dict.from_name(APPROVALS)
    approval_keys = approvals.keys()
    count = sum(isinstance(k, tuple) and k[0] == KEY for k in approval_keys)
    print(json.dumps({"key": KEY, "approvals": count, **state}, sort_keys=True))
    if any(state.values()):
        raise SystemExit("Existing confirmation state")
