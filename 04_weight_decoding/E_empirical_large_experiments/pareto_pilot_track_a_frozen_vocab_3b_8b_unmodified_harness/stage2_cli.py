"""Inspect custody or launch an independently approved confirmation."""

import argparse
import json
from getpass import getpass
from pathlib import Path

from pilot.custody import key, preflight

STUDY = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__,
        epilog="confirm prompts without echo for human:<uuidv4> (canonical lowercase RFC 4122 UUIDv4, including the human: prefix).",
    )
    parser.add_argument("action", choices=["preflight", "confirm"])
    args = parser.parse_args()
    if args.action == "confirm":
        from reserved_launch import human_token, launch

        token = human_token(getpass("Independent human approval token: "))
        print(launch(STUDY, token))
        return
    import modal

    from pilot.custody import RESOURCES
    from reserved_coordinator import APPROVALS

    state = preflight(STUDY.name)
    state["execution"] = int(
        modal.Dict.from_name(RESOURCES[STUDY.name][1]).contains(
            (key(STUDY.name), "execution")
        )
    )
    approvals = modal.Dict.from_name(APPROVALS)
    approval_keys = approvals.keys()
    count = sum(isinstance(k, tuple) and k[0] == key(STUDY.name) for k in approval_keys)
    print(
        json.dumps(
            {"key": key(STUDY.name), "approvals": count, **state}, sort_keys=True
        )
    )
    if any(state.values()):
        raise SystemExit("Existing confirmation state")


if __name__ == "__main__":
    main()
