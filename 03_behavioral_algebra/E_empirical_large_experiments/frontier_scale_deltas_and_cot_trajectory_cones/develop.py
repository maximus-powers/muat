"""Reproduce the open measurements with immutable checkpoint inputs."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    from cone_eval.custody import encode, layout
    from cone_eval.jobs import dispatch, freeze

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["screen", "canaries", "develop", "freeze"])
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(HERE)
    elif args.action == "develop":
        for label in sorted(layout(HERE), key=lambda k: k.endswith("/cone")):
            path = HERE / "results" / (label.replace("/", "_") + ".json")
            if not path.exists():
                row = dispatch(HERE, "develop", label)
                with path.open("xb") as f:
                    f.write(encode(row))
    else:
        for name, result in dispatch(HERE, args.action).items():
            (HERE / "results" / (name + ".json")).write_bytes(encode(result))
