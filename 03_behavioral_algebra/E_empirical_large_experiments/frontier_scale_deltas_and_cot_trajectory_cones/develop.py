"""Record open measurements before freezing the scorer."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    from cone_eval.custody import encode, layout
    from cone_eval.jobs import dispatch, freeze

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["screen", "capture", "develop", "freeze"])
    args = parser.parse_args()
    if args.action == "screen":
        print(dispatch(HERE, "screen"))
    elif args.action == "freeze":
        freeze(HERE)
    else:
        labels = (
            [str(i) for i in range(2, 14)]
            if args.action == "capture"
            else list(layout(HERE))
        )
        for label in labels:
            name = (
                "capture_" + label
                if args.action == "capture"
                else label.replace("/", "_")
            ) + ".json"
            path = HERE / "results" / name
            if not path.exists():
                result = dispatch(HERE, args.action, label)
                with path.open("xb") as f:
                    f.write(encode(result))
