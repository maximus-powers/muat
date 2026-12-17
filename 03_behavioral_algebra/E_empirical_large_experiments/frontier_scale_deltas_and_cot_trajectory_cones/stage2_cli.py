"""Read-only preflight by default. Scoring requires an independent approval."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    from cone_eval.custody import encode
    from cone_eval.jobs import dispatch

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["preflight", "score"], default="preflight", nargs="?"
    )
    parser.add_argument("--approval")
    args = parser.parse_args()
    if args.action == "score" and not args.approval:
        parser.error("Missing approval")
    result = dispatch(HERE, args.action, args.approval or "")
    if args.action == "score":
        with (HERE / "results/heldout.json").open("xb") as f:
            f.write(encode(result))
    else:
        print(result)
