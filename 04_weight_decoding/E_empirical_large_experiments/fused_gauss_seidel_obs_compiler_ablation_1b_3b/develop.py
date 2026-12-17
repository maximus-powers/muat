"""Record open measurements before freezing the scorer."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(
        0,
        str(
            HERE.parents[2]
            / "04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b"
        ),
    )
    from upstream.custody import encode, layout
    from upstream.jobs import dispatch, freeze

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["screen", "develop", "freeze"])
    args = parser.parse_args()
    if args.action == "screen":
        print(dispatch(HERE, "screen"))
    elif args.action == "freeze":
        freeze(HERE)
    else:
        for label in layout(HERE):
            name = label.replace("/", "_") + ".json"
            path = HERE / "results" / name
            if not path.exists():
                result = dispatch(HERE, args.action, label)
                with path.open("xb") as f:
                    f.write(encode(result))
