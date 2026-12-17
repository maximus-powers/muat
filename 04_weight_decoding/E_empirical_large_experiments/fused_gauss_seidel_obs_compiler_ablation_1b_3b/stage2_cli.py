"""Read-only preflight by default. Scoring requires an independent approval."""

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
    from qwen.custody import commitment, encode, key, require
    from qwen.jobs import REGISTRY, dispatch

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
        import modal

        registry = modal.Dict.from_name(REGISTRY, create_if_missing=False)
        saved = registry.get(key(HERE) + ":commitment")
        require(saved == commitment(result), "Independent registry commitment mismatch")
        with (HERE / "results/heldout.json").open("xb") as f:
            f.write(encode(result))
        with (HERE / "results/heldout_commitment.sha256").open(
            "x", encoding="ascii"
        ) as f:
            f.write(saved + "\n")
    else:
        print(result)
