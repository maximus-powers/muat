"""Offline replay requires only the standard library."""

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
    from qwen.custody import replay

    parser = argparse.ArgumentParser()
    parser.add_argument("--registry-commitment", "--claim-commitment")
    replay(HERE, parser.parse_args().registry_commitment)
