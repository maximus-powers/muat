"""Run the bound preflight, authorized score, or read-only export."""

import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMON = (
    ROOT.parents[2]
    / "03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream"
)


def configure() -> None:
    repo = ROOT.parents[2]
    sys.path[:0] = [
        str(COMMON),
        str(repo / "02_behavioral_fingerprinting/behavioral-fingerprinting/src"),
        str(repo / "03_behavioral_algebra/behavioral-algebra/src"),
        str(repo / "04_weight_decoding/weight-decoding/src"),
    ]


if __name__ == "__main__":
    configure()
    import_module("runtime").main()
