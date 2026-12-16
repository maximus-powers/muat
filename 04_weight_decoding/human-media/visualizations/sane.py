import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tooling"))
from plot_study import plot

if __name__ == "__main__":
    plot(
        HERE / "../../D_reproduced_medium_experiments/sane/README.md",
        "## CIFAR-10 CNN",
        "Warm-start",
        [
            ("Upstream Code Repro", "Upstream"),
            ("MUAT", "Probe conditioned"),
            ("Train-Fold Mean", "Training-mean code"),
        ],
        "CIFAR-10 warm-start accuracy",
        HERE / "sane.png",
    )
