from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tooling"))
from plot_study import plot  # noqa: E402

if __name__ == "__main__":
    plot(
        HERE / "../../D_reproduced_medium_experiments/probex/README.md",
        "#### ResNet → DINO FP32",
        "Macro ROC-AUC",
        [
            ("ProbeX-Paper128", "Weight probe"),
            ("Concept-Targeted", "Concept probes"),
            ("Concept-Shuffled", "Shuffled concepts"),
        ],
        "Class membership across architectures",
        HERE / "probex.png",
    )
