from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tooling"))
from plot_study import plot  # noqa: E402

if __name__ == "__main__":
    plot(
        HERE / "../../E_empirical_large_experiments/llm_weight_decoding/README.md",
        "### 0.1.0 · Screening and Study A",
        "MAE",
        [
            ("weight_norm_metadata", "Weight norms"),
            ("probex", "Weight probe"),
            ("behavioral", "Behavioral features"),
        ],
        "Capability error on five held-out checkpoints",
        HERE / "llm_weight_decoding.png",
    )
