from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tooling"))
from plot_study import plot  # noqa: E402

if __name__ == "__main__":
    plot(
        HERE / "../../D_reproduced_medium_experiments/text_to_lora/README.md",
        "### Official Text-to-LoRA checkpoint on OpenBookQA",
        "Accuracy",
        [
            ("Base, adapter disabled", "Base"),
            ("Released Text-to-LoRA, eval_descs", "Released adapter"),
        ],
        "OpenBookQA accuracy (%)",
        HERE / "text_to_lora.png",
    )
