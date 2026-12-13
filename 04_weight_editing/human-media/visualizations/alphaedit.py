from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tooling"))
from plot_study import plot  # noqa: E402

if __name__ == "__main__":
    plot(
        HERE / "../../D_reproduced_medium_experiments/alphaedit/muat/README.md",
        "### Target preference",
        "S",
        [
            ("AlphaEdit", "Upstream"),
            ("AlphaEdit-StaticAnchor", "Static anchor"),
            ("AlphaEdit-CascadeCov", "Cascaded refresh"),
        ],
        "Target preference after 1,000 edits",
        HERE / "alphaedit.png",
        row_filter=("Edits", "1,000"),
    )
