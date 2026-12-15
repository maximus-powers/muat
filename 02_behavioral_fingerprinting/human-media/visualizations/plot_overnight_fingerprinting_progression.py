"""Compare grouped development predictions with the fixed reserved fits."""

import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

mpl.use("Agg")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from tooling.prescale_readiness import figures as art
from tooling.prescale_readiness import post_hillclimb_scorecard as report

TARGETS = {
    "T1_accuracy_8d": "T1   Accuracy",
    "T3_item_contrasts_768d": "T3   Contrasts",
    "open_domain": "Text   Level",
    "open_items": "Text   Items",
    "open_relative": "Text   Relative",
}
SHADES = LinearSegmentedColormap.from_list("skill", ["#a6401b", "#f2f5f7", art.TEAL])


def plot() -> None:
    source = report.Receipts(ROOT)
    baseline = source.read(report.B1, report.INPUTS[report.B1])
    first = source.read(
        f"{report.PROBES}/probe_hillclimb_v2/dev_2a_freeze_manifest.json"
    )
    dev = source.read(f"{report.JOINT}/dev_2b_freeze_manifest.json")
    held = report.lockbox(source)["cohorts"]
    protocol = first["protocol"]
    if source.inputs[report.B1] != protocol["summary_sha256"]:
        raise ValueError("B1 and the development split differ")
    fig = art.canvas(
        f"Development   /   {len(protocol['development'])} families",
        f"Reserved   /   {len(protocol['lockbox'])} families",
        f"B1 previously covered all {baseline['coverage']['families']} families.   "
        "Pooled R² vs training mean. Rust below zero, teal above. Color saturates at ±1.   "
        "Text level = uncentered domain byte NLL.",
    )
    for side, subtitle in enumerate(("Leave one family out", "Fixed development fits")):
        x = 0.035 + side * 0.5
        fig.text(x, 0.864, subtitle, color=art.MUTED)
        for i, (key, cohort) in enumerate(held.items()):
            group = dev["cohorts"][key]
            n = cohort["b1"]["rows"] if side else len(group["allowed_indices"])
            opened = (
                cohort["open"] if side else group["open_support"]["verified_primary"]
            )
            rows = opened["rows"] if side else opened["N_eligible"]
            families = opened["families"] if side else opened["N_families_eligible"]
            y = 0.81 - i * 0.353
            label = "Parent-deduplicated" if i else "Full cohort"
            fig.text(x, y, label, weight="bold", size=11.5)
            fig.text(
                x + 0.43,
                y,
                f"B1 {n}   /   Text {rows} in {families} families",
                ha="right",
                size=10,
                color=art.MUTED,
            )
            ax = fig.add_axes((x, y - 0.306, 0.43, 0.278))
            ax.set(xlim=(-1.72, 5.05), ylim=(5, -0.65))
            ax.axis("off")
            for col, header in enumerate(("Col 0", "2A", "2B", "Mask", "2B arm")):
                ax.text(
                    col + 0.5,
                    -0.32,
                    header,
                    ha="center",
                    va="center",
                    weight="bold",
                    color=art.MUTED,
                    size=10,
                )
            for row, (name, title) in enumerate(TARGETS.items()):
                arms = cohort["targets"][name]
                ax.text(-1.72, row + 0.5, title, va="center", size=10.5)
                ax.text(
                    4.5,
                    row + 0.5,
                    arms["wave2b"]["arm"].split("/")[0],
                    ha="center",
                    va="center",
                    size=10,
                )
                for col, arm in enumerate(("col0", "wave2a", "wave2b", report.MASK)):
                    entry = arms[arm]
                    fit = group["targets"][name]["ladder"][entry["arm"]]
                    score = entry["r2"] if side else fit["pooled_grouped_r2"]
                    ax.add_patch(
                        Rectangle(
                            (col, row),
                            1,
                            1,
                            facecolor=SHADES((score + 1) / 2),
                            edgecolor="white",
                            linewidth=1.8,
                        )
                    )
                    ax.text(
                        col + 0.5,
                        row + 0.5,
                        f"{score:.4f}",
                        ha="center",
                        va="center",
                        weight="bold",
                        size=9.5,
                        color="white" if abs(score) > 0.62 else art.INK,
                    )
    art.save(fig, HERE / "overnight_fingerprinting_progression")


if __name__ == "__main__":
    plot()
