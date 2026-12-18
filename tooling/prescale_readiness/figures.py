"""Common layout and deterministic export for paired study figures."""

from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

INK = "#152f42"
MUTED = "#536879"
BLUE = "#28647a"
TEAL = "#007767"
RUST = "#ae481c"
GRAY = "#8092a1"
GRID = "#dce5e9"


def canvas(left: str, right: str, note: str) -> Figure:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.labelcolor": MUTED,
            "svg.hashsalt": "paired-studies",
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(14, 7.4), facecolor="white")
    for x, letter, title in ((0.035, "A", left), (0.535, "B", right)):
        fig.text(x, 0.92, letter, weight="bold", size=14, color=TEAL)
        fig.text(x + 0.029, 0.92, title, weight="bold", size=16)
    for xs, ys in (([0.5, 0.5], [0.142, 0.94]), ([0.035, 0.965], [0.105, 0.105])):
        fig.add_artist(Line2D(xs, ys, color=GRID, lw=1))
    fig.text(0.035, 0.045, note, size=10.5, color=MUTED)
    return fig


def axes(
    fig: Figure,
    rect: tuple[float, float, float, float],
    grid: Literal["x", "y", "both"],
) -> Axes:
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=7, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return ax


def save(fig: Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=200, metadata={"Software": "Matplotlib"})
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None, "Creator": "Matplotlib"})
    # Matplotlib leaves spaces before line breaks inside SVG path data.
    svg.write_text(
        "".join(line.rstrip() + "\n" for line in svg.read_text().splitlines())
    )
    plt.close(fig)
