"""Render a compact comparison from a published Markdown results table."""

from pathlib import Path

import matplotlib.pyplot as plt


def plot(
    report: Path,
    section: str,
    metric: str,
    selections: list[tuple[str, str]],
    title: str,
    output: Path,
    *,
    row_filter: tuple[str, str] | None = None,
) -> None:
    lines = report.read_text().splitlines()
    start = lines.index(section) + 1
    header = next(i for i in range(start, len(lines)) if lines[i].startswith("|"))
    columns = [cell.strip() for cell in lines[header].strip("|").split("|")]
    values = {}
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip().replace("**", "").replace("`", "") for cell in line.strip("|").split("|")]
        if row_filter and cells[columns.index(row_filter[0])] != row_filter[1]:
            continue
        values[cells[0]] = float(cells[columns.index(metric)].rstrip("%"))
    labels = [label for _, label in selections]
    scores = [values[key] for key, _ in selections]
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    bars = ax.barh(labels, scores, color="#28647a")
    ax.invert_yaxis()
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dddddd")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(metric)
    ax.margins(x=0.18)
    ax.bar_label(bars, fmt="%.4g", padding=4)
    fig.savefig(output, dpi=150)
    plt.close(fig)
