"""Render classifier and adapter progress from the committed study receipts."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from tooling.prescale_readiness import figures as art
from tooling.prescale_readiness import post_hillclimb_scorecard as report


def plot() -> None:
    source = report.Receipts(ROOT)
    classifiers = report.cifar100(source, source.read(report.BASELINE))
    adapters = report.lora(source)
    pairs = adapters["compositional"]["v4"]
    scores = pairs["refined"]
    fig = art.canvas(
        "CIFAR-100 classifiers",
        "Pythia-70M LoRA adapters",
        f"3B-v4 skill pairs   /   {scores['token_accuracy']:.2%} token accuracy, {scores['exact_accuracy']:.0%} exact answers. "
        f"Refinement helped {pairs['improved_units']}/4 pairs. S1+S5 supplied {pairs['gain_share_s1_s5']:.1%} of the net gain over linear.",
    )
    fig.text(0.035, 0.859, "KL in nats per image   /   Label accuracy", color=art.MUTED)
    fig.text(
        0.535, 0.859, "Cap 1   /   Lower bounds and losses are better", color=art.MUTED
    )
    arms = [
        ("sane", "SANE", art.GRAY),
        ("ridge", "Probe ridge", art.BLUE),
        ("strict", "ReZero strict", art.BLUE),
        ("augmented", "Skip augmented", art.TEAL),
    ]
    for y, split, title in (
        (0.52, "split1", "Split 1   /   Familiar layouts"),
        (0.17, "residual_unseen", "Split 2   /   Unseen residual layout"),
    ):
        fig.text(0.035, y + 0.258, title, weight="bold", size=12)
        fig.text(0.462, y + 0.258, "Accuracy", ha="right", size=10, color=art.MUTED)
        ax = art.axes(fig, (0.155, y, 0.252, 0.22), "x")
        rows = classifiers[split]
        origin = rows["origin"]["kl"]
        ax.axvline(origin, color=art.RUST, ls="--", lw=1.4, zorder=3)
        ax.set(xlim=(0, 2.65), ylim=(3.55, -0.55), xticks=[0, 0.5, 1, 1.5, 2])
        ax.set_yticks(range(len(arms)), [name for _, name, _ in arms])
        for i, (key, _, color) in enumerate(arms):
            r = rows[key]
            ax.barh(i, r["kl"], height=0.56, color=color)
            ax.text(
                r["kl"] - 0.045,
                i,
                f"{r['kl']:.3f}",
                va="center",
                ha="right",
                color="white",
                weight="bold",
                size=10,
            )
            ax.text(
                1.22,
                i,
                f"{r['student_accuracy']:.2%}",
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
                weight="bold",
            )
        ax.text(
            origin,
            1.016,
            f"Zero weights {origin:.3f}",
            ha="center",
            color=art.RUST,
            transform=ax.get_xaxis_transform(),
            size=9.5,
        )
    for y, metric, title in (
        (0.52, "l_min", "Operator L_min   /   16 training adapters"),
        (0.17, "byte_nll", "Answer loss   /   Nats per byte"),
    ):
        fig.text(0.535, y + 0.258, title, weight="bold", size=12)
        ax = art.axes(fig, (0.637, y, 0.32, 0.22), "x")
        methods = [("pos0", "Pos0", art.BLUE), ("six_step", "6-step", art.TEAL)]
        if metric == "byte_nll":
            methods = [
                ("base", "Base", art.GRAY),
                ("six_step", "Linear", art.BLUE),
                ("refined", "Refined", art.TEAL),
            ]
        n = len(methods)
        ax.set(xlim=(0, 3.75), ylim=(2 * n - 0.25, -0.65), xticks=[0, 1, 2, 3])
        ax.set_yticks(
            [(n - 1) / 2, (n - 1) / 2 + n + 0.25], ["Disjoint", "Skill pairs"]
        )
        for j, panel in enumerate(adapters.values()):
            for k, (key, label, color) in enumerate(methods):
                value = (panel["v4"] if key == "refined" else panel)[key][metric]
                i = (n + 0.25) * j + k
                ax.barh(i, value, height=0.82, color=color)
                ax.text(
                    0.08, i, label, va="center", size=9.5, color="white", weight="bold"
                )
                ax.text(
                    value + 0.06, i, f"{value:.4f}", va="center", weight="bold", size=10
                )
    art.save(fig, HERE / "overnight_decoding_progression")


if __name__ == "__main__":
    plot()
