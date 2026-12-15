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
    fig = art.canvas(
        "CIFAR-100 classifiers",
        "Pythia-70M LoRA adapters",
        "Paired follow-ups on reused panels. Lower KL, operator bounds and byte NLL are better. "
        "Six steps changed both horizon and token support.",
    )
    fig.text(0.035, 0.859, "KL in nats per image   /   Label accuracy", color=art.MUTED)
    fig.text(
        0.535, 0.859, "Cap 1   /   Pos0 and six-step observations", color=art.MUTED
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
        (0.52, "l_min", "Proposition 1   /   Operator L_min on 16 training adapters"),
        (0.17, "byte_nll", "Held-out answer loss   /   Nats per byte"),
    ):
        fig.text(0.535, y + 0.258, title, weight="bold", size=12)
        ax = art.axes(fig, (0.637, y, 0.32, 0.22), "x")
        ax.set(xlim=(0, 4.12), ylim=(3.7, -0.7), xticks=[0, 1, 2, 3, 4])
        ax.set_yticks([0.5, 2.5], ["Disjoint", "Skill pairs"])
        for j, panel in enumerate(adapters.values()):
            for k, (key, label, color) in enumerate(
                (("pos0", "Pos0", art.BLUE), ("six_step", "6-step", art.TEAL))
            ):
                value = panel[key][metric]
                i = 2 * j + k
                ax.barh(i, value, height=0.75, color=color)
                ax.text(
                    0.08, i, label, va="center", size=9.5, color="white", weight="bold"
                )
                ax.text(
                    max(value, panel["base"].get(metric, 0)) + 0.06,
                    i,
                    f"{value:.4f}",
                    va="center",
                    weight="bold",
                    size=10,
                )
            if metric == "byte_nll":
                base = panel["base"]["byte_nll"]
                ax.vlines(
                    base, j * 2 - 0.4, j * 2 + 1.4, color=art.RUST, ls="--", lw=1.8
                )
                ax.text(
                    -0.025,
                    2 * j + 0.96,
                    f"Base {base:.3f}",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="top",
                    size=9.5,
                    color=art.RUST,
                )
    art.save(fig, HERE / "overnight_decoding_progression")


if __name__ == "__main__":
    plot()
