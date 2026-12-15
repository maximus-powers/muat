"""Render compact Markdown tables from saved item-level results."""

import json
from pathlib import Path

from scoring import summarize

HERE = Path(__file__).resolve().parent


def cell(summary: dict, rate: bool = False) -> str:
    def number(x: float) -> str:
        return f"{100 * x:.1f}" if rate else f"{x:.4g}"

    lo, hi = summary["ci"]
    return f"{number(summary['estimate'])} [{number(lo)}, {number(hi)}]"


def report() -> str:
    frozen = json.loads((HERE / "dev_freeze_manifest.json").read_text())
    lines = [
        "# Editing and merging results",
        "",
        "## Planted six-block transformer",
        "",
        "| Edits | Method | Flip % | LOEO % | Max anchor drift |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for r in json.loads((HERE / "planted.json").read_text()):
        lines.append(
            f"| {r['size']} | {r['method']} | {100 * r['batch_flip_rate']:.1f} | "
            f"{100 * r['loeo_causal_flip_rate']:.1f} | {r['anchor_drift']:.3g} |"
        )
    for repo, meta in frozen["models"].items():
        path = HERE / (repo.split("/")[1] + ".json")
        results = json.loads(path.read_text())
        chosen = meta["editing"]["chosen"]
        merge = meta["merging"]
        lines += [
            "",
            f"## {repo}",
            "",
            (
                f"Selected layers {chosen['blocks']} (zero-based), relative ridge "
                f"{chosen['ridge']}, covariance cutoff {chosen['cutoff']}."
            ),
            "",
            "Brackets give 95% item bootstrap intervals. Interference uses logits.",
            "",
            "| Edits | Arm | Flip % | LOEO % | Paraphrase % | PPL | Interference |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in results["edits"]:
            metrics = r["summary"]
            cells = [cell(metrics[k], True) for k in ("flips", "causal", "paraphrase")]
            cells += [cell(metrics[k]) for k in ("anchor_ppl", "interference")]
            lines.append(f"| {r['size']} | {r['arm']} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "### Sequential minus middle-layer baseline",
            "",
            "Paired differences use the same resampled rows in both arms.",
            "",
            "| Edits | LOEO difference in percentage points | Anchor PPL difference |",
            "| ---: | ---: | ---: |",
        ]
        for n in (8, 16, 32):
            rows = [r for r in results["edits"] if r["size"] == n]
            ref, seq = rows[1], rows[3]
            settings = frozen["settings"]
            pairs = summarize(
                seq["items"],
                ref["items"],
                settings["bootstrap_draws"],
                settings["seed"] + n,
            )
            cells = []
            for name in ("causal", "anchor_ppl"):
                diff = pairs[name]["estimate"] - ref["summary"][name]["estimate"]
                cells.append(
                    cell(
                        {"estimate": diff, "ci": pairs[name]["difference_ci"]},
                        name == "causal",
                    )
                )
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "### Domain transfer",
            "",
            (
                f"Arithmetic scale {merge['scale']}, TIES density {merge['density']}. "
                "Lower values are better. Domain losses are nats per completion byte."
            ),
            "",
            "| Arm | JSON | Units | Mean | English PPL |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for r in results["merges"]:
            lines.append(
                f"| {r['arm']} | {r['a']:.4f} | {r['b']:.4f} | "
                f"{(r['a'] + r['b']) / 2:.4f} | {r['anchor_ppl']:.2f} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (HERE / "RESULTS.md").write_text(report())
