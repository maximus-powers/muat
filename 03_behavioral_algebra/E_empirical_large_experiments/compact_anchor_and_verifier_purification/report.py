"""Render all development comparisons at fixed precision."""

import json

from resources import HERE


def report() -> None:
    root = HERE / "results"
    data = json.loads((root / "validation.json").read_text())
    intervals = json.loads((root / "validation_contrasts.json").read_text())
    metrics = data["metrics"]
    native = data["native"]
    lines = [
        "# Development validation",
        "",
        (
            "192 items in 48 orbits. Accuracy, four correct and agreement are percentages. "
            "Choice NLL uses the four-way softmax. Byte NLL uses the native full vocabulary and the correct continuation. Both use natural logs. H is prediction entropy in bits. Counts follow answer order 0 through 3. The best single row takes each metric separately. "
            "The full precision tables and native audit are in the adjacent JSON files."
        ),
        "",
        "| Contrast | Gain | Lower bound |",
        "| --- | ---: | ---: |",
    ]
    for name, entry in intervals.items():
        lines.append(f"| {name} | {entry['estimate']:+.6f} | {entry['lower']:+.6f} |")
    lines.extend(
        [
            "",
            (
                "A and C measure accuracy differences. B measures the reduction in NLL. "
                "The secondary comparison measures the difference in accuracy. Bounds use 10,000 paired "
                "orbit draws at one-sided alpha 0.025/3. These results are descriptive."
            ),
            "",
        ]
    )
    groups = {
        "Individual models and pooling": [
            k for k in metrics if k not in native and not k.startswith("target_")
        ]
        + ["small"],
        "Compiled targets": [k for k in metrics if k.startswith("target_")],
        "Standalone readouts": list(native),
    }
    for title, keys in groups.items():
        lines.extend(
            [
                f"## {title}",
                "",
                "| Method | Accuracy | Choice NLL | Byte NLL | Counts | H | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |",
                "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for k in keys:
            m = metrics[k]
            pred = data["predictions"].get(k)
            values = [
                k,
                f"{100 * m['accuracy']:.2f}",
                f"{m['nll']:.5f}",
                f"{m['byte_nll']:.5f}" if "byte_nll" in m else "",
                "/".join(map(str, pred["counts"])) if pred else "",
                f"{pred['entropy_bits']:.4f}" if pred else "",
                f"{100 * m['all_four']:.2f}",
                f"{100 * m['agreement']:.2f}",
            ]
            values += [
                f"{native[k][field]:.6f}" if field in native.get(k, {}) else ""
                for field in ("ppl", "ppl_ratio", "scale")
            ]
            values.append(f"{m['clr_rmse']:.5f}" if "clr_rmse" in m else "")
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")
    (root / "validation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report()
