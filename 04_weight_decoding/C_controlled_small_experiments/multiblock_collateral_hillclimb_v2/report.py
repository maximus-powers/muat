"""Summarize sealed observations without rerunning model selection."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = (
    "Base",
    "Col 0 SingleBlock",
    "Col 1 SequentialMultiBlock",
    "Expanded all tokens",
    "Prefix context only",
    "Tikhonov cap only",
    "Combined",
)


def metrics(row: dict) -> tuple[int, int, int, float]:
    data = row["items"]
    return (
        sum(data["flips"]),
        sum(data["causal"]),
        int(2 * sum(data["paraphrase"])),
        math.exp(sum(data["nll"]) / sum(data["tokens"])),
    )


def comparisons(group: list) -> list[str]:
    primary = group[-1]
    n = primary["size"]
    lines = []
    for index in (1, 2, 3, 4, 5):
        reference = group[index]
        summary = primary["paired"][reference["arm"]]
        cells = []
        for j, key in enumerate(("flips", "causal", "paraphrase", "anchor_ppl")):
            a, b = metrics(primary)[j], metrics(reference)[j]
            scale = 1 if j == 3 else 100
            divisor = (n, n, 2 * n, 1)[j]
            lo, hi = summary[key]["difference_ci"]
            cells.append(
                f"{(a - b) * scale / divisor:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]"
            )
        lines.append(f"| {n} | {LABELS[index]} | " + " | ".join(cells) + " |")
    return lines


def report(repo: str, meta: dict, result: dict, cfg: dict) -> list[str]:
    dev = meta["editing"]
    best = dev["grid"][dev["chosen"]]
    lines = [
        f"## {repo}",
        "",
        (
            f"Development selection was **{dev['status']}** with beta {best['beta']} and rho {best['rho']}. "
            f"Base PPL was {dev['base_ppl']:.2f}. The ceiling was {dev['base_ppl'] * cfg['dev_ppl_ratio']:.2f}. "
            f"The selected arm had {round(best['loeo'] * 12)}/12 strict flips and PPL {best['anchor_ppl']:.2f}."
        ),
        "",
        f"Layers {dev['fixed']['blocks']} used {dev['anchor_tokens']:,} fit tokens. Hard projector dimensions remaining in layer order were {dev['hard_slack']}.",
        "",
        "| Edits | Method | Flip | Strict LOEO | Paraphrase | Anchor PPL |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    contrasts = []
    for n in cfg["sizes"]:
        group = [r for r in result["edits"] if r["size"] == n]
        for label, row in zip(LABELS, group, strict=True):
            f, c, p, loss = metrics(row)
            lines.append(
                f"| {n} | {label} | {f}/{n} | {c}/{n} | {p}/{2 * n} | {loss:.2f} |"
            )
        contrasts.extend(comparisons(group))
    lines += [
        "",
        "### Combined minus reference",
        "",
        "Entries give percentage point differences for the first three metrics and raw PPL differences for the last. Brackets give paired 95% percentile intervals.",
        "",
        "| Edits | Reference | Flip | Strict LOEO | Paraphrase | Anchor PPL |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
        *contrasts,
        "",
        "### Specialist transfer",
        "",
    ]
    winners = meta["merging"]["chosen"]
    grid = cfg["merge"]
    density = grid["density"][winners["TIES-Only"]]
    ridge = grid["strength"][winners["SoftRidgeProtection-Only"]]
    shrink = grid["strength"][winners["NormMatched-Shrinkage"]]
    j = winners["Hybrid-TIES-Then-RidgeProtection"]
    lines += [
        f"TIES selected density {density}. Ridge selected strength {ridge} and shrinkage matched strength {shrink}. The hybrid selected density {grid['density'][j]} and strength {grid['strength'][j]}.",
        "",
        "| Method | A | B | Mean | English PPL | Absolute gap to Base | Delta norm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in result["merges"]:
        lines.append(
            f"| {r['arm']} | {r['a']:.5f} | {r['b']:.5f} | {r['mean']:.5f} | {r['anchor_ppl']:.3f} | {r['absolute_gap']:.3f} | {r['norm']:.5f} |"
        )
    arms = result["merges"][3:7]
    lines.extend(
        [
            "",
            "Among the four tuned merges, "
            + ". ".join(
                f"{min(arms, key=lambda r: r[k])['arm']} {description}"
                for k, description in (
                    ("mean", "had the lowest mean byte loss"),
                    ("anchor_ppl", "had the lowest English PPL"),
                    ("absolute_gap", "was closest to Base PPL"),
                )
            )
            + ".",
            "",
        ]
    )
    return lines


def main() -> None:
    freeze = (HERE / "frozen_track4b_manifest.json").read_bytes()
    digest = hashlib.sha256(freeze).hexdigest()
    manifest = json.loads(freeze)
    lines = [
        "# Paired exploratory follow-up on the 0.4.0 panel",
        "",
        "The primary arm is Combined. The 0.4.0 rows are preserved observations. Each size uses a different subject batch. Domain losses are nats per completion byte. English PPL pools 48 texts. See the [protocol and limitations](README.md).",
        "",
    ]
    for repo, meta in manifest["models"].items():
        result = json.loads((HERE / (repo.split("/")[1] + ".json")).read_text())
        assert result["freeze_sha256"] == digest
        lines.extend(report(repo, meta, result, manifest["settings"]))
    (HERE / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
