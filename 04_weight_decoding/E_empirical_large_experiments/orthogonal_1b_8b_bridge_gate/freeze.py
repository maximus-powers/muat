"""Render the development tables and bind the code, pinned inputs and weights."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import content as c
from . import panel
from . import score_frozen as f
from .decisions import SMALL, Report


def write(p: Path, data: Any) -> None:
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def render(s: Report) -> str:
    lines = [
        "# Five-domain bridge validation",
        "",
        "Development only. Screen has 30 items per domain and validation has 75. Each split contains only two families per domain. Accuracy is a percentage. Counts follow A, B, C, D. The letter-only reference is in [the earlier audit](open_split_competence_audit.md).",
        "",
    ]
    header = "| Model | Prior | Python | SQL | Math | Clinical | Logic | All | Counts |"
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---|"
    for split in ("screen", "val"):
        lines.extend(
            [
                "## " + ("Screen" if split == "screen" else "Validation"),
                "",
                header,
                rule,
            ]
        )

        def row(name: str, alpha: str, v: Report) -> str:
            numbers = " | ".join(
                f"{x * 100:.2f}" for x in [*v["domain"], v["accuracy"]]
            )
            counts = " / ".join(map(str, v["choices"]))
            return f"| {name} | {alpha} | {numbers} | {counts} |"

        for name, m in s["models"].items():
            lines.append(row(name.split("/")[-1], str(m["alpha"]), m[split]))
        if split == "val":
            for name, v in s["controls"].items():
                lines.append(row(name, "", v))
        lines.append("")
    lines.extend(
        [
            "No single option took a majority overall for any model on either split. Residual position imbalance remains. Coder 7B led Python and SQL on both splits. It also led validation math. Math 7B led validation logic, while 3B base led clinical. Specialist names do not reliably identify winners.",
            "",
            "Of 1,125 open items, 814 have unequal option byte counts. Shortest-choice accuracy with uniform ties is 24.72% on screen, 23.47% on probe and 27.67% on validation. Full-content scores use individual byte counts.",
            "",
            "## A. Routing",
            "",
            "The selected 16-cluster precision pool with z = 1.96 scored 231/375 against Coder 7B at 218/375 (+3.47 percentage points). Validation selected this rule, so this difference is descriptive.",
            "",
            "## B. Native receiver",
            "",
            "The initial calibration-only pass failed the general cap at all four ranks. See [all rejected candidates](calibration_only.json). General passages are excluded from regression but used to accept step sizes in the constrained pass. These ratios measure feasibility, not independent transfer. Technical prose is descriptive only.",
            "",
            "| Edit | Scale | Accuracy | Calibration | General | Technical |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    b = s["receiver"]
    for name, v in {**b["trials"], **b["controls"]}.items():
        lines.append(
            f"| {name} | {v['scale']:.6f} | {100 * v['accuracy']:.2f} | {v['calibration']:.6f} | {v['general']:.6f} | {v['technical']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Rank 32 tied unchanged SmolLM2 at 97/375, below Qwen 1.5B at 173/375. The random subspace reached 99/375. The merged checkpoint did not beat the required comparator.",
            "",
            "## C. Open 3B forecast",
            "",
            "Forward KL is from unchanged 3B to the forecast. NLL uses correct content choices. Both use nats per item.",
            "",
            "| Predictor | KL | NLL |",
            "|---|---:|---:|",
        ]
    )
    for name, v in s["flow"]["backtest"].items():
        lines.append(f"| {name} | {v['kl']:.9f} | {v['nll']:.9f} |")
    lines.extend(
        [
            "",
            "The open calibration chose zero damping. The frozen three-rung gate also admitted zero clusters. Therefore the forecast equals temperature-scaled 3B and cannot strictly beat both controls. The endpoint remains sealed.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    if (
        f.LOCK.exists()
        or (c.STATE / "hf/hub/models--Qwen--Qwen2.5-7B").exists()
        or f.SUMMARY.exists()
        or f.VECTORS.exists()
    ):
        raise PermissionError("Not a sealed run")
    s = f.read(f.ROOT / "results/validation_summary.json")
    (f.ROOT / "results/validation.md").write_text(render(s))
    opened = panel.load_open_splits()
    counts = {k: len(v) for k, v in opened.items()}
    if counts != {"screen": 150, "probe": 300, "fit": 300, "val": 375}:
        raise ValueError("Unexpected splits")
    order = [
        [r.item_id, r.cluster_id] for r in panel.reservations() if r.split == "heldout"
    ]
    if {a for a, _ in order} & {i.item_id for v in opened.values() for i in v}:
        raise ValueError("Overlap")
    assets = [*c.STATE.glob("*.safetensors"), *(c.STATE / "merged").glob("*")]
    if not all(c.cache(n) in assets for n in c.NAMES):
        raise ValueError("Missing capture")
    data = dict(
        revisions=c.PINS,
        access={"heldout": 0, "base_7b": 0},
        open_counts=counts,
        order=order,
        open_hash=hashlib.sha256(
            json.dumps(
                [(i.item_id, i.prompt, i.answer) for v in opened.values() for i in v]
            ).encode()
        ).hexdigest(),
        lexicon=f.sha(f.ROOT / "lexicon.json"),
        alphas={n: s["models"][n]["alpha"] for n in c.NAMES},
        small=SMALL,
        routing=s["routing"]["selected"],
        receiver=s["receiver"]["rank"],
        flow=s["flow"],
        artifacts={str(p.relative_to(c.STATE)): f.sha(p) for p in sorted(assets)},
        versions={
            n: version(n)
            for n in (
                "torch",
                "transformers",
                "safetensors",
                "tokenizers",
                "huggingface-hub",
                "accelerate",
                "mamba-ssm",
                "causal-conv1d",
                "modal",
                "weight-decoding",
                "behavioral-algebra",
                "behavioral-fingerprinting",
            )
        },
    )
    write(f.MANIFEST, data)
    (f.ROOT / "SHA256SUMS").write_text(f.sums(f.ROOT, f.files(f.ROOT)))
    write(f.BINDING, f.binding())
    (f.SCORER / "SHA256SUMS_STAGE2").write_text(f.sums(f.SCORER, f.files(f.SCORER)))
    f.check()


if __name__ == "__main__":
    main()
