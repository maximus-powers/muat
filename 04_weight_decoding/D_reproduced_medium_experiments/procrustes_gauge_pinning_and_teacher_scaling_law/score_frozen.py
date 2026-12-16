"""Dependency-free receipt, table, statistical and integrity replay."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from inference import summary

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
SECOND = SCORER / "SHA256SUMS_STAGE2"
CLAIM = "procrustes_gauge_pinning_and_teacher_scaling_law:stage2"
Record = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(data: Any) -> str:
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def sources() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "mypy.ini",
        ROOT / "README.md",
        *[
            p
            for p in RESULTS.iterdir()
            if p != MANIFEST and not p.name.startswith("heldout_")
        ],
    ]


def hashes() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): digest(p) for p in sources()}


def checks(files: list[Path], base: Path) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(base)}\n" for p in sorted(files))


def binding() -> Record:
    return {
        "manifest": digest(MANIFEST),
        "claim": CLAIM,
        "retries": 0,
        "scorer": {p.name: digest(p) for p in SCORER.glob("*.py")},
        "replay": digest(ROOT / "score_frozen.py"),
    }


def sums() -> dict[Path, str]:
    files = [*SCORER.glob("*.py"), BINDING]
    second = checks(files, SCORER)
    return {
        SECOND: second,
        ROOT / "SHA256SUMS": checks([*sources(), MANIFEST, *files], ROOT)
        + hashlib.sha256(second.encode()).hexdigest()
        + "  stage2_scorer/SHA256SUMS_STAGE2\n",
    }


def report(stats: Record, stage: str) -> str:
    title = "Open validation" if stage == "validation" else "Held-out evaluation"
    lines = [
        f"# {title}",
        "",
        "The selected mode is "
        + stats["selected"]
        + ". The table uses nats per byte and fractions. Collapse counts individual continuations.",
        "",
        "| Arm and fit count | Forward KL | Solved | Prose NLL | Repeated 4-grams | Collapse |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in stats["metrics"].items():
        lines.append(
            f"| {name} | {row['kl']:.7f} | {row['solve']:.6f} | {row['nll']:.6f} | {row['repeat']:.6f} | {row['collapse']} |"
        )
    lines += [
        "",
        "## Scaling, paired limits and gates",
        "",
        "Read boundary estimates and distant crossovers as unreliable. Validation gates are descriptive only.",
        "",
        "```json",
        encode({k: v for k, v in stats.items() if k != "metrics"}).strip(),
        "```",
        "",
    ]
    return "\n".join(lines)


def open_diagnostics() -> Record:
    batches = json.loads((RESULTS / "open_diagnostics.json").read_text())
    audit = json.loads((RESULTS / "prose_audit.json").read_text())["nll"]

    def join(metric: str) -> list[Any]:
        values = [x for batch in batches for x in batch[metric]]
        if len(values) != 544:
            raise ValueError(metric)
        return values

    def check(values: list[float]) -> Record:
        if len(values) != 544:
            raise ValueError("open teacher count")
        return {
            "mean": sum(round(x * 10**9) for x in values) / (544 * 10**9),
            "max": max(values),
            "min": min(values),
            "above_target": sum(v > 1.8 for v in values),
        }

    return {
        "controlled_nll": check(join("nll")),
        "outside_grammar_nll": check(audit),
        "solve_rate": sum(join("solve")) / (16 * 544),
        "zero_solve_teachers": join("solve").count(0),
        "collapse_count": sum(join("collapse")),
        "repeat_rate": sum(join("repeat")) / (544 * 24 * 61),
    }


def derive(stage: str, selected: str | None) -> tuple[Record, dict[str, str]]:
    data = json.loads((RESULTS / f"{stage}_paired_vectors.json").read_text())
    stats = summary(data, selected)
    if stage == "validation":
        stats["open_teachers"] = open_diagnostics()
    return stats, {
        stage + "_summary.json": encode(stats),
        stage + "_report.md": report(stats, stage),
    }


def verify() -> Record:
    manifest: Record = json.loads(MANIFEST.read_text())
    if (
        manifest["sources"] != hashes()
        or manifest["stage"] != "development"
        or BINDING.read_text() != encode(binding())
    ):
        raise ValueError("binding or sources")
    for path, value in sums().items():
        if path.read_text() != value:
            raise ValueError(path)
    stats, outputs = derive("validation", None)
    if manifest["selected"] != stats["selected"] or len(manifest["checkpoints"]) != 556:
        raise ValueError("selection or checkpoints")
    for name, text in outputs.items():
        if (RESULTS / name).read_text() != text:
            raise ValueError(name)
    return manifest


def replay(manifest: Record, write: bool = False) -> None:
    _, outputs = derive("heldout", manifest["selected"])
    receipt = {
        "binding": digest(BINDING),
        "paired": digest(RESULTS / "heldout_paired_vectors.json"),
        "derived": {
            k: hashlib.sha256(v.encode()).hexdigest() for k, v in outputs.items()
        },
    }
    outputs["heldout_receipt.json"] = encode(receipt)
    for name, content in outputs.items():
        path = RESULTS / name
        if write:
            with path.open("x") as f:
                f.write(content)
        if path.read_text() != content:
            raise ValueError(name)
    if {p.name for p in RESULTS.glob("heldout_*")} != set(outputs) | {
        "heldout_paired_vectors.json"
    }:
        raise ValueError("unexpected outputs")


if __name__ == "__main__":
    record = verify()
    if sys.argv[1:] == ["replay", "--verify"]:
        replay(record)
        print("Held-out replay verified.")
    elif len(sys.argv) == 1 and not any(RESULTS.glob("heldout_*")):
        print("Development freeze verified. Stage 2 remains sealed.")
    else:
        raise SystemExit("unexpected arguments or held-out files")
