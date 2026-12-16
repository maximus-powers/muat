"""Content commitments and deterministic reports without repository metadata."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import behavioral_refinement

from .splits import CFG, ROOT, Record

RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
STATE = Path("/vol/refinement_state/schedule_and_chunking_matrix")
BASIS = STATE / "read_basis.f32"


def hash_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def source_hashes() -> Record:
    package = Path(behavioral_refinement.__file__).parent
    return {
        "study": {
            str(p.relative_to(ROOT)): hash_file(p)
            for p in [
                *ROOT.glob("*.py"),
                *ROOT.glob("tests/*.py"),
                *ROOT.glob("configs/*.json"),
            ]
        },
        "package": {p.name: hash_file(p) for p in package.glob("*.py")},
    }


def sealed() -> None:
    for root in (RESULTS, STATE):
        if any(root.glob("*unseal*")) or any(root.glob("*heldout*")):
            raise RuntimeError("Unexpected scoring artifact")


def validation_text(report: Record) -> str:
    endpoint = report["primary"]
    promotion = report["promotion"]
    lines = [
        "# Validation on new inputs",
        "",
        "All numbers below use validation subjects. Both test panels remain sealed after binding. The primary test is still pending.",
        "",
        "## Fixed-read parallel width in regime A",
        "",
        (
            "The three sweeps minus the first gave "
            f"{endpoint['difference']:+.7f} MSE with a paired stratified 95% interval "
            f"[{endpoint['interval'][0]:+.7f}, {endpoint['interval'][1]:+.7f}]. "
            f"The single-circuit mean was {endpoint['strata']['circuit']:+.7f} and the four-specialist mean was {endpoint['strata']['composite']:+.7f}."
        ),
        "",
        "| Schedule or control | Mean target MSE |",
        "| --- | ---: |",
    ]
    for name, value in sorted(endpoint["means"].items()):
        lines.append(f"| {name} | {value:.7f} |")
    lines += [
        "",
        "## Secondary and exploratory results",
        "",
        (
            "Equal-weight cyclic minus greedy across the four structured layouts was "
            f"{report['secondary']['A']['equal_mean']:+.7f} in A and {report['secondary']['B']['equal_mean']:+.7f} in B."
        ),
        "",
        "### Validation selection",
        "",
        (
            f"Outcome is `{promotion['outcome']}`. "
            f"{len(promotion['frontier'])} feasible pairs were nondominated. The ranking uses both regimes."
        ),
        "",
    ]
    for i, c in enumerate(promotion["selected"], 1):
        lines.append(
            f"{i}. `{c['schedule']}` with `{c['chunking']}`, relative MSE {c['relative_mse']:.5f}, mean B drift {c['drift']:.6f}."
        )
    lines += [
        "",
        "### Same storage budget",
        "",
        "Times are median milliseconds for CPU synthesis and microseconds per 512 inputs for L4 graph replay. The last time uses the merged matrix where possible. A has no collateral endpoint. Starred rows are on the within-regime frontier before feasibility filtering.",
        "",
        "| Regime | Schedule | Layout | MSE | Drift | Synthesis ms | MFLOPs | Graph us | Merged us |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in report["cells"]:
        drift = f"{c['drift']:.6f}" if c["regime"] == "B" else "n/a"
        star = "*" if c["pareto"] else ""
        lines.append(
            f"| {c['regime']}{star} | {c['schedule']} | {c['chunking']} | {c['target_mse']:.6f} | {drift} | {c['synthesis_ms']:.3f} | {c['synthesis_flops'] / 1e6:.3f} | {c['compiled_us']:.2f} | {c['inference_us']:.2f} |"
        )
    lines += [
        "",
        "### Separate cost and solver checks",
        "",
        "The 60-proposal control cycles over the same eight blocks. It matches beam proposal count. Three orders match cyclic solve count. Actual arithmetic and wall times can differ.",
        "",
        "| Regime | Control | Layout | MSE | Proposals | Solves | ms | MFLOPs |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in report["cost_controls"]:
        lines.append(
            f"| {c['regime']} | {c['schedule']} | {c['chunking']} | {c['target_mse']:.6f} | {c['proposals']} | {c['solves']} | {c['synthesis_ms']:.3f} | {c['synthesis_flops'] / 1e6:.3f} |"
        )
    lines += [
        "",
        "Per-subject outcomes, controls, all four home regrets and operation counts are in [validation rows](validation.jsonl). The [cell table](compatibility_matrix.json) includes reduction reasons and sizes. The [manifest](dev_freeze_manifest.json) fixes the analysis, source hashes and split commitments.",
        "",
    ]
    return "\n".join(lines)


def verify(expected: str) -> Record:
    from .analysis import summarize
    from .splits import panels

    sealed()
    if (
        hash_file(MANIFEST) != expected
        or MANIFEST.with_suffix(".sha256").read_text().strip() != expected
    ):
        raise ValueError("Freeze digest mismatch")
    manifest: Record = json.loads(MANIFEST.read_text())
    if manifest["source"] != source_hashes() or manifest["protocol"] != CFG:
        raise ValueError("Changed sources")
    if panels()[1] != manifest["split"]:
        raise ValueError("Changed panels")
    for name, h in manifest["results"].items():
        if hash_file(RESULTS / name) != h:
            raise ValueError("Changed evidence")
    report = summarize(
        [
            json.loads(line)
            for line in (RESULTS / "validation.jsonl").read_text().splitlines()
        ]
    )
    if (
        report.pop("cells")
        != json.loads((RESULTS / "compatibility_matrix.json").read_text())
        or report != manifest["analysis"]
    ):
        raise ValueError("Replay mismatch")
    return manifest
