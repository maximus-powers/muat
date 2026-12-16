"""Verify development or replay completed results without imports from site packages."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from analysis import (
    NAMES,
    POLICY,
    Record,
    encode,
    metrics,
    read,
    report,
    select,
    summary,
)

STUDY = "shared_dense_growth_vs_compartmentalized_experts"
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCORER = ROOT / "stage2_scorer"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = SCORER / "scorer_binding.json"
VECTORS = "heldout_paired_vectors.json"
SUMMARY = "heldout_summary.json"
REPORT = "heldout_report.md"
RECEIPT = "heldout_receipt.json"
OUTPUTS = (VECTORS, SUMMARY, REPORT, RECEIPT)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def inventory(root: Path) -> bytes:
    paths = [
        *root.glob("*.py"),
        *root.glob("*.md"),
        *root.glob("*.ini"),
        *root.glob("*.json"),
    ]
    if root == ROOT:
        paths.extend(
            p
            for p in RESULTS.iterdir()
            if p.is_file() and not p.name.startswith("heldout_")
        )
    return "".join(
        f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths)
    ).encode()


def binding() -> Record:
    return dict(
        freeze_sha256=digest(MANIFEST),
        development_sha256=digest(ROOT / "SHA256SUMS"),
        initializer_sha256=digest(SCORER / "__init__.py"),
        scorer_sha256=digest(SCORER / "evaluate_heldout.py"),
        preflight_sha256=digest(SCORER / "test_stage2_preflight.py"),
        readme_sha256=digest(SCORER / "README.md"),
        retries=0,
        claim=f"/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/{STUDY}.lock",
        selection=read(MANIFEST)["selection"],
        outputs=list(OUTPUTS),
    )


def pack(data: Record) -> bytes:
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def verify() -> Record:
    for root, name in [(ROOT, "SHA256SUMS"), (SCORER, "SHA256SUMS_STAGE2")]:
        if inventory(root) != (root / name).read_bytes():
            raise ValueError(f"Invalid checksum inventory {name}")
    if read(BINDING) != binding():
        raise ValueError("Binding mismatch")
    freeze = read(MANIFEST)
    if freeze["policy"] != POLICY or freeze["training"] != read(
        RESULTS / "training.json"
    ):
        raise ValueError("Protocol mismatch")
    states = freeze["training"]["states"]
    if set(states) != set(NAMES):
        raise ValueError("Missing state")
    for i, name in enumerate(NAMES):
        row = states[name]
        if (
            row["floats"] != (8492 if i < 2 else 11732)
            or row["bytes"] != 4 * row["floats"]
            or row["drift"] != 0.0
            or row["flops"] != (31597682688 if i else 0)
            or row["flops"] != row["flops_per_item"] * row["examples"]
        ):
            raise ValueError("Parity violation")
    data = json.loads((RESULTS / "validation_paired_vectors.json").read_bytes())
    if select(metrics(data)) != freeze["selection"]:
        raise ValueError("Selection mismatch")
    result = summary(data, freeze["selection"])
    if (
        result != read(RESULTS / "validation_summary.json")
        or report(result, "Validation") != (RESULTS / "validation.md").read_bytes()
    ):
        raise ValueError("Validation mismatch")
    return freeze


def authorization(value: str) -> str:
    if not re.fullmatch(
        r"human:[A-Za-z0-9][A-Za-z0-9._/#-]{5,127}", value
    ) or value.lower().split(":")[-1] in {
        "unknown",
        "example",
        "pending",
        "placeholder",
    }:
        raise ValueError("A human approval record reference is required")
    return value


def replay(freeze: Record) -> None:
    receipt = read(RESULTS / RECEIPT)
    start = receipt["claim"]
    authorization(start["approval"])
    if start["binding_sha256"] != digest(BINDING) or start["retries"] != 0:
        raise ValueError("Receipt binding mismatch")
    if receipt["hashes"] != {p: digest(RESULTS / p) for p in OUTPUTS[:-1]}:
        raise ValueError("Result digest mismatch")
    raw = (RESULTS / VECTORS).read_bytes()
    data = json.loads(raw)
    if raw != pack(data):
        raise ValueError("Invalid vectors")
    result = summary(data, freeze["selection"])
    if (
        encode(result) != (RESULTS / SUMMARY).read_bytes()
        or report(result, "Held-out results") != (RESULTS / REPORT).read_bytes()
    ):
        raise ValueError("Paired replay mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["replay"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if bool(args.command) != args.verify:
        parser.error("Use replay --verify together")
    freeze = verify()
    if args.command:
        replay(freeze)
        print("Paired replay verified.")
    else:
        if any(RESULTS.glob("heldout_*")):
            print(
                "Development freeze verified. Use replay --verify for scoring artifacts."
            )
        else:
            print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
