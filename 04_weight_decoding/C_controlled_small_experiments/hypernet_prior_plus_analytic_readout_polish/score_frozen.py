"""Package-free development verification and independent aggregate replay."""

import argparse
import re
from datetime import datetime
from pathlib import Path

from analysis import confirm, report, summarize
from protocol import (
    BINDING,
    FREE,
    LOCK,
    MANIFEST,
    RESULTS,
    ROOT,
    SCORER,
    Row,
    digest,
    encode,
    read,
)

DEV_FILES = (
    "README.md",
    "analysis.py",
    "development.py",
    "measure.py",
    "model.py",
    "polish.py",
    "protocol.py",
    "pytest.ini",
    "score_frozen.py",
    "test_polish.py",
    "results/dev_freeze_manifest.json",
    "results/validation_vectors.json",
    "results/validation_summary.json",
    "results/validation.md",
)
STAGE_FILES = (
    "__init__.py",
    "README.md",
    "evaluate_heldout.py",
    "scorer_binding.json",
    "test_stage2_preflight.py",
)
OUTPUTS = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_report.md",
    "heldout_receipt.json",
)


def checksums(root: Path, files: tuple[str, ...]) -> str:
    return "".join(f"{digest(root / name)}  {name}\n" for name in sorted(files))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify() -> None:
    for root, files, name in (
        (ROOT, DEV_FILES, "SHA256SUMS"),
        (SCORER, STAGE_FILES, "SHA256SUMS_STAGE2"),
    ):
        require(
            (root / name).read_text() == checksums(root, files),
            f"Checksum mismatch in {name}",
        )
    bound = read(BINDING)
    manifest = read(MANIFEST)
    require(bound == binding(), "Scorer binding mismatch")
    rows = read(RESULTS / "validation_vectors.json")
    summary = summarize(rows)
    require(manifest["selection"] == summary["selection"], "Selection changed")
    require(
        manifest["validation_sha256"] == digest(RESULTS / "validation_vectors.json"),
        "Development vectors changed",
    )
    require(
        (RESULTS / "validation_summary.json").read_text() == encode(summary),
        "Validation summary changed",
    )
    require(
        (RESULTS / "validation.md").read_text() == report(summary),
        "Validation report changed",
    )


def binding() -> Row:
    return {
        "manifest_sha256": digest(MANIFEST),
        "development_sums_sha256": digest(ROOT / "SHA256SUMS"),
        "scorer_sha256": digest(SCORER / "evaluate_heldout.py"),
        "claim": str(LOCK),
        "retries": 0,
        "min_free_bytes": FREE,
        "outputs": list(OUTPUTS),
    }


def receipt(results: Path, start: Row) -> Row:
    return {
        "claim": start,
        "manifest_sha256": digest(MANIFEST),
        "artifacts": {n: digest(results / n) for n in OUTPUTS[:3]},
    }


def replay() -> None:
    recorded = read(RESULTS / OUTPUTS[3])
    start = recorded["claim"]
    require(
        set(start) == {"authorization", "binding_sha256", "started_utc"}
        and start["binding_sha256"] == digest(BINDING)
        and bool(re.fullmatch(r"human:[A-Za-z0-9._-]+", start["authorization"]))
        and datetime.fromisoformat(start["started_utc"]).tzinfo is not None,
        "Bad claim record",
    )
    require(recorded == receipt(RESULTS, start), "Receipt mismatch")
    summary = confirm(read(RESULTS / OUTPUTS[0]), read(MANIFEST)["selection"])
    require((RESULTS / OUTPUTS[1]).read_text() == encode(summary), "Summary mismatch")
    require((RESULTS / OUTPUTS[2]).read_text() == report(summary), "Report mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay"], nargs="?")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    verify()
    if args.action:
        if not args.verify:
            parser.error("replay requires --verify")
        replay()
        print("Held-out aggregates and receipt verified.")
    else:
        print("Development freeze and scorer verified.")
        if not any((RESULTS / n).exists() for n in OUTPUTS) and not LOCK.exists():
            print("Stage 2 remains sealed.")
