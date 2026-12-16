"""Offline, standard-library verification from the study directory."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from analysis_plan import report, summarize

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SCORER = HERE / "stage2_scorer"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = SCORER / "scorer_binding.json"
KEY = "elastic_dense_expansion_and_repacking_1b_8b:stage2_v1"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def checksums(paths: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(HERE)}\n" for p in sorted(paths))


def sources() -> list[Path]:
    return [
        *HERE.glob("*.py"),
        HERE / "README.md",
        HERE / "pins.json",
        HERE / "mypy.ini",
        *RESULTS.glob("validation_*"),
        RESULTS / "durability.json",
    ]


def scorer_files() -> list[Path]:
    return [*SCORER.glob("*.py"), BINDING]


def binding() -> dict[str, Any]:
    return {
        "key": KEY,
        "manifest": digest(MANIFEST),
        "scorer": {p.name: digest(p) for p in SCORER.glob("*.py")},
        "retries": 0,
    }


def verify() -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    if (HERE / "SHA256SUMS").read_text() != checksums(
        [*sources(), MANIFEST, *scorer_files(), SCORER / "SHA256SUMS_STAGE2"]
    ):
        raise ValueError("Development digest mismatch")
    if (SCORER / "SHA256SUMS_STAGE2").read_text() != checksums(
        scorer_files()
    ) or BINDING.read_text() != canonical(binding()):
        raise ValueError("Scorer binding mismatch")
    if manifest["sources"] != {str(p.relative_to(HERE)): digest(p) for p in sources()}:
        raise ValueError("Source mismatch")
    validation = summarize(
        json.loads((RESULTS / "validation_paired_vectors.json").read_text()),
        6,
        bootstrap=True,
    )
    if (
        canonical(validation) != (RESULTS / "validation_summary.json").read_text()
        or validation["selected"] != manifest["selected"]
        or report(validation, validation=True)
        != (RESULTS / "validation_report.md").read_text()
    ):
        raise ValueError("Validation replay mismatch")
    return manifest


def require_authorization(value: str) -> None:
    if not re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}", value):
        raise ValueError("Invalid human authorization reference")


def exported(
    vectors: dict[str, Any],
    selected: str,
    manifest: str,
    bound: str,
    human_authorization: str,
) -> dict[str, str]:
    require_authorization(human_authorization)
    vectors = {**vectors, "human_authorization": human_authorization}
    summary = summarize(vectors, 15, selected, bootstrap=True)
    files = {
        "heldout_paired_vectors.json": canonical(vectors),
        "heldout_summary.json": canonical(summary),
        "heldout_report.md": report(summary),
    }
    receipt = {
        "human_authorization": human_authorization,
        "key": KEY,
        "manifest": manifest,
        "binding": bound,
        "sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
    }
    files["heldout_receipt.json"] = canonical(receipt)
    return files


def replay(directory: Path, selected: str, manifest: str, bound: str) -> None:
    vectors = json.loads((directory / "heldout_paired_vectors.json").read_bytes())
    expected = exported(
        vectors, selected, manifest, bound, vectors["human_authorization"]
    )
    if set(expected) != {p.name for p in directory.glob("heldout_*")} or any(
        (directory / k).read_bytes() != v.encode() for k, v in expected.items()
    ):
        raise ValueError("Held-out replay mismatch")


def main() -> None:
    manifest = verify()
    if not sys.argv[1:] and not list(RESULTS.glob("heldout_*")):
        print("Development freeze verified. Stage 2 remains sealed.")
    elif sys.argv[1:] == ["replay", "--verify"]:
        replay(RESULTS, manifest["selected"], digest(MANIFEST), digest(BINDING))
        print("Held-out replay verified.")
    else:
        raise SystemExit("Expected a sealed tree or replay --verify.")


if __name__ == "__main__":
    main()
