"""Offline integrity and statistics. Requires only Python 3.11 or later."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from collections import Counter
from analysis_plan import summarize, report, Row, metrics, POOL, AE

RESULT = Path("results")
MANIFEST = RESULT / "dev_freeze_manifest.json"
BINDING = Path("stage2_scorer/scorer_binding.json")
FILES = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_receipt.json",
    "heldout_report.md",
)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def verify_files(root: Path, files: dict[str, str]) -> None:
    for name, digest in files.items():
        if sha(root / name) != digest:
            raise ValueError(f"hash mismatch {name}")


def check() -> Row:
    binding: Row = json.loads(BINDING.read_bytes())
    verify_files(Path("."), binding["files"])
    manifest: Row = json.loads(MANIFEST.read_bytes())
    verify_files(Path("."), manifest["files"])
    rows = json.loads((RESULT / "validation_vectors.json").read_bytes())
    summary = json.loads((RESULT / "validation.json").read_bytes())
    values = metrics(rows)
    winner = max((POOL, AE), key=values["all"]["accuracy"].__getitem__)
    if (
        values != summary["metrics"]
        or manifest["choice"] != winner
        or summary["choice"] != winner
    ):
        raise ValueError("selection mismatch")
    if manifest["stage2"] != "sealed" or len(manifest["checkpoints"]) != 96:
        raise ValueError("invalid freeze")
    return manifest


def check_layout(rows: list[Row]) -> None:
    groups = Counter((r["family"], r["composite"]) for r in rows)
    if groups != Counter(
        {
            (f"{d}.{f}", d >= 6): 12
            for f in range(12, 20)
            for d in (*range(5), 6, 7, 8, 9)
        }
    ):
        raise ValueError("unexpected family layout")


def artifacts(
    rows: list[Row], choice: str, binding: str, auth_hash: str, proof: dict[str, str]
) -> dict[str, bytes]:
    check_layout(rows)
    summary = summarize(rows, choice)
    packed = {
        FILES[0]: encoded(rows),
        FILES[1]: encoded(summary),
        FILES[3]: report(summary, "Held-out comparison").encode(),
    }
    receipt = dict(
        binding=binding,
        authorization_sha256=auth_hash,
        scratch=proof,
        files={k: hashlib.sha256(v).hexdigest() for k, v in packed.items()},
    )
    packed[FILES[2]] = encoded(receipt)
    return packed


def replay(root: Path, choice: str, binding: str) -> None:
    receipt = json.loads((root / FILES[2]).read_bytes())
    rows = json.loads((root / FILES[0]).read_bytes())
    expected = artifacts(
        rows, choice, binding, receipt["authorization_sha256"], receipt["scratch"]
    )
    if any((root / k).read_bytes() != v for k, v in expected.items()):
        raise ValueError("replay mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("replay", "check"), default="check", nargs="?"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest = check()
    if args.action == "replay":
        if not args.verify:
            parser.error("replay requires --verify")
        replay(RESULT, manifest["choice"], sha(BINDING))
        print("Held-out replay verified.")
    else:
        if any(RESULT.glob("heldout_*")):
            raise ValueError("held-out artifacts present")
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
