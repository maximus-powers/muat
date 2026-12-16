"""Verify open records or replay a completed export with the standard library."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from inference import summarize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCORER = ROOT / "stage2_scorer"
CLAIM = "any_architecture_probe_observability_decoder"
Record = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n"


def read(path: Path) -> Record:
    value: Record = json.loads(path.read_text())
    return value


def inventory(base: Path | None, packages: dict[str, str]) -> dict[str, str]:
    hashes = {}
    for name, folder in packages.items():
        root = base / name if base else ROOT.parents[2] / folder / "src" / name
        if not (root / "__init__.py").is_file():
            raise ValueError(name)
        tree = {
            str(p.relative_to(root)): digest(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        }
        hashes[name] = hashlib.sha256(encode(tree).encode()).hexdigest()
    return hashes


def check_input(value: str) -> None:
    if not re.fullmatch(r"in-[A-Za-z0-9]{26}(?::[0-9]+-[0-9]+)?", value):
        raise ValueError("Malformed Modal input")


def checksums(paths: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))


def sources() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "mypy.ini",
        ROOT / "README.md",
        *(
            RESULTS / name
            for name in (
                "validation_summary.json",
                "validation_paired_vectors.json",
                "validation_report.md",
                "development.json",
                "training.json",
                "durability.json",
                "precision.json",
                "cross.json",
                "weights.json",
                "unmatched.json",
                "scarce.json",
                "same_shape/development.json",
                "same_shape/validation_summary.json",
                "same_shape/validation_report.md",
                "same_shape/validation_paired_vectors.json",
                "dev_freeze_manifest.json",
            )
        ),
    ]


def verify(binding: str = "") -> Record:
    path = SCORER / "scorer_binding.json"
    if binding and digest(path) != binding:
        raise ValueError("Binding mismatch")
    pinned = read(path)
    manifest_path = RESULTS / "dev_freeze_manifest.json"
    evaluator = SCORER / "evaluate_heldout.py"
    if (SCORER / "SHA256SUMS_STAGE2").read_text() != checksums(
        [path, evaluator, ROOT / "SHA256SUMS"]
    ):
        raise ValueError("Scorer drift")
    if pinned != {
        "freeze": digest(manifest_path),
        "scorer": digest(evaluator),
        "checksums": digest(ROOT / "SHA256SUMS"),
        "claim": CLAIM,
        "retries": 0,
    }:
        raise ValueError("Invalid scorer binding")
    if (ROOT / "SHA256SUMS").read_text() != checksums(sources()):
        raise ValueError("Development drift")
    manifest = read(manifest_path)
    for key, val in manifest["files"].items():
        if digest(ROOT / key) != val:
            raise ValueError(key)
    if len(manifest["checkpoints"]) != 245 or manifest["stage2"] != {
        "claims": 0,
        "locks": 0,
        "heldout_outputs": 0,
    }:
        raise ValueError("Invalid freeze")
    for worker in [manifest["input"], *read(RESULTS / "durability.json")["inputs"]]:
        check_input(worker)
    vectors = read(RESULTS / "validation_paired_vectors.json")
    if (
        len(vectors["subjects"]) != 16
        or encode(summarize(vectors))
        != (RESULTS / "validation_summary.json").read_text()
    ):
        raise ValueError("Validation replay failed")
    return manifest


def authorize(binding: str, authorization: str) -> None:
    if (
        not binding
        or authorization != f"Authorize single-use confirmation of {CLAIM} at {binding}"
    ):
        raise PermissionError("Separate human approval required")
    verify(binding)


def receipt(record: Record, output: dict[str, str]) -> Record:
    return {
        **record,
        "files": {
            name: hashlib.sha256(body.encode()).hexdigest()
            for name, body in output.items()
        },
    }


def replay(directory: Path) -> None:
    record = read(directory / "heldout_receipt.json")
    check_input(record["input"])
    authorize(record["binding"], record["authorization"])
    if record["claim"] != CLAIM:
        raise ValueError("Claim mismatch")
    vectors = directory / "heldout_paired_vectors.json"
    summary = directory / "heldout_summary.json"
    if record["files"] != {p.name: digest(p) for p in (vectors, summary)}:
        raise ValueError("Incomplete or modified export")
    data = read(vectors)
    if (
        data["role"] != 20
        or data["shape"] != [7, 144, 400, 6, 3, 576]
        or [(r["user"], r["donor"]) for r in data["subjects"]]
        != [(7000 + i, 8000 + i) for i in range(32)]
    ):
        raise ValueError("Unexpected confirmation panel")
    if encode(summarize(data)) != summary.read_text():
        raise ValueError("Replay mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", nargs="?", choices=("verify", "replay"), default="verify"
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--directory", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.directory)
        print("Held-out replay verified.")
    else:
        verify()
        print("Development freeze verified. Stage 2 remains sealed.")
