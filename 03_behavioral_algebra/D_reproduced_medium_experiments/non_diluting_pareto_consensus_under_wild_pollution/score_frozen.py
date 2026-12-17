"""Dependency-free replay. Package-generated cluster assignments are frozen inputs."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

from inference import DRAWS, report, summarize
from pareto_lcb import FOLDS, MARGIN
from population import FAMILIES, OPEN
from quotient import TAU
from study import METHODS, run

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results"
STAGE = ROOT / "stage2_scorer"
MANIFEST = RESULT / "dev_freeze_manifest.json"
BINDING = STAGE / "scorer_binding.json"
SCORER = STAGE / "evaluate_heldout.py"
POLICY = {
    "folds": FOLDS,
    "clone_distance": TAU,
    "margin": MARGIN,
    "max_support": 5,
    "clusters": 6,
    "families": FAMILIES,
    "methods": METHODS,
    "draws": DRAWS,
    "tail_rank": 100,
    "tests": [
        "A gain >= 0 and LCB > -0.005",
        "A vs prior LCB > 0",
        "A vs inverse entropy LCB > 0",
        "B gain >= 0.03 and LCB > 0",
        "C recall >= 0.99 and LCB >= 0.985 and median < 5 ms",
    ],
    "atlas": {
        "n": 160000,
        "d": 256,
        "queries": 1000,
        "neighbors": 48,
        "construction": 240,
        "ef": 1300,
        "top": 768,
        "low_similarity": 0.45,
        "wide_ef": 12288,
        "wide_top": 8192,
    },
}
FILES = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_report.md",
    "heldout_receipt.json",
)
Record = dict[str, Any]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(value: Any) -> bytes:
    return (
        json.dumps(
            json.loads(json.dumps(value)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def read(path: Path) -> Record:
    return dict(json.loads(path.read_bytes()))


def sums(paths: list[Path], root: Path) -> str:
    return "".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in sorted(paths))


def binding() -> Record:
    return {
        "study": "non_diluting_pareto_consensus_under_wild_pollution",
        "manifest": sha(MANIFEST),
        "development": sha(ROOT / "SHA256SUMS"),
        "scorer": sha(SCORER),
        "policy": POLICY,
    }


def verify_vectors(data: Record, seed: int, package: bool = False) -> Record:
    for k in "AB":
        expected = data[k]
        actual = run(seed, k, None if package else expected["clusters"])
        # Keys are donor indices. The search grid produces exact dyadic weights.
        if json.loads(encode(actual)) != expected:
            raise ValueError("changed selection or paired correctness " + k)
    return summarize(data)


def check(package: bool = False) -> Record:
    manifest = read(MANIFEST)
    paths = [ROOT / p for p in manifest["files"]]
    if (ROOT / "SHA256SUMS").read_text() != sums(paths + [MANIFEST], ROOT) or any(
        sha(p) != manifest["files"][str(p.relative_to(ROOT))] for p in paths
    ):
        raise ValueError("development checksum mismatch")
    if read(BINDING) != binding() or (STAGE / "SHA256SUMS_STAGE2").read_text() != sums(
        [BINDING, SCORER], STAGE
    ):
        raise ValueError("binding mismatch")
    vectors = read(RESULT / "validation_paired_vectors.json")
    if manifest["policy"] != POLICY or any(
        manifest["selected"][k] != vectors[k]["routes"] for k in "AB"
    ):
        raise ValueError("freeze mismatch")
    summary = verify_vectors(vectors, OPEN, package)
    if (
        summary != read(RESULT / "validation_summary.json")
        or report(summary, "Open validation")
        != (RESULT / "validation_report.md").read_text()
    ):
        raise ValueError("validation mismatch")
    return manifest


def artifacts(data: Record, seed: int, record: Record) -> dict[str, bytes]:
    summary = summarize(data)
    out = dict(
        zip(
            FILES,
            [
                encode(data),
                encode(summary),
                report(summary, "Reserved evaluation").encode(),
            ],
        )
    )
    hashes = {k: sha256(v).hexdigest() for k, v in out.items()}
    out[FILES[-1]] = encode({"seed": seed, "record": record, "sha256": hashes})
    return out


def replay(folder: Path) -> None:
    receipt = read(folder / FILES[-1])
    record = receipt["record"]
    if record["binding"] != sha(BINDING):
        raise ValueError("wrong scorer")
    data = read(folder / FILES[0])
    verify_vectors(data, receipt["seed"])
    for name, payload in artifacts(data, receipt["seed"], record).items():
        if (folder / name).read_bytes() != payload:
            raise ValueError("invalid export " + name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["replay"], nargs="?")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--folder", type=Path, default=RESULT)
    args = parser.parse_args()
    check()
    if args.action == "replay":
        if not args.verify:
            parser.error("replay needs --verify")
        replay(args.folder)
        print("Held-out replay verified.")
    else:
        if any(RESULT.glob("heldout_*")):
            raise ValueError("exports present, use replay")
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
