"""Standard library verification of development and single-use confirmation."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from statistics_panel import MODES, Row, report, summarize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STAGE = ROOT / "stage2_scorer"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = STAGE / "scorer_binding.json"
KEY = "tokenizer_quantization_invariance_and_scale_meter:stage2_v1"
FILES = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_report.md",
    "heldout_receipt.json",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def dump(data: Any) -> str:
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Row:
    data: Row = json.loads(path.read_bytes())
    return data


def sums(paths: list[Path], root: Path) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths))


def binding() -> Row:
    return {
        "manifest_sha256": digest(MANIFEST),
        "development_sums_sha256": digest(ROOT / "SHA256SUMS"),
        "scorer_sha256": digest(STAGE / "evaluate_heldout.py"),
        "key": KEY,
        "retries": 0,
        "outputs": list(FILES),
        "width": 256,
        "clusters": 8,
        "teachers": 40,
    }


def authorize(expected: str, ref: str) -> None:
    require(expected == digest(BINDING), "binding mismatch")
    require(
        bool(re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}", ref)),
        "human authorization required",
    )


def close(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(close(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(close(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float):
        return (
            type(b) is float
            and math.isfinite(a)
            and math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
        )
    return type(a) is type(b) and bool(a == b)


def check_cohort(rows: list[Row], width: int, first: int, count: int) -> None:
    expected = [
        (width, seed, load)
        for seed in range(first, first + count)
        for load in (0.5, 1, 2, 4, 8)
    ]
    require(
        [(r["width"], r["seed"], r["load"]) for r in rows] == expected,
        "cohort mismatch",
    )
    for r in rows:
        for key in ("features", "twin"):
            require(
                len(r[key]) == 3 and all(0 < x <= 1 for x in r[key]), "invalid spectrum"
            )


def statistics(vectors: Row, reserved: bool) -> Row:
    roster = load(ROOT / "checkpoints.json")
    expected = roster["reserved" if reserved else "development"]
    models = vectors["models"]
    require(
        [[m["repo"], m["step"], m["revision"]] for m in models] == expected,
        "panel mismatch",
    )
    check_cohort(
        vectors["teachers"], 256 if reserved else 128, 88000 if reserved else 3300, 8
    )
    for m in models:
        require(
            m["device"] == "NVIDIA L40S"
            and len(m["meter"]["seconds"]) == 5
            and min(m["meter"]["seconds"]) > 0,
            "timing mismatch",
        )
        for mode in ("bf16", *MODES):
            rows = m["profiles"][mode]
            require(
                len(rows) == 48
                and all(
                    len(r["healed"]) == 4 and abs(math.fsum(r["healed"])) < 1e-8
                    for r in rows
                ),
                "incomplete fingerprint",
            )
    dump(vectors)
    return summarize(vectors, load(RESULTS / "calibration.json")["coefficients"])


def verify() -> Row:
    meta = load(MANIFEST)
    require(load(BINDING) == binding(), "binding drift")
    files = [ROOT / name for name in meta["files"]]
    for p in files:
        require(
            digest(p) == meta["files"][str(p.relative_to(ROOT))],
            "digest mismatch " + p.name,
        )
    require(
        (ROOT / "SHA256SUMS").read_text()
        == sums([MANIFEST, *[p for p in files if p.parent != STAGE]], ROOT),
        "development checksum drift",
    )
    require(
        (STAGE / "SHA256SUMS_STAGE2").read_text()
        == sums([BINDING, *STAGE.glob("*.py")], STAGE),
        "scorer checksum drift",
    )
    cal = load(RESULTS / "calibration.json")
    check_cohort(cal["fit"][:60], 16, 1100, 12)
    check_cohort(cal["fit"][60:], 64, 2200, 12)
    roster = load(ROOT / "checkpoints.json")
    revisions = [s for rows in roster.values() for _, _, s in rows]
    require(
        len(revisions) == len(set(revisions)) == 16
        and all(re.fullmatch("[0-9a-f]{40}", s) for s in revisions),
        "revision overlap",
    )
    vectors = load(RESULTS / "validation_paired_vectors.json")
    summary = load(RESULTS / "validation_summary.json")
    require(
        close(statistics(vectors, False), summary), "development statistics mismatch"
    )
    require(
        (RESULTS / "validation_report.md").read_text()
        == report(summary, "Development validation"),
        "report mismatch",
    )
    return meta


def artifacts(vectors: Row, ref: str) -> dict[str, str]:
    stats = statistics(vectors, True)
    parts = {
        FILES[0]: dump(vectors),
        FILES[1]: dump(stats),
        FILES[2]: report(stats, "Confirmation"),
    }
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in parts.items()}
    parts[FILES[3]] = dump(
        {
            "key": KEY,
            "binding": digest(BINDING),
            "human_authorization": ref,
            "retries": 0,
            "sha256": hashes,
        }
    )
    return parts


def replay(data: dict[str, bytes]) -> None:
    receipt = json.loads(data[FILES[3]])
    authorize(receipt["binding"], receipt["human_authorization"])
    require(receipt["key"] == KEY and receipt["retries"] == 0, "invalid receipt")
    for name in FILES[:3]:
        require(
            hashlib.sha256(data[name]).hexdigest() == receipt["sha256"][name],
            "export hash mismatch",
        )
    stats = json.loads(data[FILES[1]])
    require(
        close(statistics(json.loads(data[FILES[0]]), True), stats), "replay mismatch"
    )
    require(data[FILES[2]] == report(stats, "Confirmation").encode(), "report mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=["replay"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    verify()
    if args.command and args.verify:
        replay({k: (RESULTS / k).read_bytes() for k in FILES})
        print("Held-out replay verified.")
    elif args.command or args.verify:
        parser.error("use replay --verify")
    else:
        require(not any(RESULTS.glob("heldout_*")), "confirmation present")
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
