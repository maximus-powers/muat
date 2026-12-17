"""Offline integrity and replay. This module uses only the Python standard library."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REF = ROOT / "stage2_scorer"
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = REF / "scorer_binding.json"
CLAIM = "functional_meta_kl_cross_species_compiler:stage2_v1"
PACKAGES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": "04_weight_decoding/weight-decoding",
    "weight_editing": "04_weight_decoding/weight-decoding",
}
OUTPUTS = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_receipt.json",
)
Json = dict[str, Any]


def encode(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Json:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or encode(data) != path.read_bytes():
        raise ValueError("Invalid canonical record: " + path.name)
    return data


def check_input(worker: str) -> None:
    if not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", worker):
        raise ValueError("Invalid Modal input")


def authorize(value: str) -> None:
    if (
        not value.startswith("human:")
        or str(uuid.UUID(value[6:])) != value[6:]
        or not uuid.UUID(value[6:]).int
    ):
        raise ValueError("Explicit human authorization required")


def package_file(name: str) -> Path:
    package, suffix = name.split("/", 1)
    if ".." in Path(suffix).parts or suffix.startswith("/"):
        raise ValueError("Invalid package path")
    mounted = ROOT == Path("/root/experiment")
    if package == "configs":
        return (
            Path("/root/configs")
            if mounted
            else ROOT.parents[1] / "weight-decoding/configs"
        ) / suffix
    base = (
        Path("/root/packages")
        if mounted
        else ROOT.parents[2] / PACKAGES[package] / "src"
    )
    return base / package / suffix


def checksum(paths: list[Path], root: Path) -> bytes:
    return "".join(
        f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths)
    ).encode()


def development_files() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "mypy.ini",
        ROOT / "README.md",
        RESULTS / "pooling_diagnostic.json",
        RESULTS / "training.json",
        RESULTS / "validation.json",
    ]


def verify(binding: str, complete: bool = True) -> Json:
    manifest = read(MANIFEST)
    if digest(BINDING) != binding or read(BINDING) != {
        "claim": CLAIM,
        "freeze": digest(MANIFEST),
        "scorer": digest(REF / "evaluate_heldout.py"),
    }:
        raise ValueError("Scorer binding drift")
    if (
        checksum([BINDING, REF / "evaluate_heldout.py"], REF)
        != (REF / "SHA256SUMS_STAGE2").read_bytes()
    ):
        raise ValueError("Scorer checksum mismatch")
    files = development_files()
    if manifest["files"] != {str(p.relative_to(ROOT)): digest(p) for p in files}:
        raise ValueError("Development source or result drift")
    if (
        ROOT == Path("/root/experiment")
        or (ROOT.parents[1] / "weight-decoding").is_dir()
    ) and any(digest(package_file(k)) != v for k, v in manifest["packages"].items()):
        raise ValueError("Package drift")
    training = read(RESULTS / "training.json")
    if manifest["checkpoint"] != training["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    check_input(training["input"])
    validation = read(RESULTS / "validation.json")
    if not agrees(validation, False, validation["diagnostics"]):
        raise ValueError("Development metrics do not replay")
    if complete:
        durable = read(RESULTS / "durability.json")
        check_input(durable["input"])
        if (
            durable["binding"] != binding
            or durable["checkpoint"] != manifest["checkpoint"]
            or any(durable[k] != 0 for k in ("claims", "locks", "outputs"))
        ):
            raise ValueError("Stage 2 is not clean at freeze")
        files.extend(
            [
                MANIFEST,
                RESULTS / "durability.json",
                RESULTS / "compute_cost_receipt.json",
                REF / "SHA256SUMS_STAGE2",
            ]
        )
        if checksum(files, ROOT) != (ROOT / "SHA256SUMS").read_bytes():
            raise ValueError("Development checksums differ")
    return manifest


def ordered_costs(
    matrix: list[list[int]], ids: range
) -> list[tuple[int, tuple[int, ...]]]:
    return sorted(
        (sum(matrix[i][j] for i, j in zip(ids, p, strict=True)), p)
        for p in itertools.permutations(ids)
    )


def summarize(report: Json, sealed: bool) -> Json:
    """Independently replay integer assignment and bootstrap from the paired vectors."""
    modes = ("edit", "compile", "G_heldout_unseen" if sealed else "G_val_unseen")
    ids = [
        (m, t, s)
        for m in modes
        for t in ("selective_ssm", "sparse_moe")
        for s in ((81, 82, 83) if sealed else (61, 62, 63))
    ]
    expected = {
        "unedited",
        "relational/long",
        "relational/best",
        "relational/open_loop",
    } | {
        k + "/" + v
        for k in ("terminal", "relational", "projection", "prior", "shuffled")
        for v in ("one_shot", "causal_error_stream", "process_verified_tree")
    }
    if [(r["mode"], r["species"], r["seed"]) for r in report["rows"]] != ids:
        raise ValueError("Incomplete teacher pairing")
    if (
        not 0 < report["peak_allocated_bytes"] < 2_000_000_000
        or report["positions_per_teacher"] != 64
    ):
        raise ValueError("Invalid evaluation budget")
    ledgers = report["measured_matmul_flops"]
    if set(ledgers) != {"1", "2"} or any(
        set(v) != {"tree", "long", "best"}
        or len(set(v.values())) != 1
        or type(v["tree"]) is not int
        or v["tree"] <= 0
        for v in ledgers.values()
    ):
        raise ValueError("Unmatched FLOPs")
    primary = "relational/causal_error_stream"
    output: Json = {}
    for mode in modes:
        rows = [r for r in report["rows"] if r["mode"] == mode]
        for i, row in enumerate(rows):
            metrics = row["metrics"]
            if set(metrics) != expected:
                raise ValueError("Incomplete controls")
            for name, m in metrics.items():
                trial_count = (
                    0
                    if name == "unedited" or name.endswith("one_shot")
                    else (32 if name.endswith(("tree", "long", "best")) else 8)
                )
                if (
                    type(m["agreement"]) is not int
                    or not 0 <= m["agreement"] <= 64
                    or not 0 < m["cal_ratio"] <= 1.007
                    or m["trials"] != trial_count
                    or type(m["abstained"]) is not bool
                    or len(m["costs"]) != 6
                    or not all(math.isfinite(c) and c >= 0 for c in m["costs"])
                    or m["costs"][i] != m["kl"]
                ):
                    raise ValueError("Invalid paired observation")
                ratio = m["retention_ratio"]
                if sealed:
                    if (
                        not math.isfinite(ratio)
                        or ratio <= 0
                        or m["retained"] is not (ratio <= 1.010)
                    ):
                        raise ValueError("Invalid retention")
                elif ratio is not None or m["retained"] is not None:
                    raise ValueError("Unexpected confirmation data")
            wins = all(
                metrics["relational/process_verified_tree"]["kl"]
                < metrics["relational/" + v]["kl"]
                for v in ("long", "best")
            )
            if wins is not row["tree_beats_both"]:
                raise ValueError("Search comparison mismatch")
        matrix = [
            [round(c * 10**9) for c in r["metrics"][primary]["costs"]] for r in rows
        ]
        costs = ordered_costs(matrix, range(6))
        gap = costs[1][0] - costs[0][0]
        within = min(
            v[1][0] - v[0][0]
            for v in (ordered_costs(matrix, range(i, i + 3)) for i in (0, 3))
        )
        strict = sum(r[i] < min(r[:i] + r[i + 1 :]) for i, r in enumerate(matrix))
        delta = [
            r["metrics"][primary]["agreement"]
            - r["metrics"]["terminal/causal_error_stream"]["agreement"]
            for r in rows
        ]
        rng = random.Random(34881)
        lower = sorted(sum(rng.choices(delta, k=6)) for _ in range(10000))[99]
        output[mode] = {
            "lower": lower,
            "gap": gap,
            "within_gap": within,
            "strict": strict,
            "assignment": list(costs[0][1]),
            "passes": lower > 0
            and gap > 0
            and within > 0
            and strict == 6
            and all(r["metrics"][primary]["retained"] is True for r in rows),
        }
    return output


def agrees(report: Json, sealed: bool, received: Json) -> bool:
    # The Hungarian solver may choose another minimizing permutation in a tie.
    expected = summarize(report, sealed)
    for mode, stats in expected.items():
        if stats["gap"] == 0:
            perm = received[mode]["assignment"]
            if sorted(perm) != list(range(6)):
                return False
            rows = [
                r["metrics"]["relational/causal_error_stream"]["costs"]
                for r in report["rows"]
                if r["mode"] == mode
            ]

            def cost(order: list[int], rows: list[list[float]] = rows) -> int:
                return sum(
                    round(row[j] * 10**9) for row, j in zip(rows, order, strict=True)
                )

            if cost(perm) != cost(stats["assignment"]):
                return False
            stats["assignment"] = perm
    return encode(expected) == encode(received)


def replay(folder: Path, binding: str, authorization: str) -> None:
    authorize(authorization)
    vectors, summary, receipt = (folder / n for n in OUTPUTS)
    record = read(receipt)
    check_input(record["input"])
    if (
        record["binding"] != binding
        or record["claim"] != CLAIM
        or record["authorization"] != authorization
        or record["hashes"] != {p.name: digest(p) for p in (vectors, summary)}
        or not agrees(read(vectors), True, read(summary))
    ):
        raise ValueError("Held-out replay mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-authorization")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    binding = digest(BINDING)
    verify(binding)
    if args.replay is not None or any((RESULTS / n).exists() for n in OUTPUTS):
        replay(args.replay or RESULTS, binding, args.human_authorization or "")
        print("Held-out replay verified.")
    elif args.human_authorization:
        parser.error("Authorization is only accepted with replay data")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
