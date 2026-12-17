"""Offline verification and exact paired inference. Uses only the standard library."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

ARMS = (
    "base",
    "vertex",
    "convex",
    "convex_cone",
    "vertex_only",
    "arithmetic",
    "ties",
    "dare",
    "della",
    "stock",
    "evolution",
    "fuse",
    "loreft",
    "svf",
)
SIZES = ("3", "7")
UNIT = 1_000_000
BINDING = "scorer_binding.json"
MANIFEST = "dev_freeze_manifest.json"
VECTORS = "heldout_vectors.json"
REPORT = "heldout_report.json"
RECEIPT = "receipt.json"
OUTPUT = "heldout_stage2"


KEY = "confirmation"


def identity(binding: str, auth: str, owner: str, call_id: str) -> dict[str, Any]:
    if (
        not re.fullmatch("[a-f0-9]{64}", binding)
        or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", owner)
        or not re.fullmatch(r"fc-[A-Za-z0-9]+", call_id)
        or not re.fullmatch(r"human:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", auth)
    ):
        raise ValueError("Invalid authority")
    return {
        "key": KEY,
        "binding": binding,
        "authorization": auth,
        "authorization_sha256": hashlib.sha256(auth.encode()).hexdigest(),
        "owner": owner,
        "call_id": call_id,
        "retries": 0,
    }


def canonical(data: Any) -> bytes:
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise TypeError(path)
    return result


def verify_files(root: Path, entries: dict[str, str]) -> None:
    for name, sha in entries.items():
        p = root / name
        if (
            not p.resolve().is_relative_to(root.resolve())
            or p.is_symlink()
            or digest(p) != sha
        ):
            raise ValueError(name)


def verify(root: Path, expected: str) -> dict[str, Any]:
    if not re.fullmatch("[a-f0-9]{64}", expected) or digest(root / BINDING) != expected:
        raise ValueError("Unapproved binding")
    binding = get(root / BINDING)
    if digest(root / MANIFEST) != binding["manifest"]:
        raise ValueError("Freeze mismatch")
    manifest = get(root / MANIFEST)
    verify_files(root, manifest["artifacts"])
    verify_files(root, binding["study"])
    cfg = manifest["settings"]
    if set(cfg["open_tasks"]) & set(cfg["confirmation_tasks"]):
        raise ValueError("Stage overlap")
    return manifest


def checksums(root: Path, manifest: dict[str, Any]) -> bytes:
    names = set(manifest["artifacts"]) | {
        BINDING,
        MANIFEST,
        "README.md",
        "mypy.ini",
        "ruff.toml",
        "preflight.json",
    }
    return "".join(
        f"{digest(root / name)}  {name}\n" for name in sorted(names)
    ).encode()


def lower(diffs: list[int], width: int, draws: int = 10000) -> int:
    """Stratify by task and pair by item. Bonferroni across both receivers."""
    if (
        width < 1
        or len(diffs) != 5 * width
        or draws < 1
        or any(type(x) is not int for x in diffs)
    ):
        raise ValueError("Paired vector")
    rng = random.Random(4061)
    if not any(diffs):
        return 0
    totals = []
    for _ in range(draws):
        totals.append(
            sum(
                diffs[start + rng.randrange(width)]
                for start in range(0, len(diffs), width)
                for _ in range(width)
            )
        )
    return sorted(totals)[(draws - 1) // (20 * len(SIZES) * (len(ARMS) - 1))]


def summarize(
    payload: dict[str, Any], tasks: list[str], n: int, *, confirm: bool
) -> dict[str, Any]:
    if set(payload) != set(SIZES) or len(set(tasks)) != 5:
        raise ValueError("Incomplete design")
    report: dict[str, Any] = {}
    for size in SIZES:
        arms = payload[size]
        if set(arms) != set(ARMS):
            raise ValueError("Missing arm")
        base = arms["base"]
        vectors: dict[str, list[int]] = {}
        rows: dict[str, Any] = {}
        for name in ARMS:
            scores = arms[name]["scores"]
            if set(scores) != set(tasks):
                raise ValueError("Missing task")
            vector = []
            for task in tasks:
                row = scores[task]
                vals = row["values"]
                if (
                    len(vals) != n
                    or len(row["items"]) != n
                    or len({item[0] for item in row["items"]}) != n
                    or row["items"] != base["scores"][task]["items"]
                    or row["metric"] != base["scores"][task]["metric"]
                    or any(type(v) is not int or not 0 <= v <= UNIT for v in vals)
                    or not abs(row["mean"] - sum(vals) / (n * UNIT)) < 1e-6
                ):
                    raise ValueError("Unpaired or invalid observation")
                vector.extend(vals)
            vectors[name] = vector
            guard = arms[name]["guard"]
            reference = base["guard"]
            rolls = guard["rollouts"]
            if (
                len(rolls) != 4
                or any(
                    len(s) != 256 or any(type(t) is not int or t < 0 for t in s)
                    for s in rolls
                )
                or guard["tokens"] != reference["tokens"]
                or guard["tokens"] <= 0
                or not math.isfinite(guard["nll"])
                or guard["nll"] < 0
            ):
                raise ValueError("Guard panel")
            repeats = [
                253 - len({tuple(s[i : i + 4]) for i in range(253)}) for s in rolls
            ]
            if repeats != guard["repeats"]:
                raise ValueError("Four-gram mismatch")
            ppl = math.exp((guard["nll"] - reference["nll"]) / guard["tokens"])
            drift = (sum(repeats) - sum(reference["repeats"])) / (4 * 253)
            rows[name] = {
                "mean": sum(vector) / (len(vector) * UNIT),
                "ppl_ratio": ppl,
                "repetition_delta": drift,
                "guard_pass": ppl <= 1.010 and drift <= 0.01,
            }
        report[size] = {"arms": rows}
        if confirm:
            bounds = {
                name: lower(
                    [a - b for a, b in zip(vectors["vertex"], v, strict=True)], n
                )
                for name, v in vectors.items()
                if name != "vertex"
            }
            report[size].update(
                lower_numerators=bounds,
                denominator=n * 5 * UNIT,
                passed=rows["vertex"]["guard_pass"] and min(bounds.values()) > 0,
            )
    return report


def receipt_for(claim: dict[str, Any], vectors: str, report: str) -> bytes:
    expected = identity(
        claim["binding"], claim["authorization"], claim["owner"], claim["call_id"]
    )
    if canonical(claim) != canonical(expected):
        raise ValueError("Claim schema")
    commitment = {
        "owner": claim["owner"],
        "authorization_sha256": claim["authorization_sha256"],
        "binding": claim["binding"],
        "lock_sha256": hashlib.sha256(canonical(claim)).hexdigest(),
        "vectors_sha256": vectors,
    }
    return canonical(
        {
            "claim": claim,
            "lock_sha256": commitment["lock_sha256"],
            "hashes": {VECTORS: vectors, REPORT: report},
            "claim_commitment_sha256": hashlib.sha256(
                canonical(commitment)
            ).hexdigest(),
        }
    )


def export(
    payload: dict[str, Any], claim: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, bytes]:
    normalized = json.loads(json.dumps(payload, allow_nan=False))
    summary = summarize(
        normalized, cfg["confirmation_tasks"], cfg["confirmation_items"], confirm=True
    )
    files = {VECTORS: canonical(normalized), REPORT: canonical(summary)}
    files[RECEIPT] = receipt_for(
        claim,
        hashlib.sha256(files[VECTORS]).hexdigest(),
        hashlib.sha256(files[REPORT]).hexdigest(),
    )
    return files


def replay(
    folder: Path,
    binding: str,
    cfg: dict[str, Any],
    *,
    persisted: dict[str, Any] | None = None,
    commitment: str | None = None,
) -> dict[str, bytes]:
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {
        VECTORS,
        REPORT,
        RECEIPT,
    }:
        raise ValueError("Incomplete export")
    files = {}
    for name in (RECEIPT, VECTORS, REPORT):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid export file")
        files[name] = path.read_bytes()
    receipt = json.loads(files[RECEIPT])
    if commitment is not None and receipt["claim_commitment_sha256"] != commitment:
        raise ValueError("Claim differs from the scoring call")
    claim = receipt["claim"]
    if claim["binding"] != binding or (
        persisted is not None and canonical(claim) != canonical(persisted)
    ):
        raise ValueError("Receipt claim mismatch")
    if files[RECEIPT] != receipt_for(
        claim,
        hashlib.sha256(files[VECTORS]).hexdigest(),
        hashlib.sha256(files[REPORT]).hexdigest(),
    ):
        raise ValueError("Invalid claim commitment")
    if files != export(json.loads(files[VECTORS]), claim, cfg):
        raise ValueError("Invalid export")
    return files


def main() -> None:
    root = Path(__file__).resolve().parent
    binding = digest(root / BINDING)
    manifest = verify(root, binding)
    if (root / "SHA256SUMS").read_bytes() != checksums(root, manifest):
        raise ValueError("Stage 1 checksums")
    cfg = manifest["settings"]
    payload = {k: get(root / f"results/validate_{k}.json")["arms"] for k in SIZES}
    summary = summarize(payload, cfg["open_tasks"], cfg["open_items"], confirm=False)
    if summary != get(root / "results/development.json"):
        raise ValueError("Development summary")
    if sys.argv[1:] not in ([], ["replay", "--verify"]):
        raise ValueError("Usage: python -S score_frozen.py [replay --verify]")
    folder = root / "results" / OUTPUT
    commitment = os.environ.get("MUAT_CLAIM_COMMITMENT_SHA256")
    if sys.argv[1:] or folder.exists() or folder.is_symlink() or commitment is not None:
        replay(folder, binding, cfg, commitment=commitment)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
