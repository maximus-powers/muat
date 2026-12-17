"""Verify the development freeze or replay an independently committed export."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from paths import ATLAS, ROOT

from analyze import verify_assignment
from barrier import input_id
from custody import EXPORT_FILES, digest, make_receipt, read

__all__ = ["EXPORT_FILES", "read", "replay", "summarize", "verify"]

Row = dict[str, Any]


def summarize(charts: Row, n: int) -> Row:
    if set(charts) != {
        "active",
        "random",
        "contrast",
        "relative",
        "mutual_knn",
        "isotropic",
        "tikhonov",
    }:
        raise ValueError("incomplete methods")
    counts = {}
    for name, chart in charts.items():
        if set(chart["pairs"]) != {"audio-image", "audio-text", "image-text"}:
            raise ValueError("incomplete views")
        count = 0
        for pair in chart["pairs"].values():
            verify_assignment(pair, n)
            count += sum(map(sum, pair["hits"]))
        if chart["recall"] != count / (6 * n):
            raise ValueError("recall")
        counts[name] = count
    return {"directed": 6 * n, "hits": counts}


def verify(root: Path) -> str:
    path = root / "scorer_binding.json"
    manifest = root / "dev_freeze_manifest.json"
    binding = read(path)
    dev = read(manifest)
    if (
        binding["key"] != root.name + ":template_aware_v1:stage2"
        or binding["retries"] != 0
        or binding["development_sha256"] != digest(manifest)
        or dev["stage"] != 1
    ):
        raise ValueError("binding")
    for group in (dev, binding):
        for name, expected in group["files"].items():
            if digest(root.parents[2] / name) != expected:
                raise ValueError("artifact mismatch " + name)
    results = root / "results"
    dry = read(results / "preflight.json")
    input_id(dry["input"])
    if dry["key"] != binding["key"] or any(
        dry[k] != 0 for k in ("claims", "locks", "outputs")
    ):
        raise ValueError("seal")
    if summarize(read(results / "comparison.json"), 64) != read(
        results / "development.json"
    ):
        raise ValueError("development")
    matrix = read(results / "eligibility.json")
    from eligibility import verify_matrix

    verify_matrix(
        read(ATLAS / "results/open.json")["rows"],
        matrix,
        read(results / "screening.json"),
    )
    roster = read(results / "roster.json")
    if len(roster["champions"]) != 13 or len(roster["contrasts"]) != 2:
        raise ValueError("roster")
    native = {
        r["repo"]
        for r in read(ATLAS / "results/open.json")["rows"]
        if r.get("chat_template") is True
    }
    for suite, vertices in roster["champions"].items():
        if len(vertices) != 4 or any(
            v["repo"] not in native or not matrix[v["repo"]][suite]["eligible"]
            for v in vertices.values()
        ):
            raise ValueError("ineligible champion")
    return digest(path)


def replay(
    root: Path, directory: Path, bound: str, commitment: str | None = None
) -> Row:
    receipt = make_receipt(directory, bound)
    if receipt != read(directory / "heldout_receipt.json") or (
        commitment is not None and commitment != receipt["claim_commitment_sha256"]
    ):
        raise ValueError("custody receipt")
    summary = summarize(read(directory / "heldout_vectors.json"), 96)
    if summary != read(directory / "heldout_summary.json"):
        raise ValueError("summary")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--commitment")
    args = parser.parse_args()
    bound = verify(ROOT)
    folder = args.replay or ROOT / "heldout"
    anchor = ROOT / "heldout_commitment.sha256"
    if args.replay is None and args.commitment is None and anchor.exists():
        args.commitment = anchor.read_text().strip()
    if args.replay is not None or args.commitment is not None or folder.exists():
        if not args.commitment:
            raise ValueError("independent claim commitment required")
        replay(ROOT, folder, bound, args.commitment)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")
