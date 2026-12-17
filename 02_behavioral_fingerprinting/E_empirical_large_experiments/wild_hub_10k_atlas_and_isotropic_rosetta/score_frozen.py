"""Portable verification, including direct, site-free replay of exported files."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from analyze import analyze, check_panel, paired_charts, verify_assignment
from barrier import input_id, validate_claim
from custody import (
    EXPORT_FILES,
    VERSION,
    canonical,
    claim_key,
    digest,
    emit,
    make_receipt,
    read,
)


def ingestion_path(root: Path) -> None:
    sys.path.append(
        str(
            root.parents[2]
            / "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
        )
    )


ingestion_path(Path(__file__).resolve().parent)

__all__ = [
    "EXPORT_FILES",
    "canonical",
    "check_decisions",
    "config",
    "digest",
    "emit",
    "export",
    "make_receipt",
    "read",
    "replay",
    "validate_charts",
    "verify",
]

Row = dict[str, Any]


def config(root: Path) -> Row:
    return dict(
        read(
            root.parents[1]
            / "behavioral-fingerprinting/configs/wild_10k_atlas_cartographer.json"
        )
    )


def check_decisions(rows: list[Row], threshold: float) -> None:
    def tail(tokens: list[float]) -> float:
        if not tokens or any(not math.isfinite(x) or x > 0 for x in tokens):
            raise ValueError("invalid audit tokens")
        k = max(1, len(tokens) // 5)
        return math.fsum(sorted(tokens)[:k]) / k

    for r in rows:
        if r["status"] != "measured":
            continue
        from eligibility import verify_template

        verify_template(r)
        audit = r["clean"]
        gap = tail(audit["verbatim"]) - tail(audit["twin"])
        if gap != r["forensics"]["gap"] or (gap > threshold) is not r["quarantine"]:
            raise ValueError("screening decision")


def verify(root: Path) -> str:
    bound = root / "scorer_binding.json"
    frozen = root / "dev_freeze_manifest.json"
    binding = read(bound)
    if binding["key"] != claim_key(root) or binding["retries"] != 0:
        raise ValueError("claim key")
    if digest(frozen) != binding["development_sha256"]:
        raise ValueError("development commitment")
    for files in (binding["files"], read(frozen)["files"]):
        for name, expected in files.items():
            if digest(root.parents[2] / name) != expected:
                raise ValueError("mismatch: " + name)
    roster = read(root / "manifest.json")
    headers = read(root / "headers.json")
    check_panel(roster, headers)
    results = root / "results"
    dry = read(results / "preflight.json")
    input_id(dry["input"])
    if (
        any(dry[k] != 0 for k in ("claims", "locks", "outputs"))
        or dry["modal"] != "1.7.0"
        or dry["key"] != binding["key"]
        or dry["state"] != f"/vol/refinement_state/{root.name}/{VERSION}"
    ):
        raise ValueError("seal")
    panel = read(
        root.parents[1]
        / "D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas/results/panel.json"
    )
    if read(results / "charts.json")["panel"] != panel or any(
        len(panel[k]) != 64
        or len(set(panel[k])) != 64
        or min(panel[k]) < 0
        or max(panel[k]) >= 128
        for k in ("active", "passive")
    ):
        raise ValueError("open panel")
    summary = read(results / "development.json")
    if (
        validate_charts(summary["charts"], {"heldout": config(root)["validation"]})[
            "paired"
        ]
        != summary["paired"]
    ):
        raise ValueError("paired replay")
    records = read(results / "open.json")["rows"]
    from eligibility import verify_matrix

    verify_matrix(
        records, read(results / "eligibility.json"), read(results / "screening.json")
    )
    check_decisions(records, summary["controls"]["threshold"])
    if analyze(roster, records, config(root), reserved=False) != summary["coverage"]:
        raise ValueError("open replay")
    if {r["repo"] for r in headers if r["status"] in ("eligible", "stream")} != {
        r["repo"] for r in records if r.get("attempted")
    }:
        raise ValueError("open attempts")
    return digest(bound)


def validate_charts(charts: Row | None, cfg: Row) -> Row:
    if "heldout" not in cfg:
        return {}
    if not charts or set(charts) != {
        "contrast",
        "active",
        "random",
        "relative",
        "mutual_knn",
        "isotropic",
    }:
        raise ValueError("charts")
    for chart in charts.values():
        if set(chart["pairs"]) != {"audio-image", "audio-text", "image-text"}:
            raise ValueError("view pairs")
        for pair in chart["pairs"].values():
            verify_assignment(pair, cfg["heldout"])
            if len(pair["hits"]) != 2 or any(
                len(r) != cfg["heldout"] for r in pair["hits"]
            ):
                raise ValueError("incomplete")
            if pair["unique"] != (pair["min_gap"] > 0) or (
                not pair["unique"] and pair["correct"] is not None
            ):
                raise ValueError("ambiguous assignment")
        successes = sum(
            sum(row) for pair in chart["pairs"].values() for row in pair["hits"]
        )
        if chart["recall"] != successes / (6 * cfg["heldout"]):
            raise ValueError("recall")
    return {"paired": paired_charts(charts)}


def check_reserved(root: Path, rows: list[Row]) -> None:
    from eligibility import verify_matrix

    check_decisions(
        rows, read(root / "results/development.json")["controls"]["threshold"]
    )
    matrix = {r["repo"]: r["eligibility"] for r in rows if r["status"] == "measured"}
    verify_matrix(rows, matrix, read(root / "results/screening.json"))


def replay(
    root: Path, directory: Path, bound: str, commitment: str | None = None
) -> Row:
    receipt = make_receipt(directory, bound)
    if receipt != read(directory / "heldout_receipt.json") or (
        commitment is not None and receipt["claim_commitment_sha256"] != commitment
    ):
        raise ValueError("custody receipt")
    payload = read(directory / "heldout_vectors.json")
    summary = analyze(
        read(root / "manifest.json"), payload["rows"], config(root), reserved=True
    )
    if "heldout" in config(root):
        check_reserved(root, payload["rows"])
    summary.update(validate_charts(payload["charts"], config(root)))
    if summary != read(directory / "heldout_summary.json"):
        raise ValueError("reserved replay")
    return summary


def export(
    root: Path,
    directory: Path,
    claim: Row,
    rows: list[Row],
    charts: Row | None = None,
    *,
    lock: Path,
) -> None:
    payload = canonical({"rows": rows, "charts": charts})
    summary = analyze(
        read(root / "manifest.json"), payload["rows"], config(root), reserved=True
    )
    if "heldout" in config(root):
        check_reserved(root, payload["rows"])
    summary.update(validate_charts(payload["charts"], config(root)))
    if validate_claim(read(lock), claim["binding"]) != claim:
        raise ValueError("persisted lock")
    directory.mkdir(exist_ok=False)
    (directory / "heldout_lock.json").write_bytes(lock.read_bytes())
    path = directory / "heldout_vectors.json"
    emit(path, payload)
    emit(directory / "heldout_summary.json", summary)
    emit(directory / "heldout_receipt.json", make_receipt(directory, claim["binding"]))
    replay(root, directory, claim["binding"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--commitment")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    bound = verify(root)
    directory = args.replay or root / "heldout"
    if args.replay is None and any((root / name).exists() for name in EXPORT_FILES):
        directory = root
    anchor = root / "heldout_commitment.sha256"
    if args.replay is None and args.commitment is None and anchor.exists():
        args.commitment = anchor.read_text().strip()
    if args.replay is not None or args.commitment is not None or directory.exists():
        if not args.commitment:
            raise ValueError("custody receipt requires independent commitment")
        replay(root, directory, bound, args.commitment)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")
