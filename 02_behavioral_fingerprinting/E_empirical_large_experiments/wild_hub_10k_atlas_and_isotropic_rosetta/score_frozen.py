"""Portable verification, including direct, site-free replay of exported files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from analyze import analyze, check_panel, paired_charts, verify_assignment
from barrier import input_id

Row = dict[str, Any]


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing artifact")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(payload: Row) -> Row:
    return dict(json.loads(json.dumps(payload, allow_nan=False)))


def emit(path: Path, payload: Row) -> None:
    path.write_text(
        json.dumps(
            canonical(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    )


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
        audit = r["clean"]
        gap = tail(audit["verbatim"]) - tail(audit["twin"])
        if gap != r["forensics"]["gap"] or (gap > threshold) is not r["quarantine"]:
            raise ValueError("screening decision")


def verify(root: Path) -> str:
    bound = root / "scorer_binding.json"
    frozen = root / "dev_freeze_manifest.json"
    binding = read(bound)
    if binding["key"] != root.name + ":stage2" or binding["retries"] != 0:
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


def replay(root: Path, directory: Path, bound: str) -> Row:
    payload = read(directory / "heldout_vectors.json")
    receipt = read(directory / "heldout_receipt.json")
    if (
        receipt["binding"] != bound
        or digest(directory / "heldout_vectors.json") != receipt["vectors_sha256"]
    ):
        raise ValueError("receipt")
    input_id(receipt["owner"])
    summary = analyze(
        read(root / "manifest.json"), payload["rows"], config(root), reserved=True
    )
    if "heldout" in config(root):
        check_decisions(
            payload["rows"],
            read(root / "results/development.json")["controls"]["threshold"],
        )
    summary.update(validate_charts(payload["charts"], config(root)))
    if summary != read(directory / "heldout_summary.json"):
        raise ValueError("reserved replay")
    return summary


def export(
    root: Path, directory: Path, claim: Row, rows: list[Row], charts: Row | None = None
) -> None:
    payload = canonical({"rows": rows, "charts": charts})
    summary = analyze(
        read(root / "manifest.json"), payload["rows"], config(root), reserved=True
    )
    if "heldout" in config(root):
        check_decisions(
            payload["rows"],
            read(root / "results/development.json")["controls"]["threshold"],
        )
    summary.update(validate_charts(payload["charts"], config(root)))
    directory.mkdir(exist_ok=False)
    path = directory / "heldout_vectors.json"
    emit(path, payload)
    emit(directory / "heldout_summary.json", summary)
    emit(directory / "heldout_receipt.json", dict(claim, vectors_sha256=digest(path)))
    replay(root, directory, claim["binding"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    bound = verify(root)
    print(replay(root, args.replay, bound) if args.replay else bound)
