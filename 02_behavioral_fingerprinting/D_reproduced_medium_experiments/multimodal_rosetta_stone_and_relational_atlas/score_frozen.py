"""Verify a development freeze or replay an exported result. Requires only Python."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

from replay import paired, require, summarize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCORER = ROOT / "stage2_scorer"
KEY = "multimodal_rosetta_stone_and_relational_atlas:stage2_v1"
BINDING = SCORER / "scorer_binding.json"
PACKAGE = "../../behavioral-fingerprinting/"
CONFIG = PACKAGE + "configs/multimodal_rosetta_atlas_ablation.json"
DEV = (
    "README.md",
    "results/midpoint/panel.json",
    "results/midpoint/summary.json",
    "results/midpoint/validation.json",
    "collect.py",
    "development.py",
    "metrics.py",
    "models.py",
    "prefetch.py",
    "replay.py",
    "report.py",
    "runtime.py",
    "scenes.py",
    "score_frozen.py",
    "freeze.py",
    "test_protocol.py",
    "dev_freeze_manifest.json",
    CONFIG,
    PACKAGE + "src/behavioral_fingerprinting/multimodal_rosetta_atlas.py",
    PACKAGE + "tests/test_multimodal_rosetta_atlas.py",
    *(
        "results/" + n + ".json"
        for n in (
            "snapshots",
            "durability",
            "compute_cost_receipt",
            "panel",
            "validation",
            "summary",
        )
    ),
)
STAGE = ("__init__.py", "durability.py", "evaluate_heldout.py")
FILES = ("heldout_vectors.json", "heldout_summary.json", "heldout_receipt.json")


def dump(obj: Any) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("ascii")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sums(base: Path, names: tuple[str, ...]) -> bytes:
    lines = []
    for name in sorted(names):
        path = base / name
        require(path.is_file() and not path.is_symlink(), "missing or linked " + name)
        lines.append(digest(path.read_bytes()) + "  " + name + "\n")
    return "".join(lines).encode()


def binding() -> dict[str, Any]:
    return {
        "key": KEY,
        "retries": 0,
        "outputs": list(FILES),
        "pairs": 96,
        "development": digest((ROOT / "SHA256SUMS").read_bytes()),
        "scorer": digest((SCORER / "SHA256SUMS_STAGE2").read_bytes()),
        "manifest": digest((ROOT / "dev_freeze_manifest.json").read_bytes()),
    }


def input_id(value: str) -> None:
    require(
        bool(re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", value)),
        "bad Modal input id",
    )


def authorize(ref: str) -> None:
    require(
        ref.startswith("human:")
        and str(UUID(ref[6:])) == ref[6:]
        and UUID(ref[6:]).int != 0,
        "explicit human authorization required",
    )


def verify() -> str:
    require((ROOT / "SHA256SUMS").read_bytes() == sums(ROOT, DEV), "development drift")
    require(
        (SCORER / "SHA256SUMS_STAGE2").read_bytes() == sums(SCORER, STAGE),
        "scorer drift",
    )
    require(BINDING.read_bytes() == dump(binding()), "binding drift")
    config = json.loads((ROOT / CONFIG).read_bytes())
    require(
        config["pairs"] == {"fit": 128, "validation": 64, "heldout": 96}
        and config["anchors"] == 64,
        "split drift",
    )
    roster = config["roster"]
    require(
        len(roster)
        == len({r["repo"] for r in roster})
        == len({r["revision"] for r in roster})
        == 12
        and all(re.fullmatch("[0-9a-f]{40}", r["revision"]) for r in roster),
        "invalid roster",
    )
    for split in config["pairs"]:
        require(
            sorted(r["view"] for r in roster if r["split"] == split)
            == ["audio", "diffusion", "image", "text"],
            "missing view",
        )
    panel = json.loads((RESULTS / "panel.json").read_bytes())
    for name in ("active", "passive"):
        items = panel[name]
        require(
            len(items) == len(set(items)) == 64
            and all(type(x) is int and 0 <= x < 128 for x in items),
            "panel leakage",
        )
    require(
        panel["union"] == sorted(set(panel["active"] + panel["passive"])),
        "panel mismatch",
    )
    proof = json.loads((RESULTS / "durability.json").read_bytes())
    events = proof["events"]
    require(
        [event["operation"] for event in events]
        == ["write+commit", "reload", "unlink+commit", "reload"]
        and events[1]["sha256"] == digest(proof["nonce"].encode())
        and events[-1]["sha256"] == "absent",
        "durability mismatch",
    )
    for event in events:
        input_id(event["input_id"])
    require(
        len({event["input_id"] for event in events}) == 4, "reused durability input"
    )
    summary = json.loads((RESULTS / "summary.json").read_bytes())
    input_id(summary.pop("runtime")["input_id"])
    summary.pop("fit")
    require(
        summary
        == summarize(json.loads((RESULTS / "validation.json").read_bytes()), 64),
        "validation replay mismatch",
    )
    return digest(BINDING.read_bytes())


def artifacts(
    raw: dict[str, Any],
    ref: str,
    run: str,
    lower_bound: Callable[[list[int]], int] = paired,
) -> dict[str, bytes]:
    authorize(ref)
    input_id(run)
    models = json.loads((ROOT / CONFIG).read_bytes())["roster"]
    expected = {r["view"]: r["repo"] for r in models if r["split"] == "heldout"}
    size = 2 * (96 + len(json.loads((RESULTS / "panel.json").read_bytes())["union"]))
    require(
        {k: v["repo"] for k, v in raw["receipts"].items()} == expected
        and all(v["observations"] == size for v in raw["receipts"].values()),
        "wrong confirmation roster",
    )
    files = {FILES[0]: dump(raw), FILES[1]: dump(summarize(raw, 96, lower_bound))}
    files[FILES[2]] = dump(
        {
            "input_id": run,
            "human_authorization": ref,
            "key": KEY,
            "binding": digest(BINDING.read_bytes()),
            "sha256": {k: digest(v) for k, v in files.items()},
        }
    )
    return files


def replay(files: dict[str, bytes], ref: str) -> None:
    require(set(files) == set(FILES), "partial or unexpected export")
    receipt = json.loads(files[FILES[2]])
    require(
        artifacts(json.loads(files[FILES[0]]), ref, receipt["input_id"]) == files,
        "held-out replay mismatch",
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--human-authorization")
    p.add_argument("--export", type=Path, default=RESULTS)
    args = p.parse_args()
    verify()
    found = {f.name: f.read_bytes() for f in args.export.glob("heldout_*")}
    if found or args.human_authorization or args.export != RESULTS:
        authorize(args.human_authorization or "")
        replay(found, args.human_authorization)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
