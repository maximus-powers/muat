"""Offline verification and replay. This module cannot load a checkpoint."""

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from inference import report, summarize

MANIFEST = Path("results/dev_freeze_manifest.json")
BINDING = Path("stage2_scorer/scorer_binding.json")
SCORER = Path("stage2_scorer/evaluate_heldout.py")
FILES = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_receipt.json",
    "heldout_report.md",
)
AUTH = r"human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}"
KEY = "cross_architecture_manifold_transfer:stage2_v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(data: object) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def check(ok: bool) -> None:
    if not ok:
        raise ValueError("freeze verification failed")


def binding() -> dict[str, str]:
    return {"key": KEY, "manifest": sha(MANIFEST), "scorer": sha(SCORER)}


def verify() -> None:
    check(BINDING.read_bytes() == encode(binding()))
    manifest = json.loads(MANIFEST.read_bytes())
    for path, digest in manifest["files"].items():
        check(sha(Path(path)) == digest)
    results = json.loads(Path("results/development.json").read_bytes())
    models = list(json.loads(Path("models.json").read_bytes()))
    check(list(results["folds"]) == models[:3])
    for name, fold in results["folds"].items():
        check(fold["train"] == [n for n in models[:3] if n != name])
        check(summarize(fold["rows"], confirm=False) == fold["summary"])
    for obj in [results, *results["folds"].values()]:
        check(
            len(set(obj["panel"])) == len(obj["panel"]) == 24
            and set(obj["panel"]) <= set(range(96))
        )
    proof = json.loads(Path("results/durability.json").read_bytes())
    digest = hashlib.sha256(("durability/" + proof["nonce"]).encode()).hexdigest()
    check(
        proof["writer"]["digest"]
        == proof["reader"]["reload"]
        == proof["cleanup"]["digest"]
        == digest
    )
    check(
        proof["cleanup"]["commit"] == "removed" and proof["after"]["reload"] == "absent"
    )
    check(
        len({proof[k]["task"] for k in ("writer", "reader", "cleanup", "after")}) == 4
    )


def payload(
    rows: list[dict[str, Any]],
    authorization: str,
    task: str,
    provenance: dict[str, Any],
) -> dict[str, bytes]:
    if not re.fullmatch(AUTH, authorization) or not task:
        raise PermissionError("missing authorization or task")
    summary = summarize(rows, confirm=True)
    out = {
        FILES[0]: encode(rows),
        FILES[1]: encode(summary),
        FILES[3]: report(summary).encode(),
    }
    receipt = {
        "key": KEY,
        "binding": sha(BINDING),
        "human_authorization": authorization,
        "input": task,
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in out.items()},
        "provenance": provenance,
    }
    out[FILES[2]] = encode(receipt)
    return out


def replay(folder: Path) -> None:
    actual = {k: (folder / k).read_bytes() for k in FILES}
    r = json.loads(actual[FILES[2]])
    check(
        actual
        == payload(
            json.loads(actual[FILES[0]]),
            r["human_authorization"],
            r["input"],
            r["provenance"],
        )
    )


def main() -> None:
    verify()
    if sys.argv[1:] == ["replay", "--verify"]:
        replay(Path("results"))
        print("Held-out replay verified.")
    elif len(sys.argv) == 1:
        check(not any(Path("results").glob("heldout_*")))
        print("Development freeze verified. Stage 2 remains sealed.")
    else:
        raise SystemExit("usage: python -S score_frozen.py [replay --verify]")


if __name__ == "__main__":
    main()
