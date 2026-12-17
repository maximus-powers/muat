"""Offline, Git-free freeze verification and replay. No remote execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from audit import FEATURES, audit

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
NAME = "wire_conditioned_equivariant_search_decoder"
CLAIM = NAME + ":stage2_v1"
OUTPUTS = ("heldout_vectors.json", "heldout_summary.json", "heldout_receipt.json")
Record = dict[str, Any]


def encode(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Record:
    data: Record = json.loads(path.read_text())
    return data


def check_input(worker: str) -> None:
    if not re.fullmatch(r"in-[a-zA-Z0-9]+(?::[0-9]+-[0-9]+)?", worker):
        raise ValueError("Invalid input identifier")


def authorize(value: str) -> None:
    if (
        not value.startswith("human:")
        or not re.fullmatch("human:[0-9a-f-]{36}", value)
        or str(uuid.UUID(value[6:])) != value[6:]
        or not uuid.UUID(value[6:]).int
    ):
        raise PermissionError("Separate human authorization required")


def checks(paths: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))


def development() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        *(
            RESULTS / n
            for n in (
                "development.json",
                "compute_cost_receipt.json",
                "durability.json",
                "open_summary.json",
            )
        ),
    ]


def binding() -> Record:
    return {
        "claim": CLAIM,
        "retries": 0,
        "freeze": digest(MANIFEST),
        "development": digest(ROOT / "SHA256SUMS"),
        "evaluator": digest(SCORER / "evaluate_heldout.py"),
    }


def stage_checks() -> str:
    return checks([BINDING, SCORER / "evaluate_heldout.py", ROOT / "SHA256SUMS"])


def verify(pin: str) -> Record:
    if (
        digest(BINDING) != pin
        or read(BINDING) != binding()
        or (SCORER / "SHA256SUMS_STAGE2").read_text() != stage_checks()
    ):
        raise ValueError("Scorer binding mismatch")
    if (ROOT / "SHA256SUMS").read_text() != checks([*development(), MANIFEST]):
        raise ValueError("Development drift")
    m = read(MANIFEST)
    run = read(RESULTS / "development.json")
    proof = read(RESULTS / "durability.json")
    check_input(run["input"])
    check_input(proof["reader"])
    if (
        run["input"] == proof["reader"]
        or m["stage2"] != {"claims": 0, "locks": 0, "outputs": 0}
        or proof["checkpoints"] != run["checkpoints"]
        or proof["writer"] != run["input"]
        or proof["state"] != m["stage2"]
    ):
        raise ValueError("Invalid durability proof")
    if m["checkpoints"] != run["checkpoints"] or set(m["checkpoints"]) != {
        f"open/{run['input']}/{arm}.safetensors" for arm in FEATURES
    }:
        raise ValueError("Invalid checkpoint inventory")
    if ROOT.name == NAME and (ROOT.parents[1] / "weight-decoding").is_dir():
        for key, expected in m["dependencies"].items():
            parts = Path(key).parts
            if parts[0] == "packages":
                src = ROOT.parents[2] / m["package_roots"][parts[1]] / "src"
                path = src.joinpath(*parts[1:])
            else:
                path = ROOT.parents[1] / "weight-decoding" / key
            if digest(path) != expected:
                raise ValueError(key)
    for filename, value in run["source"].items():
        if (ROOT / filename).exists() and digest(ROOT / filename) != value:
            raise ValueError(filename)
    if audit(run["validation"], False) != read(RESULTS / "open_summary.json"):
        raise ValueError("Open replay mismatch")
    preflight = RESULTS / "preflight.json"
    if preflight.exists():
        observed = read(preflight)
        check_input(observed["reader"])
        if (
            observed["binding"] != pin
            or observed["checkpoints"] != 6
            or any(observed[k] != 0 for k in ("claims", "locks", "outputs"))
        ):
            raise ValueError("Preflight drift")
    return m


def receipt(pin: str, authorization: str, worker: str, files: dict[str, str]) -> Record:
    return {
        "binding": pin,
        "authorization": authorization,
        "claim": CLAIM,
        "input": worker,
        "files": {
            name: hashlib.sha256(body.encode()).hexdigest()
            for name, body in files.items()
        },
    }


def replay(directory: Path, human: str) -> None:
    authorize(human)
    pin = digest(BINDING)
    verify(pin)
    record = read(directory / OUTPUTS[2])
    check_input(record["input"])
    files = {n: (directory / n).read_text() for n in OUTPUTS[:2]}
    if record != receipt(pin, human, record["input"], files):
        raise ValueError("Receipt mismatch")
    if encode(audit(json.loads(files[OUTPUTS[0]]), True)) != files[OUTPUTS[1]]:
        raise ValueError("Held-out summary mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", nargs="?", choices=("verify", "replay"), default="verify"
    )
    parser.add_argument("--human-authorization", default="")
    parser.add_argument("--directory", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.directory, args.human_authorization)
        print("Held-out replay verified.")
    else:
        verify(digest(BINDING))
        print("Development freeze verified. Stage 2 remains sealed.")
