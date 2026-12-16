"""Verify a development freeze or replay signed-off paired observations offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SCORER = ROOT / "stage2_scorer"
STATE = Path("/vol/refinement_state") / ROOT.name
LOCK = STATE.parent / "unseal_claims" / (ROOT.name + ".lock")
MANIFEST = ROOT / "results/dev_freeze_manifest.json"
BINDING = SCORER / "scorer_binding.json"
SUMMARY = ROOT / "results/heldout_summary.json"
VECTORS = ROOT / "results/heldout_paired_vectors.json"


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p: Path) -> dict[str, Any]:
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected object")
    return data


def files(base: Path) -> list[Path]:
    if base == SCORER:
        return sorted([*base.glob("*.py"), BINDING, base / "README.md"])
    return sorted(
        [
            *base.glob("*.py"),
            *base.glob("*.json"),
            base / "README.md",
            base / "ruff.toml",
            *(
                p
                for p in (base / "results").glob("*")
                if p.suffix in {".md", ".json"} and not p.name.startswith("heldout_")
            ),
        ]
    )


def sums(base: Path, paths: Iterable[Path]) -> str:
    return "".join(f"{sha(p)}  {p.relative_to(base)}\n" for p in paths)


def binding() -> dict[str, Any]:
    return dict(
        manifest=sha(MANIFEST),
        development=sha(ROOT / "SHA256SUMS"),
        scorer=sha(SCORER / "evaluate_heldout.py"),
        retries=0,
        claim=str(LOCK),
        draws=10000,
        tail=0.025 / 3,
    )


def check() -> dict[str, Any]:
    for base, name in [(ROOT, "SHA256SUMS"), (SCORER, "SHA256SUMS_STAGE2")]:
        if (base / name).read_text() != sums(base, files(base)):
            raise ValueError(f"Invalid {name}")
    if read(BINDING) != binding():
        raise ValueError("Bad scorer binding")
    m = read(MANIFEST)
    if (
        m["revisions"] != read(ROOT / "revisions.json")
        or m["access"] != {"heldout": 0, "base_7b": 0}
        or len(m["order"]) != 375
    ):
        raise ValueError("Invalid development manifest")
    return m


def artifacts(m: dict[str, Any]) -> None:
    for name, digest in m["artifacts"].items():
        if sha(STATE / name) != digest:
            raise ValueError(f"Artifact mismatch {name}")


def offline() -> None:
    if __package__:
        from .paired import replay
    else:
        import importlib

        replay = importlib.import_module("paired").replay
    m = check()
    rows = json.loads(VECTORS.read_text())
    result = replay(rows, m["small"], m["order"])
    if read(SUMMARY) != dict(
        binding=sha(BINDING), vectors=sha(VECTORS), count=len(rows), results=result
    ):
        raise ValueError("Replay mismatch")
    print("All three paired contrasts verified.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["replay"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.mode:
        if not args.verify:
            parser.error("Specify replay --verify")
        offline()
    else:
        m = check()
        if LOCK.exists() or VECTORS.exists() or SUMMARY.exists():
            raise PermissionError("Already claimed")
        if STATE.exists():
            artifacts(m)
            if (STATE / "hf/hub/models--Qwen--Qwen2.5-7B").exists():
                raise ValueError("Endpoint present")
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
