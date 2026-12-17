"""Standard-library integrity checks and paired replay. No scoring side effects."""

import argparse
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from contrasts import summarize

HERE = Path(__file__).resolve().parent
SCORER = HERE / "stage2_scorer"
KEY = "frontier_scale_deltas_and_cot_trajectory_cones:stage2_v1"
PACKAGE = (
    Path("/package")
    if HERE == Path("/study")
    else HERE.parents[1] / "behavioral-algebra"
)
EXTERNAL = (
    "configs/frontier_scale_cones_ablation.json",
    "src/behavioral_algebra/frontier_scale_cones.py",
    "tests/test_frontier_scale_cones.py",
)


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def human(value: str) -> None:
    require(
        value.startswith("human:") and str(uuid.UUID(value[6:])) == value[6:],
        "human UUID required",
    )


def task(value: str) -> None:
    require(
        bool(re.fullmatch(r"in-[a-zA-Z0-9]+(?::[0-9]+-[0-9]+)?", value)), "bad input id"
    )


def files() -> list[Path]:
    return sorted(
        [
            *HERE.glob("*.py"),
            HERE / "models.json",
            HERE / "metadata.json",
            HERE / "README.md",
            *(HERE / "results").glob("*.json"),
        ]
    )


def sums(paths: list[Path], base: Path) -> bytes:
    return "".join(f"{digest(p)}  {p.relative_to(base)}\n" for p in paths).encode()


def manifest() -> dict[str, Any]:
    return {
        "stage": 1,
        "key": KEY,
        "sealed": True,
        "files": {str(p.relative_to(HERE)): digest(p) for p in files()},
        "package": {p: digest(PACKAGE / p) for p in EXTERNAL},
    }


def binding() -> dict[str, str]:
    return {
        "key": KEY,
        "development": digest(HERE / "dev_freeze_manifest.json"),
        "scorer": digest(SCORER / "SHA256SUMS_STAGE2"),
    }


def verify() -> str:
    require(
        (HERE / "dev_freeze_manifest.json").read_bytes() == encode(manifest()),
        "development changed",
    )
    require(
        (SCORER / "SHA256SUMS_STAGE2").read_bytes()
        == sums(sorted(SCORER.glob("*.py")), SCORER),
        "scorer changed",
    )
    path = HERE / "scorer_binding.json"
    require(path.read_bytes() == encode(binding()), "binding changed")
    require(
        (HERE / "SHA256SUMS").read_bytes()
        == sums(
            files()
            + [HERE / "dev_freeze_manifest.json", path, SCORER / "SHA256SUMS_STAGE2"],
            HERE,
        ),
        "checksum mismatch",
    )
    dev = json.loads((HERE / "results/development.json").read_bytes())
    require(
        dev["contrasts"]
        == summarize({k: v["validation"] for k, v in dev["receivers"].items()}, 8),
        "validation replay",
    )
    proof = json.loads((HERE / "results/durability.json").read_bytes())
    for key in ("writer", "reader", "cleanup", "after"):
        task(proof[key]["task"])
    require(
        proof["writer"]["sha256"] == proof["reader"]["sha256"]
        and proof["after"]["absent"],
        "durability",
    )
    return digest(path)


def replay_bytes(
    receipt_bytes: bytes, data: bytes, summary: bytes, auth: str, bound: str
) -> str:
    human(auth)
    receipt = json.loads(receipt_bytes)
    task(receipt["input"])
    expected = {
        "authorization": auth,
        "key": KEY,
        "binding": bound,
        "input": receipt["input"],
        "measurements": hashlib.sha256(data).hexdigest(),
        "summary": hashlib.sha256(summary).hexdigest(),
    }
    require(receipt == expected, "receipt mismatch")
    require(
        encode(summarize(json.loads(data), 32)) == summary,
        "contrast replay mismatch",
    )
    return str(receipt["input"])


def replay(folder: Path, auth: str, bound: str) -> None:
    replay_bytes(
        (folder / "receipt.json").read_bytes(),
        (folder / "measurements.json").read_bytes(),
        (folder / "summary.json").read_bytes(),
        auth,
        bound,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--human-authorization")
    args = parser.parse_args()
    bound = verify()
    if args.heldout is None and args.human_authorization is None:
        print("Development freeze verified. Stage 2 remains sealed.")
    elif args.heldout and args.human_authorization:
        replay(args.heldout, args.human_authorization, bound)
        print("Held-out replay verified.")
    else:
        parser.error(
            "heldout directory and human authorization must be supplied together"
        )
