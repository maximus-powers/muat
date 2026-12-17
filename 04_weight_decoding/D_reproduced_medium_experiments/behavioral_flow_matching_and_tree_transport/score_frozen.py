"""Verify a development freeze or replay a signed-off export without Git or torch."""

from __future__ import annotations

import argparse
import json
import re
import uuid
from hashlib import sha256
from pathlib import Path

from reporting import Record, summarize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCORER = ROOT / "stage2_scorer"
CLAIM = "behavioral_flow_matching_and_tree_transport:stage2_v1"
FILES = ("heldout_paired_vectors.json", "heldout_summary.json", "heldout_receipt.json")
DEV = (
    "fit.json",
    "durability.json",
    "validation.json",
    "summary.json",
    "compute_cost_receipt.json",
    "dev_freeze_manifest.json",
)
BINDING = SCORER / "scorer_binding.json"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def encode(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def read(path: Path) -> Record:
    result: Record = json.loads(path.read_text())
    return result


def check_input(value: str) -> None:
    if re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", value) is None:
        raise ValueError("Malformed Modal input")


def authorize(binding: str, token: str) -> None:
    if (
        binding != digest(BINDING)
        or not token.startswith("human:")
        or str(uuid.UUID(token[6:])) != token[6:]
        or uuid.UUID(token[6:]).int == 0
    ):
        raise ValueError("Human authorization and matching binding required")


def inventory() -> dict[str, str]:
    # Pin consumed modules independently of unrelated package additions.
    packages = {
        "behavioral_fingerprinting": [
            "__init__.py",
            "decontamination.py",
            "open_texts.json",
            "dual_channel_tokens.py",
            "prefix_tree_probes.py",
            "probing_strategies.py",
            "rosetta_probes.py",
            "streaming_accumulator.py",
        ],
        "weight_decoding": [
            "__init__.py",
            "behavioral_probes.py",
            "behavioral_flow_transport.py",
            "decoder_bakeoff_contract.py",
        ],
        "weight_editing": ["__init__.py"],
        "behavioral_algebra": ["__init__.py"],
    }
    paths: dict[str, Path] = {}
    mounted = ROOT == Path("/root/study")
    decoding = ROOT.parents[1] / "weight-decoding"
    for name, files in packages.items():
        base = decoding
        if not mounted and name == "behavioral_fingerprinting":
            base = (
                ROOT.parents[2]
                / "02_behavioral_fingerprinting/behavioral-fingerprinting"
            )
        elif not mounted and name == "behavioral_algebra":
            base = ROOT.parents[2] / "03_behavioral_algebra/behavioral-algebra"
        directory = (ROOT.parent / "packages" if mounted else base / "src") / name
        for filename in files:
            paths[name + "/" + filename] = directory / filename
    for filename in (
        "decontamination_certificate.json",
        "behavioral_flow_transport_ablation.json",
    ):
        paths["configs/" + filename] = (
            (ROOT.parent if mounted else decoding) / "configs" / filename
        )
    return {name: digest(path) for name, path in paths.items()}


def sources() -> list[Path]:
    return [*ROOT.glob("*.py"), ROOT / "README.md", *(RESULTS / name for name in DEV)]


def checksums(paths: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))


def stage_files() -> list[Path]:
    return [*SCORER.glob("*.py"), BINDING]


def binding_record() -> Record:
    return {
        "claim": CLAIM,
        "development": digest(ROOT / "SHA256SUMS"),
        "scorer": {p.name: digest(p) for p in sorted(SCORER.glob("*.py"))},
    }


def verify(pin: str) -> Record:
    if pin != digest(BINDING) or read(BINDING) != binding_record():
        raise ValueError("Scorer drift")
    if (ROOT / "SHA256SUMS").read_text() != checksums(sources()) or (
        SCORER / "SHA256SUMS_STAGE2"
    ).read_text() != checksums(stage_files()):
        raise ValueError("Checksum drift")
    manifest = read(RESULTS / "dev_freeze_manifest.json")
    if manifest["sources"] != inventory():
        raise ValueError("Dependency drift")
    fit = read(RESULTS / "fit.json")
    durable = read(RESULTS / "durability.json")
    for key in ("reader", "writer"):
        check_input(durable[key])
    if (
        durable["writer"] == durable["reader"]
        or durable["writer"] != fit["input"]
        or manifest["checkpoint"] != fit["checkpoint"]
        or durable["sha256"] != fit["checkpoint"]
    ):
        raise ValueError("Checkpoint mismatch")
    if summarize(read(RESULTS / "validation.json"), False) != read(
        RESULTS / "summary.json"
    ):
        raise ValueError("Open summary mismatch")
    return manifest


def receipt(record: Record, content: dict[str, str]) -> Record:
    return {
        "record": record,
        "sha256": {k: sha256(v.encode()).hexdigest() for k, v in content.items()},
    }


def replay(folder: Path, pin: str) -> None:
    exported = read(folder / FILES[2])
    record = exported["record"]
    if record["binding"] != pin or record["claim"] != CLAIM:
        raise ValueError("Wrong export")
    authorize(pin, record["authorization"])
    check_input(record["input"])
    data = {k: (folder / k).read_text() for k in FILES[:2]}
    if (
        exported != receipt(record, data)
        or encode(summarize(json.loads(data[FILES[0]]), True)) != data[FILES[1]]
    ):
        raise ValueError("Export mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-authorization")
    parser.add_argument("--binding")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    pin = args.binding if args.binding is not None else digest(BINDING)
    verify(pin)
    if args.human_authorization is not None:
        authorize(pin, args.human_authorization)
        print("Authorization format verified. No claim issued.")
    if args.replay is not None:
        replay(args.replay, pin)
        print("Held-out replay verified.")
    elif (RESULTS / FILES[2]).exists():
        replay(RESULTS, pin)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
