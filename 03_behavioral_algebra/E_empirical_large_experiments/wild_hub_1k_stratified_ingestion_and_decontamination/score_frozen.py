"""Offline by default. Nothing here materializes a reserved prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from analyze import cohort_counts
from statistics_panel import report

ROOT = Path(__file__).resolve().parent
SCORER = ROOT / "stage2_scorer"
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = SCORER / "scorer_binding.json"
SUMS = ROOT / "SHA256SUMS"
SECOND = SCORER / "SHA256SUMS_STAGE2"
PACKAGE = ROOT.parents[1] / "behavioral-algebra"
EXTERNAL = [
    PACKAGE / "src/behavioral_algebra/wild_hub_ingestor.py",
    PACKAGE / "configs/wild_hub_ingestor_ablation.json",
    ROOT.parents[2]
    / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/decontamination.py",
]
EXTERNAL += [
    EXTERNAL[-1].with_name(name + ".py")
    for name in ("tikhonov_rosetta", "rosetta_probes")
]
EXTERNAL.append(
    ROOT.parents[2]
    / "04_weight_decoding/weight-decoding/src/weight_decoding/detached_modal_runner.py"
)
RECEIPTS = [
    "headers",
    "screening",
    "eligibility",
    "open",
    "development",
    "compute_cost_receipt",
    "preflight",
]


def digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or indirect artifact")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "roster.json",
        ROOT / "README.md",
        *EXTERNAL,
        *[RESULTS / (name + ".json") for name in RECEIPTS],
    ]


def hashes(paths: list[Path], base: Path) -> dict[str, str]:
    return dict(sorted((os.path.relpath(p, base), digest(p)) for p in paths))


def sums(paths: list[Path], base: Path) -> str:
    return "".join(f"{h}  {name}\n" for name, h in hashes(paths, base).items())


def readiness_digest() -> str:
    """Bind the CPU inspection without a self-reference to its own receipt."""
    paths = [p for p in files() if p.name != "preflight.json"]
    paths.extend(SCORER.glob("*.py"))
    return hashlib.sha256(sums(paths, ROOT).encode()).hexdigest()


def binding() -> dict[str, Any]:
    return {
        "development_manifest": digest(MANIFEST),
        "development_sums": digest(SUMS),
        "scorer": hashes(list(SCORER.glob("*.py")), SCORER),
        "retries": 0,
        "claim_key": ROOT.name + ":template_aware_v1:stage2",
    }


AUTHORIZED_HUMAN_TOKEN_SHA256 = (
    "a5474fbe8a1cc9f2479d922c38b902bfebdd14847f7018c90243fbcc83473f1e"
)


def validate_token_format(value: str) -> None:
    if not re.fullmatch(
        r"^human:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
        value,
    ):
        raise ValueError("human authorization required")


def authorize(value: str) -> None:
    validate_token_format(value)
    if hashlib.sha256(value.encode()).hexdigest() != AUTHORIZED_HUMAN_TOKEN_SHA256:
        raise ValueError("human authorization required")


def verify() -> str:
    if json.loads(MANIFEST.read_text())["files"] != hashes(
        files(), ROOT
    ) or SUMS.read_text() != sums(files() + [MANIFEST], ROOT):
        raise ValueError("development mismatch")
    if json.loads(BINDING.read_text()) != binding() or SECOND.read_text() != sums(
        [*SCORER.glob("*.py"), BINDING], SCORER
    ):
        raise ValueError("scorer mismatch")
    pins = json.loads((ROOT / "roster.json").read_text())
    headers = json.loads((RESULTS / "headers.json").read_text())["rows"]
    if (
        len(pins) != 1000
        or len({r["repo"].lower() for r in pins}) != 1000
        or any(sum(r["stage"] == s for r in pins) != 500 for s in (1, 2))
        or any(
            r["trust_remote_code"] is not False
            or not re.fullmatch("[a-f0-9]{40}", r["revision"])
            for r in pins
        )
        or any(
            any(h[k] != v for k, v in p.items())
            for p, h in zip((r for r in pins if r["stage"] == 1), headers, strict=True)
        )
    ):
        raise ValueError("roster mismatch")
    measured = json.loads((RESULTS / "open.json").read_text())["rows"]
    expected = {
        r["repo"] for r in headers if r["stage"] == 1 and r["status"] == "eligible"
    }
    if len(measured) != len(expected) or {r["repo"] for r in measured} != expected:
        raise ValueError("wrong cohort")
    from eligibility import verify_matrix

    verify_matrix(
        measured,
        json.loads((RESULTS / "eligibility.json").read_bytes()),
        json.loads((RESULTS / "screening.json").read_bytes()),
    )
    durability = json.loads((RESULTS / "preflight.json").read_text())
    if (
        any(durability[k] != 0 for k in ("claims", "locks", "outputs"))
        or durability["key"] != ROOT.name + ":template_aware_v1:stage2"
        or durability["state"]
        != "/vol/refinement_state/" + ROOT.name + "/template_aware_v1"
        or durability["modal"] != "1.7.0"
        or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", durability["input"])
    ):
        raise ValueError("invalid preflight")
    return digest(BINDING)


def commitment(data: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def replay(data: dict[str, Any], bound: str) -> None:
    headers = data["headers"]
    pins = json.loads((ROOT / "roster.json").read_bytes())
    expected = sorted(pins, key=lambda x: x["stage"])
    if any(
        any(row.get(k) != v for k, v in pin.items())
        for row, pin in zip(headers, expected, strict=True)
    ):
        raise ValueError("cohort identity")
    counts = cohort_counts(
        headers, data.get("measurements", {}).get("rows", []), sealed=True
    )
    native = {
        r["repo"]
        for r in data["measurements"]["rows"]
        if r.get("gate") == "pass" and r["chat_template"]
    }
    open_native = native.intersection(h["repo"] for h in headers if h["stage"] == 1)
    total = counts["n_open_measured"] + counts["n_reserved_measured"]
    if (
        any(data.get(k) != v for k, v in counts.items())
        or data.get("donors") != total
        or data["selection"]["500"]["unquarantined"]["admitted"] != len(open_native)
        or data["selection"]["1000"]["unquarantined"]["admitted"] != len(native)
        or any(
            name not in native
            for arms in data["selection"].values()
            for arm in arms.values()
            for name in arm["winners"]
        )
    ):
        raise ValueError("donor admission mismatch")
    if (
        data["binding"] != bound
        or set(data["curve"]) != {"100", "300", "500", "1000"}
        or data["report"] != report(data["curve"])
    ):
        raise ValueError("replay mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--human-authorization")
    group.add_argument("--replay", type=Path)
    parser.add_argument("--binding")
    parser.add_argument("--commitment")
    args = parser.parse_args()
    bound = verify()
    artifact = RESULTS / "heldout.json"
    anchor = ROOT / "heldout_commitment.sha256"
    if (
        args.human_authorization is None
        and args.replay is None
        and (artifact.exists() or anchor.exists() or args.commitment is not None)
    ):
        args.replay = artifact
        if args.commitment is None:
            args.commitment = anchor.read_text().strip()
    if args.replay:
        data = json.loads(args.replay.read_text())
        claim = data["receipt"]
        validate_token_format(claim["authorization"])
        if (
            not args.commitment
            or commitment(data) != args.commitment
            or claim["binding"] != bound
            or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", claim["input"])
            or not re.fullmatch("fc-[A-Za-z0-9]+", claim["call_id"])
        ):
            raise ValueError("custody commitment")
        replay(data, bound)
        print("Held-out replay verified.")
    elif args.human_authorization is not None:
        if args.binding != bound:
            raise ValueError("binding")
        authorize(args.human_authorization)
        from stage2_scorer.evaluate_heldout import launch

        launch(args.human_authorization, bound)
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
