"""Standard-library integrity checks and paired bootstrap replay."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from analysis_plan import ARMS, Record, summary
from storage import HERE, PACKAGES, PINS, ROOT, canonical, digest

RESULTS = HERE / "results"
STAGE = HERE / "stage2_scorer"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = STAGE / "scorer_binding.json"
SUMS = HERE / "SHA256SUMS"
BOUND = STAGE / "SHA256SUMS_STAGE2"
KEY = ROOT.name + ":stage2"
LOCK = ROOT.parent / "unseal_claims" / (ROOT.name + ".lock")
DEST = ROOT / "results"


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def read(p: Path) -> Record:
    data: Record = json.loads(p.read_bytes())
    return data


def sources() -> list[Path]:
    return [
        *HERE.glob("*.py"),
        HERE / "README.md",
        HERE / "mypy.ini",
        RESULTS / "training.json",
        RESULTS / "durability.json",
        *RESULTS.glob("validation_*"),
    ]


def hashes(files: list[Path]) -> dict[str, str]:
    return {str(p.relative_to(HERE)): digest(p) for p in sorted(files)}


def checksums(files: list[Path]) -> str:
    return "".join(f"{sha}  {name}\n" for name, sha in hashes(files).items())


def binding() -> Record:
    return {
        "key": KEY,
        "manifest": digest(MANIFEST),
        "scorer": hashes(list(STAGE.glob("*.py"))),
        "retries": 0,
        "python": "3.11",
        "modal": "1.7.0",
    }


def stage_files() -> list[Path]:
    return [*STAGE.glob("*.py"), BINDING]


def all_files() -> list[Path]:
    return [*sources(), MANIFEST, *stage_files(), BOUND]


def report(stats: Record) -> str:
    n = stats["pairs"]
    lines = [
        f"# {stats['split'].capitalize()} results",
        "",
        f"Selected on validation - {stats['selected']}.",
        "",
        f"Overall accuracy pools {2 * n} choices. First and final each cover {n} items. Both requires two correct predictions. Solve counts exact answers in 48 problem rollouts. Repeat drift is in percentage points over all 54 rollouts.",
        "",
        "| Arm | Overall | First | Final | Both | Solve | General PPL ratio | Technical ratio | Repeat | Drift (pp) | Distinct trigrams |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        m = stats["arms"][name]
        lines.append(
            f"| {name} | {m['accuracy']:.2%} | {m['single']:.2%} | {m['final']:.2%} | {m['both']} | {round(48 * m['solve'])}/48 | {m['general_ratio']:.6f} | {m['technical_ratio']:.6f} | {m['repeat']:.2%} | {100 * m['repeat_drift']:+.3f} | {m['distinct_trigram']:.2%} |"
        )
    lines += [
        "",
        "| Contrast | Gain | Paired 95% interval | One-sided 99% lower bound |",
        "|---|---:|---:|---:|",
    ]
    for key, v in stats["paired"].items():
        lo, hi = v["interval95"]
        lines.append(
            f"| {key} | {v['difference']:+.2%} | [{lo:+.2%}, {hi:+.2%}] | {v['lower99']:+.2%} |"
        )
    if stats["split"] == "validation":
        lines += [
            "",
            "These estimates are descriptive. Calibration prose was used to set step sizes. The reserved retention test remains sealed.",
        ]
    return "\n".join(lines) + "\n"


def verify() -> Record:
    check(SUMS.read_text() == checksums(all_files()), "Development checksums")
    check(
        BOUND.read_text() == checksums(stage_files())
        and BINDING.read_text() == canonical(binding()),
        "Scorer changed",
    )
    manifest = read(MANIFEST)
    check(
        manifest["sources"] == hashes(sources())
        and manifest["models"] == PINS
        and set(manifest["packages"]) == set(PACKAGES),
        "Source trees",
    )
    data = summary(read(RESULTS / "validation_paired_vectors.json"))
    check(
        canonical(data) == (RESULTS / "validation_summary.json").read_text()
        and report(data) == (RESULTS / "validation_report.md").read_text()
        and data["selected"] == manifest["selected"],
        "Validation mismatch",
    )
    files = manifest["volume"]
    check(
        {p for p in files if p.startswith("fits/")}
        == {f"fits/{a}.pt" for a in (*ARMS[1:], "consensus")},
        "Incomplete fits",
    )
    training = read(RESULTS / "training.json")
    ledger = training["ledger"]
    check(
        set(ledger) == set(ARMS[1:])
        and len({x["padded_tokens"] for x in ledger.values()}) == 1,
        "Fit parity",
    )
    check(sorted(training["order"]) == list(range(24)), "Ranking")
    for name, item in ledger.items():
        size = 0 if name in ARMS[1:3] else 18874368
        check(
            item["drift"] <= 1e-5
            and item["added_bytes"] == size == sum(item["widths"]) * 2048 * 6
            and 0 <= item["alpha"] <= 1,
            "Budget",
        )
    proof = read(RESULTS / "durability.json")
    events = proof["events"]
    value = hashlib.sha256(proof["nonce"].encode()).hexdigest()
    check(
        len({e["task"] for e in events}) == 4
        and events[0]["sha256"] == events[1]["value"] == events[2]["sha256"] == value
        and events[3]["value"] == "absent",
        "Volume durability",
    )
    return manifest


def identity(record: Record) -> None:
    for key, pattern in [
        ("task", r"ta-[A-Z0-9]{26}"),
        ("call", r"fc-[A-Z0-9]{26}"),
        ("input", r"in-[a-zA-Z0-9]{26}(?::[0-9]+-[0-9]+)?"),
    ]:
        check(bool(re.fullmatch(pattern, record[key])), "Modal identity")


def authorization(human: str) -> None:
    check(
        bool(re.fullmatch(r"human:trust-region:[A-Za-z0-9._/-]{3,128}", human)),
        "Separate human authorization required",
    )


def exported(data: Record, record: Record) -> dict[str, str]:
    identity(record)
    authorization(record["human"])
    check(
        record["binding"] == digest(BINDING) and record["key"] == KEY, "Foreign claim"
    )
    stats = summary(data, read(MANIFEST)["selected"])
    out = {
        "heldout_paired_vectors.json": canonical(data),
        "heldout_summary.json": canonical(stats),
        "heldout_report.md": report(stats),
    }
    receipt = {
        "claim": record,
        "manifest": digest(MANIFEST),
        "files": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in out.items()},
    }
    return out | {"heldout_receipt.json": canonical(receipt)}


def replay(folder: Path) -> Record:
    claim: Record = read(folder / "heldout_receipt.json")["claim"]
    files = exported(read(folder / "heldout_paired_vectors.json"), claim)
    check(
        {p.name: p.read_text() for p in folder.glob("heldout_*")} == files,
        "Replay mismatch",
    )
    return claim


if __name__ == "__main__":
    verify()
    if sys.argv[1:] == ["replay", "--verify"]:
        replay(RESULTS)
        print("Held-out replay verified.")
    elif len(sys.argv) == 1:
        check(not list(RESULTS.glob("heldout_*")), "Already exported")
        print("Development freeze verified. Stage 2 remains sealed.")
    else:
        raise SystemExit("Usage: python -S score_frozen.py [replay --verify]")
