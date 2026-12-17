"""Offline replay. Requires neither Git, third party packages nor a volume."""

from __future__ import annotations

import json
import re
from pathlib import Path
from uuid import UUID

from analysis import checks, report
from runtime import CONFIG, HERE, KEY, ROOT, Record, canonical, digest, read

RESULTS = HERE / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BIND = HERE / "stage2_scorer/scorer_binding.json"
EXPORT = "heldout.json"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def identity(record: Record) -> None:
    for key, pattern in (
        ("input", r"in-[a-zA-Z0-9]+(?::[0-9]+-[0-9]+)?"),
        ("task", r"ta-[a-zA-Z0-9]+"),
        ("call", r"fc-[a-zA-Z0-9]+"),
    ):
        require(
            re.fullmatch(pattern, record[key]) is not None, "Invalid worker identity"
        )


def authorization(value: str) -> None:
    require(
        value.startswith("human:")
        and str(UUID(value[6:])) == value[6:]
        and UUID(value[6:]).int != 0,
        "Expected human approval",
    )


def verify() -> Record:
    binding = read(BIND)
    require(
        binding["key"] == KEY and binding["manifest"] == digest(MANIFEST),
        "Manifest binding",
    )
    manifest = read(MANIFEST)
    for files in (binding["scorer"], binding["packages"], manifest["sources"]):
        for rel, expected in files.items():
            p = (ROOT / rel).resolve()
            require(
                p.is_relative_to(ROOT) and digest(p) == expected, "Changed file " + rel
            )
    validation = read(RESULTS / "validation.json")
    require(checks(validation), "Failed development invariants")
    require(
        validation["depth"] >= 24 and len(set(validation["leverage"])) == 12, "Depth"
    )
    for arm in ("parallel", "single", "greedy", "four", "fused"):
        require(
            validation["arms"][arm]["traces"] == 1 + 4 * validation["depth"],
            "Unmatched schedule",
        )
    readback = read(RESULTS / "readback.json")
    flops = readback["network_flops"]
    require(
        set(flops) == set(validation["zero"])
        and len(set(flops.values())) == 1
        and flops["fused"] > 0
        and readback["matched_update_hashes"] == len(validation["artifacts"])
        and readback["changed_predictions"] == 0,
        "Network budget or reload mismatch",
    )
    names = {arm + ".safetensors" for arm in read(CONFIG)["arms"] if arm != "base"}
    require(
        names == set(validation["artifacts"])
        and validation["artifacts"] == manifest["updates"],
        "Update set",
    )
    require(
        report(validation["arms"], validation, sealed=False)
        == read(RESULTS / "summary.json"),
        "Open replay",
    )
    return manifest


def exported(arms: Record, claim: Record, splits: Record) -> Record:
    identity(claim)
    authorization(claim["authorization"])
    require(
        claim["key"] == KEY
        and claim["owner"] == claim["input"]
        and claim["binding"] == digest(BIND),
        "Invalid owner or binding",
    )
    ids = splits["ids"]
    require(
        set(ids) == {"P_fit", "P_select", "G_cov", "G_cal", "X_heldout", "G_heldout"}
        and len(ids["X_heldout"]) == 128
        and len(ids["G_heldout"]) == 16,
        "Split roster",
    )
    for k, values in read(HERE / "teachers.json")["split"]["ids"].items():
        require(ids[k] == values, "Changed open prompts")
    flat = [s for row in ids.values() for s in row]
    require(
        len(set(flat)) == len(flat)
        and all(re.fullmatch("[a-f0-9]{64}", s) for s in flat),
        "Overlapping inputs",
    )
    overlap = splits["overlap"]
    require(
        all(
            overlap[k] == 0
            for k in ("exact_overlap_count", "ngram_overlap_count", "ast_overlap_count")
        )
        and overlap["max_sim"] < overlap["tau_decontam"] == 0.5,
        "Overlap",
    )
    payload = {
        "claim": claim,
        "splits": splits,
        "arms": arms,
        "report": report(arms, read(RESULTS / "validation.json"), sealed=True),
    }
    normalized: Record = json.loads(json.dumps(payload, allow_nan=False))
    return normalized


def replay(path: Path) -> Record:
    value = read(path)
    expected = exported(value["arms"], value["claim"], value["splits"])
    require(
        path.name == EXPORT and path.read_text() == canonical(expected),
        "Invalid export",
    )
    return expected


if __name__ == "__main__":
    verify()
    path = RESULTS / EXPORT
    if path.exists():
        print(canonical(replay(path)["report"]))
    else:
        print("Verified development artifacts. Held-out results absent.")
