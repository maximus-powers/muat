"""Verify an externally pinned continuation before admitting the first retry."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tooling.harness.local_study import digest, file_hash


def read_amendment(
    state: Path, expected: str, binding: dict, entries: list[dict], spent: dict
) -> dict:
    archive = state / "stream_stop"
    path = archive / "amendment.json"
    if file_hash(path) != expected:
        raise ValueError("Unpinned continuation")
    proof = json.loads(path.read_bytes())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (
        proof["commit"] != commit
        or any(proof[k] != value for k, value in binding.items())
        or proof["previous_stream_sha256"] == binding["stream_sha256"]
        or proof["provenance_sha256"] != file_hash(Path(__file__))
        or proof["roster_sha256"] != file_hash(state / "roster_prelock.json")
        or proof["prompt_sha256"] != file_hash(state / "prompt_bank.json")
    ):
        raise ValueError("Changed continuation inputs")
    prior = proof["previous_job"]
    if Path(prior).name != prior or prior in ("", ".", ".."):
        raise ValueError("Invalid prior job")
    for name in ("status.json", "output.log", "transfers.json"):
        source = (
            state / "responses" if name == "transfers.json" else state.parent / prior
        )
        sha = proof["stop_sha256"][name]
        if file_hash(archive / name) != sha or file_hash(source / name) != sha:
            raise ValueError("Changed stop evidence")
    cutoff = proof["cutoff"]
    if not 0 < cutoff < len(entries):
        raise ValueError("Invalid retry index")
    charges = [
        {"index": i, "charged_bytes": entries[i]["expected_bytes"]}
        for i in range(cutoff + 1)
    ]
    if (
        spent["protocol_v2_sha256"] != binding["protocol_v2_sha256"]
        or spent["attempts"] != charges
        or spent["total"] != proof["charged_bytes"]
        or spent["total"] != sum(row["charged_bytes"] for row in charges)
    ):
        raise ValueError("Changed transfer history")
    return dict(proof, amendment_sha256=expected)


def verify_prefix(
    folder: Path, entries: list[dict], binding: dict, proof: dict
) -> tuple[dict[str, str], set[str]]:
    """Only the immutable prefix can use the previous executable's digest."""
    previous = dict(binding, stream_sha256=proof["previous_stream_sha256"])
    names = {f"{i:03d}.json" for i in range(proof["cutoff"])}
    if {p.name for p in folder.glob("*.json")} - {"transfers.json"} != names:
        raise ValueError("Missing or unexpected condition receipt")
    receipts = {name: file_hash(folder / name) for name in sorted(names)}
    if digest(receipts) != proof["prefix_sha256"]:
        raise ValueError("Changed condition receipts")
    seen = set()
    payloads = set()
    for i, name in enumerate(receipts):
        path = folder / name
        record = json.loads(path.read_bytes())
        identity = dict(previous, index=i, entry_sha256=digest(entries[i]))
        if record["identity"] != identity:
            raise ValueError("Incorrect stream or roster identity")
        if record["status"] == "accepted":
            npz = path.with_suffix(".npz")
            if (
                record["dtype"] != "float32"
                or record["weights_sha256"] in seen
                or file_hash(npz) != record["response_sha256"]
            ):
                raise ValueError("Duplicate or altered response")
            seen.add(record["weights_sha256"])
            payloads.add(npz)
        elif record["status"] == "duplicate":
            if record["weights_sha256"] not in seen:
                raise ValueError("Unmatched duplicate")
        elif record["status"] != "unsupported" or not record.get("reason"):
            raise ValueError("Invalid technical exclusion")
    if set(folder.glob("*.npz")) != payloads:
        raise ValueError("Unexpected response payload")
    return receipts, seen
