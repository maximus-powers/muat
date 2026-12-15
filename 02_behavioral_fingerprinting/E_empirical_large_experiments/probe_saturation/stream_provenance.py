"""Verify an externally pinned continuation before admitting the first retry."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from tooling.harness.local_study import digest, file_hash


def signed_record(archive: Path, expected: str) -> dict:
    path = archive / "amendment.json"
    if file_hash(path) != expected:
        raise ValueError("Unpinned continuation")
    proof = json.loads(path.read_bytes())
    key = archive / "public.pem"
    if file_hash(key) != proof["public_key_sha256"]:
        raise ValueError("Changed signing key")
    subprocess.run(
        [
            "openssl",
            "pkeyutl",
            "-verify",
            "-pubin",
            "-inkey",
            key,
            "-rawin",
            "-in",
            path,
            "-sigfile",
            archive / "amendment.sig",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return dict(proof, amendment_sha256=expected)


def verify_stop(state: Path, archive: Path, proof: dict) -> dict:
    job = proof["previous_job"]
    if Path(job).name != job or job in ("", ".", ".."):
        raise ValueError("Invalid prior job")
    for name in ("status.json", "output.log", "transfers.json"):
        expected = proof["stop_sha256"][name]
        if file_hash(archive / name) != expected:
            raise ValueError("Changed stop archive")
        if (
            name != "transfers.json"
            and file_hash(state.parent / job / name) != expected
        ):
            raise ValueError("Changed stop evidence")
    return json.loads((archive / "transfers.json").read_bytes())


def verify_charges(entries: list[dict], spent: dict, proof: dict) -> None:
    """Every completed interval includes the attempt that stopped it."""
    cutoff = proof["cutoff"]
    if not 0 < cutoff < len(entries):
        raise ValueError("Invalid retry index")
    indices = list(range(cutoff + 1))
    if "prior_amendment" in proof:
        first = proof["prior_amendment"]["cutoff"]
        if not 0 < first < cutoff:
            raise ValueError("Invalid prior retry index")
        indices.insert(first, first)
    charges = [
        {"index": i, "charged_bytes": entries[i]["expected_bytes"]} for i in indices
    ]
    if (
        spent["attempts"] != charges
        or spent["total"] != proof["charged_bytes"]
        or spent["total"] != sum(row["charged_bytes"] for row in charges)
    ):
        raise ValueError("Changed transfer history")


def committed_hash(revision: str, path: Path) -> str:
    relative = path.resolve().relative_to(Path.cwd())
    data = subprocess.check_output(["git", "show", f"{revision}:{relative}"])
    return hashlib.sha256(data).hexdigest()


def read_amendment(
    state: Path, expected: str, binding: dict, entries: list[dict], spent: dict
) -> dict:
    archive = state / "stream_stop_02"
    proof = signed_record(archive, expected)
    history = state / "stream_stop"
    prior = signed_record(history, proof["prior_amendment"]["amendment_sha256"])
    commits = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD^", "HEAD^^"], text=True
    ).splitlines()
    helper = Path(__file__)
    script = helper.with_name("stream.py")
    if (
        prior != proof["prior_amendment"]
        or commits != [proof["commit"], prior["commit"], prior["previous_commit"]]
        or proof["previous_commit"] != prior["commit"]
        or proof["previous_stream_sha256"] != prior["stream_sha256"]
        or any(proof[k] != value for k, value in binding.items())
        or prior["previous_stream_sha256"] != committed_hash(commits[2], script)
        or prior["stream_sha256"] != committed_hash(commits[1], script)
        or prior["provenance_sha256"] != committed_hash(commits[1], helper)
        or proof["stream_sha256"] != committed_hash(commits[0], script)
        or proof["provenance_sha256"] != committed_hash(commits[0], helper)
        or proof["provenance_sha256"] != file_hash(helper)
        or proof["roster_sha256"] != file_hash(state / "roster_prelock.json")
        or proof["prompt_sha256"] != file_hash(state / "prompt_bank.json")
        or proof["analysis_sha256"] != file_hash(helper.with_name("analyze.py"))
        or proof["scoring_sha256"]
        != file_hash(
            helper.resolve().parents[2]
            / "behavioral-fingerprinting/src/behavioral_fingerprinting/scoring.py"
        )
        or any(
            proof[k] != prior[k]
            for k in (
                "release_sha256",
                "protocol_v2_sha256",
                "roster_sha256",
                "prompt_sha256",
                "analysis_sha256",
                "scoring_sha256",
                "transfer_cap",
            )
        )
    ):
        raise ValueError("Changed continuation inputs")
    original = verify_stop(state, history, prior)
    stopped = verify_stop(state, archive, proof)
    if (
        file_hash(state / "responses/transfers.json")
        != proof["stop_sha256"]["transfers.json"]
        or stopped != spent
        or spent["protocol_v2_sha256"] != binding["protocol_v2_sha256"]
        or original["protocol_v2_sha256"] != binding["protocol_v2_sha256"]
    ):
        raise ValueError("Changed transfer history")
    verify_charges(entries, original, prior)
    verify_charges(entries, spent, proof)
    return proof


def verify_prefix(
    folder: Path, entries: list[dict], binding: dict, proof: dict
) -> tuple[dict[str, str], set[str]]:
    """Verify each historical range against exactly one pinned executable."""
    prior = proof.get("prior_amendment")
    epochs = [prior, proof] if prior else [proof]
    codes = {binding["stream_sha256"], *(p["previous_stream_sha256"] for p in epochs)}
    if len(codes) != len(epochs) + 1 or (
        prior
        and (
            prior["stream_sha256"] != proof["previous_stream_sha256"]
            or not 0 < prior["cutoff"] < proof["cutoff"]
        )
    ):
        raise ValueError("Invalid executable history")
    names = {f"{i:03d}.json" for i in range(proof["cutoff"])}
    if {p.name for p in folder.glob("*.json")} - {"transfers.json"} != names:
        raise ValueError("Missing or unexpected condition receipt")
    receipts = {name: file_hash(folder / name) for name in sorted(names)}
    for epoch in epochs:
        prefix = {
            f"{i:03d}.json": receipts[f"{i:03d}.json"] for i in range(epoch["cutoff"])
        }
        if digest(prefix) != epoch["prefix_sha256"]:
            raise ValueError("Changed condition receipts")
    seen = set()
    payloads = set()
    for i, name in enumerate(receipts):
        path = folder / name
        record = json.loads(path.read_bytes())
        epoch = next(item for item in epochs if i < item["cutoff"])
        identity = dict(
            binding,
            stream_sha256=epoch["previous_stream_sha256"],
            index=i,
            entry_sha256=digest(entries[i]),
        )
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
