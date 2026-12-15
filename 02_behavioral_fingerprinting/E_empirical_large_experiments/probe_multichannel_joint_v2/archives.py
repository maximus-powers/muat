"""Authenticate raw bytes before interpreting any multichannel arrays."""

import io
import json
from pathlib import Path

import numpy as np
from protocol import CAP, Study, checked, extractor, require, sha


def completion(data: Study) -> tuple[dict, str]:
    raw = (data.root / "complete_2b.json").read_bytes()
    proof = json.loads(raw)
    require(
        proof["schema_version"] == 2
        and proof["amendment_sha256"] == data.amendment_sha256
        and len(proof["legacy_eligibility"]) == 28
        and set(proof["legacy_eligibility"])
        == {k for k in proof["receipts"] if int(k.split(".")[0]) < 30}
        and proof["sources"] == data.sources
        and proof["valid"] == len(proof["receipts"]) == 200
        and {f"{i:03d}.json" for i in data.rows} <= proof["receipts"].keys()
        and 0 < proof["transfer_bytes"] <= CAP,
        "Incomplete or incompatible extraction",
    )
    return proof, sha(raw)


def ledger(data: Study, proof: dict) -> None:
    raw = checked(data.root / "transfers_2b.json", proof["ledger_sha256"])
    book = json.loads(raw)
    extractor.validate_book(
        book, extractor.schedule(list(data.rows.values())), finished=True
    )
    require(
        extractor.canonical(book["attempts"]) == data.spec["schedule_sha256"],
        "Wrong transfer plan",
    )
    require(book["total"] == proof["transfer_bytes"], "Wrong transfer sum")
    extractor.authenticate_prefix(data.root, data.spec, book, list(data.rows))


def eligibility(data: Study, proof: dict, i: int) -> dict:
    name = f"{i:03d}.json"
    if i < 30:
        raw = checked(
            extractor.side_path(data.root, i), proof["legacy_eligibility"][name]
        )
        meta = json.loads(raw)
        extractor.validate_sidecar(meta, data.rows[i])
    else:
        meta = json.loads(checked(data.root / name, proof["receipts"][name]))[
            "eligibility"
        ]
        extractor.validate_metadata(meta)
        require("legacy_verified" not in meta, "Unexpected legacy field")
    return meta


def authenticate(data: Study, proof: dict, i: int) -> tuple[bytes, dict]:
    name = f"{i:03d}.json"
    path: Path = data.root / name
    receipt = json.loads(checked(path, proof["receipts"][name]))
    expected = extractor.identity(data.rows[i], data.sources)
    require(receipt["identity"] == expected, "B1 tensor or source mismatch")
    archive = path.with_suffix(".npz")
    require(archive.stat().st_size <= 600_000, "Oversize archive")
    return checked(archive, receipt["npz_sha256"]), expected


def decode(data: Study, proof: dict, i: int) -> dict:
    raw, expected = authenticate(data, proof, i)
    schema = extractor.schema(i)
    meta = eligibility(data, proof, i)
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        require(json.loads(str(arrays["identity"])) == expected, "Embedded identity")
        require(sorted(arrays.files) == sorted([*schema, "identity"]), "Schema")
        values = {}
        for key, (shape, dtype) in schema.items():
            array = arrays[key]
            require(
                array.shape == shape
                and array.dtype == dtype
                and np.isfinite(array).all(),
                f"Invalid channel {key}",
            )
            if not key.endswith("_ids"):
                values[key] = array
    if i < 30:
        values.update({k: np.asarray(meta[k]) for k in extractor.MASKS})
    else:
        extractor.validate_metadata(meta, values)
    return values


def inspect_headers(raw: bytes, expected: dict, schema: dict) -> None:
    require(schema == extractor.schema(expected["index"]), "Wrong epoch schema")
    extractor.inspect_headers(raw, expected, schema)
