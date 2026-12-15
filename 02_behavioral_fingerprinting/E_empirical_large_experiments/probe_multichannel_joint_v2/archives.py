"""Authenticate raw bytes before interpreting any multichannel arrays."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from protocol import CAP, Study, checked, require, sha


def completion(data: Study) -> tuple[dict, str]:
    raw = (data.root / "complete_2b.json").read_bytes()
    proof = json.loads(raw)
    require(
        proof["schema_version"] == 1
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
    charged = set()
    total = 0
    for attempt in book["attempts"]:
        i, cost = attempt["index"], attempt["charged_bytes"]
        require(
            i in data.rows and cost == data.rows[i]["expected_bytes"] > 0,
            "Invalid transfer charge",
        )
        total += cost
        charged.add(i)
    require(
        charged == set(data.rows)
        and book["cap"] == CAP
        and total == book["total"] == proof["transfer_bytes"] <= CAP,
        "Invalid ledger",
    )


def identity(row: dict, sources: dict) -> dict:
    keys = ("index", "repo_id", "revision_sha", "weights_sha256", "entry_sha256")
    return {k: row[k] for k in keys} | {
        "sources": sources,
        "schema_version": 1,
        "dtype": "float32",
        "device": "mps:0",
    }


def authenticate(data: Study, proof: dict, i: int) -> tuple[bytes, dict]:
    name = f"{i:03d}.json"
    path: Path = data.root / name
    receipt = json.loads(checked(path, proof["receipts"][name]))
    expected = identity(data.rows[i], data.sources)
    require(receipt["identity"] == expected, "B1 tensor or source mismatch")
    archive = path.with_suffix(".npz")
    require(archive.stat().st_size <= 600_000, "Oversize archive")
    return checked(archive, receipt["npz_sha256"]), expected


def decode(data: Study, proof: dict, i: int) -> dict:
    raw, expected = authenticate(data, proof, i)
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        require(json.loads(str(arrays["identity"])) == expected, "Embedded identity")
        require(sorted(arrays.files) == sorted([*data.schema, "identity"]), "Schema")
        values = {}
        for key, (shape, dtype) in data.schema.items():
            array = arrays[key]
            require(
                array.shape == shape
                and array.dtype == dtype
                and np.isfinite(array).all(),
                f"Invalid channel {key}",
            )
            if not key.endswith("_ids"):
                values[key] = array
    return values


def inspect_headers(raw: bytes, expected: dict, schema: dict) -> None:
    """Read identity and NPY headers only. Numerical rows stay sealed."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = [f"{k}.npy" for k in [*schema, "identity"]]
        require(sorted(archive.namelist()) == sorted(names), "Unexpected NPZ fields")
        identity_file = archive.getinfo("identity.npy")
        require(identity_file.file_size <= 64 * 1024, "Oversize identity")
        value = np.load(io.BytesIO(archive.read(identity_file)), allow_pickle=False)
        require(json.loads(str(value)) == expected, "Wrong embedded identity")
        for key, (shape, dtype) in schema.items():
            info = archive.getinfo(key + ".npy")
            with archive.open(info) as stream:
                require(np.lib.format.read_magic(stream) == (1, 0), "NPY version")
                dims, _, kind = np.lib.format.read_array_header_1_0(stream)
                require(
                    dims == shape
                    and kind == dtype
                    and info.file_size == stream.tell() + kind.itemsize * np.prod(dims),
                    f"Invalid header for {key}",
                )
