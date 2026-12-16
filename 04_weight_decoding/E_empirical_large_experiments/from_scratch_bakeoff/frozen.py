"""Freeze compact students in memory and persist a verifiable receipt per fit."""

from __future__ import annotations

import json
import time
from pathlib import Path

from decoder_fit import tensor_hash
from subjects import read
from weight_decoding.from_scratch_heads import ARMS

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    admit,
    atomic_json,
    digest,
    file_hash,
)

CONTROLS = ("Origin-ZeroBase", "Constant-MeanProbe", "Shuffled-Probe")
SEALED = "frozen_emitted_students_manifest.json"
EXPECTED = (
    {f"arm{i}-rate{j}" for i in range(1, 8) for j in (1, 2)}
    | set(CONTROLS)
    | {f"cell{i:02d}" for i in range(29)}
)


def code_hash():
    return digest(
        {
            p.name: file_hash(p)
            for p in map(
                Path(__file__).with_name,
                (
                    "subjects.py",
                    "decoder_fit.py",
                    "decoders.py",
                    "frozen.py",
                    "evaluate.py",
                ),
            )
        }
    )


def reserve(mib):
    """Preserve the only in-memory copy while waiting for a reservation."""
    waiting = False
    while True:
        try:
            return admit(mib * MIB)
        except OSError as exc:
            if not str(exc).startswith("Storage reservation refused"):
                raise
            if not waiting:
                print("waiting for disk", mib, "MiB", exc)
                waiting = True
            time.sleep(15)


def bounded(path, value, limit):
    if path.exists():
        raise FileExistsError(path)
    if (
        len(json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()) + 1
        > limit
    ):
        raise ValueError("Oversize receipt")
    return atomic_json(path, value)


class Frozen:
    def __init__(self, state, base):
        self.state = state
        self.folder = state / "decoders"
        self.folder.mkdir(exist_ok=False)
        self.base = base
        self.students = {}
        self.records = {}
        self.nbytes = 0

    def put(self, key, spec, stats, weights):
        if key not in EXPECTED or key in self.records:
            raise ValueError("Unexpected or repeated condition")
        if not weights or any(
            t.device.type != "cpu" or t.requires_grad or not t.is_contiguous()
            for t in weights.values()
        ):
            raise ValueError("Expected detached CPU tensors")
        size = sum(t.numel() * t.element_size() for t in weights.values())
        if size > 16 * MIB or self.nbytes + size > 768 * MIB:
            raise ValueError("Student state exceeds frozen storage allowance")
        reserve(4)
        checksum = tensor_hash(weights)
        data = dict(
            **self.base,
            protocol_v2_sha256=PROTOCOL,
            condition=key,
            spec=spec,
            stats=stats,
            phi_sha256=stats["phi_sha256"],
            emitted_students_sha256=checksum,
            student_bytes=size,
        )
        receipt = bounded(self.folder / f"{key}.json", data, 128 * 1024)
        self.students[key] = weights
        self.nbytes += size
        self.records[key] = {
            "receipt_sha256": receipt,
            "emitted_students_sha256": checksum,
            "phi_sha256": stats["phi_sha256"],
        }
        print("committed", key, receipt, "student_bytes", self.nbytes)
        return data

    def seal(self, selected, winner, lr):
        if (
            set(self.students) != EXPECTED
            or set(selected) != set(ARMS)
            or winner not in selected.values()
            or (self.state / "test.parquet").exists()
        ):
            raise RuntimeError("Incomplete or contaminated freeze")
        reserve(8)
        value = dict(
            **self.base,
            protocol_v2_sha256=PROTOCOL,
            official_test_opened=False,
            selected=selected,
            control_source=winner,
            scaling_lr=lr,
            receipts=self.records,
        )
        sha = bounded(self.state / SEALED, value, MIB)
        print("sealed", sha)
        return sha

    def verify(self, sha):
        path = self.state / SEALED
        if file_hash(path) != sha:
            raise RuntimeError("Seal digest mismatch")
        value = read(path)
        if (
            value["protocol_v2_sha256"] != PROTOCOL
            or value["official_test_opened"]
            or any(value[k] != v for k, v in self.base.items())
            or set(value["receipts"]) != EXPECTED
            or set(self.students) != EXPECTED
        ):
            raise RuntimeError("Invalid manifest")
        for key, entry in value["receipts"].items():
            path = self.folder / f"{key}.json"
            data = read(path)
            if (
                file_hash(path) != entry["receipt_sha256"]
                or data["phi_sha256"] != entry["phi_sha256"]
                or data["emitted_students_sha256"] != entry["emitted_students_sha256"]
                or tensor_hash(self.students[key]) != entry["emitted_students_sha256"]
            ):
                raise RuntimeError(f"Changed condition {key}")
        return value
