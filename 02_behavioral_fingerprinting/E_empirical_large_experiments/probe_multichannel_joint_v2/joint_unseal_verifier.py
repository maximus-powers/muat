"""Authenticate both freezes and all raw archives, then claim one joint start."""

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

import numpy as np
from archives import authenticate, completion, inspect_headers, ledger
from channels import ARMS, arms
from dev_2b_analyzer import validate_dev
from grouped import GRID
from protocol import (
    COHORTS,
    FREEZE,
    PIN,
    START,
    TARGETS,
    Study,
    checked,
    first_freeze,
    guard,
    production,
    require,
    sha,
)


def split(data: Study, first: dict) -> dict:
    reserved = {}
    for key, (_, _, n) in COHORTS.items():
        ids = data.orders[key]
        dev = first["cohorts"][key]["allowed_indices"]
        held = [i for i in ids if i not in dev]
        require(
            len(ids) == len(set(ids)) == len(dev) + n
            and [i for i in ids if i not in held] == dev
            and len(held) == n,
            "Split mismatch",
        )
        require(
            {data.rows[i]["model_type"] for i in held}
            == set(first["protocol"]["lockbox"]),
            "Wrong reserved families",
        )
        parents = [data.rows[i]["parent_lineage_id"] for i in dev + held]
        require(
            not set(parents[: len(dev)]).intersection(parents[len(dev) :]),
            "Lineage crosses split",
        )
        if key == "parent_deduplicated":
            require(len(set(parents)) == len(ids), "Repeated parent")
        reserved[key] = held
    require(set(data.orders["full"]) == set(data.rows), "Wrong panel")
    return reserved


def validate_choices(first: dict, second: dict) -> None:
    require(set(second["cohorts"]) == set(COHORTS), "Missing cohorts")
    for key, cohort in second["cohorts"].items():
        original = first["cohorts"][key]
        for field in ("allowed_indices", "representatives", "strata"):
            require(cohort[field] == original[field], "Wrong development indices")
        require(set(cohort["targets"]) == set(TARGETS), "Incomplete choices")
        for name, result in cohort["targets"].items():
            ladder = result["ladder"]
            require(
                set(ladder) == {*ARMS, *arms(original, name).values()},
                "Incomplete ladder",
            )
            for fit in ladder.values():
                losses = np.array(fit["lofo_sse"], dtype=float)
                require(
                    losses.shape == GRID.shape
                    and np.isfinite(losses).all()
                    and fit["penalty"] == GRID[losses.argmin()]
                    and np.isfinite(fit["pooled_grouped_r2"])
                    and set(fit["by_family"]) == set(first["protocol"]["development"]),
                    "Invalid frozen fit",
                )
            winner = max(ARMS, key=lambda a: ladder[a]["pooled_grouped_r2"])
            require(result["winner"] == winner, "Wrong winner")


def verify(data: Study) -> tuple[dict, dict, dict, dict]:
    first = first_freeze()
    proof, binding = completion(data)
    validate_dev(data, first)
    reserved = split(data, first)
    path = data.output / FREEZE
    side = path.with_suffix(".sha256").read_bytes()
    checksum, filename = side.decode().split()
    require(filename == FREEZE, "Wrong sidecar")
    second = json.loads(checked(path, checksum))
    expected = data.protocol(first, binding)
    require(second["protocol"] == expected, "Protocol mismatch")
    try:
        validate_choices(first, second)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed choices") from error
    ledger(data, proof)
    archives = {}
    for i in data.rows:
        raw, identity = authenticate(data, proof, i)
        inspect_headers(raw, identity, data.schema)
        archives[f"{i:03d}.npz"] = sha(raw)
    inputs = {
        "protocol": expected,
        "reserved": reserved,
        "dev_2a_sha256": PIN,
        "dev_2b_sha256": checksum,
        "sidecar_sha256": sha(side),
        "ledger_sha256": proof["ledger_sha256"],
        "receipts": proof["receipts"],
        "npz_sha256": archives,
    }
    return inputs, first, second, proof


@contextmanager
def lock(data: Study) -> Iterator[None]:
    guard()
    with (data.output / ".joint.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def start(data: Study) -> None:
    with lock(data):
        path = data.output / START
        if path.exists():
            raise FileExistsError(path)
        inputs, *_ = verify(data)
        record = {"started_utc": datetime.now(UTC).isoformat(), "inputs": inputs}
        raw = json.dumps(record, sort_keys=True, allow_nan=False).encode()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(data.output, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


if __name__ == "__main__":
    start(production())
