"""Read-only verification. Only the paired scorer claims a start."""

import fcntl
import io
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from archives import authenticate, completion, eligibility, inspect_headers, ledger
from channels import ARMS, CONTROL, OPEN, PRIMARY, SENSITIVITY, arms, supports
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
    extractor,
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


def validate_choices(data: Study, first: dict, second: dict, meta: dict) -> None:
    require(set(second["cohorts"]) == set(COHORTS), "Missing cohorts")
    for key, cohort in second["cohorts"].items():
        original = first["cohorts"][key]
        for field in ("allowed_indices", "representatives", "strata"):
            require(cohort[field] == original[field], "Wrong development indices")
        scopes = supports(data.rows, meta, original["allowed_indices"])
        require(scopes == cohort["open_support"], "Wrong eligibility support")
        require((SENSITIVITY in scopes) == (SENSITIVITY in cohort), "Wrong sensitivity")
        for mode, scope in scopes.items():
            targets = cohort["targets" if mode == PRIMARY else mode]
            require(
                set(targets) == set(TARGETS if mode == PRIMARY else OPEN),
                "Incomplete choices",
            )
            for name, result in targets.items():
                families = (
                    scope["families"]
                    if name in OPEN
                    else first["protocol"]["development"]
                )
                if len(families) < 3:
                    require(
                        result
                        == {
                            "status": "unavailable",
                            "reason": "insufficient_nested_families",
                        },
                        "Undefined fit",
                    )
                    continue
                expected = {*ARMS, CONTROL, *arms(original, name).values()}
                for field in ("ladder", "representative_ladder"):
                    ladder = result[field]
                    require(set(ladder) == expected, "Incomplete ladder")
                    for fit in ladder.values():
                        losses = np.array(fit["lofo_sse"], dtype=float)
                        require(
                            losses.shape == GRID.shape
                            and np.isfinite(losses).all()
                            and fit["penalty"] == GRID[losses.argmin()]
                            and np.isfinite(fit["pooled_grouped_r2"])
                            and set(fit["by_family"]) == set(families),
                            "Invalid frozen fit",
                        )
                tests = result["permutations"]
                require(set(tests["by_arm"]) == expected, "Missing permutation tests")
                for test in [
                    *tests["by_arm"].values(),
                    tests["nested"],
                    tests["max_over_2b"],
                ]:
                    require(
                        0 <= test["exceed"] <= second["protocol"]["draws"]
                        and test["p"]
                        == (1 + test["exceed"]) / (1 + second["protocol"]["draws"]),
                        "Wrong permutation test",
                    )
                winner = max(
                    ARMS, key=lambda a: result["ladder"][a]["pooled_grouped_r2"]
                )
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
    ledger(data, proof)
    meta = {i: eligibility(data, proof, i) for i in data.rows}
    try:
        validate_choices(data, first, second, meta)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed choices") from error
    archives = {}
    for i in data.rows:
        raw, identity = authenticate(data, proof, i)
        inspect_headers(raw, identity, extractor.schema(i))
        if i >= 30:
            with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                extractor.validate_metadata(meta[i], arrays)
        archives[f"{i:03d}.npz"] = sha(raw)
    inputs = {
        "protocol": expected,
        "reserved": reserved,
        "dev_2a_sha256": PIN,
        "dev_2b_sha256": checksum,
        "sidecar_sha256": sha(side),
        "ledger_sha256": proof["ledger_sha256"],
        "receipts": proof["receipts"],
        "legacy_eligibility": proof["legacy_eligibility"],
        "amendment_sha256": data.amendment_sha256,
        "npz_sha256": archives,
    }
    return inputs, first, second, proof


@contextmanager
def lock(data: Study) -> Iterator[None]:
    guard()
    with (data.output / ".joint.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def start(data: Study) -> tuple:
    with lock(data):
        path = data.output / START
        if path.exists():
            raise FileExistsError(path)
        verified = verify(data)
        inputs = verified[0]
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
        return verified


if __name__ == "__main__":
    verify(production(verify_only=True))
