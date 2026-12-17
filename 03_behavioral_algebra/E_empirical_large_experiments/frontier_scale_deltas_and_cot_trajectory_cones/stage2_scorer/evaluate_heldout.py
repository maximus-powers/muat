"""Mounted preflight, one irreversible reservation and independent export."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import APP, MOUNT, ROOT, VOL, mounted
from score_frozen import HERE, KEY, encode, human, replay_bytes, require, task, verify

CLAIMS = "muat-refinement-unseal-claims"
LOCK = ROOT / "stage2.lock"
OUTPUT = ROOT / "heldout"
FILES = ("measurements.json", "summary.json", "receipt.json")


def registry() -> Any:
    return modal.Dict.from_name(CLAIMS, create_if_missing=False)


def check(bound: str) -> dict[str, int]:
    from capture import metadata

    VOL.reload()
    require(bound == verify(), "binding mismatch")
    counts = {
        "claims": int(KEY in registry()),
        "locks": int(LOCK.exists()),
        "outputs": int(OUTPUT.exists()),
    }
    require(not any(counts.values()), "unseal state exists")
    for i in range(14):
        metadata(i)
    dev = json.loads((HERE / "results/development.json").read_bytes())
    for rec in ("2", "4"):
        path = ROOT / "open" / f"edits_{rec}.pt"
        require(
            hashlib.sha256(path.read_bytes()).hexdigest()
            == dev["receivers"][rec]["edit_sha256"],
            "edit digest",
        )
    return counts


def claim_record(
    bound: str, authorization: str, owner: str, call: str
) -> dict[str, str]:
    task(owner)
    require(bool(call), "missing call id")
    return {
        "key": KEY,
        "binding": bound,
        "authorization_sha256": hashlib.sha256(authorization.encode()).hexdigest(),
        "input": owner,
        "call": call,
    }


def current_claim(bound: str, authorization: str) -> dict[str, str]:
    return claim_record(
        bound,
        authorization,
        str(modal.current_input_id()),
        modal.current_function_call_id() or "",
    )


def verify_lock(claims: Any, lock: Path, expected: dict[str, str]) -> None:
    require(lock.read_bytes() == encode(expected), "lock mismatch")
    require(claims[KEY] == expected, "claim mismatch")


def reserve(
    claims: Any, lock: Path, bound: str, authorization: str, vol: Any
) -> dict[str, str]:
    human(authorization)
    record = current_claim(bound, authorization)
    if lock.exists() or not claims.put(KEY, record, skip_if_exists=True):
        raise FileExistsError("already claimed")
    with lock.open("xb") as f:
        f.write(encode(record))
    vol.commit()
    vol.reload()
    verify_lock(claims, lock, record)
    require(record == current_claim(bound, authorization), "reservation owner changed")
    return record


def report(
    rows: dict[str, Any], bound: str, authorization: str, owner: str
) -> dict[str, bytes]:
    from contrasts import summarize

    data = encode(rows)
    summary = encode(summarize(json.loads(data), 32))
    receipt = encode(
        {
            "key": KEY,
            "binding": bound,
            "authorization": authorization,
            "input": owner,
            "measurements": hashlib.sha256(data).hexdigest(),
            "summary": hashlib.sha256(summary).hexdigest(),
        }
    )
    replay_bytes(receipt, data, summary, authorization, bound)
    return {"measurements.json": data, "summary.json": summary, "receipt.json": receipt}


def score(bound: str, authorization: str) -> None:
    import torch
    from analysis import evaluate, prose_slice
    from capture import observe
    from panel import forms

    human(authorization)
    check(bound)
    record = reserve(registry(), LOCK, bound, authorization, VOL)
    probes = forms(24, 32)
    passages = [
        "The station roof rattled softly in the wind. A young musician raised the lid of a case and began to tune the strings.",
        "We placed the brown parcel on the counter between two jars of honey. Nobody remembered who had sent it.",
        "A patch of silver light spread across the lake as the fog lifted. The first ferry was already halfway to the island.",
        "The potter marked the bottom of each bowl with a small star before setting it on the shelf to dry.",
    ]
    rows = {}
    for rec in (2, 4):
        data = observe(rec, probes + forms(24, 32, clean=True)[2::4], passages, False)
        data = {k: v.double() if v.is_floating_point() else v for k, v in data.items()}
        path = ROOT / "open" / f"edits_{rec}.pt"
        edits = torch.load(path, map_location="cpu", weights_only=True)
        clean = {
            key: data[key][len(probes) : len(data["logp"])]
            for key in ("logp", "hidden")
        }
        rows[str(rec)] = evaluate(
            data, probes, edits, prose_slice(data, 0, len(data["truth"])), 0, clean
        )
    blobs = report(rows, bound, authorization, record["input"])
    OUTPUT.mkdir()
    for name, payload in blobs.items():
        (OUTPUT / name).write_bytes(payload)
    VOL.commit()


def export_reader(bound: str, authorization: str) -> dict[str, bytes]:
    human(authorization)
    VOL.reload()
    require(verify() == bound, "binding changed")
    claims = registry()
    claim = claims[KEY]
    expected = claim_record(bound, authorization, claim["input"], claim["call"])
    verify_lock(claims, LOCK, expected)
    blobs = {p: (OUTPUT / p).read_bytes() for p in FILES}
    owner = replay_bytes(
        blobs["receipt.json"],
        blobs["measurements.json"],
        blobs["summary.json"],
        authorization,
        bound,
    )
    require(owner == expected["input"], "receipt owner mismatch")
    return blobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight", "score", "export"])
    parser.add_argument("--binding")
    parser.add_argument("--human-authorization")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    bound = verify()
    VOL.hydrate()
    image = mounted()
    if args.action == "preflight":
        preflight = APP.function(
            image=image, volumes=MOUNT, timeout=600, retries=0, serialized=True
        )(check)
        with APP.run():
            print(preflight.remote(bound))
    else:
        require(
            args.binding == bound and bool(args.human_authorization),
            "authorization and digest required",
        )
        human(args.human_authorization)
        if args.action == "score":
            grader = APP.function(
                image=image,
                volumes=MOUNT,
                timeout=2400,
                gpu="L4",
                memory=32768,
                retries=0,
                single_use_containers=True,
                serialized=True,
            )(score)
            with APP.run():
                grader.remote(bound, args.human_authorization)
        else:
            require(
                args.destination is not None and not args.destination.exists(),
                "new destination required",
            )
            reader = APP.function(
                image=image,
                volumes=MOUNT,
                retries=0,
                serialized=True,
                single_use_containers=True,
            )(export_reader)
            with APP.run():
                blobs = reader.remote(bound, args.human_authorization)
            args.destination.mkdir()
            for name in FILES:
                (args.destination / name).write_bytes(blobs[name])
