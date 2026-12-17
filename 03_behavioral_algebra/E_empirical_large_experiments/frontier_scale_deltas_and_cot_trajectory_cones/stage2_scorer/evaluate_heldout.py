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
from score_frozen import KEY, encode, human, require, task, verify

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
    dev = json.loads(Path("/study/results/development.json").read_bytes())
    for rec in ("2", "4"):
        path = ROOT / "open" / f"edits_{rec}.pt"
        require(
            hashlib.sha256(path.read_bytes()).hexdigest()
            == dev["receivers"][rec]["edit_sha256"],
            "edit digest",
        )
    return counts


def reserve(claims: Any, lock: Path, record: dict[str, str], vol: Any) -> None:
    task(record["input"])
    human(record["authorization"])
    if lock.exists() or not claims.put(KEY, record, skip_if_exists=True):
        raise FileExistsError("already claimed")
    with lock.open("xb") as f:
        f.write(encode(record))
    vol.commit()


def score(bound: str, authorization: str) -> None:
    import torch
    from analysis import evaluate, prose_slice
    from capture import observe
    from contrasts import summarize
    from panel import forms

    human(authorization)
    check(bound)
    record = {
        "authorization": authorization,
        "binding": bound,
        "key": KEY,
        "input": str(modal.current_input_id()),
    }
    reserve(registry(), LOCK, record, VOL)
    # No held-out family or passage is constructed until the lock has committed.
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
    summary = summarize(rows, 32)
    OUTPUT.mkdir()
    for name, value in (("measurements", rows), ("summary", summary)):
        payload = encode(value)
        (OUTPUT / (name + ".json")).write_bytes(payload)
        record[name] = hashlib.sha256(payload).hexdigest()
    (OUTPUT / "receipt.json").write_bytes(encode(record))
    VOL.commit()


def export_reader(bound: str, authorization: str) -> dict[str, bytes]:
    human(authorization)
    VOL.reload()
    require(verify() == bound, "binding changed")
    claim = registry()[KEY]
    require(
        claim == json.loads(LOCK.read_bytes())
        and claim["binding"] == bound
        and claim["authorization"] == authorization,
        "claim mismatch",
    )
    return {p: (OUTPUT / p).read_bytes() for p in FILES}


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
