"""Run from the study directory with python -m stage2_scorer.evaluate_heldout."""

from __future__ import annotations

import argparse
import json

import modal

from analysis_plan import Record
from cloud import IMAGE, RO, VOL
from score_frozen import BINDING, RESULTS, authorization, check, replay, verify
from storage import digest

cpu = modal.App("muat-trust-region-preflight")
scoring = modal.App("muat-trust-region-scoring")


@cpu.function(
    image=IMAGE,
    volumes={"/vol": RO},
    serialized=True,
    single_use_containers=True,
    retries=0,
    cpu=4,
    memory=16384,
    timeout=2400,
)
def preflight(expected: str) -> Record:
    import torch

    from stage2_scorer.gates import mounted, sealed

    RO.reload()
    sealed()
    info = mounted(expected)
    check(torch.cuda.device_count() == 0, "CPU only")
    return info | sealed() | {"gpu": 0}


@scoring.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    single_use_containers=True,
    retries=0,
    gpu="L40S",
    memory=65536,
    timeout=10800,
)
def evaluate_heldout(expected: str, human: str) -> str:
    import panel
    from analysis_plan import ARMS
    from experiment import reset, restore
    from measure import evaluate
    from score_frozen import DEST, KEY, LOCK, exported
    from stage2_scorer.gates import claims, live, mounted, owns, sealed
    from storage import BASE, canonical, load

    authorization(human)
    VOL.reload()
    mounted(expected)
    sealed()
    record = live() | {"binding": expected, "key": KEY, "human": human}
    check(claims().put(KEY, record, skip_if_exists=True), "Reservation spent")
    LOCK.parent.mkdir(exist_ok=True)
    with LOCK.open("x") as stream:
        stream.write(canonical(record))
    VOL.commit()
    VOL.reload()
    check(owns(record), "Reservation not durable")
    panel._active = lambda: owns(record)
    try:
        model, tok = load(BASE)
        data = {}
        for name in ARMS:
            if name != ARMS[0]:
                restore(model, name)
            data[name] = evaluate(model, tok, "heldout")
            if name != ARMS[0]:
                reset(model)
        check(owns(record), "Lost reservation")
        DEST.mkdir(exist_ok=True)
        for filename, content in exported(data, record).items():
            with (DEST / filename).open("x") as out:
                out.write(content)
        VOL.commit()
        return digest(DEST / "heldout_receipt.json")
    finally:
        panel._active = None


@cpu.function(
    image=IMAGE,
    volumes={"/vol": RO},
    serialized=True,
    single_use_containers=True,
    retries=0,
    timeout=2400,
)
def export_reader(expected: str, human: str) -> dict[str, str]:
    from score_frozen import DEST, KEY, LOCK, read
    from stage2_scorer.gates import claims

    authorization(human)
    RO.reload()
    verify()
    record = replay(DEST)
    check(
        digest(BINDING) == expected
        and record["human"] == human
        and claims().get(KEY) == record == read(LOCK),
        "Claim mismatch",
    )
    return {p.name: p.read_text() for p in DEST.glob("heldout_*")}


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=["preflight", "score", "read-only"])
    parser.add_argument("--approved-binding", required=True)
    parser.add_argument("--human-authorization", default="")
    args = parser.parse_args()
    expected, human = args.approved_binding, args.human_authorization
    verify()
    check(
        expected == digest(BINDING) and not list(RESULTS.glob("heldout_*")),
        "Independent binding required in a clean checkout",
    )
    if args.action == "preflight":
        with cpu.run(environment_name="main"):
            call = preflight.spawn(expected)
            print(call.object_id, flush=True)
            print(json.dumps(call.get(), sort_keys=True))
        return
    authorization(human)
    receipt = None
    if args.action == "score":
        with scoring.run(environment_name="main"):
            receipt = evaluate_heldout.remote(expected, human)
    with cpu.run(environment_name="main"):
        files = export_reader.remote(expected, human)
    for filename, content in files.items():
        with (RESULTS / filename).open("x") as stream:
            stream.write(content)
    check(
        receipt is None or receipt == digest(RESULTS / "heldout_receipt.json"),
        "Receipt changed",
    )
    replay(RESULTS)


if __name__ == "__main__":
    main()
