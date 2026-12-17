"""One attempt, with both durable barriers before the first reserved query."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import modal
from runtime import APP, ROOT, VOL, mounted
from score_frozen import authorize, replay, verify

IMAGE = mounted()
Record = dict[str, Any]


def input_id(value: str | None) -> str:
    if not value or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", value):
        raise ValueError("missing Modal input ID")
    return value


def inspect_state(state: Path, claims: Any, key: str) -> Record:
    names = [p.name for p in state.iterdir()] if state.exists() else []
    return {
        "claims": int(key in claims),
        "locks": sum(n == "lock.json" for n in names),
        "outputs": sum(n != "lock.json" for n in names),
    }


def require_empty(counts: Record) -> None:
    if any(counts.values()):
        raise RuntimeError("reservation spent")


def reserve(
    state: Path, claims: Any, volume: Any, key: str, auth: str, call: str, bound: str
) -> Record:
    authorize(auth)
    record = {"authorization": auth, "input": input_id(call), "binding": bound}
    volume.reload()
    require_empty(inspect_state(state, claims, key))
    if not claims.put(key, record, skip_if_exists=True):
        raise RuntimeError("claim collision")
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock.json").open("x") as file:
        json.dump(record, file, sort_keys=True)
    volume.commit()
    volume.reload()
    if claims[key] != record or json.loads((state / "lock.json").read_text()) != record:
        raise RuntimeError("durability")
    return record


@APP.function(
    image=IMAGE, volumes={"/vol": VOL}, retries=0, serialized=True, include_source=False
)
def preflight(bound: str) -> Record:
    from runtime import CLAIMS, KEY, STATE, VOL
    from score_frozen import verify, readiness_digest

    from stage2_scorer.evaluate_heldout import inspect_state, require_empty

    VOL.reload()
    counts = inspect_state(STATE, CLAIMS, KEY)
    require_empty(counts)
    if bound and verify() != bound:
        raise ValueError("wrong deployment")
    return counts | {
        "key": KEY,
        "state": str(STATE),
        "modal": modal.__version__,
        "input": modal.current_input_id(),
        "readiness_sha256": readiness_digest(),
        **({"binding": bound} if bound else {}),
    }


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L4",
    memory=16384,
    timeout=3600,
    retries=0,
    max_containers=1,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def evaluate(auth: str, bound: str) -> Record:
    from runtime import CLAIMS, KEY, STATE, VOL
    from score_frozen import RESULTS, verify

    from stage2_scorer.evaluate_heldout import input_id, reserve

    if verify() != bound:
        raise ValueError("wrong deployment")
    receipt = reserve(
        STATE, CLAIMS, VOL, KEY, auth, input_id(modal.current_input_id()), bound
    )
    from analyze import analyze
    from measure import collect

    headers = json.loads((RESULTS / "headers.json").read_text())["rows"]
    measurements = collect(headers, 721864)
    results = analyze(headers, measurements, sealed=True)
    with (STATE / "output.json").open("x") as out:
        json.dump(
            {
                "binding": bound,
                "receipt": receipt,
                "measurements": measurements,
                **results,
            },
            out,
            allow_nan=False,
        )
    VOL.commit()
    return receipt


@APP.function(
    image=IMAGE, volumes={"/vol": VOL}, retries=0, serialized=True, include_source=False
)
def export_reader(bound: str) -> Record:
    from runtime import CLAIMS, KEY, STATE, VOL
    from score_frozen import replay, verify

    VOL.reload()
    if verify() != bound:
        raise ValueError("wrong deployment")
    record: Record = json.loads((STATE / "output.json").read_text())
    if record["receipt"] != CLAIMS[KEY] or record["receipt"] != json.loads(
        (STATE / "lock.json").read_text()
    ):
        raise ValueError("unbound output")
    replay(record, bound)
    return record


def launch(auth: str, bound: str) -> None:
    authorize(auth)
    if verify() != bound:
        raise ValueError("binding mismatch")
    with APP.run():
        preflight.remote(bound)
        receipt = evaluate.remote(auth, bound)
        result = export_reader.remote(bound)
        if result["receipt"] != receipt:
            raise ValueError("wrong run")
        replay(result, bound)
        with (ROOT / "results/heldout.json").open("x") as f:
            json.dump(result, f)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] not in (["preflight"], ["preflight", "--record"]):
        raise SystemExit("preflight only")
    record_mode = "--record" in sys.argv
    with APP.run():
        check = preflight.remote("" if record_mode else verify())
    print(check)
    if record_mode:
        (ROOT / "results/durability.json").write_text(
            json.dumps(check, sort_keys=True, indent=2) + "\n"
        )
