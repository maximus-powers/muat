"""One attempt, with both durable barriers before the first reserved query."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import modal
from runtime import APP, ROOT, VOL, mounted
from score_frozen import authorize, commitment, replay, verify
from weight_decoding.detached_modal_runner import run_detached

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
    state: Path,
    claims: Any,
    volume: Any,
    key: str,
    auth: str,
    call: str,
    bound: str,
    call_id: str,
) -> Record:
    authorize(auth)
    if not re.fullmatch("fc-[A-Za-z0-9]+", call_id):
        raise ValueError("call ID")
    record = {
        "call_id": call_id,
        "authorization": auth,
        "input": input_id(call),
        "binding": bound,
    }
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
    image=IMAGE,
    volumes={"/vol": VOL.read_only()},
    retries=0,
    max_containers=1,
    single_use_containers=True,
    serialized=True,
    include_source=False,
)
def preflight(bound: str) -> Record:
    from runtime import CLAIMS, KEY, STATE, VOL
    from score_frozen import readiness_digest, verify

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

    if verify() != bound:
        raise ValueError("wrong deployment")
    receipt = reserve(
        STATE,
        CLAIMS,
        VOL,
        KEY,
        auth,
        input_id(modal.current_input_id()),
        bound,
        modal.current_function_call_id() or "",
    )
    if verify() != bound:
        raise RuntimeError("artifact drift after reload")
    from concurrent.futures import ThreadPoolExecutor

    from analyze import analyze
    from behavioral_algebra.wild_hub_ingestor import WildHubStreamingIngestor, scan
    from collection import collect
    from range_check import resolve

    headers = json.loads((RESULTS / "headers.json").read_text())["rows"]
    pins = json.loads((RESULTS.parent / "roster.json").read_bytes())
    with ThreadPoolExecutor(8) as pool:
        headers.extend(
            pool.map(resolve, pool.map(scan, [r for r in pins if r["stage"] == 2]))
        )
    WildHubStreamingIngestor.deduplicate(headers)
    measurements = collect(headers, 928741)
    from eligibility import eligibility

    matrix = eligibility(measurements["rows"])
    results = analyze(headers, measurements, sealed=True)
    with (STATE / "output.json").open("x") as out:
        json.dump(
            {
                "binding": bound,
                "receipt": receipt,
                "headers": headers,
                "eligibility": matrix,
                "measurements": measurements,
                **results,
            },
            out,
            allow_nan=False,
        )
    VOL.commit()
    return {
        "receipt": receipt,
        "commitment": commitment(json.loads((STATE / "output.json").read_bytes())),
    }


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOL.read_only()},
    retries=0,
    max_containers=1,
    single_use_containers=True,
    serialized=True,
    include_source=False,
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
    handles = ROOT.parents[2] / ".local_agent_state" / ROOT.name / bound
    run_detached(APP, preflight, handles / "preflight.json", bound)
    result: Record = run_detached(APP, evaluate, handles / "score.json", auth, bound)
    print("claim_commitment_sha256", result["commitment"], flush=True)
    with (ROOT / "heldout_commitment.sha256").open("x") as anchor:
        print(result["commitment"], file=anchor)
    data: Record = run_detached(APP, export_reader, handles / "export.json", bound)
    if data["receipt"] != result["receipt"] or commitment(data) != result["commitment"]:
        raise ValueError("wrong run")
    replay(data, bound)
    with (ROOT / "results/heldout.json").open("x") as f:
        json.dump(data, f)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["preflight"]:
        raise SystemExit("preflight only")
    print(
        run_detached(
            APP,
            preflight,
            ROOT.parents[2] / ".local_agent_state" / ROOT.name / "preflight.json",
            verify(),
        )
    )
