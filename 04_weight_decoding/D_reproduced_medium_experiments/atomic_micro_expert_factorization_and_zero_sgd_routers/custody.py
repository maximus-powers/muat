"""A single coordinator owns mounted writes. Worker calls have immutable inputs."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal
from weight_decoding import resilient_stage2_custody as custody

from score_frozen import (
    RESERVED,
    SCOPE,
    Record,
    canonical,
    digest,
    jobs,
    read,
    require,
    separate_transcripts,
    sha,
    verify,
)

TOKEN = "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + SCOPE
TEST_TOKEN = "human:80159d58-0efb-4aad-b050-3698f8efc705:" + SCOPE + "_synthetic"
CACHE = Path("/cache")
SPOOL = Path("/spool")


def bind(root: Path, fixture: bool) -> custody.Binding:
    return custody.Binding(
        SCOPE + ("_synthetic" if fixture else ""),
        digest(root / "dev_freeze_manifest.json"),
        digest(root / "scorer_binding.json"),
    )


def audit_record(root: Path, b: custody.Binding, fixture: bool) -> Record:
    return dict(
        binding=asdict(b),
        verdict="approved" if fixture else "# SCIENTIFIC SCORING PASS",
        independent=True,
        synthetic=fixture,
        referee="fixture" if fixture else "independent",
    )


def authorization(
    root: Path, token: str, fixture: bool
) -> tuple[custody.Binding, custody.Authorization]:
    b = bind(root, fixture)
    if fixture:
        require(
            not (CACHE / "stage1").exists() and (CACHE / "fixture").is_file(),
            "Synthetic execution requires empty test storage",
        )
    else:
        require((CACHE / "stage1").is_dir(), "Missing study volume")
    audit = read(SPOOL / "preclaim" / (b.claim_key + ".json"))
    require(
        audit == audit_record(root, b, fixture),
        "Missing or inconsistent independent pre-claim audit",
    )
    approval = custody.Authorization(
        b.claim_key, sha((TEST_TOKEN if fixture else TOKEN).encode()), b
    )
    approval.validate(token, b.claim_key, b)
    return b, approval


def publish(path: Path, payload: bytes, vol: Any) -> None:
    try:
        custody.publish_exclusive(CACHE, path, payload)
    except FileExistsError:
        require((CACHE / path).read_bytes() == payload, "Commitment collision")
    vol.commit()


def coordinate(
    root: Path, volume: Any, worker: Any, token: str, *, fixture: bool = False
) -> str:
    volume.reload()
    m = verify(root, fixture=fixture)
    binding, approval = authorization(root, token, fixture)
    ordered = tuple(jobs(m))
    claim = sha(canonical(asdict(binding)))
    run = sha(canonical([claim, ordered]))
    if not fixture:
        from controls import ROOT, inventory, locate

        for filename, expected in m["data_sha256"].items():
            require(
                digest(ROOT / "data" / filename) == expected,
                "Changed benchmark or probe bank",
            )
        for arm in m["finalists"]:
            path = locate(0) if arm == "stock" else ROOT / "models" / arm
            require(
                inventory(path) == m["checkpoints"][arm]["files"],
                "Mounted checkpoint drift",
            )

    def spawn(job: str) -> Any:
        return worker.spawn(job, claim)

    def attach(call_id: str) -> Any:
        call = modal.FunctionCall.from_id(call_id)
        call.hydrate()
        return call

    # The ledger keys spent approvals by UUID, independent of the scope.
    # Keep the entire namespace separate, including worker plans and intents.
    ledger_root = CACHE / "v2"
    require(not ledger_root.is_symlink(), "Invalid custody directory")
    ledger_root.mkdir(exist_ok=True)
    ledger = custody.CoordinatorLedger(ledger_root, volume)
    outcomes = ledger.coordinate(
        claim_sha256=claim,
        execution_id=run,
        scope=binding.claim_key,
        binding=binding,
        token=token,
        approval=approval,
        workers=ordered,
        spawn=spawn,
        from_id=attach,
    )
    items = dict(zip(ordered, outcomes, strict=True))
    transcripts = {}
    for job, item in items.items():
        suite = job.split("/")[1]
        transcripts[job] = separate_transcripts(item, suite, RESERVED.get(suite, 64))
    raw = canonical(transcripts)
    publish(Path("v2/artifacts") / claim / "transcripts.json", raw, volume)
    record = canonical(
        dict(
            manifest=binding.freeze_manifest_sha256,
            binding=binding.scorer_binding_sha256,
            synthetic=fixture,
            outcomes=items,
            transcripts_sha256=sha(raw),
        )
    )
    dest = Path("v2/exports") / (claim + ".json")
    publish(dest, record, volume)
    checksum = sha(record)
    replay = [sys.executable, "-S", str(root / "score_frozen.py")]
    if fixture:
        replay.append("--synthetic")
    subprocess.run([*replay, str(CACHE / dest), checksum], check=True)
    publish(Path("v2/commitments") / claim, checksum.encode(), volume)
    return checksum


def synthetic_worker(root: Path, job: str, claim: str) -> Record:
    require(claim == sha(canonical(asdict(bind(root, True)))), "Fixture claim mismatch")
    suite = job.split("/")[1]
    arc = suite == "arc"
    prediction: Any = None
    if suite in ("math", "gsm8k"):
        prediction = ["1"]
    elif suite in ("humaneval", "mbpp"):
        prediction = "pass"
    elif arc:
        prediction = 0
    n = RESERVED.get(suite, 64)
    details: Record = dict(
        transcripts=[] if arc else ["1"] * n,
        diagnostics=[
            dict(
                completion_sha256=None if arc else sha(b"1"),
                generated_tokens=0 if arc else 1,
                finish_reason="likelihood" if arc else "stop",
                extracted_prediction=prediction,
            )
            for _ in range(n)
        ],
    )
    if suite in ("math", "gsm8k"):
        details["max_new_tokens"] = 1536
    if suite == "guard":
        return dict(count=64, eos_rate=0.75, repetition_rate=0.01, ppl=11.0, **details)
    indices = read(root / "panels.json")["panels"]["held"][suite]
    scores = [i % 2 for i in indices]
    result: Record = dict(indices=indices, scores=scores, **details)
    if suite in ("humaneval", "mbpp"):
        result.update(
            base=["pass"] * len(scores), plus=["pass" if x else "fail" for x in scores]
        )
    return result


def evaluation_worker(root: Path, job: str, claim: str, judge: Any) -> Record:
    from controls import ROOT, inventory, locate
    from harness import DATA, engine, measure
    from loader import load_tokenizer

    m = verify(root)
    require(
        claim == sha(canonical(asdict(bind(root, False)))) and job in jobs(m),
        "Unknown worker or binding",
    )
    require(
        (CACHE / "v2/claims" / claim / "plan.json").is_file(), "Unclaimed execution"
    )
    for filename, expected in m["data_sha256"].items():
        require(digest(DATA / filename) == expected, "Changed scoring bank")
    arm, suite = job.split("/")
    path = locate(0) if arm == "stock" else ROOT / "models" / arm
    require(
        inventory(path) == m["checkpoints"][arm]["files"],
        "Checkpoint changed after claim",
    )
    indices = read(root / "panels.json")["panels"]["held"].get(suite, [])
    outcome = measure(engine(path), load_tokenizer(path), suite, indices, held=True)
    if suite in ("humaneval", "mbpp"):
        data = json.loads((DATA / (suite + ".json")).read_text())
        batch = dict(indices=indices, samples=outcome["samples"])
        result: Record = judge.remote(suite, [data[i] for i in indices], batch)
        result.update(
            diagnostics=outcome["diagnostics"], transcripts=outcome["transcripts"]
        )
        return result
    return outcome
