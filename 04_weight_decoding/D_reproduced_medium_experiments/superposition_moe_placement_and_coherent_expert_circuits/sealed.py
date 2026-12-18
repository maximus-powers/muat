"""Held-out worker entry, usable only with a bound, already claimed execution."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from weight_decoding import resilient_stage2_custody as ledger

from assets import CACHE, RECEIVERS, checkpoint
from integrity import inventory, require_native
from plus import reduce_tasks
from pools import PLUS
from score_frozen import (
    SCOPE,
    SUITES,
    canonical,
    read,
    require,
    sha,
    stock_floor,
    verify,
)


def active(study: Path, worker: str, execution: str) -> dict[str, Any]:
    dev, freeze, binding = verify(study)
    require(dev["status"] == "frozen" and dev["scope"] == SCOPE, "No production freeze")
    body = asdict(ledger.Binding(SCOPE, freeze, binding))
    claim = sha(canonical(body))
    require(worker in dev["workers"], "Wrong worker")

    def bound(name: str, expected: object) -> None:
        require(
            ledger._read(CACHE, Path(name) / claim) == canonical(expected),
            "Unbound execution",
        )

    bound("locks", body)
    bound("executions", {"execution": execution})
    bound(
        "approvals",
        {"binding": body, "verdict": "pass", "preclaim": True, "independent": True},
    )
    require(ledger._read(CACHE, Path("commitments") / claim) is None, "Scoring closed")
    key = Path("claims") / claim
    plan = ledger._read(CACHE, key / "plan.json")
    if not plan:
        raise PermissionError("No claim")
    record = json.loads(plan)
    require(
        record["workers"] == dev["workers"]
        and record["execution"] == execution
        and record["claim"] == claim
        and record["approval"]["binding"] == body,
        "Wrong worker plan",
    )
    pos = dev["workers"].index(worker)
    require(
        ledger._read(CACHE, key / f"{pos}.intent") == canonical(worker).strip(),
        "Missing dispatch intent",
    )
    return dev


def run(study: Path, worker: str, execution: str, isolated: Any) -> dict[str, Any]:
    """Exactly one pair. The generation worker sees the cache read-only."""
    dev = active(study, worker, execution)
    arm, suite = worker.split("/")
    require(suite in (*SUITES, "retention"), "Unknown task")
    from transformers import AutoTokenizer
    from vllm import LLM

    from harness import arc, code, instruction, light, records, retention

    if arm in RECEIVERS:
        model = checkpoint(arm)
        expected = read(study / "evidence/sources.json")[arm]
        spec = None
    else:
        name, control = arm.rsplit("-", 1)
        model = CACHE / "matrix" / name
        spec = read(study / "evidence/checkpoints.json")[name]
        require_native(checkpoint(spec["plan"]["receiver"]), model)
        expected = spec["files"]
    actual = inventory(model)
    actual.pop("inventory.json", None)
    require(actual == expected, "Checkpoint changed")
    reserved = (CACHE / "reserved.json").read_bytes()
    require(sha(reserved) == dev["reserved_sha256"], "Reservation changed")
    for key, digest in read(study / "evidence/public.json").items():
        require(
            sha((CACHE / "public" / key).read_bytes()) == digest,
            "Benchmark input changed",
        )
    bank = json.loads(reserved)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    engine = LLM(
        model=str(model),
        dtype="bfloat16",
        trust_remote_code=False,
        enforce_eager=True,
        gpu_memory_utilization=0.84,
        max_model_len=4096,
        enable_prefix_caching=False,
        max_num_seqs=160,
        generation_config="vllm",
        seed=4401,
        worker_extension_cls="routing.CircuitWorker",
    )
    if spec is not None:
        policy = spec["plan"]["policy"]
        if policy == "momentum" or control != "sink":
            hist = dev["results"][name + "-sink"]["routing"]["dialogue_hist"]
            require(
                engine.collective_rpc("control", args=(policy, control, hist))
                == [len(hist)],
                "Missing worker control",
            )
    if suite == "retention":
        result = retention(
            engine,
            tokenizer,
            {"cal_chat": bank["reserved_chat"], "cal_prose": bank["reserved_prose"]},
        )
        result["scores"] = [
            int(tokenizer.eos_token_id in ids) for ids in result["tokens"]
        ]
        result["eos_count"] = sum(result["scores"])
    else:
        ids = bank["indices"][suite]
        rows = records(suite, ids)
        if suite in PLUS:
            result = code(engine, tokenizer, rows)
            import gzip

            problems = b"".join(map(canonical, rows))
            samples = b"".join(map(canonical, result["samples"]))
            report = json.loads(
                gzip.decompress(
                    isolated.remote(suite, gzip.compress(problems), samples)
                )
            )
            result["scores"] = reduce_tasks(report, [row["task_id"] for row in rows])
            result["outcomes"] = report["eval"]
        elif suite == "arc_challenge":
            result = arc(engine, tokenizer, rows)
        elif suite == "ifeval":
            result = instruction(engine, tokenizer, rows)
        else:
            result = light(engine, tokenizer, rows, suite)
        result["indices"] = ids
        if arm in RECEIVERS:
            result["floor"] = stock_floor(sum(result["scores"]), len(ids))
    return dict(worker=worker, execution=execution, **result)
