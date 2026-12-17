"""Materialize pinned subsets after consumption and reconstruct upstream receipts."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from pilot.custody import sha
from pilot.replay import read

from admission import OPEN_FLOORS, REUSE
from collect import CODE, LIGHT, code_items, light_items, lm_items
from evidence import Record, digest

GROUPS = {
    "lm_eval": set(OPEN_FLOORS) - LIGHT - CODE,
    "lighteval": LIGHT,
    "code": CODE - {"livecodebench"},
    "livecodebench": {"livecodebench"},
}

Plan = dict[str, dict[str, list[int]]]


def plan(data: Record, arm: str) -> Plan:
    return {
        task: {
            name: sorted(parts["reserved"])
            for name, parts in data["split"][task].items()
            if parts["reserved"]
        }
        for task, ok in data["eligibility"][arm].items()
        if ok and any(row["reserved"] for row in data["split"][task].values())
    }


def group_plan(data: Record, arm: str, group: str) -> Plan:
    if arm in REUSE:
        raise ValueError("Shared checkpoint cannot be rescored")
    return {k: v for k, v in plan(data, arm).items() if k in GROUPS[group]}


def light_map(prompts: list[str], indices: list[int], expected: str) -> dict[str, int]:
    if hashlib.sha256(json.dumps(prompts).encode()).hexdigest() != expected:
        raise ValueError("LightEval source drift")
    result = {hashlib.sha256(prompts[i].encode()).hexdigest(): i for i in indices}
    if sorted(result.values()) != sorted(indices):
        raise ValueError("Ambiguous LightEval identity")
    return result


def shuffled(indices: list[int]) -> list[int]:
    ids = sorted(indices)
    random.Random(42).shuffle(ids)
    return ids


def prepare(study: Path, split: Record) -> Record:
    from pilot.panel import SOURCES, questions

    from bigcode_open import hard_subset
    from evalplus_open import release_subset
    from live_open import live_subset

    report = read(study / "results/prompt_screen.json")
    sources = read(SOURCES)
    inputs: Record = {}
    for task in LIGHT | CODE:
        indices = sorted(split[task][task]["reserved"])
        if not indices:
            continue
        if task in LIGHT:
            texts = list(questions(task, sources[task]))
            inputs[task] = light_map(texts, indices, report[task]["input_sha256"])
        elif task == "bigcodebench":
            inputs[task] = hard_subset(indices)
            checked = read(study / "results/hard_references.json")["selected"]
            if hashlib.sha256(inputs[task]).hexdigest() != checked["input_sha256"]:
                raise ValueError("Offline reference subset changed")
        elif task == "livecodebench":
            inputs[task] = live_subset(indices)
        else:
            inputs[task] = release_subset(task, indices)
    return inputs


def code_map(task: str, subset: bytes, ids: list[int]) -> dict[str, str]:
    live = task == "livecodebench"
    rows = (
        json.loads(subset)
        if live
        else [json.loads(line) for line in subset.splitlines()]
    )
    result = {
        row["question_id" if live else "task_id"]: f"{task}/{i}"
        for i, row in zip(ids, rows, strict=True)
    }
    if len(result) != len(ids):
        raise ValueError("Ambiguous code task")
    return result


def reconstruct_task(
    folder: Path, data: Record, arm: str, task: str, inputs: Record, call: str
) -> Record:
    receipt = read(folder / "receipt.json")
    files = data["checkpoints"][arm]
    if (
        receipt["call_id"] != call
        or receipt["arm"] != arm
        or receipt["task"] != task
        or receipt["checkpoint_sha256"] != digest(files)
        or sha(folder / "upstream.log") != receipt["raw_output_sha256"]
    ):
        raise ValueError("Unbound upstream run")
    row = {
        k: receipt[k]
        for k in (
            "call_id",
            "started_utc",
            "finished_utc",
            "version",
            "raw_output_sha256",
            "checkpoint_sha256",
        )
    }
    row["receipt_sha256"] = sha(folder / "receipt.json")
    if task in CODE:
        ids = plan(data, arm)[task][task]
        subset = inputs[task]
        if receipt["input_subset_sha256"] != hashlib.sha256(subset).hexdigest():
            raise ValueError("Code input drift")
        mapping = code_map(task, subset, ids)
        values = code_items(folder, receipt, ids, mapping)
        row["input_subset_sha256"] = receipt["input_subset_sha256"]
        if "native_vocab_sha256" in receipt:
            row["native_vocab_sha256"] = receipt["native_vocab_sha256"]
    elif task in LIGHT:
        ids = shuffled(plan(data, arm)[task][task])
        if receipt["indices"] != ids:
            raise ValueError("LightEval shuffle drift")
        values = light_items(folder, receipt, ids, inputs[task])
        row["input_subset_sha256"] = digest(inputs[task])
    else:
        values, exact = lm_items(folder, receipt, data["split"][task], "reserved")
        # Upstream document hashes must agree across arms at each reserved position.
        identities = {}
        for sub in plan(data, arm)[task]:
            (log,) = folder.glob("samples_" + sub + "_*.jsonl")
            for line in log.read_bytes().splitlines():
                sample = json.loads(line)
                identities[f"{sub}/{sample['doc_id']}"] = sample["doc_hash"]
        if identities.keys() != values.keys():
            raise ValueError("Lost LM document identity")
        row["input_subset_sha256"] = digest(identities)
        if task == "minerva_math":
            row.update(metric="math_verify", exact_match=exact)
    row["items"] = values
    return row
