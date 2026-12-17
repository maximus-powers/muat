"""One signed-off arm and runner group per disposable GPU container."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import modal

import spool
from pilot.custody import canonical, sha, verify_checkpoint
from pilot.policy import SIZES, matrix
from pilot.replay import read
from reserved_data import GROUPS, LIVE, STATE, checkpoint, digest


def tasks_for(arm: str, group: str) -> list[str]:
    return [t for t in GROUPS[group] if arm in SIZES or matrix()[arm][t] == "eligible"]


def run_group(
    work: Path, arm: str, group: str, files: dict[str, str], stock: dict[str, str]
) -> dict[str, Any]:
    from reserved_code import grade, live, private_model
    from reserved_language import language, math_tasks

    tasks = tasks_for(arm, group)
    model = checkpoint(arm)
    verify_checkpoint(model, files)
    if group == "language":
        return language(work, model, tasks)
    if group in {"math", "code"}:
        with TemporaryDirectory(dir=work.parent) as private:
            patched = private_model(arm, files, stock, Path(private) / "model")
            if group == "math":
                return math_tasks(work / "light", patched, tasks)
            return {t: grade(t, work / t, patched) for t in tasks}
    if group == "live":
        return {LIVE: live(work / LIVE, model)}
    if group != "guard":
        raise ValueError("Unregistered runner")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from reserved_guard import retention

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    lm = (
        AutoModelForCausalLM.from_pretrained(
            model, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    return {"guard": retention(lm, tok)}


def harness_file(path: Path) -> bool:
    return (
        path.name in {"upstream.log", "generation.log", "upstream.json"}
        or path.match("samples_*.jsonl")
        or path.match("details_*.parquet")
        or path.match("results_*.json")
        or path.match("*_eval_results.json")
        or path.name == "bigcodebench_pass_at_k.json"
        or path.name in {"humaneval.jsonl", "mbpp.jsonl", "bigcodebench.jsonl"}
    )


def artifacts(work: Path) -> dict[str, bytes]:
    payload = {}
    for path in work.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(work)
        if (
            path.suffix.lower() in {".safetensors", ".bin", ".pt"}
            or "private" in relative.parts
            or not path.resolve().is_relative_to(work.resolve())
        ):
            raise ValueError("Unexpected checkpoint or linked artifact")
        if harness_file(relative):
            payload[str(relative)] = path.read_bytes()
    return payload


def measure(arm: str, group: str, ticket: str, claim: str) -> str:
    call = modal.current_function_call_id()
    execution = read(STATE / "execution.json")
    if (
        not call
        or execution["claim_sha256"] != claim
        or read(STATE / "lock.json")["claim_sha256"] != claim
        or execution["tickets"][arm][group] != digest(ticket)
    ):
        raise PermissionError("Unauthorized confirmation worker")
    for task, h in execution["inputs"].items():
        if sha(STATE / "inputs" / task) != h:
            raise ValueError("Reserved input drift")
    models = execution["checkpoints"]
    start = datetime.now(UTC)
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "logs"
        work.mkdir()
        rows = run_group(work, arm, group, models[arm], models[arm.split("/")[0]])
        payload = artifacts(work)
        receipt = {
            "arm": arm,
            "group": group,
            "claim_sha256": claim,
            "call_id": call,
            "started_utc": start.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "checkpoint_sha256": digest(models[arm]),
            "rows": rows,
        }
        payload["receipt.json"] = canonical(receipt)
        return spool.emit(
            {name: gzip.compress(blob, mtime=0) for name, blob in payload.items()}
        )
