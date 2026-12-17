"""Native lm-evaluation-harness and LightEval confirmation adapters."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pilot.custody import sha, verify_checkpoint
from pilot.paired import sample_items
from pilot.replay import read
from reserved_data import PILOT, STATE, selected


def run(work: Path, cmd: list[str]) -> Path:
    work.mkdir()
    log = work / "upstream.log"
    with log.open("xb") as out:
        subprocess.run(cmd, cwd=work, stdout=out, stderr=subprocess.STDOUT, check=True)
    return log


def context(model: Path) -> int:
    n = min(8192, int(read(model / "config.json")["max_position_embeddings"]))
    if n <= 2048:
        raise ValueError("Insufficient generation context")
    return n


def lm_metrics(task: str, logs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    expected = selected(task)
    if logs.keys() != expected.keys() or any(
        sorted(row["doc_id"] for row in logs[k]) != v for k, v in expected.items()
    ):
        raise ValueError("Wrong reserved documents")
    row: dict[str, Any] = {"items": sample_items(task, logs)}
    if task == "minerva_math":
        row["exact_match"] = {
            r["doc_hash"]: float(r["exact_match"])
            for group in logs.values()
            for r in group
        }
    return row


def language(work: Path, model: Path, tasks: list[str]) -> dict[str, Any]:
    from huggingface_hub import HfApi

    specs = read(PILOT / "sources.json")
    if version("lm_eval") != "0.4.13" or any(
        HfApi().dataset_info(specs[t]["dataset"]).sha != specs[t]["revision"]
        for t in tasks
    ):
        raise ValueError("Language source drift")
    scores = {}
    for kind in ("hf", "vllm"):
        group = [
            t
            for t in tasks
            if (t in ("leaderboard_bbh", "leaderboard_musr")) == (kind == "hf")
        ]
        if not group:
            continue
        ids = {sub: v for task in group for sub, v in selected(task).items()}
        args = f"pretrained={model}"
        if kind == "vllm":
            args += f",dtype=bfloat16,max_model_len={context(model)},enforce_eager=True,gpu_memory_utilization=0.8,max_num_seqs=32"
        folder = work / kind
        log = run(
            folder,
            [
                "lm_eval",
                "run",
                "--model",
                kind,
                "--model_args",
                args,
                "--tasks",
                ",".join(sorted(ids)),
                "--apply_chat_template",
                "--gen_kwargs",
                "max_gen_toks=2048",
                "until=[]",
                "--batch_size",
                "4" if kind == "hf" else "auto",
                "--samples",
                json.dumps(ids),
                "--log_samples",
                "--output_path",
                str(folder / "output"),
            ],
        )
        paths = list((folder / "output").rglob("samples_*.jsonl"))
        if len(paths) != len(ids):
            raise ValueError("Missing reserved logs")
        for task in group:
            logs = {}
            for sub in selected(task):
                (file,) = [
                    p for p in paths if p.name.startswith("samples_" + sub + "_")
                ]
                logs[sub] = [
                    json.loads(line) for line in file.read_bytes().splitlines()
                ]
            scores[task] = dict(lm_metrics(task, logs), raw_output_sha256=sha(log))
    return scores


def light_metrics(
    rows: list[dict[str, Any]], expected: dict[str, int]
) -> dict[str, float]:
    items = {}
    for row in rows:
        query = row["doc"]["query"].split("\n\n", 1)[1].strip()
        key = hashlib.sha256(query.encode()).hexdigest()
        metric = row.get("metric", row.get("metrics"))
        if not metric:
            raise ValueError("No metric")
        (score,) = [v for k, v in metric.items() if k.startswith("pass@k:k=1")]
        if (
            key in items
            or score not in (0, 1)
            or any(v != score for v in metric.values())
        ):
            raise ValueError("Duplicate or invalid LightEval score")
        items[key] = float(score)
    if not expected or items.keys() != expected.keys():
        raise ValueError("LightEval identities changed")
    return items


def math_tasks(
    work: Path, checkpoint: Path, tasks: list[str], files: dict[str, str]
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    if version("lighteval") != "0.13.0" or version("xxhash") != "3.5.0":
        raise ValueError("LightEval version drift")
    model = work.parent / "private"
    shutil.copytree(checkpoint, model)
    verify_checkpoint(model, files)
    n = context(model)
    log = run(
        work,
        [
            "lighteval",
            "vllm",
            f"model_name={model},override_chat_template=True,dtype=bfloat16,max_model_length={n},max_num_batched_tokens={n},gpu_memory_utilization=0.9,"
            + "generation_parameters={max_new_tokens:2048,temperature:0}",
            ",".join(t + "_reserved|0" for t in tasks),
            "--output-dir",
            str(work / "output"),
            "--save-details",
            "--custom-tasks",
            str(Path(__file__).with_name("reserved_light.py")),
        ],
    )
    result = {}
    for task in tasks:
        expected = read(STATE / "inputs" / task)
        if sorted(expected.values()) != selected(task)[task]:
            raise ValueError("Unexpected LightEval subset")
        (path,) = (work / "output").rglob(f"details_*{task}_reserved*.parquet")
        result[task] = {
            "items": light_metrics(pq.read_table(path).to_pylist(), expected),
            "raw_output_sha256": sha(log),
        }
    return result
