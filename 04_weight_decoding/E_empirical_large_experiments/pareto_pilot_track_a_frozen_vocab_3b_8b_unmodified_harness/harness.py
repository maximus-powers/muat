"""Run the upstream HF adapter on local safetensors. Keep item evidence."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from behavioral_fingerprinting.decontamination import scan_overlap

from panel import banks

METRICS = {
    "hendrycks_math_algebra": "exact_match",
    "code2text_python": "smoothed_bleu_4",
    "ifeval": "prompt_level_strict_acc",
}


def prepare(
    names: list[str], n: int, start: int = 0
) -> tuple[Any, list[Any], dict[str, Any]]:
    from lm_eval.tasks import TaskManager

    if importlib.metadata.version("lm-eval") != "0.4.13":
        raise ValueError("lm-eval")
    manager = TaskManager()
    tasks = manager.load(names)["tasks"]
    audit = {}
    for name in names:
        task = tasks[name]
        docs = []
        for i in range(start, start + n):
            doc = task.eval_docs[i]
            docs.extend(
                [
                    str(task.doc_to_text(doc)),
                    str(task.doc_to_target(doc)),
                    json.dumps(doc, sort_keys=True, default=str),
                ]
            )
            if task.OUTPUT_TYPE == "multiple_choice":
                docs.extend(map(str, task.doc_to_choice(doc)))
        overlap = scan_overlap(banks(), {name: [s for s in docs if s.strip()]})
        if not overlap.passed:
            raise ValueError((name, overlap))
        audit[name] = dict(
            **asdict(overlap),
            sha256=hashlib.sha256(json.dumps(docs).encode()).hexdigest(),
        )
    return manager, list(tasks.values()), audit


def evaluate(
    folder: Path,
    names: list[str],
    n: int,
    manager: Any,
    tasks: list[Any],
    device: str = "cuda",
    start: int = 0,
) -> dict[str, Any]:
    from copy import deepcopy

    from lm_eval import simple_evaluate

    args = f"pretrained={folder},trust_remote_code=False,dtype=bfloat16"
    result = simple_evaluate(
        model="hf",
        model_args=args,
        tasks=deepcopy(tasks),
        task_manager=manager,
        device=device,
        batch_size=2,
        num_fewshot=0,
        samples={name: list(range(start, start + n)) for name in names},
        log_samples=True,
        bootstrap_iters=0,
        random_seed=4061,
        numpy_random_seed=4061,
        torch_random_seed=4061,
        fewshot_random_seed=4061,
    )
    if not result or set(result["samples"]) != set(names):
        raise ValueError("Missing tasks")
    evidence = {}
    for name in names:
        metric = METRICS.get(name, "acc")
        samples = sorted(result["samples"][name], key=lambda r: r["doc_id"])
        if [r["doc_id"] for r in samples] != list(range(start, start + n)):
            raise ValueError(name)
        scale = 100 if metric == "smoothed_bleu_4" else 1
        values = [round(1000000 * float(r[metric]) / scale) for r in samples]
        aggregate = float(result["results"][name][metric + ",none"]) / scale
        if not abs(sum(values) / n / 1000000 - aggregate) < 1e-6:
            raise ValueError(metric)
        evidence[name] = {
            "metric": metric,
            "mean": aggregate,
            "values": values,
            "items": [
                [r["doc_hash"], r["prompt_hash"], r["target_hash"]] for r in samples
            ],
        }
    return evidence
