"""Run upstream commands and read their own aggregate metrics."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from weight_decoding import realistic_harness_contract as contract

from upstream.harness import sha

Row = dict[str, Any]


def language(
    path: Path, indices: dict[str, list[int]], task: str, chat: bool, root: Path
) -> Row:
    if version("lm_eval") != "0.4.13":
        raise RuntimeError("lm_eval version")
    group = task
    shots = contract.BASE_FEWSHOT.get(group, 0)
    job = contract.lm_eval(
        path, group, is_chat_or_instruct=chat, num_fewshot=shots, max_gen_toks=1536
    )
    argv = list(job.cli_argv)
    argv[argv.index("--tasks") + 1] = task
    output = root / task
    output.mkdir(exist_ok=False, parents=True)
    argv += [
        "--samples",
        json.dumps({task: sorted(indices[task])}),
        "--batch_size",
        "4",
        "--output_path",
        str(output / "scores"),
        "--log_samples",
    ]
    receipt = replace(job, cli_argv=tuple(argv)).run(output / "run.log")
    return read_language(output, indices, task, group, asdict(receipt))


def read_language(
    output: Path, indices: dict[str, list[int]], task: str, group: str, receipt: Row
) -> Row:
    (result,) = output.rglob("results*.json")
    raw = json.loads(result.read_bytes())
    metric = {
        "gsm8k_cot": "exact_match,flexible-extract",
        "ifeval": "prompt_level_strict_acc,none",
        "minerva_math": "exact_match,none",
        "arc_challenge": "acc_norm,none",
    }[group]
    (samples,) = output.rglob("samples*.jsonl")
    if sorted(
        {json.loads(line)["doc_id"] for line in samples.read_text().splitlines()}
    ) != sorted(indices[task]):
        raise RuntimeError("Unexpected benchmark subset")
    from .banks import prompt, records

    pool = records(task)
    values = {}
    for line in samples.read_text().splitlines():
        sample = json.loads(line)
        if sample["filter"] == metric.split(",")[1]:
            if sample["doc_id"] in values:
                raise ValueError("Duplicate sample")
            values[sample["doc_id"]] = sample[metric.split(",")[0]]
        if prompt(sample["doc"]) != prompt(pool[sample["doc_id"]]):
            raise RuntimeError("Upstream rows changed")
    return {
        "task": task,
        "metric": metric,
        "items": paired(indices[task], values, raw["results"][task][metric]),
        "score": raw["results"][task][metric],
        "receipt": receipt,
        "result_sha256": sha(result),
        "samples_sha256": sha(samples),
    }


def evaluate(
    path: Path, task: str, indices: dict[str, list[int]], chat: bool, root: Path
) -> Row:
    from .banks import records

    if task not in {"math_500", "mbpp"}:
        return language(path, indices, task, chat, root)
    output = root / task
    output.mkdir(parents=True, exist_ok=False)
    subset = output / "subset"
    subset.mkdir()
    data = subset / "test.jsonl"
    pool = records(task)
    selected = [pool[i] for i in indices[task]]
    data.write_text("".join(json.dumps(row) + "\n" for row in selected))
    log = output / "run.log"
    if task == "math_500":
        if version("lighteval") != "0.13.0":
            raise RuntimeError("LightEval version")
        os.environ["MATH_SUBSET"] = str(subset)
        shots = 0 if chat else 4
        job = contract.lighteval(
            path,
            f"lighteval|math_500|{shots}|0",
            backend="accelerate",
            is_chat_or_instruct=chat,
            max_new_tokens=1536,
            custom_tasks=Path(__file__).parents[1] / "upstream/math_subset.py",
        )
        args = (
            *job.cli_argv[:2],
            job.cli_argv[2] + ",batch_size=4,trust_remote_code=False",
            f"selected_math_500|{shots}",
            *job.cli_argv[4:],
            "--save-details",
            "--output-dir",
            str(output / "scores"),
        )
        receipt = replace(job, cli_argv=args).run(log)
        (result,) = output.rglob("results_*.json")
        scores = json.loads(result.read_bytes())["results"]
        (values,) = [v for k, v in scores.items() if k.startswith("selected_math_500")]
        (metric,) = [m for m in values if m.startswith("pass@") and "stderr" not in m]
        score = values[metric]
        import pyarrow.parquet as pq

        (details,) = output.rglob("details_*.parquet")
        item_scores = {}
        for detail in pq.read_table(details).to_pylist():
            (idx,) = [
                i
                for i in indices[task]
                if detail["doc"]["query"].endswith(pool[i]["problem"])
            ]
            if idx in item_scores:
                raise ValueError("Duplicate MATH item")
            item_scores[idx] = detail["metric"][metric]
    else:
        if version("evalplus") != "0.3.1":
            raise RuntimeError("EvalPlus version")
        os.environ["MBPP_OVERRIDE_PATH"] = str(data)
        job = contract.evalplus(
            path,
            task,
            output_root=output / "evaluation",
            is_chat_or_instruct=chat,
            max_new_tokens=1536,
        )
        import sys

        # The upstream HF decoder exposes the budget on construction only.
        if job.output_root is None:
            raise RuntimeError("No isolated output directory")
        sample_dir = job.output_root
        sample_dir.mkdir(parents=True, exist_ok=False)
        samples = sample_dir / "samples.jsonl"
        contract.Invocation(
            "evalplus",
            (
                sys.executable,
                str(Path(__file__).parents[1] / "upstream/mbpp.py"),
                str(path),
                str(samples),
            ),
        ).run(output / "generate.log")
        receipt = contract.Invocation(
            "evalplus",
            (
                sys.executable,
                "-m",
                "evalplus.evaluate",
                "--dataset",
                task,
                "--samples",
                str(samples),
                "--parallel",
                "2",
            ),
        ).run(log)
        (result,) = output.rglob("*_eval_results.json")
        metric = "mbpp+ pass@1"
        scores = [
            s.split()[-1]
            for s in log.read_text().splitlines()
            if s.startswith("pass@1:")
        ]
        if len(scores) != 2:
            raise RuntimeError("Missing EvalPlus scores")
        printed = float(scores[-1])
        details = result
        evaluated = json.loads(result.read_bytes())["eval"]
        score, item_scores = evalplus_scores(
            {i: pool[i]["task_id"] for i in indices[task]}, evaluated, printed
        )
    return {
        "task": task,
        "score": score,
        "metric": metric,
        "receipt": asdict(receipt),
        "result_sha256": sha(result),
        "subset_sha256": sha(data),
        "samples_sha256": sha(details),
        "items": paired(indices[task], item_scores, score),
    }


def paired(ids: list[int], values: dict[int, Any], score: float) -> dict[str, int]:
    if (
        set(ids) != set(values)
        or len(ids) != len(values)
        or not all(x in (0, 1) for x in values.values())
    ):
        raise ValueError("Invalid item vector")
    if abs(sum(values.values()) / len(ids) - score) > 1e-6:
        raise ValueError("Upstream aggregate mismatch")
    return {str(i): int(values[i]) for i in sorted(ids)}


def evalplus_scores(
    tasks: dict[int, str], evaluated: Row, printed: float
) -> tuple[float, dict[int, int]]:
    """EvalPlus prints three decimals. Preserve the exact joint pass rate."""
    if (
        not tasks
        or set(evaluated) != set(tasks.values())
        or len(tasks) != len(evaluated)
    ):
        raise ValueError("Incomplete MBPP")
    items = {}
    for idx, task_id in tasks.items():
        (sample,) = evaluated[task_id]
        items[idx] = int(
            sample["base_status"] == "pass" and sample["plus_status"] == "pass"
        )
    exact = sum(items.values()) / len(items)
    if not abs(printed - round(exact, 3)) <= 1e-6:
        raise ValueError("EvalPlus display mismatch")
    return exact, items
