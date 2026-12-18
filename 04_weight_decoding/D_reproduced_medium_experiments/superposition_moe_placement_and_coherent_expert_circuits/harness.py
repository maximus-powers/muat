"""Pinned upstream prompt, request and metric APIs over an explicit item subset."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from assets import CACHE, SUITES
from pools import PLUS, digest, encode

Record = dict[str, Any]


def records(name: str, indices: list[int]) -> list[Record]:
    import pyarrow.parquet as pq

    if len(set(indices)) != len(indices) or min(indices) < 0:
        raise ValueError("Invalid panel")
    raw = CACHE / "public"
    if name in PLUS:
        filename, expected = PLUS[name]
        data = (raw / filename).read_bytes()
        if digest(data) != expected:
            raise ValueError("Wrong code release")
        lines = data.splitlines()
        return [json.loads(lines[i]) for i in indices]
    if name in {"math_500", "ifeval"}:
        path = raw / ("test.jsonl" if name == "math_500" else "ifeval_input_data.jsonl")
        lines = path.read_bytes().splitlines()
        return [json.loads(lines[i]) for i in indices]
    if name not in SUITES:
        raise ValueError(name)
    rows = pq.read_table(raw / f"{name}-00000-of-00001.parquet").take(indices)
    return list(rows.to_pylist())


def chat(tokenizer: Any, text: str) -> str:
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
        )
    )


def lm_task(name: str, rows: list[Record]) -> Any:
    import datasets
    import lm_eval
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml

    directory = "arc" if name == "arc_challenge" else name
    config = load_yaml(
        Path(lm_eval.__file__).parent / "tasks" / directory / f"{name}.yaml"
    )

    def subset(**kwargs: Any) -> Any:
        return datasets.DatasetDict(
            {config["test_split"]: datasets.Dataset.from_list(rows)}
        )

    config.update(
        custom_dataset=subset, training_split=None, validation_split=None, num_fewshot=0
    )
    return ConfigurableTask(config=config)


def generate(
    engine: Any, prompts: list[str], limit: int, stops: list[str] | None = None
) -> list[Any]:
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0, max_tokens=limit, stop=stops or None, seed=4401
    )
    answers = engine.generate(prompts, params, use_tqdm=False)
    if len(answers) != len(prompts):
        raise ValueError("Incomplete batch")
    return [answer.outputs[0] for answer in answers]


def likelihood(
    engine: Any, sequences: list[list[int]], starts: list[int]
) -> list[float]:
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1)
    answers = engine.generate(
        [{"prompt_token_ids": ids} for ids in sequences], params, use_tqdm=False
    )
    return [
        math.fsum(
            answer.prompt_logprobs[i][seq[i]].logprob for i in range(start, len(seq))
        )
        for seq, start, answer in zip(sequences, starts, answers, strict=True)
    ]


def arc(engine: Any, tok: Any, rows: list[Record]) -> Record:
    task = lm_task("arc_challenge", rows)
    all_ids = []
    starts = []
    sizes = []
    for idx, row in enumerate(rows):
        ctx = chat(tok, task.doc_to_text(row))
        requests = task.construct_requests(
            row, ctx, apply_chat_template=True, metadata=("arc_challenge", idx, 1)
        )
        sizes.append(len(requests))
        for request in requests:
            prompt, cont = request.args
            left = tok.encode(prompt, add_special_tokens=False)
            seq = tok.encode(prompt + cont, add_special_tokens=False)
            if seq[: len(left)] != left:
                raise ValueError("Choice crossed token boundary")
            starts.append(len(left))
            all_ids.append(seq)
    likelihoods = likelihood(engine, all_ids, starts)
    scores = []
    offset = 0
    for row, count in zip(rows, sizes, strict=True):
        result = task.process_results(
            row, [(ll, False) for ll in likelihoods[offset : offset + count]]
        )
        scores.append(int(result["acc_norm"]))
        offset += count
    return {"scores": scores, "loglikelihoods": likelihoods, "counts": sizes}


def light(engine: Any, tok: Any, rows: list[Record], name: str) -> Record:
    from lighteval.metrics import apply_metric
    from lighteval.models.model_output import ModelResponse
    from lighteval.tasks.tasks.gsm8k import gsm8k
    from lighteval.tasks.tasks.math_500 import math_500

    task = math_500 if name == "math_500" else gsm8k
    docs = [task.prompt_function(row, task.name) for row in rows]
    prompts = [chat(tok, doc.query) for doc in docs]
    outputs = generate(engine, prompts, 2048, list(task.stop_sequence or []))
    responses = [
        ModelResponse(
            text=[x.text],
            text_post_processed=[x.text],
            output_tokens=[list(x.token_ids)],
        )
        for x in outputs
    ]
    metrics = apply_metric(responses, docs, list(task.metrics))
    scores = []
    for metric in metrics:
        (value,) = metric.values()
        if value not in (0, 1):
            raise ValueError("Nonbinary arithmetic score")
        scores.append(int(value))
    return {
        "scores": scores,
        "outputs": [x.text for x in outputs],
        "metric": next(iter(metrics[0])),
    }


def instruction(engine: Any, tok: Any, rows: list[Record]) -> Record:
    task = lm_task("ifeval", rows)
    prompts = [chat(tok, task.doc_to_text(row)) for row in rows]
    texts = [x.text for x in generate(engine, prompts, 2048)]
    scores = [
        int(task.process_results(row, [text])["prompt_level_strict_acc"])
        for row, text in zip(rows, texts, strict=True)
    ]
    return {"scores": scores, "outputs": texts}


def code(engine: Any, tok: Any, rows: list[Record]) -> Record:
    from evalplus.provider.utility import EOS, make_raw_chat_prompt
    from evalplus.sanitize import sanitize

    prompts = [
        make_raw_chat_prompt(
            row["prompt"].strip() + "\n",
            "Please provide a self-contained Python script that solves the following problem in a markdown code block:",
            "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
            tok,
        )
        for row in rows
    ]
    outputs = generate(engine, prompts, 2048, [*EOS, "\n" + chr(96) * 3 + "\n"])
    samples = [
        {
            "task_id": row["task_id"],
            "solution": sanitize(output.text.replace("\t", "    "), row["entry_point"]),
        }
        for row, output in zip(rows, outputs, strict=True)
    ]
    return {"samples": samples, "outputs": [x.text for x in outputs]}


def retention(engine: Any, tok: Any, bank: Record) -> Record:
    from behavioral_algebra.pareto import evaluate_natural_stop_rollouts

    outputs = generate(engine, [chat(tok, x) for x in bank["cal_chat"]], 512)
    tokens = [list(x.token_ids) for x in outputs]
    metric = evaluate_natural_stop_rollouts(tokens, eos_token_id=tok.eos_token_id)
    sequences = [tok.encode(x, add_special_tokens=False) for x in bank["cal_prose"]]
    ll = likelihood(engine, sequences, [1] * len(sequences))
    n = sum(len(x) - 1 for x in sequences)
    return dict(
        ppl=math.exp(-math.fsum(ll) / n),
        n=n,
        logprobs=ll,
        tokens=tokens,
        **asdict(metric),
    )


def open_run(arm: str, path: Path, engine: Any = None) -> Any:
    from importlib.metadata import version

    from transformers import AutoTokenizer
    from vllm import LLM

    if any(
        (CACHE / key).exists()
        for key in ("claims", "executions", "approvals", "commitments", "locks")
    ):
        raise RuntimeError("Open evaluation closed")
    screen = json.loads(Path("screen.json").read_bytes())
    bank = (CACHE / "development.json").read_bytes()
    if digest(bank) != screen["development_sha256"]:
        raise ValueError("Calibration bank drift")
    from assets import RECEIVERS

    config = None
    if arm not in RECEIVERS:
        from diagnose import check

        config = check(path)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if engine is None:
        engine = LLM(
            model=str(path),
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
    if config is not None:
        policy = config["plan"]["policy"]
        compute = arm.rsplit("-", 1)[-1]
        if compute != "sink" or policy == "momentum":
            histogram = json.loads(
                (CACHE / "selection" / f"{path.name}.json").read_bytes()
            )["sink"]["dialogue_hist"]
            counts = engine.collective_rpc("control", args=(policy, compute, histogram))
            if counts != [len(histogram)]:
                raise RuntimeError("Worker control not attached")
    dest = CACHE / ("open" if config is None else "comparisons") / arm
    dest.mkdir(parents=True, exist_ok=True)
    versions = {
        k: version(k)
        for k in (
            "vllm",
            "transformers",
            "lighteval",
            "lm_eval",
            "evalplus",
            "weight-decoding",
        )
    }
    for name in (
        "arc_challenge",
        "ifeval",
        "math_500",
        "gsm8k",
        "humaneval",
        "mbpp",
        "retention",
    ):
        output = dest / f"{name}.json"
        if output.exists():
            continue
        ids = screen["open_indices"].get(name, [])
        if name == "retention":
            report = retention(engine, tok, json.loads(bank))
        else:
            rows = records(name, ids)
            if name == "arc_challenge":
                report = arc(engine, tok, rows)
            elif name == "ifeval":
                report = instruction(engine, tok, rows)
            elif name in PLUS:
                report = code(engine, tok, rows)
            else:
                report = light(engine, tok, rows, name)
        report.update(arm=arm, suite=name, indices=ids, versions=versions)
        with output.open("xb") as f:
            f.write(encode(report))
        print(name, sum(report.get("scores", [])), report.get("eos_rate"), flush=True)

    return engine


if __name__ == "__main__":
    import sys

    from assets import RECEIVERS, checkpoint

    scale = sys.argv[1]
    if scale in RECEIVERS:
        open_run(scale, checkpoint(scale))
    else:
        from circuits import COMPUTE, matrix

        controls = sys.argv[2:]
        if (
            scale not in {plan.name for plan in matrix()}
            or not controls
            or controls != [k for k in COMPUTE if k in controls]
        ):
            raise ValueError("Unknown circuit or control order")
        current = None
        for control in controls:
            current = open_run(f"{scale}-{control}", CACHE / "matrix" / scale, current)
