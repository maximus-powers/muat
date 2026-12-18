"""Batch native prompt rendering, then run unmodified offline code scorers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from banks import read
from code_tasks import PREFIX, RESPONSE, outcomes
from language import checkpoint
from upstream import environment, evaluator
from weights import ROOT, digest


def render(task: str, tokenizer: Any) -> tuple[list[str], list[dict[str, Any]]]:
    from bigcodebench.provider.utility import make_raw_chat_prompt as hard
    from evalplus.provider.utility import make_raw_chat_prompt as plus

    path = ROOT / f"{task}-open.jsonl"
    if digest(path) != read("code_ids.json")[task]["sha256"]:
        raise ValueError("Question identity drift")
    os.environ[task.upper() + "_OVERRIDE_PATH"] = str(path)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if task == "bigcodebench":
        prompts = [
            hard(x["instruct_prompt"], "hard", "instruct", PREFIX, RESPONSE, tokenizer)
            for x in rows
        ]
    else:
        prompts = [
            plus(x["prompt"].strip() + "\n", PREFIX, RESPONSE, tokenizer) for x in rows
        ]
    return prompts, rows


def run(
    arm: str, tasks: tuple[str, ...] = ("humaneval", "mbpp", "bigcodebench")
) -> None:
    from bigcodebench.sanitize import sanitize as clean_hard
    from evalplus.provider.utility import EOS
    from evalplus.sanitize import sanitize as clean_plus
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if (
        version("evalplus") != "0.3.1"
        or version("bigcodebench") != "0.2.5"
        or version("Faker") != "37.4.0"
    ):
        raise ValueError("Evaluator drift")
    model = str(checkpoint(arm))
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)  # type: ignore[no-untyped-call]
    items = {t: render(t, tokenizer) for t in tasks}
    engine = LLM(
        model=model,
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=6144,
        max_num_seqs=24,
        **(
            {"enable_chunked_prefill": True, "max_num_batched_tokens": 32}
            if model.endswith("-C1024x256")
            else {}
        ),
        enforce_eager=True,
        gpu_memory_utilization=0.94 if arm == "7B-moe" else 0.88,
    )
    result = {}
    for task, (prompts, rows) in items.items():
        hard = task == "bigcodebench"
        generated = engine.generate(
            prompts,
            SamplingParams(temperature=0, max_tokens=2048, stop=[*EOS, "\n```\n"]),
            use_tqdm=False,
        )
        target = Path(task + ".jsonl")
        with target.open("x") as out:
            for row, response in zip(rows, generated, strict=True):
                raw = response.outputs[0].text.replace("\t", "    ")
                solution = (
                    clean_hard(raw, row["entry_point"])
                    if hard
                    else clean_plus(raw, entrypoint=row["entry_point"])
                )
                print(
                    json.dumps({"task_id": row["task_id"], "solution": solution}),
                    file=out,
                )
        cli = (
            [
                evaluator("bigcodebench.evaluate"),
                "--split",
                "instruct",
                "--subset",
                "hard",
                "--execution",
                "local",
            ]
            if hard
            else [evaluator("evalplus.evaluate"), "--dataset", task]
        )
        subprocess.run(
            [*cli, "--samples", target.name, "--parallel", "2"],
            env=environment(),
            check=True,
        )
        if hard:
            report = json.loads(Path("bigcodebench_pass_at_k.json").read_text())
            if report["gt_pass_rate"] != 1 or report["failed_tasks"]:
                raise ValueError("Invalid ground truth")
        path = Path(task + "_eval_results.json")
        native = json.loads(path.read_text())["eval"]
        values = outcomes(
            native,
            read("code_ids.json")[task]["ids"],
            hard,
        )
        result[task] = {
            "scores": values,
            "statuses": {
                k: [row["status"]] if hard else [row["base_status"], row["plus_status"]]
                for k, (row,) in native.items()
            },
            "outcomes_sha256": digest(path),
            "samples_sha256": digest(target),
        }
        print(arm, task, sum(values.values()), len(values), flush=True)
    Path("receipt.json").write_text(json.dumps({"arm": arm, "code": result}))


if __name__ == "__main__":
    run(sys.argv[-1])
