"""Native code evaluation on disconnected workers with read-only study inputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from banks import read
from language import checkpoint
from weights import ROOT, digest

PREFIX = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESPONSE = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
LIVE = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"


def outcomes(
    rows: dict[str, Any], ids: list[str], hard: bool = False
) -> dict[str, int]:
    if not ids or set(rows) != set(ids) or len(rows) != len(ids):
        raise ValueError("Unpaired code items")
    values = {}
    for key in ids:
        (row,) = rows[key]
        states = [row["status"]] if hard else [row["base_status"], row["plus_status"]]
        if row["task_id"] != key or any(
            s not in ("pass", "fail", "timeout") for s in states
        ):
            raise ValueError("Unrecognized result")
        values[key] = int(all(s == "pass" for s in states))
    return values


def native(task: str, model: str) -> None:
    if task == "bigcodebench":
        from bigcodebench.generate import codegen
        from bigcodebench.provider.hf import HuggingFaceDecoder

        decoder = HuggingFaceDecoder(
            name=model,
            dataset=task,
            subset="hard",
            split="instruct",
            temperature=0.0,
            max_new_tokens=2048,
            instruction_prefix=PREFIX,
            response_prefix=RESPONSE,
        )
        codegen(
            decoder,
            task + ".jsonl",
            "instruct",
            "hard",
            greedy=True,
            n_samples=1,
            batch_size=4,
            resume=False,
        )
    else:
        from evalplus.codegen import codegen as generate_plus
        from evalplus.provider.hf import HuggingFaceDecoder as PlusDecoder

        decoder = PlusDecoder(
            name=model,
            dataset=task,
            temperature=0.0,
            max_new_tokens=2048,
            trust_remote_code=False,
            instruction_prefix=PREFIX,
            response_prefix=RESPONSE,
        )
        generate_plus(
            task + ".jsonl", decoder, task, greedy=True, n_samples=1, resume=False
        )


def live(data: Path, model: str) -> dict[str, int]:
    Path("lcb_runner").symlink_to("/opt/lcb/lcb_runner", target_is_directory=True)
    from lcb_runner.benchmarks import CodeGenerationProblem
    from lcb_runner.evaluation import extract_instance_results
    from lcb_runner.lm_styles import LanguageModelStore
    from lcb_runner.prompts import format_prompt_generation
    from lcb_runner.runner.parser import get_args
    from lcb_runner.runner.runner_utils import build_runner
    from lcb_runner.runner.scenario_router import combine_results, get_metrics

    if Path("/opt/revision").read_text().strip() != LIVE:
        raise ValueError("Wrong LiveCodeBench source")
    sys.argv = [
        sys.argv[0],
        "--model",
        "Qwen/Qwen2.5-7B-Instruct",
        "--local_model_path",
        model,
        "--scenario",
        "codegeneration",
        "--release_version",
        "release_v6",
        "--max_tokens",
        "2048",
        "--temperature",
        "0",
        "--n",
        "1",
        "--stop",
        "<|im_end|>",
        "--num_process_evaluate",
        "2",
        "--evaluate",
    ]
    args = get_args()
    style = LanguageModelStore[args.model]
    problems = sorted(
        [
            CodeGenerationProblem(**json.loads(line))
            for line in data.read_bytes().splitlines()
        ],
        key=lambda p: p.question_id,
    )
    if model.endswith("-C1024x256"):
        from vllm import LLM, SamplingParams

        engine = LLM(
            model=model,
            tokenizer=model,
            dtype=args.dtype,
            trust_remote_code=False,
            enforce_eager=True,
            enable_prefix_caching=args.enable_prefix_caching,
            enable_chunked_prefill=True,
            max_num_batched_tokens=32,
            max_num_seqs=24,
            max_model_len=16384,
        )
        params = SamplingParams(
            n=args.n,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            frequency_penalty=0,
            presence_penalty=0,
            stop=args.stop,
        )
        prompts = [format_prompt_generation(p, style.model_style) for p in problems]
        outputs = [
            [s.text for s in row.outputs] for row in engine.generate(prompts, params)
        ]
    else:
        outputs = build_runner(args, style).run_main(problems, format_prompt_generation)
    results = combine_results(args.scenario, outputs, style, args.cot_code_execution)
    metrics = get_metrics(args.scenario, args, problems, results)
    values = {
        str(p.question_id): int(g)
        for p, (g,) in zip(problems, extract_instance_results(metrics[1]), strict=True)
    }
    if (
        len(values) != len(problems)
        or set(values.values()) - {0, 1}
        or abs(sum(values.values()) / len(values) - metrics[0]["pass@1"]) > 1e-9
    ):
        raise ValueError("LiveCodeBench outcome mismatch")
    return values


def run(task: str, arm: str) -> None:
    here = Path.cwd()
    data = ROOT / f"{task}-open.jsonl"
    spec = read("code_ids.json")[task]
    if digest(data) != spec["sha256"]:
        raise ValueError("Unbound sample")
    os.environ[task.upper() + "_OVERRIDE_PATH"] = str(data)
    if task == "livecodebench":
        scores = live(data, str(checkpoint(arm)))
    else:
        hard = task == "bigcodebench"
        package = "bigcodebench" if hard else "evalplus"
        if (
            version(package) != ("0.2.5" if hard else "0.3.1")
            or version("Faker") != "37.4.0"
        ):
            raise RuntimeError("Code evaluator drift")
        args = (
            ["--split", "instruct", "--subset", "hard", "--execution", "local"]
            if hard
            else ["--dataset", task]
        )
        command = [
            sys.executable,
            "-m",
            package + ".evaluate",
            *args,
            "--samples",
            task + ".jsonl",
            "--parallel",
            "2",
        ]
        if arm == "references" and hard:
            subprocess.run([*command, "--check_gt_only"], check=True)
            return
        native(task, str(checkpoint(arm)))
        subprocess.run(command, check=True)
        if hard:
            report = json.loads((here / "bigcodebench_pass_at_k.json").read_text())
            if report["gt_pass_rate"] != 1 or report["failed_tasks"]:
                raise ValueError("Reference failure")
        scores = outcomes(
            json.loads((here / f"{task}_eval_results.json").read_text())["eval"],
            spec["ids"],
            hard,
        )
    if set(scores) != set(spec["ids"]):
        raise ValueError("Question drift")
    Path("receipt.json").write_text(
        json.dumps(
            {"task": task, "arm": arm, "subset": spec["sha256"], "scores": scores}
        )
    )
    print(task, arm, sum(scores.values()), len(scores))


if __name__ == "__main__":
    run(*sys.argv[1:])
