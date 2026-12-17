"""Open-only transfer tasks. No local grading or answer extraction."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

HUMANEVAL = "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"


def generate(path: Path, folder: Path, instruct: bool) -> None:
    _ready_human_eval_plus_path = import_module(
        "evalplus.data.humaneval"
    )._ready_human_eval_plus_path
    get_human_eval_plus = import_module("evalplus.data.humaneval").get_human_eval_plus
    make_raw_chat_prompt = import_module(
        "evalplus.provider.utility"
    ).make_raw_chat_prompt
    sanitize = import_module("evalplus.sanitize").sanitize
    from transformers import AutoTokenizer

    LLM = import_module("vllm").LLM
    SamplingParams = import_module("vllm").SamplingParams

    folder.mkdir(exist_ok=False)
    tasks = get_human_eval_plus()
    data = Path(_ready_human_eval_plus_path()).read_bytes()
    if len(tasks) != 164 or hashlib.sha256(data).hexdigest() != HUMANEVAL:
        raise ValueError("HumanEval+ release mismatch")
    (folder / "tasks.jsonl").write_bytes(data)
    tokenizer: Callable[..., Any] = AutoTokenizer.from_pretrained
    tk = tokenizer(path, trust_remote_code=False)
    prompts = [r["prompt"].strip() + "\n" for r in tasks.values()]
    if instruct:
        if not tk.chat_template:
            raise ValueError("Missing model template")
        prompts = [
            make_raw_chat_prompt(
                p,
                "Please provide a self-contained Python script that solves the following problem in a markdown code block:",
                "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
                tk,
            )
            for p in prompts
        ]
    llm = LLM(
        model=str(path),
        enforce_eager=True,
        gpu_memory_utilization=0.80,
        trust_remote_code=False,
        dtype="bfloat16",
    )
    responses = llm.generate(
        prompts, SamplingParams(temperature=0, max_tokens=1536, ignore_eos=False)
    )
    with (
        (folder / "samples.jsonl").open("x") as dst,
        (folder / "raw.jsonl").open("x") as raw,
    ):
        for (key, item), prompt, response in zip(
            tasks.items(), prompts, responses, strict=True
        ):
            text = response.outputs[0].text
            solution = sanitize(
                text if instruct else prompt + text, entrypoint=item["entry_point"]
            )
            raw.write(json.dumps({"id": key, "output": text}) + "\n")
            dst.write(json.dumps({"task_id": key, "solution": solution}) + "\n")


def light(path: Path, folder: Path) -> dict[str, Any]:
    from dataclasses import asdict, replace

    from huggingface_hub import dataset_info
    from weight_decoding.realistic_harness_contract import lighteval

    revision = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
    if dataset_info("HuggingFaceH4/MATH-500").sha != revision:
        raise ValueError("MATH-500 revision changed")
    folder.mkdir(exist_ok=False)
    spec = "lighteval|math_500|0|0"
    invocation = lighteval(
        path, spec, backend="vllm", is_chat_or_instruct=True, max_new_tokens=1536
    )
    args = list(invocation.cli_argv)
    args[2] += ",max_model_length=4096,trust_remote_code=False"
    args += [
        "--output-dir",
        str(folder / "raw"),
        "--save-details",
        "--max-samples",
        "64",
    ]
    receipt = replace(invocation, cli_argv=tuple(args)).run(folder / "process.log")
    (result,) = (folder / "raw").rglob("results*.json")
    return {
        "process": asdict(receipt),
        "task": spec,
        "revision": revision,
        "scores": json.loads(result.read_bytes())["results"],
        "result_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "instruct")
