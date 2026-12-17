"""Call the public EvalPlus decoder and generator with an explicit budget."""

import sys
from pathlib import Path


def generate(model: str, task: str) -> None:
    from evalplus.codegen import codegen
    from evalplus.provider.hf import HuggingFaceDecoder

    target = Path(task + ".jsonl")
    if task not in ("humaneval", "mbpp") or target.exists():
        raise ValueError("Expected a fresh EvalPlus output")
    decoder = HuggingFaceDecoder(
        name=model,
        dataset=task,
        temperature=0.0,
        max_new_tokens=2048,
        trust_remote_code=False,
        instruction_prefix="Please provide a self-contained Python script that solves the following problem in a markdown code block:",
        response_prefix="Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
    )
    if decoder.is_direct_completion():
        raise RuntimeError("Missing native chat template")
    codegen(str(target), decoder, task, greedy=True, n_samples=1, resume=False)


if __name__ == "__main__":
    generate(*sys.argv[1:])
