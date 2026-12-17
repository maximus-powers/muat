"""Upstream generation and evaluation for the two reasoning benchmarks."""

from __future__ import annotations

import math
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

BASE_FEWSHOT = {"gsm8k_cot": 8}


def _checkpoint(path: Path) -> str:
    path = path.resolve()
    if not (path / "config.json").is_file() or not any(
        (path / name).is_file()
        for name in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    ):
        raise ValueError(
            "Expected a save_pretrained directory with configuration and weights"
        )
    if any(c in str(path) for c in ",=\n"):
        raise ValueError("Invalid checkpoint argument")
    return str(path)


@dataclass(frozen=True)
class Receipt:
    upstream_package: str
    upstream_version: str
    cli_argv: tuple[str, ...]
    raw_output_sha256: str
    yaml_sha256: str | None = None
    artifact_path: Path | None = None
    artifact_sha256: str | None = None


@dataclass(frozen=True)
class Invocation:
    upstream_package: str
    cli_argv: tuple[str, ...]

    def run(self, raw_output: Path) -> Receipt:
        """Keep the complete upstream process log and bind it to the installed version."""
        installed = version(self.upstream_package)
        with raw_output.open("xb") as log:
            subprocess.run(
                self.cli_argv, check=True, stdout=log, stderr=subprocess.STDOUT
            )
        return Receipt(
            self.upstream_package,
            installed,
            self.cli_argv,
            sha256(raw_output.read_bytes()).hexdigest(),
        )


def _budget(is_chat_or_instruct: bool, max_new_tokens: int) -> None:
    if type(is_chat_or_instruct) is not bool:
        raise ValueError("Specify the checkpoint type")
    minimum = 1536
    if type(max_new_tokens) is not int or max_new_tokens < minimum:
        raise ValueError(f"Generation budget requires at least {minimum} tokens")


def lm_eval(
    checkpoint: Path,
    task: str,
    *,
    is_chat_or_instruct: bool,
    num_fewshot: int,
    max_gen_toks: int,
) -> Invocation:
    if task != "gsm8k_cot" or num_fewshot != BASE_FEWSHOT[task]:
        raise ValueError("Expected upstream GSM8K-CoT with eight examples")
    _budget(is_chat_or_instruct, max_gen_toks)
    args: tuple[str, ...] = (
        "lm_eval",
        "run",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={_checkpoint(checkpoint)}",
        "--tasks",
        task,
        "--num_fewshot",
        str(num_fewshot),
        "--gen_kwargs",
        f"max_gen_toks={max_gen_toks}",
    )
    if is_chat_or_instruct:
        # Disable inherited paragraph delimiters and let the model stop at EOS.
        args += ("until=[]", "--apply_chat_template")
    return Invocation("lm_eval", args)


def lighteval(
    checkpoint: Path,
    task: str,
    *,
    backend: str,
    is_chat_or_instruct: bool,
    max_new_tokens: int,
    custom_tasks: Path | None = None,
) -> Invocation:
    """Require suite|task|shots|0 and translate it to LightEval 0.13's task|shots."""
    _budget(is_chat_or_instruct, max_new_tokens)
    spec = re.fullmatch(r"[\w.-]+\|([\w:]+)\|([0-9]+)\|0", task)
    if not spec or spec[1] != "math_500" or backend != "vllm":
        raise ValueError(
            "Expected LightEval suite|task|num_fewshot|0 and a supported backend"
        )
    shots = int(spec[2])
    if shots != (0 if is_chat_or_instruct else 4):
        raise ValueError("Expected four base or zero chat examples")
    model = (
        f"model_name={_checkpoint(checkpoint)},override_chat_template={is_chat_or_instruct},"
        "dtype=bfloat16,gpu_memory_utilization=0.80,max_model_length=4096,max_num_batched_tokens=4096,"
        f"generation_parameters={{max_new_tokens:{max_new_tokens}}}"
    )
    args: tuple[str, ...] = (
        "/opt/math/bin/lighteval",
        backend,
        model,
        f"{spec[1]}|{shots}",
    )
    if custom_tasks is not None:
        if custom_tasks.suffix != ".py" or not custom_tasks.is_file():
            raise ValueError("Expected a LightEval custom task Python file")
        args += ("--custom-tasks", str(custom_tasks.resolve()))
    return Invocation("lighteval", args)


def assert_published_stock_sanity_floor(
    stock_scores_by_task: Mapping[str, float],
    sanity_floors_by_task: Mapping[str, float],
) -> None:
    """Require complete coverage in the same score units before freezing evaluation."""
    if (
        not sanity_floors_by_task
        or stock_scores_by_task.keys() != sanity_floors_by_task.keys()
    ):
        raise RuntimeError(
            "Stock scores and published floors must cover the same tasks"
        )
    for task, floor in sanity_floors_by_task.items():
        score = stock_scores_by_task[task]
        if not math.isfinite(score) or not 0 < floor <= score:
            raise RuntimeError(
                f"{task} stock score {score} failed published floor {floor}"
            )
