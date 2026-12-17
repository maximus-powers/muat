"""Upstream generation, evaluation and merge commands for local checkpoints."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

# Published counts from the upstream task YAML files.
BASE_FEWSHOT = {"gsm8k": 5, "gsm8k_cot": 8, "minerva_math": 4, "mmlu_pro": 5}
LIGHTEVAL_TASKS = {"math_500", "aime24", "aime25", "gpqa:diamond", "zebralogic"}
MERGE_METHODS = {
    "ties",
    "dare_ties",
    "della",
    "model_stock",
    "task_arithmetic",
    "linear",
    "slerp",
}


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


@dataclass(frozen=True)
class Invocation:
    upstream_package: str
    cli_argv: tuple[str, ...]
    yaml_sha256: str | None = None

    def run(self, raw_output: Path) -> Receipt:
        """Keep the complete upstream process log and bind it to the installed version."""
        if self.yaml_sha256 is not None and (
            sha256(Path(self.cli_argv[1]).read_bytes()).hexdigest() != self.yaml_sha256
        ):
            raise RuntimeError("Merge configuration changed after planning")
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
            self.yaml_sha256,
        )


def lm_eval(
    checkpoint: Path,
    task: str,
    *,
    is_chat_or_instruct: bool,
    num_fewshot: int,
    max_gen_toks: int,
    apply_chat_template: bool | None = None,
    stop_strings: Sequence[str] = (),
    scoring: str = "upstream",
) -> Invocation:
    """Use the task's published few-shot count for base checkpoints."""
    if task not in {
        *BASE_FEWSHOT,
        "gsm8k_cot_zeroshot",
        "leaderboard_musr",
        "ifeval",
        "arc_challenge",
        "gpqa_diamond_cot_zeroshot",
    }:
        raise ValueError("Expected an upstream task identifier")
    if scoring != "upstream" or type(is_chat_or_instruct) is not bool:
        raise ValueError("Only upstream scoring is supported")
    if apply_chat_template is None:
        apply_chat_template = is_chat_or_instruct
    if apply_chat_template is not is_chat_or_instruct:
        raise ValueError("Chat template must match checkpoint type")
    if type(num_fewshot) is not int or num_fewshot < int(not is_chat_or_instruct):
        raise ValueError("Base evaluation requires positive few-shot context")
    if not is_chat_or_instruct and BASE_FEWSHOT.get(task) != num_fewshot:
        raise ValueError("Base task requires its positive upstream few-shot default")
    if type(max_gen_toks) is not int or max_gen_toks < (
        1536 if is_chat_or_instruct else 1024
    ):
        raise ValueError("Insufficient generation budget")
    if stop_strings:
        raise ValueError("Only upstream stopping rules are supported")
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
    checkpoint: Path, task: str, *, backend: str, is_chat_or_instruct: bool
) -> Invocation:
    """The installed upstream registry must provide the exact requested task."""
    if (
        type(is_chat_or_instruct) is not bool
        or task not in LIGHTEVAL_TASKS
        or backend not in ("vllm", "accelerate")
    ):
        raise ValueError("Unsupported LightEval task or backend")
    model = f"model_name={_checkpoint(checkpoint)},override_chat_template={is_chat_or_instruct}"
    return Invocation("lighteval", ("lighteval", backend, model, task))


def evalplus(checkpoint: Path, dataset: str) -> Invocation:
    if dataset not in ("humaneval", "mbpp"):
        raise ValueError("Unknown EvalPlus dataset")
    return Invocation(
        "evalplus",
        (
            sys.executable,
            "-m",
            "evalplus.evaluate",
            "--dataset",
            dataset,
            "--model",
            _checkpoint(checkpoint),
            "--backend",
            "vllm",
            "--greedy",
            "--resume=False",
        ),
    )


def livecodebench(
    checkpoint: Path, *, model_name: str, release_version: str
) -> Invocation:
    """Use the original model's upstream style entry with the exported local weights."""
    if (
        not model_name.strip()
        or not release_version.startswith("release_v")
        or not release_version.removeprefix("release_v").isdigit()
    ):
        raise ValueError(
            "Expected a registered model name and pinned benchmark release"
        )
    return Invocation(
        "livecodebench",
        (
            sys.executable,
            "-m",
            "lcb_runner.runner.main",
            "--model",
            model_name,
            "--local_model_path",
            _checkpoint(checkpoint),
            "--scenario",
            "codegeneration",
            "--release_version",
            release_version,
            "--evaluate",
        ),
    )


def bigcodebench(checkpoint: Path, *, is_chat_or_instruct: bool) -> Invocation:
    return Invocation(
        "bigcodebench",
        (
            sys.executable,
            "-m",
            "bigcodebench.evaluate",
            "--split",
            "instruct" if is_chat_or_instruct else "complete",
            "--subset",
            "hard",
            "--model",
            _checkpoint(checkpoint),
            "--backend",
            "vllm",
            "--execution",
            "local",
            "--greedy",
            "--resume=False",
        ),
    )


def mergekit_yaml(
    method: str,
    models: Sequence[Path],
    *,
    base_model: Path | None,
    config: Path,
    output: Path,
) -> Invocation:
    """Write deterministic YAML using its JSON subset and bind its exact bytes."""
    if method not in MERGE_METHODS or len(models) < 2:
        raise ValueError("Expected a supported merge method and at least two inputs")
    paths = [_checkpoint(m) for m in models]
    if len(set(paths)) != len(paths) or output.resolve() in map(Path, paths):
        raise ValueError("Expected distinct inputs and output")
    spec: dict[str, object] = {"merge_method": method, "dtype": "bfloat16"}
    entries: list[dict[str, object]] = [{"model": path} for path in paths]
    if method == "slerp":
        if len(paths) != 2:
            raise ValueError("SLERP needs exactly two models")
        spec.update(base_model=paths[0], parameters={"t": 0.5})
    elif method != "linear":
        if base_model is None:
            raise ValueError("A common base checkpoint is required")
        base = _checkpoint(base_model)
        if base in paths or output.resolve() == Path(base):
            raise ValueError("Base checkpoint must be distinct")
        spec["base_model"] = base
    if method not in ("model_stock", "slerp"):
        for entry in entries:
            parameters = {"weight": 1.0 / len(entries)}
            if method in ("ties", "dare_ties", "della"):
                parameters["density"] = 0.5
            entry["parameters"] = parameters
    spec["models"] = entries
    body = (json.dumps(spec, sort_keys=True, indent=2) + "\n").encode()
    with config.open("xb") as file:
        file.write(body)
    return Invocation(
        "mergekit",
        ("mergekit-yaml", str(config.resolve()), str(output.resolve())),
        sha256(body).hexdigest(),
    )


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
