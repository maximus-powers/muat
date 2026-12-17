"""Upstream generation, evaluation and merge commands for local checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

# Base shot counts are fixed except for MuSR, where three is the minimum.
BASE_FEWSHOT = {
    "gsm8k": 5,
    "gsm8k_cot": 8,
    "minerva_math": 4,
    "mmlu_pro": 5,
    "leaderboard_musr": 3,
    "musr": 3,
}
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
    artifact_path: Path | None = None
    artifact_sha256: str | None = None


def _empty_root(root: Path) -> None:
    if root.is_symlink() or (
        root.exists() and (not root.is_dir() or any(root.iterdir()))
    ):
        raise ValueError("Expected an empty per-invocation output root")


def _result(root: Path, package: str) -> tuple[Path, str]:
    pattern = "*_eval.json" if package == "livecodebench" else "*_eval_results.json"
    results = list(root.rglob(pattern))
    if len(results) != 1 or not results[0].is_file() or results[0].is_symlink():
        raise RuntimeError("Expected exactly one evaluation JSON artifact")
    data = results[0].read_bytes()
    result = json.loads(data)
    if not isinstance(result, (dict, list)) or not result:
        raise ValueError("Invalid evaluation JSON artifact")
    return results[0], sha256(data).hexdigest()


@dataclass(frozen=True)
class Invocation:
    upstream_package: str
    cli_argv: tuple[str, ...]
    yaml_sha256: str | None = None
    output_root: Path | None = None

    def run(self, raw_output: Path) -> Receipt:
        """Keep the complete upstream process log and bind it to the installed version."""
        if self.yaml_sha256 is not None and (
            sha256(Path(self.cli_argv[1]).read_bytes()).hexdigest() != self.yaml_sha256
        ):
            raise RuntimeError("Merge configuration changed after planning")
        root = self.output_root
        if root is not None:
            _empty_root(root.parent)
            if raw_output.resolve().is_relative_to(root.parent):
                raise ValueError("Keep the process log outside the evaluation root")
        installed = version(self.upstream_package)
        if root is not None:
            # Exclusive creation also excludes concurrent runs of this checkpoint.
            root.mkdir(parents=True)
        with raw_output.open("xb") as log:
            subprocess.run(
                self.cli_argv, check=True, stdout=log, stderr=subprocess.STDOUT
            )
        artifact, digest = (
            (None, None) if root is None else _result(root, self.upstream_package)
        )
        return Receipt(
            self.upstream_package,
            installed,
            self.cli_argv,
            sha256(raw_output.read_bytes()).hexdigest(),
            self.yaml_sha256,
            artifact,
            digest,
        )


def _budget(is_chat_or_instruct: bool, max_new_tokens: int) -> None:
    if type(is_chat_or_instruct) is not bool:
        raise ValueError("Specify the checkpoint type")
    minimum = 1536 if is_chat_or_instruct else 1024
    if type(max_new_tokens) is not int or max_new_tokens < minimum:
        raise ValueError(f"Generation budget requires at least {minimum} tokens")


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
    """Enforce task-specific few-shot counts for base checkpoints."""
    if task not in {
        *BASE_FEWSHOT,
        "gsm8k_cot_zeroshot",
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
    required = BASE_FEWSHOT.get(task)
    if not is_chat_or_instruct and (
        required is None
        or (
            num_fewshot < required
            if task in {"musr", "leaderboard_musr"}
            else num_fewshot != required
        )
    ):
        raise ValueError("Base task requires its positive upstream few-shot default")
    _budget(is_chat_or_instruct, max_gen_toks)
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
    if "zebralogic" in task.casefold() and custom_tasks is None:
        raise ValueError(
            "LightEval 0.13 lacks zebralogic. Register a custom task file, "
            "use lm_eval leaderboard_musr or use verified upstream ZeroEval"
        )
    spec = re.fullmatch(r"[\w.-]+\|([\w:]+)\|([0-9]+)\|0", task)
    if (
        not spec
        or spec[1] not in LIGHTEVAL_TASKS
        or backend not in ("vllm", "accelerate")
    ):
        raise ValueError(
            "Expected LightEval suite|task|num_fewshot|0 and a supported backend"
        )
    shots = int(spec[2])
    if not is_chat_or_instruct and shots == 0:
        raise ValueError("Base evaluation requires positive few-shot context")
    model = (
        f"model_name={_checkpoint(checkpoint)},override_chat_template={is_chat_or_instruct},"
        f"generation_parameters={{max_new_tokens:{max_new_tokens}}}"
    )
    args: tuple[str, ...] = ("lighteval", backend, model, f"{spec[1]}|{shots}")
    if custom_tasks is not None:
        if custom_tasks.suffix != ".py" or not custom_tasks.is_file():
            raise ValueError("Expected a LightEval custom task Python file")
        args += ("--custom-tasks", str(custom_tasks.resolve()))
    return Invocation("lighteval", args)


def _code_paths(checkpoint: Path, output_root: Path) -> tuple[str, Path]:
    model = _checkpoint(checkpoint)
    _empty_root(output_root)
    # Use the entire canonical checkpoint path, including its run directory.
    return model, output_root.resolve() / sha256(model.encode()).hexdigest()


_ADAPTER = (sys.executable, "-m", "weight_decoding.realistic_harness_contract")


def evalplus(
    checkpoint: Path,
    dataset: str,
    *,
    output_root: Path,
    is_chat_or_instruct: bool,
    max_new_tokens: int,
) -> Invocation:
    _budget(is_chat_or_instruct, max_new_tokens)
    if dataset not in ("humaneval", "mbpp"):
        raise ValueError("Unknown EvalPlus dataset")
    model, root = _code_paths(checkpoint, output_root)
    return Invocation(
        "evalplus",
        (
            *_ADAPTER,
            "evalplus",
            "--dataset",
            dataset,
            "--model",
            model,
            "--backend",
            "vllm",
            "--greedy",
            "--root",
            str(root),
            "--max_new_tokens",
            str(max_new_tokens),
        ),
        output_root=root,
    )


def _checkpoint_digest(directory: Path) -> str:
    """Hash sorted relative filenames and fixed-width binary file digests."""
    files = sorted(
        path
        for path in directory.rglob("*")
        if (
            path.suffix in {".safetensors", ".bin", ".pt", ".json"}
            or path.name.startswith("tokenizer")
        )
        and path.is_file()
    )
    if not files:
        raise ValueError("No checkpoint or configuration files found")
    digest = sha256()
    for path in files:
        content = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(chunk)
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        digest.update(content.digest())
    return digest.hexdigest()


def livecodebench(
    checkpoint: Path | str,
    *,
    model_name: str,
    release_version: str,
    output_root: Path,
    is_chat_or_instruct: bool,
    max_new_tokens: int,
    checkpoint_sha256: str | None = None,
    revision: str | None = None,
) -> Invocation:
    """Keep the registered prompt style and bind output to checkpoint contents."""
    _budget(is_chat_or_instruct, max_new_tokens)
    if not model_name.strip() or not re.fullmatch(r"release_v[0-9]+", release_version):
        raise ValueError(
            "Expected a registered model name and pinned benchmark release"
        )
    _empty_root(output_root)
    if checkpoint_sha256 is not None and not re.fullmatch(
        "[a-fA-F0-9]{64}", checkpoint_sha256
    ):
        raise ValueError("Expected a checkpoint SHA-256 digest")
    digest = checkpoint_sha256.lower() if checkpoint_sha256 else None
    if revision is not None:
        if not re.fullmatch("[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", revision):
            raise ValueError("Expected a commit SHA or content SHA-256 revision")
        revision = revision.lower()
        if len(revision) == 64:
            if digest and digest != revision:
                raise ValueError("Checkpoint SHA-256 mismatch")
            digest, revision = revision, None
    path = Path(checkpoint)
    if path.is_dir():
        model = str(path.resolve())
        computed = _checkpoint_digest(path)
        if digest and digest != computed:
            raise ValueError("Checkpoint SHA-256 mismatch")
        digest = computed
    elif (
        path.exists()
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", str(checkpoint))
        or not (revision or digest)
    ):
        raise ValueError(
            "Expected a local checkpoint directory or pinned remote org/repo"
        )
    else:
        model = str(checkpoint)
    identity = json.dumps([model, digest, revision]).encode()
    root = output_root.resolve() / sha256(identity).hexdigest()
    return Invocation(
        "livecodebench",
        (
            *_ADAPTER,
            "livecodebench",
            "--model",
            model_name,
            "--local_model_path",
            model,
            *(("--checkpoint_sha256", digest) if digest else ()),
            *(("--revision", revision) if revision else ()),
            "--scenario",
            "codegeneration",
            "--release_version",
            release_version,
            "--max_tokens",
            str(max_new_tokens),
            "--evaluate",
            "--custom_output_path",
            str(root),
            "--model_repr",
            root.name,
        ),
        output_root=root,
    )


def _run_adapter() -> None:
    """Translate options missing from the upstream parsers in a fresh process."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="harness", required=True)
    plus = commands.add_parser("evalplus", allow_abbrev=False)
    plus.add_argument("--max_new_tokens", type=int, required=True)
    live = commands.add_parser("livecodebench", allow_abbrev=False)
    live.add_argument("--custom_output_path", required=True)
    live.add_argument("--model_repr", required=True)
    live.add_argument("--model", required=True)
    live.add_argument("--local_model_path", required=True)
    live.add_argument("--checkpoint_sha256")
    live.add_argument("--revision")
    args, remaining = parser.parse_known_args()
    if args.harness == "evalplus":
        # EvalPlus 0.3.1 exposes this setting on the decoder only.
        sys.argv[1:] = remaining
        provider = vars(import_module("evalplus.provider.vllm"))
        provider["VllmDecoder"] = partial(
            provider["VllmDecoder"], max_new_tokens=args.max_new_tokens
        )
        import_module("evalplus.evaluate").main()
    else:
        # LiveCodeBench writes relative to cwd using the registered model_repr.
        path = Path(args.local_model_path)
        if not path.is_absolute():
            path = Path(
                import_module("huggingface_hub").snapshot_download(
                    repo_id=args.local_model_path, revision=args.revision
                )
            )
        if (
            args.checkpoint_sha256
            and _checkpoint_digest(path) != args.checkpoint_sha256
        ):
            raise ValueError("Checkpoint SHA-256 mismatch")
        sys.argv[1:] = [
            "--model",
            args.model,
            "--local_model_path",
            str(path),
            *remaining,
        ]
        store = import_module("lcb_runner.lm_styles").LanguageModelStore
        store[args.model].model_repr = args.model_repr
        os.chdir(args.custom_output_path)
        import_module("lcb_runner.runner.main").main()


def bigcodebench(
    checkpoint: Path,
    *,
    is_chat_or_instruct: bool,
    max_new_tokens: int,
    output_root: Path,
) -> Invocation:
    """An empty root makes the default resume safe even on the first generation."""
    _budget(is_chat_or_instruct, max_new_tokens)
    model, root = _code_paths(checkpoint, output_root)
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
            model,
            "--backend",
            "vllm",
            "--execution",
            "local",
            "--greedy",
            "--root",
            str(root),
            "--max_new_tokens",
            str(max_new_tokens),
        ),
        output_root=root,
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


if __name__ == "__main__":
    _run_adapter()
