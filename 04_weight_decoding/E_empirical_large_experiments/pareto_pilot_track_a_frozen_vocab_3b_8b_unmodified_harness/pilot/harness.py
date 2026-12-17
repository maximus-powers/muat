"""Use upstream task definitions, chat rendering, extraction and metrics."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from contextlib import chdir
from dataclasses import replace
from importlib.metadata import distribution, version
from pathlib import Path

from weight_decoding import realistic_harness_contract as upstream

from .panel import END, SOURCES, START

PINS = {
    "lm_eval": "0.4.13",
    "lighteval": "0.13.0",
    "evalplus": "0.3.1",
    "livecodebench": "0.1.0",
    "bigcodebench": "0.2.5",
    "mergekit": "0.1.5",
}
LCB_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
TASKS = frozenset(json.loads(SOURCES.read_text()))
SHOTS = {
    "leaderboard_bbh": 3,
    "mmlu_pro": 5,
    "minerva_math": 4,
    "leaderboard_musr": 0,
    "ifeval": 0,
}


def plan(model: Path, task: str, output: Path) -> upstream.Invocation:
    if task not in TASKS:
        raise ValueError("Unregistered evaluation")
    if task in SHOTS:
        if task == "leaderboard_bbh":
            if (
                not (model / "config.json").is_file()
                or not any(model.glob("*.safetensors"))
                or any(c in str(model.resolve()) for c in ",=\n")
            ):
                raise ValueError("Invalid BBH checkpoint")
            return upstream.Invocation(
                "lm_eval",
                (
                    "lm_eval",
                    "run",
                    "--model",
                    "hf",
                    "--model_args",
                    f"pretrained={model.resolve()}",
                    "--tasks",
                    task,
                    "--num_fewshot",
                    "3",
                    "--gen_kwargs",
                    "max_gen_toks=2048",
                    "until=[]",
                    "--apply_chat_template",
                    "--log_samples",
                    "--output_path",
                    str(output),
                ),
            )
        op = upstream.lm_eval(
            model,
            task,
            is_chat_or_instruct=True,
            num_fewshot=SHOTS[task],
            max_gen_toks=2048,
        )
        return replace(
            op, cli_argv=(*op.cli_argv, "--log_samples", "--output_path", str(output))
        )
    if task in upstream.LIGHTEVAL_TASKS:
        op = upstream.lighteval(
            model,
            f"lighteval|{task}|0|0",
            backend="accelerate",
            is_chat_or_instruct=True,
            max_new_tokens=2048,
        )
        argv = list(op.cli_argv)
        argv[2] = "batch_size=1,dtype=bfloat16,max_length=4096," + argv[2]
        return replace(
            op, cli_argv=(*argv, "--output-dir", str(output), "--save-details")
        )
    if task in ("humaneval", "mbpp"):
        op = upstream.evalplus(
            model,
            task,
            output_root=output,
            is_chat_or_instruct=True,
            max_new_tokens=2048,
        )
        # The upstream vLLM backend fixes the entire context at 2048 tokens.
        # Generate with the public HF decoder so the prompt consumes no answer budget.
        return replace(
            op,
            cli_argv=(
                sys.executable,
                "-m",
                "evalplus.evaluate",
                "--dataset",
                task,
                "--samples",
                task + ".jsonl",
            ),
            output_root=None,
        )
    if task == "bigcodebench":
        return upstream.bigcodebench(
            model, is_chat_or_instruct=True, max_new_tokens=2048, output_root=output
        )
    if task != "livecodebench":
        raise ValueError(task)
    op = upstream.livecodebench(
        model,
        model_name="Qwen/Qwen2.5-7B-Instruct",
        release_version="release_v6",
        output_root=output,
        is_chat_or_instruct=True,
        max_new_tokens=2048,
    )
    return replace(
        op,
        cli_argv=(
            *op.cli_argv,
            "--start_date",
            START,
            "--end_date",
            END,
            "--temperature",
            "0",
            "--n",
            "1",
            "--stop",
            "<|im_end|>",
        ),
    )


def execute(op: upstream.Invocation, raw: Path) -> upstream.Receipt:
    package = op.upstream_package
    if version(package) != PINS[package]:
        raise ValueError("Upstream distribution drift")
    if package == "livecodebench":
        direct = json.loads(distribution(package).read_text("direct_url.json") or "{}")
        if direct.get("vcs_info", {}).get("commit_id") != LCB_COMMIT:
            raise ValueError("Unpinned LiveCodeBench")
    return op.run(raw)


def evaluate(model: Path, task: str, raw: Path) -> upstream.Receipt:
    """Run in a fresh working directory on a network-isolated scoring worker."""
    model, raw = model.resolve(), raw.resolve()
    # Upstream LiveCodeBench derives both output and cache paths from model style.
    # Isolate the entire working directory even for equal checkpoint basenames.
    arm = hashlib.sha256(str(model).encode()).hexdigest()
    work = raw.parent / arm / task
    work.mkdir(parents=True, exist_ok=False)
    op = plan(model, task, work / "output")
    with chdir(work):
        if op.upstream_package == "evalplus":
            generate = upstream.Invocation(
                "evalplus", (sys.executable, "-m", "pilot.generate", str(model), task)
            )
            execute(generate, raw.with_suffix(".generation.log"))
        result = execute(op, raw)
        if op.upstream_package == "lm_eval":
            logs = sorted((work / "output").rglob("samples_*.jsonl"))
            if not logs or (task == "leaderboard_bbh" and len(logs) != 24):
                raise ValueError("Missing upstream samples")
            payload = {
                p.name: [json.loads(line) for line in p.read_bytes().splitlines()]
                for p in logs
            }
            if len(payload) != len(logs) or not all(payload.values()):
                raise ValueError("Empty or duplicate upstream samples")
            artifact = work / "samples.json"
            artifact.write_text(json.dumps(payload, allow_nan=False))
            result = replace(
                result,
                artifact_path=artifact,
                artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            )
        if op.upstream_package == "evalplus":
            path = work / (task + "_eval_results.json")
            if (
                path.is_symlink()
                or not path.is_file()
                or not json.loads(path.read_bytes())
            ):
                raise ValueError("Missing original EvalPlus result")
            result = replace(
                result,
                artifact_path=path,
                artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        return result


def merge(
    study: Path, root: Path, size: str, method: str, work: Path
) -> upstream.Receipt:
    if method not in upstream.MERGE_METHODS or size not in ("1.5B", "3B", "7B"):
        raise ValueError("Unknown full-model comparison")
    models = root / "sources"
    config = work / (method + ".yaml")
    target = root / "candidates" / size / method
    if target.exists():
        raise FileExistsError(target)
    op = upstream.mergekit_yaml(
        method,
        [
            models / ("code-" + size),
            models / (("reason-" if size == "3B" else "math-") + size),
        ],
        base_model=models / size,
        config=config,
        output=target,
    )
    # Modal exposes a volume through a symlink. Normalize only that mount.
    pinned = (study / "mergekit" / size / config.name).read_bytes()
    resolved = pinned.replace(
        b'"/cache/', b'"' + str(Path("/cache").resolve()).encode() + b"/"
    )
    if config.read_bytes() != resolved:
        raise ValueError("Unbound merge configuration")
    return execute(
        replace(op, cli_argv=(*op.cli_argv, "--cuda")), work / (method + ".log")
    )


def stock_sanity(scores: dict[str, float], published_floors: dict[str, float]) -> None:
    if scores.keys() != TASKS or not all(
        math.isfinite(x) and 0 < x <= 1 for x in scores.values()
    ):
        raise RuntimeError("Missing or collapsed stock task")
    upstream.assert_published_stock_sanity_floor(scores, published_floors)
