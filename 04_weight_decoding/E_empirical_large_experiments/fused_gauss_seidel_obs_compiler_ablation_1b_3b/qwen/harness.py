"""Run upstream commands and read their own aggregate metrics."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_decoding import realistic_harness_contract as contract

Row = dict[str, Any]


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(path: Path) -> dict[str, str]:
    files = {s.name: sha(s) for s in sorted(path.iterdir()) if s.is_file()}
    if (
        not any(k.endswith(".safetensors") for k in files)
        or "tokenizer.json" not in files
    ):
        raise ValueError("Incomplete export")
    return files


def source(info: Row) -> Path:
    from huggingface_hub import snapshot_download

    name, rev = info["model"], info["revision"]
    if len(rev) != 40 or not all(c in "0123456789abcdef" for c in rev):
        raise ValueError("Unpinned snapshot")
    path: Path = (
        Path("/vol/hf_cache/hub")
        / ("models--" + name.replace("/", "--"))
        / "snapshots"
        / rev
    )
    if not path.is_dir():
        path = Path(
            snapshot_download(
                name,
                revision=rev,
                allow_patterns=[
                    "*.safetensors",
                    "*.json",
                    "*.txt",
                    "*.model",
                    "*.jinja",
                ],
            )
        )
    for key, value in info["weights"].items():
        if sha(path / key) != value:
            raise ValueError("Incorrect weight digest")
    return path


def load(path: Path) -> tuple[Any, Any]:
    import torch

    tok = AutoTokenizer.from_pretrained(
        str(path), trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True
    ).eval()
    return model, tok


def export(model: Any, tok: Any, path: Path) -> dict[str, str]:
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    return inventory(path)


def language(
    path: Path, indices: dict[str, list[int]], task: str, chat: bool, root: Path
) -> Row:
    if version("lm_eval") != "0.4.13":
        raise RuntimeError("lm_eval version")
    group = (
        "minerva_math"
        if task.startswith("minerva_math_")
        else "leaderboard_musr"
        if task.startswith("leaderboard_musr_")
        else task
    )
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
    old = os.environ.get("PYTHONPATH")
    try:
        if group == "minerva_math" and Path("/opt/minerva").is_dir():
            os.environ["PYTHONPATH"] = os.pathsep.join(
                filter(None, ["/opt/minerva", old])
            )
        receipt = replace(job, cli_argv=tuple(argv)).run(output / "run.log")
    finally:
        if old is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old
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
        "leaderboard_musr": "acc_norm,none",
    }[group]
    (samples,) = output.rglob("samples*.jsonl")
    if sorted(
        {json.loads(line)["doc_id"] for line in samples.read_text().splitlines()}
    ) != sorted(indices[task]):
        raise RuntimeError("Unexpected benchmark subset")
    from .banks import prompt, records

    pool = records(task)
    for line in samples.read_text().splitlines():
        sample = json.loads(line)
        if prompt(sample["doc"]) != prompt(pool[sample["doc_id"]]):
            raise RuntimeError("Upstream rows changed")
    return {
        "task": task,
        "metric": metric,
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
        if shots:
            # Read the shipped examples as data. Importing the Minerva grader in
            # the LightEval environment would require a conflicting math parser.
            import ast
            from importlib.resources import files

            text = files("lm_eval").joinpath("tasks/minerva_math/utils.py").read_text()
            (sample_function,) = [
                node
                for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef)
                and node.name == "list_fewshot_samples"
            ]
            (returned,) = [
                node.value
                for node in sample_function.body
                if isinstance(node, ast.Return) and node.value is not None
            ]
            demos = ast.literal_eval(returned)
            if len(demos) != shots or {d["problem"] for d in demos} & {
                d["problem"] for d in selected
            }:
                raise RuntimeError("Overlapping or missing demonstrations")
            # Use matching columns in the example and evaluation splits.
            data.write_text(
                "".join(
                    json.dumps({k: d[k] for k in ("problem", "solution")}) + "\n"
                    for d in selected
                )
            )
            (subset / "train.jsonl").write_text(
                "".join(
                    json.dumps({k: d[k] for k in ("problem", "solution")}) + "\n"
                    for d in demos
                )
            )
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
            "--output-dir",
            str(output / "scores"),
        )
        receipt = replace(job, cli_argv=args).run(log)
        (result,) = output.rglob("results_*.json")
        scores = json.loads(result.read_bytes())["results"]
        (values,) = [v for k, v in scores.items() if k.startswith("selected_math_500")]
        (metric,) = [m for m in values if m.startswith("pass@") and "stderr" not in m]
        score = values[metric]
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
        if set(json.loads(result.read_bytes())["eval"]) != {
            s["task_id"] for s in selected
        }:
            raise RuntimeError("Incomplete MBPP")
        metric = "mbpp+ pass@1"
        scores = [
            s.split()[-1]
            for s in log.read_text().splitlines()
            if s.startswith("pass@1:")
        ]
        if len(scores) != 2:
            raise RuntimeError("Missing EvalPlus scores")
        score = float(scores[-1])
    return {
        "task": task,
        "score": score,
        "metric": metric,
        "receipt": asdict(receipt),
        "result_sha256": sha(result),
        "subset_sha256": sha(data),
    }
