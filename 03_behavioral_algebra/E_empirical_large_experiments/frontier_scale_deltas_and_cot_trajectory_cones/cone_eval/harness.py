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

from . import contract

Row = dict[str, Any]


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(path: Path) -> dict[str, str]:
    if path.is_symlink() or any(p.is_symlink() for p in path.iterdir()):
        raise ValueError("Linked checkpoint")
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
    group = task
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
    receipt = replace(job, cli_argv=tuple(argv)).run(output / "run.log")
    return read_language(output, indices, task, group, asdict(receipt))


def verify_samples(rows: list[Row], indices: list[int]) -> None:
    # GSM8K-CoT logs one record per document for each upstream extractor.
    expected = sorted(
        (key, i) for key in ("strict-match", "flexible-extract") for i in indices
    )
    if sorted((r["filter"], r["doc_id"]) for r in rows) != expected:
        raise RuntimeError("Unexpected benchmark subset")


def read_language(
    output: Path, indices: dict[str, list[int]], task: str, group: str, receipt: Row
) -> Row:
    (result,) = output.rglob("results*.json")
    raw = json.loads(result.read_bytes())
    metric = "exact_match,flexible-extract"
    (samples,) = output.rglob("samples*.jsonl")
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    verify_samples(rows, indices[task])
    from .banks import prompt, records

    pool = records(task)
    for sample in rows:
        if prompt(sample["doc"]) != prompt(pool[sample["doc_id"]]):
            raise RuntimeError("Upstream rows changed")
    return {
        "task": task,
        "metric": metric,
        "score": raw["results"][task][metric],
        "receipt": receipt,
        "result_sha256": sha(result),
        "samples_sha256": sha(samples),
        "samples": len(indices[task]),
        "indices": indices[task],
    }


def evaluate(
    path: Path, task: str, indices: dict[str, list[int]], chat: bool, root: Path
) -> Row:
    if task == "gsm8k_cot":
        return language(path, indices, task, chat, root)
    # LightEval joins its sample cache to the model name. An absolute
    # checkpoint path would put new files inside the immutable export.
    import shutil
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as scratch:
        local = Path(scratch) / "exports" / path.parent.name / path.name
        expected = inventory(path)
        local.mkdir(parents=True)
        for name in expected:
            shutil.copyfile(path / name, local / name)
        if inventory(local) != expected:
            raise ValueError("Changed scratch checkpoint")
        row = math_score(local, task, indices, chat, root)
        row["source"] = str(path)
        return row


def math_score(
    path: Path, task: str, indices: dict[str, list[int]], chat: bool, root: Path
) -> Row:
    from .banks import records

    output = root / task
    output.mkdir(parents=True, exist_ok=False)
    subset = output / "subset"
    subset.mkdir()
    data = subset / "test.jsonl"
    pool = records(task)
    selected = [pool[i] for i in indices[task]]
    data.write_text("".join(json.dumps(row) + "\n" for row in selected))
    log = output / "run.log"
    if task != "math_500":
        raise ValueError("Unexpected task")
    from importlib.metadata import distributions

    installed = {
        d.name: d.version
        for d in distributions(path=["/opt/math/lib/python3.12/site-packages"])
    }
    if installed.get("lighteval") != "0.13.0" or installed.get("vllm") != "0.10.1.1":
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
            if isinstance(node, ast.FunctionDef) and node.name == "list_fewshot_samples"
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
        backend="vllm",
        is_chat_or_instruct=chat,
        max_new_tokens=1536,
        custom_tasks=Path(__file__).with_name("math_subset.py"),
    )
    args = (
        *job.cli_argv[:2],
        job.cli_argv[2],
        f"selected_math_500|{shots}",
        *job.cli_argv[4:],
        "--save-details",
        "--output-dir",
        str(output / "scores"),
    )
    receipt = replace(job, cli_argv=args).run(log)
    (result,) = output.rglob("results_*.json")
    scores = json.loads(result.read_bytes())["results"]
    (values,) = [v for k, v in scores.items() if k.startswith("selected_math_500")]
    (metric,) = [m for m in values if m.startswith("pass@") and "stderr" not in m]
    score = values[metric]
    import pyarrow.parquet as pq

    (details,) = output.rglob("details_*.parquet")
    docs = [r["doc"] for r in pq.read_table(details, columns=["doc"]).to_pylist()]
    verify_math_samples(docs, selected, shots)
    samples = len(docs)
    return {
        "task": task,
        "score": score,
        "metric": metric,
        "receipt": asdict(receipt),
        "result_sha256": sha(result),
        "subset_sha256": sha(data),
        "vllm": installed["vllm"],
        "indices": indices[task],
        "samples": samples,
        "samples_sha256": sha(details),
    }


def verify_math_samples(docs: list[Row], selected: list[Row], shots: int) -> None:
    """Validate upstream item coverage and demonstrations without grading answers."""
    if len(docs) != len(selected) or any(
        len(doc["fewshot_samples"] or []) != shots for doc in docs
    ):
        raise RuntimeError("Incomplete MATH-500 details")
    queries = [doc["query"] for doc in docs]
    for item in sorted(selected, key=lambda row: len(row["problem"]), reverse=True):
        for i, query in enumerate(queries):
            if query.endswith(item["problem"]):
                queries.pop(i)
                break
        else:
            raise RuntimeError("Unexpected MATH-500 problem")


def verify_output(row: Row, root: Path, chat: bool) -> None:
    """Check persisted upstream evidence after the volume has been reloaded."""
    import pyarrow.parquet as pq

    task = row["task"]
    args = row["receipt"]["cli_argv"]
    flag = "--output_path" if task == "gsm8k_cot" else "--output-dir"
    output = Path(args[args.index(flag) + 1]).parent
    if not output.resolve().is_relative_to(root.resolve()) or output.name != task:
        raise ValueError("Unexpected output directory")
    (result,) = output.rglob("results*.json")
    if task == "gsm8k_cot":
        (samples,) = output.rglob("samples*.jsonl")
        verify_samples(
            [json.loads(line) for line in samples.read_text().splitlines()],
            row["indices"],
        )
        score = json.loads(result.read_bytes())["results"][task][row["metric"]]
    else:
        (samples,) = output.rglob("details_*.parquet")
        data = output / "subset/test.jsonl"
        if sha(data) != row["subset_sha256"]:
            raise ValueError("Changed problem subset")
        docs = [r["doc"] for r in pq.read_table(samples, columns=["doc"]).to_pylist()]
        verify_math_samples(
            docs,
            [json.loads(line) for line in data.read_text().splitlines()],
            0 if chat else 4,
        )
        (score,) = [
            v[row["metric"]]
            for k, v in json.loads(result.read_bytes())["results"].items()
            if k.startswith("selected_math_500")
        ]
    if (
        sha(result) != row["result_sha256"]
        or sha(samples) != row["samples_sha256"]
        or sha(output / "run.log") != row["receipt"]["raw_output_sha256"]
        or score != row["score"]
    ):
        raise ValueError("Changed upstream evidence")
