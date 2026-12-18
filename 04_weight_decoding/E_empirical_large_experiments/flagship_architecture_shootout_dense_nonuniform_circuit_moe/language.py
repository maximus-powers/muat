"""Stage 1 native language and math tasks. Validate each selected document."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

from banks import read
from config_check import verify_config
from upstream import environment, evaluator
from weights import ROOT, digest

METRIC = {
    "leaderboard_bbh": "acc_norm",
    "leaderboard_musr": "acc_norm",
    "mmlu_pro": "exact_match",
    "minerva_math": "math_verify",
    "ifeval": "prompt_level_strict_acc",
}
GROUPS = {
    "likelihood": ("leaderboard_bbh", "leaderboard_musr"),
    "generate": ("mmlu_pro", "minerva_math", "ifeval"),
    "math": ("math_500", "aime24", "aime25"),
}


def checkpoint(arm: str) -> Path:
    if arm in ("3B", "7B"):
        path = ROOT / "weights" / arm
        known = read(f"weights-{arm}.json")
    else:
        path = ROOT / "compiled" / arm
        known = read(f"inventory-{arm}.json")
    if {p.name: digest(p) for p in path.iterdir() if p.is_file()} != known:
        raise ValueError("Checkpoint drift")
    verify_config(ROOT / "weights" / arm.split("-")[0], path)
    return path


def execute(arm: str, group: str) -> None:
    if any(
        (ROOT.parent / name).exists()
        for name in ("approvals", "claims", "locks", "executions", "commitments")
    ):
        raise RuntimeError("Stage 1 only")
    tasks = GROUPS[group]
    package = "lighteval" if group == "math" else "lm_eval"
    if version(package) != ("0.13.0" if group == "math" else "0.4.13"):
        raise RuntimeError("Upstream version changed")
    ids = read("open_ids.json")[package]
    ckpt = checkpoint(arm)
    extra_ram = arm == "7B-moe"
    work = ROOT / "open" / arm / group / uuid4().hex
    work.mkdir(parents=True)
    output = work / "output"
    cmd = []
    if group == "math":
        local = Path("/tmp") / work.name / "model"
        shutil.copytree(ckpt, local, ignore=shutil.ignore_patterns(".cache"))
        cmd = [
            evaluator("lighteval"),
            "vllm",
            (
                f"model_name={local},override_chat_template=True,dtype=bfloat16,max_model_length=4096,max_num_batched_tokens=4096,gpu_memory_utilization={0.94 if extra_ram else 0.85},"
                "generation_parameters={max_new_tokens:2048,temperature:0}"
            ),
            ",".join(t + "_open|0" for t in tasks),
            "--output-dir",
            str(output),
            "--save-details",
            "--custom-tasks",
            str(ROOT / "light_filter.py"),
        ]
        if arm.endswith("-C1024x256"):
            cmd[1] = "accelerate"
            cmd[2] = (
                f"model_name={local},override_chat_template=True,dtype=bfloat16,max_length=4096,batch_size=6,"
                "generation_parameters={max_new_tokens:2048,temperature:0}"
            )
    else:
        samples = {k: v for task in tasks for k, v in ids[task].items()}
        args = f"pretrained={ckpt.resolve()}"
        if group == "generate":
            context = min(
                8192,
                json.loads((ckpt / "config.json").read_text())[
                    "max_position_embeddings"
                ],
            )
            args += f",dtype=bfloat16,max_model_len={context},enforce_eager=True,gpu_memory_utilization={0.94 if extra_ram else 0.80},max_num_seqs={8 if extra_ram else 24}"
            if arm.endswith("-C1024x256"):
                args += ",enable_chunked_prefill=True,max_num_batched_tokens=32"
        cmd = [
            evaluator("lm_eval"),
            "run",
            "--model",
            "hf" if group == "likelihood" else "vllm",
            "--model_args",
            args,
            "--tasks",
            ",".join(sorted(samples)),
            "--apply_chat_template",
            "--gen_kwargs",
            "max_gen_toks=2048",
            "until=[]",
            "--batch_size",
            "1" if group == "likelihood" else "auto",
            "--samples",
            json.dumps(samples),
            "--log_samples",
            "--output_path",
            str(output),
        ]
    log = work / "upstream.log"
    with log.open("xb") as stream:
        result = subprocess.run(
            cmd,
            env=environment(),
            check=False,
            cwd=Path.cwd(),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(log.read_text(errors="replace")[-2500:])
    scores: dict[str, list[float]] = {}
    artifacts = {}
    for task in tasks:
        values = []
        if group == "math":
            import pyarrow.parquet as pq

            (path,) = output.rglob(f"details_*{task}_open*.parquet")
            artifacts[path.name] = digest(path)
            for row in pq.read_table(path).to_pylist():
                metric = row.get("metric", row.get("metrics"))
                (val,) = [v for k, v in metric.items() if k.startswith("pass@k:k=1")]
                values.append(float(val))
        else:
            for name, expected in ids[task].items():
                (path,) = output.rglob(f"samples_{name}_*.jsonl")
                artifacts[path.name] = digest(path)
                records = [json.loads(line) for line in path.read_bytes().splitlines()]
                if sorted(r["doc_id"] for r in records) != expected:
                    raise ValueError("Document mismatch")
                values.extend(
                    float(r[METRIC[task]])
                    for r in sorted(records, key=lambda row: row["doc_id"])
                )
        if len(values) != len(read("split.json")["panels"][task]["open"]) or any(
            v not in (0.0, 1.0) for v in values
        ):
            raise ValueError("Invalid metrics")
        scores[task] = values
    receipt: dict[str, Any] = {
        "arm": arm,
        "group": group,
        "version": version(package),
        "scores": scores,
        "log": digest(log),
        "artifacts": artifacts,
        "command": cmd,
    }
    (work / "receipt.json").write_text(json.dumps(receipt, allow_nan=False))
    print(arm, {t: (sum(v), len(v)) for t, v in scores.items()})


if __name__ == "__main__":
    execute(*sys.argv[1:])
