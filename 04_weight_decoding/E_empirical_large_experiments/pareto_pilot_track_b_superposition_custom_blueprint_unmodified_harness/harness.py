"""Local split adapters for the unchanged EleutherAI CLI and task definitions."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from panel import digest

PROSE = [
    "The station master checked the timetable beside the window. A small crowd gathered by the platform as the morning train arrived.",
    "Clouds drifted over the hills while the orchard workers packed the last of the apples into wooden crates.",
    "Several shelves in the library were empty because the books had been moved to a quiet reading room across the hall.",
    "On the northern coast, the crew spent the afternoon repairing the sail and checking the ropes before the tide turned.",
]


def guards(model_dir: Path, prose: list[str]) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=False, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), trust_remote_code=False, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    ids = tokenizer(prose, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode():
        labels = ids.input_ids.masked_fill(ids.attention_mask == 0, -100)
        labels[torch.arange(len(prose)), ids.attention_mask.argmax(1)] = -100
        loss = model(**ids, labels=labels).loss.item()
        output = model.generate(
            **ids,
            max_new_tokens=256,
            min_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )[:, -256:].tolist()
    repeats = [253 - len({tuple(row[i : i + 4]) for i in range(253)}) for row in output]
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "ppl": math.exp(loss),
        "repeated": repeats,
        "rollout_digest": digest(output),
    }


def evaluate(
    model_dir: Path, cfg: dict[str, Any], panel: dict[str, Any], prose: list[str]
) -> dict[str, Any]:
    import lm_eval
    import yaml

    root = Path(lm_eval.__file__).parent / "tasks"
    scores = {}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        # Native Qwen defaults to 2048 new tokens, which overrides the
        # harness max_length. Share tensors and set the same cap for all arms.
        local = path / "model"
        local.mkdir()
        for file in model_dir.iterdir():
            if file.name == "generation_config.json":
                generation = json.loads(file.read_text())
                generation["max_new_tokens"] = cfg["generation_limit"]
                (local / file.name).write_text(json.dumps(generation))
            else:
                (local / file.name).symlink_to(file)
        model_dir = local
        out = path / "output"
        names = []
        for task, items in panel.items():
            name = "pilot_" + task
            names.append(name)
            data = path / (name + ".jsonl")
            data.write_text("".join(json.dumps(row) + "\n" for row in items))
            settings = {
                "include": str(root / cfg["tasks"][task][3]),
                "task": name,
                "dataset_path": "json",
                "dataset_name": None,
                "dataset_kwargs": {"data_files": {"test": str(data)}},
                "test_split": "test",
                "training_split": None,
                "validation_split": None,
                "fewshot_split": None,
                "num_fewshot": 0,
            }
            (path / (name + ".yaml")).write_text(yaml.safe_dump(settings))
        cmd = [
            sys.executable,
            "-m",
            "lm_eval",
            "run",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={model_dir},trust_remote_code=False,dtype=bfloat16",
            "--tasks",
            *names,
            "--include_path",
            str(path),
            "--batch_size",
            "4",
            "--gen_kwargs",
            f"max_gen_toks={cfg['generation_limit']},do_sample=False",
            "--confirm_run_unsafe_code",
            "--log_samples",
            "--output_path",
            str(out),
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=900, check=False
        )
        if result.returncode:
            raise RuntimeError((result.stdout + result.stderr)[-3500:])
        results = json.loads(next(out.rglob("results_*.json")).read_text())["results"]
        for task, items in panel.items():
            name = "pilot_" + task
            key = cfg["tasks"][task][4]
            metric, flt = key.split(",")
            logs = [
                json.loads(line)
                for line in next(out.rglob("samples_" + name + "_*.jsonl"))
                .read_text()
                .splitlines()
            ]
            logs = sorted(
                (row for row in logs if row["filter"] == flt), key=lambda r: r["doc_id"]
            )
            values = [row[metric] for row in logs]
            if (
                [row["doc_id"] for row in logs] != list(range(len(items)))
                or any(v not in (0, 1) for v in values)
                or not math.isclose(sum(values) / len(items), results[name][key])
            ):
                raise ValueError((name, values, results[name]))
            scores[task] = list(map(int, values))
        return dict(**guards(model_dir, prose), scores=scores, panel=digest(panel))
