"""Run the frozen upstream code generators and graders without network access."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pilot.custody import sha, verify_checkpoint
from pilot.replay import read
from reserved_data import LIVE, STATE, checkpoint, selected


def private_model(
    arm: str, files: dict[str, str], stock: dict[str, str], target: Path
) -> Path:
    source = checkpoint(arm)
    shutil.copytree(source, target)
    verify_checkpoint(target, files)
    for name in ("vocab.json", "merges.txt"):
        if name in files:
            continue
        if files["tokenizer.json"] != stock["tokenizer.json"]:
            raise ValueError("Different tokenizer")
        shutil.copyfile(checkpoint(arm.split("/")[0]) / name, target / name)
        if sha(target / name) != stock[name]:
            raise ValueError("Stock vocabulary drift")
    return target


def grade(task: str, work: Path, model: Path) -> dict[str, Any]:
    import bigcode_open
    import evalplus_open

    data = STATE / "inputs" / task
    ids = [json.loads(line)["task_id"] for line in data.read_bytes().splitlines()]
    hard = task == "bigcodebench"
    if len(ids) != len(selected(task)[task]) or version(
        "bigcodebench" if hard else "evalplus"
    ) != ("0.2.5" if hard else "0.3.1"):
        raise ValueError("Code source or package drift")
    work.mkdir()
    commands = (
        bigcode_open.commands(str(model))
        if hard
        else [
            ("generation.log", ["pilot.generate", str(model), task]),
            (
                "upstream.log",
                [
                    "evalplus.evaluate",
                    "--dataset",
                    task,
                    "--samples",
                    task + ".jsonl",
                    "--parallel",
                    "2",
                ],
            ),
        ]
    )
    for name, command in commands:
        with (work / name).open("xb") as out:
            subprocess.run(
                [sys.executable, "-m", *command],
                cwd=work,
                env={**os.environ, task.upper() + "_OVERRIDE_PATH": str(data)},
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    items = (
        bigcode_open.item_scores(work, ids)
        if hard
        else evalplus_open.item_scores(read(work / (task + "_eval_results.json")), ids)
    )
    return {"items": items, "raw_output_sha256": sha(work / "upstream.log")}


def live(work: Path, model: Path) -> dict[str, Any]:
    from live_open import COMMIT

    if Path("/opt/revision").read_text().strip() != COMMIT:
        raise ValueError("LiveCodeBench revision drift")
    source = STATE / "inputs" / LIVE
    expected = sorted(row["question_id"] for row in json.loads(source.read_bytes()))
    work.mkdir()
    (work / "lcb_runner").symlink_to("/opt/lcb/lcb_runner", target_is_directory=True)
    cmd = [
        sys.executable,
        "-c",
        "from pathlib import Path; from live_open import upstream; upstream(Path("
        + repr(str(source))
        + "))",
        "--model",
        "Qwen/Qwen2.5-7B-Instruct",
        "--local_model_path",
        str(model),
        "--scenario",
        "codegeneration",
        "--release_version",
        "release_v6",
        "--max_tokens",
        "2048",
        "--temperature",
        "0",
        "--n",
        "1",
        "--stop",
        "<|im_end|>",
        "--num_process_evaluate",
        "2",
        "--evaluate",
    ]
    with (work / "upstream.log").open("xb") as out:
        subprocess.run(cmd, cwd=work, stdout=out, stderr=subprocess.STDOUT, check=True)
    result = read(work / "upstream.json")
    values = {
        k: float(v) for k, (v,) in zip(result["ids"], result["grades"], strict=True)
    }
    if (
        sorted(values) != expected
        or len(values) != len(selected(LIVE)[LIVE])
        or sum(values.values()) / len(values) != result["metrics"][0]["pass@1"]
    ):
        raise ValueError("Unexpected LiveCodeBench grades")
    return {"items": values, "raw_output_sha256": sha(work / "upstream.log")}
