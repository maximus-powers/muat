"""Group upstream LM tasks with space for expanded prompt log probabilities."""

from __future__ import annotations

from pathlib import Path

import modal
import pilot
from pilot.batch import PINS, selected


def lm_group(
    study: str, arm: str, tasks: list[str], files: dict[str, str]
) -> dict[str, float]:
    # Avoid materializing all vocabulary logits for long multiple-choice prompts
    # in the generation engine. Commit each upstream run independently.
    scores = {}
    for backend in ("vllm", "hf"):
        section = [
            t for t in tasks if t.startswith("leaderboard_") == (backend == "hf")
        ]
        if section:
            scores.update(score_group(study, arm, section, files, backend))
    return scores


def score_group(
    study: str, arm: str, tasks: list[str], files: dict[str, str], backend: str
) -> dict[str, float]:
    from pilot.custody import RESOURCES, VERSION, preflight

    if any(preflight(study).values()):
        raise PermissionError("Nonempty development custody")
    volume = modal.Volume.from_name(RESOURCES[study][0])
    volume.reload()
    path = Path("/cache") / VERSION
    ckpt = path / ("candidates" if "/" in arm else "sources") / arm
    scores = run_lm(
        arm, ckpt, files, backend, {t: selected(t) for t in tasks}, path / "open" / arm
    )
    volume.commit()
    return scores


def run_lm(
    arm: str,
    ckpt: Path,
    files: dict[str, str],
    backend: str,
    selection: dict[str, dict[str, list[int]]],
    output: Path,
) -> dict[str, float]:
    import hashlib
    import json
    import shutil
    import subprocess
    from datetime import UTC, datetime
    from importlib.metadata import version
    from tempfile import TemporaryDirectory

    from huggingface_hub import HfApi
    from pilot.custody import (
        canonical,
        sha,
        verify_checkpoint,
    )
    from pilot.paired import sample_items
    from pilot.replay import read

    tasks = list(selection)
    if (
        not tasks
        or len(tasks) != len(set(tasks))
        or not set(tasks)
        <= {"mmlu_pro", "minerva_math", "leaderboard_bbh", "leaderboard_musr", "ifeval"}
    ):
        raise ValueError("Unknown LM tasks")
    if (
        version("lm_eval") != PINS["lm_eval"]
        or version("datasets") != "4.8.5"
        or any(
            ("hf" if t.startswith("leaderboard_") else "vllm") != backend for t in tasks
        )
    ):
        raise ValueError("LM runner drift")
    verify_checkpoint(ckpt, files)
    specs = read(Path(pilot.__file__).with_name("sources.json"))
    ids = {}
    for task in tasks:
        if HfApi().dataset_info(specs[task]["dataset"]).sha != specs[task]["revision"]:
            raise ValueError("Dataset drift")
        ids.update(selection[task])
    call = modal.current_function_call_id()
    if not call:
        raise ValueError("Detached call required")
    scores = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        log = work / "upstream.log"
        # The original tasks provide their own shot counts (BBH 3, Minerva 4, MMLU-Pro 5).
        model = f"pretrained={ckpt.resolve()}"
        if backend == "vllm":
            model += ",dtype=bfloat16,max_model_len=8192,enforce_eager=True,gpu_memory_utilization=0.8,max_num_seqs=32"
        cmd = [
            "lm_eval",
            "run",
            "--model",
            backend,
            "--model_args",
            model,
            "--tasks",
            *sorted(ids),
            "--apply_chat_template",
            "--gen_kwargs",
            "max_gen_toks=2048",
            "until=[]",
            "--batch_size",
            "auto" if backend == "vllm" else "4",
            "--samples",
            json.dumps(ids),
            "--log_samples",
            "--output_path",
            str(work / "output"),
        ]
        start = datetime.now(UTC)
        with log.open("xb") as out:
            run = subprocess.run(
                cmd, cwd=work, stdout=out, stderr=subprocess.STDOUT, check=False
            )
        if run.returncode:
            raise RuntimeError(log.read_text(errors="replace")[-2500:])
        finish = datetime.now(UTC)
        paths = sorted((work / "output").rglob("samples_*.jsonl"))
        if len(paths) != len(ids):
            raise ValueError("Missing sample logs")
        for task in tasks:
            dest = output / task / call
            dest.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(log, dest / log.name)
            logs = {}
            hashes = {}
            for sub, indices in selection[task].items():
                (file,) = [
                    f for f in paths if f.name.startswith("samples_" + sub + "_")
                ]
                rows = [json.loads(line) for line in file.read_bytes().splitlines()]
                if sorted(r["doc_id"] for r in rows) != indices:
                    raise ValueError("Unpaired LM rows")
                logs[file.name] = rows
                hashes[file.name] = sha(file)
                shutil.copyfile(file, dest / file.name)
            items = sample_items(task, logs)
            scores[task] = sum(items.values()) / len(items)
            row = {
                "arm": arm,
                "task": task,
                "score": scores[task],
                "items": items,
                "call_id": call,
                "started_utc": start.isoformat(),
                "finished_utc": finish.isoformat(),
                "version": version("lm_eval"),
                "logs": hashes,
                "raw_output_sha256": sha(log),
                "checkpoint_sha256": hashlib.sha256(canonical(files)).hexdigest(),
                "command": cmd,
            }
            (dest / "receipt.json").write_bytes(canonical(row))
    verify_checkpoint(ckpt, files)
    return scores
