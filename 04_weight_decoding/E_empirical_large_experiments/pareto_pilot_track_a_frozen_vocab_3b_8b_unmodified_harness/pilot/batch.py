"""Group eligible upstream tasks per private checkpoint copy."""

from __future__ import annotations

from pathlib import Path

import modal

PINS = {"lm_eval": "0.4.13", "lighteval": "0.13.0"}


def runtime(study: Path, runner: str) -> modal.Image:
    im = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential")
        .pip_install(
            "vllm==0.10.1.1",
            "transformers==4.55.4",
            "datasets==4.8.5",
            "lm-eval[hf,ifeval,math]==" + PINS["lm_eval"]
            if runner == "lm_eval"
            else "lighteval==" + PINS["lighteval"],
            "xxhash==3.5.0",
            "scipy",
        )
        .pip_install("more-itertools")
        .env(
            {
                "PYTHONPATH": "/opt/packages",
                "HF_HOME": "/tmp/hf",
                "HF_HUB_DISABLE_XET": "1",
                "VLLM_USE_V1": "0",
                "OMP_NUM_THREADS": "2",
                "TOKENIZERS_PARALLELISM": "false",
                "VLLM_NO_USAGE_STATS": "1",
            }
        )
    )
    return im.add_local_dir(
        study / "pilot", "/opt/packages/pilot", ignore=["**/__pycache__/**"]
    )


def selected(task: str) -> dict[str, list[int]]:
    from .replay import read

    rows = read(Path(__file__).with_name("split.json"))[task]
    return {k: sorted(v["open"]) for k, v in rows.items() if v["open"]}


def lm_group(
    study: str, arm: str, tasks: list[str], files: dict[str, str]
) -> dict[str, float]:
    import hashlib
    import json
    import shutil
    import subprocess
    from datetime import UTC, datetime
    from importlib.metadata import version
    from tempfile import TemporaryDirectory

    from huggingface_hub import HfApi

    from .custody import (
        RESOURCES,
        VERSION,
        canonical,
        preflight,
        sha,
        verify_checkpoint,
    )
    from .paired import sample_items
    from .replay import read

    if (
        not tasks
        or len(tasks) != len(set(tasks))
        or not set(tasks)
        <= {"mmlu_pro", "minerva_math", "leaderboard_bbh", "leaderboard_musr", "ifeval"}
    ):
        raise ValueError("Unknown LM tasks")
    # Avoid materializing the full vocabulary for every prompt token in vLLM.
    likelihood = [t for t in tasks if t in ("leaderboard_bbh", "leaderboard_musr")]
    generation = [t for t in tasks if t not in likelihood]
    if likelihood and generation:
        return {
            **lm_group(study, arm, likelihood, files),
            **lm_group(study, arm, generation, files),
        }
    if version("lm_eval") != PINS["lm_eval"] or any(preflight(study).values()):
        raise PermissionError("Runner or custody drift")
    volume = modal.Volume.from_name(RESOURCES[study][0])
    volume.reload()
    path = Path("/cache") / VERSION
    ckpt = path / ("candidates" if "/" in arm else "sources") / arm
    verify_checkpoint(ckpt, files)
    # The upstream 7B linear export inherits a 4096-token context from its donor.
    context = min(8192, int(read(ckpt / "config.json")["max_position_embeddings"]))
    if context <= 2048:
        raise ValueError("Checkpoint context cannot accommodate the generation budget")
    specs = read(Path(__file__).with_name("sources.json"))
    ids = {}
    for task in tasks:
        if HfApi().dataset_info(specs[task]["dataset"]).sha != specs[task]["revision"]:
            raise ValueError("Dataset drift")
        ids.update(selected(task))
    call = modal.current_function_call_id()
    if not call:
        raise ValueError("Detached call required")
    scores = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        log = work / "upstream.log"
        # The original tasks provide their own shot counts (BBH 3, Minerva 4, MMLU-Pro 5).
        cmd = [
            "lm_eval",
            "run",
            "--model",
            "hf" if likelihood else "vllm",
            "--model_args",
            f"pretrained={ckpt.resolve()}"
            if likelihood
            else f"pretrained={ckpt.resolve()},dtype=bfloat16,max_model_len={context},enforce_eager=True,gpu_memory_utilization=0.8,max_num_seqs=32",
            "--tasks",
            ",".join(sorted(ids)),
            "--apply_chat_template",
            "--gen_kwargs",
            "max_gen_toks=2048",
            "until=[]",
            "--batch_size",
            "4" if likelihood else "auto",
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
            dest = path / "open" / arm / task / call
            dest.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(log, dest / log.name)
            logs = {}
            hashes = {}
            for sub, indices in selected(task).items():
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
        volume.commit()
    return scores
