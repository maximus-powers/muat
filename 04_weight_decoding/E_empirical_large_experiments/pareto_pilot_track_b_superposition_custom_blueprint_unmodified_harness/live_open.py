"""Run the pinned LiveCodeBench library on exact, independently bound open rows."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
import pilot
from pilot.custody import (
    RESOURCES,
    VERSION,
    canonical,
    preflight,
    sha,
    verify_checkpoint,
)
from pilot.replay import read

import spool

COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
DIGEST = "ea05c9f25ff421fa8a1f4e9998185538dab416c6ae5065f4b7c07bb790e0720f"
TASK = "livecodebench"


def subset(study: Path) -> bytes:
    ids = read(study / "split.json")[TASK][TASK]["open"]
    data = live_subset(ids)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("LCB subset drift")
    return data


def live_subset(ids: list[int]) -> bytes:
    from huggingface_hub import hf_hub_download

    spec = read(Path(pilot.__file__).with_name("sources.json"))[TASK]
    rows = []
    for filename in spec["files"]:
        path = hf_hub_download(
            spec["dataset"], filename, revision=spec["revision"], repo_type="dataset"
        )
        with open(path, "rb") as f:
            for line in f:
                row = json.loads(line)
                if "2025-02-01" <= row["contest_date"][:10] <= "2025-05-31":
                    rows.append(row)
    return canonical([rows[i] for i in ids])


def upstream() -> None:
    from lcb_runner.benchmarks import CodeGenerationProblem
    from lcb_runner.evaluation import extract_instance_results
    from lcb_runner.lm_styles import LanguageModelStore
    from lcb_runner.prompts import format_prompt_generation
    from lcb_runner.runner.parser import get_args
    from lcb_runner.runner.runner_utils import build_runner
    from lcb_runner.runner.scenario_router import combine_results, get_metrics

    args = get_args()
    model = LanguageModelStore[args.model]
    data = json.loads(Path(os.environ.get("LCB_SUBSET", "/opt/open.json")).read_bytes())
    problems = sorted(
        [CodeGenerationProblem(**row) for row in data], key=lambda p: p.question_id
    )
    runner = build_runner(args, model)
    outputs = runner.run_main(problems, format_prompt_generation)
    results = combine_results(args.scenario, outputs, model, args.cot_code_execution)
    Path("generations.json").write_bytes(canonical(results))
    metrics = get_metrics(args.scenario, args, problems, results)
    grades = extract_instance_results(metrics[1])
    if len(grades) != 8 or any(len(row) != 1 for row in grades):
        raise ValueError("Incomplete LiveCodeBench grades")
    Path("upstream.json").write_bytes(
        canonical(
            {
                "ids": [p.question_id for p in problems],
                "grades": grades,
                "metrics": metrics,
            }
        )
    )


def evaluate(arm: str, files: dict[str, str], data: bytes | None = None) -> str:
    return spool.emit(live_payload(arm, files, data))


def live_payload(
    arm: str, files: dict[str, str], data: bytes | None
) -> dict[str, bytes]:
    import time

    if (data is None and sha(Path("/opt/open.json")) != DIGEST) or Path(
        "/opt/revision"
    ).read_text().strip() != COMMIT:
        raise ValueError("LiveCodeBench drift")
    start = datetime.now(UTC)
    timer = time.monotonic()
    checkpoint = (
        Path("/cache") / VERSION / ("candidates" if "/" in arm else "sources") / arm
    )
    verify_checkpoint(checkpoint, files)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "lcb_runner").symlink_to(
            "/opt/lcb/lcb_runner", target_is_directory=True
        )
        source = Path("/opt/open.json")
        if data is not None:
            source = root / "reserved.json"
            source.write_bytes(data)
        args = [
            sys.executable,
            "-m",
            "live_open",
            "--model",
            "Qwen/Qwen2.5-7B-Instruct",
            "--local_model_path",
            str(checkpoint),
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
        log = root / "upstream.log"
        with log.open("xb") as out:
            proc = subprocess.run(
                args,
                cwd=root,
                env={**os.environ, "LCB_SUBSET": str(source)},
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if proc.returncode:
            raise RuntimeError(log.read_text(errors="replace")[-3200:])
        result = read(root / "upstream.json")
        items = {
            k: float(value)
            for k, (value,) in zip(result["ids"], result["grades"], strict=True)
        }
        if len(items) != 8 or sum(items.values()) / 8 != result["metrics"][0]["pass@1"]:
            raise ValueError("LCB item drift")
        payload = {
            name: (root / name).read_bytes()
            for name in ("upstream.log", "upstream.json", "generations.json")
        }
        payload["receipt.json"] = canonical(
            {
                "arm": arm,
                "task": TASK,
                "started_utc": start.isoformat(),
                "finished_utc": datetime.now(UTC).isoformat(),
                "gpu_seconds": time.monotonic() - timer,
                "call_id": modal.current_function_call_id(),
                "items": items,
                "score": sum(items.values()) / 8,
                "version": "0.1.0",
                "revision": COMMIT,
                "raw_output_sha256": sha(log),
                "checkpoint_sha256": hashlib.sha256(canonical(files)).hexdigest(),
                "input_subset_sha256": sha(source),
                "logs": {n: sha(root / n) for n in payload},
            }
        )
        return {n: gzip.compress(v, mtime=0) for n, v in payload.items()}


def runtime(study: Path, source: Path | None) -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "build-essential")
        .pip_install(
            "vllm==0.10.2", "transformers==4.55.4", "datasets==3.6.0", "pebble", "attrs"
        )
        .run_commands(
            "git init /opt/lcb && cd /opt/lcb && git fetch --depth=1 https://github.com/LiveCodeBench/LiveCodeBench.git "
            + COMMIT
            + " && git checkout --detach FETCH_HEAD && git rev-parse HEAD >/opt/revision"
        )
        .pip_install("anthropic==0.52.2")
        .env(
            {
                "PYTHONPATH": "/opt/packages:/opt/lcb",
                "HF_HUB_OFFLINE": "1",
                "VLLM_USE_V1": "0",
                "VLLM_NO_USAGE_STATS": "1",
                "OMP_NUM_THREADS": "2",
            }
        )
        .add_local_dir(
            Path(pilot.__file__).parent,
            "/opt/packages/pilot",
            ignore=["**/__pycache__/**"],
        )
        .add_local_file(Path(__file__), "/opt/packages/live_open.py")
    )
    return image if source is None else image.add_local_file(source, "/opt/open.json")


def launch(
    study: Path,
    arms: list[str],
    checkpoints: dict[str, dict[str, str]] | None = None,
    limit: int = 1,
) -> None:
    if not arms:
        return
    if not 1 <= limit <= 8 or any(preflight(study.name).values()):
        raise PermissionError("Nonempty custody")
    vol = modal.Volume.from_name(RESOURCES[study.name][0])
    state = study.parents[2] / ".local_agent_state" / study.name / VERSION / TASK
    state.mkdir(parents=True, exist_ok=True)
    source = state / "open.json"
    if not source.exists():
        source.write_bytes(subset(study))
    if sha(source) != DIGEST:
        raise ValueError("Source drift")
    app = modal.App("pareto-lcb-open")
    with modal.Volume.ephemeral() as scratch:
        fn = app.function(
            image=runtime(study, source).add_local_file(
                Path(spool.__file__), "/opt/packages/spool.py"
            ),
            gpu="L40S" if checkpoints is not None else "L4",
            memory=32768,
            cpu=4,
            max_containers=limit,
            retries=0,
            single_use_containers=True,
            volumes={"/cache": vol.read_only(), "/spool": scratch},
            serialized=True,
            block_network=True,
            restrict_modal_access=True,
            timeout=7200,
            include_source=False,
        )(evaluate)
        with modal.enable_output(), app.run(detach=True):
            calls = {}
            for arm in arms:
                if checkpoints is None:
                    if arm not in ("3B", "7B", "1.5B"):
                        raise ValueError("Unbound stock")
                    files = json.loads(
                        b"".join(vol.read_file(f"{VERSION}/captures/{arm}.json"))
                    )["files"]
                else:
                    files = checkpoints[arm]
                with (state / (arm.replace("/", "-") + ".json")).open("xb") as f:
                    call = fn.spawn(arm, files)
                    f.write(canonical({"fc_id": call.object_id}))
                    f.flush()
                    os.fsync(f.fileno())
                    print(arm, call.object_id, flush=True)
                    calls[arm] = call
            for arm, call in calls.items():
                payload = {
                    n: gzip.decompress(data)
                    for n, data in spool.retrieve(
                        scratch, call.object_id, call.get()
                    ).items()
                }
                row = json.loads(payload["receipt.json"])
                if (
                    row["call_id"] != call.object_id
                    or row["arm"] != arm
                    or any(preflight(study.name).values())
                ):
                    raise PermissionError("Receipt drift")
                with vol.batch_upload() as batch:
                    for name, data in payload.items():
                        if Path(name).name != name:
                            raise ValueError("Artifact path")
                        batch.put_file(
                            io.BytesIO(data),
                            f"/{VERSION}/open/{arm}/{TASK}/{call.object_id}/{name}",
                        )
                print(arm, row["score"], flush=True)


if __name__ == "__main__":
    upstream()
