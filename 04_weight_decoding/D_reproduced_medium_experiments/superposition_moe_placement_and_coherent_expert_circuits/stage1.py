"""Detached development jobs. Use a prepared study bundle on the dedicated volume."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

VOLUME_KEY = "MUAT_CIRCUIT_VOLUME"
PACKAGES = [
    "vllm==0.13.0",
    "lighteval==0.13.0",
    "transformers==4.57.6",
    "lm_eval[ifeval]==0.4.13",
    "evalplus==0.3.1",
    "datasets==4.4.2",
    "xxhash==3.5.0",
    "numpy<2.3",
    "scipy",
    "nltk",
    "langdetect",
    "immutabledict",
    "modal==1.7.0",
]


def runtime(python_version: str = "3.11") -> modal.Image:
    return (
        modal.Image.debian_slim(python_version=python_version)
        .apt_install("build-essential", "git", "libnuma1", "libgl1", "libglib2.0-0")
        .uv_pip_install(*PACKAGES)
        .run_commands("python -m nltk.downloader punkt_tab punkt")
        .env(
            {
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "4",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "HF_DATASETS_OFFLINE": "1",
            }
        )
    )


def prepare() -> None:
    subprocess.run(["tar", "xf", "/cache/verified-source.tar"], check=True)
    subprocess.run(
        [
            "python",
            "-m",
            "pip",
            "install",
            "--no-deps",
            *map(str, Path("/cache/verified-wheels").glob("behavioral*.whl")),
            "-e",
            "04_weight_decoding/weight-decoding",
        ],
        check=True,
    )
    subprocess.run(["tar", "xf", "/cache/native.tar"], check=True)


def run_open(arm: str, controls: tuple[str, ...]) -> str:
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    if (
        arm not in ("1.5B", "3B")
        and not (Path("/cache/selection") / f"{arm}.json").is_file()
    ):
        subprocess.run(["python", "diagnose.py", arm], check=True, env=env)
    subprocess.run(["python", "harness.py", arm, *controls], check=True, env=env)
    return arm


def launch(arms: list[str]) -> None:
    volume = modal.Volume.from_name(os.environ[VOLUME_KEY])
    image = runtime()
    app = modal.App("muat-circuit-open")
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Pass unique checkpoints")

    @app.function(
        serialized=True,
        image=image,
        volumes={"/cache": volume},
        gpu=["L40S", "L4"],
        nonpreemptible=False,
        retries=0,
        single_use_containers=True,
        max_containers=5,
        cpu=4,
        memory=32768,
        timeout=14400,
    )
    def gpu_job(keys: list[str]) -> list[str]:
        prepare()
        done = []
        for arm in keys:
            volume.reload()
            controls = tuple(
                control
                for control in ("sink", "fixed", "random")
                if not (
                    Path("/cache/comparisons") / f"{arm}-{control}" / "retention.json"
                ).exists()
            )
            if controls:
                done.append(run_open(arm, controls))
                volume.commit()
        return done

    # Inference stays in a separate process for each checkpoint.
    batch = 1 if any(key in ("1.5B", "3B") for key in arms) else 5
    with app.run(detach=True):
        handles = [
            gpu_job.spawn(arms[i : i + batch]) for i in range(0, len(arms), batch)
        ]
        print(json.dumps([h.object_id for h in handles]), flush=True)
        for handle in handles:
            print(handle.get(), flush=True)


def plus(arms: list[str]) -> None:
    from remote import grade

    volume = modal.Volume.from_name(os.environ[VOLUME_KEY])
    image = runtime()
    app = modal.App("muat-circuit-code")
    isolated = app.function(
        image=image,
        block_network=True,
        nonpreemptible=True,
        retries=0,
        single_use_containers=True,
        cpu=4,
        memory=12288,
        timeout=1800,
        max_containers=12,
    )(grade)

    @app.function(
        image=image,
        volumes={"/cache": volume},
        serialized=True,
        retries=0,
        single_use_containers=True,
        timeout=3600,
        max_containers=12,
    )
    def submit(arm: str, suite: str) -> Any:
        volume.reload()
        group = "open" if arm in ("1.5B", "3B") else "comparisons"
        dest = Path("/cache") / group / arm / f"{suite}-eval.json"
        if dest.is_file():
            return None
        subprocess.run(["tar", "xf", "/cache/grade.tar"], check=True)
        subprocess.run([sys.executable, "plus.py", arm, suite], check=True)
        job = isolated.spawn(
            suite,
            gzip.compress(Path("problems.jsonl").read_bytes()),
            Path("samples.jsonl").read_bytes(),
        )
        outcome = gzip.decompress(job.get())
        with dest.open("xb") as handle:
            handle.write(outcome)
        volume.commit()
        return job.object_id

    with app.run(detach=True):
        handles = [
            submit.spawn(arm, suite) for arm in arms for suite in ("humaneval", "mbpp")
        ]
        print(json.dumps([h.object_id for h in handles]), flush=True)
        for handle in handles:
            print(handle.get(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("open", "grade"))
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    (launch if args.phase == "open" else plus)(args.arms)
