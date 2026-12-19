"""Run from an authorized Modal SDK client with the prepared volume."""

from __future__ import annotations
import sys
from typing import Any
from metrics import SEEDS
import modal

app = modal.App("muat-study49-development")
vol = modal.Volume.from_name("muat-study49-omnimodal-160k-hypernet-vol")
atlas = modal.Volume.from_name("muat-study46-omnimodal-160k-atlas-vol")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("espeak-ng", "libsndfile1", "fonts-dejavu-core", "libglib2.0-0")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==4.57.3",
        "accelerate==1.12.0",
        "safetensors==0.7.0",
        "huggingface-hub==0.36.0",
        "numpy==2.2.6",
        "scipy==1.15.3",
        "pillow==11.3.0",
        "requests==2.32.5",
        "sentencepiece==0.2.1",
        "protobuf",
        "librosa==0.11.0",
        "einops",
        "aiohttp",
    )
    .env(
        {
            "HF_HUB_DISABLE_XET": "1",
            "OMP_NUM_THREADS": "3",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }
    )
)


def worker(task: list[str]) -> Any:
    import os
    import subprocess

    vol.reload()
    env = dict(
        os.environ,
        PYTHONPATH="/out/runtime:/out/runtime/packages",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    p = subprocess.run(
        ["python", "-u", *task],
        cwd="/out/runtime",
        env=env,
        capture_output=True,
        text=True,
    )
    vol.commit()
    return task, p.returncode, p.stdout[-600:], p.stderr[-1200:] if p.returncode else ""


def launch(phase: str) -> None:
    jobs: dict[str, list[list[str]]] = {
        "screen": [["bank.py"]],
        "probe": [["probe.py", str(i)] for i in range(51)],
        "train": [["learn.py", str(i), str(s)] for s in SEEDS for i in range(6)]
        + [["learn.py", "6", "49"]],
        "behavior": [["behavior.py", str(i)] for i in (35, 48)],
        "vault": [["vault.py", "upload"]],
    }
    spec: dict[str, Any] = dict(
        image=image,
        serialized=True,
        include_source=False,
        volumes={"/out": vol, "/atlas": atlas.read_only()},
        cpu=4,
        memory=32768,
        timeout=2700,
        scaledown_window=10,
    )
    if phase != "train":
        spec["secrets"] = [modal.Secret.from_name("zeno-hf-token")]
    if phase != "vault":
        spec["gpu"] = ["L40S", "L4"]
    if phase == "behavior":
        spec["image"] = image.pip_install("pyarrow==21.0.0")
    spec["max_containers"] = min(20, len(jobs[phase]))
    function = app.function(**spec)(worker)
    with modal.enable_output(), app.run(detach=True):
        failures = []
        for task, code, out, err in function.map(jobs[phase], order_outputs=False):
            print(task, code, out, err, flush=True)
            if code:
                failures.append(task)
        if failures:
            raise RuntimeError(failures)


if __name__ == "__main__":
    launch(sys.argv[1])
