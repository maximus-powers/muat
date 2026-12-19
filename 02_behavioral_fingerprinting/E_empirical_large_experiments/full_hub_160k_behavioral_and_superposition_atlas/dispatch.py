"""Run pinned jobs on a replication volume with a Modal SDK driver."""

from __future__ import annotations

import json
import queue
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor

import modal


def main(volume_name: str) -> None:
    if not volume_name.startswith("muat-study46-replica-"):
        raise ValueError("replicas only")
    app = modal.App("muat-study46-replication")
    volume = modal.Volume.from_name(volume_name)
    jobs = json.loads(b"".join(volume.read_file("jobs.json")))
    image = (
        modal.Image.debian_slim(python_version="3.11")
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
    pending: queue.Queue[tuple[str, str]] = queue.Queue()
    for script, values in jobs.items():
        if script not in {"live", "masked"}:
            raise ValueError("unexpected worker")
        for name in values:
            pending.put((script, name))

    def worker(parity: bool) -> None:
        sb = modal.Sandbox.create(
            app=app,
            image=image,
            volumes={"/atlas": volume},
            gpu=["L40S", "A100-80GB"],
            cpu=4,
            memory=32768,
            timeout=14400,
            secrets=[
                modal.Secret.from_name("zeno-github-pat"),
                modal.Secret.from_name("zeno-hf-token"),
            ],
        )
        try:
            while True:
                if parity:
                    script, name = "parity", ""
                else:
                    try:
                        script, name = pending.get_nowait()
                    except queue.Empty:
                        return
                dest = f"/atlas/{script}/{name.replace('/', '__')}" + (
                    ".npz" if script == "live" else ".json"
                )
                if script == "live":
                    pin = json.loads(
                        b"".join(
                            volume.read_file(
                                "pins/" + name.replace("/", "__") + ".json"
                            )
                        )
                    )
                    if pin["group"] == 5:
                        dest = dest.replace("/atlas/live/", "/atlas/paired/")
                command = (
                    "exec 2>&1; set -e; cd /atlas/runtime; export PYTHONPATH=/atlas/runtime HF_HOME=/tmp/hf; "
                    "if [ ! -d /tmp/media ]; then mkdir /tmp/media && tar -xf /atlas/media.tar -C /tmp/media; fi; "
                    f"if [ ! -f {shlex.quote(dest)} ]; then python -u {script}.py {shlex.quote(name)}; fi"
                )
                proc = sb.exec("bash", "-lc", command, timeout=3600)
                proc.stdout.read()
                proc.wait()
                if proc.returncode:
                    raise RuntimeError(f"worker failed for {name or script}")
                print(script, name, flush=True)
                if parity:
                    return
        finally:
            sb.terminate()

    with app.run():
        worker(True)
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(worker, [False] * 5))


if __name__ == "__main__":
    main(sys.argv[1])
