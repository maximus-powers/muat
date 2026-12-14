"""Modal dispatch only. The pinned source and inputs are staged on yoneda-pilot."""

import modal

app = modal.App("yoneda-gate-one")
volume = modal.Volume.from_name("yoneda-pilot")
lock = modal.Dict.from_name("yoneda-gate-one-launch", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(
        "transformers==4.51.3",
        "peft==0.15.2",
        "accelerate==1.6.0",
        "sentencepiece",
        "soundfile",
        "numpy==1.26.4",
        "pillow",
        "scipy",
        "huggingface_hub==0.36.0",
        "requests",
    )
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": "/pilot/src",
        }
    )
)


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=3300,
    retries=0,
    max_containers=1,
    volumes={"/pilot": volume},
)
def run_once(digest: str):
    import os
    import subprocess

    if not lock.put(digest, "started", skip_if_exists=True):
        raise RuntimeError("This registration was already started")
    try:
        subprocess.run(
            ["python", "-u", "run.py"],
            cwd="/pilot/src",
            env=dict(os.environ, PREREG_SHA=digest),
            check=True,
            timeout=3180,
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main(digest: str):
    run_once.remote(digest)
