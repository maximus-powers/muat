"""Detached development jobs and a synthetic recovery exercise on a new volume."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

VOLUME = "muat-study45-flagship-shootout-vol"


def images(*, offline: bool = True) -> dict[str, Any]:
    from offline_assets import OFFLINE

    result = {
        "image": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "libgomp1")
        .uv_pip_install(
            "torch==2.8.0",
            "transformers==4.57.6",
            "accelerate==1.10.1",
            "scipy",
            "numpy<2.4",
            "sentencepiece",
            "protobuf",
            "safetensors",
            "huggingface-hub==0.36.0",
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4",
                "TOKENIZERS_PARALLELISM": "false",
            }
        ),
        "lm": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python vllm==0.10.1.1 transformers==4.55.4 datasets==4.8.5 lm-eval[hf,ifeval,math]==0.4.13 xxhash==3.5.0 scipy more-itertools"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "0",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "light": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python vllm==0.10.1.1 transformers==4.55.4 datasets==4.8.5 lighteval==0.13.0 xxhash==3.5.0 scipy more-itertools"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "0",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "merge": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python mergekit==0.1.5 torch==2.8.0"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "0",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "live": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python vllm==0.10.2 transformers==4.55.4 datasets==3.6.0 pebble attrs anthropic==0.52.2 && git init /opt/lcb && cd /opt/lcb && git fetch --depth=1 https://github.com/LiveCodeBench/LiveCodeBench.git 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 && git checkout --detach FETCH_HEAD && git rev-parse HEAD >/opt/revision"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "0",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "fast": modal.Image.debian_slim(python_version="3.13")
        .apt_install(
            "git",
            "build-essential",
            "libgomp1",
            "procps",
            "zip",
            "unzip",
            "fonts-dejavu-core",
            "tesseract-ocr",
            "libsndfile1",
        )
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python appdirs fire multipledispatch pqdm tempdir termcolor tqdm tree-sitter==0.24.0 tree-sitter-python==0.23.6 wget transformers==4.57.6 datasets==4.4.1 gradio-client==1.13.3 e2b==1.11.1 numpy==2.2.6 rich accelerate==1.12.0 vllm==0.14.1 stop-sequencer scipy==1.15.3 scikit-learn==1.6.1 seaborn matplotlib==3.10.3 pandas==2.2.3 flask flask-login flask-wtf wtforms wordcloud psutil Faker==37.4.0 beautifulsoup4==4.13.4 lxml==5.4.0 python-docx==1.2.0 pyquery==2.0.1 pycryptodome==3.23.0 cryptography==45.0.5 rsa==4.9.1 chardet==5.2.0 Flask-Mail==0.10.0 Levenshtein==0.27.1 geopandas==1.1.1 shapely==2.1.1 gensim==4.4.0 nltk==3.9.2 librosa==0.11.0 soundfile==0.13.1 opencv-python-headless openpyxl==3.1.5 xlwt==1.3.0 pytesseract==0.3.13 statsmodels==0.14.5 tensorflow-cpu==2.20.0 && uv pip install --python /opt/upstream/bin/python --no-deps bigcodebench==0.2.5 evalplus==0.3.1"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "1",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "large_lm": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python vllm==0.20.0 transformers==4.57.6 datasets==4.8.5 lm-eval[hf,ifeval,math]==0.4.13 xxhash==3.5.0 scipy more-itertools"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "1",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "large_light": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python vllm==0.14.1 transformers==4.57.6 datasets==4.8.5 lighteval==0.13.0 xxhash==3.5.0 scipy more-itertools"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "1",
                "HF_HUB_DISABLE_XET": "1",
            }
        )
        .env({"VLLM_FUSED_MOE_CHUNK_SIZE": "32"}),
        "large_live": modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "build-essential", "libgomp1")
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python vllm==0.20.0 transformers==4.57.6 datasets==3.6.0 pebble attrs anthropic==0.71.0 && git init /opt/lcb && cd /opt/lcb && git fetch --depth=1 https://github.com/LiveCodeBench/LiveCodeBench.git 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 && git checkout --detach FETCH_HEAD && git rev-parse HEAD >/opt/revision"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "1",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "large_fast": modal.Image.debian_slim(python_version="3.13")
        .apt_install(
            "git",
            "build-essential",
            "libgomp1",
            "procps",
            "zip",
            "unzip",
            "fonts-dejavu-core",
            "tesseract-ocr",
            "libsndfile1",
        )
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python appdirs fire multipledispatch pqdm tempdir termcolor tqdm tree-sitter==0.24.0 tree-sitter-python==0.23.6 wget transformers==4.57.6 datasets==4.4.1 gradio-client==1.13.3 e2b==1.11.1 numpy==2.2.6 rich accelerate==1.12.0 vllm==0.20.0 stop-sequencer scipy==1.15.3 scikit-learn==1.6.1 seaborn matplotlib==3.10.3 pandas==2.2.3 flask flask-login flask-wtf wtforms wordcloud psutil Faker==37.4.0 beautifulsoup4==4.13.4 lxml==5.4.0 python-docx==1.2.0 pyquery==2.0.1 pycryptodome==3.23.0 cryptography==45.0.5 rsa==4.9.1 chardet==5.2.0 Flask-Mail==0.10.0 Levenshtein==0.27.1 geopandas==1.1.1 shapely==2.1.1 gensim==4.4.0 nltk==3.9.2 librosa==0.11.0 soundfile==0.13.1 opencv-python-headless openpyxl==3.1.5 xlwt==1.3.0 pytesseract==0.3.13 statsmodels==0.14.5 tensorflow-cpu==2.20.0 && uv pip install --python /opt/upstream/bin/python --no-deps bigcodebench==0.2.5 evalplus==0.3.1"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "1",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
        "code": modal.Image.debian_slim(python_version="3.13")
        .apt_install(
            "git",
            "build-essential",
            "libgomp1",
            "procps",
            "zip",
            "unzip",
            "fonts-dejavu-core",
            "tesseract-ocr",
            "libsndfile1",
        )
        .pip_install("uv")
        .run_commands(
            "uv venv --python 3.12 /opt/upstream && uv pip install --python /opt/upstream/bin/python appdirs fire multipledispatch pqdm tempdir termcolor tqdm tree-sitter==0.24.0 tree-sitter-python==0.23.6 wget transformers==4.57.3 datasets==4.4.1 gradio-client==1.13.3 e2b==1.11.1 numpy==2.2.6 rich accelerate==1.12.0 torch==2.8.0 stop-sequencer scipy==1.15.3 scikit-learn==1.6.1 seaborn matplotlib==3.10.3 pandas==2.2.3 flask flask-login flask-wtf wtforms wordcloud psutil Faker==37.4.0 beautifulsoup4==4.13.4 lxml==5.4.0 python-docx==1.2.0 pyquery==2.0.1 pycryptodome==3.23.0 cryptography==45.0.5 rsa==4.9.1 chardet==5.2.0 Flask-Mail==0.10.0 Levenshtein==0.27.1 geopandas==1.1.1 shapely==2.1.1 gensim==4.4.0 nltk==3.9.2 librosa==0.11.0 soundfile==0.13.1 opencv-python-headless==4.12.0.88 openpyxl==3.1.5 xlwt==1.3.0 pytesseract==0.3.13 statsmodels==0.14.5 tensorflow-cpu==2.20.0 && uv pip install --python /opt/upstream/bin/python --no-deps bigcodebench==0.2.5 evalplus==0.3.1"
        )
        .env(
            {
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "VLLM_USE_V1": "0",
                "HF_HUB_DISABLE_XET": "1",
            }
        ),
    }
    if offline:
        script = Path(__file__).with_name("offline_assets.py").read_text()
        for name in result.keys() - {"image", "merge"}:
            result[name] = (
                result[name]
                .run_commands(
                    "/opt/upstream/bin/python - <<'PYTHON'\n" + script + "\nPYTHON"
                )
                .env(OFFLINE)
            )
    return result


def smoke() -> None:
    app = modal.App("muat-architecture-synthetic-recovery")
    source = modal.Volume.from_name(VOLUME).read_only()
    image = images()["image"]
    for name in ("custody.py", "score_frozen.py"):
        image = image.add_local_file(
            Path(__file__).with_name(name), "/exercise/" + name
        )
    with modal.Volume.ephemeral() as spool:

        @app.function(
            image=image,
            serialized=True,
            include_source=False,
            retries=0,
            nonpreemptible=True,
            timeout=3600,
            volumes={"/cache": source},
            scaledown_window=5,
        )
        def fake(key: str, identity: str) -> dict[str, Any]:
            import sys

            sys.path[:0] = ["/exercise", "/cache/lib"]
            from custody import synthetic_result

            return synthetic_result(key, identity)

        @app.function(
            image=image,
            serialized=True,
            include_source=False,
            retries=0,
            nonpreemptible=True,
            timeout=14400,
            volumes={"/cache": source, "/spool": spool},
        )
        def run() -> list[str]:
            import sys
            from pathlib import Path

            sys.path[:0] = ["/exercise", "/cache/lib"]
            from custody import exercise, from_id

            return exercise(Path("/spool"), spool, fake, from_id)

        with app.run(detach=True):
            call = run.spawn()
            print(app.app_id, call.object_id, flush=True)
            print(call.get())


def open_panel(group: str, arms: list[str]) -> None:
    from score_frozen import ARMS

    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Expected distinct registered checkpoints")
    offline = group in ("batch", "livecodebench")
    which = {
        "batch": "fast",
        "livecodebench": "live",
        "generate": "lm",
        "likelihood": "lm",
        "math": "light",
        "retention": "fast",
    }[group]
    if group != "likelihood":
        large = [a for a in arms if a.endswith("-C1024x256")]
        if large and len(large) != len(arms):
            open_panel(group, large)
            open_panel(group, [a for a in arms if a not in large])
            return
        if large:
            which = "large_" + which
    app = modal.App("muat-architecture-development")
    vol = modal.Volume.from_name(VOLUME)
    options: dict[str, Any] = {
        "volumes": {"/cache": vol.read_only() if offline else vol}
    }
    if offline:
        options.update(
            block_network=True, restrict_modal_access=True, single_use_containers=True
        )
    else:
        options.update(secrets=[modal.Secret.from_name("zeno-hf-token")])

    @app.function(
        image=images(offline=offline)[which],
        gpu="L40S",
        nonpreemptible=False,
        serialized=True,
        include_source=False,
        timeout=7200,
        retries=0,
        cpu=6,
        memory=32768,
        scaledown_window=5,
        **options,
    )
    def evaluate(arm: str) -> bytes:
        import os
        import tempfile

        root = Path("/cache/stage1")
        if list((root / "open" / arm / group).glob("*/receipt.json")):
            raise ValueError("Refusing duplicate evaluation")
        if group in ("batch", "livecodebench"):
            script = "batch_code.py" if group == "batch" else "code_tasks.py"
            args = [script, group, arm]
        else:
            args = (
                ["retention.py", arm]
                if group == "retention"
                else ["language.py", arm, group]
            )
        with tempfile.TemporaryDirectory() as work:
            env = {
                **os.environ,
                "PATH": "/opt/upstream/bin:" + os.environ["PATH"],
                "PYTHONPATH": "/cache/stage1:/cache/lib:/opt/lcb",
            }
            if offline:
                env.update(
                    HF_HUB_OFFLINE="1", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1"
                )
            p = subprocess.run(
                ["/opt/upstream/bin/python", str(root / args[0]), *args[1:]],
                env=env,
                cwd=work,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if p.returncode:
                raise RuntimeError(p.stdout[-900:].decode(errors="replace"))
            if offline:
                path = Path(work) / "receipt.json"
                if path.is_symlink() or path.stat().st_size > 16384:
                    raise ValueError("Invalid receipt")
                return path.read_bytes()
            vol.commit()
            return b""

    @app.function(
        volumes={"/cache": vol},
        nonpreemptible=True,
        timeout=7200,
        retries=0,
        serialized=True,
        include_source=False,
    )
    def save(arm: str, call_id: str) -> None:
        import json

        import modal

        data = modal.FunctionCall.from_id(call_id).get()
        if json.loads(data)["arm"] != arm:
            raise ValueError("Wrong checkpoint")
        dest = Path("/cache/stage1/open") / arm / group / call_id
        dest.mkdir(parents=True)
        (dest / "receipt.json").write_bytes(data)
        vol.commit()

    with app.run(detach=True):
        calls = {arm: evaluate.spawn(arm) for arm in arms}
        print(app.app_id, {k: c.object_id for k, c in calls.items()}, flush=True)
        jobs = (
            [save.spawn(a, c.object_id) for a, c in calls.items()]
            if offline
            else list(calls.values())
        )
        for job in jobs:
            job.get()


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        smoke()
    else:
        open_panel(sys.argv[1], sys.argv[2:])
