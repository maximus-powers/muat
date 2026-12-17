"""BigCodeBench-Hard with the public HF decoder and isolated local evaluation."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
import pilot
from pilot.custody import canonical
from pilot.replay import read

SOURCES = Path(pilot.__file__).with_name("sources.json")

DIGEST = "367a30e282db54b91c60d0817fb9f446e688293571ef0d3745e4e815908d52a9"


def subset() -> bytes:
    data = hard_subset(list(range(1, 9)))
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Hard split drift")
    return data


def hard_subset(indices: list[int]) -> bytes:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    spec = read(SOURCES)["bigcodebench"]
    path = hf_hub_download(
        spec["dataset"],
        spec["files"][0],
        revision=spec["revision"],
        repo_type="dataset",
    )
    rows = pq.read_table(path).take(indices).to_pylist()
    return b"".join(map(canonical, rows))


def image() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(
            "git", "build-essential", "procps", "zip", "unzip", "fonts-dejavu-core"
        )
        .pip_install("bigcodebench==0.2.5", extra_options="--no-deps")
        .pip_install(
            "appdirs",
            "fire",
            "multipledispatch",
            "pqdm",
            "tempdir",
            "termcolor",
            "tqdm",
            "tree-sitter==0.24.0",
            "tree-sitter-python==0.23.6",
            "wget",
            "transformers==4.57.3",
            "datasets==4.4.1",
            "gradio-client==1.13.3",
            "e2b==1.11.1",
            "numpy==2.2.6",
            "rich",
            "accelerate==1.12.0",
            "torch==2.8.0",
            "stop-sequencer",
            "scipy==1.15.3",
            "scikit-learn==1.6.1",
            "seaborn",
            "matplotlib==3.10.3",
            "pandas==2.2.3",
            "flask",
            "flask-login",
            "flask-wtf",
            "wtforms",
            "wordcloud",
            "psutil",
        )
        .pip_install("evalplus==0.3.1", extra_options="--no-deps")
        # Canonical Hard solutions and tests import these even without a model.
        .apt_install("tesseract-ocr", "libsndfile1")
        .pip_install(
            "Faker==37.4.0",
            "beautifulsoup4==4.13.4",
            "lxml==5.4.0",
            "python-docx==1.2.0",
            "pyquery==2.0.1",
            "pycryptodome==3.23.0",
            "cryptography==45.0.5",
            "rsa==4.9.1",
            "chardet==5.2.0",
            "Flask-Mail==0.10.0",
            "Levenshtein==0.27.1",
            "geopandas==1.1.1",
            "shapely==2.1.1",
            "gensim==4.4.0",
            "nltk==3.9.2",
            "librosa==0.11.0",
            "soundfile==0.13.1",
            "opencv-python-headless==4.12.0.88",
            "openpyxl==3.1.5",
            "xlwt==1.3.0",
            "pytesseract==0.3.13",
            "statsmodels==0.14.5",
            "tensorflow-cpu==2.20.0",
            "numpy==2.2.6",
        )
        .env(
            {
                "PYTHONPATH": "/opt/packages",
                "HF_HUB_OFFLINE": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MPLBACKEND": "Agg",
            }
        )
        .add_local_dir(
            SOURCES.parent, "/opt/packages/pilot", ignore=["**/__pycache__/**"]
        )
        .add_local_file(Path(__file__), "/opt/packages/bigcode_open.py")
    )


def generate(model: str) -> None:
    from bigcodebench.generate import codegen
    from bigcodebench.provider.hf import HuggingFaceDecoder

    decoder = HuggingFaceDecoder(
        name=model,
        dataset="bigcodebench",
        subset="hard",
        split="instruct",
        temperature=0.0,
        max_new_tokens=2048,
        instruction_prefix="Please provide a self-contained Python script that solves the following problem in a markdown code block:",
        response_prefix="Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
    )
    codegen(
        decoder,
        "bigcodebench.jsonl",
        "instruct",
        "hard",
        greedy=True,
        n_samples=1,
        batch_size=4,
        resume=False,
    )


def commands(model: str) -> list[tuple[str, list[str]]]:
    return [
        ("generation.log", ["bigcode_open", model]),
        (
            "upstream.log",
            [
                "bigcodebench.evaluate",
                "--split",
                "instruct",
                "--subset",
                "hard",
                "--execution",
                "local",
                "--samples",
                "bigcodebench.jsonl",
                "--parallel",
                "2",
            ],
        ),
    ]


def check(data: bytes) -> str:
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "subset.jsonl"
        path.write_bytes(data)
        result = subprocess.run(
            [sys.executable, "-m", *commands("")[1][1], "--check_gt_only"],
            cwd=tmp,
            env={**os.environ, "BIGCODEBENCH_OVERRIDE_PATH": str(path)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )
        return result.stdout.decode(errors="replace")[-4500:]


def item_scores(work: Path, ids: list[str]) -> dict[str, float]:
    report = read(work / "bigcodebench_pass_at_k.json")
    rows = read(work / "bigcodebench_eval_results.json")["eval"]
    if (
        set(rows) != set(ids)
        or len(rows) != len(ids)
        or report["gt_pass_rate"] != 1
        or report["failed_tasks"]
    ):
        raise ValueError("Missing result or failing BigCodeBench reference")
    items = {}
    for key in ids:
        (row,) = rows[key]
        if row["task_id"] != key or row["status"] not in {"pass", "fail", "timeout"}:
            raise ValueError("Invalid BigCodeBench result")
        items[key] = float(row["status"] == "pass")
    if not items or not math.isclose(
        sum(items.values()) / len(items), report["pass@1"], rel_tol=0.0, abs_tol=1e-3
    ):
        raise ValueError("BigCodeBench mean mismatch")
    return items


def smoke() -> None:
    app = modal.App("blueprint-hard-reference")
    fn = app.function(
        image=image(),
        cpu=4,
        memory=16384,
        timeout=1800,
        block_network=True,
        restrict_modal_access=True,
        serialized=True,
        include_source=False,
    )(check)
    data = subset()
    with modal.enable_output(), app.run(detach=True):
        call = fn.spawn(data)
        print(call.object_id, flush=True)
        print(call.get())


if __name__ == "__main__":
    generate(sys.argv[1])
