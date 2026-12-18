"""Install verified resources at image build time and stage private evaluator paths."""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

PREFIX = Path("/opt/upstream")
TINY = "tinyBenchmarks.pkl"
REVISION = "e9a8b1031b0340571beb6c9ca3a27891be09a8fd"
TINY_SHA = "c3b6e426dfe7b100fe6d0ee960398e10a8763254bcead3be80cc6bc15abca284"
NLTK = {
    "tokenizers/punkt": "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec",
    "tokenizers/punkt_tab": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    "corpora/stopwords": "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
    "taggers/averaged_perceptron_tagger_eng": "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
}
OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "NLTK_DATA": str(PREFIX / "nltk_data"),
    "TIKTOKEN_CACHE_DIR": str(PREFIX / "tiktoken"),
}


def download(url: str, digest: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        data: bytes = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Resource drift: " + url)
    return data


def install() -> None:
    os.environ.update(OFFLINE)
    url = f"https://raw.githubusercontent.com/felipemaiapolo/tinyBenchmarks/{REVISION}/tinyBenchmarks/{TINY}"
    source = PREFIX / TINY
    source.write_bytes(download(url, TINY_SHA))
    spec = find_spec("lighteval")
    if spec and spec.origin:
        tasks = Path(spec.origin).parent / "tasks" / "tasks"
        (tasks / TINY).symlink_to(source)
    for name, digest in NLTK.items():
        url = f"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/{name}.zip"
        with ZipFile(io.BytesIO(download(url, digest))) as archive:
            archive.extractall(Path(OFFLINE["NLTK_DATA"]) / Path(name).parent)
    if find_spec("tiktoken"):
        import tiktoken

        for encoding in ("cl100k_base", "o200k_base"):
            tiktoken.get_encoding(encoding)


def stage(work: Path) -> None:
    """LightEval checks its package at import and a relative path at scoring."""
    source = PREFIX / TINY
    if hashlib.sha256(source.read_bytes()).hexdigest() != TINY_SHA:
        raise ValueError("Invalid tinyBenchmarks cache")
    for directory in (work, work / "extended_tasks" / "tiny_benchmarks"):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / TINY).symlink_to(source)


if __name__ == "__main__":
    install()
