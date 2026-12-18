"""Build the language harness caches from pinned revisions on CPU."""

from __future__ import annotations

import io
import os
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from banks import read
from score_frozen import require, sha

PUNKT = {
    "punkt": "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec",
    "punkt_tab": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
}


def build(target: Path) -> None:
    from datasets import load_dataset

    spec = read("sources.json")
    audit = read("split.json")["audit"]
    with tempfile.TemporaryDirectory() as work, ZipFile(target, "x") as archive:
        for task in (
            "aime24",
            "aime25",
            "math_500",
            "leaderboard_bbh",
            "leaderboard_musr",
            "mmlu_pro",
            "minerva_math",
            "ifeval",
        ):
            configs: list[str | None] = [None]
            if task in ("leaderboard_bbh", "minerva_math"):
                configs = sorted(audit[task]["survivors"])
            for config in configs:
                load_dataset(
                    spec[task]["dataset"],
                    config,
                    revision=spec[task]["revision"],
                    cache_dir=work,
                )
        for path in sorted(Path(work).rglob("*")):
            if path.name == "dataset_info.json" or path.suffix == ".arrow":
                relative = "datasets/" + path.relative_to(work).as_posix()
                archive.writestr(ZipInfo(relative), path.read_bytes())
        for name, expected in PUNKT.items():
            url = f"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/{name}.zip"
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            require(sha(data) == expected, "Tokenizer data drift")
            with ZipFile(io.BytesIO(data)) as source:
                for item in sorted(source.namelist()):
                    if item == "punkt/english.pickle" or item.startswith(
                        "punkt_tab/english/"
                    ):
                        archive.writestr(
                            ZipInfo("nltk/tokenizers/" + item), source.read(item)
                        )


def offline(data: bytes, target: Path) -> None:
    """Use a writable, private cache. The caller authenticates the archive first."""
    with ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(target)
    os.environ.update(
        HF_DATASETS_CACHE=str(target / "datasets"),
        NLTK_DATA=os.pathsep.join(
            filter(None, (str(target / "nltk"), os.getenv("NLTK_DATA")))
        ),
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
