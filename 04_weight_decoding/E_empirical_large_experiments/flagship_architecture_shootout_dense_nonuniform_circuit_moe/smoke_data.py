"""Prepare one synthetic language example per route and one verified open code row."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

from banks import HERE, read
from score_frozen import canonical, require, sha

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def language_fixture(root: Path) -> None:
    from datasets import load_dataset
    from datasets.naming import camelcase_to_snakecase

    question = "What is the sum of 12 and 23?"
    items: dict[str, tuple[str, str, dict[str, Any]]] = {
        "aime24": ("default", "train", {"problem": question, "answer": "35"}),
        "ifeval": (
            "default",
            "train",
            {
                "key": 0,
                "instruction_id_list": ["length_constraints:number_sentences"],
                "kwargs": [{"relation": "less than", "num_sentences": 3}],
                "prompt": "Name a tree in fewer than three sentences.",
            },
        ),
        "leaderboard_bbh": (
            "boolean_expressions",
            "test",
            {"input": "True and True is", "target": "True"},
        ),
    }
    spec = read("sources.json")
    # Mirror the datasets cache layout, without fetching any benchmark split.
    with ZipFile(root / "language.zip", "x") as archive:
        for task, (config, split, row) in items.items():
            namespace, name = spec[task]["dataset"].split("/")
            dataset = camelcase_to_snakecase(name)
            with TemporaryDirectory() as work:
                data = Path(work) / "data.jsonl"
                data.write_bytes(canonical(row))
                rows = load_dataset(
                    "json", data_files={split: str(data)}, cache_dir=work
                )
                folder = Path(rows[split].cache_files[0]["filename"]).parent
                info = json.loads((folder / "dataset_info.json").read_bytes())
                info.update(config_name=config, dataset_name=dataset)
                prefix = f"datasets/{namespace}___{dataset}/{config}/0.0.0/{sha(canonical(row))}/"
                archive.writestr(prefix + "dataset_info.json", canonical(info))
                archive.write(
                    folder / f"json-{split}.arrow", prefix + f"{dataset}-{split}.arrow"
                )
    lm = {
        "ifeval": {"ifeval": [0]},
        "leaderboard_bbh": {"leaderboard_bbh_boolean_expressions": [0]},
    }
    ids = {"lm_eval": lm, "lighteval": {"aime24": {sha(question.encode()): 0}}}
    for name, value in {
        "open_ids": ids,
        "row_map": lm,
        "texts": {"benchmark": [question]},
        "split": {"panels": {k: {"open": [0]} for k in items}},
        "sources": spec,
    }.items():
        (root / (name + ".json")).write_bytes(canonical(value))


def prepare(root: Path) -> None:
    import modal
    from huggingface_hub import hf_hub_download

    from freeze import sources
    from modal_runs import VOLUME

    language_fixture(root)
    volume = modal.Volume.from_name(VOLUME)
    ids = read("code_ids.json")
    for task in ("livecodebench", "humaneval", "mbpp", "bigcodebench"):
        name = task + "-open.jsonl"
        data = b"".join(volume.read_file("stage1/" + name))
        require(sha(data) == ids[task]["sha256"], "Open code input changed")
        row = data.splitlines(keepends=True)[0]
        entry = json.loads(row)
        key = entry.get("question_id") or entry["task_id"]
        require(key == ids[task]["ids"][0], "Open ID mismatch")
        ids[task] = {"ids": [key], "sha256": sha(row)}
        (root / name).write_bytes(row)
    (root / "code_ids.json").write_bytes(canonical(ids))
    (root / "model").mkdir()
    for file in (
        "model.safetensors",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ):
        local = hf_hub_download(MODEL, file, revision=REVISION, token=False)
        shutil.copyfile(local, root / "model" / file)
    repo = HERE.parents[2]
    for path in sources(repo):
        dest = root / "lib" / path.split("/src/")[1]
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(repo / path, dest)
    (root / "scripts").mkdir()
    for script in HERE.glob("*.py"):
        shutil.copyfile(script, root / "scripts" / script.name)
