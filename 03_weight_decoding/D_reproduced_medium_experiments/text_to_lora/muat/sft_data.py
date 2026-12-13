"""Pinned SNI rows, disjoint problem stems and answer-only chat labels."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .data import hashed_ngrams, load_multi_domain_sources, normalize_text
from .runtime import stable_digest, write_json_atomic

Example = dict[str, str]


def encode_response(
    tokenizer: Any, prompt: str, answer: str, limit: int = 512
) -> dict[str, list[int]]:
    if not answer.strip():
        raise ValueError("Empty response.")
    user = [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]
    prefix = tokenizer.apply_chat_template(
        user, tokenize=True, add_generation_prompt=False
    )
    full = tokenizer.apply_chat_template(
        [*user, {"role": "assistant", "content": answer}], tokenize=True
    )
    if not prefix or full[: len(prefix)] != prefix:
        raise ValueError("Chat template changed the prompt boundary.")
    # Keep the end of long prompts and a causal predecessor for every answer.
    response = full[len(prefix) :][: limit - 1]
    if limit < 2 or not response:
        raise ValueError("No unmasked response tokens.")
    prefix = prefix[-(limit - len(response)) :]
    labels = [-100] * len(prefix) + response
    if not any(x != -100 for x in labels[1:]):
        raise ValueError("No shifted response tokens.")
    return {"input_ids": prefix + response, "labels": labels}


def parse_rows(rows: Iterable[Mapping], preprocess: Any) -> Iterable[Example]:
    header = None
    for row in rows:
        try:
            item = preprocess({"input": row["input"], "output": [""]})
        except (IndexError, KeyError):
            continue
        stem = item["problem"].strip()
        answer = ", ".join(row["output"]).strip()
        if not normalize_text(stem) or not answer:
            continue
        if header is None:
            # A row without positive demonstrations can include its own stem
            # in the upstream task_def. Only retain the definition.
            header = re.split(
                r"\n+(?:Positive Example|Negative Example|Now complete the following)",
                item["task_def"], maxsplit=1,
            )[0].strip()
        yield {"stem": stem, "answer": answer, "prompt": f"{header}\n\n{stem}"}


def partition(
    rows: Mapping[str, Iterable[Example]],
    split: Mapping[str, Any],
    *,
    support: bool,
    n_train: int = 128,
    n_dev: int = 4,
) -> tuple[dict[str, list[Example]], dict[str, Example]]:
    """Reserve unseen examples first. Reject cross-role stems and 13-grams."""
    train, dev = split["train"], split["dev"]
    groups = split["groups"]
    if {groups[t] for t in train} & {groups[t] for t in dev}:
        raise ValueError("Train and dev families overlap.")
    roles = ("train_support", "dev_support", "train", "dev")
    used = {role: set() for role in roles}
    examples, supports = {}, {}
    for role, tasks, target in (("dev", dev, n_dev), ("train", train, n_train)):
        for task in tasks:
            distinct: set[str] = set()
            selected = []
            for row in rows[task]:
                stem = normalize_text(row["stem"])
                if not stem or stem in distinct:
                    continue
                keys = {stem, *hashed_ngrams(stem.split(), 13)}
                reserve = support and task not in supports
                dest = f"{role}_support" if reserve else role
                if any(keys & seen for name, seen in used.items() if name != dest):
                    continue
                used[dest].update(keys)
                distinct.add(stem)
                if reserve:
                    supports[task] = row
                else:
                    selected.append(row)
                if len(selected) == target:
                    break
            if not selected or (role == "dev" and len(selected) != target):
                raise ValueError(f"{task}: insufficient distinct disjoint {role} rows.")
            examples[task] = selected
    return examples, supports


def load_rows(
    split: Mapping[str, Any], adapters: Mapping, cache: Path, run_dir: Path,
    *, read_only_cache: bool = False,
) -> dict[str, list[Example]]:
    """Lock dataset commits independently of adapter repository revisions."""
    import datasets
    from huggingface_hub import HfApi
    from hyper_llm_modulator.utils import get_preprocessing_fn

    tasks = [*split["train"], *split["dev"]]
    sources = load_multi_domain_sources()
    pins = {
        x["dataset_id"]: x["revision"]
        for x in [*sources["families"], *sources["probe_sources"].values()]
    }
    lock = cache / "dataset_revisions.json"
    if lock.exists():
        pins = {**json.loads(lock.read_text()), **pins}
    api = HfApi()

    def resolve(task: str) -> tuple[str, str]:
        repo = adapters[task]["dataset_id"]
        revision = pins.get(repo) or api.dataset_info(repo).sha
        if not re.fullmatch("[0-9a-f]{40}", revision or ""):
            raise ValueError(f"Missing dataset revision for {repo}")
        return repo, revision

    with ThreadPoolExecutor(max_workers=6) as pool:
        revisions = dict(pool.map(resolve, tasks))
    if not read_only_cache:
        write_json_atomic(lock, revisions)
    write_json_atomic(run_dir / lock.name, revisions)

    def fetch(task: str) -> list[Example]:
        repo = adapters[task]["dataset_id"]
        part = "valid" if task in split["dev"] else "train"
        key = stable_digest([repo, revisions[repo], part, task])
        path = cache / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())["rows"]
        stream = datasets.load_dataset(
            repo, "default", revision=revisions[repo], split=part, streaming=True
        )
        distinct = {}
        for item in parse_rows(stream, get_preprocessing_fn(task)):
            distinct.setdefault(normalize_text(item["stem"]), item)
            if len(distinct) >= 256:
                break
        records = list(distinct.values())
        if not records:
            raise ValueError(f"No usable examples for {task}.")
        if read_only_cache:
            path = run_dir / "sft_rows" / path.name
        write_json_atomic(path, {"rows": records})
        return records

    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(zip(tasks, pool.map(fetch, tasks), strict=True))
