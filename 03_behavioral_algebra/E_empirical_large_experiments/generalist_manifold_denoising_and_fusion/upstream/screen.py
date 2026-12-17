"""Construct prompt-only partitions. Discard cross-partition collisions before scoring."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from behavioral_fingerprinting import decontamination as dc
from transformers import AutoTokenizer

ARC = "210d026faf9955653af8916fad021475a3f00453"
GSM = "740312add88f781978c0658806c59bc2815b9866"
TALK = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
SMALL = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
LARGE = "31b70e2e869a7173562077fd711b654946d38674"
BASE = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
Row = dict[str, Any]


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def texts(cache: Path) -> dict[str, dict[int, str]]:
    # The benchmark caches contain the question column only.
    out: dict[str, dict[int, str]] = {}
    for key, name in (
        ("gsm8k", "main"),
        ("arc_easy", "ARC-Easy"),
        ("arc_challenge", "ARC-Challenge"),
    ):
        out[key] = {
            i: r["question"]
            for i, r in enumerate(json.loads((cache / (name + ".json")).read_bytes()))
        }
    out["dialogue"] = {
        i: r[0]["content"] + "\n" + r[1]["content"]
        for i, r in enumerate(json.loads((cache / "all.json").read_bytes()))
        if len(r) == 2
        and r[0]["role"] == "user"
        and r[1]["role"] == "assistant"
        and 20 < len(r[0]["content"]) < 500
        and 40 < len(r[1]["content"]) < 1800
    }
    return out


def grams(tk: Any, s: str) -> set[tuple[int, ...]]:
    ids = tk.encode(s, add_special_tokens=False)
    return {tuple(ids[i : i + 8]) for i in range(len(ids) - 7)}


def screen(cache: Path, roots: list[Path], counts: dict[str, int]) -> None:
    if len(roots) != 5 or any(counts[d.name] != 0 for d in roots):
        raise ValueError("Claim state")
    source = texts(cache)
    used: set[tuple[str, int]] = set()
    previous: dict[str, set[Any]] = {
        k: set() for k in ("words", "tokens", "syntax", "windows", "exact")
    }
    vectors = np.empty((6000, 256))
    for index, root in enumerate(roots):
        start = len(used)
        model, rev = [
            ("135M", BASE),
            ("135M", BASE),
            ("1.7B-Instruct", LARGE),
            ("1.7B-Instruct", LARGE),
            ("135M-Instruct", SMALL),
        ][index]
        model = "HuggingFaceTB/SmolLM2-" + model
        tokenizer: Callable[..., Any] = AutoTokenizer.from_pretrained
        tk = tokenizer(model, revision=rev, trust_remote_code=False)
        plan = (
            {"gsm8k": 256}
            if index < 2
            else {"arc_easy": 288, "arc_challenge": 144, "dialogue": 64}
        )
        banks: dict[str, list[str]] = {}
        split: Row = {}
        for phase, quota in [
            ("fit", {"dialogue": 256} if index == 4 else {}),
            ("cal", {"dialogue": 64} if index >= 2 else {}),
            ("open", plan),
            ("reserved", plan),
        ]:
            if not quota:
                continue
            ids: dict[str, list[int]] = {}
            docs: list[str] = []
            for task, n in quota.items():
                rows = source[task]
                ids[task] = []
                cutoff = len(used)
                for i in sorted(
                    rows, key=lambda j: digest([root.name, phase, task, j])
                ):
                    if (task, i) in used:
                        continue
                    s = rows[i]
                    u = dc._normalize(s)
                    features: dict[str, set[Any]] = {
                        "exact": {u},
                        "words": dc._grams(u),
                        "tokens": grams(tk, s),
                        "syntax": dc._syntax(s),
                        "windows": dc._windows(u),
                    }
                    if any(previous[k] & v for k, v in features.items()):
                        continue
                    vector = dc.dense_projection(u)
                    if (
                        cutoff > start
                        and np.max(vectors[start:cutoff] @ vector) >= dc.TAU_DECONTAM
                    ):
                        continue
                    vectors[len(used)] = vector
                    used.add((task, i))
                    for k, v in features.items():
                        previous[k].update(v)
                    ids[task].append(i)
                    if len(ids[task]) == n:
                        break
                if len(ids[task]) != n:
                    raise RuntimeError((phase, task, len(ids[task]), n))
                ids[task].sort()
                docs.extend(rows[i] for i in ids[task])
            split[phase] = {"ids": ids, "text_sha256": digest(docs)}
            banks[phase] = docs
        reserved = banks.pop("reserved")
        report = dc.blinded_preclaim_cpu_decontamination_check(
            banks, {"reserved": reserved}, claims=counts[root.name]
        )
        left = set().union(*(grams(tk, s) for group in banks.values() for s in group))
        if any(grams(tk, s) & left for s in reserved):
            raise ValueError("Token overlap")
        result = {
            "model": model,
            "revision": rev,
            "arc": ARC,
            "gsm8k": GSM,
            "dialogue": TALK,
            "splits": split,
            "screen": asdict(report),
            "token_8gram_overlap": 0,
            "claims": counts[root.name],
        }
        print(root.name, report, flush=True)
        (root / "splits.json").write_text(
            json.dumps(result, sort_keys=True, indent=2) + "\n"
        )


def cache_questions(cache: Path) -> None:
    """Fetch the blinded columns from immutable dataset revisions."""
    pq = import_module("pyarrow.parquet")
    load_dataset = import_module("datasets").load_dataset
    from huggingface_hub import hf_hub_download

    cache.mkdir(parents=True, exist_ok=True)
    for name in ("ARC-Challenge", "ARC-Easy", "main"):
        repo, rev = (
            ("openai/gsm8k", GSM) if name == "main" else ("allenai/ai2_arc", ARC)
        )
        rows = load_dataset(
            repo, name, revision=rev, split="test", columns=["question"]
        )
        (cache / (name + ".json")).write_text(json.dumps(list(rows)))
    path = hf_hub_download(
        "HuggingFaceTB/smoltalk",
        "data/all/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=TALK,
    )
    data = pq.read_table(path, columns=["messages"])["messages"]
    (cache / "all.json").write_text(
        json.dumps([row.as_py()[:2] for row in data[:25000]])
    )
