"""Dataset adapters for the benchmark panel and the probe / fit pools.

Runs inside the experiment container (needs `datasets` and
`huggingface_hub`). Every item is a plain dict with `item_id`, `prompt` (the
user turn) and the fields its scorer needs.

Probe and fit prompts come only from training splits; dev and test come from
evaluation splits, test reserved first and dev drawn from the remainder.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import pickle
import zlib
from collections.abc import Mapping
from typing import Any

from .eval_benchmarks import PANEL_BY_NAME, BenchmarkSpec

LCB_FILE = "test6.jsonl"
LCB_MIN_CONTEST_DATE = "2024-08-01"

INSTRUCTIONS = {
    "numeric": "Reason step by step, then give the final answer as \\boxed{}.",
    "math": "Reason step by step, then give the final answer as \\boxed{}.",
    "choice": "Answer with 'The answer is (X)' where X is the option letter.",
    "exact": "Think briefly, then give the final answer on the last line.",
    "code_lcb": "Write a complete Python 3 solution in one ```python code block.",
    "code_assert": "Write the Python function in one ```python code block.",
    "ifeval": "",
}


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module: str, name: str):  # pragma: no cover - refusal
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def decode_lcb_private(raw: str) -> list[dict[str, Any]]:
    """base64 -> zlib -> primitive-only pickle -> JSON list of tests."""
    if not raw:
        return []
    blob = zlib.decompress(base64.b64decode(raw))
    payload = _NoGlobals(io.BytesIO(blob)).load()
    return json.loads(payload) if isinstance(payload, str) else list(payload)


def _letters(n: int) -> str:
    return "ABCDEFGHIJ"[:n]


def _choice_prompt(question: str, options: list[str]) -> str:
    lines = [question.strip(), ""]
    letters = _letters(len(options))
    lines += [f"({c}) {o}" for c, o in zip(letters, options, strict=False)]
    return "\n".join(lines)


def _has_picture(val: Any) -> bool:
    if not val:
        return False
    if isinstance(val, Mapping):
        return bool(val.get("bytes") or val.get("path"))
    return True


def load_benchmark(name: str) -> list[dict[str, Any]]:
    """All evaluation-split items of one panel benchmark."""
    from datasets import load_dataset

    spec = PANEL_BY_NAME[name]
    if name == "livecodebench":
        return _load_lcb()
    if name == "bbh":
        return _load_bbh()
    ds = load_dataset(spec.dataset, spec.config, split=spec.split)
    if name == "theoremqa" and "Picture" in getattr(ds, "column_names", ()):
        from datasets import Image

        ds = ds.cast_column("Picture", Image(decode=False))
    out: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        if name == "gsm8k":
            item = {"item_id": f"gsm8k:{i}", "prompt": row["question"],
                    "stem": row["question"],
                    "answer": row["answer"].split("####")[-1].strip()}
        elif name == "math500":
            item = {"item_id": f"math500:{row['unique_id']}", "prompt": row["problem"],
                    "stem": row["problem"],
                    "answer": row["answer"]}
        elif name == "theoremqa":
            if _has_picture(row.get("Picture")):
                continue
            item = {"item_id": f"theoremqa:{i}", "prompt": row["Question"],
                    "stem": row["Question"],
                    "answer": row["Answer"]}
        elif name == "humaneval":
            item = {"item_id": f"humaneval:{row['task_id']}", "prompt": row["prompt"],
                    "stem": row["prompt"],
                    "test_code": row["test"], "entry_point": row["entry_point"]}
        elif name == "mbpp":
            item = mbpp_item(row)
            if item is None:
                continue
        elif name == "ifeval":
            item = {"item_id": f"ifeval:{row['key']}", "prompt": row["prompt"],
                    "stem": row["prompt"],
                    "instruction_id_list": row["instruction_id_list"],
                    "kwargs": row["kwargs"]}
        elif name == "mmlu_pro":
            opts = list(row["options"])
            item = {"item_id": f"mmlu_pro:{row['question_id']}",
                    "prompt": _choice_prompt(row["question"], opts),
                    "stem": row["question"],
                    "answer": row["answer"], "n_options": len(opts)}
        elif name == "arc_challenge":
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            key = row["answerKey"]
            ans = _letters(len(labels))[labels.index(key)]
            item = {"item_id": f"arc_challenge:{row['id']}",
                    "prompt": _choice_prompt(row["question"], texts),
                    "stem": row["question"],
                    "answer": ans, "n_options": len(texts)}
        else:
            raise KeyError(name)
        out.append(item)
    return out


MBPP_MIN_HIDDEN = 2


def mbpp_item(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """MBPP item with one signature example shown and the rest hidden.

    The prompt shows only `test_list[0]` (function name and argument order).
    Scoring runs `test_list[1:] + challenge_test_list`, none of which appear
    in the prompt. Items with fewer than two hidden assertions are skipped.
    """
    shown = [str(t) for t in row.get("test_list") or [] if str(t).strip()]
    hidden = shown[1:] + [
        str(t) for t in row.get("challenge_test_list") or [] if str(t).strip()
    ]
    if not shown or len(hidden) < MBPP_MIN_HIDDEN:
        return None
    imports = [str(t) for t in row.get("test_imports") or [] if str(t).strip()]
    text = str(row.get("prompt") or row.get("text") or "")
    return {
        "item_id": f"mbpp:{int(row['task_id'])}",
        "prompt": f"{text}\nYour function must satisfy, for example:\n{shown[0]}",
        "stem": text,
        "test_code": "\n".join([*imports, *hidden]),
        "n_hidden_tests": len(hidden),
    }


def _load_lcb() -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        PANEL_BY_NAME["livecodebench"].dataset, LCB_FILE, repo_type="dataset"
    )
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if str(row.get("contest_date", "")) < LCB_MIN_CONTEST_DATE:
                continue
            prompt = row["question_content"]
            if row.get("starter_code"):
                prompt += f"\n\nStarter code:\n```python\n{row['starter_code']}\n```"
            out.append({
                "item_id": f"livecodebench:{row['question_id']}",
                "prompt": prompt,
                "stem": row["question_content"],
                "public_test_cases": json.loads(row["public_test_cases"]),
                "private_test_cases": decode_lcb_private(row["private_test_cases"]),
                "metadata": json.loads(row.get("metadata") or "{}"),
            })
    return out


def _load_bbh() -> list[dict[str, Any]]:
    from datasets import get_dataset_config_names, load_dataset

    out = []
    for cfg in sorted(get_dataset_config_names("lukaemon/bbh")):
        for i, row in enumerate(load_dataset("lukaemon/bbh", cfg, split="test")):
            out.append({"item_id": f"bbh:{cfg}:{i}", "prompt": row["input"],
                        "stem": row["input"], "answer": row["target"]})
    return out


def ifeval_checker():
    """Strict IFEval checker from `lm_eval` (instruction registry)."""
    from lm_eval.tasks.ifeval import utils

    def check(item: Mapping[str, Any], response: str) -> bool:
        ids = item["instruction_id_list"]
        kwargs = item["kwargs"]
        ids = ast.literal_eval(ids) if isinstance(ids, str) else list(ids)
        kwargs = ast.literal_eval(kwargs) if isinstance(kwargs, str) else list(kwargs)
        kwargs = [
            {k: v for k, v in (kw or {}).items() if v is not None} for kw in kwargs
        ]
        inp = utils.InputExample(key=0, instruction_id_list=ids, prompt=item["prompt"],
                                 kwargs=kwargs)
        result = utils.test_instruction_following_strict(inp, response)
        return bool(result.follow_all_instructions)

    return check


def chat_messages(spec: BenchmarkSpec, item: Mapping[str, Any]) -> list[dict[str, str]]:
    suffix = INSTRUCTIONS[spec.kind]
    text = f"{item['prompt']}\n\n{suffix}" if suffix else str(item["prompt"])
    return [{"role": "user", "content": text}]


def load_domain_pools(
    n_per_domain: int, seed: int = 0
) -> dict[str, list[dict[str, str]]]:
    """`(prompt, response)` pairs per domain from training splits only."""
    import random

    from datasets import load_dataset

    rng = random.Random(seed)
    pools: dict[str, list[dict[str, str]]] = {}
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    pools["math"] = [
        {"prompt": r["question"], "stem": r["question"], "response": r["answer"]}
        for r in gsm
    ]
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    pools["code"] = [
        {"prompt": r["text"], "stem": r["text"],
         "response": f"```python\n{r['code']}\n```"}
        for r in mbpp
    ]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    pools["knowledge"] = [
        {"prompt": _choice_prompt(r["question"], list(r["choices"]["text"])),
         "stem": r["question"],
         "response": f"The answer is ({r['answerKey']})."}
        for r in arc
        if r["answerKey"] in r["choices"]["label"] and r["answerKey"].isalpha()
    ]
    chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    chat = chat.select(range(min(len(chat), 20 * n_per_domain)))
    pools["chat"] = [
        {"prompt": r["messages"][0]["content"],
         "stem": r["messages"][0]["content"],
         "response": r["messages"][1]["content"]}
        for r in chat
        if len(r["messages"]) >= 2 and r["messages"][1]["role"] == "assistant"
    ]
    for key in pools:
        rng.shuffle(pools[key])
    return pools
