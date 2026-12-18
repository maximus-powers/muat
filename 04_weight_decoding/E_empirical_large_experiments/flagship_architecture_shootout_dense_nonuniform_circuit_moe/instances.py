"""Only remove repeated boilerplate for comparisons across benchmark splits."""

from __future__ import annotations

import json
import re
from pathlib import Path

from banks import candidates, pools, read

HEADERS = read("bbh_headers.json")


def benchmark_instance(task: str, group: str, text: str) -> str:
    if task == "leaderboard_bbh":
        text = text.removeprefix(HEADERS.get("leaderboard_bbh_" + group, ""))
        if group == "navigate":
            text = (
                text.replace(
                    "If you follow these instructions, do you return to the starting point?",
                    "",
                )
                .replace("Always face forward.", "")
                .split("\nOptions:")[0]
            )
    if task == "leaderboard_musr":
        text = text.replace("Who is the most likely murderer?", "").replace(
            "Given the story, how would you uniquely allocate each person to make sure both tasks are accomplished efficiently?",
            "",
        )
        text = re.sub(
            r"Which location is the most likely place (.+?) would look to find (.+?) given the story\?",
            r"\1 \2",
            text,
        )
    if task == "bigcodebench":
        text = text.replace("The function should output with:", "").replace(
            "You should write self-contained code starting with:", ""
        )
    if task == "livecodebench":
        text = re.sub(
            r"(?m)^(?:Sample (?:Input|Output) [0-9]+|The input is given from Standard Input in the following format:|Explanation:)$",
            "",
            text,
        )
    if not text.strip():
        raise ValueError("Empty instance")
    return text.strip()


def texts() -> dict[str, list[str]]:
    data = pools()
    return {
        "benchmark": [t for group in data.values() for _, t in group],
        "instances": [
            benchmark_instance(k, g, t) for k, v in data.items() for g, t in v
        ],
        "candidates": [s for *_, p, a in candidates() for s in (p, a, p + "\n" + a)],
    }


def strip(task: str, group: str, text: str) -> str:
    """Keep instance content, removing shared task framing only for the draw."""
    import ast

    if task == "livecodebench":
        # Compare the task statement before the appended I/O schema or examples.
        text = re.split(r"(?m)^(?:Input|Example 1:)\s*$", text, maxsplit=1)[0]
    text = benchmark_instance(task, group, text)
    if task in ("leaderboard_musr", "mmlu_pro"):
        stem, _, options = text.rpartition("\n")
        if options.startswith("[") and options.endswith("]"):
            choices = ast.literal_eval(options)
            text = "\n".join([stem, *map(str, choices)])
    if task == "leaderboard_bbh":
        text = text.replace("\nOptions:\n- Yes\n- No", "").replace("\nOptions:\n", "\n")
        text = re.sub(r"(?m)^\([A-Z]\) ", "", text).removesuffix("\nAmbiguous")
    if task == "mbpp":
        text = re.sub(r"(?i)^write a (?:python )?function (?:to |that )?", "", text)
    if task in ("bigcodebench", "humaneval"):
        text = re.sub(r"(?m)^(?:from \S+ import |import ).*$", "", text)
        text = re.sub(r"(?m)^\s*```(?:python)?\s*$", "", text)
        text = text.replace("def task_func(", "(").replace(
            "The function should raise the exception for:", ""
        )
    result = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not result:
        raise ValueError("Empty question")
    return result


if __name__ == "__main__":
    Path("/cache/stage1/texts.json").write_text(json.dumps(texts()))
