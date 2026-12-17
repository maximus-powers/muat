"""Only remove repeated boilerplate for comparisons across benchmark splits."""

from __future__ import annotations

import json
import re
from pathlib import Path

from banks import candidates, pools, read

HEADERS = read("bbh_headers.json")


def strip(task: str, group: str, text: str) -> str:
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
        "instances": [strip(k, g, t) for k, v in data.items() for g, t in v],
        "candidates": [s for *_, p, a in candidates() for s in (p, a, p + "\n" + a)],
    }


if __name__ == "__main__":
    Path("/cache/stage1/texts.json").write_text(json.dumps(texts()))
