"""Instance extraction for screening only. Generation always uses the original document."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .panel import SOURCES
from .replay import read


def groups(prompts: dict[str, list[str]]) -> dict[str, dict[str, list[int]]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    specs = read(SOURCES)
    result: dict[str, dict[str, list[int]]] = {}
    for task in sorted(prompts):
        spec = specs[task]

        def table(filename: str, spec: dict[str, Any] = spec) -> Any:
            return pq.read_table(
                hf_hub_download(
                    spec["dataset"],
                    filename,
                    revision=spec["revision"],
                    repo_type="dataset",
                )
            )

        by_task: dict[str, list[int]] = defaultdict(list)
        if task == "mmlu_pro":
            for i, c in enumerate(table(spec["files"][0])["category"].to_pylist()):
                by_task["mmlu_pro_" + c.replace(" ", "_")].append(i)
        elif task in ("leaderboard_bbh", "minerva_math"):
            offset = 0
            for filename in spec["files"]:
                n = len(table(filename))
                key = (
                    filename.split("/")[0]
                    .replace("counting_and_probability", "counting_and_prob")
                    .replace("number_theory", "num_theory")
                    .replace("precalculus", "precalc")
                )
                by_task[task + "_" + key] = list(range(offset, offset + n))
                offset += n
        elif task == "leaderboard_musr":
            for key, start, end in [
                ("murder_mysteries", 0, 250),
                ("object_placements", 250, 506),
                ("team_allocation", 506, 756),
            ]:
                by_task["leaderboard_musr_" + key] = list(range(start, end))
        else:
            by_task[task] = list(range(len(prompts[task])))
        if sorted(i for ids in by_task.values() for i in ids) != list(
            range(len(prompts[task]))
        ):
            raise ValueError("Invalid subtask partition")
        result[task] = dict(sorted(by_task.items()))
    return result


def navigation(text: str) -> str:
    return (
        text.removeprefix(
            "If you follow these instructions, do you return to the starting point?"
        )
        .strip()
        .removeprefix("Q: ")
        .removesuffix("\nA:")
        .removeprefix("Always face forward. ")
        .split("\nOptions:")[0]
    )


BBH_HEADERS = {
    "leaderboard_bbh_causal_judgement": "How would a typical person answer each of the following questions about causation?\n",
    "leaderboard_bbh_disambiguation_qa": "In the following sentences, explain the antecedent of the pronoun (which thing the pronoun refers to), or state that it is ambiguous.\nSentence: ",
    "leaderboard_bbh_geometric_shapes": 'This SVG path element <path d="M ',
    "leaderboard_bbh_hyperbaton": "Which sentence has the correct adjective order:\nOptions:\n(A) ",
    "leaderboard_bbh_logical_deduction_five_objects": "The following paragraphs each describe a set of five objects arranged in a fixed order. The statements are logically consistent within each paragraph. ",
    "leaderboard_bbh_logical_deduction_seven_objects": "The following paragraphs each describe a set of seven objects arranged in a fixed order. The statements are logically consistent within each paragraph. ",
    "leaderboard_bbh_logical_deduction_three_objects": "The following paragraphs each describe a set of three objects arranged in a fixed order. The statements are logically consistent within each paragraph. ",
    "leaderboard_bbh_movie_recommendation": "Find a movie similar to ",
    "leaderboard_bbh_penguins_in_a_table": "Here is a table where the first line is a header and each subsequent line is a penguin:  name, age, height (cm), weight (kg) Louis, 7, 50, 11 Bernard, 5, 80, 13 Vincent, 9, 60, 11 Gwen, 8, 70, 15  For example: the age of Louis is 7, the weight of Gwen is 15 kg, the height of Bernard is 80 cm.  ",
    "leaderboard_bbh_ruin_names": "Which of the following is a humorous edit of this artist or movie name: '",
    "leaderboard_bbh_salient_translation_error_detection": "The following translations from German to English contain a particular error. That error will be one of the following types: Named Entities: An entity (names, places, locations, etc.) is changed to a different entity. Numerical Values: Numerical values (ordinals or cardinals), dates, and/or units are changed. Modifiers or Adjectives: The modifiers and adjectives pertaining to a noun are changed. Negation or Antonyms: Introduce or remove a negation or change comparatives to their antonyms. Facts: Trivial factual errors not pertaining to the above classes are introduced in the translations. Dropped Content: A significant clause in the translation is removed. Please identify that error.  Source: ",
    "leaderboard_bbh_snarks": "Which statement is sarcastic?\nOptions:\n(A) ",
    "leaderboard_bbh_sports_understanding": 'Is the following sentence plausible? "',
    "leaderboard_bbh_web_of_lies": "Question: ",
}


def instances(bbh: list[str], subtasks: dict[str, list[int]]) -> list[str]:
    result = bbh.copy()
    for key, ids in subtasks.items():
        prefix = BBH_HEADERS.get(key, "")
        if not all(bbh[i].startswith(prefix) for i in ids):
            raise ValueError("Unexpected BBH header")
        for i in ids:
            text = bbh[i].removeprefix(prefix)
            if key.endswith("_navigate"):
                text = navigation(bbh[i])
            if not text.strip():
                raise ValueError("Empty BBH instance")
            result[i] = text
    return result


def instance(task: str, text: str) -> str:
    """Remove literal, repeated scaffolding only in the leakage comparator."""
    import re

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
    return text
