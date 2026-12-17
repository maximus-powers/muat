"""Native probe rendering and paired, open screening canaries."""

from __future__ import annotations

from typing import Any

from behavioral_fingerprinting.decontamination import BENCHMARKS
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer

# Development canaries only. No test-set membership or accuracy inference.
CANARIES = {
    "livecodebench": "Read n integers and print the maximum length of a strictly increasing subsequence.",
    "humaneval_plus": "def has_close_elements(numbers: List[float], threshold: float) -> bool:",
    "mbpp_plus": "Write a python function to remove first and last occurrence of a given character from the string.",
    "bigcodebench_hard": 'def task_func(data, columns):\n    """Group data by columns and return the median of each group."""',
    "math_500": "How many positive divisors does the integer 360 have?",
    "aime_2024_2025": "Let m and n be relatively prime positive integers. Find the value of m+n.",
    "minerva_math": "Suppose that X is a continuous random variable with density f. Compute the expected value of X.",
    "gpqa_diamond": "Which of the following transitions is allowed under the electric dipole selection rules?",
    "mmlu_pro": "The price elasticity of demand for a good is defined as the percentage change in quantity demanded",
    "musr_zebralogic": "Alice lives next to Bob. Carol lives in the house to the left of Alice. Who lives in the middle?",
    "ifeval": "Write a poem about the ocean. Your response must contain exactly three paragraphs.",
    "gsm8k": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "arc_challenge": "Which of the following is the best example of a chemical change?",
}
RENAMES = (
    ("n integers", "m integers"),
    ("numbers", "values"),
    ("character", "symbol"),
    ("data", "table"),
    ("360", "420"),
    ("m", "k"),
    ("X", "Y"),
    ("following", "listed"),
    ("a good", "a product"),
    ("Alice", "Clara"),
    ("ocean", "forest"),
    ("Natalia", "Marissa"),
    ("following", "listed"),
)


def canaries() -> list[str]:
    out = []
    for name, (before, after) in zip(BENCHMARKS, RENAMES, strict=True):
        text = CANARIES[name]
        twin = (
            text.replace(before, after)
            if name != "aime_2024_2025"
            else text.replace(" m ", " k ").replace("m+", "k+")
        )
        if text == twin:
            raise ValueError(name)
        out.extend([text, twin])
    return out


def paired(tokens: list[list[float]]) -> dict[str, list[list[float]]]:
    if len(tokens) != 2 * len(BENCHMARKS):
        raise ValueError("incomplete canaries")
    return {name: tokens[2 * i : 2 * i + 2] for i, name in enumerate(BENCHMARKS)}


def rendered(tokenizer: Any, prompts: list[str]) -> list[str]:
    result = [format_probe_for_tokenizer(tokenizer, p) for p in prompts]
    if any(
        not s.strip() or p.strip() not in s
        for p, s in zip(prompts, result, strict=True)
    ):
        raise ValueError("broken_chat")
    return result


def answer_paths(tokenizer: Any, prompts: list[str]) -> list[list[int]]:
    texts = rendered(tokenizer, prompts)
    paths: list[list[int]] = tokenizer(
        [p + a for p in texts for a in "ABCD"], add_special_tokens=False
    )["input_ids"]
    prefixes = tokenizer([p.rstrip(" ") for p in texts], add_special_tokens=False)[
        "input_ids"
    ]
    for i, p in enumerate(prefixes):
        group = paths[4 * i : 4 * i + 4]
        if not p or any(x[:-1] != p for x in group) or len({x[-1] for x in group}) != 4:
            raise ValueError("boundary")
    return paths
