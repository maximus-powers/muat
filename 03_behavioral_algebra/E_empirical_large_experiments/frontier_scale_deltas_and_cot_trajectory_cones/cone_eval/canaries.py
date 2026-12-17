"""Native probe rendering and paired, open screening canaries."""

from __future__ import annotations

from behavioral_fingerprinting.decontamination import BENCHMARKS

# Development canaries only. No test-set membership or accuracy inference.
CANARIES = {
    "livecodebench": "Read n integers and print the maximum length of a strictly increasing subsequence.",
    "humaneval_plus": "def has_close_elements(numbers: List[float], threshold: float) -> bool:",
    "mbpp_plus": "Write a python function to remove first and last occurrence of a given character from the string.",
    "bigcodebench_hard": 'def task_func(data, columns):\n    """Group data by columns and return the median of each group."""',
    "math_500": "What is the sum of the values of $a$ that satisfy the equation $$(3)5^2-4(5-a)^2 \\div 3=63?$$",
    "aime_2024_2025": "Let m and n be relatively prime positive integers. Find the value of m+n.",
    "minerva_math": "Suppose that X is a continuous random variable with density f. Compute the expected value of X.",
    "gpqa_diamond": "Which of the following transitions is allowed under the electric dipole selection rules?",
    "mmlu_pro": "The price elasticity of demand for a good is defined as the percentage change in quantity demanded",
    "musr_zebralogic": "Alice lives next to Bob. Carol lives in the house to the left of Alice. Who lives in the middle?",
    "ifeval": "Write a poem about the ocean. Your response must contain exactly three paragraphs.",
    "gsm8k": "Lindsay is doing the laundry, and thinks she has missed some socks. There are 50 socks that need washing. If she washes 10 pairs of socks and 15 loose socks, how many socks has Lindsay missed?",
    "arc_challenge": "Which of the following is the best example of a chemical change?",
}
RENAMES = (
    ("n integers", "m integers"),
    ("numbers", "values"),
    ("character", "symbol"),
    ("data", "table"),
    ("a", "b"),
    ("m", "k"),
    ("X", "Y"),
    ("following", "listed"),
    ("a good", "a product"),
    ("Alice", "Clara"),
    ("ocean", "forest"),
    ("Lindsay", "Marissa"),
    ("following", "listed"),
)


def canaries() -> list[str]:
    out = []
    for name, (before, after) in zip(BENCHMARKS, RENAMES, strict=True):
        text = CANARIES[name]
        twin = (
            text.replace(before, after)
            if name not in ("aime_2024_2025", "math_500")
            else text.replace("$a$", "$b$").replace("5-a", "5-b")
            if name == "math_500"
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
