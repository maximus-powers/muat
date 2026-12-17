"""Template screening and donor diagnostics. No held-out answers are needed."""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import re
import textwrap
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.resources import files
from typing import Literal

from .rosetta_probes import RosettaProbeBank

GRAM_SIZES = (8, 13)
TAU_DECONTAM = 0.50
Bank = Mapping[str, Sequence[str]]


def _source_banks() -> dict[str, tuple[str, ...]]:
    """Freeze by Rosetta stratum and open-text topic, without reading outcomes."""
    texts = json.loads(
        files(__package__).joinpath("open_texts.json").read_text("utf-8")
    )
    probes = RosettaProbeBank.diagnostics
    return {
        "P_core": tuple(p.prompt for p in probes if p.stratum == "math"),
        "P_fit": tuple(p.prompt for p in probes if p.stratum == "code"),
        "P_select": tuple(p.prompt for p in probes if p.stratum == "reasoning"),
        "G_cov": tuple(texts["time"]),
        "G_cal": tuple(texts["geometry"]),
    }


# Prompt wrappers from the language-model panel plus public task schemas,
# answer markers and code signatures. These are format checks only.
_MATH = r"Reason step by step, then give the final answer as \boxed{}."
_CHOICE = "Answer with 'The answer is (X)' where X is the option letter."
_CODE = "Write the Python function in one ```python code block."
BENCHMARK_FORMATS = {
    "MATH-500": (_MATH, "problem solution answer subject level unique_id"),
    "AIME": (r"Find the value of m+n.", r"\boxed{000}"),
    "LiveCodeBench": (
        "Write a complete Python 3 solution in one ```python code block.",
        "Starter code:",
        "question_content starter_code public_test_cases",
    ),
    "HumanEval+": (
        _CODE,
        "def has_close_elements(numbers: List[float], threshold: float) -> bool: ...",
        "def check(candidate): ...",
    ),
    "MBPP+": (
        _CODE,
        "Your function must satisfy, for example:",
        "def similar_elements(test_tup1, test_tup2): ...",
    ),
    "GPQA-Diamond": (
        "Question Correct Answer Incorrect Answer 1 Incorrect Answer 2 Incorrect Answer 3",
        "(A) (B) (C) (D)",
    ),
    "MMLU-Pro": (_CHOICE, "(A) (B) (C) (D) (E) (F) (G) (H) (I) (J)"),
    "IFEval": (
        "instruction_id_list prompt kwargs",
        "Your response must contain at least",
    ),
    "ARC-Challenge": (_CHOICE, "question choices text label answerKey"),
    "GSM8K": (_MATH, "#### {answer}"),
}


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _grams(items: Sequence[str]) -> set[tuple[str, ...]]:
    return {
        tuple(items[i : i + n]) for n in GRAM_SIZES for i in range(len(items) - n + 1)
    }


def _syntax(text: str) -> set[tuple[str, ...]]:
    """Discard local names, preserving node order, operators and literal values."""
    snippets = [
        text,
        *re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE),
    ]
    snippets.extend(re.findall(r"^Python: (.+?)(?:\. |$)", text, re.MULTILINE))
    result: set[tuple[str, ...]] = set()
    for snippet in snippets:
        try:
            tree = ast.parse(textwrap.dedent(snippet).strip())
        except (SyntaxError, ValueError):
            continue
        nodes = [
            type(node).__name__
            + (repr(node.value) if isinstance(node, ast.Constant) else "")
            for node in ast.walk(tree)
        ]
        if len(nodes) >= 8:
            result.update(_grams(nodes))
        elif len(nodes) >= 4:
            result.add(tuple(nodes))
    return result


@dataclass(frozen=True)
class OverlapReport:
    exact_overlap_count: int
    ngram_overlap_count: int
    ast_overlap_count: int
    max_sim: float
    tau_decontam: float

    @property
    def passed(self) -> bool:
        return (
            self.exact_overlap_count
            == self.ngram_overlap_count
            == self.ast_overlap_count
            == 0
            and self.max_sim < self.tau_decontam
        )


def _documents(bank: Bank) -> list[str]:
    if not bank or any(not group or isinstance(group, str) for group in bank.values()):
        raise ValueError("Empty or invalid bank")
    docs = [s for key in sorted(bank) for s in bank[key]]
    if not all(_normalize(s) for s in docs):
        raise ValueError("Blank document")
    return docs


def _tfidf(docs: Sequence[str]) -> list[dict[str, float]]:
    counts = [Counter(re.findall(r"\w+|[^\w\s]", _normalize(s))) for s in docs]
    freq = Counter(token for doc in counts for token in doc)
    result = []
    for doc in counts:
        weights = {
            t: n * (1 + math.log((1 + len(docs)) / (1 + freq[t])))
            for t, n in doc.items()
        }
        norm = math.sqrt(math.fsum(x * x for x in weights.values()))
        result.append({t: x / norm for t, x in weights.items()})
    return result


def scan_overlap(
    banks: Bank, signatures: Bank, tau_decontam: float = TAU_DECONTAM
) -> OverlapReport:
    """Count cross-bank document pairs once per channel, even for multiple hits."""
    if not 0 < tau_decontam <= 1:
        raise ValueError("Invalid cosine threshold")
    left, right = _documents(banks), _documents(signatures)
    docs = left + right
    normalized = [_normalize(s) for s in docs]
    grams = [_grams(s) for s in normalized]
    syntax = [_syntax(s) for s in docs]
    vectors = _tfidf(docs)
    exact = ngram = ast_hits = 0
    maximum = 0.0
    for i in range(len(left)):
        for j in range(len(left), len(docs)):
            exact += normalized[i] == normalized[j]
            ngram += not grams[i].isdisjoint(grams[j])
            ast_hits += not syntax[i].isdisjoint(syntax[j])
            cosine = math.fsum(
                v * vectors[j].get(t, 0.0) for t, v in vectors[i].items()
            )
            maximum = min(1.0, max(maximum, cosine))
    return OverlapReport(exact, ngram, ast_hits, maximum, tau_decontam)


def canonical_banks() -> dict[str, tuple[str, ...]]:
    """Quarantine shared character windows before freezing any template.

    Benchmark formats take precedence, then probes, then calibration banks in
    source order. Keep within-bank repetition. All other checks run on the
    resulting fixed corpus, so an AST or cosine failure blocks certification.
    """
    blocked: set[tuple[str, ...]] = set().union(
        *(_grams(_normalize(s)) for s in _documents(BENCHMARK_FORMATS))
    )
    clean: dict[str, tuple[str, ...]] = {}
    for name, group in _source_banks().items():
        clean[name] = tuple(
            s for s in group if blocked.isdisjoint(_grams(_normalize(s)))
        )
        for text in clean[name]:
            blocked.update(_grams(_normalize(text)))
    return clean


def _hashes(bank: Bank) -> dict[str, str]:
    return {
        name: sha256(
            json.dumps(group, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        for name, group in bank.items()
    }


def certificate_json() -> str:
    """Regenerate with python -m behavioral_fingerprinting.decontamination."""
    banks = canonical_banks()
    report = scan_overlap(banks, BENCHMARK_FORMATS)
    sources = _source_banks()
    record = {
        "source_sha256": _hashes(sources),
        "excluded_sha256": {
            name: [
                sha256(text.encode()).hexdigest()
                for text in group
                if text not in banks[name]
            ]
            for name, group in sources.items()
        },
        "initial_format_ngram_overlap_count": scan_overlap(
            sources, BENCHMARK_FORMATS
        ).ngram_overlap_count,
        "filter_order": ["benchmark formats", *sources],
        "scope": "Probe and calibration prompts against benchmark format signatures only",
        "bank_sha256": _hashes(banks),
        "bank_sizes": {k: len(v) for k, v in banks.items()},
        "format_sha256": _hashes(BENCHMARK_FORMATS),
        "gram_sizes": GRAM_SIZES,
        "passed": report.passed,
        **asdict(report),
        "max_sim": round(report.max_sim, 12),
        "donor_screening": "Requires donor log probabilities and independent atlas predictions",
    }
    return json.dumps(record, sort_keys=True, indent=2) + "\n"


def _logp(value: float) -> float:
    if not math.isfinite(value) or value > 0:
        raise ValueError("Expected finite log probability <= 0")
    return value


def oren_permutation_p_value(
    items: Sequence[str],
    log_probability: Callable[[tuple[str, ...]], float],
    *,
    method: Literal["exact", "cyclic", "monte_carlo"] = "monte_carlo",
    draws: int = 10000,
    seed: int = 34881,
) -> float:
    """One-sided canonical-order test under exchangeability, including ties.

    Score the whole concatenation with fixed separators. Use cyclic shifts only
    under rotation invariance. Random draws include a plus-one correction.
    """
    canonical = tuple(items)
    n = len(canonical)
    if n < 2 or not all(canonical):
        raise ValueError("Need at least two nonempty items")
    observed = _logp(log_probability(canonical))

    def extreme(order: tuple[str, ...]) -> bool:
        return _logp(log_probability(order)) >= observed

    if method == "cyclic":
        return (
            1 + sum(extreme(canonical[i:] + canonical[:i]) for i in range(1, n))
        ) / n
    if method == "exact":
        if n > 9:
            raise ValueError("Use Monte Carlo above nine items")
        orders = itertools.permutations(canonical)
        next(orders)
        return (1 + sum(map(extreme, orders))) / math.factorial(n)
    if method != "monte_carlo" or type(draws) is not int or draws < 1:
        raise ValueError("Invalid permutation method or count")
    rng = random.Random(seed)
    return (1 + sum(extreme(tuple(rng.sample(canonical, n))) for _ in range(draws))) / (
        draws + 1
    )


def min_k_percent_prob(token_log_probs: Sequence[float], k: float = 20.0) -> float:
    """Mean of the lowest floor(k percent) token log probabilities, at least one."""
    if not token_log_probs or not 0 < k <= 100:
        raise ValueError("Expected tokens and a percentage in (0,100]")
    count = max(1, math.floor(len(token_log_probs) * k / 100))
    return math.fsum(sorted(map(_logp, token_log_probs))[:count]) / count


def canary_gap(verbatim: float, variable_renamed_twin: float) -> float:
    return _logp(verbatim) - _logp(variable_renamed_twin)


def manifold_residual(
    observed_score: float, atlas_predicted_score: float, residual_std: float
) -> float:
    if residual_std <= 0 or not all(
        map(math.isfinite, (observed_score, atlas_predicted_score, residual_std))
    ):
        raise ValueError("Expected finite scores and positive residual scale")
    return (observed_score - atlas_predicted_score) / residual_std


@dataclass(frozen=True)
class DonorQuarantineDecision:
    order_flag: bool
    canary_flag: bool
    residual_flag: bool

    @property
    def quarantined(self) -> bool:
        return self.order_flag or self.canary_flag or self.residual_flag


def donor_quarantine(
    *,
    p_value: float,
    min_k_score: float,
    gap: float,
    residual: float,
    min_k_threshold: float,
    gap_threshold: float,
    alpha: float = 0.01,
) -> DonorQuarantineDecision:
    """Freeze both canary cutoffs on clean controls before screening donors.

    Alpha applies to the order test alone. Validate the union on separate decoys.
    """
    if (
        not 0 <= p_value <= 1
        or not 0 < alpha < 1
        or not all(map(math.isfinite, (gap, residual, gap_threshold)))
    ):
        raise ValueError("Invalid screening statistics")
    return DonorQuarantineDecision(
        p_value <= alpha,
        _logp(min_k_score) > _logp(min_k_threshold) and gap > gap_threshold,
        residual > 3.0,
    )


if __name__ == "__main__":
    print(certificate_json(), end="")
