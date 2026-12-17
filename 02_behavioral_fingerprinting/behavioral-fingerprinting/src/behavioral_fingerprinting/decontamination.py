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

import numpy as np
from numpy.typing import NDArray

from .rosetta_probes import RosettaProbeBank

GRAM_SIZES = (8, 13)
BENCHMARKS = (
    "livecodebench",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench_hard",
    "math_500",
    "aime_2024_2025",
    "minerva_math",
    "gpqa_diamond",
    "mmlu_pro",
    "musr_zebralogic",
    "ifeval",
    "gsm8k",
    "arc_challenge",
)
Vector = NDArray[np.float64]
Embedding = Callable[[str], Sequence[float] | Vector]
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


def _grams(normalized: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", normalized)
    return {
        tuple(tokens[i : i + n]) for n in GRAM_SIZES for i in range(len(tokens) - n + 1)
    }


def _windows(normalized: str) -> set[str]:
    return {normalized[i : i + 50] for i in range(len(normalized) - 49)}


def _tree_hash(tree: ast.Module) -> str:
    names: dict[str, str] = {}

    def rename(name: str) -> str:
        return names.setdefault(name, f"v{len(names)}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = rename(node.id)
        elif isinstance(node, ast.arg):
            node.arg = rename(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.name = rename(node.name)
    return sha256(ast.dump(tree).encode()).hexdigest()


def _symbolic_expression(text: str) -> str:
    """Translate simple mathematical notation to parseable expressions, never evaluate."""
    text = text.replace("^", "**").replace(r"\cdot", "*").replace(r"\times", "*")
    text = re.sub(r"\*\*\{([^{}]+)\}", r"**(\1)", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", text)
    return re.sub(r"(?<![<>=!])=(?!=)", "==", text)


def _syntax(text: str) -> set[str]:
    """Hash Python trees and symbolic expressions with consistent renaming."""
    snippets = [
        text,
        *re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE),
    ]
    snippets.extend(re.findall(r"^Python: (.+?)(?:\. |$)", text, re.MULTILINE))
    math_spans = re.findall(r"\$([^$\n]+)\$", text)
    math_spans.extend(re.findall(r"\\\((.+?)\\\)", text))
    math_spans.extend(re.findall(r"\\\[(.+?)\\\]", text))
    if "\n" not in text:
        math_spans.append(text)
    snippets.extend(map(_symbolic_expression, math_spans))
    hashes: set[str] = set()
    for snippet in set(snippets):
        code = unicodedata.normalize("NFKC", textwrap.dedent(snippet).strip())
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            continue
        if not any(
            isinstance(
                n,
                (
                    ast.BinOp,
                    ast.Compare,
                    ast.Call,
                    ast.Assign,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.Lambda,
                ),
            )
            for n in ast.walk(tree)
        ):
            continue
        hashes.add(_tree_hash(tree))
    return hashes


@dataclass(frozen=True)
class OverlapReport:
    exact_overlap_count: int
    ngram_overlap_count: int
    verbatim50_overlap_count: int
    ast_overlap_count: int
    max_sim: float
    tau_decontam: float

    @property
    def passed(self) -> bool:
        return (
            self.exact_overlap_count
            == self.ngram_overlap_count
            == self.verbatim50_overlap_count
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


def _unit(vector: Vector) -> Vector:
    if vector.ndim != 1:
        raise ValueError("Expected an embedding vector")
    norm = float(np.linalg.norm(vector))
    if not 0 < norm < math.inf:
        raise ValueError("Expected a finite nonzero embedding")
    return vector / norm


def hashed_lexical_projection(text: str) -> Vector:
    """Offline JL sign projection of words and character trigrams for lexical cosine.

    SHA-256 supplies deterministic signs. Semantic screening requires a separate
    dense encoder supplied to scan_overlap via embed.
    """
    text = _normalize(text)
    features = Counter("w:" + word for word in re.findall(r"\w+|[^\w\s]", text))
    features.update("c:" + text[i : i + 3] for i in range(len(text) - 2))
    vector = np.zeros(256, dtype=np.float64)
    for feature, count in sorted(features.items()):
        bits = np.unpackbits(
            np.frombuffer(sha256(feature.encode()).digest(), dtype=np.uint8)
        )
        weight = 2 if feature.startswith("w:") else 1
        vector += weight * math.sqrt(count) * (2.0 * bits - 1.0)
    return _unit(vector)


# Keep the original public name for callers replaying frozen certificates.
dense_projection = hashed_lexical_projection


def scan_overlap(
    banks: Bank,
    signatures: Bank,
    tau_decontam: float = TAU_DECONTAM,
    *,
    embed: Embedding | None = None,
) -> OverlapReport:
    """Count hits per pair. Cosine defaults to the hashed lexical JL projection.

    For semantic cosine pass a dense encoder of normalized text. Its vectors
    must be finite, nonzero, one-dimensional and of constant width.
    """
    if embed is not None and not callable(embed):
        raise ValueError("Expected a callable embedding encoder")
    if not 0 < tau_decontam <= 1:
        raise ValueError("Invalid cosine threshold")
    left, right = _documents(banks), _documents(signatures)
    docs = left + right
    normalized = [_normalize(s) for s in docs]
    grams = [_grams(s) for s in normalized]
    syntax = [_syntax(s) for s in docs]
    windows = [_windows(s) for s in normalized]
    vectors = [
        hashed_lexical_projection(s)
        if embed is None
        else _unit(np.asarray(embed(s), dtype=np.float64))
        for s in normalized
    ]
    if any(v.shape != vectors[0].shape for v in vectors):
        raise ValueError("Expected a consistent embedding dimension")
    exact = ngram = verbatim = ast_hits = 0
    maximum = -1.0
    for i in range(len(left)):
        for j in range(len(left), len(docs)):
            exact += normalized[i] == normalized[j]
            ngram += not grams[i].isdisjoint(grams[j])
            ast_hits += not syntax[i].isdisjoint(syntax[j])
            verbatim += not windows[i].isdisjoint(windows[j])
            cosine = float(np.dot(vectors[i], vectors[j]))
            maximum = min(1.0, max(maximum, cosine))
    return OverlapReport(exact, ngram, verbatim, ast_hits, maximum, tau_decontam)


def blinded_preclaim_cpu_decontamination_check(
    banks: Bank,
    signatures: Bank,
    *,
    claims: int,
    tau_decontam: float = TAU_DECONTAM,
    embed: Embedding | None = None,
) -> OverlapReport:
    """Check blinded inputs before the caller can reserve a single-use evaluation."""
    if type(claims) is not int or claims != 0:
        raise RuntimeError("Expected zero claims before screening")
    report = scan_overlap(banks, signatures, tau_decontam, embed=embed)
    if not report.passed:
        raise RuntimeError(f"Blinded screening failed: {report}")
    return report


def canonical_banks() -> dict[str, tuple[str, ...]]:
    """Prioritize benchmark formats and remove shared shingles before certification."""
    blocked: set[tuple[str, ...]] = set()
    windows: set[str] = set()
    clean: dict[str, tuple[str, ...]] = {}
    for name, group in [
        ("formats", _documents(BENCHMARK_FORMATS)),
        *_source_banks().items(),
    ]:
        kept = tuple(
            s
            for s in group
            if blocked.isdisjoint(_grams(_normalize(s)))
            and windows.isdisjoint(_windows(_normalize(s)))
        )
        for text in kept:
            blocked.update(_grams(_normalize(text)))
            windows.update(_windows(_normalize(text)))
        if name != "formats":
            clean[name] = kept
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
        "gram_units": "alphanumeric word tokens with underscores",
        "verbatim_characters": 50,
        "embedding": "SHA-256 sign projection of words and character trigrams, 256 dimensions",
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


@dataclass(frozen=True)
class BenchmarkEligibility:
    gap: float
    eligible: bool


def per_benchmark_mink_eligibility_matrix(
    canaries: Mapping[str, Mapping[str, tuple[Sequence[float], Sequence[float]]]],
    *,
    k: float = 20.0,
    gap_threshold: float = 2.0,
) -> dict[str, dict[str, BenchmarkEligibility]]:
    """Map donor and suite to the Min-K% gap against its isomorphic twin."""
    if not canaries or not 0 <= gap_threshold < math.inf:
        raise ValueError("Expected donors and a finite nonnegative cutoff")
    matrix: dict[str, dict[str, BenchmarkEligibility]] = {}
    for donor, pairs in canaries.items():
        if not donor or set(pairs) != set(BENCHMARKS):
            raise ValueError("Each donor requires a canary pair for every benchmark")
        matrix[donor] = {}
        for suite in BENCHMARKS:
            original, twin = pairs[suite]
            gap = canary_gap(
                min_k_percent_prob(original, k), min_k_percent_prob(twin, k)
            )
            matrix[donor][suite] = BenchmarkEligibility(gap, gap <= gap_threshold)
    return matrix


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
