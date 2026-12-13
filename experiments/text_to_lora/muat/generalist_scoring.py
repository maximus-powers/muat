"""Verified task-specific scorers for the generalist confirmatory panel.

Text overlap (ROUGE-L) is kept only as a descriptive diagnostic: it gives
`1.0` to `"-5"` vs `"+5"`, `"1/7"` vs `"1.7"`, and `"return x - y"` vs
`"return x + y"`. Confirmatory scores are binary and come from one of:
- `code_execution`: sandboxed execution against the item's hidden tests,
- `numeric_exact`: exact rational equality of the extracted final number
  (`#### x`, `\\boxed{x}`, `answer is x`, or the last number in the text),
- `exact_answer`: normalized exact match of the extracted short answer,
- `instruction_constraints`: deterministic checks of declared constraints.
Items whose reference fits none of these are `unverifiable` and stay out of
the confirmatory score. The scorer kind is fixed from the sealed gold at
reservation time, before any model output exists.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

KIND_CODE = "code_execution"
KIND_NUMERIC = "numeric_exact"
KIND_EXACT = "exact_answer"
KIND_CONSTRAINTS = "instruction_constraints"
KIND_UNVERIFIABLE = "unverifiable"
VERIFIED_KINDS: tuple[str, ...] = (
    KIND_CODE,
    KIND_NUMERIC,
    KIND_EXACT,
    KIND_CONSTRAINTS,
)
MAX_EXACT_ANSWER_WORDS = 8
MAX_EXACT_ANSWER_CHARS = 80

_NUM = r"[-+]?(?:\d[\d,]*)?\.?\d+(?:/\d+)?"
_NUMBER_RE = re.compile(_NUM)
_WHOLE_NUMBER_RE = re.compile(rf"^\s*\$?\s*({_NUM})\s*\$?\s*\.?\s*$")
_HASH_RE = re.compile(rf"####\s*\$?\s*({_NUM})")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_ANSWER_IS_RE = re.compile(rf"answer\s*(?:is|:)\s*\$?\s*({_NUM})", re.IGNORECASE)
_ANSWER_PREFIX_RE = re.compile(r"^\s*(?:final\s+)?answer\s*[:\-]\s*", re.IGNORECASE)
_EDGE_PUNCT = " \t\n\"'`.,;:!?()[]{}"
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


def parse_number(text: str) -> Fraction | None:
    """Exact rational value of a number token (`1,000`, `-0.5`, `+5`, `1/7`)."""
    token = text.strip().replace(",", "")
    if not token:
        return None
    try:
        if "/" in token:
            num, den = token.split("/", 1)
            if not den.strip("+-").isdigit() or int(den) == 0:
                return None
            return Fraction(Fraction(num), int(den))
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def extract_final_number(text: str) -> Fraction | None:
    """`#### x`, then `\\boxed{x}`, then `answer is x`, then the last number."""
    for pattern in (_HASH_RE, _BOXED_RE, _ANSWER_IS_RE):
        found = pattern.findall(text)
        if found:
            value = parse_number(found[-1])
            if value is not None:
                return value
    numbers = _NUMBER_RE.findall(text)
    return parse_number(numbers[-1]) if numbers else None


def reference_number(reference: str) -> Fraction | None:
    """A reference counts as numeric only when it is (or ends in) one number."""
    for pattern in (_HASH_RE, _BOXED_RE):
        found = pattern.findall(reference)
        if found:
            return parse_number(found[-1])
    match = _WHOLE_NUMBER_RE.match(reference)
    return parse_number(match.group(1)) if match else None


def score_numeric(prediction: str, reference: str) -> float:
    gold = reference_number(reference)
    if gold is None:
        raise ValueError(f"Reference {reference!r} is not a single number.")
    pred = extract_final_number(prediction)
    return 1.0 if pred is not None and pred == gold else 0.0


def normalize_answer(text: str) -> str:
    """Lowercase, collapse whitespace, strip edge punctuation (keeps `+`/`-`)."""
    return " ".join(text.lower().split()).strip(_EDGE_PUNCT)


def extract_short_answer(prediction: str) -> str:
    """First non-empty line with an optional `Answer:` prefix removed."""
    for line in prediction.splitlines():
        if line.strip():
            return normalize_answer(_ANSWER_PREFIX_RE.sub("", line))
    return ""


def score_exact_answer(prediction: str, reference: str) -> float:
    gold = normalize_answer(reference)
    if not gold:
        raise ValueError("Empty exact-answer reference.")
    whole = normalize_answer(_ANSWER_PREFIX_RE.sub("", prediction))
    return 1.0 if gold in (whole, extract_short_answer(prediction)) else 0.0


def check_constraints(text: str, constraints: Mapping[str, Any]) -> dict[str, bool]:
    """Evaluate each declared constraint; unknown constraint names raise."""
    words = text.split()
    lowered = text.lower()
    sentences = _SENTENCE_RE.findall(text)
    bullets = [ln for ln in text.splitlines() if ln.lstrip().startswith(("-", "*"))]
    checks: dict[str, bool] = {}
    for name, value in sorted(constraints.items()):
        if name == "max_words":
            checks[name] = len(words) <= int(value)
        elif name == "min_words":
            checks[name] = len(words) >= int(value)
        elif name == "max_sentences":
            checks[name] = len(sentences) <= int(value)
        elif name == "min_sentences":
            checks[name] = len(sentences) >= int(value)
        elif name == "required_keywords":
            checks[name] = all(
                re.search(rf"\b{re.escape(str(k).lower())}\b", lowered) for k in value
            )
        elif name == "forbidden_keywords":
            checks[name] = not any(
                re.search(rf"\b{re.escape(str(k).lower())}\b", lowered) for k in value
            )
        elif name == "forbidden_chars":
            checks[name] = not any(ch in text for ch in str(value))
        elif name == "bullet_count":
            checks[name] = len(bullets) == int(value)
        elif name == "json":
            checks[name] = _is_json(text) == bool(value)
        elif name == "starts_with":
            checks[name] = text.strip().startswith(str(value))
        elif name == "ends_with":
            checks[name] = text.strip().endswith(str(value))
        elif name == "lowercase":
            checks[name] = (text == text.lower()) == bool(value)
        elif name == "uppercase":
            checks[name] = (text == text.upper()) == bool(value)
        else:
            raise ValueError(f"Unknown instruction constraint {name!r}.")
    return checks


def _is_json(text: str) -> bool:
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`")
        body = body[4:] if body.lower().startswith("json") else body
    try:
        json.loads(body)
    except ValueError:
        return False
    return True


def score_constraints(prediction: str, constraints: Mapping[str, Any]) -> float:
    if not constraints:
        raise ValueError("instruction_constraints items need constraints.")
    return 1.0 if all(check_constraints(prediction, constraints).values()) else 0.0


def score_code(prediction: str, gold: Mapping[str, Any]) -> float:
    """Sandboxed execution against hidden tests; never text overlap."""
    from .code_sandbox import extract_code_block, grade_livecodebench_item

    code = extract_code_block(prediction).strip()
    if not code:
        return 0.0
    return 1.0 if grade_livecodebench_item(code, gold)["passed"] else 0.0


def infer_scorer_kind(gold: Mapping[str, Any]) -> str:
    """Pick the verified scorer from the sealed gold record's format."""
    if gold.get("tests"):
        return KIND_CODE
    if gold.get("constraints"):
        return KIND_CONSTRAINTS
    reference = str(gold.get("reference") or "")
    if not reference.strip():
        return KIND_UNVERIFIABLE
    if reference_number(reference) is not None:
        return KIND_NUMERIC
    short = normalize_answer(reference)
    if (
        short
        and len(short.split()) <= MAX_EXACT_ANSWER_WORDS
        and len(short) <= MAX_EXACT_ANSWER_CHARS
        and "\n" not in reference.strip()
    ):
        return KIND_EXACT
    return KIND_UNVERIFIABLE


def score_verified(kind: str, prediction: str, gold: Mapping[str, Any]) -> float:
    """Binary confirmatory score for one item under its fixed scorer kind."""
    if kind == KIND_CODE:
        return score_code(prediction, gold)
    if kind == KIND_NUMERIC:
        return score_numeric(prediction, str(gold["reference"]))
    if kind == KIND_EXACT:
        return score_exact_answer(prediction, str(gold["reference"]))
    if kind == KIND_CONSTRAINTS:
        return score_constraints(prediction, gold["constraints"])
    raise ValueError(f"Kind {kind!r} has no verified scorer.")


def rouge_l_diagnostic(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Mean ROUGE-L F1 (descriptive only; never a confirmatory score)."""
    from rouge_score import rouge_scorer

    if not predictions:
        return 0.0
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    vals = [
        scorer.score(ref, pred)["rougeL"].fmeasure if pred.strip() else 0.0
        for pred, ref in zip(predictions, references, strict=True)
    ]
    return sum(vals) / len(vals)
