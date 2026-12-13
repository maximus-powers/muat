"""Verified family-bound scorers for the generalist confirmatory panel.

Text overlap (ROUGE-L) is kept strictly as a descriptive diagnostic.
Confirmatory scores are binary and bound explicitly by `(family_id, label_type)`
at reservation time (never by reference length alone):
- `code_execution`: sandboxed execution requiring hidden `private_test_cases`
  (public-only code items are isolated as `public_code_diagnostic`),
- `numeric_exact`: exact rational equality of the extracted final number
  (`#### x`, balanced `\\boxed{x}`, `answer is x`, or a standalone number),
  with strict 3-digit comma grouping (`"1,2"` rejected) and `\\frac{a}{b}`,
- `class_label`: strict whole-answer categorical / option-letter match
  (numeric class labels like `"1"` or `"0"` are categorical, never arithmetic),
- `exact_answer`: strict whole final answer match for factual entities / spans
  without stripping code or operator punctuation (`()[]{}=;<>+-*/`),
- `instruction_constraints`: deterministic checks of declared constraints.
Free-form generation, summarization, question generation, and unit-test-free
code families are bound to `unverifiable`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

KIND_CODE = "code_execution"
KIND_PUBLIC_CODE_DIAGNOSTIC = "public_code_diagnostic"
KIND_NUMERIC = "numeric_exact"
KIND_CLASS_LABEL = "class_label"
KIND_EXACT = "exact_answer"
KIND_CONSTRAINTS = "instruction_constraints"
KIND_UNVERIFIABLE = "unverifiable"
VERIFIED_KINDS: tuple[str, ...] = (
    KIND_CODE,
    KIND_NUMERIC,
    KIND_CLASS_LABEL,
    KIND_EXACT,
    KIND_CONSTRAINTS,
)
MAX_EXACT_ANSWER_WORDS = 8
MAX_EXACT_ANSWER_CHARS = 80
MAX_CLASS_LABEL_WORDS = 4
MAX_CLASS_LABEL_CHARS = 40

# Explicit per-family binding for all 32 registered multi-domain families.
FAMILY_SCORER_BINDINGS: dict[str, str] = {
    # coding (8): unit-test-free code/text -> unverifiable; leetcode/scan verified
    "coding:code_alpaca": KIND_UNVERIFIABLE,
    "coding:conala": KIND_UNVERIFIABLE,
    "coding:leetcode": KIND_NUMERIC,
    "coding:logic2text": KIND_UNVERIFIABLE,
    "coding:magicoder_oss": KIND_UNVERIFIABLE,
    "coding:scan": KIND_EXACT,
    "coding:self_oss_instruct_sc2": KIND_UNVERIFIABLE,
    "coding:splash": KIND_UNVERIFIABLE,
    # science_math (8): sciq question-gen -> unverifiable; 7 numeric/class families
    "science_math:aqua_mathqa": KIND_CLASS_LABEL,
    "science_math:mathematics_dataset": "numeric_or_class",
    "science_math:mawps_asdiv": KIND_NUMERIC,
    "science_math:pubmed_qa": KIND_CLASS_LABEL,
    "science_math:quarel": KIND_CLASS_LABEL,
    "science_math:quartz": KIND_CLASS_LABEL,
    "science_math:sciq": KIND_UNVERIFIABLE,
    "science_math:scitail": KIND_CLASS_LABEL,
    # general_knowledge (8): sentence/question-gen -> unverifiable; 5 class/entity
    "general_knowledge:hotpotqa": KIND_UNVERIFIABLE,
    "general_knowledge:hybridqa": KIND_CLASS_LABEL,
    "general_knowledge:jeopardy": KIND_EXACT,
    "general_knowledge:multirc": KIND_CLASS_LABEL,
    "general_knowledge:natural_questions": KIND_EXACT,
    "general_knowledge:squad": KIND_UNVERIFIABLE,
    "general_knowledge:strategyqa": KIND_UNVERIFIABLE,
    "general_knowledge:web_questions": KIND_EXACT,
    # knowledge_work_if (8): summarization/rewrite/decomp -> unverifiable; 4 class/span
    "knowledge_work_if:ag_news": KIND_CLASS_LABEL,
    "knowledge_work_if:air_dialogue": KIND_UNVERIFIABLE,
    "knowledge_work_if:break": KIND_UNVERIFIABLE,
    "knowledge_work_if:gigaword": KIND_UNVERIFIABLE,
    "knowledge_work_if:jfleg": KIND_UNVERIFIABLE,
    "knowledge_work_if:mnli": KIND_CLASS_LABEL,
    "knowledge_work_if:paws": KIND_CLASS_LABEL,
    "knowledge_work_if:torque": KIND_EXACT,
}

_INT_GROUPED = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_RAT_BODY = rf"[-+]?{_INT_GROUPED}(?:\.\d+)?(?:/[-+]?{_INT_GROUPED})?"
_NUM_TOKEN_RE = re.compile(rf"(?<!\d\.)(?<![\w,])({_RAT_BODY})(?!\.\d)(?![\w,])")
_GROUPED_PART = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_GROUPED_RAT_RE = re.compile(rf"^{_GROUPED_PART}(?:\s*/\s*{_GROUPED_PART})?$")
_ANSWER_SPAN_RE = re.compile(
    r"(?:final\s+answer(?:\s+is)?|the\s+answer\s+is|answer)\s*[:=\-]\s*(.+)",
    re.IGNORECASE,
)
_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?:final\s+answer(?:\s+is)?|the\s+answer\s+is|answer)\s*[:=\-]\s*",
    re.IGNORECASE,
)
_CODE_SYNTAX_RE = re.compile(
    r"[()\[\]{}=;<>]|^\s*(?:def|class|return|import|from|select)\b", re.IGNORECASE
)
_SYNTHETIC_FAMILY_RE = re.compile(r"^[a-z_]+:family\d+$")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


def extract_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}` with balanced nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    idx, depth, chars = start + len("\\boxed{"), 1, []
    while idx < len(text):
        ch = text[idx]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return "".join(chars).strip()
        chars.append(ch)
        idx += 1
    return None


def _explicit_final_span(text: str) -> str | None:
    if "####" in text:
        tail = text.rsplit("####", 1)[1].splitlines()[0].strip()
        return tail or ""
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    hits = list(_ANSWER_SPAN_RE.finditer(text))
    if hits:
        return hits[-1].group(1).splitlines()[0].strip()
    return None


def parse_number(text: str) -> Fraction | None:
    """Exact rational value (`1,234`, `-0.5`, `+5`, `1/7`, `\\frac{1}{2}`)."""
    s = text.strip()
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\!", "").strip()
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].strip()
    if not s:
        return None
    if "," in s and not _GROUPED_RAT_RE.fullmatch(s):
        return None
    token = s.replace(",", "").replace(" ", "")
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:/[-+]?\d+)?", token):
        return None
    try:
        if "/" in token:
            num, den = token.split("/", 1)
            if int(den) == 0:
                return None
            return Fraction(Fraction(num), int(den))
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _single_or_last_standalone_number(span: str) -> Fraction | None:
    direct = parse_number(span)
    if direct is not None:
        return direct
    if "," in span:
        cleaned = re.sub(_INT_GROUPED, "", span)
        if re.search(r"\d\s*,\s*\d", span) or "," in cleaned:
            if any(
                not _GROUPED_RAT_RE.fullmatch(tok.strip("$. "))
                for tok in span.split()
                if "," in tok and any(c.isdigit() for c in tok)
            ):
                return None
    matches = _NUM_TOKEN_RE.findall(span)
    return parse_number(matches[-1]) if matches else None


def extract_final_number(text: str) -> Fraction | None:
    """`#### x`, balanced `\\boxed{x}`, or `answer: x`; no fallback past markers."""
    span = _explicit_final_span(text)
    if span is not None:
        return _single_or_last_standalone_number(span)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    return _single_or_last_standalone_number(lines[-1])


def reference_number(reference: str) -> Fraction | None:
    """A reference counts as numeric only when it is (or ends in) one number."""
    if "####" in reference:
        return parse_number(reference.rsplit("####", 1)[1])
    boxed = extract_boxed(reference)
    if boxed is not None:
        return parse_number(boxed)
    return parse_number(reference)


def score_numeric(prediction: str, reference: str) -> float:
    gold = reference_number(reference)
    if gold is None:
        raise ValueError(f"Reference {reference!r} is not a single number.")
    pred = extract_final_number(prediction)
    return 1.0 if pred is not None and pred == gold else 0.0


def normalize_answer(text: str) -> str:
    """Lowercase and collapse whitespace without stripping code/math symbols."""
    collapsed = " ".join(text.strip().lower().split())
    if len(collapsed) >= 2 and collapsed[0] == collapsed[-1] and collapsed[0] in "\"'":
        collapsed = collapsed[1:-1].strip()
    if collapsed.endswith(".") and not _CODE_SYNTAX_RE.search(collapsed):
        collapsed = collapsed[:-1].rstrip()
    return collapsed


def extract_whole_final_answer(prediction: str) -> str:
    """Explicit `\\boxed{...}` / `Answer:` span, else the whole trimmed output."""
    span = _explicit_final_span(prediction)
    if span is not None:
        return normalize_answer(span)
    stripped = _ANSWER_PREFIX_RE.sub("", prediction.strip())
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return normalize_answer(lines[0])
    return normalize_answer(" ".join(lines))


def score_exact_answer(prediction: str, reference: str) -> float:
    gold = normalize_answer(reference)
    if not gold:
        raise ValueError("Empty exact-answer reference.")
    return 1.0 if extract_whole_final_answer(prediction) == gold else 0.0


def _normalize_class_token(text: str) -> str:
    norm = normalize_answer(text)
    m = re.fullmatch(r"\(([a-z0-9])\)", norm)
    return m.group(1) if m else norm


def score_class_label(prediction: str, reference: str) -> float:
    """Strict whole-label categorical match (numeric class ids stay categorical)."""
    gold = _normalize_class_token(reference)
    if not gold:
        raise ValueError("Empty class-label reference.")
    pred = _normalize_class_token(extract_whole_final_answer(prediction))
    return 1.0 if pred == gold else 0.0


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


def _valid_short_span(reference: str, *, allow_symbolic: bool = False) -> bool:
    norm = normalize_answer(reference)
    if not norm or "\n" in reference.strip():
        return False
    if not allow_symbolic and _CODE_SYNTAX_RE.search(reference):
        return False
    max_words = 32 if allow_symbolic else MAX_EXACT_ANSWER_WORDS
    max_chars = 240 if allow_symbolic else MAX_EXACT_ANSWER_CHARS
    return len(norm.split()) <= max_words and len(norm) <= max_chars


def _valid_class_label(reference: str) -> bool:
    norm = _normalize_class_token(reference)
    if not norm or "\n" in reference.strip() or _CODE_SYNTAX_RE.search(reference):
        return False
    return (
        len(norm.split()) <= MAX_CLASS_LABEL_WORDS
        and len(norm) <= MAX_CLASS_LABEL_CHARS
    )


def infer_scorer_kind(
    gold: Mapping[str, Any], *, family_id: str | None = None
) -> str:
    """Resolve the verified scorer from explicit family binding + label validity."""
    if gold.get("tests"):
        if gold.get("has_private_tests", True):
            return KIND_CODE
        return KIND_PUBLIC_CODE_DIAGNOSTIC
    if gold.get("constraints"):
        return KIND_CONSTRAINTS

    fam = str(family_id or gold.get("family_id") or "").strip()
    reference = str(gold.get("reference") or "")
    if not reference.strip():
        return KIND_UNVERIFIABLE

    if fam in FAMILY_SCORER_BINDINGS:
        bound = FAMILY_SCORER_BINDINGS[fam]
        if bound == KIND_UNVERIFIABLE:
            return KIND_UNVERIFIABLE
        if bound == KIND_NUMERIC:
            ok = reference_number(reference) is not None
            return KIND_NUMERIC if ok else KIND_UNVERIFIABLE
        if bound == "numeric_or_class":
            if reference_number(reference) is not None:
                return KIND_NUMERIC
            ok = _valid_class_label(reference)
            return KIND_CLASS_LABEL if ok else KIND_UNVERIFIABLE
        if bound == KIND_CLASS_LABEL:
            ok = _valid_class_label(reference)
            return KIND_CLASS_LABEL if ok else KIND_UNVERIFIABLE
        if bound == KIND_EXACT:
            allow_sym = fam == "coding:scan"
            ok = _valid_short_span(reference, allow_symbolic=allow_sym)
            return KIND_EXACT if ok else KIND_UNVERIFIABLE
        raise ValueError(f"Unsupported bound scorer {bound!r} for {fam!r}.")

    if fam and ":" in fam and not _SYNTHETIC_FAMILY_RE.match(fam):
        raise KeyError(f"Unbound production family_id {fam!r}.")

    declared = str(gold.get("label_type") or "").strip()
    if declared in (KIND_CLASS_LABEL, KIND_NUMERIC, KIND_EXACT, KIND_UNVERIFIABLE):
        return declared
    if reference_number(reference) is not None:
        return KIND_NUMERIC
    if _valid_short_span(reference):
        return KIND_EXACT
    return KIND_UNVERIFIABLE


def score_verified(kind: str, prediction: str, gold: Mapping[str, Any]) -> float:
    """Binary confirmatory score for one item under its fixed scorer kind."""
    if kind == KIND_CODE:
        return score_code(prediction, gold)
    if kind == KIND_NUMERIC:
        return score_numeric(prediction, str(gold["reference"]))
    if kind == KIND_CLASS_LABEL:
        return score_class_label(prediction, str(gold["reference"]))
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
