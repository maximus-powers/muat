"""Exact final-answer extraction and grading for the text benchmarks.

Standard library only. Every grader reads one explicit final-answer span
(`####`, the last balanced `\\boxed{...}`, or an `Answer:` style line) and
compares it exactly: rationals with `Fraction` equality, choice letters and
boolean words only as standalone tokens, and strings after a fixed
normalization. No substring matching and no relative tolerance on GSM8K or
MATH-500.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

_INT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_NUM_TOKEN = re.compile(
    rf"(?<![\w.])-?{_INT}(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/{_INT})?(?![\w])"
)
_FINAL_PHRASE = re.compile(
    r"(?:final answer(?: is)?|the answer is|answer\s*:)\s*[:=]?\s*(.*)", re.I
)
_PAREN_LETTER = re.compile(r"\(([A-Z])\)")
_BOOL_WORDS = ("true", "false", "yes", "no", "valid", "invalid")
_BOOL_TOKEN = re.compile(r"\b(" + "|".join(_BOOL_WORDS) + r")\b", re.I)
_STRICT_BOOL_TOKEN = re.compile(r"\b(true|false|yes|no)\b", re.I)
_GROUPED_PART = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
_GROUPED_RAT = re.compile(rf"^{_GROUPED_PART}(?:\s*/\s*{_GROUPED_PART})?$")


def extract_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}` with balanced braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth, out = start + len("\\boxed{"), 1, []
    while i < len(text):
        ch = text[i]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return "".join(out).strip()
        out.append(ch)
        i += 1
    return None


def final_phrase_span(text: str) -> str | None:
    """Rest of the line after the last `final answer` / `answer:` phrase."""
    hits = list(_FINAL_PHRASE.finditer(text))
    if not hits:
        return None
    span = hits[-1].group(1).splitlines()[0].strip() if hits[-1].group(1) else ""
    return span or None


def _strip_number(s: str) -> str | None:
    s = s.strip().replace("\\$", "").replace("$", "").replace("\\!", "").rstrip(".")
    if "," in s and not _GROUPED_RAT.fullmatch(s):
        return None
    return s.replace(",", "").replace(" ", "")


def parse_rational(s: str | None) -> Fraction | None:
    """`'1,234'`, `'-0.5'`, `'3/4'`, `'\\frac{3}{4}'`, `'2e3'` -> `Fraction`."""
    if s is None:
        return None
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    cleaned = _strip_number(s)
    if cleaned is None:
        return None
    s = cleaned.lstrip("+")
    if not s or not re.fullmatch(r"-?[\d.]+(?:[eE][-+]?\d+)?(?:/-?[\d.]+)?", s):
        return None
    try:
        num, _, den = s.partition("/")
        val = Fraction(num) / Fraction(den) if den else Fraction(num)
    except (ValueError, ZeroDivisionError):
        return None
    return val


def last_number(text: str) -> Fraction | None:
    hits = _NUM_TOKEN.findall(text)
    return parse_rational(hits[-1]) if hits else None


def extract_gsm8k(text: str) -> Fraction | None:
    """`####` answer, else last box, else final-answer phrase, else last number."""
    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        hits = _NUM_TOKEN.findall(tail)
        return parse_rational(hits[0]) if hits else None
    boxed = extract_boxed(text)
    if boxed is not None:
        return parse_rational(boxed) or last_number(boxed)
    span = final_phrase_span(text)
    if span is not None:
        hits = _NUM_TOKEN.findall(span)
        return parse_rational(hits[0]) if hits else None
    return last_number(text)


def grade_gsm8k(gold: Any, text: str) -> tuple[Fraction | None, bool]:
    pred = extract_gsm8k(text)
    want = parse_rational(str(gold))
    return pred, pred is not None and want is not None and pred == want


def normalize_math(ans: str) -> str:
    """Canonical string for a LaTeX answer (fractions written as `a/b`)."""
    s = ans.strip().strip("$")
    for token in ("\\!", "\\left", "\\right", "\\,", "\\;", "^\\circ", "^{\\circ}"):
        s = s.replace(token, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\1/\2", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"(\d)\.0+$", r"\1", s)
    return s.rstrip(".")


def extract_math(text: str) -> str | None:
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    for line in reversed(text.splitlines()):
        m = re.match(r"\s*final answer\s*[:=]\s*(.+)", line, re.I)
        if m:
            return m.group(1).strip()
    return None


def math_equal(pred: str, gold: str) -> bool:
    a, b = normalize_math(pred), normalize_math(gold)
    if re.search(r",\s", pred) or re.search(r",\s", gold):
        return a == b
    ra, rb = parse_rational(a), parse_rational(b)
    if ra is not None and rb is not None:
        return ra == rb
    return a == b


def grade_math(gold: Any, text: str) -> tuple[str | None, bool]:
    pred = extract_math(text)
    return pred, pred is not None and math_equal(pred, str(gold))


def _float(s: str) -> float | None:
    r = parse_rational(s)
    if r is not None:
        return float(r)
    cleaned = _strip_number(s)
    if cleaned is None:
        return None
    m = re.fullmatch(
        r"(-?[\d.]+)\s*(?:\\times|\*|x)\s*10\^\{?(-?\d+)\}?", cleaned
    )
    if m:
        try:
            return float(m.group(1)) * 10.0 ** int(m.group(2))
        except ValueError:
            return None
    return None


def _as_list(s: str) -> list[str] | None:
    s = s.strip()
    if len(s) >= 2 and s[0] in "[(" and s[-1] in "])" and "," in s:
        return [x.strip() for x in s[1:-1].split(",")]
    return None


def _scalar_equal(pred: str, gold: str) -> bool:
    rg, rp = parse_rational(normalize_math(gold)), parse_rational(normalize_math(pred))
    if rg is not None and rp is not None and rg == rp:
        return True
    fg, fp = _float(normalize_math(gold)), _float(normalize_math(pred))
    if fg is not None and fp is not None:
        return math.isclose(fp, fg, rel_tol=1e-6, abs_tol=1e-12)
    return _norm_word(pred) == _norm_word(gold)


def _norm_word(s: str) -> str:
    s = normalize_math(s).lower()
    return re.sub(r"^[(\[]?(.*?)[)\].]*$", r"\1", s)


def grade_theoremqa(gold: Any, text: str) -> tuple[str | None, bool]:
    """Boxed or `Answer:` span; lists elementwise, numbers exactly or 1e-6."""
    pred = extract_boxed(text)
    if pred is None:
        pred = final_phrase_span(text)
    if pred is None:
        return None, False
    g = str(gold).strip()
    if isinstance(gold, bool) or g.lower() in ("true", "false", "yes", "no"):
        words = [w.lower() for w in _STRICT_BOOL_TOKEN.findall(pred)]
        other = _BOOL_TOKEN.findall(pred)
        if not words or len(other) != len(words):
            return pred, False
        vals = {w in ("true", "yes") for w in words}
        want = g.lower() in ("true", "yes")
        return pred, len(vals) == 1 and want in vals
    gl, pl = _as_list(g), _as_list(pred)
    if gl is not None:
        ok = pl is not None and len(pl) == len(gl) and all(
            _scalar_equal(p, q) for p, q in zip(pl, gl, strict=True)
        )
        return pred, ok
    return pred, _scalar_equal(pred, g)


def extract_choice(text: str, n_options: int) -> str | None:
    """`The answer is (X)` style letter; letters must stand alone."""
    letters = "ABCDEFGHIJ"[:n_options]
    pat = re.compile(rf"(?:answer is|answer:)\s*\(?([{letters}])\)?(?![\w])", re.I)
    m = [x for x in pat.findall(text) if x.isupper()]
    if m:
        return m[-1]
    m = re.findall(rf"\(([{letters}])\)", text)
    if m:
        return m[-1]
    m = re.findall(rf"(?<![\w'])([{letters}])(?![\w'])", text)
    return m[-1] if m else None


def bbh_span(text: str) -> str | None:
    """Boxed answer, else an explicit answer line, else the last non-empty line."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    span = final_phrase_span(text)
    if span is not None:
        return span
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else None


def grade_bbh(gold: Any, text: str) -> tuple[str | None, bool]:
    """Choice letters, boolean words, numbers or exact normalized strings."""
    span = bbh_span(text)
    if span is None:
        return None, False
    g = str(gold).strip()
    m = re.fullmatch(r"\(([A-Z])\)", g)
    if m:
        letters = _PAREN_LETTER.findall(span)
        if not letters:
            bare = re.fullmatch(r"(?:option\s*)?([A-Z])[.)]?", span.strip(" .:"))
            letters = [bare.group(1)] if bare else []
        return span, bool(letters) and letters[-1] == m.group(1)
    if g.lower() in _BOOL_WORDS:
        words = [w.lower() for w in _BOOL_TOKEN.findall(span)]
        return span, bool(words) and words[-1] == g.lower()
    rg = parse_rational(g)
    if rg is not None:
        return span, last_number(span) == rg
    return span, " ".join(span.lower().split()).rstrip(".") == " ".join(
        g.lower().split()
    ).rstrip(".")
