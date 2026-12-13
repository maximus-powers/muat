"""Ten-benchmark panel: reservation, answer extraction and code judging.

Standard library only. Generation happens elsewhere; this module turns
completions into scores and reports, per benchmark, the accuracy, the share of
completions that hit the token cap (`cap_hit_rate`) and the share from which
an answer could be extracted (`answer_extraction_rate`).

The panel is reserved before any model is scored: items exposed in earlier
evaluations and items of any replication slice are removed by id and by
normalized prompt digest, then a seeded sample is frozen and recorded as a
digest-only manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .splits import dedup_against_exposed, prompt_digest


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    dataset: str
    config: str | None
    split: str
    max_new_tokens: int
    kind: str  # numeric | math | choice | code_lcb | code_assert | ifeval | exact


PANEL: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        "livecodebench", "livecodebench/code_generation_lite", None, "test", 512,
        "code_lcb",
    ),
    BenchmarkSpec(
        "humaneval", "openai/openai_humaneval", None, "test", 512, "code_assert"
    ),
    BenchmarkSpec("mbpp", "google-research-datasets/mbpp", "sanitized", "test", 512,
                  "code_assert"),
    BenchmarkSpec("math500", "HuggingFaceH4/MATH-500", None, "test", 512, "math"),
    BenchmarkSpec("theoremqa", "TIGER-Lab/TheoremQA", None, "test", 512, "numeric"),
    BenchmarkSpec("gsm8k", "openai/gsm8k", "main", "test", 384, "numeric"),
    BenchmarkSpec("bbh", "lukaemon/bbh", None, "test", 384, "exact"),
    BenchmarkSpec("ifeval", "google/IFEval", None, "train", 384, "ifeval"),
    BenchmarkSpec("mmlu_pro", "TIGER-Lab/MMLU-Pro", None, "test", 192, "choice"),
    BenchmarkSpec("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", 192,
                  "choice"),
)
PANEL_BY_NAME = {b.name: b for b in PANEL}
CAP_TIERS = frozenset({512, 384, 192})

# Prefixes used by earlier result files, mapped to panel names.
EXPOSED_ALIASES = {
    "LiveCodeBench-PublicIO": "livecodebench",
    "HumanEval-OfficialCheck": "humaneval",
    "MBPP-TestList": "mbpp",
    "TheoremQA": "theoremqa",
    "MATH-500": "math500",
    "GSM8K": "gsm8k",
    "MMLU-Pro": "mmlu_pro",
    "ARC-Challenge": "arc_challenge",
    "IFEval": "ifeval",
    "BBH": "bbh",
}


def canonical_item_id(raw: str) -> str:
    """`MATH-500-64:abc` -> `math500:abc`; panel ids pass through."""
    prefix, _, source = raw.partition(":")
    base = re.sub(r"-\d+$", "", prefix)
    return f"{EXPOSED_ALIASES.get(base, base)}:{source}"


def collect_exposed_ids(doc: Any) -> set[str]:
    """Every `item_ids` list anywhere in a results document, canonicalised."""
    out: set[str] = set()
    stack = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, val in node.items():
                if key == "item_ids" and isinstance(val, list):
                    out.update(canonical_item_id(str(v)) for v in val)
                else:
                    stack.append(val)
        elif isinstance(node, list):
            stack.extend(node)
    return out


def reserve_panel(
    items_by_benchmark: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_per_benchmark: int,
    exposed_ids: Iterable[str],
    replication_digests: Iterable[str] = (),
    seed: int = 0,
) -> dict[str, Any]:
    """Dedup, sample and freeze the confirmatory panel (digest manifest)."""
    import random

    exposed = set(exposed_ids)
    blocked = set(replication_digests)
    chosen: dict[str, list[Mapping[str, Any]]] = {}
    removed: dict[str, int] = {}
    for name in sorted(items_by_benchmark):
        if name not in PANEL_BY_NAME:
            raise KeyError(f"{name} is not in the panel")
        kept, n_removed = dedup_against_exposed(
            items_by_benchmark[name], exposed, blocked
        )
        if len(kept) < n_per_benchmark:
            raise ValueError(f"{name}: {len(kept)} clean items < {n_per_benchmark}")
        rng = random.Random(f"{seed}:{name}")
        sample = rng.sample(kept, n_per_benchmark)
        chosen[name] = sorted(sample, key=lambda x: x["item_id"])
        removed[name] = n_removed
    manifest = {
        name: [
            {
                "item_id": it["item_id"],
                "prompt_sha256": prompt_digest(str(it["prompt"])),
            }
            for it in items
        ]
        for name, items in chosen.items()
    }
    blob = json.dumps(manifest, sort_keys=True).encode()
    return {
        "items": chosen,
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(blob).hexdigest(),
        "removed_as_exposed": removed,
    }


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?|-?\.\d+")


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


def extract_number(text: str) -> float | None:
    boxed = extract_boxed(text)
    m = re.search(r"####\s*(" + _NUM.pattern + ")", text)
    source = boxed if boxed is not None else (m.group(1) if m else text)
    hits = _NUM.findall(source)
    if not hits:
        return None
    try:
        return float(hits[-1].replace(",", ""))
    except ValueError:
        return None


def normalize_math(ans: str) -> str:
    s = ans.strip().strip("$")
    for token in ("\\!", "\\left", "\\right"):
        s = s.replace(token, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\.0+$", "", s)
    return s.rstrip(".")


def extract_choice(text: str, n_options: int) -> str | None:
    letters = "ABCDEFGHIJ"[:n_options]
    pat = re.compile(rf"(?:answer is|answer:)\s*\(?([{letters}])\)?", re.I)
    m = pat.findall(text)
    if m:
        return m[-1].upper()
    m = re.findall(rf"\b([{letters}])\b", text)
    return m[-1] if m else None


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    return text if "def " in text or "import " in text else None


def numeric_equal(a: float, b: float, rel: float = 1e-2) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-6)


def run_python(code: str, stdin: str = "", timeout: float = 6.0) -> tuple[int, str]:
    """Run `code` in a fresh isolated interpreter with CPU/memory limits."""

    def limits() -> None:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 1, int(timeout) + 1))
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                input=stdin,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                preexec_fn=limits if os.name == "posix" else None,
                env={"PATH": "/usr/bin:/bin"},
            )
        except subprocess.TimeoutExpired:
            return -9, ""
    return proc.returncode, proc.stdout


def _outputs_match(got: str, want: str) -> bool:
    return got.split() == want.split()


_FUNCTION_HARNESS = """
import json, sys
{code}
_args = [json.loads(line) for line in sys.stdin.read().splitlines() if line.strip()]
_obj = Solution() if "Solution" in globals() else None
_fn = getattr(_obj, {name!r}) if _obj is not None else globals()[{name!r}]
print(json.dumps(_fn(*_args)))
"""


def grade_livecodebench(code: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """Grade against every test, routing on each test's interface.

    `stdin` tests feed input and compare whitespace-split output;
    `functional` tests call `metadata.func_name` (on `Solution` when present)
    with JSON-decoded argument lines and compare JSON results.
    """
    tests = list(item.get("public_test_cases", []))
    tests += list(item.get("private_test_cases", []))
    if not tests:
        raise ValueError("item has no test cases")
    func = (item.get("metadata") or {}).get("func_name")
    for t in tests:
        if t["testtype"] == "stdin":
            rc, out = run_python(code, t["input"])
            ok = rc == 0 and _outputs_match(out, t["output"])
        elif t["testtype"] == "functional":
            if not func:
                raise ValueError("functional test without metadata.func_name")
            harness = _FUNCTION_HARNESS.format(code=code, name=func)
            rc, out = run_python(harness, t["input"])
            try:
                ok = rc == 0 and json.loads(out) == json.loads(t["output"])
            except json.JSONDecodeError:
                ok = False
        else:
            raise ValueError(f"unknown testtype {t['testtype']!r}")
        if not ok:
            return {"passed": False, "n_tests": len(tests)}
    return {"passed": True, "n_tests": len(tests)}


def grade_assert(code: str, test_code: str, entry_point: str | None = None) -> bool:
    """HumanEval (`check(entry_point)`) or MBPP (assert list) style grading."""
    program = f"{code}\n\n{test_code}\n"
    if entry_point:
        program += f"\ncheck({entry_point})\n"
    rc, _ = run_python(program)
    return rc == 0


LCB_CANARIES: tuple[dict[str, Any], ...] = (
    {
        "expect": True,
        "code": "a, b = map(int, input().split())\nprint(a + b)\n",
        "item": {"public_test_cases": [{"testtype": "stdin", "input": "2 3\n",
                                        "output": "5\n"}]},
    },
    {
        "expect": False,
        "code": "a, b = map(int, input().split())\nprint(a - b)\n",
        "item": {"public_test_cases": [{"testtype": "stdin", "input": "2 3\n",
                                        "output": "5\n"}]},
    },
    {
        "expect": True,
        "code": "class Solution:\n    def add(self, a, b):\n        return a + b\n",
        "item": {"metadata": {"func_name": "add"},
                 "public_test_cases": [{"testtype": "functional", "input": "2\n3",
                                        "output": "5"}]},
    },
    {
        "expect": False,
        "code": "class Solution:\n    def add(self, a, b):\n        return a * b\n",
        "item": {"metadata": {"func_name": "add"},
                 "public_test_cases": [{"testtype": "functional", "input": "2\n3",
                                        "output": "5"}]},
    },
)


def verify_lcb_canaries() -> dict[str, Any]:
    """Good canaries must pass and bad canaries fail on both interfaces."""
    results = [
        grade_livecodebench(c["code"], c["item"])["passed"] for c in LCB_CANARIES
    ]
    expected = [c["expect"] for c in LCB_CANARIES]
    if results != expected:
        raise RuntimeError(
            f"code judge canaries failed: got {results}, want {expected}"
        )
    return {"n_canaries": len(results), "all_ok": True}


def score_completion(
    spec: BenchmarkSpec,
    item: Mapping[str, Any],
    completion: str,
    *,
    hit_cap: bool,
    ifeval_checker: Callable[[Mapping[str, Any], str], bool] | None = None,
) -> dict[str, Any]:
    """Score one completion; `extracted` is False when no answer was found."""
    extracted: Any = None
    correct = False
    if spec.kind == "numeric":
        gold = item["answer"]
        if _is_num(gold):
            extracted = extract_number(completion)
            correct = extracted is not None and numeric_equal(
                extracted, float(str(gold).replace(",", ""))
            )
        else:
            lines = completion.strip().splitlines()
            extracted = extract_boxed(completion) or (lines[-1] if lines else None)
            correct = extracted is not None and (
                normalize_math(str(gold)).lower() in normalize_math(extracted).lower()
            )
    elif spec.kind == "math":
        extracted = extract_boxed(completion)
        correct = extracted is not None and normalize_math(extracted) == normalize_math(
            str(item["answer"])
        )
    elif spec.kind == "choice":
        extracted = extract_choice(completion, int(item["n_options"]))
        correct = extracted == item["answer"]
    elif spec.kind == "exact":
        lines = completion.strip().splitlines()
        extracted = lines[-1].strip() if lines else None
        correct = extracted is not None and str(item["answer"]).strip() in extracted
    elif spec.kind in ("code_lcb", "code_assert"):
        extracted = extract_code(completion)
        if extracted is not None:
            correct = (
                grade_livecodebench(extracted, item)["passed"]
                if spec.kind == "code_lcb"
                else grade_assert(extracted, item["test_code"], item.get("entry_point"))
            )
    elif spec.kind == "ifeval":
        if ifeval_checker is None:
            raise ValueError("IFEval needs an instruction checker")
        extracted = completion if completion.strip() else None
        correct = extracted is not None and ifeval_checker(item, completion)
    else:
        raise ValueError(f"unknown benchmark kind {spec.kind}")
    return {
        "score": float(correct),
        "extracted": extracted is not None,
        "cap_hit": hit_cap,
    }


def _is_num(x: Any) -> bool:
    try:
        float(str(x).replace(",", ""))
        return not isinstance(x, bool)
    except ValueError:
        return False


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Per-benchmark accuracy, cap_hit_rate and answer_extraction_rate."""
    out: dict[str, dict[str, float]] = {}
    for name in sorted({r["benchmark"] for r in rows}):
        sub = [r for r in rows if r["benchmark"] == name]
        n = len(sub)
        out[name] = {
            "n": float(n),
            "accuracy": sum(r["score"] for r in sub) / n,
            "cap_hit_rate": sum(bool(r["cap_hit"]) for r in sub) / n,
            "answer_extraction_rate": sum(bool(r["extracted"]) for r in sub) / n,
        }
    return out
