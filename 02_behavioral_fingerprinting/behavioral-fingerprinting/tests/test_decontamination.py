from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from behavioral_fingerprinting.decontamination import (
    BENCHMARK_FORMATS,
    BENCHMARKS,
    _grams,
    blinded_preclaim_cpu_decontamination_check,
    canary_gap,
    canonical_banks,
    certificate_json,
    dense_projection,
    donor_quarantine,
    hashed_lexical_projection,
    manifold_residual,
    min_k_percent_prob,
    oren_permutation_p_value,
    per_benchmark_mink_eligibility_matrix,
    scan_overlap,
)


def test_frozen_certificate() -> None:
    result = certificate_json()
    record = json.loads(result)
    assert record["passed"]
    assert len(record["format_sha256"]) == len(BENCHMARK_FORMATS) == 10
    assert record["initial_format_ngram_overlap_count"] == 0
    assert sum(map(len, record["excluded_sha256"].values())) == 0
    assert record["max_sim"] < record["tau_decontam"]
    assert (
        record["exact_overlap_count"]
        == record["ngram_overlap_count"]
        == record["verbatim50_overlap_count"]
        == record["ast_overlap_count"]
        == 0
    )
    root = Path(__file__).resolve().parents[3]
    frozen = (
        root
        / "04_weight_decoding/weight-decoding/configs/decontamination_certificate.json"
    )
    assert result == frozen.read_text(encoding="utf-8")


def test_templates_disjoint() -> None:
    banks = canonical_banks()
    for name, items in banks.items():
        other = {k: v for k, v in banks.items() if k != name}
        report = scan_overlap({name: items}, other)
        assert report.ngram_overlap_count == report.exact_overlap_count == 0


def test_verbatim_and_substring() -> None:
    leak = "Your function must satisfy, for example:"
    exact = scan_overlap(
        {"P_fit": [" YOUR  FUNCTION\tmust satisfy, for example: "]}, {"MBPP+": [leak]}
    )
    assert not exact.passed and exact.exact_overlap_count == 1
    assert exact.ngram_overlap_count == 0
    for n in (8, 13):
        snippet = " ".join(str(i) for i in range(n))
        assert any(len(shingle) == n for shingle in _grams(snippet))
        report = scan_overlap(
            {"a": ["start " + snippet]}, {"b": [snippet.replace(" ", ", ") + " end"]}
        )
        assert report.ngram_overlap_count == 1 and not report.passed
    for size in (49, 50):
        text = "q" * size
        report = scan_overlap({"a": ["start " + text]}, {"b": [text + " end"]})
        assert report.verbatim50_overlap_count == int(size == 50)
        assert report.ngram_overlap_count == 0
        if size == 50:
            with pytest.raises(RuntimeError):
                blinded_preclaim_cpu_decontamination_check(
                    {"a": ["start " + text]},
                    {"b": [text + " end"]},
                    claims=0,
                    embed=lambda s: [1, 0] if s.startswith("start") else [0, 1],
                )


@pytest.mark.parametrize("fragment", [" of the ", " answer:", " a)cedar"])
def test_no_character_shingles(fragment: str) -> None:
    report = scan_overlap(
        {"a": ["north" + fragment + "forest"]}, {"b": ["south" + fragment + "plains"]}
    )
    assert report.ngram_overlap_count == report.verbatim50_overlap_count == 0


def test_math_and_blinded_screen() -> None:
    check = blinded_preclaim_cpu_decontamination_check
    a, b = {"a": ["Evaluate $x^2 + y$"]}, {"b": ["Compute $u**2 + v$"]}
    assert scan_overlap(a, b).ast_overlap_count == 1
    equation = {"task": [r"Find $x^{2} + y^2 = z^2$"]}
    assert scan_overlap(equation, {"other": ["a**2+b**2=c**2"]}).ast_overlap_count == 1
    repeated = {"other": ["a**2+a**2=c**2"]}
    assert scan_overlap(equation, repeated).ast_overlap_count == 0
    with pytest.raises(RuntimeError):
        check(a, b, claims=0)
    clean = {"c": ["unrelated mountains"]}
    assert check(a, clean, claims=0).passed
    with pytest.raises(RuntimeError):
        check(a, clean, claims=1)
    with pytest.raises(RuntimeError):
        check(a, clean, claims=0, embed=lambda s: [2.0, 0.0])
    with pytest.raises(ValueError):
        check(a, clean, claims=0, embed=lambda s: [0.0])


def test_canary_isolation() -> None:
    clean = {key: ([-2.0], [-2.0]) for key in BENCHMARKS}
    pairs = {**clean, "gsm8k": ([-1.0], [-8.0])}
    matrix = per_benchmark_mink_eligibility_matrix({"first": pairs, "second": clean})
    assert len(matrix["first"]) == 13
    assert matrix["first"]["gsm8k"].gap == 7.0
    assert not matrix["first"]["gsm8k"].eligible
    assert all(row.eligible for name, row in matrix["first"].items() if name != "gsm8k")
    assert all(row.eligible for row in matrix["second"].values())
    with pytest.raises(ValueError):
        per_benchmark_mink_eligibility_matrix({"first": {}})


def test_renamed_ast_inside_markdown() -> None:
    left = "z=x*x+2"
    right = "Task\n```python\nresult = sample * sample + 2\n```"
    report = scan_overlap({"P_select": [left]}, {"HumanEval+": [right]})
    assert not report.exact_overlap_count and not report.ngram_overlap_count
    assert report.ast_overlap_count == 1 and not report.passed


def test_strict_cosine_without_shared_windows() -> None:
    a, b = {"a": ["red blue"]}, {"b": ["blue red"]}
    sim = scan_overlap(a, b).max_sim
    vector = dense_projection("red blue")
    assert vector.shape == (256,) and np.linalg.norm(vector) == pytest.approx(1.0)
    np.testing.assert_array_equal(vector, dense_projection(" RED  Blue "))
    assert 0 < sim < 1
    assert not scan_overlap(a, b, sim).passed
    with pytest.raises(ValueError):
        scan_overlap(a, {})


def test_order_effect_and_null() -> None:
    items = tuple("abcde")

    def score(order: tuple[str, ...]) -> float:
        return -1.0 if order == items else -20.0

    assert oren_permutation_p_value(items, score, method="exact") == 1 / 120
    assert oren_permutation_p_value(items, score, method="cyclic") == 1 / 5
    assert oren_permutation_p_value(items, lambda _: -1.0, method="exact") == 1
    p = oren_permutation_p_value(items, score, draws=2000)
    assert 0 < p < 0.025 and p == oren_permutation_p_value(items, score, draws=2000)
    with pytest.raises(ValueError):
        oren_permutation_p_value(items, lambda _: float("nan"))


def test_canaries() -> None:
    assert min_k_percent_prob([-3.0, -9.0, -1.0, -5.0], 50) == -7
    assert min_k_percent_prob([-5.0, -3.0]) == -5
    assert canary_gap(-1.0, -8.0) == 7
    for tokens in ([], [float("nan")], [0.1]):
        with pytest.raises(ValueError):
            min_k_percent_prob(tokens)
    with pytest.raises(ValueError):
        manifold_residual(10, 1, 0)


def test_quarantine_flags_and_clean_controls() -> None:
    def screen(
        p: float = 1.0, gap: float = 0.0, residual: float = 0.0, score: float = -1.0
    ) -> bool:
        return donor_quarantine(
            p_value=p,
            min_k_score=score,
            gap=gap,
            residual=residual,
            min_k_threshold=-2.0,
            gap_threshold=4.0,
        ).quarantined

    assert screen(p=1 / 120)
    assert screen(gap=canary_gap(-1.0, -8.0))
    assert not screen(gap=7, score=-5)
    assert not screen(residual=manifold_residual(7, 1, 2))
    assert screen(residual=manifold_residual(7.001, 1, 2))
    assert not any(
        screen(p=i / 100, gap=i % 4, residual=(i % 7) - 3) for i in range(2, 101)
    )


def test_semantic_encoder_contract() -> None:
    assert dense_projection is hashed_lexical_projection
    left, right = {"a": ["First"]}, {"b": ["Second"]}
    report = scan_overlap(
        left, right, embed=lambda s: [3, 0] if s == "first" else [0, 4]
    )
    assert report.max_sim == 0 and report.passed
    with pytest.raises(ValueError, match="dimension"):
        scan_overlap(left, right, embed=lambda s: [1] if s == "first" else [0, 1])
    with pytest.raises(ValueError, match="vector"):
        scan_overlap(left, right, embed=lambda _: np.ones((2, 2)))


@pytest.mark.parametrize("vector", [[], [0.0], [float("nan")], [float("inf")]])
def test_invalid_semantic_vector(vector: list[float]) -> None:
    with pytest.raises(ValueError, match="embedding"):
        scan_overlap({"left": ["first"]}, {"right": ["second"]}, embed=lambda _: vector)
