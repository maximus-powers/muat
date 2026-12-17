from __future__ import annotations

import json
from pathlib import Path

import pytest
from behavioral_fingerprinting.decontamination import (
    BENCHMARK_FORMATS,
    canary_gap,
    canonical_banks,
    certificate_json,
    donor_quarantine,
    manifold_residual,
    min_k_percent_prob,
    oren_permutation_p_value,
    scan_overlap,
)


def test_frozen_certificate() -> None:
    result = certificate_json()
    record = json.loads(result)
    assert record["passed"]
    assert len(record["format_sha256"]) == len(BENCHMARK_FORMATS) == 10
    assert record["initial_format_ngram_overlap_count"] == 1
    assert sum(map(len, record["excluded_sha256"].values())) == 3
    assert record["max_sim"] < record["tau_decontam"]
    assert (
        record["exact_overlap_count"]
        == record["ngram_overlap_count"]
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
    assert (
        not exact.passed and exact.exact_overlap_count == exact.ngram_overlap_count == 1
    )
    for n in (8, 13):
        snippet = "abcdefghijklmnop"[:n]
        report = scan_overlap({"G_cal": ["abc " + snippet]}, {"X": [snippet + " xyz"]})
        assert report.ngram_overlap_count == 1 and not report.exact_overlap_count


def test_renamed_ast_inside_markdown() -> None:
    left = "z=x*x+2"
    right = "Task\n```python\nresult = sample * sample + 2\n```"
    report = scan_overlap({"P_select": [left]}, {"HumanEval+": [right]})
    assert not report.exact_overlap_count and not report.ngram_overlap_count
    assert report.ast_overlap_count == 1 and not report.passed


def test_strict_cosine_without_shared_windows() -> None:
    a, b = {"a": ["red blue"]}, {"b": ["blue red"]}
    sim = scan_overlap(a, b).max_sim
    assert sim == pytest.approx(1.0)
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
