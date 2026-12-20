from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import score_frozen
from src.statistical_analysis import (
    bootstrap_document_perplexity_ci,
    bootstrap_paired_perplexity_ratio_ci,
    clopper_pearson_interval_95,
    compute_item_specific_chance_baseline,
    exact_mcnemar_two_sided,
    holm_step_down_adjust,
    summarize_binomial_metric,
    wilson_interval_95,
)

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_binomial_intervals_mcnemar_holm_and_bootstrap() -> None:
    w_lo, w_hi = wilson_interval_95(25, 100)
    cp_lo, cp_hi = clopper_pearson_interval_95(25, 100)
    assert 0.16 < w_lo < 0.25 < w_hi < 0.35
    assert 0.16 < cp_lo < 0.25 < cp_hi < 0.36

    chance = compute_item_specific_chance_baseline([3, 4, 4, 5])
    assert chance == pytest.approx((1.0 / 3.0 + 0.25 + 0.25 + 0.20) / 4.0)

    stat = summarize_binomial_metric([1, 0, 1, 0], choice_counts=[3, 4, 4, 5])
    assert stat["correct"] == 2
    assert stat["rate"] == pytest.approx(0.5)
    assert stat["chance_baseline"] == pytest.approx(chance, abs=1e-5)

    cand = [1] * 24 + [0] * 16
    ctrl = [0] * 24 + [0] * 16
    mc = exact_mcnemar_two_sided(cand, ctrl)
    assert mc["n10"] == 24
    assert mc["n01"] == 0
    assert float(mc["p_two_sided"]) < 1e-6
    assert score_frozen.exact_binom_two_sided_half(24, 24) == pytest.approx(
        float(mc["p_two_sided"]), rel=1e-12
    )

    holm = holm_step_down_adjust({"a": 0.005, "b": 0.02, "c": 0.15})
    assert holm["a"] == pytest.approx(0.015)
    assert holm["b"] == pytest.approx(0.04)
    assert holm["c"] == pytest.approx(0.15)

    lls = [-120.0, -95.0, -140.0, -110.0, -130.0]
    den = [60, 50, 70, 55, 65]
    boot = bootstrap_document_perplexity_ci(lls, den, num_resamples=500, seed=7)
    assert boot["perplexity"] > 7.0
    assert (
        boot["perplexity_ci95"][0] <= boot["perplexity"] <= boot["perplexity_ci95"][1]
    )

    paired = bootstrap_paired_perplexity_ratio_ci(
        lls,
        den,
        [-240.0, -190.0, -280.0, -220.0, -260.0],
        den,
        num_resamples=500,
        seed=7,
    )
    assert paired["perplexity_ratio_cand_over_ctrl"] < 0.2
    assert paired["perplexity_ratio_ci95"][1] < 0.25


def test_frozen_study_offline_scorer_and_tamper_detection(tmp_path: Path) -> None:
    repo_root = STUDY_ROOT.parents[2]
    report = score_frozen.verify(STUDY_ROOT, repo=repo_root)
    assert report["kind"] == "production"
    assert report["stage1_exploratory_records"] == 48
    assert report["stage2"]["evaluated_models"] == 15
    assert report["stage2"]["primary_contrasts"] == 11
    assert report["stage2"]["familywise_binary_tests"] == 67
    assert report["vq_bitstream"]["archive_total_bytes"] == 93690688

    staged = tmp_path / "staged"
    shutil.copytree(
        STUDY_ROOT,
        staged,
        ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"
        ),
    )
    vq_file = staged / "evidence/stage2_confirmatory/vq_bitstream_receipt.json"
    vq_file.write_bytes(vq_file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        score_frozen.verify(staged)
