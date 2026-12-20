from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
import score_frozen
from src.exchangeable_induction import (
    EXCHANGEABLE_SINGLE_TOKEN_WORDS,
    audit_exchangeable_symmetry_ceiling,
    audit_legacy_confounded_induction_shortcuts,
    build_exchangeable_bigram_induction_suite,
)
from src.stage2_evaluate import (
    build_variable_offset_induction_suite,
    evaluate_single_checkpoint,
)
from src.statistical_analysis import (
    bootstrap_document_perplexity_ci,
    bootstrap_paired_perplexity_ratio_ci,
    clopper_pearson_interval_95,
    compute_item_specific_chance_baseline,
    exact_mcnemar_two_sided,
    holm_step_down_adjust,
    identify_stage1_overlapping_wikitext_docs,
    summarize_binomial_metric,
    wilson_interval_95,
)
from src.verify_frvqp001_archive import (
    run_deterministic_self_test,
    verify_study_vq_receipt_binding,
)

STUDY_ROOT = Path(__file__).resolve().parents[1]

# Historical sealed weight-decoding 1.0.0 source pin recorded verbatim inside packages.json:
# 04_weight_decoding/weight-decoding/src/weight_decoding/hillclimb_v2.py is part of the
# immutable 111-file 1.0.0 / 122-file 1.2.0 package inventory and is the sole allowed legacy v2 module pin.
SEALED_HISTORICAL_HILLCLIMB_PIN = (
    "04_weight_decoding/weight-decoding/src/weight_decoding/hillclimb_v2.py"
)


class _DeterministicWordTokenizer:
    """Offline single-token-per-word tokenizer fixture for symmetry-ceiling unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"Log:": 1}
        for idx, word in enumerate(EXCHANGEABLE_SINGLE_TOKEN_WORDS, start=10):
            self._vocab[word] = idx

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        tokens = text.strip().split()
        return [self._vocab.get(tok, 9999) for tok in tokens]


def test_binomial_intervals_mcnemar_holm_bootstrap_and_wikitext_overlap() -> None:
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

    sample_rec = json.loads(
        (
            STUDY_ROOT
            / "evidence/stage2_confirmatory/models/arch_matched_random_init.json"
        ).read_text(encoding="utf-8")
    )
    wt = sample_rec["wikitext_documents"]
    overlap = identify_stage1_overlapping_wikitext_docs(
        wt["doc_bytes"], wt["doc_words"]
    )
    assert overlap["overlapping_doc_indices"] == [1, 2]
    assert overlap["disjoint_unseen_doc_count"] == 60
    assert overlap["overlapping_2doc_bytes"] == 36840
    assert overlap["disjoint_60doc_bytes"] == 1253687


def test_exchangeable_bigram_induction_one_token_symmetry_ceiling() -> None:
    tok = _DeterministicWordTokenizer()
    items = build_exchangeable_bigram_induction_suite(
        tok, num_pairs=128, body_words=64, seed=20261222
    )
    assert len(items) == 256
    assert len({it["prompt"] for it in items}) == 256

    sym = audit_exchangeable_symmetry_ceiling(items)
    assert sym["ceiling_at_most_half_verified"] is True
    assert sym["first_prior_b_hits"] <= 128
    assert sym["last_prior_b_hits"] <= 128
    assert sym["max_b_nearest_token_idx_hits"] <= 128
    assert sym["max_b_nearest_body_word_idx_hits"] <= 128
    assert sym["best_constant_choice_hits"] <= 128
    assert sym["max_rule_hits"] <= 128
    assert sym["max_rule_accuracy"] <= 0.5
    assert all(v <= 128 for v in sym["b_nearest_token_idx_hits_tie_early"])
    assert all(v <= 128 for v in sym["b_nearest_token_idx_hits_tie_late"])

    legacy_items = build_variable_offset_induction_suite(tok, num_sequences=256)
    legacy_audit = audit_legacy_confounded_induction_shortcuts(legacy_items)
    assert legacy_audit["b_nearest_body_index_24_hits"] >= 245
    assert legacy_audit["b_nearest_body_index_24_accuracy"] > 0.95

    recorded_exch = json.loads(
        (
            STUDY_ROOT
            / "evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json"
        ).read_text(encoding="utf-8")
    )
    assert recorded_exch["symmetry_ceiling_proof"]["max_rule_hits"] == 128
    assert recorded_exch["symmetry_ceiling_proof"][
        "max_rule_accuracy"
    ] == pytest.approx(0.5, abs=1e-6)
    recorded_legacy = recorded_exch[
        "legacy_confounded_suite_positional_shortcut_disclosure"
    ]
    assert recorded_legacy["b_nearest_body_index_24_hits"] == 247
    assert recorded_legacy["b_nearest_body_index_24_accuracy"] == pytest.approx(
        round(247 / 256, 6), abs=1e-6
    )


def test_single_use_receipt_lock_prevents_overwrite(tmp_path: Path) -> None:
    existing_receipt = tmp_path / "already_scored_model.json"
    existing_receipt.write_text('{"locked": true}\n', encoding="utf-8")
    with pytest.raises(
        FileExistsError, match="Single-use Stage-2 confirmatory receipt lock"
    ):
        evaluate_single_checkpoint(
            model_id="locked_model",
            category="control",
            checkpoint_dir=tmp_path / "nonexistent_ckpt",
            output_receipt_path=existing_receipt,
        )
    assert existing_receipt.read_text(encoding="utf-8") == '{"locked": true}\n'


def test_frvqp001_deterministic_pack_unpack_and_study_binding() -> None:
    self_res = run_deterministic_self_test()
    assert len(self_res["archive_sha256"]) == 64
    assert len(self_res["decoded_bf16_aggregate_tensor_manifest_sha256"]) == 64
    assert 0.0 < float(self_res["fp32_relative_l2_distortion"]) < 0.35
    assert 0.0 < float(self_res["bf16_decoded_vs_unquantized_relative_l2_error"]) < 0.35

    study_bind = verify_study_vq_receipt_binding(STUDY_ROOT)
    assert study_bind["verified_tensor_count"] == 111
    assert study_bind["archive_total_bytes"] == 93690688


def test_markdown_relative_links_and_public_hygiene() -> None:
    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for md_name in ("README.md", "PROTOCOL.md", "RESULTS.md"):
        md_path = STUDY_ROOT / md_name
        text = md_path.read_text(encoding="utf-8")
        targets = link_pattern.findall(text)
        for raw_target in targets:
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_part = raw_target.split("#", 1)[0]
            if not rel_part:
                continue
            resolved = (md_path.parent / rel_part).resolve()
            assert resolved.exists(), (
                f"Broken relative Markdown link in {md_name}: {raw_target} -> {resolved}"
            )

    forbidden_unicode_dashes = ("\u2013", "\u2014", "\u2212")
    forbidden_label_re = re.compile(
        r"(?:\btrack[1-6]\b|\bround_?[0-9]+\b|\bwave-f6\b|\bwf6\b|\b[A-Za-z0-9_]+_v2\b)",
        re.IGNORECASE,
    )
    for path in sorted(STUDY_ROOT.rglob("*")):
        if not path.is_file() or any(
            part in {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
            for part in path.parts
        ):
            continue
        rel = path.relative_to(STUDY_ROOT).as_posix()
        content = path.read_text(encoding="utf-8")
        for bad_ch in forbidden_unicode_dashes:
            assert bad_ch not in content, f"Non-ASCII dash {bad_ch!r} in {rel}"
        scrubbed = content
        if rel in ("packages.json", "tests/test_stage2_pipeline.py"):
            # Explicitly exempt the single sealed historical weight-decoding 1.0.0 module path.
            scrubbed = scrubbed.replace(SEALED_HISTORICAL_HILLCLIMB_PIN, "")
        match = forbidden_label_re.search(scrubbed)
        assert match is None, (
            f"Forbidden internal sprint or *_v2 label {match.group(0)!r} in {rel}"
        )


def test_frozen_study_offline_scorer_and_tamper_detection(tmp_path: Path) -> None:
    repo_root = STUDY_ROOT.parents[2]
    report = score_frozen.verify(STUDY_ROOT, repo=repo_root)
    assert report["kind"] == "production"
    assert report["stage1_exploratory_records"] == 48
    assert report["stage2"]["evaluated_models"] == 15
    assert report["stage2"]["primary_preregistered_contrasts"] == 10
    assert report["stage2"]["amended_exploratory_contrasts"] == 3
    assert report["stage2"]["reconciled_contrasts"] == 13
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
