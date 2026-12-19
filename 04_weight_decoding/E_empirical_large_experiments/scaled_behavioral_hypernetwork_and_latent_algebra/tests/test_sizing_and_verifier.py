"""Unit and invariant tests for 3-Term Barrier sizing, hygiene, and pure emission verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from src.probe_atlas import (
    PROBE_STRATA,
    SYNTHETIC_ENTITIES,
    build_specialist_training_texts,
    build_stage1_eval_suite,
    build_stratified_probe_atlas,
    build_unlabeled_rollout_corpus,
    check_disjoint_pair,
    verify_all_splits_disjoint,
)
from src.pure_emission_verifier import (
    PurityViolationError,
    _answer_matches_exact_tokens,
    assert_cold_emitted_model_purity,
    assert_verifier_lock,
    bootstrap_ci_95,
    closed_form_parallelogram_add,
    closed_form_reconstruct,
    closed_form_secant_extrapolate,
    compute_token_four_gram_repetition,
    evaluate_unpenalized_greedy_fluency,
    prepare_isolated_zero_donor_workspace,
    verify_capacity_law,
    wilson_ci_95,
    write_verifier_lock,
)


def test_repository_ascii_and_label_hygiene() -> None:
    """Enforce zero non-ASCII dashes, zero process labels, and zero binary weights in study."""
    forbidden_dashes = (
        "\u2010",
        "\u2011",
        "\u2012",
        "\u2013",
        "\u2014",
        "\u2015",
        "\u2212",
    )
    forbidden_ext = {".safetensors", ".pt", ".pth", ".bin", ".ckpt"}
    # Build forbidden substrings dynamically so this test file itself stays clean
    forbidden_tokens = [
        "wave_" + "p1",
        "wave-" + "p1",
        "track" + "1",
        "track" + "6",
        "round" + "1",
        "round_" + "0",
        "_v" + "2",
        "co" + "lab",
        "ss" + "h ",
    ]

    for item in STUDY_ROOT.rglob("*"):
        if any(part.startswith(".") or part == "__pycache__" for part in item.parts):
            continue
        rel_str = item.relative_to(STUDY_ROOT).as_posix().lower()
        for tok in forbidden_tokens:
            assert tok not in rel_str, (
                f"Forbidden process token {tok!r} in path {rel_str}"
            )
        if item.is_file():
            assert item.suffix not in forbidden_ext, (
                f"Binary weight file staged: {rel_str}"
            )
            content = item.read_text(encoding="utf-8")
            for dash in forbidden_dashes:
                assert dash not in content, (
                    f"Non-ASCII dash {ord(dash):#x} in {rel_str}"
                )
            lower_content = content.lower()
            for tok in forbidden_tokens:
                assert tok not in lower_content, (
                    f"Forbidden token {tok!r} inside {rel_str}"
                )


def test_probe_atlas_and_all_splits_five_gram_disjoint() -> None:
    """Verify P, X_train, specialist texts, and Stage-1 Eval have zero 5-gram overlap."""
    probes = build_stratified_probe_atlas(max_probes=4096, num_slots=128)
    assert len(probes) == 4096
    observed_strata = {p.stratum for p in probes[:14]}
    assert observed_strata == set(PROBE_STRATA)

    eval_suite = build_stage1_eval_suite()
    x_train = build_unlabeled_rollout_corpus(
        num_documents=512,
        probe_items=probes,
        eval_suite=eval_suite,
    )
    reports = verify_all_splits_disjoint(probes, x_train, eval_suite)
    for rep in reports.values():
        assert rep.is_clean

    # Specialist adaptation texts must also have zero 5-gram overlap with Stage-1 Eval
    eval_texts = eval_suite.all_static_texts()
    for dom in (
        "world_facts",
        "arithmetic_math",
        "python_code",
        "symbolic_logic",
        "prose",
    ):
        spec_texts = build_specialist_training_texts(
            dom, num_examples=64, seed_offset=3
        )
        rep_s = check_disjoint_pair(f"spec_{dom}_vs_eval", spec_texts, eval_texts)
        assert rep_s.five_gram_overlap_count == 0, f"5-gram overlap in {dom}: {rep_s}"

    novel_spec = build_specialist_training_texts(
        "planted_novel_facts",
        num_examples=64,
        seed_offset=5,
        entity_bindings={i: i for i in range(len(SYNTHETIC_ENTITIES))},
    )
    rep_n = check_disjoint_pair("spec_novel_vs_eval", novel_spec, eval_texts)
    assert rep_n.five_gram_overlap_count == 0

    # Injecting a leaked prompt must trigger immediate ValueError
    leaked_x = list(x_train) + [eval_suite.world_facts[0].prompt]
    with pytest.raises(ValueError, match="Split leakage detected"):
        verify_all_splits_disjoint(probes, leaked_x, eval_suite)


def test_verifier_lock_and_law_1_capacity_gate(tmp_path: Path) -> None:
    """Verify cryptographic SHA-256 lock and Law 1 capacity/rank checks."""
    lock_file = tmp_path / "verifier_lock.json"
    written = write_verifier_lock(lock_file)
    verified = assert_verifier_lock(lock_file)
    assert written["verifier_sha256"] == verified["verifier_sha256"]

    # Tamper with lock digest
    bad_payload = dict(written)
    bad_payload["verifier_sha256"] = "0" * 64
    lock_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(PurityViolationError, match="SHA-256 mismatch"):
        assert_verifier_lock(lock_file)

    valid_scaled_meta = {
        "encoder_param_count": 30_000_000,
        "hypernet_param_count": 395_000_000,
        "subject_param_count": 113_274_432,
        "dynamic_emission_rank": 384,
        "spectral_energy_coverage": 0.985,
    }
    res = verify_capacity_law(valid_scaled_meta, require_scaled=True)
    assert res["satisfies_scaled_law_1"] is True

    cramped_meta = {
        "encoder_param_count": 500_000,
        "hypernet_param_count": 15_000_000,
        "subject_param_count": 113_274_432,
        "dynamic_emission_rank": 16,
        "spectral_energy_coverage": 0.24,
    }
    with pytest.raises(PurityViolationError, match="Law 1 violation"):
        verify_capacity_law(cramped_meta, require_scaled=True)
    cramped_res = verify_capacity_law(cramped_meta, require_scaled=False)
    assert cramped_res["satisfies_scaled_law_1"] is False


def test_law_2_zero_donor_workspace_isolation(tmp_path: Path) -> None:
    """Verify isolated workspace copies only standalone hypernet files and rejects donors."""
    ckpt_dir = tmp_path / "standalone_ckpt"
    tok_dir = ckpt_dir / "tokenizer"
    tok_dir.mkdir(parents=True)
    (ckpt_dir / "adapter_spec.json").write_text(
        '{"entrypoint": "pkg:fn"}', encoding="utf-8"
    )
    (ckpt_dir / "hypernet_config.json").write_text('{"layers": 24}', encoding="utf-8")
    (ckpt_dir / "hypernet.safetensors").write_bytes(b"standalone_hypernet_bytes")
    (tok_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    iso_dir = tmp_path / "iso_clean"
    iso_dir.mkdir()
    _, files = prepare_isolated_zero_donor_workspace(
        source_ckpt_dir=ckpt_dir,
        probe_tensors={"unseen_probe": torch.randn(128, 64)},
        temp_root=iso_dir,
    )
    assert "hypernet.safetensors" in files
    assert "inputs/unseen_probe.pt" in files

    # Inject unauthorized donor checkpoint -> must fail Law 2
    (ckpt_dir / "donor_specialist.safetensors").write_bytes(b"illegal_donor")
    iso_bad = tmp_path / "iso_bad"
    iso_bad.mkdir()
    with pytest.raises(PurityViolationError, match="Law 2 violation"):
        prepare_isolated_zero_donor_workspace(
            source_ckpt_dir=ckpt_dir,
            probe_tensors={"unseen_probe": torch.randn(128, 64)},
            temp_root=iso_bad,
        )


class _DummyOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _DummyCausalLM(nn.Module):
    def __init__(self, token_sequence: list[int], vocab_size: int = 32) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4), requires_grad=False)
        self._seq = token_sequence
        self._vocab_size = vocab_size
        self._step = 0

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> _DummyOutput:
        _ = attention_mask
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, self._vocab_size), dtype=torch.float32)
        tok = self._seq[min(self._step, len(self._seq) - 1)]
        self._step += 1
        logits[:, -1, tok] = 10.0
        return _DummyOutput(logits)


class _DummyTokenizer:
    eos_token_id: int | None = 1
    pad_token_id: int | None = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = (text, add_special_tokens)
        return [2, 3, 4]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        mapping = {
            2: "steady",
            3: "sensor",
            4: "calibration",
            5: "holds",
            6: "across",
            7: "runs",
            8: "cleanly",
        }
        return " ".join(mapping.get(t, f"w{t}") for t in token_ids)


class _DummyAdapter:
    def metadata(self) -> dict[str, Any]:
        return {}

    def encode_probes(self, probe_log_odds: torch.Tensor) -> torch.Tensor:
        return probe_log_odds[:4, :8] * 0.5

    def emit_llama_model(
        self, latent_z: torch.Tensor, active_depth: int | None = None
    ) -> _DummyCausalLM:
        _ = (latent_z, active_depth)
        mdl = _DummyCausalLM([2, 3, 4, 5, 6, 7, 8, 1])
        mdl.train(False)
        return mdl


def test_laws_3_and_4_inference_mode_and_closed_form_algebra() -> None:
    """Verify Law 3 inference_mode enforcement and Law 4 closed-form algebra checks."""
    mdl = _DummyCausalLM([2, 3, 4, 5, 6, 7, 8, 1])
    mdl.train(False)
    # Outside torch.inference_mode() -> must raise PurityViolationError
    with pytest.raises(PurityViolationError, match="Law 3 violation"):
        assert_cold_emitted_model_purity(mdl)

    adapter = _DummyAdapter()
    s_p = torch.randn(16, 64)
    with torch.inference_mode():
        n_p = assert_cold_emitted_model_purity(mdl)
        assert n_p == 16

        z_base, op_b = closed_form_reconstruct(adapter, s_p, "base")
        z_a, _ = closed_form_reconstruct(adapter, s_p + 1.0, "skill_a")
        z_b, _ = closed_form_reconstruct(adapter, s_p + 2.0, "skill_b")
        assert op_b.eval_queries_used == 0 and op_b.candidate_prints == 1

        z_ab, op_ab = closed_form_parallelogram_add(z_base, z_a, z_b, "a_plus_b")
        expected_ab = z_base + (z_a - z_base) + (z_b - z_base)
        assert torch.allclose(z_ab, expected_ab)
        assert op_ab.eval_queries_used == 0

        z_sec, _ = closed_form_secant_extrapolate(z_base, z_a, 1.50, "tier_extrap")
        assert torch.allclose(z_sec, z_a + 1.50 * (z_a - z_base))

        # Non-preregistered gamma must fail Law 4
        with pytest.raises(PurityViolationError, match="Law 4 violation"):
            closed_form_secant_extrapolate(z_base, z_a, 1.37, "illegal_gamma")


def test_fluency_gate_answer_matching_and_confidence_intervals() -> None:
    """Verify exact token-boundary QA matching, 4-gram repetition gate, and 95% CIs."""
    assert _answer_matches_exact_tokens("417 Kelvin\nExtra", "417 Kelvin") is True
    assert _answer_matches_exact_tokens("142", "14") is False
    assert _answer_matches_exact_tokens("Paris.", "Paris") is True

    assert compute_token_four_gram_repetition([2, 3, 4, 5, 6, 7, 8]) == 0.0
    assert compute_token_four_gram_repetition([2, 3, 4, 5, 2, 3, 4, 5]) >= 0.20

    tok = _DummyTokenizer()
    with torch.inference_mode():
        fluent_mdl = _DummyCausalLM([2, 3, 4, 5, 6, 7, 8, 1])
        fluent_mdl.train(False)
        rep_good = evaluate_unpenalized_greedy_fluency(fluent_mdl, tok, ["Prompt one:"])
        assert rep_good["fluency_pass_rate"] == 1.0

        # Short EOS collapse (< 6 tokens) must fail fluency gate
        short_mdl = _DummyCausalLM([2, 3, 1])
        short_mdl.train(False)
        rep_short = evaluate_unpenalized_greedy_fluency(short_mdl, tok, ["Prompt two:"])
        assert rep_short["fluency_pass_rate"] == 0.0
        assert rep_short["short_eos_failures"] == 1

        # Repetitive loop (>= 0.25 4-gram repetition) must fail fluency gate
        loop_mdl = _DummyCausalLM([2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 1])
        loop_mdl.train(False)
        rep_loop = evaluate_unpenalized_greedy_fluency(loop_mdl, tok, ["Prompt three:"])
        assert rep_loop["fluency_pass_rate"] == 0.0
        assert rep_loop["four_gram_repetition_failures"] == 1

    low_w, high_w = wilson_ci_95(80, 100)
    assert 0.70 < low_w < 0.80 < high_w < 0.88
    low_b, high_b = bootstrap_ci_95([1.0, 2.0, 3.0, 4.0, 5.0])
    assert 1.0 <= low_b <= 3.0 <= high_b <= 5.0
