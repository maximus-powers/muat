"""Deterministic unit tests for vendored Text-to-LoRA + MUAT drop-in modules."""

from __future__ import annotations

import json
import py_compile
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from muat.data import (  # noqa: E402
    FORBIDDEN_MULTI_DOMAIN_GROUPS,
    TaskContentRecord,
    assert_normalized_prompt_disjointness,
    build_connected_component_split,
    build_one_way_text_digests,
    deduplicate_confirmatory_panel,
    group_sni_task_examples_by_distinct_input,
    load_lots_of_loras_split,
    load_multi_domain_sources,
    select_sni_tasks_with_distinct_inputs,
    validate_multi_domain_sources,
)
from muat.eval import (  # noqa: E402
    assert_full_eval_sealed,
    assert_qkv_modules_preserved,
    assignment_permutation_pvalue,
    build_answer_only_example,
    cosine_matrix_from_vectors,
    evaluate_anti_collapse_gate,
    verify_complete_matched_roster,
    verify_trainable_param_parity,
)
from muat.generalist import (  # noqa: E402
    assert_no_fold_prefixed_items,
    sample_stratified_calibration_prompts,
    select_single_candidate_on_dev,
    verify_independent_mt_lora_exposure,
)
from muat.generalist_stats import ScoredItem, confirmatory_iut  # noqa: E402
from muat.modal_runner import verify_runner_ast  # noqa: E402
from muat.probes import (  # noqa: E402
    build_length_matched_neutral_ids,
    clip_condition_text_shared_span,
    deterministic_derangement,
    verify_flop_matched_schedule,
)
from muat.recon_report import build_recon_comparison_table  # noqa: E402

BINARY_SUFFIXES = frozenset({".safetensors", ".pt", ".bin", ".gif", ".jpg", ".png"})
FORBIDDEN_URI_TOKENS = ("file:" + "///", "sidecar:" + "//")


def _try_import_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


def test_vendored_tree_size_license_patch_and_zero_binaries() -> None:
    """Verify vendored tree stays < 8 MiB, has Apache-2.0 LICENSE and muat.patch."""
    assert (EXPERIMENT_ROOT / "LICENSE").is_file()
    assert "Apache License" in (EXPERIMENT_ROOT / "LICENSE").read_text(encoding="utf-8")
    patch_path = EXPERIMENT_ROOT / "muat.patch"
    assert patch_path.is_file()
    patch_txt = patch_path.read_text(encoding="utf-8")
    assert "hyper_modulator.py" in patch_txt and "recon_trainer.py" in patch_txt

    total_bytes = 0
    for path in EXPERIMENT_ROOT.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        assert path.suffix.lower() not in BINARY_SUFFIXES, f"Binary file: {path}"
        total_bytes += path.stat().st_size
        if path.suffix.lower() in (".md", ".py", ".json", ".patch"):
            content = path.read_text(encoding="utf-8", errors="ignore")
            for tok in FORBIDDEN_URI_TOKENS:
                assert tok not in content, f"Forbidden URI {tok} in {path}"
    assert total_bytes < 8 * 1024 * 1024, f"Vendored dir too large: {total_bytes}"


def test_lots_of_loras_and_multi_domain_sources_valid() -> None:
    """Verify 479/11 published split, clean family split, and 32-family sources."""
    lol = load_lots_of_loras_split()
    assert lol["published_split"]["train_count"] == 479
    assert lol["published_split"]["unseen_val_count"] == 11
    assert lol["architecture_summary"]["target_modules"] == [
        "k_proj",
        "q_proj",
        "v_proj",
    ]
    assert lol["family_disjoint_clean_split"]["cross_split_family_overlap_count"] == 0

    sources = load_multi_domain_sources()
    audit = validate_multi_domain_sources(sources)
    assert audit["n_families"] == 32
    assert audit["n_packs"] == 8
    assert audit["families_per_pillar"] == {
        "coding": 8,
        "science_math": 8,
        "general_knowledge": 8,
        "knowledge_work_if": 8,
    }
    assert audit["probe_groups_disjoint"] is True
    for fam in sources["families"]:
        assert fam["source_group_id"] not in FORBIDDEN_MULTI_DOMAIN_GROUPS
        assert fam["http_status"] == 200
        assert fam["gated"] is False


def test_sni_distinct_input_grouping_and_connected_component_split() -> None:
    """Verify duplicate multi-answer SNI inputs never leak across splits."""
    dup_rows = [
        {"inputs": f"Repeated prompt {i % 13}", "targets": [f"ans_{i}"]}
        for i in range(96)
    ]
    assert group_sni_task_examples_by_distinct_input(dup_rows) is None

    clean_rows = [
        {"inputs": f"Distinct SNI input item number {i}", "targets": [f"out_{i}"]}
        for i in range(100)
    ]
    grouped = group_sni_task_examples_by_distinct_input(clean_rows)
    assert grouped is not None
    assert len(grouped["fit"]) == 84
    assert len(grouped["support"]) == 8
    assert len(grouped["dev"]) == 4

    picked = select_sni_tasks_with_distinct_inputs(
        {"t_bad": dup_rows, "t_good": clean_rows}, target_n_tasks=1
    )
    assert list(picked["tasks"]) == ["t_good"]
    assert picked["skipped_tasks"] == ["t_bad"]

    # Two tasks with different prefixes sharing a 13-gram must land in one split.
    shared_text = (
        "sort the following integer list in ascending order and return exact values "
        "10 20 30 40 50"
    )
    records = [
        TaskContentRecord("task_a", "grp_a", (shared_text,)),
        TaskContentRecord("task_b", "grp_b", (shared_text,)),
        TaskContentRecord("task_c", "grp_c", ("completely disjoint c text",)),
        TaskContentRecord("task_d", "grp_d", ("completely disjoint d text",)),
        TaskContentRecord("task_e", "grp_e", ("completely disjoint e text",)),
    ]
    split_res = build_connected_component_split(records)
    splits = split_res["splits"]
    assert split_res["audit"]["cross_split_norm_overlaps"] == 0
    assert split_res["audit"]["cross_split_ngram_overlaps"] == 0
    owners = {
        tid: sname for sname, tids in splits.items() for tid in tids
    }
    assert owners["task_a"] == owners["task_b"]


def test_cross_experiment_confirmatory_panel_quarantine() -> None:
    """Verify items exposed in upstream replication are quarantined from generalist."""
    exclusions = {
        "upstream_replication_exposed": build_one_way_text_digests(
            ["Solve grade school math problem about apples and oranges daily."]
        ),
        "prior_exposed": build_one_way_text_digests(["prior item text"]),
        "probe": build_one_way_text_digests(["probe prompt text"]),
        "fit": build_one_way_text_digests(["fit training prompt"]),
        "dev": build_one_way_text_digests(["dev validation prompt"]),
    }
    candidates = [
        {
            "item_id": "dup_from_exp1",
            "sub_benchmark": "GSM8K",
            "text": "Solve grade school math problem about apples and oranges daily.",
        },
        {
            "item_id": "fresh_1",
            "sub_benchmark": "GSM8K",
            "text": "A brand new unexposed arithmetic word problem about trains.",
        },
        {
            "item_id": "fresh_dup",
            "sub_benchmark": "GSM8K",
            "text": "A brand new unexposed arithmetic word problem about trains.",
        },
    ]
    res = deduplicate_confirmatory_panel(candidates, exclusions)
    assert res["kept_item_ids"] == ["fresh_1"]
    assert res["per_bucket_hits"]["upstream_replication_exposed"] == 1


def test_anti_collapse_whole_assignment_permutation_gate() -> None:
    """Verify whole-assignment / source-group permutation gate passes & rejects."""
    n = 10
    aligned = [[0.85 if i == j else 0.05 for j in range(n)] for i in range(n)]
    groups = [f"grp_{i}" for i in range(n)]
    diverse = cosine_matrix_from_vectors(
        [[1.0 if k == i else 0.0 for k in range(n)] for i in range(n)],
        [[1.0 if k == i else 0.0 for k in range(n)] for i in range(n)],
    )
    extras = {
        "output_cosine_matrix": diverse,
        "action_error_mean": {"pred": 0.5, "origin": 1.0, "train_mean": 0.8},
    }
    ok = evaluate_anti_collapse_gate(aligned, source_groups=groups, seed=0, **extras)
    assert ok["passed"] is True
    assert ok["permutation_method"] == "monte_carlo_group_assignment_permutation"
    # Without the output-diversity and action-error inputs the gate fails closed.
    assert evaluate_anti_collapse_gate(aligned, source_groups=groups)["passed"] is False

    collapsed = [[0.98 for _ in range(n)] for _ in range(n)]
    bad_col = evaluate_anti_collapse_gate(
        collapsed, source_groups=groups, seed=0, **extras
    )
    assert bad_col["passed"] is False
    assert bad_col["checks"]["offdiag_not_collapsed"] is False

    # Shuffled / deranged matrix must fail significance.
    perm = deterministic_derangement(n, seed=7)
    deranged = [[0.85 if j == perm[i] else 0.05 for j in range(n)] for i in range(n)]
    bad_shuf = evaluate_anti_collapse_gate(
        deranged, source_groups=groups, seed=0, **extras
    )
    assert bad_shuf["passed"] is False
    assert bad_shuf["checks"]["margin_positive"] is False

    # Small exact group enumeration (<= 7 groups).
    small_exact = assignment_permutation_pvalue(
        [[0.9 if i == j else 0.1 for j in range(5)] for i in range(5)],
        source_groups=["g0", "g1", "g2", "g3", "g4"],
    )
    assert small_exact["method"] == "exact_group_assignment_permutation"
    assert small_exact["n_permutations"] == 120


def test_answer_only_truncation_and_eval_guards() -> None:
    """Verify long prompts never erase response tokens and guards fail closed."""
    long_prompt = list(range(10, 610))  # 600 tokens > 384
    response = [701, 702, 703, 704, 705]
    ex = build_answer_only_example(long_prompt, response, max_seq_len=384)
    assert len(ex["input_ids"]) <= 384
    assert ex["n_valid_response_tokens"] == len(response)
    assert ex["labels"][-len(response) :] == response

    assert_full_eval_sealed({"full_eval": False})
    try:
        assert_full_eval_sealed({"full_eval": True})
        raise AssertionError("Expected ValueError for full_eval=True")
    except ValueError:
        pass

    keys = [
        f"base_model.model.layers.{layer}.self_attn.{m}_proj.lora_{ab}.weight"
        for layer in range(2)
        for m in ("q", "k", "v")
        for ab in ("A", "B")
    ]
    assert assert_qkv_modules_preserved(keys, n_layers=2)["n_factors"] == 12
    try:
        assert_qkv_modules_preserved(
            [k for k in keys if ".k_proj." not in k], n_layers=2
        )
        raise AssertionError("Expected ValueError on silent k_proj drop")
    except ValueError as exc:
        assert "k_proj_dropped" in str(exc)

    assert verify_trainable_param_parity({"gte": 100, "muat_probes": 100})[
        "trainable_params"
    ] == 100
    assert verify_complete_matched_roster(
        {"gte": {}, "passive_backbone": {}, "muat_probes": {}}
    )["complete"]
    table = build_recon_comparison_table()
    assert "Paper / README Reference (r=8 SFT / T2L)" in table["markdown"]
    assert "MUAT Behavioral Probes (B)" in table["markdown"]


def test_probes_clipping_and_flop_parity() -> None:
    """Verify shared-span clipping and FLOP-matched schedule check."""
    text = " ".join(f"word{i}" for i in range(600))
    clipped = clip_condition_text_shared_span(text, max_tokens=512, suffix_budget=64)
    assert len(clipped.split()) <= 448
    assert len(build_length_matched_neutral_ids([1, 2, 3, 4, 5], [9, 8])) == 5
    assert verify_flop_matched_schedule([32, 32], [32, 32])["matched"] is True


def test_generalist_invariants_pure_stdlib() -> None:
    """Verify stratified calibration, dev freeze, no fold prefixes, IUT, MT-LoRA."""
    prompts = {
        "coding": [f"code_{i}" for i in range(40)],
        "science_math": [f"math_{i}" for i in range(40)],
        "general_knowledge": [f"gk_{i}" for i in range(40)],
        "knowledge_work_if": [f"if_{i}" for i in range(40)],
    }
    strat = sample_stratified_calibration_prompts(
        prompts, (0.25, 0.25, 0.25, 0.25), total_prompts=32, seed=0
    )
    assert strat["counts_by_pillar"] == {
        "coding": 8,
        "science_math": 8,
        "general_knowledge": 8,
        "knowledge_work_if": 8,
    }

    sel = select_single_candidate_on_dev({"cand_a": [0.7, 0.8], "cand_b": [0.5, 0.6]})
    assert sel["frozen_candidate"] == "cand_a"
    try:
        assert_no_fold_prefixed_items(["fold_0:item_1", "fold_1:item_1"])
        raise AssertionError("Expected ValueError on fold-prefixed IDs")
    except ValueError:
        pass

    rng = random.Random(0)
    pillars = ("coding", "science_math", "general_knowledge", "knowledge_work_if")
    specs = [f"spec_{p}" for p in pillars]
    items = [
        ScoredItem(
            item_id=f"item_{i}",
            pillar=pillars[i % 4],
            cluster_id=f"cluster_{i % 8}",
            scores={
                "generalist": 0.90 + 0.02 * rng.random(),
                "static_hull_sum": 0.65 + 0.02 * rng.random(),
                **{s: 0.60 + 0.02 * rng.random() for s in specs},
            },
        )
        for i in range(48)
    ]
    iut = confirmatory_iut(
        items,
        "generalist",
        ["static_hull_sum", *specs],
        required=specs,
        alpha=0.01,
        n_boot=400,
        seed=0,
    )
    assert iut["iut_passed"] is True
    # Eight informative clusters: the exact sign-flip floor is 1/256.
    assert iut["max_p_one_sided"] == 1.0 / 256.0

    # Missing a constituent specialist must fail closed.
    try:
        confirmatory_iut(
            items,
            "generalist",
            ["static_hull_sum", *specs[:2]],
            required=specs,
            n_boot=200,
        )
        raise AssertionError("Expected ValueError when constituent specialist missing")
    except ValueError:
        pass

    # Independent MT-LoRA exposure check must reject self-comparison.
    ledger_bank = {
        "run_id": "bank_run",
        "supervised_tokens": 100_000,
        "optimizer_steps": 640,
    }
    ledger_mt = {
        "run_id": "mt_run",
        "supervised_tokens": 101_000,
        "optimizer_steps": 645,
    }
    res_exp = verify_independent_mt_lora_exposure(
        ledger_mt, ledger_bank, rel_tol=0.02, extra_search_steps=120
    )
    assert res_exp["data_matched_parity"] is True
    assert res_exp["compute_matched_mt_lora_steps"] == 760
    try:
        verify_independent_mt_lora_exposure(ledger_bank, ledger_bank)
        raise AssertionError("Expected ValueError on self-comparison")
    except ValueError:
        pass

    assert assert_normalized_prompt_disjointness(
        {"probe": ["p1"], "fit": ["f1"], "dev": ["d1"], "test": ["t1"]}
    )["disjoint"]


def test_runner_ast_and_py_compile() -> None:
    """Verify runner AST invariants and compile every Python module under muat/."""
    info = verify_runner_ast()
    assert info["retries_all_zero"] is True
    assert info["hub_upload_calls"] == 0
    for py_file in (EXPERIMENT_ROOT / "muat").glob("*.py"):
        py_compile.compile(str(py_file), doraise=True)
    py_compile.compile(str(EXPERIMENT_ROOT / "muat_dropin.py"), doraise=True)


def test_tensor_losses_projector_and_bf16_reload_if_torch_available() -> None:
    """Exercise low-rank losses, buffer projector, answer KL, and BF16 reload."""
    torch = _try_import_torch()
    if torch is None:
        return
    from muat.eval import compute_answer_only_kl_and_nll
    from muat.generalist import (
        build_static_hull_sum_delta,
        export_and_verify_reloaded_bf16_checkpoint,
        materialize_bf16_weights,
    )
    from muat.losses import effective_update_mse_lowrank
    from muat.probes import FrozenOrthonormalProjector

    torch.manual_seed(0)
    pa = torch.randn(2, 1, 1, 4, 16)
    pb = torch.randn(2, 1, 1, 12, 4)
    ta = torch.randn(2, 1, 1, 4, 16)
    tb = torch.randn(2, 1, 1, 12, 4)
    # Identity Sigma exactness vs dense Frobenius MSE.
    lr_id = effective_update_mse_lowrank(pa, pb, ta, tb, sigma=None, scale=2.0)
    dense_diff = 2.0 * (pb @ pa - tb @ ta)
    dense_id = (dense_diff**2).mean()
    assert torch.allclose(lr_id, dense_id, atol=1e-5, rtol=1e-4)

    # PSD Sigma_fit exactness vs dense tr(E Sigma E^T).
    m = torch.randn(16, 16)
    sigma = m @ m.T / 16.0 + 0.1 * torch.eye(16)
    lr_cov = effective_update_mse_lowrank(pa, pb, ta, tb, sigma=sigma, scale=2.0)
    dense_cov = (
        torch.einsum("...oi,ij,...oj->...", dense_diff, sigma, dense_diff)
        / (12.0 * 16.0)
    ).mean()
    assert torch.allclose(lr_cov, dense_cov, atol=1e-5, rtol=1e-4)

    # Frozen projector has 0 trainable params and registered buffers.
    proj = FrozenOrthonormalProjector.fit_train_only(torch.randn(12, 64), out_dim=32)
    assert sum(p.numel() for p in proj.parameters() if p.requires_grad) == 0
    assert "basis" in dict(proj.named_buffers())
    assert proj(torch.randn(3, 64)).shape == (3, 32)

    # Answer-only KL rejects empty masks and scores valid response tokens.
    s_logits = torch.randn(2, 6, 10)
    t_logits = torch.randn(2, 6, 10)
    labels = torch.tensor([[-100, -100, 1, 2, 3, 4], [-100, -100, -100, 5, 6, 7]])
    kl_res = compute_answer_only_kl_and_nll(s_logits, t_logits, labels)
    assert kl_res["n_supervised_tokens"] == 7

    # Single-round FP32->BF16 materialization and disk reload + static_hull_sum.
    w0 = torch.randn(8, 8, dtype=torch.bfloat16)
    d1 = {"w": torch.full((8, 8), 1e-3)}
    d2 = {"w": torch.full((8, 8), 2e-3)}
    hull = build_static_hull_sum_delta([d1, d2], [0.4, 0.6])
    assert torch.allclose(
        materialize_bf16_weights(w0, hull["w"]).float(),
        (w0.float() + hull["w"].float()).to(torch.bfloat16).float(),
    )
    with tempfile.TemporaryDirectory() as td:
        ckpt_res = export_and_verify_reloaded_bf16_checkpoint(
            {"w": w0}, hull, Path(td) / "generalist_bf16.pt"
        )
        assert ckpt_res["max_reload_diff"] == 0.0
        assert ckpt_res["dtype"] == "bfloat16"


if __name__ == "__main__":
    # Pure-stdlib runner for lightweight checks without pytest.
    for fn_name, fn in sorted(globals().items()):
        if fn_name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {fn_name}")
    print(json.dumps({"status": "ok"}))
