"""Unit tests for `prior_art_comparability` (`Prior-Inc-1..4`) & ablation lane AST."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from milestones.scripts.modal_muat_ablation_lane import (
    verify_ablation_lane_ast_and_volume_hygiene,
)
from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
    build_s1r_manifest,
    generate_s1r_family_pools,
)
from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
    build_s_c1e_narrow_arm_packets,
    classify_s_c1e_subdomain,
    s_c1e_target_probs,
)
from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch
from model_zoo.muat_lib import (
    m2_tokenization_gauge,
    m5_compilation_engine,
    prior_art_comparability,
)
from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene


def test_prior_inc_1_tokenize_detokenize_all_chunks_and_layouts() -> None:
    gen = torch.Generator().manual_seed(20261210)
    w = torch.randn((19, 37), generator=gen, dtype=torch.float64)
    for c_sz in (16, 32, 64):
        for lay in ("row", "col", "block_2d", "balanced_svd"):
            tb = m2_tokenization_gauge.tokenize_weight_matrix(
                w, chunk_size=c_sz, layout=lay  # type: ignore[arg-type]
            )
            assert tb.tokens.shape == tb.valid_mask.shape
            assert tb.tokens.shape[1] == c_sz
            w_rec = prior_art_comparability.detokenize_weight_matrix(tb)
            assert w_rec.shape == w.shape
            assert torch.allclose(w_rec, w, atol=1e-11)

    with pytest.raises(ValueError, match="block_2d"):
        m2_tokenization_gauge.tokenize_weight_matrix(w, chunk_size=17, layout="block_2d")


def test_prior_inc_1_layerwise_pre_activations_gru_and_tf() -> None:
    x = torch.randint(0, 20, (6, 12), dtype=torch.long)
    tf = build_s_rung_arch("s1_tf_34k")
    gru = build_s_rung_arch("s1_gru_35k")
    tf_recs = prior_art_comparability.extract_2d_weights_and_pre_activations(tf, x)
    gru_recs = prior_art_comparability.extract_2d_weights_and_pre_activations(gru, x)
    assert len(tf_recs) == 9
    assert len(gru_recs) == 5
    for _nm, w, act in [*tf_recs, *gru_recs]:
        assert w.ndim == 2 and act.ndim == 2
        assert w.shape[1] == act.shape[1]


def test_prior_inc_3_weighted_dual_gram_primal_dual_parity_and_blind_dsib() -> None:
    gen = torch.Generator().manual_seed(1234)
    h = torch.randn((48, 32), generator=gen, dtype=torch.float64)
    dy = torch.randn((48, 8), generator=gen, dtype=torch.float64)
    w_samp = torch.linspace(0.5, 9.0, 48, dtype=torch.float64)

    dual = m5_compilation_engine.solve_dual_gram_ridge_head(
        h, dy, base_feature_ridge=0.25, bias_ridge=0.35, sample_weights=w_samp
    )
    primal = m5_compilation_engine.solve_primal_ridge_head(
        h, dy, base_feature_ridge=0.25, bias_ridge=0.35, sample_weights=w_samp
    )
    assert torch.allclose(dual.delta_weight, primal.delta_weight, atol=1e-12)
    assert torch.allclose(dual.delta_bias, primal.delta_bias, atol=1e-12)

    # Verify zero-oracle packet behavioral subdomain detector gets 100% exact masks
    pools = generate_s1r_family_pools()
    penc = pools["P_enc_seqs"]
    diag32 = pools["disclosed_diag32_indices"]
    sub_true = classify_s_c1e_subdomain(penc)

    axes_uv = np.asarray(
        [
            [0.0, 0.0],
            [0.0, 0.25],
            [0.0, 0.5],
            [0.0, 0.75],
            [0.0, 1.0],
            [0.25, 0.0],
            [0.5, 0.0],
            [0.75, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    axes_sigs = np.stack(
        [
            s_c1e_target_probs(penc, float(u), float(v), 0.0, idx % 4)
            for idx, (u, v) in enumerate(axes_uv)
        ],
        axis=0,
    )
    os_p = s_c1e_target_probs(penc, 0.5, 0.5, 0.85, 1)
    dummy_512 = np.zeros((len(diag32), 8), dtype=np.float32)
    pkts = build_s_c1e_narrow_arm_packets(
        axes_sigs, axes_uv, os_p, diag32, dummy_512
    )
    pre_penc = s_c1e_target_probs(penc, 0.0, 0.5, 0.0, 2)
    masks = prior_art_comparability.detect_blind_behavioral_subdomains_from_packet(
        pre_penc, pkts["axes_9x192_plus_exact_diag32"], diag32
    )
    assert np.array_equal(masks["m_sib_hat"], sub_true == 3)
    assert np.array_equal(masks["m_joint_hat"], sub_true == 0)
    assert np.array_equal(masks["m_u_hat"], sub_true == 1)
    assert np.array_equal(masks["m_pres_nonsib_hat"], sub_true == 2)


def test_prior_inc_4_continuous_dr_gauge_and_balanced_relu_recovery() -> None:
    torch.manual_seed(77)
    tf = build_s_rung_arch("s1_tf_34k").double()
    tf.eval()
    assert isinstance(tf, prior_art_comparability.CSuiteTransformer)
    x = torch.randint(0, 20, (16, 12), dtype=torch.long)

    gauged, meta = prior_art_comparability.apply_continuous_dr_gauge_to_transformer(
        tf, seed=99
    )
    assert meta["raw_param_rel_frobenius_drift"] > 0.25
    with torch.no_grad():
        y0 = tf(x)
        y1 = gauged(x)
    assert torch.allclose(y0, y1, atol=1e-11)

    c0 = prior_art_comparability.canonicalize_transformer_ffn_relu_balance(tf)
    c1 = prior_art_comparability.canonicalize_transformer_ffn_relu_balance(gauged)
    for b0, b1 in zip(c0.blocks, c1.blocks, strict=True):
        assert torch.allclose(b0.ff1.weight, b1.ff1.weight, atol=1e-11)
        assert torch.allclose(b0.ff1.bias, b1.ff1.bias, atol=1e-11)
        assert torch.allclose(b0.ff2.weight, b1.ff2.weight, atol=1e-11)


def test_prior_inc_1_to_4_mini_fixture_and_programmatic_report(
    tmp_path: Path,
) -> None:
    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    keep_blks = {
        "S1R_train_cal_s1_gru_35k_blk00",
        "S1R_train_cal_s1_tf_34k_blk00",
        "S1R_dev_val_s1_gru_35k_blk00",
        "S1R_dev_val_s1_tf_34k_blk00",
    }
    mini_man = {
        **manifest,
        "independent_blocks": [
            b
            for b in manifest["independent_blocks"]
            if b["cluster_block_id"] in keep_blks
        ],
        "subjects": [
            s for s in manifest["subjects"] if s["cluster_block_id"] in keep_blks
        ],
    }
    # Save deterministic checkpoints ensuring _src_low_s* and _src_high_s* are byte-identical
    raw_by_seed: dict[tuple[str, int], bytes] = {}
    for s in mini_man["subjects"]:
        key = (str(s["arch_id"]), int(s["lineage_seed"]))
        if key not in raw_by_seed:
            torch.manual_seed(int(s["lineage_seed"]))
            m = build_s_rung_arch(str(s["arch_id"]))
            buf = io.BytesIO()
            torch.save({"state_dict": m.state_dict()}, buf)
            raw_by_seed[key] = buf.getvalue()
        (tmp_path / f"{s['subject_id']}.pt").write_bytes(raw_by_seed[key])

    mini_pools = {
        **pools,
        "X_cal_fit_seqs": pools["X_cal_fit_seqs"]
        .reshape(128, 4, 12)[::8]
        .reshape(-1, 12),
        "D_eval_dev_seqs": pools["D_eval_dev_seqs"]
        .reshape(384, 8, 12)[::16]
        .reshape(-1, 12),
    }
    res = prior_art_comparability.run_full_prior_inc_1_to_4_s1r_suite(
        ckpt_root=tmp_path,
        manifest=mini_man,
        pools=mini_pools,
        expected_150slot_sha256=None,
        device="cpu",
        direct_steps=1,
        lora_gauge_steps=1,
        enforce_f0_dev_parity=False,
    )
    assert res["scope_and_isolation"]["n_public_slots_verified"] == 60
    assert res["scope_and_isolation"]["n_distinct_checkpoints_verified"] == 52
    assert res["scope_and_isolation"]["n_byte_identical_source_twin_pairs_verified"] == 8

    md = prior_art_comparability.render_and_verify_prior_inc_1_to_4_report(
        res, json_receipt_sha256="a" * 64
    )
    md_path = tmp_path / "PRIOR_INC_1_TO_4_ABLATION_REPORT.md"
    md_path.write_text(md, encoding="utf-8")
    hyg = verify_markdown_repo_hygiene([md_path])
    assert hyg["markdown_files_checked"] == 1

    # If real S1-R receipt & report are present in repo, verify exact programmatic parity
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    real_json = m6_dir / "prior_inc_1_to_4_comparability_results.json"
    real_md = m6_dir / "PRIOR_INC_1_TO_4_ABLATION_REPORT.md"
    if real_json.exists() and real_md.exists():
        import hashlib
        import json

        raw_bytes = real_json.read_bytes()
        sha_hex = hashlib.sha256(raw_bytes).hexdigest()
        doc = json.loads(raw_bytes.decode("utf-8"))
        expected_md = prior_art_comparability.render_and_verify_prior_inc_1_to_4_report(
            doc, json_receipt_sha256=sha_hex
        )
        assert real_md.read_text(encoding="utf-8") == expected_md


def test_ablation_lane_ast_and_volume_guard_rejects_violations(
    tmp_path: Path,
) -> None:
    timeouts = verify_ablation_lane_ast_and_volume_hygiene()
    assert timeouts["run_ablation_and_regression_remote"] == 420
    assert timeouts["run_prior_inc_1_to_4_s1r_l4_remote"] == 600

    orig_src = (
        REPO_ROOT / "milestones" / "scripts" / "modal_muat_ablation_lane.py"
    ).read_text(encoding="utf-8")

    bad_sealed = tmp_path / "bad_sealed.py"
    bad_sealed.write_text(
        orig_src.replace("muat-zoo1-s-c1e-dev", "muat-zoo1-s-c1e-sealed"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Forbidden sealed/vault"):
        verify_ablation_lane_ast_and_volume_hygiene(bad_sealed)

    bad_rw = tmp_path / "bad_rw.py"
    bad_rw.write_text(
        orig_src.replace("s_c1e_dev_vol.read_only()", "s_c1e_dev_vol"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="read_only"):
        verify_ablation_lane_ast_and_volume_hygiene(bad_rw)
