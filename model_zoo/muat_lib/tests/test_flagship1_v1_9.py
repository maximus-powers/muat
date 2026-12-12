"""Production dispatch, checkpoint and trajectory witnesses for v1.9."""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import (
    AlbertConfig,
    AlbertForMaskedLM,
    BertConfig,
    BertModel,
    ConvNextV2Config,
    ConvNextV2ForImageClassification,
    DeiTConfig,
    DeiTForImageClassificationWithTeacher,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from milestones.scripts import modal_flagship1_hyper_decoder as driver
from model_zoo.muat_lib import flagship1_v1_8_remediation as rem
from model_zoo.muat_lib import hyper_tangent_flagship1 as ht
from model_zoo.muat_lib.harness.billing_guard import BillingCapExceededError
from model_zoo.muat_lib.tests.test_hyper_tangent_flagship1 import (
    _write_legacy_v4_vit_checkpoint,
)


@pytest.mark.parametrize(
    ("study", "project", "amounts", "live", "error"),
    [
        (26.15, 59.50, (25.920745, 57.730722), False, "16.50"),
        (26.15, 59.50, (25.920745, 57.730722), True, ""),
        (26.15, 52.00, (25.920745, 57.730722), True, "52.00"),
        (18.65, 52.00, (18.622132 + 7.60, 57.730722), True, "18.65"),
        (26.15, 59.50, (26.16, 57.730722), True, "26.15"),
        (26.15, 59.50, (25.920745, 59.51), True, "59.50"),
        (30.00, 70.00, (28.51, 61.00), True, "28.50"),
        (30.00, 70.00, (28.49, 61.51), True, "61.50"),
    ],
)
def test_caps(study, project, amounts, live, error):
    guard = MagicMock()
    guard._load_registry_unlocked.return_value = {
        "entries": [{
            "entry_id": "reserved",
            "status": "RESERVED",
            "study_id": driver.FLAGSHIP1_STUDY_ID,
            "reserved_upper_bound_usd": 7.60,
        }],
        "study_subcaps_usd": {driver.FLAGSHIP1_STUDY_ID: study},
        "global_project_cap_usd": project,
    }
    guard.compute_effective_spend.side_effect = amounts
    kwargs = {"entry_id": "reserved", "app_id": "test"}
    if live:
        kwargs.update(
            study_subcap_usd=driver.FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD,
            global_cap_usd=driver.FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD,
        )
    if error:
        with pytest.raises(BillingCapExceededError, match=error):
            driver.bind_and_verify_authoritative_stage1b_reservation(guard, **kwargs)
        guard._save_registry_unlocked.assert_not_called()
    else:
        driver.bind_and_verify_authoritative_stage1b_reservation(guard, **kwargs)
        guard._save_registry_unlocked.assert_called_once()


@pytest.mark.parametrize(
    "fault",
    [
        "old_only",
        "no_receipt",
        "cross_digest",
        "revision",
        "panel",
        "manifest_pin",
        "receipt_pin",
        "empty_manifest_pin",
        "empty_receipt_pin",
        "non_hex_receipt_pin",
        "all_passed",
        "hub_22_node_256_probe_verified",
        "v1_10_production_witnesses_passed",
    ],
)
def test_entrypoint_denies_before_binding(tmp_path, monkeypatch, fault):
    relative = Path("milestones/06_empirical_and_open_llms")
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    for suffix in ("census", "manifest_v1_7", "manifest_v1_8", "manifest_v1_9"):
        source = driver.REPO_ROOT / relative / f"flagship1_phase1a_{suffix}.json"
        shutil.copy(source, directory)
    monkeypatch.setattr(driver, "REPO_ROOT", tmp_path)
    monkeypatch.setenv(
        "MUAT_AUTHORITATIVE_BILLING_REGISTRY", str(tmp_path / "unused.json")
    )
    monkeypatch.setattr(driver, "verify_flagship1_driver_ast_and_phase1b_gate", dict)
    bind = MagicMock(side_effect=AssertionError("reservation touched"))
    monkeypatch.setattr(
        driver, "bind_and_verify_authoritative_stage1b_reservation", bind
    )
    for name in (
        "run_stage1b_fit_gpu_worker",
        "run_stage1b_eval_gpu_worker",
        "run_flagship1_isolated_cpu_code_judge_remote",
        "run_flagship1_isolated_cpu_code_judge_stream_remote",
    ):
        monkeypatch.setattr(driver, name, None)
    doc = driver.build_flagship1_phase1a_v1_10_manifest(directory)
    if fault == "revision":
        doc["stage1_active_models"][0]["sha"] = "0" * 40
    if fault == "panel":
        doc["v1_10_dispatch"]["probes_per_node"] = 1
    raw = driver._canonical_bytes(doc)
    digest = hashlib.sha256(raw).hexdigest()
    receipt = {
        "manifest_sha256": digest if fault != "cross_digest" else "a" * 64,
        "all_passed": True,
        "hub_22_node_256_probe_verified": True,
        "v1_10_production_witnesses_passed": True,
    }
    if fault in receipt:
        receipt[fault] = 1  # truthy is insufficient
    receipt_raw = driver._canonical_bytes(receipt)
    receipt_digest = hashlib.sha256(receipt_raw).hexdigest()
    if fault != "old_only":
        (directory / "flagship1_phase1a_manifest_v1_10.json").write_bytes(raw)
    if fault != "no_receipt":
        (directory / "flagship1_phase1a_falsifier_receipt_v1_10.json").write_bytes(
            receipt_raw
        )
    manifest_pin = {"manifest_pin": "0" * 64, "empty_manifest_pin": ""}.get(
        fault, digest
    )
    receipt_pin = {
        "receipt_pin": "0" * 64,
        "empty_receipt_pin": "",
        "non_hex_receipt_pin": "A" * 64,
    }.get(fault, receipt_digest)
    monkeypatch.setattr(driver, "PINNED_DISPATCH_MANIFEST_V1_10_SHA256", manifest_pin)
    monkeypatch.setattr(driver, "PINNED_DISPATCH_RECEIPT_V1_10_SHA256", receipt_pin)
    with pytest.raises(RuntimeError, match=r"(?i)v1[._]10"):
        driver.main(
            mode="phase1b-stage1-gpu",
            confirm_astra_flagship1_stage1b_approved=True,
            authoritative_reservation_entry_id="reserved",
        )
    bind.assert_not_called()


def test_dispatch_gate_pins_fail_closed_and_positive(tmp_path, monkeypatch):
    relative = Path("milestones/06_empirical_and_open_llms")
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    for suffix in ("census", "manifest_v1_8", "manifest_v1_9"):
        source = driver.REPO_ROOT / relative / f"flagship1_phase1a_{suffix}.json"
        shutil.copy(source, directory)
    doc = driver.build_flagship1_phase1a_v1_10_manifest(directory)
    raw = driver._canonical_bytes(doc)
    digest = hashlib.sha256(raw).hexdigest()
    forged_receipt = {
        "manifest_sha256": digest,
        "all_passed": True,
        "hub_22_node_256_probe_verified": True,
        "v1_10_production_witnesses_passed": True,
    }
    receipt_raw = driver._canonical_bytes(forged_receipt)
    receipt_digest = hashlib.sha256(receipt_raw).hexdigest()
    (directory / "flagship1_phase1a_manifest_v1_10.json").write_bytes(raw)
    (directory / "flagship1_phase1a_falsifier_receipt_v1_10.json").write_bytes(
        receipt_raw
    )
    assert digest == driver.PINNED_DISPATCH_MANIFEST_V1_10_SHA256
    committed_rec = (
        driver.REPO_ROOT / relative / "flagship1_phase1a_falsifier_receipt_v1_10.json"
    )
    if committed_rec.exists():
        expected_rec_pin = hashlib.sha256(committed_rec.read_bytes()).hexdigest()
        assert driver.PINNED_DISPATCH_RECEIPT_V1_10_SHA256 in ("", expected_rec_pin)
    else:
        assert driver.PINNED_DISPATCH_RECEIPT_V1_10_SHA256 == ""
    # Empty receipt pin fails closed via explicit monkeypatch (post-stamp safe!)
    monkeypatch.setattr(driver, "PINNED_DISPATCH_RECEIPT_V1_10_SHA256", "")
    with pytest.raises(RuntimeError, match="must be stamped with non-empty 64-hex"):
        driver.validate_stage1b_pre_reservation_dispatch_gate(directory)
    # Empty manifest pin also fails closed
    monkeypatch.setattr(driver, "PINNED_DISPATCH_MANIFEST_V1_10_SHA256", "")
    monkeypatch.setattr(driver, "PINNED_DISPATCH_RECEIPT_V1_10_SHA256", receipt_digest)
    with pytest.raises(RuntimeError, match="must be stamped with non-empty 64-hex"):
        driver.validate_stage1b_pre_reservation_dispatch_gate(directory)
    # Preflight self-check (require_signed_off_pins=False) checks schema & digest
    _, pre_man, pre_rec = driver.validate_stage1b_pre_reservation_dispatch_gate(
        directory, require_signed_off_pins=False
    )
    assert pre_man == digest
    assert pre_rec == receipt_digest
    # Explicit 64-hex pins pass when matching and reject mismatched 64-hex receipt pin
    _, ok_man, ok_rec = driver.validate_stage1b_pre_reservation_dispatch_gate(
        directory,
        expected_manifest_sha256=digest,
        expected_receipt_sha256=receipt_digest,
    )
    assert ok_man == digest
    assert ok_rec == receipt_digest
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        driver.validate_stage1b_pre_reservation_dispatch_gate(
            directory,
            expected_manifest_sha256=digest,
            expected_receipt_sha256="f" * 64,
        )


def test_worker_digest_and_run_namespace():
    doc = driver.build_flagship1_phase1a_v1_10_manifest()
    digest = hashlib.sha256(driver._canonical_bytes(doc)).hexdigest()
    assert driver._worker_manifest({"expected_manifest_sha256": digest}) == doc
    with pytest.raises(RuntimeError, match="worker manifest"):
        driver._worker_manifest({"expected_manifest_sha256": "0" * 64})
    volume = MagicMock()
    for invalid in ("", "stage1b", "..", ".", "../run", "/vol", "run 1"):
        with pytest.raises(RuntimeError, match="run ID"):
            driver._claim_stage1b_run(volume, invalid, digest, False)
    volume.listdir.return_value = [
        SimpleNamespace(path=name) for name in ("stage1b_runs", "run", "old")
    ]
    with pytest.raises(RuntimeError, match="non-empty"):
        driver._claim_stage1b_run(volume, "run", digest, False)
    volume.read_file.return_value = [b"{}"]
    with pytest.raises(RuntimeError, match="resume"):
        driver._claim_stage1b_run(volume, "run", digest, True)
    volume.batch_upload.assert_not_called()
    volume.listdir.return_value = []
    volume.read_file.return_value = [
        driver._canonical_bytes({"expected_manifest_sha256": digest, "run_id": "run"})
    ]
    resumed = driver._claim_stage1b_run(volume, "run", digest, True)
    assert resumed.startswith("stage1b_runs/run/resume_")
    volume.batch_upload.assert_called_once_with(force=False)


def _load(path: Path, modality: str):
    return driver._load_hf_stage1_subject_and_tokenizer(
        str(path),
        "a" * 40,
        modality,
        None,
        device="cpu",
        allow_local_test_checkpoint=True,
    )[0]


def _zero_drift(path, modality):
    torch.manual_seed(71)
    first = _load(path, modality)
    torch.manual_seed(72)
    second = _load(path, modality)
    for accessor in ("named_parameters", "named_buffers"):
        left = dict(getattr(first, accessor)())
        right = dict(getattr(second, accessor)())
        assert left.keys() == right.keys()
        for key, left_val in left.items():
            assert torch.equal(left_val, right[key]), key
    return first


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize(
    "drop", ["vit.encoder.layer.0.intermediate.dense.weight", "classifier.weight"]
)
def test_legacy_vit_production(tmp_path, binary, drop):
    raw = _write_legacy_v4_vit_checkpoint(tmp_path, num_hidden_layers=1)
    path = tmp_path / "model.safetensors"

    def write():
        if binary:
            path.unlink(missing_ok=True)
            torch.save(raw, tmp_path / "pytorch_model.bin")
        else:
            save_file(raw, str(path))

    write()
    model = _zero_drift(tmp_path, "vision")
    audit = rem.audit_subject_execution_dtype_and_readout(model, "vision", "base")
    assert audit["precision_scheme"] == "FP32"
    assert audit["native_readout_kind"] == "image_classification_logits"
    del raw[drop]
    write()
    with pytest.raises(RuntimeError):
        _load(tmp_path, "vision")


def test_qwen_production(tmp_path, monkeypatch):
    monkeypatch.setattr(rem, "load_pinned_stage1_tokenizer_for_subject", MagicMock())
    cfg = Qwen2Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2, vocab_size=128, tie_word_embeddings=True,
    )
    cfg.save_pretrained(tmp_path)
    raw = Qwen2ForCausalLM(cfg).state_dict()
    raw.pop("lm_head.weight", None)
    path = tmp_path / "model.safetensors"
    save_file(raw, str(path))
    model = _zero_drift(tmp_path, "causal_llm")
    audit = rem.audit_subject_execution_dtype_and_readout(model, "causal_llm", "lora")
    assert audit["precision_scheme"] == "BF16_MERGED_LORA"
    assert audit["native_readout_kind"] == "causal_lm_head_logits"
    del raw["model.layers.0.self_attn.q_proj.weight"]
    save_file(raw, str(path))
    with pytest.raises(RuntimeError):
        _load(tmp_path, "causal_llm")


def test_legacy_bert_production(tmp_path, monkeypatch):
    monkeypatch.setattr(rem, "load_pinned_stage1_tokenizer_for_subject", MagicMock())
    cfg = BertConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, vocab_size=128,
    )
    config = cfg.to_dict()
    config.pop("model_type")
    (tmp_path / "config.json").write_text(json.dumps(config))
    raw = {
        "bert." + key.replace("LayerNorm.weight", "LayerNorm.gamma")
        .replace("LayerNorm.bias", "LayerNorm.beta"): value
        for key, value in BertModel(cfg).state_dict().items()
    }
    path = tmp_path / "pytorch_model.bin"
    torch.save(raw, path)
    model = _zero_drift(tmp_path, "masked_text_encoder")
    audit = rem.audit_subject_execution_dtype_and_readout(
        model, "masked_text_encoder", "base"
    )
    assert audit["precision_scheme"] == "FP32"
    assert audit["native_readout_kind"] == "encoder_hidden_state_projection"
    assert audit["dropped_unused_head_or_pooler_n_elements"] == 32 * 33
    raw["rogue.weight"] = torch.ones(2)
    torch.save(raw, path)
    with pytest.raises(RuntimeError):
        _load(tmp_path, "masked_text_encoder")
    del raw["rogue.weight"], raw["bert.embeddings.word_embeddings.weight"]
    torch.save(raw, path)
    with pytest.raises(RuntimeError):
        _load(tmp_path, "masked_text_encoder")


@pytest.mark.parametrize("scheme", rem.TRAJECTORY_SCHEMES_3)
@pytest.mark.parametrize("exit_kind", ["normal", "break", "exception"])
def test_transpose_restore_and_release(monkeypatch, scheme, exit_kind):
    saved_refs = []

    def capture(model):
        snap = rem.snapshot_subject_storage_and_reference(model)
        assert len(snap.saved_storages) == 1
        saved_refs.extend(weakref.ref(v[1]) for v in snap.saved_storages.values())
        saved_refs.append(weakref.ref(snap))
        return snap

    monkeypatch.setattr(ht, "snapshot_subject_storage_and_reference", capture)
    subj_cpu = nn.Module()
    subj_cpu.a = nn.Linear(4, 4, bias=False)
    subj_cpu.b = nn.Linear(4, 4, bias=False)
    subj_cpu.b.weight = nn.Parameter(subj_cpu.a.weight.T)
    subj_cpu.register_buffer("slice", subj_cpu.a.weight.detach()[1:, 1:])
    weak_subj = weakref.ref(subj_cpu)
    original = subj_cpu.a.weight.detach().clone()
    ptr = subj_cpu.a.weight.untyped_storage().data_ptr()
    q_ctx = ht.iter_subject_precision_variants_streaming(
        subj_cpu, {}, [], variant_names=[scheme],
        simulation_forward_dtype="FP32_dequant",
    )
    try:
        for _, active, _audit in q_ctx:
            for name, pristine in (("a", original), ("b", original.T)):
                expected = rem.quantize_weight_tensor_streamed(pristine, scheme)
                assert torch.equal(getattr(active, name).weight, expected.dequantized)
            audit = rem.audit_subject_execution_dtype_and_readout(
                active, "vision", "quant", scheme
            )
            assert audit["precision_scheme"] == scheme.split("_")[0]
            assert audit["dequantized_forward_dtype"] == "torch.float32"
            del active
            if exit_kind == "break":
                break
            if exit_kind == "exception":
                with pytest.raises(RuntimeError, match="injected"):
                    q_ctx.throw(RuntimeError("injected"))
    finally:
        q_ctx.close()
        del q_ctx
    assert subj_cpu.a.weight.stride() == (4, 1)
    assert subj_cpu.b.weight.stride() == (1, 4)
    assert torch.equal(subj_cpu.a.weight, original)
    assert torch.equal(subj_cpu.b.weight, original.T)
    assert subj_cpu.slice.storage_offset() == original[1:, 1:].storage_offset()
    for tensor in (subj_cpu.a.weight, subj_cpu.b.weight, subj_cpu.slice):
        assert tensor.untyped_storage().data_ptr() == ptr
    with torch.no_grad():
        subj_cpu.a.weight[0, 1] += 1
    assert subj_cpu.a.weight[0, 1] == subj_cpu.b.weight[1, 0]
    del subj_cpu
    gc.collect()
    assert weak_subj() is None
    assert saved_refs and all(ref() is None for ref in saved_refs)


def test_census_categories_and_unexplained_difference():
    model = nn.BatchNorm1d(4)
    raw = model.state_dict()
    raw["bert.pooler.dense.bias"] = torch.zeros(4)
    raw["output.weight"] = model.weight.detach().clone()

    def reconcile():
        return rem.reconcile_manifest_vs_executed_param_provenance(
            model, raw, {}, aliases={"output.weight": "weight"}, is_bin=False,
            modality="masked_text_encoder", mode="native_masked_lm",
        )

    audit = reconcile()
    assert audit["checkpoint_buffer_n_elements"] == sum(
        t.numel() for t in model.buffers()
    )
    assert audit["checkpoint_duplicate_tied_alias_keys"] == ["output.weight"]
    assert audit["dropped_unused_head_or_pooler_keys"] == ["bert.pooler.dense.bias"]
    assert audit["unexplained_param_count_diff"] == 0
    raw["extra.weight"] = torch.ones(1)
    with pytest.raises(RuntimeError, match="Unexplained"):
        reconcile()


def test_strict_info_errors_and_ties():
    cfg = Qwen2Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg)
    model.tie_weights()
    raw = dict(model.state_dict())
    raw.pop("lm_head.weight", None)

    def validate(**updates):
        info = {"missing_keys": ["lm_head.weight"], "unexpected_keys": [], **updates}
        return rem.validate_stage1_loading_info(
            model, info, raw, cfg, "causal_llm", "causal_lm_head_logits"
        )

    assert validate()["lm_head.weight"] == "model.embed_tokens.weight"
    for key in ("mismatched_keys", "error_msgs", "error_messages", "unexpected_keys"):
        with pytest.raises(RuntimeError):
            validate(**{key: ["rogue.weight"]})
    cfg.tie_word_embeddings = False
    with pytest.raises(RuntimeError, match="Missing"):
        validate()
    cfg.tie_word_embeddings = True
    del raw["model.embed_tokens.weight"]
    with pytest.raises(RuntimeError, match="input token"):
        validate()


def test_mixed_and_fp16_lora_labels():
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 1)).half()
    fp16 = rem.audit_subject_execution_dtype_and_readout(model, "vision", "lora")
    assert fp16["precision_scheme"] == "FP16_MERGED_LORA"
    model[1].float()
    mixed = rem.audit_subject_execution_dtype_and_readout(model, "vision", "base")
    assert mixed["precision_scheme"] == "MIXED_FP16"
    assert mixed["compressed_storage_scheme"] == "NONE"


def test_fit_input_provenance_and_schema(tmp_path, monkeypatch):
    manifest = driver.build_flagship1_phase1a_v1_9_manifest()
    roster = {r["repo_id"]: r for r in manifest["stage1_active_models"]}
    spec = {"expected_manifest_sha256": "a" * 64}
    binding = driver._fit_shard1_binding(spec, roster)
    path = tmp_path / "shard1_sub1b_vis.pt"
    path.write_bytes(b"immutable")
    proof = {**binding, "sha256": driver._fit_shard1_digest(path)}
    path.with_suffix(".json").write_bytes(driver._canonical_bytes(proof))
    reader = MagicMock(return_value={"d_eval": []})
    monkeypatch.setattr(driver, "_load_stage1b_artifact", reader)
    for field in ("node_revisions", "manifest_sha256"):
        with pytest.raises(RuntimeError, match="proof"):
            driver._checked_fit_shard1(
                path, {**binding, field: "wrong"}, runs_root=tmp_path
            )
    reader.assert_not_called()
    with pytest.raises(RuntimeError, match="fit-only schema"):
        driver._checked_fit_shard1(path, binding, runs_root=tmp_path)
    assert path.read_bytes() == b"immutable"


def test_roster_compat_albert_and_jina_reranker():
    # 1. AlbertForMaskedLM with albert.pooler.{weight,bias} in checkpoint
    albert_cfg = AlbertConfig(
        embedding_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    albert_model = AlbertForMaskedLM(albert_cfg)
    albert_model.tie_weights()
    albert_raw = dict(albert_model.state_dict())
    albert_raw.pop("predictions.decoder.weight", None)
    albert_raw["albert.pooler.weight"] = torch.zeros(32, 32)
    albert_raw["albert.pooler.bias"] = torch.zeros(32)
    albert_info = {
        "missing_keys": ["predictions.decoder.weight"],
        "unexpected_keys": ["albert.pooler.weight", "albert.pooler.bias"],
    }
    albert_aliases = rem.validate_stage1_loading_info(
        albert_model,
        albert_info,
        albert_raw,
        albert_cfg,
        "masked_text_encoder",
        "native_masked_lm",
    )
    albert_prov = rem.reconcile_manifest_vs_executed_param_provenance(
        albert_model,
        albert_raw,
        {},
        aliases=albert_aliases,
        is_bin=False,
        modality="masked_text_encoder",
        mode="native_masked_lm",
    )
    assert albert_prov["unexplained_param_count_diff"] == 0
    assert albert_prov["dropped_unused_head_or_pooler_keys"] == [
        "albert.pooler.bias",
        "albert.pooler.weight",
    ]
    assert albert_prov["dropped_unused_head_or_pooler_n_elements"] == 32 * 33

    # 2. jina-reranker-v3 auxiliary projector.* head in causal_lm mode
    q_cfg = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    q_model = Qwen2ForCausalLM(q_cfg)
    q_model.tie_weights()
    q_raw = dict(q_model.state_dict())
    q_raw.pop("lm_head.weight", None)
    q_raw["projector.0.weight"] = torch.zeros(16, 32)
    q_raw["projector.2.weight"] = torch.zeros(16, 16)
    q_info = {
        "missing_keys": ["lm_head.weight"],
        "unexpected_keys": ["projector.0.weight", "projector.2.weight"],
    }
    q_aliases = rem.validate_stage1_loading_info(
        q_model, q_info, q_raw, q_cfg, "causal_llm", "causal_lm_head_logits"
    )
    q_prov = rem.reconcile_manifest_vs_executed_param_provenance(
        q_model,
        q_raw,
        {},
        aliases=q_aliases,
        is_bin=False,
        modality="causal_llm",
        mode="causal_lm_head_logits",
    )
    assert q_prov["unexplained_param_count_diff"] == 0
    assert q_prov["dropped_unused_head_or_pooler_keys"] == [
        "projector.0.weight",
        "projector.2.weight",
    ]
    assert q_prov["dropped_unused_head_or_pooler_n_elements"] == 16 * 32 + 16 * 16
    # Missing causal backbone weight alongside projector.* must still fail closed!
    with pytest.raises(RuntimeError, match="Missing checkpoint tensor"):
        rem.validate_stage1_loading_info(
            q_model,
            {
                "missing_keys": [
                    "lm_head.weight",
                    "model.layers.0.self_attn.q_proj.weight",
                ],
                "unexpected_keys": ["projector.0.weight"],
            },
            q_raw,
            q_cfg,
            "causal_llm",
            "causal_lm_head_logits",
        )


def test_roster_compat_timm_wrapper_and_gptneo():
    # 1. timm_wrapper model where raw keys omit the timm_model. prefix
    class _SyntheticTimmWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="timm_wrapper")
            self.timm_model = nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 2))

    timm_mod = _SyntheticTimmWrapper()
    timm_raw = {
        k.removeprefix("timm_model."): v.detach().clone()
        for k, v in timm_mod.state_dict().items()
    }
    timm_prov = rem.reconcile_manifest_vs_executed_param_provenance(
        timm_mod,
        timm_raw,
        {},
        aliases={},
        is_bin=False,
        modality="vision",
        mode="image_classification_logits",
    )
    assert timm_prov["unexplained_param_count_diff"] == 0
    assert timm_prov["checkpoint_buffer_n_elements"] == sum(
        t.numel() for t in timm_mod.buffers()
    )
    timm_raw["rogue.weight"] = torch.ones(3)
    with pytest.raises(RuntimeError, match="Unexplained"):
        rem.reconcile_manifest_vs_executed_param_provenance(
            timm_mod,
            timm_raw,
            {},
            aliases={},
            is_bin=False,
            modality="vision",
            mode="image_classification_logits",
        )

    # 2. GPT-Neo causal mask buffers .attn.attention.bias & .attn.attention.masked_bias
    q_cfg = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    q_model = Qwen2ForCausalLM(q_cfg)
    q_model.tie_weights()
    assert rem._computed_checkpoint_buffer(
        "transformer.h.0.attn.attention.bias", "causal_llm"
    )
    assert rem._computed_checkpoint_buffer(
        "transformer.h.0.attn.attention.masked_bias", "causal_llm"
    )
    neo_raw = dict(q_model.state_dict())
    neo_raw.pop("lm_head.weight", None)
    neo_raw["transformer.h.0.attn.attention.bias"] = torch.ones(1, 1, 8, 8)
    neo_raw["transformer.h.0.attn.attention.masked_bias"] = torch.tensor(-1e4)
    neo_aliases = rem.validate_stage1_loading_info(
        q_model,
        {
            "missing_keys": ["lm_head.weight"],
            "unexpected_keys": [
                "transformer.h.0.attn.attention.bias",
                "transformer.h.0.attn.attention.masked_bias",
            ],
        },
        neo_raw,
        q_cfg,
        "causal_llm",
        "causal_lm_head_logits",
    )
    neo_prov = rem.reconcile_manifest_vs_executed_param_provenance(
        q_model,
        neo_raw,
        {},
        aliases=neo_aliases,
        is_bin=False,
        modality="causal_llm",
        mode="causal_lm_head_logits",
    )
    expected_neo_buf = 8 * 8 + 1
    assert neo_prov["unexplained_param_count_diff"] == 0
    assert neo_prov["checkpoint_buffer_n_elements"] == expected_neo_buf


def test_weights_only_stage1b_and_split_cache_round_trip(tmp_path):
    # Stage-1B shard artifact save -> weights_only=True reload (with numpy scalars)
    expected_float = 0.125
    expected_int = 7
    expected_count = 4
    desc = ht.UniversalLayerDescriptor(
        module_name="layers.0.q_proj.weight",
        modality_id=0,
        arch_family_id=0,
        depth_frac=0.0,
        matrix_role_id=0,
        d_out=4,
        d_in=4,
        total_unique_params=1024,
    )
    frame = ht.BaseOriginTangentFrame(
        module_name="layers.0.q_proj.weight",
        u0=torch.eye(4),
        v0=torch.eye(4),
        base_singular_values=torch.ones(4),
        orig_weight_shape=(4, 4),
    )
    payload = {
        "descriptors": [desc],
        "frames": {"layers.0.q_proj.weight": frame},
        "metrics": {
            "float_scalar": np.float64(expected_float),
            "int_scalar": np.int64(expected_int),
            "array_vals": np.array([1.0, 2.0], dtype=np.float32),
            "label": "stage1b_ok",
            "tensor": torch.arange(4, dtype=torch.float32),
            "path_str": tmp_path / "demo",
        },
    }
    shard_pt = tmp_path / "shard_sample.pt"
    driver._save_stage1b_artifact(payload, shard_pt)
    reloaded = driver._load_stage1b_artifact(shard_pt)
    assert reloaded["metrics"]["float_scalar"] == expected_float
    assert isinstance(reloaded["metrics"]["float_scalar"], float)
    assert reloaded["metrics"]["int_scalar"] == expected_int
    assert isinstance(reloaded["metrics"]["int_scalar"], int)
    assert torch.equal(reloaded["metrics"]["array_vals"], torch.tensor([1.0, 2.0]))
    assert torch.equal(
        reloaded["metrics"]["tensor"], torch.arange(4, dtype=torch.float32)
    )
    assert reloaded["descriptors"][0].module_name == "layers.0.q_proj.weight"
    assert torch.equal(reloaded["frames"]["layers.0.q_proj.weight"].u0, torch.eye(4))

    # Split cache save -> weights_only=True reload with numpy scalars & vision arrays
    split_pt = tmp_path / "fit_splits.pt"
    split_meta = tmp_path / "fit_splits.meta.json"
    split_payload = {
        "d_kl_vision_u8_for_post_freeze_audit": {
            "v1_fine": [np.zeros((3, 4, 4), dtype=np.uint8)]
        },
        "stats": {"count": np.int64(expected_count), "mean": np.float32(0.5)},
    }
    ht.save_hash_verified_split_cache(
        split_payload,
        split_pt,
        split_meta,
        split_role="fit_only",
        dataset_revisions={"demo/ds": "a" * 40},
        ordered_item_ids=["item_0"],
    )
    loaded_split, _ = ht.load_hash_verified_split_cache(
        split_pt,
        split_meta,
        expected_split_role="fit_only",
        expected_dataset_revisions={"demo/ds": "a" * 40},
    )
    assert loaded_split["stats"]["count"] == expected_count
    assert isinstance(loaded_split["stats"]["count"], int)
    vis_u8 = loaded_split["d_kl_vision_u8_for_post_freeze_audit"]["v1_fine"][0]
    assert isinstance(vis_u8, torch.Tensor)


def test_stage1b_local_output_dir_preflight_and_safe_post_run(tmp_path):
    m6_dir = tmp_path / "m6"
    m6_dir.mkdir()
    # Clean fresh run passes preflight
    checked = driver._preflight_check_stage1b_local_output_dir(
        m6_dir, "run_alpha", resume=False
    )
    assert checked == m6_dir / "stage1b_runs" / "run_alpha"
    # Pre-existing non-empty run dir blocks fresh dispatch BEFORE reservation/GPU
    checked.mkdir(parents=True)
    (checked / "existing.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already exists and is non-empty"):
        driver._preflight_check_stage1b_local_output_dir(
            m6_dir, "run_alpha", resume=False
        )
    # Resume allows existing run directory
    resumed = driver._preflight_check_stage1b_local_output_dir(
        m6_dir, "run_alpha", resume=True
    )
    assert resumed == checked
    # Post-run safe persistence NEVER crashes or overwrites existing files
    safe_dir = driver._resolve_safe_post_run_output_dir(
        m6_dir, "stage1b_runs/run_alpha"
    )
    assert safe_dir != checked
    assert safe_dir.is_dir()
    assert (checked / "existing.json").read_text(encoding="utf-8") == "{}"


def test_stage1_census_rejects_local_path_by_default(tmp_path):
    with pytest.raises(RuntimeError, match="outside frozen Stage-1 census"):
        rem._stage1_census_row(str(tmp_path), "a" * 40)
    with pytest.raises(RuntimeError, match="outside frozen Stage-1 census"):
        rem.load_strict_stage1_checkpoint(str(tmp_path), "a" * 40, "vision", None)
    with pytest.raises(RuntimeError, match="outside frozen Stage-1 census"):
        driver._load_hf_stage1_subject_and_tokenizer(
            str(tmp_path), "a" * 40, "vision", None, device="cpu"
        )
    assert rem._stage1_census_row(
        str(tmp_path), "a" * 40, allow_local_test_checkpoint=True
    ) == {}


def test_v1_9_manifest_checkpoint_root_and_stage2_precision():
    doc = driver.build_flagship1_phase1a_v1_9_manifest()
    serialized = driver._canonical_bytes(doc).decode("utf-8")
    assert "/vol/flagship1/" not in serialized
    ckpt_root = "/vol/stage1b_runs/<run_id>/checkpoints/"
    assert doc["v1_9_dispatch"]["checkpoint_root"] == ckpt_root
    assert doc["human_publication_gate"]["stage1b_checkpoint_staging_root"] == ckpt_root
    assert (
        hashlib.sha256(driver._canonical_bytes(doc)).hexdigest()
        == driver.PINNED_DISPATCH_MANIFEST_V1_9_SHA256
    )
    atlas_doc = ht.export_muat_behavioral_atlas_json(
        [
            {
                "family": "qwen2",
                "modality": "causal_llm",
                "node_id": "s1:a",
                "precision": "BF16",
                "repo_id": "Qwen/Qwen2.5-0.5B",
                "sha": "1" * 40,
                "unique_params": 494_032_768,
                "z": [0.1 * (i + 1) for i in range(10)],
            },
            {
                "family": "llama",
                "modality": "causal_llm",
                "node_id": "s1:b",
                "precision": "BF16",
                "repo_id": "HuggingFaceTB/SmolLM2-135M",
                "sha": "2" * 40,
                "unique_params": 134_515_008,
                "z": [(-0.2 if i % 2 else 0.3) * (i + 1) for i in range(10)],
            },
            {
                "family": "qwen3",
                "modality": "causal_llm",
                "node_id": "stage2:Qwen/Qwen3-8B",
                "repo_id": "Qwen/Qwen3-8B",
                "sha": "9" * 40,
                "stage2_evidence_gated_only": True,
                "stage_tier": "stage2_evidence_gated_metadata_only",
                "unique_params": 8_190_735_360,
                "z": None,
            },
        ],
        capability_geometry={},
        continuous_spectrum_and_qr_diagnostics={},
        held_out_family_validation={},
    )
    s2_nodes = [n for n in atlas_doc["nodes"] if n["stage2_evidence_gated_only"]]
    assert len(s2_nodes) == 1
    assert s2_nodes[0]["precision"] == "METADATA_ONLY_UNLOADED"


def test_convnextv2_grn_shapes_and_deit_teacher_production(tmp_path):
    # 1. ConvNextV2 native 4-D (1, 1, 1, C) and legacy 2-D (1, C) .gamma/.beta GRN
    cn_dir = tmp_path / "convnextv2"
    cn_dir.mkdir()
    cn_cfg = ConvNextV2Config(
        num_channels=3,
        patch_size=4,
        num_stages=2,
        hidden_sizes=[8, 16],
        depths=[1, 1],
        num_labels=4,
    )
    cn_cfg.save_pretrained(cn_dir)
    cn_raw = {
        k: v.detach().clone()
        for k, v in ConvNextV2ForImageClassification(cn_cfg).state_dict().items()
    }
    cn_path = cn_dir / "model.safetensors"
    save_file(cn_raw, str(cn_path))
    cn_mod = _zero_drift(cn_dir, "vision")
    cn_aud = rem.audit_subject_execution_dtype_and_readout(cn_mod, "vision", "base")
    assert cn_aud["precision_scheme"] == "FP32"
    assert cn_aud["native_readout_kind"] == "image_classification_logits"

    legacy_cn_raw = {}
    for key, val in cn_raw.items():
        if ".grn.weight" in key:
            legacy_cn_raw[key.replace(".grn.weight", ".grn.gamma")] = val.reshape(
                1, val.shape[-1]
            ).contiguous()
        elif ".grn.bias" in key:
            legacy_cn_raw[key.replace(".grn.bias", ".grn.beta")] = val.reshape(
                1, val.shape[-1]
            ).contiguous()
        else:
            legacy_cn_raw[key] = val
    save_file(legacy_cn_raw, str(cn_path))
    _zero_drift(cn_dir, "vision")

    bad_grn_key = next(k for k in cn_raw if ".grn.weight" in k)
    bad_cn_raw = dict(cn_raw)
    bad_cn_raw[bad_grn_key] = torch.ones(1, 1, 1, 3)
    save_file(bad_cn_raw, str(cn_path))
    with pytest.raises(RuntimeError):
        _load(cn_dir, "vision")

    # 2. DeiTForImageClassificationWithTeacher (.bin with cls_ & distillation_ heads)
    deit_dir = tmp_path / "deit_teacher"
    deit_dir.mkdir()
    deit_cfg = DeiTConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        image_size=32,
        patch_size=16,
        num_labels=4,
        architectures=["DeiTForImageClassificationWithTeacher"],
    )
    deit_cfg.save_pretrained(deit_dir)
    deit_raw = {
        k: v.detach().clone()
        for k, v in DeiTForImageClassificationWithTeacher(deit_cfg)
        .state_dict()
        .items()
    }
    deit_bin = deit_dir / "pytorch_model.bin"
    torch.save(deit_raw, deit_bin)
    deit_mod = _zero_drift(deit_dir, "vision")
    assert isinstance(deit_mod, DeiTForImageClassificationWithTeacher)
    del deit_raw["cls_classifier.weight"]
    torch.save(deit_raw, deit_bin)
    with pytest.raises(RuntimeError):
        _load(deit_dir, "vision")
