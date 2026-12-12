"""Production remediation witnesses for Flagship 1 v1.10."""
from __future__ import annotations

import concurrent.futures
import hashlib
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn
from transformers import BertConfig, BertModel

from milestones.scripts import modal_flagship1_hyper_decoder as driver
from model_zoo.muat_lib import hyper_tangent_flagship1 as ht

EXPECTED_FIT_WORKERS = 4
EXPECTED_EVAL_WORKERS = 3
EXPECTED_JUDGE_WORKERS = 2
EXPECTED_STARTUP_SEC = 120
EXPECTED_PREFLIGHT_STARTUP_SEC = 30
EXPECTED_WAVE12_UB_USD = 4.9020672
EXPECTED_WAVE3_UB_USD = 2.4905664
EXPECTED_L4_UB_USD = 7.3926336
EXPECTED_JUDGE_UB_USD = 0.16
EXPECTED_EXACT_UB_USD = 7.5526336
EXPECTED_RESERVATION_USD = 7.60
EXPECTED_LIVE_STUDY_CAP_USD = 28.50
EXPECTED_LIVE_GLOBAL_CAP_USD = 61.50
EXPECTED_GPU_CPU_TUPLE = (4.0, 4.0)
EXPECTED_GPU_MEM_TUPLE = (32768, 32768)
EXPECTED_JUDGE_CPU_TUPLE = (2.0, 2.0)
EXPECTED_JUDGE_MEM_TUPLE = (4096, 4096)
EXPECTED_V1_9_MANIFEST_SHA256 = (
    "18ff53bce28c9839f899dc8b9ea28b8ea5bff38834a17e6999eda1400f58f72b"
)
EXPECTED_VIT_LAYERS = 12
EXPECTED_VIT_PAIRS = 72
EXPECTED_BERT_LAYERS = 2
EXPECTED_BERT_APPLIED_PAIRS = 12
EXPECTED_BERT_DECLARED_PAIRS = 13
HEX_DIGEST_LEN = 64
SYNTH_DIM = 8
SYNTH_RANK = 2
SYNTH_VIS_COUNT = 220
ZERO_FLOAT = 0.0

_FIT_CPU_BLOCK = (
    "cpu=(\n"
    "        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,\n"
    "        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,\n"
    "    ),"
)
_EVAL_MEM_BLOCK = (
    "memory=(\n"
    "        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,\n"
    "        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,\n"
    "    ),"
)
_JUDGE_CPU_BLOCK = (
    "cpu=(FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES, FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES),"
)
_JUDGE_MEM_BLOCK = (
    "memory=(\n"
    "        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,\n"
    "        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,\n"
    "    ),"
)


class _ReachedFirstModelLoadError(RuntimeError):
    """Sentinel raised once Wave-2 Shard 3 passes validation and reaches model load."""


def _install_synthetic_fit_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_stream(
        ds_id: str, *args: object, **kwargs: object
    ) -> list[dict[str, str]]:
        assert kwargs.get("dataset_role") == "fit_only"
        limit = int(args[2])
        min_req = int(kwargs.get("min_required_rows", 1))
        count = max(limit, min_req)
        return [{"prompt": f"{ds_id} synthetic prompt {idx}"} for idx in range(count)]

    def _fake_vis(
        ds_id: str, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray]]:
        assert kwargs.get("dataset_role") == "fit_only"
        limit = int(args[1])
        seed = int(hashlib.sha256(ds_id.encode("utf-8")).hexdigest()[:8], 16)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n_rows = max(limit, SYNTH_VIS_COUNT)
        xs = torch.rand((n_rows, 3, 4, 4), generator=gen, dtype=torch.float32)
        ys = torch.arange(n_rows, dtype=torch.long) % 5
        raw_u8 = [
            np.full((4, 4, 3), (seed + i) % 251, dtype=np.uint8) for i in range(n_rows)
        ]
        return xs, ys, raw_u8

    monkeypatch.setattr(driver, "_stream_hf_dataset_rows", _fake_stream)
    monkeypatch.setattr(driver, "_load_vis_tensor_batch_pinned", _fake_vis)


def _write_canonical_fit_bank(stage_dir: Path, tag: str) -> tuple[dict, str]:
    fit_dir = stage_dir / "fit_only"
    fit_revs = driver._fit_dataset_revisions()
    payload = {
        "d_kl_train_texts": {"coding": [f"code_{tag}"]},
        "d_kl_val_texts": {"coding": [f"val_{tag}"]},
        "d_kl_vision": {},
        "d_kl_vision_u8_for_post_freeze_audit": {},
        "fit_firewall_pre_audit": {"d_eval_items_accessed_in_train_or_val": 0},
    }
    meta = ht.save_hash_verified_split_cache(
        payload,
        fit_dir / "fit_splits.pt",
        fit_dir / "fit_splits_meta.json",
        split_role="fit_only",
        dataset_revisions=fit_revs,
        ordered_item_ids=[f"fit:{tag}:0"],
    )
    sha = str(meta["content_sha256"])
    return {**payload, "fit_bank_sha256": sha}, sha


def _write_wave1_bundle_pair(
    stage_dir: Path,
    roster: dict[str, dict],
    shard_spec: dict[str, object],
    *,
    sh1_fit_sha: str | None,
    sh2_fit_sha: str | None,
) -> None:
    train = driver.STAGE1B_TRAINING_AND_REGIME_B_REPOS
    sh1_doc: dict[str, object] = {
        "bert_bundle": {
            "origin_repo": train["bert_regime_a"]["origin"],
            "specialist_repos": dict(train["bert_regime_a"]["specialists"]),
        },
        "q05_bundle": {"origin_repo": train["llm_sub1b_regime_a"]["origin"]},
        "q3_06_regime_b_bundle": {
            "export_slug": train["llm_regime_b_targets"]["qwen3_0p6b"]["export_slug"],
            "repo_id": train["llm_regime_b_targets"]["qwen3_0p6b"]["repo_id"],
        },
        "vision_bundle": {
            "origin_repo": train["vision_regime_a"]["origin"],
            "specialist_repos": dict(train["vision_regime_a"]["specialists"]),
        },
    }
    if sh1_fit_sha is not None:
        b1 = driver._fit_shard1_binding(shard_spec, roster, fit_bank_sha256=sh1_fit_sha)
        sh1_doc["fit_binding"] = b1
    sh1_pt = stage_dir / "shard1_sub1b_vis.pt"
    driver._save_stage1b_artifact(sh1_doc, sh1_pt)
    if sh1_fit_sha is not None:
        sh1_proof = {
            **sh1_doc["fit_binding"],
            "sha256": driver._fit_shard1_digest(sh1_pt),
        }
        sh1_pt.with_suffix(".json").write_bytes(driver._canonical_bytes(sh1_proof))

    sh2_doc: dict[str, object] = {
        "q15_bundle": {
            "origin_repo": train["llm_1p5b_regime_a"]["origin"],
            "specialist_repos": dict(train["llm_1p5b_regime_a"]["specialists"]),
        },
        "regime_b_1b_17b_frames": {
            train["llm_regime_b_targets"]["qwen3_1p7b"]["repo_id"]: {},
            train["llm_regime_b_targets"]["llama_1b"]["repo_id"]: {},
        },
    }
    if sh2_fit_sha is not None:
        b2 = driver._fit_shard2_binding(shard_spec, roster, fit_bank_sha256=sh2_fit_sha)
        sh2_doc["fit_binding"] = b2
    sh2_pt = stage_dir / "shard2_1b_1_7b.pt"
    driver._save_stage1b_artifact(sh2_doc, sh2_pt)
    if sh2_fit_sha is not None:
        sh2_proof = {
            **sh2_doc["fit_binding"],
            "sha256": driver._fit_shard1_digest(sh2_pt),
        }
        sh2_pt.with_suffix(".json").write_bytes(driver._canonical_bytes(sh2_proof))


def test_concurrent_shard1_shard2_single_writer_and_symmetric_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shard 2 writes 0 files under fit_only; concurrent Shard 1+2 match SHA-256."""
    _install_synthetic_fit_sources(monkeypatch)
    isolated_stage = tmp_path / "shard2_isolated_stage"
    isolated_scratch = tmp_path / "shard2_isolated_scratch"
    isolated_stage.mkdir()
    isolated_scratch.mkdir()

    sh2_only = driver._prepare_stage1b_fit_only_splits(
        None, isolated_stage, scratch_cache_dir=isolated_scratch
    )
    assert not (isolated_stage / "fit_only").exists()
    assert (isolated_scratch / "fit_splits.pt").exists()
    assert (isolated_scratch / "fit_splits_meta.json").exists()

    shared_stage = tmp_path / "wave1_shared_stage"
    shared_scratch = tmp_path / "wave1_shard2_scratch"
    shared_stage.mkdir()
    shared_scratch.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(driver._prepare_stage1b_fit_only_splits, None, shared_stage)
        fut2 = pool.submit(
            driver._prepare_stage1b_fit_only_splits,
            None,
            shared_stage,
            scratch_cache_dir=shared_scratch,
        )
        res1 = fut1.result()
        res2 = fut2.result()

    sha1 = str(res1["fit_bank_sha256"])
    sha2 = str(res2["fit_bank_sha256"])
    assert len(sha1) == HEX_DIGEST_LEN
    assert sha1 == sha2 == str(sh2_only["fit_bank_sha256"])
    assert (shared_stage / "fit_only" / "fit_splits.pt").exists()
    assert (shared_stage / "fit_only" / "fit_splits_meta.json").exists()

    manifest = driver.build_flagship1_phase1a_v1_10_manifest()
    roster = {r["repo_id"]: r for r in manifest["stage1_active_models"]}
    spec = {"expected_manifest_sha256": driver.PINNED_DISPATCH_MANIFEST_V1_10_SHA256}
    b1 = driver._fit_shard1_binding(spec, roster, fit_bank_sha256=sha1)
    b2 = driver._fit_shard2_binding(spec, roster, fit_bank_sha256=sha2)
    assert b1["schema"] == "v1_10_fit_only_shard1"
    assert b2["schema"] == "v1_10_fit_only_shard2"
    assert b1["fit_bank_sha256"] == b2["fit_bank_sha256"] == sha1
    assert b1["fit_dataset_revisions"] == b2["fit_dataset_revisions"]
    assert b1["d_eval_items_accessed"] == 0
    assert b2["d_eval_items_accessed"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "a_missing",
        "b_vs_a",
        "stale_a_a",
        "missing_fit_bank",
        "tampered_proof",
        "valid_b_b",
    ],
)
def test_wave2_shard3_pre_load_fail_closed_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Wave-2 Shard 3 rejects invalid Wave-1 fit bindings before any model load."""
    manifest = driver.build_flagship1_phase1a_v1_10_manifest()
    roster = {r["repo_id"]: r for r in manifest["stage1_active_models"]}
    stage_dir = tmp_path / "run_stage"
    stage_dir.mkdir()
    shard_spec = {
        "astra_stage1b_approved": True,
        "expected_manifest_sha256": driver.PINNED_DISPATCH_MANIFEST_V1_10_SHA256,
        "run_id": "v1_10_test",
        "run_path": "stage1b_runs/v1_10_test",
        "shard_id": 3,
        "shard_role": "train_unified_hyper_tangent_and_seal_pre_eval_freeze",
    }

    _, sha_a = _write_canonical_fit_bank(tmp_path / "bank_a_stage", "bank_A")
    _, sha_b = _write_canonical_fit_bank(stage_dir, "bank_B")
    assert sha_a != sha_b

    binding_pairs: dict[str, tuple[str | None, str | None]] = {
        "a_missing": (sha_a, None),
        "b_vs_a": (sha_b, sha_a),
        "stale_a_a": (sha_a, sha_a),
        "missing_fit_bank": (sha_b, sha_b),
        "tampered_proof": (sha_b, sha_b),
        "valid_b_b": (sha_b, sha_b),
    }
    sh1_sha, sh2_sha = binding_pairs[case]
    _write_wave1_bundle_pair(
        stage_dir, roster, shard_spec, sh1_fit_sha=sh1_sha, sh2_fit_sha=sh2_sha
    )
    if case == "missing_fit_bank":
        (stage_dir / "fit_only" / "fit_splits.pt").unlink()
    if case == "tampered_proof":
        p2 = stage_dir / "shard2_1b_1_7b.json"
        tampered = {**driver._pinned_json(p2)[0], "sha256": "0" * HEX_DIGEST_LEN}
        p2.write_bytes(driver._canonical_bytes(tampered))

    load_sentinel = MagicMock(side_effect=_ReachedFirstModelLoadError("reached load"))
    monkeypatch.setattr(driver, "verify_pinned_runtime_environment", dict)
    monkeypatch.setattr(driver, "_worker_run_dir", lambda _spec: stage_dir)
    monkeypatch.setattr(driver, "_load_hf_stage1_subject_and_tokenizer", load_sentinel)

    if case == "valid_b_b":
        with pytest.raises(_ReachedFirstModelLoadError, match="reached load"):
            driver.run_stage1b_fit_gpu_worker.local(shard_spec)
        assert load_sentinel.call_count == 1
    else:
        with pytest.raises(RuntimeError):
            driver.run_stage1b_fit_gpu_worker.local(shard_spec)
        load_sentinel.assert_not_called()


def _mutate_decorator_block(src: str, fn_name: str, old: str, new: str) -> str:
    marker = f"def {fn_name}("
    fn_idx = src.index(marker)
    dec_idx = src.rindex("@app.function(", 0, fn_idx)
    block = src[dec_idx:fn_idx]
    assert old in block
    return src[:dec_idx] + block.replace(old, new, 1) + src[fn_idx:]


@pytest.mark.parametrize(
    ("fn_name", "old_frag", "new_frag"),
    [
        ("run_stage1b_fit_gpu_worker", _FIT_CPU_BLOCK, "cpu=4.0,"),
        ("run_stage1b_eval_gpu_worker", _EVAL_MEM_BLOCK, "memory=32768,"),
        ("run_stage1b_fit_gpu_worker", _FIT_CPU_BLOCK, "cpu=(4.0, 5.0),"),
        ("run_stage1b_fit_gpu_worker", _FIT_CPU_BLOCK, "cpu=(5.0, 5.0),"),
        ("run_stage1b_eval_gpu_worker", _EVAL_MEM_BLOCK, "memory=(32768, 65536),"),
        (
            "run_stage1b_fit_gpu_worker",
            "startup_timeout=FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,",
            "",
        ),
        (
            "run_flagship1_isolated_cpu_code_judge_remote",
            _JUDGE_CPU_BLOCK,
            "cpu=2.0,",
        ),
        (
            "run_flagship1_isolated_cpu_code_judge_remote",
            _JUDGE_MEM_BLOCK,
            "memory=4096,",
        ),
    ],
)
def test_ast_hard_limit_and_startup_timeout_rejects_mutations(
    tmp_path: Path, fn_name: str, old_frag: str, new_frag: str
) -> None:
    """AST gate enforces exact hard-limit tuples and startup_timeout on all tiers."""
    src = Path(driver.__file__).read_text(encoding="utf-8")
    mutated = _mutate_decorator_block(src, fn_name, old_frag, new_frag)
    mut_path = tmp_path / "mutated_driver.py"
    mut_path.write_text(mutated, encoding="utf-8")
    with pytest.raises(RuntimeError):
        driver.verify_flagship1_driver_ast_and_phase1b_gate(mut_path)


def test_reservation_math_caps_ast_positive_and_v1_9_parity() -> None:
    """Verify exact $7.5526336 <= $7.60 reservation, $28.50/$61.50 caps, v1.9 parity."""
    ast_meta = driver.verify_flagship1_driver_ast_and_phase1b_gate()
    assert ast_meta["stage1b_gpu_cpu_hard_limits"] == {
        "run_stage1b_eval_gpu_worker": EXPECTED_GPU_CPU_TUPLE,
        "run_stage1b_fit_gpu_worker": EXPECTED_GPU_CPU_TUPLE,
    }
    assert ast_meta["stage1b_gpu_memory_mb_hard_limits"] == {
        "run_stage1b_eval_gpu_worker": EXPECTED_GPU_MEM_TUPLE,
        "run_stage1b_fit_gpu_worker": EXPECTED_GPU_MEM_TUPLE,
    }
    assert ast_meta["isolated_cpu_judge_cpu_hard_limits"] == EXPECTED_JUDGE_CPU_TUPLE
    assert (
        ast_meta["isolated_cpu_judge_memory_mb_hard_limits"] == EXPECTED_JUDGE_MEM_TUPLE
    )
    assert ast_meta["startup_timeouts"] == {
        "run_flagship1_isolated_cpu_code_judge_remote": EXPECTED_STARTUP_SEC,
        "run_flagship1_isolated_cpu_code_judge_stream_remote": EXPECTED_STARTUP_SEC,
        "run_phase1a_v1_8_cpu_preflight": EXPECTED_PREFLIGHT_STARTUP_SEC,
        "run_stage1b_eval_gpu_worker": EXPECTED_STARTUP_SEC,
        "run_stage1b_fit_gpu_worker": EXPECTED_STARTUP_SEC,
    }

    res = driver.compute_stage1b_required_reservation_usd()
    assert res["wave12_fit_l4_workers_count"] == EXPECTED_FIT_WORKERS
    assert res["wave3_eval_l4_workers_count"] == EXPECTED_EVAL_WORKERS
    assert res["isolated_cpu_judge_workers_count"] == EXPECTED_JUDGE_WORKERS
    assert res["stage1b_startup_timeout_sec"] == EXPECTED_STARTUP_SEC
    assert res["wave12_fit_l4_workers_reservation_usd"] == EXPECTED_WAVE12_UB_USD
    assert res["wave3_eval_l4_workers_reservation_usd"] == EXPECTED_WAVE3_UB_USD
    assert res["l4_gpu_workers_reservation_usd"] == EXPECTED_L4_UB_USD
    assert res["isolated_cpu_judge_reservation_usd"] == EXPECTED_JUDGE_UB_USD
    assert res["exact_published_resource_upper_bound_usd"] == EXPECTED_EXACT_UB_USD
    assert res["required_authoritative_reservation_usd"] == EXPECTED_RESERVATION_USD
    assert EXPECTED_EXACT_UB_USD <= EXPECTED_RESERVATION_USD
    assert (
        driver.FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD
        == EXPECTED_LIVE_STUDY_CAP_USD
    )
    assert (
        driver.FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD
        == EXPECTED_LIVE_GLOBAL_CAP_USD
    )

    v1_9_doc = driver.build_flagship1_phase1a_v1_9_manifest()
    v1_9_sha = hashlib.sha256(driver._canonical_bytes(v1_9_doc)).hexdigest()
    assert v1_9_sha == EXPECTED_V1_9_MANIFEST_SHA256

    v1_10_doc = driver.build_flagship1_phase1a_v1_10_manifest()
    v1_10_raw = driver._canonical_bytes(v1_10_doc)
    v1_10_sha = hashlib.sha256(v1_10_raw).hexdigest()
    assert v1_10_sha == driver.PINNED_DISPATCH_MANIFEST_V1_10_SHA256
    assert "/vol/flagship1/" not in v1_10_raw.decode("utf-8")


def test_post_stamp_receipt_pin_rehearsal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty receipt pin fails closed via monkeypatch; stamped 64-hex pin passes."""
    relative = Path("milestones/06_empirical_and_open_llms")
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    for suffix in ("census", "manifest_v1_8", "manifest_v1_9"):
        src_f = driver.REPO_ROOT / relative / f"flagship1_phase1a_{suffix}.json"
        shutil.copy(src_f, directory)
    doc = driver.build_flagship1_phase1a_v1_10_manifest(directory)
    man_raw = driver._canonical_bytes(doc)
    man_sha = hashlib.sha256(man_raw).hexdigest()
    receipt = {
        "all_passed": True,
        "hub_22_node_256_probe_verified": True,
        "manifest_sha256": man_sha,
        "v1_10_production_witnesses_passed": True,
    }
    rec_raw = driver._canonical_bytes(receipt)
    rec_sha = hashlib.sha256(rec_raw).hexdigest()
    (directory / "flagship1_phase1a_manifest_v1_10.json").write_bytes(man_raw)
    (directory / "flagship1_phase1a_falsifier_receipt_v1_10.json").write_bytes(rec_raw)

    committed_rec = (
        driver.REPO_ROOT / relative / "flagship1_phase1a_falsifier_receipt_v1_10.json"
    )
    if committed_rec.exists():
        expected_pin = hashlib.sha256(committed_rec.read_bytes()).hexdigest()
        assert driver.PINNED_DISPATCH_RECEIPT_V1_10_SHA256 in ("", expected_pin)
    else:
        assert driver.PINNED_DISPATCH_RECEIPT_V1_10_SHA256 == ""

    monkeypatch.setattr(driver, "PINNED_DISPATCH_RECEIPT_V1_10_SHA256", "")
    with pytest.raises(RuntimeError, match="must be stamped with non-empty 64-hex"):
        driver.validate_stage1b_pre_reservation_dispatch_gate(directory)

    monkeypatch.setattr(driver, "PINNED_DISPATCH_RECEIPT_V1_10_SHA256", rec_sha)
    _, got_man, got_rec = driver.validate_stage1b_pre_reservation_dispatch_gate(
        directory
    )
    assert got_man == man_sha
    assert got_rec == rec_sha


class _SyntheticV5ViTAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)


class _SyntheticV5ViTMLP(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)


class _SyntheticV5ViTLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attention = _SyntheticV5ViTAttention(dim)
        self.mlp = _SyntheticV5ViTMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.attention
        hidden = attn.o_proj(attn.q_proj(x) + attn.k_proj(x) + attn.v_proj(x))
        return x + self.mlp.fc2(self.mlp.fc1(hidden))


class _SyntheticV5ViTModel(nn.Module):
    def __init__(self, n_layers: int, dim: int) -> None:
        super().__init__()
        self.vit = nn.Module()
        self.vit.layers = nn.ModuleList(
            [_SyntheticV5ViTLayer(dim) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x
        for layer in self.vit.layers:
            hidden = layer(hidden)
        return hidden


def _build_legacy_vit_72_lora_tensors() -> dict[str, torch.Tensor]:
    legacy_suffixes = (
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    )
    tensors: dict[str, torch.Tensor] = {}
    for layer_idx in range(EXPECTED_VIT_LAYERS):
        for suf in legacy_suffixes:
            prefix = f"base_model.model.vit.encoder.layer.{layer_idx}.{suf}"
            tensors[f"{prefix}.lora_A.weight"] = torch.full(
                (SYNTH_RANK, SYNTH_DIM), 0.1
            )
            tensors[f"{prefix}.lora_B.weight"] = torch.full(
                (SYNTH_DIM, SYNTH_RANK), 0.2
            )
    return tensors


def test_legacy_vit_72_lora_full_match_and_collision_guard() -> None:
    """Legacy HF ViT 72/72 LoRA pairs match v5 ViT cleanly and restore byte-exact."""
    torch.manual_seed(20261101)
    model = _SyntheticV5ViTModel(EXPECTED_VIT_LAYERS, SYNTH_DIM)
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    probe_x = torch.randn(2, SYNTH_DIM)

    def _eval_fn(mod: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return mod(probe_x).reshape(-1)

    base_out = _eval_fn(model)
    audit, restore_fn = ht.apply_and_audit_peft_lora_on_subject(
        model,
        _build_legacy_vit_72_lora_tensors(),
        {"lora_alpha": 4, "r": SYNTH_RANK},
        behavioral_eval_fn=_eval_fn,
        base_behavioral_vec=base_out,
    )
    try:
        assert audit["disposition"] == "MEASURED_END_TO_END"
        assert audit["is_full_adapter_match"] is True
        assert audit["applied_pair_count"] == EXPECTED_VIT_PAIRS
        assert audit["declared_lora_pair_count"] == EXPECTED_VIT_PAIRS
        assert audit["included_in_stored_weight_edit_count"] is True
        assert audit["included_in_panel_active_effect_coverage"] is True
        assert audit["unmatched_lora_pair_stems"] == []
        assert audit["full_panel_max_abs_response_shift"] > ZERO_FLOAT
        assert not torch.equal(_eval_fn(model), base_out)
    finally:
        restore_fn()
    for key, orig_val in orig_sd.items():
        assert torch.equal(model.state_dict()[key], orig_val)

    leg_q = "base_model.model.vit.encoder.layer.0.attention.attention.query"
    v5_q = "base_model.model.vit.layers.0.attention.q_proj"
    colliding = {
        f"{leg_q}.lora_A.weight": torch.ones(SYNTH_RANK, SYNTH_DIM),
        f"{leg_q}.lora_B.weight": torch.ones(SYNTH_DIM, SYNTH_RANK),
        f"{v5_q}.lora_A.weight": torch.ones(SYNTH_RANK, SYNTH_DIM),
        f"{v5_q}.lora_B.weight": torch.ones(SYNTH_DIM, SYNTH_RANK),
    }
    with pytest.raises(RuntimeError, match="AMBIGUOUS_LORA_TARGET_COLLISION"):
        ht.apply_and_audit_peft_lora_on_subject(
            model, colliding, {"lora_alpha": 4, "r": SYNTH_RANK}
        )
    for key, orig_val in orig_sd.items():
        assert torch.equal(model.state_dict()[key], orig_val)


def _build_bert_tiny_partial_adapter(
    model: nn.Module, hidden_size: int
) -> dict[str, torch.Tensor]:
    mod_map = dict(model.named_modules())
    tensors: dict[str, torch.Tensor] = {}
    bert_suffixes = (
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    )
    for layer_idx in range(EXPECTED_BERT_LAYERS):
        for suf in bert_suffixes:
            bare_path = f"encoder.layer.{layer_idx}.{suf}"
            w_shape = mod_map[bare_path].weight.shape
            key_pref = f"base_model.model.bert.{bare_path}"
            tensors[f"{key_pref}.lora_A.weight"] = torch.full(
                (SYNTH_RANK, w_shape[1]), 0.1
            )
            tensors[f"{key_pref}.lora_B.weight"] = torch.full(
                (w_shape[0], SYNTH_RANK), 0.15
            )
    tensors["base_model.model.bert.pooler.dense.lora_A.weight"] = torch.ones(
        SYNTH_RANK, hidden_size
    )
    tensors["base_model.model.bert.pooler.dense.lora_B.weight"] = torch.ones(
        hidden_size, SYNTH_RANK
    )
    tensors["base_model.model.classifier.modules_to_save.default.weight"] = torch.ones(
        2, hidden_size
    )
    tensors["base_model.model.classifier.modules_to_save.default.bias"] = torch.zeros(2)
    return tensors


def test_bert_tiny_12_of_13_partial_trunk_explicit_exclusion_and_reconcile() -> None:
    """12/13 bert.-prefixed adapter with absent pooler + classifier head is excluded."""
    torch.manual_seed(20261102)
    cfg = BertConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=EXPECTED_BERT_LAYERS,
        vocab_size=64,
    )
    model = BertModel(cfg, add_pooling_layer=False).eval()
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    def _eval_fn(mod: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return mod(input_ids=input_ids).last_hidden_state.reshape(-1)

    base_out = _eval_fn(model)
    adapter_tensors = _build_bert_tiny_partial_adapter(model, cfg.hidden_size)
    audit, restore_fn = ht.apply_and_audit_peft_lora_on_subject(
        model,
        adapter_tensors,
        {"lora_alpha": 4, "modules_to_save": ["classifier"], "r": SYNTH_RANK},
        behavioral_eval_fn=_eval_fn,
        base_behavioral_vec=base_out,
        raise_on_rejected_zero_pairs=False,
    )
    try:
        assert audit["disposition"] == "EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD"
        assert audit["included_in_effect_coverage"] is False
        assert audit["included_in_panel_active_effect_coverage"] is False
        assert audit["included_in_stored_weight_edit_count"] is False
        assert audit["is_full_adapter_match"] is False
        assert audit["applied_pair_count"] == EXPECTED_BERT_APPLIED_PAIRS
        assert audit["declared_lora_pair_count"] == EXPECTED_BERT_DECLARED_PAIRS
        assert audit["unmatched_lora_pair_stems"] == ["bert.pooler.dense"]
        assert audit["unhonored_modules_to_save"] == ["classifier"]
        assert any("classifier" in k for k in audit["non_lora_extra_adapter_keys"])
        assert audit["realized_post_cast_weight_delta_fro_norm"] > ZERO_FLOAT
        assert not torch.equal(_eval_fn(model), base_out)
    finally:
        restore_fn()
    for key, orig_val in orig_sd.items():
        assert torch.equal(model.state_dict()[key], orig_val)

    stub_manifest = {
        "stage1_active_models": [{"repo_id": "prajjwal1/bert-tiny"}],
        "stage1_precision_trajectory_nodes": [],
        "stage1_verified_peft_lora_nodes": [
            {
                "adapter_repo_id": "apps1/medical_bert_tiny_asymmetric_old_dataset_v1",
                "base_repo_id": "prajjwal1/bert-tiny",
            }
        ],
    }
    lora_nid = "lora:apps1/medical_bert_tiny_asymmetric_old_dataset_v1"
    partial_disp = "EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD"
    with pytest.raises(RuntimeError, match=partial_disp):
        ht.reconcile_scheduled_vs_sensed_atlas_nodes(
            stub_manifest,
            [
                {"node_id": "prajjwal1/bert-tiny", "z": [0.1] * 10},
                {"lora_binding_audit": audit, "node_id": lora_nid, "z": [0.2] * 10},
            ],
            min_coverage_fraction=0.5,
        )
    rec = ht.reconcile_scheduled_vs_sensed_atlas_nodes(
        stub_manifest,
        [{"node_id": "prajjwal1/bert-tiny", "z": [0.1] * 10}],
        [
            {
                "disposition": "EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD",
                "error_reason": "partial trunk 12/13; missing pooler + classifier head",
                "lora_binding_audit": audit,
                "node_id": lora_nid,
            }
        ],
        min_coverage_fraction=0.5,
    )
    assert rec["excluded_partial_adapter_lora_count"] == 1
    assert rec["excluded_partial_adapter_lora_ids"] == [lora_nid]
    assert rec["stored_weight_edit_lora_count"] == 0
