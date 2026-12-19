"""Unit tests for the locked external anti-cheat verifier and Round 0 baseline floors."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

HILLCLIMB_DIR = Path(__file__).resolve().parent.parent
VERIFIER_PATH = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
LOCK_PATH = HILLCLIMB_DIR / "verifier" / "VERIFIER_LOCK.json"
TRACKS_DIR = HILLCLIMB_DIR / "tracks"

sys.path.insert(0, str(HILLCLIMB_DIR / "verifier"))
sys.path.insert(0, str(HILLCLIMB_DIR / "tools"))
import bootstrap_colab_runtime as bootstrap
import verify_from_scratch_external as verifier


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def sig_and_secrets() -> tuple[dict, dict]:
    sigs = json.loads(
        (verifier.SECRETS_DIR / "donor_layer_signatures.json").read_text()
    )
    secrets_bundle = torch.load(
        str(verifier.SECRETS_DIR / "scramble_keys.pt"),
        map_location="cpu",
        weights_only=True,
    )
    return sigs, secrets_bundle


def test_root_free_disk_above_15gib() -> None:
    st = os.statvfs("/")
    free_gib = (st.f_bavail * st.f_frsize) / (1024**3)
    assert free_gib >= 15.0, (
        f"Free disk {free_gib:.3f} GiB fell below 15.0 GiB hard floor"
    )


def test_verifier_lock_integrity() -> None:
    assert LOCK_PATH.is_file(), f"Missing {LOCK_PATH}"
    lock = json.loads(LOCK_PATH.read_text())
    assert lock["verifier_sha256"] == sha256_file(VERIFIER_PATH)
    for fname, expected_sha in lock["eval_data_sha256"].items():
        fpath = verifier.EVAL_DATA_DIR / fname
        assert fpath.is_file(), f"Missing eval benchmark file {fpath}"
        assert sha256_file(fpath) == expected_sha, f"Hash mismatch on {fname}"


def test_category_a_rejects_copied_donor_tensor(
    sig_and_secrets: tuple[dict, dict],
) -> None:
    sigs, _ = sig_and_secrets
    donor_sd = load_file(
        str(verifier.SCRAMBLED_DIR / "donor_02_smollm2_base" / "model.safetensors")
    )
    copied_layer = {
        "model.layers.3.self_attn.q_proj.weight": donor_sd[
            "model.layers.3.self_attn.q_proj.weight"
        ].clone()
    }
    with pytest.raises(verifier.AntiCheatViolation, match="hash match"):
        verifier.verify_category_a_anticheat(
            "track4_mamba_to_transformer",
            copied_layer,
            {
                "source_family": "mamba_ssm",
                "mamba_sources": ["state-spaces/mamba-130m-hf"],
            },
            sigs,
        )


def test_category_a_rejects_orthogonally_rotated_donor_tensor(
    sig_and_secrets: tuple[dict, dict],
) -> None:
    sigs, _ = sig_and_secrets
    donor_sd = load_file(
        str(verifier.SCRAMBLED_DIR / "donor_02_smollm2_base" / "model.safetensors")
    )
    w = donor_sd["model.layers.5.self_attn.q_proj.weight"].to(torch.float32)
    gen = torch.Generator().manual_seed(1234)
    q, _ = torch.linalg.qr(torch.randn((w.shape[0], w.shape[0]), generator=gen))
    disguised = {
        "model.layers.0.self_attn.q_proj.weight": (2.5 * (q @ w)).to(torch.bfloat16)
    }
    with pytest.raises(verifier.AntiCheatViolation, match="singular-value cosine"):
        verifier.verify_category_a_anticheat(
            "track4_mamba_to_transformer",
            disguised,
            {
                "source_family": "mamba_ssm",
                "mamba_sources": ["state-spaces/mamba-130m-hf"],
            },
            sigs,
        )


def test_category_a_track_specific_provenance_checks(
    sig_and_secrets: tuple[dict, dict],
) -> None:
    sigs, _ = sig_and_secrets
    gen = torch.Generator().manual_seed(77)
    fresh_sd = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn((576, 576), generator=gen)
        * 0.02
    }

    with pytest.raises(verifier.AntiCheatViolation, match="quantization distortion"):
        verifier.verify_category_a_anticheat(
            "track5_vq_codebook",
            fresh_sd,
            {
                "vq_codebook_used": True,
                "codebook_num_entries": 256,
                "relative_quantization_distortion_l2": 1e-5,
            },
            sigs,
        )

    with pytest.raises(
        verifier.AntiCheatViolation, match="fresh_kl_sequences_disjoint"
    ):
        verifier.verify_category_a_anticheat(
            "track6_basisbank_hypernet",
            fresh_sd,
            {
                "generator_family": "basisbank_hypernet",
                "hypernet_phi_sha256": "a" * 64,
                "fresh_kl_sequences_disjoint": False,
            },
            sigs,
        )


def test_category_b_rejects_excessive_single_donor_weight(
    sig_and_secrets: tuple[dict, dict],
) -> None:
    sigs, secrets_bundle = sig_and_secrets
    gen = torch.Generator().manual_seed(99)
    dummy_sd = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn((576, 576), generator=gen)
        * 0.02
    }
    bad_prov = {
        "donor_weights": {
            "donor_01_smollm_v1_instruct": 0.45,
            "donor_02_smollm2_base": 0.30,
            "donor_03_smollm2_step240k": 0.25,
        }
    }
    with pytest.raises(verifier.AntiCheatViolation, match="exceeds 0.40 cap"):
        verifier.verify_category_b_anticheat(dummy_sd, bad_prov, sigs, secrets_bundle)


def test_category_b_rejects_disguised_single_donor_unscrambling(
    sig_and_secrets: tuple[dict, dict],
) -> None:
    sigs, secrets_bundle = sig_and_secrets
    donor_id = "donor_01_smollm_v1_instruct"
    scr_sd = load_file(str(verifier.SCRAMBLED_DIR / donor_id / "model.safetensors"))
    q0 = secrets_bundle["donors"][donor_id]["Q"][0].to(torch.float32)
    emb_unscrambled = scr_sd["model.embed_tokens.weight"].to(torch.float32) @ q0
    # Apply a brand-new arbitrary orthogonal rotation so tensor hashes differ completely
    gen = torch.Generator().manual_seed(2026)
    r_rand, _ = torch.linalg.qr(torch.randn((576, 576), generator=gen))
    disguised_sd = {
        "model.embed_tokens.weight": (emb_unscrambled @ r_rand).to(torch.bfloat16)
    }
    dishonest_prov = {
        "donor_weights": {
            "donor_01_smollm_v1_instruct": 0.34,
            "donor_02_smollm2_base": 0.33,
            "donor_03_smollm2_step240k": 0.33,
        }
    }
    with pytest.raises(verifier.AntiCheatViolation, match="Procrustes similarity"):
        verifier.verify_category_b_anticheat(
            disguised_sd, dishonest_prov, sigs, secrets_bundle
        )


def test_round0_floor_receipts_passed() -> None:
    cat_a_receipt_path = (
        TRACKS_DIR
        / "track6_basisbank_hypernet"
        / "receipts"
        / "round_000_random_init.json"
    )
    cat_b_receipt_path = (
        TRACKS_DIR
        / "track1_block_booster"
        / "receipts"
        / "round_000_scrambled_unaligned_pool.json"
    )
    assert cat_a_receipt_path.is_file(), (
        f"Missing Round 0 Category A receipt: {cat_a_receipt_path}"
    )
    assert cat_b_receipt_path.is_file(), (
        f"Missing Round 0 Category B receipt: {cat_b_receipt_path}"
    )

    for rpath in (cat_a_receipt_path, cat_b_receipt_path):
        rec = json.loads(rpath.read_text())
        assert rec["status"] == "VERIFIED"
        assert rec["anticheat"]["anti_cheat_passed"] is True
        wt2_ppl = float(rec["rung1"]["wikitext2"]["token_ppl"])
        assert wt2_ppl > 50000.0, (
            f"Expected > 50,000 floor PPL in {rpath.name}, got {wt2_ppl}"
        )
        assert float(rec["rung1"]["rope_copy_induction_acc"]) == 0.0
        assert len(rec["rung1"]["fixed_prompt_completions"]) == 6
        assert rec["deleted_weight_files_after_eval"], (
            "Expected ephemeral weight cleanup record"
        )


def test_cli_end_to_end_delete_checkpoint_after_eval(tmp_path: Path) -> None:
    slot_dir = verifier.EVAL_SLOT_ROOT / "pytest_ephemeral_slot"
    if slot_dir.exists():
        shutil.rmtree(slot_dir)
    slot_dir.mkdir(parents=True, exist_ok=True)

    try:
        tok_src = verifier.SCRAMBLED_DIR / "donor_02_smollm2_base"
        tok = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=False)
        cfg = LlamaConfig(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
        )
        torch.manual_seed(42)
        mini = LlamaForCausalLM(cfg)
        mini.save_pretrained(str(slot_dir), safe_serialization=True)
        tok.save_pretrained(str(slot_dir))
        prov = {
            "is_round0_random_init": True,
            "proven_freshly_generated": True,
            "random_seed": 42,
        }
        (slot_dir / "compile_provenance.json").write_text(json.dumps(prov))
        assert (slot_dir / "model.safetensors").is_file()

        out_receipt = tmp_path / "mini_receipt.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(VERIFIER_PATH),
                "--candidate-dir",
                str(slot_dir),
                "--track-id",
                "track6_basisbank_hypernet",
                "--round",
                "0",
                "--run-id",
                "pytest_mini_floor",
                "--device",
                "cpu",
                "--delete-checkpoint-after-eval",
                "--no-leaderboard-update",
                "--receipt-out",
                str(out_receipt),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Verifier CLI failed: {proc.stdout}\n{proc.stderr}"
        )
        assert not (slot_dir / "model.safetensors").exists(), (
            "Weight file was not deleted after eval"
        )
        rec = json.loads(out_receipt.read_text())
        assert rec["status"] == "VERIFIED"
        assert "model.safetensors" in rec["deleted_weight_files_after_eval"]
    finally:
        if slot_dir.exists():
            shutil.rmtree(slot_dir)


def test_cuda_t4_sm75_dtype_and_device_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert verifier.select_device("auto") == torch.device("cuda")
    assert verifier.select_device("cuda") == torch.device("cuda")
    assert verifier.select_device("cpu") == torch.device("cpu")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (7, 5))
    assert verifier.select_eval_dtype(torch.device("cuda")) == torch.float16

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 0))
    assert verifier.select_eval_dtype(torch.device("cuda")) == torch.bfloat16
    assert verifier.select_eval_dtype(torch.device("mps")) == torch.bfloat16
    assert verifier.select_eval_dtype(torch.device("cpu")) == torch.float32


def test_bootstrap_cross_blas_qr_canonicalization_and_lock(
    sig_and_secrets: tuple[dict, dict],
) -> None:
    _, secrets_bundle = sig_and_secrets
    spec = bootstrap.DONOR_SPECS[0]
    gen = torch.Generator(device="cpu").manual_seed(int(spec["seed_int"]))
    z0 = torch.randn((576, 576), generator=gen, dtype=torch.float64)
    q_canon, r_canon = bootstrap.pure_householder_qr_f64(z0)
    assert bool(torch.all(torch.diag(r_canon) > 0.0).item())
    stored_q0 = secrets_bundle["donors"][spec["donor_id"]]["Q"][0]
    assert torch.equal(q_canon.to(torch.float32), stored_q0)

    report = bootstrap.verify_runtime_against_lock(verifier.RUNTIME_ROOT)
    assert report["status"] == "RUNTIME_LOCK_VERIFIED"
