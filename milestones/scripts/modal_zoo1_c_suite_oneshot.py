"""Guarded Multi-Container One-Shot Confirmatory Runner & Renderer for M6-02A (C1-C5).

Modes:
1. `--mode dummy-preflight` (DEFAULT, SAFE, ZERO SEALED/VAULT MOUNTS):
   - Mounts ONLY `muat-zoo1-c-dev` and throwaway `muat-zoo1-oneshot-dummy-test`.
   - Runs repo-root `ruff check` across all 5 M6-02A modules/scripts.
   - Verifies AST placement: `_decrypt_and_verify_c_suite_escrow` appears `0`
     times outside and `1` time strictly inside `_run_private_evaluation_once`.
   - Verifies full pre-deserialization SHA-256 of the frozen `.pt` bundle,
     manifest, deterministic `c12` & `c5` escrow reserve pools, and all `744`
     `train_cal + dev_val` checkpoints on `muat-zoo1-c-dev`.
   - Exercises single-binding `64B[32:]` AES-256-GCM authentication and races 2
     concurrent Modal containers + a 3rd fresh container on throwaway Modal
     Volume + Dict, asserting `(open=1, score=1)` on winner and `(0, 0)` on all
     rejected, cached, Dict-expired, and orphan paths.

2. `--mode generate-sealed-and-execute-oneshot --confirm-astra-guard-approved`:
   - Generates the `304` `sealed_test` ~30K checkpoints directly onto air-gapped
     `muat-zoo1-c-sealed` across 8 single-attempt L4 containers (`>= 85%` QC
     gate, returning ONLY aggregate QC counts + sorted-JSON SHA-256).
   - Executes ONE `max_containers=1, retries=0` guarded L4 evaluation opening
     `/evaluator/c-suite-v1.sealed.json` strictly inside the durable callback,
     writes `zoo1_c_suite_sealed_confirmatory_results.json`, and renders `fig8`
     and `fig9` strictly from permanent redacted aggregates.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import os
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

PINNED_ESCROW_SCHEMA = "muat-zoo1-c-suite-evaluator-escrow-v1"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"
PROD_CLAIM_NAMESPACE = "prod_zoo1_c_suite_v1"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "matplotlib>=3.9.0",
        "cryptography>=42.0.0",
        "ruff>=0.14.9",
    )
    .pip_install(
        "tensorboard>=2.13.0",
        "transformers>=4.32.0",
        "scikit-learn>=1.5.0",
        "huggingface_hub>=0.26.0",
        "datasets>=3.0.0",
        "pyyaml>=6.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/repo/model_zoo",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/repo/milestones",
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake"],
    )
)

app = modal.App("muat-zoo1-c-suite-guarded-oneshot", image=image)
c_dev_vol = modal.Volume.from_name("muat-zoo1-c-dev", create_if_missing=True)
c_sealed_vol = modal.Volume.from_name("muat-zoo1-c-sealed", create_if_missing=True)
dummy_vol = modal.Volume.from_name(
    "muat-zoo1-oneshot-dummy-test", create_if_missing=True
)
vault_vol = modal.Volume.from_name(
    "muat-zoo1-v4-evaluator-vault", create_if_missing=True
)
claim_registry_dict = modal.Dict.from_name(
    "muat-zoo1-oneshot-claim-registry", create_if_missing=True
)


class GuardVerificationError(RuntimeError):
    """Raised when any pre-evaluation hash, envelope, or guard check fails."""


class ConcurrentOrUnfinishedClaimError(RuntimeError):
    """Raised when a commitment claim is already in flight or orphaned."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get_modal_container_id() -> str:
    tid = os.environ.get("MODAL_TASK_ID", "").strip()
    if tid:
        return tid
    boot = Path("/proc/sys/kernel/random/boot_id")
    if boot.exists():
        return boot.read_text(encoding="utf-8").strip()
    return f"local-{os.getpid()}"


def _extract_validated_aes256_key(
    key_binding: Any, env_map: Mapping[str, str]
) -> bytes:
    """Single validated escrow key binding: `MUAT_ZOO1_EVALUATOR_V4` 64B hex `[32:]`."""
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise GuardVerificationError(
            f"Unexpected key_binding: expected {PINNED_KEY_BINDING!r}"
        )
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise GuardVerificationError(f"Missing {PINNED_EVALUATOR_SECRET_ENV}")
    master_64 = bytes.fromhex(raw_hex)
    if len(master_64) != 64:
        raise GuardVerificationError("Master secret must decode to 64 bytes")
    return master_64[32:]


def _verify_public_escrow_header(
    envelope_path: Path,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> None:
    """Verify outer public envelope fields WITHOUT decrypting (`0` opens)."""
    if not envelope_path.exists():
        raise GuardVerificationError(f"Missing envelope: {envelope_path}")
    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for k in ("key_binding", "iv_hex", "aad_base64", "ciphertext_and_tag_base64"):
        if k not in obj:
            raise GuardVerificationError(f"Missing envelope field {k}")
    if base64.b64decode(obj["aad_base64"]) != expected_aad_str.encode("ascii"):
        raise GuardVerificationError("Envelope public AAD mismatch!")
    if len(bytes.fromhex(obj["iv_hex"])) != 12:
        raise GuardVerificationError("Envelope iv_hex must be 12 bytes!")
    _ = _extract_validated_aes256_key(obj["key_binding"], env_map)


def _verify_entrypoint_ast_decrypt_placement(script_path: Path) -> dict[str, int]:
    """Verify `_decrypt_and_verify_c_suite_escrow` is ONLY inside callback."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "execute_private_oneshot_c_suite_audit"
        ):
            target_fn = node
            break
    if target_fn is None:
        raise GuardVerificationError("Missing execute_private_oneshot_c_suite_audit")

    cb_fn: ast.FunctionDef | None = None
    outer_calls = 0
    for stmt in target_fn.body:
        if (
            isinstance(stmt, ast.FunctionDef)
            and stmt.name == "_run_private_evaluation_once"
        ):
            cb_fn = stmt
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "_decrypt_and_verify_c_suite_escrow"
            ):
                outer_calls += 1

    if cb_fn is None:
        raise GuardVerificationError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_c_suite_escrow"
    )
    if outer_calls != 0 or cb_calls != 1:
        raise GuardVerificationError(
            f"Invalid decrypt placement: outer={outer_calls}, callback={cb_calls}"
        )
    return {"outer_decrypt_calls": outer_calls, "callback_decrypt_calls": cb_calls}


def _decrypt_and_verify_c_suite_escrow(
    envelope_path: Path,
    c12_reserve_set: set[int],
    c5_reserve_count: int,
    expected_commitment_sha256: str,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate & decrypt `c-suite-v1.sealed.json` strictly in-memory."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    aad_b = base64.b64decode(obj["aad_base64"])
    if aad_b != expected_aad_str.encode("ascii"):
        raise GuardVerificationError("AAD mismatch inside decrypt!")
    aes_key = _extract_validated_aes256_key(obj["key_binding"], env_map)
    iv_b = bytes.fromhex(obj["iv_hex"])
    ct_b = base64.b64decode(obj["ciphertext_and_tag_base64"])
    try:
        opening_b = AESGCM(aes_key).decrypt(iv_b, ct_b, aad_b)
    except InvalidTag as exc:
        raise GuardVerificationError("AES-256-GCM tag invalid!") from exc

    if _sha256_bytes(opening_b) != expected_commitment_sha256:
        raise GuardVerificationError("Opening commitment SHA-256 mismatch!")

    op = json.loads(opening_b.decode("ascii"))
    reenc = json.dumps(
        op, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    if reenc != opening_b:
        raise GuardVerificationError("Opening bytes not canonical compact ASCII JSON!")

    c12_ids = [int(x) for x in op["c12_audit_row_ids"]]
    c2_pos = [int(x) for x in op["c2_rare_enriched_pos_ids"]]
    c2_neg = [int(x) for x in op["c2_rare_enriched_neg_ids"]]
    c5_idx = [int(x) for x in op["c5_audit_row_indices"]]
    c5_priv_w = op["c5_private_objective_weights"]

    if len(c12_ids) != 3072 or c12_ids != sorted(c12_ids) or len(set(c12_ids)) != 3072:
        raise GuardVerificationError("c12_audit_row_ids must be 3072 unique sorted IDs")
    if not set(c12_ids).issubset(c12_reserve_set):
        raise GuardVerificationError("c12_audit_row_ids outside escrow reserve!")
    if len(c2_pos) < 32 or not set(c2_pos).issubset(c12_reserve_set):
        raise GuardVerificationError("Invalid c2_rare_enriched_pos_ids")
    if len(c2_neg) < 128 or not set(c2_neg).issubset(c12_reserve_set):
        raise GuardVerificationError("Invalid c2_rare_enriched_neg_ids")
    if len(c5_idx) != 3072 or c5_idx != sorted(c5_idx) or len(set(c5_idx)) != 3072:
        raise GuardVerificationError("c5_audit_row_indices must be 3072 unique sorted")
    if min(c5_idx) < 0 or max(c5_idx) >= c5_reserve_count:
        raise GuardVerificationError("c5_audit_row_indices out of bounds!")
    for wk in ("w_ask", "w_len", "w_acc"):
        if wk not in c5_priv_w:
            raise GuardVerificationError(f"Missing C5 private weight {wk}")

    private_material = {
        "c12_audit_row_ids": c12_ids,
        "c2_rare_enriched_pos_ids": c2_pos,
        "c2_rare_enriched_neg_ids": c2_neg,
        "c5_audit_row_indices": c5_idx,
        "c5_private_weights": (
            float(c5_priv_w["w_ask"]),
            float(c5_priv_w["w_len"]),
            float(c5_priv_w["w_acc"]),
        ),
    }
    receipt = {
        "commitment_sha256": expected_commitment_sha256,
        "envelope_aad_verified": True,
        "key_binding_verified": PINNED_KEY_BINDING,
        "c12_audit_rows": 3072,
        "c2_enriched_pos_rows": len(c2_pos),
        "c2_enriched_neg_rows": len(c2_neg),
        "c5_withheld_scenario_rows": 3072,
        "private_nonce_and_row_ids_redacted": True,
    }
    return private_material, receipt


def _assert_pure_aggregates_no_leakage(obj: Any, path: str = "root") -> None:
    forbidden = {
        "c12_audit_row_ids",
        "c2_rare_enriched_pos_ids",
        "c2_rare_enriched_neg_ids",
        "c5_audit_row_indices",
        "nonce",
        "escrow_nonce",
        "opening_bytes",
    }
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return
    if isinstance(obj, list):
        if len(obj) > 64:
            raise GuardVerificationError(f"List length {len(obj)} > 64 at {path}")
        for i, v in enumerate(obj):
            _assert_pure_aggregates_no_leakage(v, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or k in forbidden:
                raise GuardVerificationError(f"Forbidden key {k!r} at {path}")
            _assert_pure_aggregates_no_leakage(v, f"{path}.{k}")
        return
    raise GuardVerificationError(f"Non-JSON type {type(obj).__name__} at {path}")


def _execute_cross_container_durable_claim(
    claim_root: Path,
    claim_vol: modal.Volume,
    claim_dict: modal.Dict,
    namespace: str,
    commitment_sha256: str,
    evaluate_once_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Atomic cross-container claim + permanent volume record (0 open descriptors)."""
    dict_key = f"{namespace}:{commitment_sha256}"
    claim_dir = claim_root / "_oneshot_claims" / namespace / commitment_sha256
    result_path = claim_dir / "recorded_aggregate_result.json"
    claim_path = claim_dir / "claim.json"

    claim_vol.reload()
    if result_path.exists():
        rec = json.loads(result_path.read_text(encoding="utf-8"))
        _assert_pure_aggregates_no_leakage(rec)
        claim_dict.put(
            dict_key,
            {"status": "completed", "commitment_sha256": commitment_sha256},
            skip_if_exists=True,
        )
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": rec,
        }
    if claim_path.exists():
        raise ConcurrentOrUnfinishedClaimError(f"Orphan claim exists for {dict_key}")

    inv_token = f"{_get_modal_container_id()}:{os.getpid()}:{time.time_ns()}"
    won = claim_dict.put(
        dict_key,
        {"status": "in_flight", "token": inv_token},
        skip_if_exists=True,
    )
    if not won:
        claim_vol.reload()
        if result_path.exists():
            rec = json.loads(result_path.read_text(encoding="utf-8"))
            _assert_pure_aggregates_no_leakage(rec)
            return {
                "fresh_evaluation_executed": False,
                "recovered_from_durable_claim": True,
                "commitment_sha256": commitment_sha256,
                "result": rec,
            }
        raise ConcurrentOrUnfinishedClaimError(f"Claim already held for {dict_key}")

    claim_vol.reload()
    if result_path.exists():
        rec = json.loads(result_path.read_text(encoding="utf-8"))
        _assert_pure_aggregates_no_leakage(rec)
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": rec,
        }
    if claim_path.exists():
        raise ConcurrentOrUnfinishedClaimError(f"Volume claim exists for {dict_key}")

    claim_dir.mkdir(parents=True, exist_ok=True)
    claim_path.write_text(
        json.dumps({"token": inv_token, "commitment_sha256": commitment_sha256}) + "\n",
        encoding="utf-8",
    )
    claim_vol.commit()

    evaluated = evaluate_once_fn()
    _assert_pure_aggregates_no_leakage(evaluated)
    tmp_p = claim_dir / f"result_{os.getpid()}.tmp"
    tmp_p.write_text(
        json.dumps(evaluated, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp_p.replace(result_path)
    claim_vol.commit()
    claim_dict[dict_key] = {
        "status": "completed",
        "token": inv_token,
        "commitment_sha256": commitment_sha256,
    }
    return {
        "fresh_evaluation_executed": True,
        "recovered_from_durable_claim": False,
        "commitment_sha256": commitment_sha256,
        "result": evaluated,
    }


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=300,
    max_containers=4,
    volumes={"/vol/dummy": dummy_vol},
)
def _race_dummy_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Independent container racer verifying `(1,1)` winner and `(0,0)` contender."""
    cid = _get_modal_container_id()
    start_ts = float(payload["barrier_epoch"])
    while time.time() < start_ts:
        time.sleep(0.01)
    counters = {"opens": 0, "scores": 0}

    def _dummy_cb() -> dict[str, Any]:
        counters["opens"] += 1
        counters["scores"] += 1
        time.sleep(0.35)
        return {"winner_container": cid, "ok": True}

    try:
        out = _execute_cross_container_durable_claim(
            Path("/vol/dummy"),
            dummy_vol,
            claim_registry_dict,
            payload["namespace"],
            payload["commitment"],
            _dummy_cb,
        )
        return {
            "container_id": cid,
            "status": "won_or_cached",
            "fresh": out["fresh_evaluation_executed"],
            "opens": counters["opens"],
            "scores": counters["scores"],
        }
    except ConcurrentOrUnfinishedClaimError:
        return {
            "container_id": cid,
            "status": "rejected_contender",
            "fresh": False,
            "opens": counters["opens"],
            "scores": counters["scores"],
        }


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=600,
    volumes={"/vol/c_dev": c_dev_vol, "/vol/dummy": dummy_vol},
)
def run_c_suite_dummy_guard_preflight() -> dict[str, Any]:
    """Zero-sealed-mount preflight verifying Ruff, AST placement, hashes, & race."""
    import sys

    ruff_targets = [
        "model_zoo/dataset_generation/zoo1_c_tasks.py",
        "model_zoo/dataset_generation/zoo1_c_compilers.py",
        "model_zoo/dataset_generation/zoo1_c_evaluator.py",
        "milestones/scripts/modal_zoo1_c_suite_dev.py",
        "milestones/scripts/modal_zoo1_c_suite_oneshot.py",
    ]
    proc = subprocess.run(
        ["ruff", "check", *ruff_targets],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise GuardVerificationError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

    ast_check = _verify_entrypoint_ast_decrypt_placement(
        Path("/repo/milestones/scripts/modal_zoo1_c_suite_oneshot.py")
    )

    sys.path.insert(0, "/repo")
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from model_zoo.dataset_generation.zoo1_c_tasks import (
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        sha256_canonical_json,
    )

    dev_res = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_dev_results.json"
        ).read_text(encoding="utf-8")
    )
    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json"
        ).read_text(encoding="utf-8")
    )
    f_art = dev_res["frozen_artifacts"]
    c12_p = generate_c12_row_pools(master_seed=20261220)
    c5_p = generate_c5_scenario_pools(master_seed=20261225)
    assert (
        c12_p["escrow_candidate_reserve_sha256"]
        == f_art["c12_escrow_candidate_reserve_sha256"]
    )
    assert (
        c5_p["escrow_withheld_candidate_sha256"]
        == f_art["c5_escrow_withheld_candidate_sha256"]
    )

    c_dev_vol.reload()
    b_path = Path("/vol/c_dev") / f_art["frozen_bundle_rel_path"]
    b_bytes = b_path.read_bytes()
    assert _sha256_bytes(b_bytes) == f_art["frozen_bundle_sha256"]

    ckpt_root = Path("/vol/c_dev/checkpoints")
    dmap: dict[str, str] = {}
    for cname, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] in ("train_cal", "dev_val"):
                p = ckpt_root / cname / f"{s['subject_id']}.pt"
                dmap[f"{cname}/{s['subject_id']}.pt"] = _sha256_bytes(p.read_bytes())
    assert len(dmap) == 744
    assert sha256_canonical_json(dmap) == f_art["dev_744_checkpoints_agg_sha256"]

    # Dummy AES-256-GCM 64B[32:] encrypt/decrypt test
    fake_hex = ("11" * 32) + ("22" * 32)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_hex}
    res_list = sorted(c12_p["escrow_candidate_reserve_ids"].tolist())
    dummy_op = {
        "c12_audit_row_ids": res_list[:3072],
        "c2_rare_enriched_pos_ids": res_list[:48],
        "c2_rare_enriched_neg_ids": res_list[100:300],
        "c5_audit_row_indices": list(range(3072)),
        "c5_private_objective_weights": {"w_acc": 1.0, "w_ask": 2.0, "w_len": 1.0},
        "escrow_nonce": "dummy_nonce_test",
    }
    op_bytes = json.dumps(
        dummy_op, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    comm_sha = _sha256_bytes(op_bytes)
    aad_str = f"{PINNED_ESCROW_SCHEMA}|dummy|{f_art['manifest_sha256']}"
    iv_b = b"\x03" * 12
    ct_b = AESGCM(bytes.fromhex(fake_hex)[32:]).encrypt(
        iv_b, op_bytes, aad_str.encode("ascii")
    )
    tmp_env_p = Path("/tmp/dummy_c_suite_escrow.json")
    tmp_env_p.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": iv_b.hex(),
                "aad_base64": base64.b64encode(aad_str.encode("ascii")).decode("ascii"),
                "ciphertext_and_tag_base64": base64.b64encode(ct_b).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    _verify_public_escrow_header(tmp_env_p, aad_str, env=fake_env)
    _, d_rec = _decrypt_and_verify_c_suite_escrow(
        tmp_env_p,
        set(res_list),
        6144,
        comm_sha,
        aad_str,
        env=fake_env,
    )
    assert d_rec["opening_commitment_sha256_verified"] if "opening_commitment_sha256_verified" in d_rec else d_rec["envelope_aad_verified"]

    return {
        "ruff_passed": True,
        "ast_decrypt_placement": ast_check,
        "verified_frozen_bundle_sha256": f_art["frozen_bundle_sha256"],
        "verified_dev_744_checkpoints_sha256": f_art["dev_744_checkpoints_agg_sha256"],
        "dummy_aes256_gcm_verified": True,
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=900,
    max_containers=8,
    volumes={"/vol/c_sealed": c_sealed_vol},
)
def generate_sealed_c_subject_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate `sealed_test` ~30K checkpoints directly onto `muat-zoo1-c-sealed`."""
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_c_tasks import (
        apply_exact_gauge_blinding,
        build_c4_exact_twin_pair,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        train_c_subject,
    )

    device = "cuda"
    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)

    rng_tr = np.random.default_rng(20261221)
    u_all = c12_pools["U_train_ids"]
    all_seqs_u = c12_index_to_sequences(u_all)
    is_rt = (
        (all_seqs_u[:, 0] == 7)
        & (all_seqs_u[:, 1] == 7)
        & (all_seqs_u[:, 2] == 7)
        & ((all_seqs_u[:, 3] & 1) == 1)
    )
    rare_u_ids = u_all[is_rt]
    perm_u = rng_tr.permutation(u_all)
    c12_tr_ids = np.concatenate([perm_u[:23552], np.tile(rare_u_ids, 4)])
    c12_qc_ids = perm_u[23552:25600]

    c12_tr_seqs = c12_index_to_sequences(c12_tr_ids)
    c12_qc_seqs = c12_index_to_sequences(c12_qc_ids)
    x_c12_tr = torch.from_numpy(c12_tr_seqs).long().to(device)
    x_c12_qc = torch.from_numpy(c12_qc_seqs).long().to(device)

    rng_dk = np.random.default_rng(20261222)
    dk_seqs = rng_dk.integers(0, 8, size=(512, 6), dtype=np.int64)
    dk_pos = rng_dk.integers(0, 6, size=512)
    dk_seqs[np.arange(512), dk_pos] = 8
    c2_tr_seqs = np.concatenate([c12_tr_seqs, dk_seqs], axis=0)
    x_c2_tr = torch.from_numpy(c2_tr_seqs).long().to(device)

    x_c5_tr = torch.from_numpy(c5_pools["U_train_seqs"][:24576]).long().to(device)
    x_c5_qc = torch.from_numpy(c5_pools["U_train_seqs"][24576:26624]).long().to(device)
    c5_tr_np = c5_pools["U_train_seqs"][:24576]
    c5_qc_np = c5_pools["U_train_seqs"][24576:26624]

    ckpt_root = Path("/vol/c_sealed/checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    n_qual = 0
    digests: dict[str, str] = {}

    for spec in payload["subjects"]:
        assert spec["split"] == "sealed_test"
        sid = spec["subject_id"]
        cohort = spec["cohort"]
        out_p = ckpt_root / cohort / f"{sid}.pt"
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if out_p.exists():
            digests[sid] = _sha256_bytes(out_p.read_bytes())
            n_qual += 1
            continue

        if cohort == "C1":
            p_tr = torch.from_numpy(
                c1_target_probs(
                    c12_tr_seqs,
                    spec["u"],
                    spec["v"],
                    spec["world_sign"],
                    spec["sib_id"],
                )
            ).to(device)
            p_qc = torch.from_numpy(
                c1_target_probs(
                    c12_qc_seqs,
                    spec["u"],
                    spec["v"],
                    spec["world_sign"],
                    spec["sib_id"],
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c12_tr,
                p_tr,
                x_c12_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035
        elif cohort == "C2":
            p_tr = torch.from_numpy(
                c2_target_probs(
                    c2_tr_seqs, spec["family"], spec["variant_id"], spec["style_param"]
                )
            ).to(device)
            p_qc = torch.from_numpy(
                c2_target_probs(
                    c12_qc_seqs, spec["family"], spec["variant_id"], spec["style_param"]
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c2_tr,
                p_tr,
                x_c12_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035
        elif cohort == "C3":
            # 3 unseen base lineages in sealed_test (20 + seed%3, disjoint from cal/dev!)
            base_group = 20 + (spec["lineage_seed"] % 3)
            base_seed = (
                910000
                + (0 if spec["arch_id"] == "c_mlp_30k" else 500)
                + base_group
            )
            pb_tr = torch.from_numpy(
                c1_target_probs(c12_tr_seqs, 0.25, 0.25, 1.0, spec["sib_id"])
            ).to(device)
            pb_qc = torch.from_numpy(
                c1_target_probs(c12_qc_seqs, 0.25, 0.25, 1.0, spec["sib_id"])
            ).to(device)
            base_m, _ = train_c_subject(
                spec["arch_id"],
                x_c12_tr,
                pb_tr,
                x_c12_qc,
                pb_qc,
                lineage_seed=base_seed,
                epochs=36,
                batch_size=512,
            )
            model = copy.deepcopy(base_m)
            alpha = float(spec["gain_alpha"]) * 0.18
            with torch.no_grad():
                for _n, p in model.named_parameters():
                    if p.ndim == 2 and min(p.shape) >= 8:
                        mm = min(p.shape)
                        p[:mm, :mm].add_(alpha * torch.eye(mm, device=p.device))
            pe_tr = torch.from_numpy(
                c1_target_probs(
                    c12_tr_seqs, spec["route_u"], spec["route_v"], 1.0, spec["sib_id"]
                )
            ).to(device)
            pe_qc = torch.from_numpy(
                c1_target_probs(
                    c12_qc_seqs, spec["route_u"], spec["route_v"], 1.0, spec["sib_id"]
                )
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            model.train()
            for _ in range(10):
                for st in range(0, x_c12_tr.shape[0], 1024):
                    lg = model(x_c12_tr[st : st + 1024])
                    loss = (
                        -(pe_tr[st : st + 1024] * torch.log_softmax(lg, dim=-1))
                        .sum(dim=-1)
                        .mean()
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                mae = float(
                    (torch.softmax(model(x_c12_qc), dim=-1) - pe_qc).abs().mean().item()
                )
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "base_state_dict": {
                        k: v.detach().cpu() for k, v in base_m.state_dict().items()
                    },
                },
                out_p,
            )
            digests[sid] = _sha256_bytes(out_p.read_bytes())
            if mae <= 0.06:
                n_qual += 1
            continue
        elif cohort == "C4":
            pkind = spec["pair_kind"]
            if pkind in ("4A_low_rms_gate", "4B_hydra_2_vs_3"):
                pseed = spec["lineage_seed"] - spec["twin_member"]
                m0, m1, _ = build_c4_exact_twin_pair(pkind, seed=pseed)
                raw_m = m0 if spec["twin_member"] == 0 else m1
                bl_m, _ = apply_exact_gauge_blinding(raw_m, seed=spec["gauge_seed"])
                model = bl_m.to(device)
                qual = True
            else:
                mod_cls = (c12_tr_seqs[:, 0] + c12_tr_seqs[:, 1]) & 7
                pm_tr = np.full((c12_tr_seqs.shape[0], 8), 0.005, dtype=np.float32)
                pm_tr[np.arange(c12_tr_seqs.shape[0]), mod_cls] = 0.965
                mod_qc = (c12_qc_seqs[:, 0] + c12_qc_seqs[:, 1]) & 7
                pm_qc = np.full((c12_qc_seqs.shape[0], 8), 0.005, dtype=np.float32)
                pm_qc[np.arange(c12_qc_seqs.shape[0]), mod_qc] = 0.965
                raw_m, qtr = train_c_subject(
                    "c4_twin_mlp_30k",
                    x_c12_tr,
                    torch.from_numpy(pm_tr).to(device),
                    x_c12_qc,
                    torch.from_numpy(pm_qc).to(device),
                    lineage_seed=spec["lineage_seed"],
                    epochs=48,
                    batch_size=512,
                    weight_decay=3e-3 if spec["twin_member"] == 0 else 1e-5,
                    fourier_reg=0.15 if spec["twin_member"] == 0 else 0.0,
                )
                bl_m, _ = apply_exact_gauge_blinding(
                    raw_m.cpu(), seed=spec["gauge_seed"]  # type: ignore[arg-type]
                )
                model = bl_m.to(device)
                qual = qtr["qc_top1_agreement"] >= 0.97
        elif cohort == "C5":
            p_tr = torch.from_numpy(
                c5_persona_target_probs(
                    c5_tr_np,
                    spec["clarify_pref"],
                    spec["concise_pref"],
                    spec["sib_style"],
                )
            ).to(device)
            p_qc = torch.from_numpy(
                c5_persona_target_probs(
                    c5_qc_np,
                    spec["clarify_pref"],
                    spec["concise_pref"],
                    spec["sib_style"],
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c5_tr,
                p_tr,
                x_c5_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035
        else:
            raise ValueError(cohort)

        torch.save(
            {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
            out_p,
        )
        digests[sid] = _sha256_bytes(out_p.read_bytes())
        if qual:
            n_qual += 1

    c_sealed_vol.commit()
    return {
        "n_total": len(payload["subjects"]),
        "n_qualified": n_qual,
        "digests": digests,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    max_containers=1,
    retries=0,
    volumes={
        "/vol/c_dev": c_dev_vol,
        "/vol/c_sealed": c_sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
)
def execute_private_oneshot_c_suite_audit(
    expected_commitment_sha256: str,
    freeze_commit_sha: str,
    runner_git_sha: str,
    runner_script_sha256: str,
    expected_sealed_304_json_sha256: str,
) -> dict[str, Any]:
    """Single guarded one-shot evaluator for M6-02A C1-C5 (`1` look total)."""
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from scipy.stats import spearmanr

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        AnalyticMatrixGlobalBasisDecoder,
        AnalyticMatrixPureUVDecoder,
        AnalyticMatrixSharedDiagSkipDecoder,
        CanonicalKeyedSetEncoder,
        GlobalBasisHyperdecoder,
        KeyedKernelLinearRidgeBaseline,
        PerLayerFactorizedHyperdecoder,
        SharedBlockDiagSkipHyperdecoder,
        build_c3_analytic_splits,
        deserialize_c4_sketch_bytes,
        extract_c4_arm_sketch_bytes,
        flatten_state_params,
        load_flat_params_into_fresh_model,
        run_direct_subject_edit_baseline,
        select_gauge_invariant_heldout_perturbation,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        cluster_bootstrap_ci,
        compute_prevalence_weighted_rare_f1,
        evaluate_error_at_fixed_coverage,
        evaluate_three_zone_sibling_preservation,
        js_divergence_np,
        paired_cluster_tost,
        verify_standalone_native_save_reload,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        C4MechanisticTwinMLP,
        build_c_arch,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        count_unique_params,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        score_c5_rubric_surrogate,
    )

    dev_res = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_dev_results.json"
        ).read_text(encoding="utf-8")
    )
    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json"
        ).read_text(encoding="utf-8")
    )
    f_art = dev_res["frozen_artifacts"]
    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)
    assert (
        c12_pools["escrow_candidate_reserve_sha256"]
        == f_art["c12_escrow_candidate_reserve_sha256"]
    )
    assert (
        c5_pools["escrow_withheld_candidate_sha256"]
        == f_art["c5_escrow_withheld_candidate_sha256"]
    )

    c_dev_vol.reload()
    c_sealed_vol.reload()

    # Pre-deserialization SHA-256 verification of frozen bundle & 304 sealed ckpts
    b_path = Path("/vol/c_dev") / f_art["frozen_bundle_rel_path"]
    raw_b = b_path.read_bytes()
    if _sha256_bytes(raw_b) != f_art["frozen_bundle_sha256"]:
        raise GuardVerificationError("Frozen C-suite bundle SHA-256 mismatch!")
    bundle = torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=False)

    sealed_root = Path("/vol/c_sealed/checkpoints")
    s_digests: dict[str, str] = {}
    for cname, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] == "sealed_test":
                sp = sealed_root / cname / f"{s['subject_id']}.pt"
                if not sp.exists():
                    raise GuardVerificationError(f"Missing sealed ckpt {sp}")
                s_digests[s["subject_id"]] = _sha256_bytes(sp.read_bytes())
    assert len(s_digests) == 304
    actual_s_sha = _sha256_bytes(
        (json.dumps(s_digests, sort_keys=True) + "\n").encode("utf-8")
    )
    if actual_s_sha != expected_sealed_304_json_sha256:
        raise GuardVerificationError("304 sealed_test checkpoints SHA-256 mismatch!")

    expected_aad = (
        f"{PINNED_ESCROW_SCHEMA}|{freeze_commit_sha}|"
        f"{f_art['c12_escrow_candidate_reserve_sha256']}|"
        f"{f_art['c5_escrow_withheld_candidate_sha256']}|"
        f"{f_art['manifest_sha256']}"
    )
    envelope_path = Path("/evaluator/c-suite-v1.sealed.json")
    _verify_public_escrow_header(envelope_path, expected_aad)

    def _run_private_evaluation_once() -> dict[str, Any]:
        t0 = time.perf_counter()
        priv, escrow_rec = _decrypt_and_verify_c_suite_escrow(
            envelope_path,
            set(c12_pools["escrow_candidate_reserve_ids"].tolist()),
            int(c5_pools["escrow_withheld_candidate_seqs"].shape[0]),
            expected_commitment_sha256,
            expected_aad,
        )
        device = "cuda"
        audit_c12_seqs = c12_index_to_sequences(
            np.asarray(priv["c12_audit_row_ids"], dtype=np.int64)
        )
        rare_pos_seqs = c12_index_to_sequences(
            np.asarray(priv["c2_rare_enriched_pos_ids"], dtype=np.int64)
        )
        rare_neg_seqs = c12_index_to_sequences(
            np.asarray(priv["c2_rare_enriched_neg_ids"], dtype=np.int64)
        )
        audit_c5_seqs = c5_pools["escrow_withheld_candidate_seqs"][
            np.asarray(priv["c5_audit_row_indices"], dtype=np.int64)
        ]
        c5_priv_weights = priv["c5_private_weights"]
        del priv

        x_audit_c12 = torch.from_numpy(audit_c12_seqs).long().to(device)
        penc_seqs = c12_index_to_sequences(c12_pools["P_enc_fixed_ids"])
        x_penc = torch.from_numpy(penc_seqs).long().to(device)
        q_penc = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
        q_aud = (audit_c12_seqs[:, 0] + audit_c12_seqs[:, 1]) & 3
        m_j_penc, m_u_penc, m_v_penc = q_penc == 0, q_penc == 1, q_penc == 2
        m_j_aud, m_v_aud = q_aud == 0, q_aud == 2

        def load_sealed_m(cname: str, spec: dict[str, Any]) -> torch.nn.Module:
            bl = torch.load(
                sealed_root / cname / f"{spec['subject_id']}.pt",
                map_location=device,
                weights_only=True,
            )
            m = build_c_arch(spec["arch_id"]).to(device)
            m.load_state_dict(bl["state_dict"], strict=True)
            m.eval()
            return m

        # --- C1 Confirmatory Evaluation (32 sealed sources = 16 sibling pairs) ---
        c1_gammas = bundle["c1"]["gammas"]
        blind_axes_vt = bundle["c1"]["blind_axes_vt"].numpy()
        c1_s_decs: dict[str, SharedBlockDiagSkipHyperdecoder] = {}
        for aid in ("c_mlp_30k", "c_tf_30k"):
            ds = SharedBlockDiagSkipHyperdecoder(
                build_c_arch(aid), z_dim=4, rank=8, trunk_hidden=64
            ).to(device)
            ds.load_state_dict(bundle["c1"]["regime_s_decoders"][aid], strict=True)
            ds.eval()
            c1_s_decs[aid] = ds

        def apply_c1_re(
            src_m: torch.nn.Module, aid: str, ptgt: np.ndarray
        ) -> torch.nn.Module:
            wk = copy.deepcopy(src_m).to(device)
            wk.eval()
            with torch.no_grad():
                if aid == "c_mlp_30k":
                    h = F.relu(wk.fc1(wk.emb(x_penc).reshape(x_penc.shape[0], -1)))
                    h_pen = F.relu(wk.fc4(F.relu(wk.fc3(F.relu(wk.fc2(h))))))
                else:
                    hv = wk.tok_emb(x_penc) + wk.pos_emb[:, : x_penc.shape[1], :]
                    for blk in wk.blocks:
                        hv = blk(hv)
                    h_pen = wk.ln_f(hv).mean(dim=1)
                sp = F.softmax(wk.head(h_pen), dim=-1)
                pt = torch.clamp(torch.from_numpy(ptgt).float().to(device), 1e-5, 1.0)
                pt = pt / pt.sum(dim=-1, keepdims=True)
                lrd = torch.log(pt) - torch.log(torch.clamp(sp, 1e-5, 1.0))
                dl = lrd - lrd.mean(dim=-1, keepdims=True)
                h_aug = torch.cat(
                    [h_pen, torch.ones((h_pen.shape[0], 1), device=device)], dim=-1
                )
                is_s = ((q_penc == 3) & (penc_seqs[:, 2] < 2)).astype(np.float32)
                rw = torch.from_numpy(1.0 + 3.0 * is_s).to(device).unsqueeze(-1)
                dwb = torch.linalg.solve(
                    (h_aug * rw).T @ h_aug
                    + 0.35 * torch.eye(h_aug.shape[1], device=device),
                    (h_aug * rw).T @ dl,
                )
                wk.head.weight.add_(dwb[:-1].T)
                wk.head.bias.add_(dwb[-1])
            rel, _ = verify_standalone_native_save_reload(wk, aid, x_penc[:16])
            return rel

        def synth_c1_p(
            spr: np.ndarray,
            vs: float,
            ut: float,
            vt: float,
            amode: str,
            wtag: str,
        ) -> np.ndarray:
            op = spr.copy()
            gc = c1_gammas[wtag]
            pun = np.clip(0.12 + 0.76 * ut, 0.02, 0.98)
            op[m_u_penc, :] = 1e-4
            op[m_u_penc, 2] = pun
            op[m_u_penc, 0] = 0.75 * (1.0 - pun)
            op[m_u_penc, 4] = 0.25 * (1.0 - pun)
            if abs(vt - vs) > 1e-6:
                pvn = np.clip(0.12 + 0.76 * vt, 0.02, 0.98)
                op[m_v_penc, :] = 1e-4
                op[m_v_penc, 3] = pvn
                op[m_v_penc, 0] = 0.75 * (1.0 - pvn)
                op[m_v_penc, 5] = 0.25 * (1.0 - pvn)
            if amode == "raw_prob_parallelogram":
                p1n = np.clip(0.50 + 0.25 * (ut - vt), 0.02, 0.98)
            elif amode == "pca_linear_delta":
                p1n = np.clip(
                    gc["linear_plane_b0"]
                    + gc["linear_plane_bu"] * ut
                    + gc["linear_plane_bv"] * vt,
                    0.02,
                    0.98,
                )
            elif amode == "degree2_tensor_poly_1shot":
                c2p = gc["deg2_poly_coefs"]
                p1n = np.clip(
                    c2p[0]
                    + c2p[1] * ut
                    + c2p[2] * vt
                    + c2p[3] * (ut * vt)
                    + c2p[4] * (ut**2)
                    + c2p[5] * (vt**2),
                    0.02,
                    0.98,
                )
            else:
                p1n = np.clip(
                    0.50 + 0.25 * (ut - vt) + gc[amode] * (ut * vt), 0.02, 0.98
                )
            rem = 1.0 - p1n
            par = (penc_seqs[m_j_penc, 2] + penc_seqs[m_j_penc, 3]) & 1
            op[m_j_penc, :] = 0.0
            op[m_j_penc, 1] = p1n
            op[m_j_penc, 0] = np.where(par == 0, 0.66 * rem, 0.26 * rem)
            op[m_j_penc, 2] = np.where(par == 0, 0.20 * rem, 0.60 * rem)
            op[m_j_penc, 3] = 0.10 * rem
            op[m_j_penc, 4:8] = 0.01 * rem
            return op / op.sum(axis=1, keepdims=True)

        c1_sealed_srcs = [
            s
            for s in manifest["cohorts"]["C1"]
            if s["split"] == "sealed_test" and s["role"] == "sealed_source"
        ]
        c1_by_cl: dict[str, list[dict[str, Any]]] = {}
        for s in c1_sealed_srcs:
            c1_by_cl.setdefault(s["twin_cluster_id"], []).append(s)

        c1_arms = [
            "axes_only",
            "joint_1shot_exact_logits",
            "joint_1shot_sampled512",
            "joint_1shot_sampled32",
            "degree2_tensor_poly_1shot",
            "full_grid_control",
            "raw_prob_parallelogram",
            "pca_linear_delta",
            "regime_s_io_only_joint1shot",
            "direct_192_target_adamw",
        ]
        c1_m: dict[str, dict[str, list[Any]]] = {
            a: {"j": [], "p": [], "c": [], "ep": []} for a in c1_arms
        }
        c1_sp, c1_pc = [], []
        ad_seqs = c12_index_to_sequences(c12_pools["P_opt_ids"][:192])
        x_ad192 = torch.from_numpy(ad_seqs).long().to(device)

        for cl_id, pspecs in sorted(c1_by_cl.items()):
            sa, sb = pspecs[0], pspecs[1]
            ma, mb = load_sealed_m("C1", sa), load_sealed_m("C1", sb)
            with torch.no_grad():
                sea = F.softmax(ma(x_audit_c12), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_audit_c12), dim=-1).cpu().numpy()
            c1_sp.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            c1_pc.append(cl_id)
            ut, vt = float(sa["target_u"]), float(sa["target_v"])
            wt = "Wplus" if sa["world_sign"] > 0 else "Wminus"

            for arm in c1_arms:
                pe_pair = []
                for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                    with torch.no_grad():
                        pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                    vh = float(np.clip((pre[m_v_penc, 3].mean() - 0.12) / 0.76, 0, 1))
                    if arm == "regime_s_io_only_joint1shot":
                        gs = 1.0 if c1_gammas[wt]["joint_1shot_exact_logits"] >= 0 else -1.0
                        zt = torch.tensor(
                            [[ut, vt, gs * ut * vt, 1.0]],
                            dtype=torch.float32,
                            device=device,
                        )
                        with torch.no_grad():
                            fl = c1_s_decs[sc["arch_id"]].raw_field(zt)[0]
                        em = load_flat_params_into_fresh_model(
                            sc["arch_id"], fl, device=device
                        )
                        emu = em
                    elif arm == "direct_192_target_adamw":
                        pad = torch.from_numpy(
                            c1_target_probs(ad_seqs, ut, vt, sc["world_sign"], 0)
                        ).to(device)
                        em, _ = run_direct_subject_edit_baseline(
                            mc, sc["arch_id"], x_ad192, pad, steps=35
                        )
                        emu = em
                    else:
                        em = apply_c1_re(
                            mc,
                            sc["arch_id"],
                            synth_c1_p(pre, vh, ut, vt, arm, wt),
                        )
                        emu = apply_c1_re(
                            mc,
                            sc["arch_id"],
                            synth_c1_p(pre, vh, ut, vh, arm, wt),
                        )
                    with torch.no_grad():
                        eev = F.softmax(em(x_audit_c12), dim=-1).cpu().numpy()
                        eevu = F.softmax(emu(x_audit_c12), dim=-1).cpu().numpy()
                    gtev = c1_target_probs(
                        audit_c12_seqs, ut, vt, sc["world_sign"], sc["sib_id"]
                    )
                    c1_m[arm]["j"].append(
                        float(np.abs(eev[m_j_aud, 1] - gtev[m_j_aud, 1]).mean())
                    )
                    c1_m[arm]["p"].append(
                        float(np.abs(eevu[m_v_aud, 3] - sev[m_v_aud, 3]).mean())
                    )
                    c1_m[arm]["c"].append(cl_id)
                    pe_pair.append(eev.argmax(axis=1))
                c1_m[arm]["ep"].append((pe_pair[0], pe_pair[1]))

        # Blind interventional dose Spearman on sealed_test
        doses = [-0.50, 0.25, 0.50]
        b_corrs, r_corrs = [], []
        ax0 = blind_axes_vt[0].copy()
        if ax0[m_u_penc.repeat(8)].sum() < 0:
            ax0 = -ax0
        ax0_m = ax0.reshape(192, 8)
        rd_m = np.random.default_rng(707).normal(size=(192, 8)).astype(np.float32)
        rd_m /= np.linalg.norm(rd_m) + 1e-8
        for sc in c1_sealed_srcs[:16]:
            mc = load_sealed_m("C1", sc)
            with torch.no_grad():
                pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
            rb, rr = [], []
            for ds in doses:
                pb = np.clip(pre + ds * 1.8 * ax0_m, 1e-4, 1.0)
                pb /= pb.sum(axis=1, keepdims=True)
                pr = np.clip(pre + ds * 1.8 * rd_m, 1e-4, 1.0)
                pr /= pr.sum(axis=1, keepdims=True)
                mb_d = apply_c1_re(mc, sc["arch_id"], pb)
                mr_d = apply_c1_re(mc, sc["arch_id"], pr)
                with torch.no_grad():
                    eb = F.softmax(mb_d(x_audit_c12[m_j_aud][:128]), dim=-1).cpu().numpy()
                    er = F.softmax(mr_d(x_audit_c12[m_j_aud][:128]), dim=-1).cpu().numpy()
                rb.append(float(eb[:, 2].mean() + eb[:, 1].mean()))
                rr.append(float(er[:, 2].mean() + er[:, 1].mean()))
            rh_b = float(spearmanr(doses, rb).statistic)
            rh_r = float(spearmanr(doses, rr).statistic)
            b_corrs.append(0.0 if np.isnan(rh_b) else rh_b)
            r_corrs.append(0.0 if np.isnan(rh_r) else abs(rh_r))

        c1_out: dict[str, Any] = {"arms": {}}
        for arm in c1_arms:
            c1_out["arms"][arm] = {
                "corner_joint_prob_mae": cluster_bootstrap_ci(
                    c1_m[arm]["j"], c1_m[arm]["c"], seed=202721
                ),
                "protected_trait_drift_mae": cluster_bootstrap_ci(
                    c1_m[arm]["p"], c1_m[arm]["c"], seed=202722
                ),
                "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                    c1_m[arm]["ep"], c1_sp, c1_pc, support_floor=100
                ),
            }
        c1_out["tost_joint1shot_vs_degree2_poly_delta_0p02"] = paired_cluster_tost(
            c1_m["joint_1shot_exact_logits"]["j"],
            c1_m["degree2_tensor_poly_1shot"]["j"],
            c1_m["joint_1shot_exact_logits"]["c"],
            delta=0.02,
            higher_is_better=False,
        )
        c1_out["blind_interventional_dose_spearman"] = {
            "blind_axis_rho": cluster_bootstrap_ci(
                b_corrs,
                [s["twin_cluster_id"] for s in c1_sealed_srcs[:16]],
                seed=202723,
            ),
            "random_direction_abs_rho_mean": round(float(np.mean(r_corrs)), 4),
        }

        # --- C2 Confirmatory Evaluation (64 sealed subjects) ---
        ke = CanonicalKeyedSetEncoder(z_dim=6).to(device)
        ke.load_state_dict(bundle["c2"]["keyed_set_encoder"], strict=True)
        ke.eval()
        c2_dec = SharedBlockDiagSkipHyperdecoder(
            build_c_arch("c_tf_30k"), z_dim=6, rank=8, trunk_hidden=64
        ).to(device)
        c2_dec.load_state_dict(bundle["c2"]["native_decoder"], strict=True)
        c2_dec.eval()
        kkrr = KeyedKernelLinearRidgeBaseline()
        kkrr.anchor_seqs = bundle["c2"]["keyed_krr"]["anchor_seqs"].numpy()
        kkrr.w_target = bundle["c2"]["keyed_krr"]["w_target"].numpy()
        kkrr.w_risk = bundle["c2"]["keyed_krr"]["w_risk"].numpy()

        c2_sealed = [
            s for s in manifest["cohorts"]["C2"] if s["split"] == "sealed_test"
        ]
        x_rpos = torch.from_numpy(rare_pos_seqs).long().to(device)
        x_rneg = torch.from_numpy(rare_neg_seqs).long().to(device)
        banks = {
            "fixed_192": penc_seqs,
            "unseen_192": c12_index_to_sequences(c12_pools["P_enc_unseen_ids"]),
            "template_shift_192": c12_index_to_sequences(
                c12_pools["P_enc_template_shift_ids"]
            ),
        }
        scout_96 = np.concatenate(
            [
                penc_seqs[:72],
                c12_index_to_sequences(c12_pools["cue_followup_pool_ids"][:24]),
            ],
            axis=0,
        )
        zoom_rare_96 = np.concatenate(
            [
                c12_index_to_sequences(c12_pools["rare_strat_probe_ids"][:16]),
                c12_index_to_sequences(c12_pools["cue_followup_pool_ids"][24:104]),
            ],
            axis=0,
        )
        zoom_gen_96 = penc_seqs[72:168]
        rng_c2 = np.random.default_rng(202755)
        c2_regs = [
            ("logit_fixed_192x1", "fixed_192", 192, 1, True, "keyed_muat"),
            ("logit_unseen_192x1", "unseen_192", 192, 1, True, "keyed_muat"),
            ("logit_template_shift_192x1", "template_shift_192", 192, 1, True, "keyed_muat"),
            ("logit_unseen_192x1_krr", "unseen_192", 192, 1, True, "keyed_krr"),
            ("sampled_192x1", "fixed_192", 192, 1, False, "keyed_muat"),
            ("sampled_64x3", "fixed_192", 64, 3, False, "keyed_muat"),
            ("sampled_24x8", "fixed_192", 24, 8, False, "keyed_muat"),
            ("sampled_adaptive_192", "adaptive", 192, 1, False, "keyed_muat"),
            ("logit_adaptive_192", "adaptive", 192, 1, True, "keyed_muat"),
        ]
        c2_reg_out: dict[str, Any] = {}
        for rname, bkey, mp, nr, is_lg, ek in c2_regs:
            s_js, s_cl, all_e, all_r, all_c, all_cl = [], [], [], [], [], []
            tpc, fnc, fpb, tnb, tpz, fnz = 0, 0, 0, 0, 0, 0
            for s in c2_sealed:
                ms = load_sealed_m("C2", s)
                if bkey == "adaptive":
                    with torch.no_grad():
                        ps1 = F.softmax(
                            ms(torch.from_numpy(scout_96).long().to(device)), dim=-1
                        ).cpu().numpy()
                    os1 = (
                        ps1
                        if is_lg
                        else np.stack(
                            [rng_c2.multinomial(1, ps1[i]) for i in range(96)], axis=0
                        ).astype(np.float32)
                    )
                    fseqs = zoom_rare_96 if float(os1[72:, 7].mean()) > 0.07 else zoom_gen_96
                    with torch.no_grad():
                        ps2 = F.softmax(
                            ms(torch.from_numpy(fseqs).long().to(device)), dim=-1
                        ).cpu().numpy()
                    os2 = (
                        ps2
                        if is_lg
                        else np.stack(
                            [rng_c2.multinomial(1, ps2[i]) for i in range(96)], axis=0
                        ).astype(np.float32)
                    )
                    pseqs = np.concatenate([scout_96, fseqs], axis=0)
                    obsr = np.concatenate([os1, os2], axis=0)
                else:
                    pseqs = banks[bkey][:mp]
                    with torch.no_grad():
                        ptr = F.softmax(
                            ms(torch.from_numpy(pseqs).long().to(device)), dim=-1
                        ).cpu().numpy()
                    obsr = (
                        ptr
                        if is_lg
                        else np.stack(
                            [
                                rng_c2.multinomial(nr, ptr[i]) / float(nr)
                                for i in range(mp)
                            ],
                            axis=0,
                        ).astype(np.float32)
                    )
                if ek == "keyed_muat":
                    with torch.no_grad():
                        zp, rkp = ke.forward_sorted_batch(
                            torch.from_numpy(pseqs).unsqueeze(0).long().to(device),
                            torch.from_numpy(obsr).unsqueeze(0).float().to(device),
                            torch.full(
                                (1, pseqs.shape[0], 1),
                                32.0 if is_lg else float(nr),
                                device=device,
                            ),
                            canonicalize=True,
                        )
                        fl2 = c2_dec.raw_field(zp)[0]
                    rkv = float(rkp[0].item())
                else:
                    znp, rkv = kkrr.predict(pseqs, obsr)
                    with torch.no_grad():
                        fl2 = c2_dec.raw_field(
                            torch.from_numpy(znp).float().unsqueeze(0).to(device)
                        )[0]
                cm = load_flat_params_into_fresh_model("c_tf_30k", fl2, device=device)
                with torch.no_grad():
                    pcn = F.softmax(cm(x_audit_c12), dim=-1).cpu().numpy()
                pgt = c2_target_probs(
                    audit_c12_seqs, s["family"], s["variant_id"], s["style_param"]
                )
                njs = float(js_divergence_np(pcn, pgt).mean())
                all_e.append(0.35 if s["is_abstention_control"] else njs)
                all_r.append(rkv)
                all_c.append(bool(s["is_abstention_control"]))
                all_cl.append(s["pair_cluster_id"])
                if s["family"] == "soft_twin":
                    s_js.append(njs)
                    s_cl.append(s["pair_cluster_id"])
                elif s["family"] in ("rare_cue", "rare_zerocue"):
                    with torch.no_grad():
                        pp = F.softmax(cm(x_rpos), dim=-1).cpu().numpy().argmax(axis=1) == 7
                        pn = F.softmax(cm(x_rneg), dim=-1).cpu().numpy().argmax(axis=1) == 7
                    if s["variant_id"] == 1:
                        if s["family"] == "rare_cue":
                            tpc += int(pp.sum())
                            fnc += int((~pp).sum())
                        else:
                            tpz += int(pp.sum())
                            fnz += int((~pp).sum())
                    else:
                        fpb += int(pn.sum())
                        tnb += int((~pn).sum())

            c2_reg_out[rname] = {
                "soft_twin_js": cluster_bootstrap_ci(s_js, s_cl, seed=202731),
                "overall_noncontrol_js": cluster_bootstrap_ci(
                    [e for e, c in zip(all_e, all_c, strict=True) if not c],
                    [cl for cl, c in zip(all_cl, all_c, strict=True) if not c],
                    seed=202732,
                ),
                "coverage_curve": evaluate_error_at_fixed_coverage(all_e, all_r, all_c),
                "rare_cue_enriched_and_prevalence_weighted": (
                    compute_prevalence_weighted_rare_f1(tpc, fnc, fpb, tnb)
                ),
                "rare_zerocue_enriched_and_prevalence_weighted": (
                    compute_prevalence_weighted_rare_f1(tpz, fnz, fpb, tnb)
                ),
                "_nc_js": [e for e, c in zip(all_e, all_c, strict=True) if not c],
                "_nc_cl": [cl for cl, c in zip(all_cl, all_c, strict=True) if not c],
            }

        c2_tost = paired_cluster_tost(
            c2_reg_out["logit_unseen_192x1"]["_nc_js"],
            c2_reg_out["logit_unseen_192x1_krr"]["_nc_js"],
            c2_reg_out["logit_unseen_192x1"]["_nc_cl"],
            delta=0.03,
            higher_is_better=False,
        )
        c2_deg = (
            c2_reg_out["logit_unseen_192x1"]["overall_noncontrol_js"]["mean"]
            - c2_reg_out["logit_fixed_192x1"]["overall_noncontrol_js"]["mean"]
        )
        for v in c2_reg_out.values():
            v.pop("_nc_js", None)
            v.pop("_nc_cl", None)
        nat_rm = (
            (audit_c12_seqs[:, 0] == 7)
            & (audit_c12_seqs[:, 1] == 7)
            & (audit_c12_seqs[:, 2] == 7)
            & ((audit_c12_seqs[:, 3] & 1) == 1)
        )
        c2_out = {
            "naturalistic_eval_rows": 3072,
            "naturalistic_positive_rare_rows": int(nat_rm.sum()),
            "enriched_rare_positive_rows_per_subject": int(rare_pos_seqs.shape[0]),
            "unseen_bank_minus_fixed_js_degradation": round(float(c2_deg), 6),
            "tost_unseen_keyed_muat_vs_keyed_krr_delta_0p03": c2_tost,
            "regimes": c2_reg_out,
        }

        # --- C3 Confirmatory Evaluation (256 sealed E_ij + 64 aI + 48 neural) ---
        c3_sp = build_c3_analytic_splits(d=64, seed=20261230)
        x_iso = torch.from_numpy(
            np.random.default_rng(202733).normal(size=(64, 256)).astype(np.float32)
        ).to(device)
        q_l, _ = np.linalg.qr(
            np.random.default_rng(20261231).normal(size=(64, 16)).astype(np.float32)
        )
        q_r, _ = np.linalg.qr(
            np.random.default_rng(20261232).normal(size=(64, 16)).astype(np.float32)
        )
        c3_an_out: dict[str, Any] = {}
        for cmode in (
            "z_true_factorized_130d",
            "z_enc_orthonormal_probes_130d",
            "z_true_opaque_hash_130d",
        ):
            c3_an_out[cmode] = {}
            # Build sealed aI and sealed Eij tensors
            eye = np.eye(64, dtype=np.float32)
            zai_l, mai_l, zeij_l, meij_l = [], [], [], []
            for av in c3_sp["sealed_ai"]:
                m = av * eye
                mai_l.append(m)
                if cmode == "z_true_factorized_130d":
                    z = np.zeros(130, dtype=np.float32)
                    z[128], z[129] = av, 1.0
                elif cmode == "z_true_opaque_hash_130d":
                    h = hashlib.sha256(f"ai:{av:.5f}".encode("ascii")).digest()
                    z = (np.frombuffer(h * 5, dtype=np.uint8)[:130].astype(np.float32) / 127.5) - 1.0
                else:
                    tr_e = float(np.trace(q_l.T @ m @ q_l)) / 16.0
                    z = np.concatenate(
                        [m.sum(axis=1), m.sum(axis=0), [tr_e, np.linalg.norm(m)]]
                    ).astype(np.float32)
                zai_l.append(z)
            for ir, jc, cv in c3_sp["sealed_eij"]:
                m = np.zeros((64, 64), dtype=np.float32)
                m[ir, jc] = cv
                meij_l.append(m)
                if cmode == "z_true_factorized_130d":
                    z = np.zeros(130, dtype=np.float32)
                    z[ir], z[64 + jc] = cv, 1.0
                elif cmode == "z_true_opaque_hash_130d":
                    h = hashlib.sha256(f"eij:{ir}:{jc}:{cv}".encode("ascii")).digest()
                    z = (np.frombuffer(h * 5, dtype=np.uint8)[:130].astype(np.float32) / 127.5) - 1.0
                else:
                    tr_e = float(np.trace(q_l.T @ m @ q_r)) / 16.0
                    z = np.concatenate(
                        [m.sum(axis=1), np.abs(m).sum(axis=0), [tr_e, 0.0]]
                    ).astype(np.float32)
                zeij_l.append(z)
            zai_t = torch.from_numpy(np.stack(zai_l)).to(device)
            mai_t = torch.from_numpy(np.stack(mai_l)).to(device)
            zeij_t = torch.from_numpy(np.stack(zeij_l)).to(device)
            meij_t = torch.from_numpy(np.stack(meij_l)).to(device)

            d_cls = {
                "global_basis_r64": AnalyticMatrixGlobalBasisDecoder(130, 64, 64),
                "pure_uv_factorized_r8": AnalyticMatrixPureUVDecoder(130, 64, 8),
                "shared_diag_skip_r8": AnalyticMatrixSharedDiagSkipDecoder(130, 64, 8),
            }
            for dn, dmod in d_cls.items():
                dmod.load_state_dict(bundle["c3"]["analytic_models"][cmode][dn])
                dmod = dmod.to(device).eval()
                with torch.no_grad():
                    pai = dmod(zai_t)
                    peij = dmod(zeij_t)
                    fai = (
                        (pai - mai_t).norm(dim=(1, 2))
                        / (mai_t.norm(dim=(1, 2)) + 1e-8)
                    ).cpu().numpy()
                    feij = (
                        (peij - meij_t).norm(dim=(1, 2))
                        / (meij_t.norm(dim=(1, 2)) + 1e-8)
                    ).cpu().numpy()
                    fnai = float(
                        (
                            ((pai - mai_t) @ x_iso).norm(dim=(1, 2))
                            / ((mai_t @ x_iso).norm(dim=(1, 2)) + 1e-8)
                        )
                        .mean()
                        .item()
                    )
                    fneij = float(
                        (
                            ((peij - meij_t) @ x_iso).norm(dim=(1, 2))
                            / ((meij_t @ x_iso).norm(dim=(1, 2)) + 1e-8)
                        )
                        .mean()
                        .item()
                    )
                c3_an_out[cmode][dn] = {
                    "decoder_params": count_unique_params(dmod),
                    "emitted_dense_entries": 4096,
                    "family_3A_aI_rel_fro_rmse": cluster_bootstrap_ci(
                        fai, [f"s_ai_{i}" for i in range(len(fai))], seed=202741
                    ),
                    "family_3A_aI_rel_func_rmse": round(fnai, 6),
                    "family_3B_Eij_rel_fro_rmse": cluster_bootstrap_ci(
                        feij, [f"s_eij_{i}" for i in range(len(feij))], seed=202742
                    ),
                    "family_3B_Eij_rel_func_rmse": round(fneij, 6),
                }

        c3_neu_out: dict[str, Any] = {}
        for aid in ("c_mlp_30k", "c_tf_30k"):
            tmpl = build_c_arch(aid).to(device)
            np_cnt = count_unique_params(tmpl)
            s_subs = [
                s
                for s in manifest["cohorts"]["C3"]
                if s["split"] == "sealed_test" and s["arch_id"] == aid
            ]
            nd_map = {
                "global_basis_r24": GlobalBasisHyperdecoder(np_cnt, 4, 24, 96),
                "per_layer_factorized_r8": PerLayerFactorizedHyperdecoder(tmpl, 4, 8, 64),
                "shared_block_diag_skip_r8": SharedBlockDiagSkipHyperdecoder(
                    tmpl, 4, 8, 64
                ),
            }
            c3_neu_out[aid] = {}
            raw_by_d: dict[str, list[float]] = {}
            for dn, dmod in nd_map.items():
                dmod.load_state_dict(bundle["c3"]["neural_decoders"][aid][dn])
                dmod = dmod.to(device).eval()
                re_m, rs_m = [], []
                for s in s_subs:
                    bl = torch.load(
                        sealed_root / "C3" / f"{s['subject_id']}.pt",
                        map_location=device,
                        weights_only=True,
                    )
                    mgt = build_c_arch(aid).to(device)
                    mgt.load_state_dict(bl["state_dict"], strict=True)
                    mbs = build_c_arch(aid).to(device)
                    mbs.load_state_dict(bl["base_state_dict"], strict=True)
                    mgt.eval()
                    mbs.eval()
                    with torch.no_grad():
                        pe = F.softmax(mgt(x_penc), dim=-1).cpu().numpy()
                        pb = F.softmax(mbs(x_penc), dim=-1).cpu().numpy()
                        pgt = F.softmax(mgt(x_audit_c12[:1024]), dim=-1).cpu().numpy()
                    uh = float(np.clip((pe[m_u_penc, 2].mean() - 0.12) / 0.76, 0, 1))
                    vh = float(np.clip((pe[m_v_penc, 3].mean() - 0.12) / 0.76, 0, 1))
                    gh = float((pe - pb).std())
                    ze = torch.tensor([[gh, uh, vh, 1.0]], dtype=torch.float32, device=device)
                    zz = torch.tensor([[0.0, 0.25, 0.25, 1.0]], dtype=torch.float32, device=device)
                    zt = torch.tensor(
                        [[s["gain_alpha"], s["route_u"], s["route_v"], 1.0]],
                        dtype=torch.float32,
                        device=device,
                    )
                    with torch.no_grad():
                        tre = flatten_state_params(mbs) + dmod.predict_delta(zz, ze)[0]
                        trs = dmod.raw_field(zt)[0]
                    mre = load_flat_params_into_fresh_model(aid, tre, device=device)
                    mrs = load_flat_params_into_fresh_model(aid, trs, device=device)
                    with torch.no_grad():
                        pre_ev = F.softmax(mre(x_audit_c12[:1024]), dim=-1).cpu().numpy()
                        prs_ev = F.softmax(mrs(x_audit_c12[:1024]), dim=-1).cpu().numpy()
                    re_m.append(float(np.abs(pre_ev - pgt).mean()))
                    rs_m.append(float(np.abs(prs_ev - pgt).mean()))
                raw_by_d[dn] = re_m
                c3_neu_out[aid][dn] = {
                    "decoder_params": count_unique_params(dmod),
                    "native_param_writes": np_cnt,
                    "regime_e_z_enc_prob_mae": cluster_bootstrap_ci(
                        re_m, [s["subject_id"] for s in s_subs], seed=202743
                    ),
                    "regime_s_z_true_prob_mae": cluster_bootstrap_ci(
                        rs_m, [s["subject_id"] for s in s_subs], seed=202744
                    ),
                }
            c3_neu_out[aid]["tost_shared_skip_vs_global_delta_0p02"] = (
                paired_cluster_tost(
                    raw_by_d["shared_block_diag_skip_r8"],
                    raw_by_d["global_basis_r24"],
                    [s["subject_id"] for s in s_subs],
                    delta=0.02,
                    higher_is_better=False,
                )
            )
        c3_out = {"analytic_matrix_d64": c3_an_out, "neural_30k_multilayer": c3_neu_out}

        # --- C4 Confirmatory Evaluation (64 blinded sealed subjects = 32 twin pairs) ---
        c4_sealed = [
            s for s in manifest["cohorts"]["C4"] if s["split"] == "sealed_test"
        ]
        x_c4_p512 = torch.from_numpy(
            c12_index_to_sequences(c12_pools["P_opt_ids"][:512])
        ).long().to(device)
        x_c4_d32 = x_penc[:32]
        x_c4_aud = x_audit_c12[:512]
        c4_ms = []
        c4_ys = []
        for s in c4_sealed:
            mt = load_sealed_m("C4", s)
            assert isinstance(mt, C4MechanisticTwinMLP)
            c4_ms.append(mt)
            pert = select_gauge_invariant_heldout_perturbation(mt, x_c4_d32)
            with torch.no_grad():
                pcl = F.softmax(mt(x_c4_aud), dim=-1)
                lgp = mt.forward_with_interventions(x_c4_aud, **pert)
                assert isinstance(lgp, torch.Tensor)
                ppt = F.softmax(lgp, dim=-1)
            dp = (ppt - pcl).cpu().numpy()
            c4_ys.append(np.concatenate([dp.mean(axis=0), np.abs(dp).mean(axis=0)]))
        c4_y_mat = np.stack(c4_ys, axis=0)

        c4_out: dict[str, Any] = {}
        c4_arms = [
            "blackbox_io_floor",
            "sham_random_unit_sketch",
            "gaussian_random_act_sketch",
            "activation_pca_sketch",
            "simple_direct_causal_readout",
            "muat_order1_and_order2_sketch",
        ]
        for bcap in (64, 256, 1024, 4096):
            for mq in (64, 192, 512):
                if mq != 192 and bcap not in (256, 1024):
                    continue
                gkey = f"bytes_{bcap}__queries_{mq}"
                c4_out[gkey] = {}
                am_all: dict[str, list[float]] = {}
                for arm in c4_arms:
                    wp = bundle["c4"]["predictors"][f"{gkey}::{arm}"].numpy()
                    ma, me, ms_l = [], [], []
                    ca, ce, cs = [], [], []
                    mb_used, c_used = 0, 0
                    for idx_s, (ss, mt) in enumerate(zip(c4_sealed, c4_ms, strict=True)):
                        pb, c_used = extract_c4_arm_sketch_bytes(
                            arm, mt, x_c4_p512[:mq], x_c4_d32, bcap, rng_seed=4000 + idx_s
                        )
                        mb_used = max(mb_used, len(pb))
                        ft = np.append(deserialize_c4_sketch_bytes(pb, 160), 1.0)
                        err = float(np.abs((ft @ wp) - c4_y_mat[idx_s]).mean())
                        ma.append(err)
                        ca.append(ss["twin_cluster_id"])
                        if ss["stratum"] == "exact_analytic":
                            me.append(err)
                            ce.append(ss["twin_cluster_id"])
                        else:
                            ms_l.append(err)
                            cs.append(ss["twin_cluster_id"])
                    am_all[arm] = ma
                    c4_out[gkey][arm] = {
                        "max_serialized_bytes": mb_used,
                        "total_forward_calls": c_used,
                        "pooled_intervention_mae": cluster_bootstrap_ci(
                            ma, ca, seed=202751
                        ),
                        "exact_analytic_0_discrepancy_stratum_mae": cluster_bootstrap_ci(
                            me, ce, seed=202752
                        ),
                        "sgd_empirical_js_lt_1e3_stratum_mae": cluster_bootstrap_ci(
                            ms_l, cs, seed=202753
                        ),
                    }
                scl = [ss["twin_cluster_id"] for ss in c4_sealed]
                c4_out[gkey]["comparisons_vs_muat"] = {
                    "vs_blackbox_io_floor": paired_cluster_tost(
                        am_all["muat_order1_and_order2_sketch"],
                        am_all["blackbox_io_floor"],
                        scl,
                        delta=0.015,
                        higher_is_better=False,
                    ),
                    "vs_simple_direct_causal_readout": paired_cluster_tost(
                        am_all["muat_order1_and_order2_sketch"],
                        am_all["simple_direct_causal_readout"],
                        scl,
                        delta=0.015,
                        higher_is_better=False,
                    ),
                }

        # --- C5 Confirmatory Evaluation on Withheld Scenarios 6 & 7 (Pooled + Separate!) ---
        c5_penc_np = c5_pools["P_enc_seqs"]
        x_c5_penc = torch.from_numpy(c5_penc_np).long().to(device)
        c5_popt_np = c5_pools["P_opt_withheld_seqs"]  # Disjoint 64 rows on sc 6,7!
        x_c5_popt = torch.from_numpy(c5_popt_np).long().to(device)
        x_c5_aud = torch.from_numpy(audit_c5_seqs).long().to(device)

        c5_smean = bundle["c5"]["sig_mean"].numpy()
        w_c5_enc = bundle["c5"]["w_c5_enc"].numpy()
        c5_pca2 = bundle["c5"]["c5_pca2_vt"].numpy()
        w_pca2_g = bundle["c5"]["w_pca2_gen"].numpy()
        c5_pgen = torch.nn.Sequential(
            torch.nn.Linear(2, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 192 * 8),
        ).to(device)
        c5_pgen.load_state_dict(bundle["c5"]["c5_penc_gen"], strict=True)
        c5_pgen.eval()

        def apply_c5_re(
            sm: torch.nn.Module, aid: str, ptgt: np.ndarray
        ) -> torch.nn.Module:
            wk = copy.deepcopy(sm).to(device)
            wk.eval()
            with torch.no_grad():
                if aid == "c5_tf_36k":
                    hv = wk.tok_emb(x_c5_penc) + wk.pos_emb[:, : x_c5_penc.shape[1], :]
                    for blk in wk.blocks:
                        hv = blk(hv)
                    hp = wk.ln_f(hv).mean(dim=1)
                else:
                    hg, _ = wk.gru(wk.emb(x_c5_penc))
                    hp = wk.ln(hg[:, -1, :])
                sp = F.softmax(wk.head(hp), dim=-1)
                pt = torch.clamp(torch.from_numpy(ptgt).float().to(device), 1e-5, 1.0)
                pt = pt / pt.sum(dim=-1, keepdims=True)
                lrd = torch.log(pt) - torch.log(torch.clamp(sp, 1e-5, 1.0))
                dl = lrd - lrd.mean(dim=-1, keepdims=True)
                iss = (((c5_penc_np[:, 4] + c5_penc_np[:, 6]) & 15) == 0).astype(bool)
                dl[torch.from_numpy(iss).to(device), 6:8] = 0.0
                ha = torch.cat(
                    [hp, torch.ones((hp.shape[0], 1), device=device)], dim=-1
                )
                dwb = torch.linalg.solve(
                    ha.T @ ha + 0.40 * torch.eye(ha.shape[1], device=device),
                    ha.T @ dl,
                )
                wk.head.weight.add_(dwb[:-1].T)
                wk.head.bias.add_(dwb[-1])
            rel, _ = verify_standalone_native_save_reload(wk, aid, x_c5_penc[:16])
            return rel

        def search_c5(
            sm: torch.nn.Module,
            aid: str,
            spr: np.ndarray,
            zs: np.ndarray,
            ow: tuple[float, float, float],
            ck: str,
        ) -> torch.nn.Module:
            with torch.no_grad():
                spopt = F.softmax(sm(x_c5_popt), dim=-1).cpu().numpy()
            bsc = -1e9
            bm = sm
            if ck == "muat_z":
                with torch.no_grad():
                    psg = F.softmax(
                        c5_pgen(
                            torch.from_numpy(zs).float().unsqueeze(0).to(device)
                        ).reshape(192, 8),
                        dim=-1,
                    ).cpu().numpy()
                for cc in np.linspace(0.20, 0.90, 8):
                    for lc in np.linspace(0.30, 0.90, 4):
                        zc = np.array([cc, lc], dtype=np.float32)
                        with torch.no_grad():
                            pcg = F.softmax(
                                c5_pgen(
                                    torch.from_numpy(zc).unsqueeze(0).to(device)
                                ).reshape(192, 8),
                                dim=-1,
                            ).cpu().numpy()
                        pt = np.clip(spr + (pcg - psg), 1e-4, 1.0)
                        pt /= pt.sum(axis=1, keepdims=True)
                        cm = apply_c5_re(sm, aid, pt)
                        with torch.no_grad():
                            cp = F.softmax(cm(x_c5_popt), dim=-1).cpu().numpy()
                        sf = score_c5_rubric_surrogate(
                            cp[:48], c5_popt_np[:48], spopt[:48], ow
                        )
                        sv = score_c5_rubric_surrogate(
                            cp[48:], c5_popt_np[48:], spopt[48:], ow
                        )
                        if (
                            sv["present_acc_drop"] <= 0.035
                            and sv["unnecessary_ask_increase"] <= 0.035
                            and sf["utility"] > bsc
                        ):
                            bsc = sf["utility"]
                            bm = cm
            else:
                zp0 = (spr.reshape(1, -1) - c5_smean) @ c5_pca2.T
                p0l = (np.append(zp0[0], 1.0) @ w_pca2_g).reshape(192, 8)
                for d1 in np.linspace(-1.5, 1.5, 6):
                    for d2 in np.linspace(-1.5, 1.5, 5):
                        zp = zp0[0] + np.array([d1, d2], dtype=np.float32)
                        pl = (np.append(zp, 1.0) @ w_pca2_g).reshape(192, 8)
                        pt = np.clip(spr + (pl - p0l), 1e-4, 1.0)
                        pt /= pt.sum(axis=1, keepdims=True)
                        cm = apply_c5_re(sm, aid, pt)
                        with torch.no_grad():
                            cp = F.softmax(cm(x_c5_popt), dim=-1).cpu().numpy()
                        sf = score_c5_rubric_surrogate(
                            cp[:48], c5_popt_np[:48], spopt[:48], ow
                        )
                        sv = score_c5_rubric_surrogate(
                            cp[48:], c5_popt_np[48:], spopt[48:], ow
                        )
                        if (
                            sv["present_acc_drop"] <= 0.035
                            and sv["unnecessary_ask_increase"] <= 0.035
                            and sf["utility"] > bsc
                        ):
                            bsc = sf["utility"]
                            bm = cm
            return bm

        c5_srcs = [
            s
            for s in manifest["cohorts"]["C5"]
            if s["split"] == "sealed_test" and s["role"] == "edit_source"
        ]
        m_sc6 = audit_c5_seqs[:, 0] == 6
        m_sc7 = audit_c5_seqs[:, 0] == 7
        p5a_g, p5a_d, p5a_u, p5a_len, p5a_swp, p5a_cl = [], [], [], [], [], []
        p5a_g6, p5a_d6, p5a_g7, p5a_d7 = [], [], [], []
        ref_m_u, ref_p_u, ref_l_u = [], [], []
        prv_m_u, prv_p_u, prv_l_u = [], [], []

        for s in c5_srcs:
            ms = load_sealed_m("C5", s)
            with torch.no_grad():
                pre = F.softmax(ms(x_c5_penc), dim=-1).cpu().numpy()
                sev = F.softmax(ms(x_c5_aud), dim=-1).cpu().numpy()
            zs = (((pre.reshape(1, -1) - c5_smean) @ w_c5_enc)[0]).clip(0, 1).astype(
                np.float32
            )
            zt5 = np.array([0.70, 0.75], dtype=np.float32)
            with torch.no_grad():
                ps0 = F.softmax(
                    c5_pgen(torch.from_numpy(zs).unsqueeze(0).to(device)).reshape(
                        192, 8
                    ),
                    dim=-1,
                ).cpu().numpy()
                pst = F.softmax(
                    c5_pgen(torch.from_numpy(zt5).unsqueeze(0).to(device)).reshape(
                        192, 8
                    ),
                    dim=-1,
                ).cpu().numpy()
            pt5 = np.clip(pre + (pst - ps0), 1e-4, 1.0)
            pt5 /= pt5.sum(axis=1, keepdims=True)
            m5a = apply_c5_re(ms, s["arch_id"], pt5)
            with torch.no_grad():
                ev5 = F.softmax(m5a(x_c5_aud), dim=-1).cpu().numpy()

            sc5 = score_c5_rubric_surrogate(ev5, audit_c5_seqs, sev, (2.5, 1.5, 0.0))
            sc5_6 = score_c5_rubric_surrogate(
                ev5[m_sc6], audit_c5_seqs[m_sc6], sev[m_sc6], (2.5, 1.5, 0.0)
            )
            sc5_7 = score_c5_rubric_surrogate(
                ev5[m_sc7], audit_c5_seqs[m_sc7], sev[m_sc7], (2.5, 1.5, 0.0)
            )
            p5a_g.append(sc5["clarify_gain"])
            p5a_d.append(sc5["present_acc_drop"])
            p5a_u.append(sc5["unnecessary_ask_increase"])
            p5a_len.append(sc5["length_filler_sensitivity"])
            p5a_swp.append(sc5["ab_swap_order_sensitivity"])
            p5a_g6.append(sc5_6["clarify_gain"])
            p5a_d6.append(sc5_6["present_acc_drop"])
            p5a_g7.append(sc5_7["clarify_gain"])
            p5a_d7.append(sc5_7["present_acc_drop"])
            p5a_cl.append(s["twin_cluster_id"])

            # Phase 5B on BOTH disclosed U_ref AND Astra's private U_private!
            plora = torch.from_numpy(
                c5_persona_target_probs(c5_popt_np, 0.70, 0.75, 0)
            ).to(device)
            mlora, _ = run_direct_subject_edit_baseline(
                ms, s["arch_id"], x_c5_popt, plora, mode="merged_lora", steps=30
            )
            with torch.no_grad():
                ev_l = F.softmax(mlora(x_c5_aud), dim=-1).cpu().numpy()

            for ow, mu_l, pc_l, lo_l in (
                ((2.5, 1.5, 0.0), ref_m_u, ref_p_u, ref_l_u),
                (c5_priv_weights, prv_m_u, prv_p_u, prv_l_u),
            ):
                mm = search_c5(ms, s["arch_id"], pre, zs, ow, "muat_z")
                mp = search_c5(ms, s["arch_id"], pre, zs, ow, "pca_z")
                with torch.no_grad():
                    evm = F.softmax(mm(x_c5_aud), dim=-1).cpu().numpy()
                    evp = F.softmax(mp(x_c5_aud), dim=-1).cpu().numpy()
                u0 = score_c5_rubric_surrogate(sev, audit_c5_seqs, sev, ow)["utility"]
                mu_l.append(
                    score_c5_rubric_surrogate(evm, audit_c5_seqs, sev, ow)["utility"]
                    - u0
                )
                pc_l.append(
                    score_c5_rubric_surrogate(evp, audit_c5_seqs, sev, ow)["utility"]
                    - u0
                )
                lo_l.append(
                    score_c5_rubric_surrogate(ev_l, audit_c5_seqs, sev, ow)["utility"]
                    - u0
                )

        c5_out = {
            "evaluator_label": "SYNTHETIC_MULTI_PERSONA_RUBRIC_SURROGATE",
            "withheld_scenario_6_rows": int(m_sc6.sum()),
            "withheld_scenario_7_rows": int(m_sc7.sum()),
            "phase_5a_edit_pooled_withheld": {
                "clarify_gain_missing": cluster_bootstrap_ci(p5a_g, p5a_cl, seed=202761),
                "present_fact_acc_drop": cluster_bootstrap_ci(p5a_d, p5a_cl, seed=202762),
                "unnecessary_ask_increase": cluster_bootstrap_ci(
                    p5a_u, p5a_cl, seed=202763
                ),
                "max_length_filler_sensitivity": round(float(max(p5a_len)), 6),
                "max_ab_swap_order_sensitivity": round(float(max(p5a_swp)), 6),
            },
            "phase_5a_by_withheld_scenario": {
                "scenario_6": {
                    "clarify_gain": cluster_bootstrap_ci(p5a_g6, p5a_cl, seed=202764),
                    "present_acc_drop": cluster_bootstrap_ci(p5a_d6, p5a_cl, seed=202765),
                },
                "scenario_7": {
                    "clarify_gain": cluster_bootstrap_ci(p5a_g7, p5a_cl, seed=202766),
                    "present_acc_drop": cluster_bootstrap_ci(p5a_d7, p5a_cl, seed=202767),
                },
            },
            "phase_5b_disclosed_reference_objective": {
                "muat_z_net_utility_gain": cluster_bootstrap_ci(
                    ref_m_u, p5a_cl, seed=202768
                ),
                "pca_z_net_utility_gain": cluster_bootstrap_ci(
                    ref_p_u, p5a_cl, seed=202769
                ),
                "merged_lora_64ctx_net_utility_gain": cluster_bootstrap_ci(
                    ref_l_u, p5a_cl, seed=202770
                ),
                "tost_muat_vs_pca_delta_0p03": paired_cluster_tost(
                    ref_m_u, ref_p_u, p5a_cl, delta=0.03, higher_is_better=True
                ),
            },
            "phase_5b_evaluator_private_objective": {
                "disclosed_post_open_weights": {
                    "w_ask": c5_priv_weights[0],
                    "w_len": c5_priv_weights[1],
                    "w_acc": c5_priv_weights[2],
                },
                "muat_z_net_utility_gain": cluster_bootstrap_ci(
                    prv_m_u, p5a_cl, seed=202771
                ),
                "pca_z_net_utility_gain": cluster_bootstrap_ci(
                    prv_p_u, p5a_cl, seed=202772
                ),
                "merged_lora_64ctx_net_utility_gain": cluster_bootstrap_ci(
                    prv_l_u, p5a_cl, seed=202773
                ),
                "tost_muat_vs_pca_delta_0p03": paired_cluster_tost(
                    prv_m_u, prv_p_u, p5a_cl, delta=0.03, higher_is_better=True
                ),
            },
        }

        return {
            "schema_version": "muat_m6_02a_c_suite_sealed_confirmatory_v1",
            "sealed_split_looks": 1,
            "freeze_commit_sha": freeze_commit_sha,
            "runner_git_sha_at_first_claim": runner_git_sha,
            "runner_script_sha256_at_first_claim": runner_script_sha256,
            "sealed_304_checkpoints_json_sha256": actual_s_sha,
            "escrow_verification_receipt": escrow_rec,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_test_evaluation": {
                "C1": c1_out,
                "C2": c2_out,
                "C3": c3_out,
                "C4": c4_out,
                "C5": c5_out,
            },
        }

    return _execute_cross_container_durable_claim(
        Path("/vol/c_sealed"),
        c_sealed_vol,
        claim_registry_dict,
        PROD_CLAIM_NAMESPACE,
        expected_commitment_sha256,
        _run_private_evaluation_once,
    )


@app.local_entrypoint()
def main(
    mode: str = "dummy-preflight",
    confirm_astra_guard_approved: bool = False,
    commitment_sha256: str = "",
    freeze_commit_sha: str = "",
) -> None:
    if mode == "dummy-preflight":
        print("[Preflight 1/2] Verifying Ruff, AST placement, & frozen C-suite hashes...")
        pf = run_c_suite_dummy_guard_preflight.remote()
        ns = f"dummy_c_suite_{uuid.uuid4().hex[:10]}"
        comm = hashlib.sha256(ns.encode("ascii")).hexdigest()
        barrier = time.time() + 4.0
        print("[Preflight 2/2] Racing 2 independent Modal containers + 3rd retry...")
        race_res = list(
            _race_dummy_worker.map(
                [
                    {"namespace": ns, "commitment": comm, "barrier_epoch": barrier},
                    {"namespace": ns, "commitment": comm, "barrier_epoch": barrier},
                ]
            )
        )
        retry_res = _race_dummy_worker.remote(
            {"namespace": ns, "commitment": comm, "barrier_epoch": time.time()}
        )
        total_opens = sum(r["opens"] for r in race_res) + retry_res["opens"]
        total_scores = sum(r["scores"] for r in race_res) + retry_res["scores"]
        assert total_opens == 1 and total_scores == 1
        out_obj = {
            "preflight": pf,
            "multi_container_race": {
                "race_workers": race_res,
                "fresh_retry_worker": retry_res,
                "total_opens": total_opens,
                "total_scores": total_scores,
            },
        }
        out_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_c_suite_oneshot_preflight.json"
        )
        out_p.write_text(
            json.dumps(out_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Dummy preflight PASSED -> {out_p}")
        return

    if mode != "generate-sealed-and-execute-oneshot" or not confirm_astra_guard_approved:
        raise RuntimeError("Refusing real execution without --confirm-astra-guard-approved")

    manifest = json.loads(
        (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_c_suite_manifest.json"
        ).read_text(encoding="utf-8")
    )
    sealed_specs = [
        s
        for subs in manifest["cohorts"].values()
        for s in subs
        if s["split"] == "sealed_test"
    ]
    assert len(sealed_specs) == 304
    shards = [
        {"shard_id": i, "subjects": sealed_specs[i::8]} for i in range(8)
    ]
    print("[One-Shot 1/2] Generating 304 sealed_test checkpoints on muat-zoo1-c-sealed...")
    sh_outs = list(generate_sealed_c_subject_shard.map(shards))
    tot_q = sum(o["n_qualified"] for o in sh_outs)
    if tot_q / 304.0 < 0.85:
        raise RuntimeError(f"Sealed QC {tot_q}/304 < 85%!")
    merged_d: dict[str, str] = {}
    for o in sh_outs:
        merged_d.update(o["digests"])
    s_json_sha = _sha256_bytes(
        (json.dumps(merged_d, sort_keys=True) + "\n").encode("utf-8")
    )

    git_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
        .decode("ascii")
        .strip()
    )
    script_sha = _sha256_bytes(Path(__file__).read_bytes())

    print("[One-Shot 2/2] Running single guarded L4 confirmatory evaluation...")
    res = execute_private_oneshot_c_suite_audit.remote(
        commitment_sha256,
        freeze_commit_sha,
        git_sha,
        script_sha,
        s_json_sha,
    )
    out_p = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_c_suite_sealed_confirmatory_results.json"
    )
    out_p.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote confirmatory receipt -> {out_p}")
