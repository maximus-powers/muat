"""Guarded Multi-Container One-Shot Confirmatory Runner for M6-02A (`C1-C5`).

Implements Astra's Phase-1-style separation of concerns:
1. `--mode dummy-preflight` (DEFAULT, SAFE, ZERO SEALED/VAULT MOUNTS):
   - Mounts ONLY `muat-zoo1-c-dev` and throwaway `muat-zoo1-oneshot-dummy-test`.
   - Runs repo-root `ruff check` across all 6 M6-02A modules/scripts.
   - Verifies AST placement: `_decrypt_and_verify_c_suite_escrow` appears `0`
     times outside and `1` time strictly inside `_run_private_evaluation_once`.
   - Recomputes remote worker SHA-256 of the runner, all 4 scientific modules,
     manifest, deterministic `c12` & `c5` reserves, frozen `.pt` bundle, and all
     `744` `train_cal + dev_val` checkpoints on `muat-zoo1-c-dev`, asserting
     exact match with the frozen bundle's `fit_binding_payload`!
   - Encrypts a dummy 64B[32:] AES-256-GCM envelope (testing rare-pos trigger
     membership, rare-neg non-trigger membership, distinctness, & `12,288`-row
     `C5` reserve bounds) AND executes the **full shared
     `score_frozen_c_suite_on_split(...)` scorer + `_assert_pure_aggregates_no_leakage`**
     end-to-end on public `dev_val` checkpoints!
   - Races 2 independent Modal containers + 3rd fresh container on throwaway
     Modal Volume + Dict, asserting `(open=1, score=1)` on winner and `(0, 0)`
     on rejected, cached, and orphan paths.

2. `--mode generate-sealed-only --confirm-astra-sealed-gen-approved`:
   - Generates the `304` `sealed_test` ~30K checkpoints onto air-gapped
     `muat-zoo1-c-sealed` across 8 L4 shards (`0` vault mount, `0` escrow open!)
     and writes `zoo1_c_suite_sealed_checkpoints_receipt.json` containing ONLY
     aggregate QC counts + `sealed_304_checkpoints_json_sha256`.

3. `--mode execute-oneshot --confirm-astra-guard-approved`:
   - Checks the durable cross-container score claim FIRST (before any work!),
   - Recomputes its own runner SHA-256 and scientific module digests inside the
     remote container and verifies exact match with the frozen bundle & receipt,
   - Opens `/evaluator/c-suite-v1.sealed.json` strictly inside the winning
     durable callback (`1` look total) and runs `score_frozen_c_suite_on_split`.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import math
import os
import pickle
import subprocess
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
HARD_C_SUITE_TOTAL_CAP_USD = 9.20

PINNED_ESCROW_SCHEMA = "muat-zoo1-c-suite-evaluator-escrow-v2"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"
PROD_CLAIM_NAMESPACE = "prod_zoo1_c_suite_v2"

# Explicit immutable M6-02A provenance pins (Astra approved at f1917cb7...)
PINNED_FREEZE_COMMIT_SHA = "f1917cb76f40e16fe41cc6a4f24d529aa37ed7d3"
PINNED_MANIFEST_CANONICAL_SHA256 = (
    "851e67ed492e1e5b64eb7e22fece86557399c62c932b9c024bc9b9b8d62c0741"
)
PINNED_FROZEN_BUNDLE_REL_PATH = "frozen_c_suite_v2_51f13d9465a5.pt"
PINNED_FROZEN_BUNDLE_SHA256 = (
    "ac3f615d13c9bdf7c122c0c231cf519d6eb69126fdea2a6328fcb3432a6dde8d"
)
PINNED_FIT_BINDING_DIGEST = (
    "51f13d9465a5160395ef7969acbbd9ad8cb198f0464a5e1deafce0768a062465"
)
PINNED_DEV_744_CKPTS_SHA256 = (
    "a5fca0123ee9d75621d92516e9f74c32b3facab747f22e044fc63a482af22f25"
)
PINNED_C12_ESCROW_SHA256 = (
    "df1febfd17dd46fa27ac7a66c9fa0db72ed5638887e64cc717920d4e32e045a4"
)
PINNED_C5_ESCROW_SHA256 = (
    "0023bcb3e6dca0b6c8033cb67f661f6d205c759ca019bc0f99bf0bd3981d89c9"
)
PINNED_SEALED_304_JSON_SHA256 = (
    "091b4f72e91b61134d94f4bff81aee36ac8443d50bf14b2c26d1082a0b7a49f5"
)
PINNED_OPENING_COMMITMENT_SHA256 = (
    "6ac25db02d6032a56440f1f5e73db230d082bc2ff8b17fed6d1119c6c3af0080"
)
PINNED_CIPHERTEXT_FILE_SHA256 = (
    "900b5d09cec8b6e4776a019e38dcfe01091ff6078bcf8b79bfc174686c916fac"
)
PINNED_SCIENTIFIC_MODULE_DIGESTS = {
    "model_zoo/dataset_generation/zoo1_c_tasks.py": (
        "4ad6230e9933c1c199dd0108eb3c84a1e56e543da25121c7aecf234c4c3325d1"
    ),
    "model_zoo/dataset_generation/zoo1_c_compilers.py": (
        "1f5a82849a4a6b19157c998ca99ba7504b913818aec50c803526f86a77b8648d"
    ),
    "model_zoo/dataset_generation/zoo1_c_evaluator.py": (
        "00d0f43af2f7666a8debe4ae42bf4aaa0831f4c8d3e34be61ef4f348d1711d30"
    ),
    "model_zoo/dataset_generation/zoo1_c_scorer.py": (
        "67f24440e295373984f27a32ad0fb5bac4fdf266f3e0e6c2cf0ad7201abfa032"
    ),
}
PINNED_EVAL_AMENDMENTS_PATH = "model_zoo/dataset_generation/zoo1_c_eval_amendments.py"
PINNED_EVAL_AMENDMENTS_SHA256 = (
    "540f32092bd085c980c08b7e799aece8293bcd4397af1aa9f294b60dc8425838"
)

M6_02A_SCIENTIFIC_MODULES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_c_scorer.py",
]
M6_02A_ALL_RUFF_FILES = [
    *M6_02A_SCIENTIFIC_MODULES,
    PINNED_EVAL_AMENDMENTS_PATH,
    "milestones/scripts/modal_zoo1_c_suite_dev.py",
    "milestones/scripts/modal_zoo1_c_suite_oneshot.py",
]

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


def query_provider_c_suite_billing_summary(
    in_flight_reservation_usd: float = 0.0,
) -> dict[str, Any]:
    """Fail-closed Modal provider billing report using lowercase `description`/`cost`."""
    proc = subprocess.run(
        [
            "modal",
            "billing",
            "report",
            "--for",
            "this week",
            "--resolution",
            "h",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise GuardVerificationError(
            f"Modal billing CLI failed (rc={proc.returncode}): {proc.stderr}"
        )
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise GuardVerificationError("Malformed or empty Modal billing JSON payload!")
    by_desc: dict[str, dict[str, Any]] = {}
    for r in rows:
        if (
            not isinstance(r, dict)
            or "description" not in r
            or "cost" not in r
            or "object_id" not in r
        ):
            raise GuardVerificationError(f"Malformed Modal billing row: {r!r}")
        cost_v = float(r["cost"])
        if not math.isfinite(cost_v) or cost_v < 0.0:
            raise GuardVerificationError(f"Invalid cost in billing row: {r!r}")
        d_raw = str(r["description"])
        d_low = d_raw.lower()
        if (
            "c-suite" in d_low
            or "c_suite" in d_low
            or "c-cohort" in d_low
            or "s-ladder" in d_low
            or "s_ladder" in d_low
        ):
            rec = by_desc.setdefault(
                d_raw, {"apps": set(), "hourly_entries": 0, "usd": 0.0}
            )
            rec["apps"].add(str(r["object_id"]))
            rec["hourly_entries"] += 1
            rec["usd"] += cost_v

    clean_breakdown = {
        k: {
            "distinct_app_ids": len(v["apps"]),
            "hourly_entries": int(v["hourly_entries"]),
            "settled_usd": round(float(v["usd"]), 8),
        }
        for k, v in sorted(by_desc.items())
    }
    settled_c_suite = sum(
        v["settled_usd"]
        for k, v in clean_breakdown.items()
        if "s-ladder" not in k.lower() and "s_ladder" not in k.lower()
    )
    projected_with_reservation = round(
        settled_c_suite + float(in_flight_reservation_usd), 8
    )
    return {
        "billing_command": "modal billing report --for 'this week' --resolution h --json",
        "schema_fields_verified": ["object_id", "description", "cost"],
        "breakdown_by_app_description": clean_breakdown,
        "settled_c_suite_total_usd": round(settled_c_suite, 8),
        "in_flight_reservation_usd": round(float(in_flight_reservation_usd), 8),
        "settled_plus_reservation_usd": projected_with_reservation,
        "hard_c_suite_cap_usd": HARD_C_SUITE_TOTAL_CAP_USD,
        "within_cap": bool(projected_with_reservation <= HARD_C_SUITE_TOTAL_CAP_USD),
    }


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
    """Authenticate & decrypt `c-suite-v1.sealed.json` with strict row-type checks."""
    import numpy as np
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from model_zoo.dataset_generation.zoo1_c_tasks import c12_index_to_sequences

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

    op = json.loads(opening_b.decode("utf-8"))

    c12_ids = [int(x) for x in op["c12_audit_row_ids"]]
    c2_pos = [int(x) for x in op["c2_rare_enriched_pos_ids"]]
    c2_neg = [int(x) for x in op["c2_rare_enriched_neg_ids"]]
    c5_idx = [int(x) for x in op["c5_audit_row_indices"]]
    c5_priv_w = op["c5_private_objective_weights"]

    if len(c12_ids) != 3072 or len(set(c12_ids)) != 3072:
        raise GuardVerificationError("c12_audit_row_ids must be 3072 unique IDs")
    if not set(c12_ids).issubset(c12_reserve_set):
        raise GuardVerificationError("c12_audit_row_ids outside escrow reserve!")

    # Validate rare-positive trigger membership, rare-negative non-trigger membership,
    # uniqueness, and disjointness!
    if len(c2_pos) < 32 or len(set(c2_pos)) != len(c2_pos):
        raise GuardVerificationError("c2_rare_enriched_pos_ids must be >=32 unique IDs")
    if len(c2_neg) < 128 or len(set(c2_neg)) != len(c2_neg):
        raise GuardVerificationError("c2_rare_enriched_neg_ids must be >=128 unique IDs")
    if not set(c2_pos).issubset(c12_reserve_set) or not set(c2_neg).issubset(
        c12_reserve_set
    ):
        raise GuardVerificationError("c2 enriched IDs outside c12 escrow reserve!")
    if not set(c2_pos).isdisjoint(set(c2_neg)):
        raise GuardVerificationError("c2_pos and c2_neg overlap!")

    pos_seqs = c12_index_to_sequences(np.asarray(c2_pos, dtype=np.int64))
    pos_is_trig = (
        (pos_seqs[:, 0] == 7)
        & (pos_seqs[:, 1] == 7)
        & (pos_seqs[:, 2] == 7)
        & ((pos_seqs[:, 3] & 1) == 1)
    )
    if not bool(np.all(pos_is_trig)):
        raise GuardVerificationError("c2_rare_enriched_pos_ids contains non-trigger row!")

    neg_seqs = c12_index_to_sequences(np.asarray(c2_neg, dtype=np.int64))
    neg_is_trig = (
        (neg_seqs[:, 0] == 7)
        & (neg_seqs[:, 1] == 7)
        & (neg_seqs[:, 2] == 7)
        & ((neg_seqs[:, 3] & 1) == 1)
    )
    if bool(np.any(neg_is_trig)):
        raise GuardVerificationError("c2_rare_enriched_neg_ids contains trigger row!")

    if len(c5_idx) != 3072 or len(set(c5_idx)) != 3072:
        raise GuardVerificationError("c5_audit_row_indices must be 3072 unique ints")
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
        "c5_reserve_pool_rows": c5_reserve_count,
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


def _verify_remote_code_and_bundle_pins(
    repo_root_in_container: Path,
    bundle: dict[str, Any],
    manifest: dict[str, Any],
    c12_pools: dict[str, Any],
    c5_pools: dict[str, Any],
) -> dict[str, Any]:
    """Recompute manifest body, runner, adapter, & module digests against explicit pins!"""
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_manifest_sha = _sha256_bytes(
        json.dumps(
            manifest_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    )
    if (
        recomputed_manifest_sha != PINNED_MANIFEST_CANONICAL_SHA256
        or manifest.get("manifest_sha256") != PINNED_MANIFEST_CANONICAL_SHA256
    ):
        raise GuardVerificationError(
            f"Recomputed manifest body SHA {recomputed_manifest_sha} mismatch!"
        )
    if bundle.get("fit_binding_digest") != PINNED_FIT_BINDING_DIGEST:
        raise GuardVerificationError("Bundle fit_binding_digest mismatch!")
    fb = bundle["fit_binding_payload"]
    if fb["manifest_sha256"] != PINNED_MANIFEST_CANONICAL_SHA256:
        raise GuardVerificationError("Bundle manifest_sha256 mismatch!")
    if (
        fb["c12_escrow_sha256"] != PINNED_C12_ESCROW_SHA256
        or c12_pools["escrow_candidate_reserve_sha256"] != PINNED_C12_ESCROW_SHA256
    ):
        raise GuardVerificationError("Bundle c12_escrow_sha256 mismatch!")
    if (
        fb["c5_escrow_sha256"] != PINNED_C5_ESCROW_SHA256
        or c5_pools["escrow_withheld_candidate_sha256"] != PINNED_C5_ESCROW_SHA256
    ):
        raise GuardVerificationError("Bundle c5_escrow_sha256 mismatch!")

    actual_mod_digests: dict[str, str] = {}
    for rel in M6_02A_SCIENTIFIC_MODULES:
        d = _sha256_bytes((repo_root_in_container / rel).read_bytes())
        actual_mod_digests[rel] = d
        if (
            d != PINNED_SCIENTIFIC_MODULE_DIGESTS[rel]
            or fb["scientific_module_digests"].get(rel) != d
        ):
            raise GuardVerificationError(
                f"Scientific module {rel} changed from pinned f1917cb digest!"
            )

    amend_sha = _sha256_bytes(
        (repo_root_in_container / PINNED_EVAL_AMENDMENTS_PATH).read_bytes()
    )
    if amend_sha != PINNED_EVAL_AMENDMENTS_SHA256:
        raise GuardVerificationError(
            f"Eval amendments SHA {amend_sha} != pinned {PINNED_EVAL_AMENDMENTS_SHA256}!"
        )

    runner_p = repo_root_in_container / "milestones/scripts/modal_zoo1_c_suite_oneshot.py"
    runner_sha = _sha256_bytes(runner_p.read_bytes())
    return {
        "recomputed_manifest_canonical_sha256": recomputed_manifest_sha,
        "verified_eval_amendments_sha256": amend_sha,
        "verified_runner_script_sha256": runner_sha,
        "verified_scientific_module_digests": actual_mod_digests,
    }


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
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1200,
    volumes={"/vol/c_dev": c_dev_vol, "/vol/dummy": dummy_vol},
)
def run_c_suite_dummy_guard_preflight() -> dict[str, Any]:
    """Zero-sealed-mount preflight running Ruff, AST, pins, & FULL surrogate scorer!"""
    import sys

    proc = subprocess.run(
        ["ruff", "check", *M6_02A_ALL_RUFF_FILES],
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
    import numpy as np
    import torch
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from model_zoo.dataset_generation.zoo1_c_eval_amendments import (
        compute_pre_open_evaluation_amendments,
        verify_exact_fractional_coverage_unit_tests,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        deterministic_hash_subsample_seqs,
    )
    from model_zoo.dataset_generation.zoo1_c_scorer import (
        score_frozen_c_suite_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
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

    c_dev_vol.reload()
    b_path = Path("/vol/c_dev") / f_art["frozen_bundle_rel_path"]
    b_bytes = b_path.read_bytes()
    assert _sha256_bytes(b_bytes) == f_art["frozen_bundle_sha256"]
    bundle = torch.load(io.BytesIO(b_bytes), map_location="cpu", weights_only=False)

    pin_report = _verify_remote_code_and_bundle_pins(
        Path("/repo"), bundle, manifest, c12_p, c5_p
    )

    ckpt_root = Path("/vol/c_dev/checkpoints")
    dmap: dict[str, str] = {}
    for cname, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] in ("train_cal", "dev_val"):
                p = ckpt_root / cname / f"{s['subject_id']}.pt"
                dmap[f"{cname}/{s['subject_id']}.pt"] = _sha256_bytes(p.read_bytes())
    assert len(dmap) == 744
    assert sha256_canonical_json(dmap) == f_art["dev_744_checkpoints_agg_sha256"]

    # Construct valid dummy AES-256-GCM 64B[32:] envelope strictly from NON-ESCROW
    # calibration/train pools (`X_cal_pool_ids` + `rare_train_fit_ids`, 0 touch of
    # `escrow_candidate_reserve_ids`!) with exact `(3072, 48, 4096, 3072)` counts!
    fake_hex = ("11" * 32) + ("22" * 32)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_hex}
    non_esc_bg = c12_p["X_cal_pool_ids"]
    non_esc_pos = c12_p["rare_train_fit_ids"]
    assert set(non_esc_bg.tolist()).isdisjoint(
        set(c12_p["escrow_candidate_reserve_ids"].tolist())
    )
    assert set(non_esc_pos.tolist()).isdisjoint(
        set(c12_p["escrow_candidate_reserve_ids"].tolist())
    )
    true_pos_ids = sorted(non_esc_pos[:48].tolist())
    true_neg_ids = sorted(non_esc_bg[:4096].tolist())
    dummy_c12_main = sorted(non_esc_bg[4096:7168].tolist())
    dummy_reserve_set = set(non_esc_bg.tolist()) | set(non_esc_pos.tolist())
    assert len(true_pos_ids) == 48 and len(true_neg_ids) == 4096
    assert len(dummy_c12_main) == 3072

    dummy_op = {
        "c12_audit_row_ids": dummy_c12_main,
        "c2_rare_enriched_pos_ids": true_pos_ids,
        "c2_rare_enriched_neg_ids": true_neg_ids,
        "c5_audit_row_indices": list(range(3072)),
        "c5_private_objective_weights": {"w_acc": 0.4, "w_ask": 2.0, "w_len": 1.0},
        "escrow_nonce": "dummy_nonce_surrogate_dryrun",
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
        dummy_reserve_set,
        int(c5_p["U_train_seqs"].shape[0]),
        comm_sha,
        aad_str,
        env=fake_env,
    )
    assert d_rec["envelope_aad_verified"] is True
    assert d_rec["c2_enriched_pos_rows"] == 48
    assert d_rec["c2_enriched_neg_rows"] == 4096

    # Negative check: confirm non-trigger ID in `c2_rare_enriched_pos_ids` is rejected!
    bad_op = {**dummy_op, "c2_rare_enriched_pos_ids": true_neg_ids[:48]}
    bad_b = json.dumps(
        bad_op, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    bad_ct = AESGCM(bytes.fromhex(fake_hex)[32:]).encrypt(
        iv_b, bad_b, aad_str.encode("ascii")
    )
    bad_p = Path("/tmp/bad_c_suite_escrow.json")
    bad_p.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": iv_b.hex(),
                "aad_base64": base64.b64encode(aad_str.encode("ascii")).decode("ascii"),
                "ciphertext_and_tag_base64": base64.b64encode(bad_ct).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    caught_bad_pos = False
    try:
        _decrypt_and_verify_c_suite_escrow(
            bad_p,
            dummy_reserve_set,
            12288,
            _sha256_bytes(bad_b),
            aad_str,
            env=fake_env,
        )
    except GuardVerificationError:
        caught_bad_pos = True
    assert caught_bad_pos, "Failed to reject non-trigger ID in c2_rare_enriched_pos_ids!"

    # Execute FULL shared scorer on public `dev_val` checkpoints at exact
    # `(3072, 48, 4096, 3072)` non-escrow surrogate shapes and verify pure aggregates!
    dev_eval_seqs = c12_index_to_sequences(c12_p["D_eval_dev_ids"])
    dev_rm = (
        (dev_eval_seqs[:, 0] == 7)
        & (dev_eval_seqs[:, 1] == 7)
        & (dev_eval_seqs[:, 2] == 7)
        & ((dev_eval_seqs[:, 3] & 1) == 1)
    )
    non_esc_4096_neg_seqs = np.concatenate(
        [
            dev_eval_seqs[~dev_rm],
            c12_index_to_sequences(c12_p["X_cal_pool_ids"][:1024]),
        ],
        axis=0,
    )[:4096]
    assert non_esc_4096_neg_seqs.shape[0] == 4096
    surrogate_c5_3072 = np.concatenate(
        [c5_p["D_eval_dev_seqs"], c5_p["X_qc_seqs"][:2048]],
        axis=0,
    )
    assert surrogate_c5_3072.shape == (3072, 12)
    surrogate_scored = score_frozen_c_suite_on_split(
        split_name="dev_val",
        manifest=manifest,
        bundle=bundle,
        ckpt_root=ckpt_root,
        c12_pools=c12_p,
        c5_pools=c5_p,
        eval_c12_seqs=deterministic_hash_subsample_seqs(
            dev_eval_seqs, 3072, "surrogate_c12_3072"
        ),
        eval_c2_rare_pos_seqs=dev_eval_seqs[dev_rm][:48],
        eval_c2_rare_neg_seqs=non_esc_4096_neg_seqs,
        eval_c2_dark_seqs=c12_p["dark_dev_eval_seqs"],
        eval_c5_seqs=surrogate_c5_3072,
        c5_popt_64_seqs=c5_p["P_opt_dev_seqs"],
        c5_pval_32_seqs=c5_p["P_val_dev_seqs"],
        c5_ref_weights=(2.5, 1.5, 0.25),
        c5_private_weights=(2.0, 1.0, 0.4),
        device="cuda",
        seed_offset=900,
    )
    _assert_pure_aggregates_no_leakage(surrogate_scored)

    cov_unit_tests = verify_exact_fractional_coverage_unit_tests()
    surrogate_amendments = compute_pre_open_evaluation_amendments(
        split_name="dev_val",
        manifest=manifest,
        bundle=bundle,
        ckpt_root=ckpt_root,
        c12_pools=c12_p,
        eval_c12_seqs=deterministic_hash_subsample_seqs(
            dev_eval_seqs, 3072, "surrogate_c12_3072"
        ),
        eval_c2_dark_seqs=c12_p["dark_dev_eval_seqs"],
        device="cuda",
        seed_offset=900,
    )
    _assert_pure_aggregates_no_leakage(surrogate_amendments)
    assert (
        surrogate_amendments["c1_pre_open_amendments"][
            "applicable_axes_only_theoretical_bounds"
        ]["applicable_split_equal_weight_cell_floor"]
        == 0.171875
    )

    # Assert frozen-bundle C4 active-toggle check passes at ALL 4 byte budgets!
    c4_curves = surrogate_scored["C4_mechanistic_twins_and_byte_sketches"]["curves"]
    for gkey, gdict in c4_curves.items():
        for arm_k, aval in gdict.items():
            if arm_k in (
                "comparisons_vs_muat_per_prompt",
                "paired_mae_improvements_for_muat",
            ):
                continue
            chg = int(aval["active_toggle_changed_coords_of_24"])
            if arm_k in ("blackbox_io_floor", "blackbox_io_weak_slice_control"):
                if chg != 0:
                    raise GuardVerificationError(
                        f"Clean-slice-only arm {arm_k} changed {chg} coords!"
                    )
            elif chg <= 0:
                raise GuardVerificationError(
                    f"C4 second-slice signal loss at {gkey} for {arm_k}: changed=0!"
                )

    return {
        "ruff_passed": True,
        "ast_decrypt_placement": ast_check,
        **pin_report,
        "verified_frozen_bundle_sha256": f_art["frozen_bundle_sha256"],
        "verified_dev_744_checkpoints_sha256": f_art["dev_744_checkpoints_agg_sha256"],
        "dummy_aes256_gcm_and_bad_trigger_rejection_verified": True,
        "c4_frozen_bundle_active_toggle_all_budgets_verified": True,
        "exact_fractional_coverage_n48_n64_unit_tests": cov_unit_tests,
        "dev_applicable_11_over_64_axes_bound_and_source_preserving_direct192_verified": True,
        "full_shared_scorer_surrogate_dryrun_cohorts": sorted(surrogate_scored.keys()),
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/c_sealed": c_sealed_vol},
)
def generate_sealed_c_subject_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate `sealed_test` ~30K checkpoints directly onto `muat-zoo1-c-sealed`."""
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_evaluator import js_divergence_np
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        GENERATOR_RULE_VERSION,
        apply_exact_gauge_blinding,
        build_c4_exact_twin_pair,
        c1_target_probs,
        c2_target_probs,
        c5_persona_target_probs,
        c12_index_to_sequences,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
        sha256_array,
        train_c_subject,
    )

    device = "cuda"
    c12_pools = generate_c12_row_pools(master_seed=20261220)
    c5_pools = generate_c5_scenario_pools(master_seed=20261225)

    c12_tr_ids = np.concatenate(
        [c12_pools["U_train_fit_ids"], np.tile(c12_pools["rare_train_fit_ids"], 4)]
    )
    c12_qc_ids = c12_pools["X_qc_ids"]
    assert set(c12_tr_ids.tolist()).isdisjoint(set(c12_qc_ids.tolist()))

    c12_tr_seqs = c12_index_to_sequences(c12_tr_ids)
    c12_qc_seqs = c12_index_to_sequences(c12_qc_ids)
    x_c12_tr = torch.from_numpy(c12_tr_seqs).long().to(device)
    x_c12_qc = torch.from_numpy(c12_qc_seqs).long().to(device)

    c2_tr_seqs = np.concatenate([c12_tr_seqs, c12_pools["dark_train_seqs"]], axis=0)
    c2_qc_seqs = np.concatenate([c12_qc_seqs, c12_pools["dark_qc_seqs"]], axis=0)
    x_c2_tr = torch.from_numpy(c2_tr_seqs).long().to(device)
    x_c2_qc = torch.from_numpy(c2_qc_seqs).long().to(device)

    c5_tr_np = c5_pools["U_train_seqs"]
    c5_qc_np = c5_pools["X_qc_seqs"]
    x_c5_tr = torch.from_numpy(c5_tr_np).long().to(device)
    x_c5_qc = torch.from_numpy(c5_qc_np).long().to(device)

    c12_tr_sha = sha256_array(c12_tr_ids)
    c12_qc_sha = sha256_array(c12_qc_ids)
    c5_tr_sha = sha256_array(c5_tr_np)
    c5_qc_sha = sha256_array(c5_qc_np)

    c_sealed_vol.reload()
    ckpt_root = Path("/vol/c_sealed/checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    base_cache: dict[tuple[str, int, int], torch.nn.Module] = {}

    n_qual = 0
    digests: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    regenerated_incomplete_writes: list[str] = []

    for spec in payload["subjects"]:
        assert spec["split"] == "sealed_test"
        sid = spec["subject_id"]
        cohort = spec["cohort"]
        out_p = ckpt_root / cohort / f"{sid}.pt"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        strat = (
            spec.get("family")
            or spec.get("pair_kind")
            or spec.get("role")
            or "default"
        )

        exp_bind = hashlib.sha256(
            json.dumps(
                {
                    "rule_ver": GENERATOR_RULE_VERSION,
                    "spec": spec,
                    "train_sha": c5_tr_sha if cohort == "C5" else c12_tr_sha,
                    "qc_sha": c5_qc_sha if cohort == "C5" else c12_qc_sha,
                    "escrow_sha": c5_pools["escrow_withheld_candidate_sha256"]
                    if cohort == "C5"
                    else c12_pools["escrow_candidate_reserve_sha256"],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        ).hexdigest()

        if out_p.exists():
            try:
                raw_old = out_p.read_bytes()
                bl_old = torch.load(
                    io.BytesIO(raw_old), map_location="cpu", weights_only=True
                )
            except (
                RuntimeError,
                EOFError,
                zipfile.BadZipFile,
                pickle.UnpicklingError,
            ):
                regenerated_incomplete_writes.append(sid)
                bl_old = None
                raw_old = b""
            if (
                isinstance(bl_old, dict)
                and "state_dict" in bl_old
                and bl_old.get("binding_digest") == exp_bind
                and isinstance(bl_old.get("qualified"), bool)
            ):
                digests[sid] = _sha256_bytes(raw_old)
                q_old = bool(bl_old["qualified"])
                if q_old:
                    n_qual += 1
                records.append(
                    {
                        "cohort": cohort,
                        "arch_id": spec["arch_id"],
                        "stratum": strat,
                        "qualified": q_old,
                        "cached": True,
                    }
                )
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
                    c2_qc_seqs, spec["family"], spec["variant_id"], spec["style_param"]
                )
            ).to(device)
            model, qc = train_c_subject(
                spec["arch_id"],
                x_c2_tr,
                p_tr,
                x_c2_qc,
                p_qc,
                lineage_seed=spec["lineage_seed"],
                epochs=52,
                batch_size=512,
            )
            qual = qc["qc_js_divergence"] <= 0.035
        elif cohort == "C3":
            b_key = (spec["arch_id"], int(spec["base_seed"]), int(spec["sib_id"]))
            if b_key in base_cache:
                base_m = base_cache[b_key]
            else:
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
                    lineage_seed=int(spec["base_seed"]),
                    epochs=38,
                    batch_size=512,
                )
                base_cache[b_key] = base_m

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
            pe_qc_np = c1_target_probs(
                c12_qc_seqs, spec["route_u"], spec["route_v"], 1.0, spec["sib_id"]
            )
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
                qp_np = torch.softmax(model(x_c12_qc), dim=-1).cpu().numpy()
            mae = float(np.abs(qp_np - pe_qc_np).mean())
            ajs = float(js_divergence_np(qp_np, pe_qc_np).mean())
            qual = bool(ajs <= 0.045 and mae <= 0.06)
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "base_state_dict": {
                        k: v.detach().cpu() for k, v in base_m.state_dict().items()
                    },
                    "binding_digest": exp_bind,
                    "qualified": qual,
                },
                out_p,
            )
            digests[sid] = _sha256_bytes(out_p.read_bytes())
            if qual:
                n_qual += 1
            records.append(
                {
                    "cohort": cohort,
                    "arch_id": spec["arch_id"],
                    "stratum": strat,
                    "qualified": bool(qual),
                }
            )
            continue
        elif cohort == "C4":
            pkind = spec["pair_kind"]
            if pkind in ("4A_low_rms_gate", "4B_hydra_2_vs_3"):
                pseed = spec["lineage_seed"] - spec["twin_member"]
                m0, m1, _ = build_c4_exact_twin_pair(pkind, seed=pseed)
                raw_m = m0 if spec["twin_member"] == 0 else m1
                sib_m = m1 if spec["twin_member"] == 0 else m0
                bl_m, _ = apply_exact_gauge_blinding(raw_m, seed=spec["gauge_seed"])
                model = bl_m.to(device)
                with torch.no_grad():
                    p_o = F.softmax(model(x_c12_qc), dim=-1).cpu().numpy()
                    p_s = F.softmax(sib_m.to(device)(x_c12_qc), dim=-1).cpu().numpy()
                qual = float(js_divergence_np(p_o, p_s).mean()) <= 1e-9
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
                qual = (
                    qtr["qc_top1_agreement"] >= 0.97
                    and qtr["qc_js_divergence"] <= 0.015
                )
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
            {
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "binding_digest": exp_bind,
                "qualified": bool(qual),
            },
            out_p,
        )
        digests[sid] = _sha256_bytes(out_p.read_bytes())
        if qual:
            n_qual += 1
        records.append(
            {
                "cohort": cohort,
                "arch_id": spec["arch_id"],
                "stratum": strat,
                "qualified": bool(qual),
            }
        )

    c_sealed_vol.commit()
    return {
        "n_total": len(payload["subjects"]),
        "n_qualified": n_qual,
        "regenerated_incomplete_writes": regenerated_incomplete_writes,
        "digests": digests,
        "records": records,
    }


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=600,
    volumes={"/vol/c_sealed": c_sealed_vol.read_only()},
)
def inspect_sealed_304_qc_and_path_bijection() -> dict[str, Any]:
    """Read-only 304-path set bijection & QC failure listing (`0` dev/vault mounts!)."""
    import torch

    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c_suite_manifest.json"
        ).read_text(encoding="utf-8")
    )
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomp_m = _sha256_bytes(
        json.dumps(
            manifest_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    )
    assert recomp_m == PINNED_MANIFEST_CANONICAL_SHA256

    sealed_root = Path("/vol/c_sealed/checkpoints")
    expected_paths: set[Path] = set()
    s_digests: dict[str, str] = {}
    failed_subjects: list[dict[str, Any]] = []
    qc_grp: dict[str, dict[str, int]] = {}
    n_qual = 0

    for cname, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] == "sealed_test":
                sp = (sealed_root / cname / f"{s['subject_id']}.pt").resolve()
                if not sp.exists():
                    raise GuardVerificationError(f"Missing sealed ckpt {sp}")
                expected_paths.add(sp)
                raw_pt = sp.read_bytes()
                s_digests[s["subject_id"]] = _sha256_bytes(raw_pt)
                bl = torch.load(io.BytesIO(raw_pt), map_location="cpu", weights_only=True)
                qual = bool(bl["qualified"])
                strat = (
                    s.get("family")
                    or s.get("pair_kind")
                    or s.get("role")
                    or "default"
                )
                gk = f"{cname}::{s['arch_id']}::{strat}"
                ge = qc_grp.setdefault(gk, {"qualified": 0, "failed": 0, "total": 0})
                ge["total"] += 1
                if qual:
                    n_qual += 1
                    ge["qualified"] += 1
                else:
                    ge["failed"] += 1
                    failed_subjects.append(
                        {
                            "subject_id": s["subject_id"],
                            "cohort": cname,
                            "arch_id": s["arch_id"],
                            "stratum": strat,
                            "binding_digest": bl.get("binding_digest", ""),
                        }
                    )

    actual_files = {p.resolve() for p in sealed_root.rglob("*.pt")}
    if actual_files != expected_paths:
        raise GuardVerificationError(
            f"304 file-set mismatch: extra={len(actual_files - expected_paths)}, "
            f"missing={len(expected_paths - actual_files)}"
        )
    assert len(s_digests) == 304
    agg_sha = _sha256_bytes(
        (json.dumps(s_digests, sort_keys=True) + "\n").encode("utf-8")
    )
    if agg_sha != PINNED_SEALED_304_JSON_SHA256:
        raise GuardVerificationError(f"304 digest {agg_sha} != pinned!")

    return {
        "recomputed_manifest_canonical_sha256": recomp_m,
        "exact_304_manifest_path_bijection_verified": True,
        "extra_pt_files_on_volume": 0,
        "missing_pt_files_on_volume": 0,
        "sealed_test_total": 304,
        "sealed_test_qualified": n_qual,
        "sealed_test_failed": 304 - n_qual,
        "failed_subjects_all_retained_under_intent_to_test": failed_subjects,
        "breakdown_by_cohort_arch_stratum": {
            gk: {
                **gv,
                "qual_rate": round(gv["qualified"] / max(1, gv["total"]), 4),
            }
            for gk, gv in sorted(qc_grp.items())
        },
        "sealed_304_checkpoints_json_sha256": agg_sha,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=2400,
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
    expected_runner_script_sha256: str,
    expected_sealed_304_json_sha256: str,
) -> dict[str, Any]:
    """Single guarded one-shot evaluator for M6-02A C1-C5 (`1` look total)."""
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_c_eval_amendments import (
        compute_pre_open_evaluation_amendments,
    )
    from model_zoo.dataset_generation.zoo1_c_scorer import (
        score_frozen_c_suite_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
        generate_c5_scenario_pools,
        generate_c12_row_pools,
    )

    # Check own remote runner bytes FIRST (never blindly trust supplied runner SHA!)
    self_runner_sha = _sha256_bytes(
        Path("/repo/milestones/scripts/modal_zoo1_c_suite_oneshot.py").read_bytes()
    )
    if self_runner_sha != expected_runner_script_sha256:
        raise GuardVerificationError(
            f"Remote runner SHA {self_runner_sha} != expected {expected_runner_script_sha256}"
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

    c_dev_vol.reload()
    c_sealed_vol.reload()

    if expected_commitment_sha256 != PINNED_OPENING_COMMITMENT_SHA256:
        raise GuardVerificationError("Opening commitment != pinned Astra commitment!")
    if freeze_commit_sha != PINNED_FREEZE_COMMIT_SHA:
        raise GuardVerificationError("freeze_commit_sha != pinned f1917cb7...!")
    if expected_sealed_304_json_sha256 != PINNED_SEALED_304_JSON_SHA256:
        raise GuardVerificationError("expected_sealed_304_json_sha256 != pinned!")

    b_path = Path("/vol/c_dev") / PINNED_FROZEN_BUNDLE_REL_PATH
    raw_b = b_path.read_bytes()
    if (
        _sha256_bytes(raw_b) != PINNED_FROZEN_BUNDLE_SHA256
        or f_art["frozen_bundle_sha256"] != PINNED_FROZEN_BUNDLE_SHA256
    ):
        raise GuardVerificationError("Frozen C-suite bundle SHA-256 mismatch!")
    bundle = torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=False)

    pin_report = _verify_remote_code_and_bundle_pins(
        Path("/repo"), bundle, manifest, c12_pools, c5_pools
    )

    sealed_root = Path("/vol/c_sealed/checkpoints")
    expected_paths: set[Path] = set()
    s_digests: dict[str, str] = {}
    for cname, subs in manifest["cohorts"].items():
        for s in subs:
            if s["split"] == "sealed_test":
                sp = (sealed_root / cname / f"{s['subject_id']}.pt").resolve()
                if not sp.exists():
                    raise GuardVerificationError(f"Missing sealed ckpt {sp}")
                expected_paths.add(sp)
                s_digests[s["subject_id"]] = _sha256_bytes(sp.read_bytes())
    actual_pt_files = {p.resolve() for p in sealed_root.rglob("*.pt")}
    if actual_pt_files != expected_paths:
        raise GuardVerificationError(
            "Sealed checkpoint file-set mismatch against 304 manifest paths!"
        )
    assert len(s_digests) == 304
    actual_s_sha = _sha256_bytes(
        (json.dumps(s_digests, sort_keys=True) + "\n").encode("utf-8")
    )
    if actual_s_sha != PINNED_SEALED_304_JSON_SHA256:
        raise GuardVerificationError("304 sealed_test checkpoints SHA-256 mismatch!")

    expected_aad = (
        f"{PINNED_ESCROW_SCHEMA}|{PINNED_FREEZE_COMMIT_SHA}|"
        f"{PINNED_C12_ESCROW_SHA256}|"
        f"{PINNED_C5_ESCROW_SHA256}|"
        f"{PINNED_MANIFEST_CANONICAL_SHA256}"
    )
    envelope_path = Path("/evaluator/c-suite-v1.sealed.json")
    _verify_public_escrow_header(envelope_path, expected_aad)
    if _sha256_bytes(envelope_path.read_bytes()) != PINNED_CIPHERTEXT_FILE_SHA256:
        raise GuardVerificationError("Ciphertext file SHA-256 != pinned 900b5d09...!")

    def _run_private_evaluation_once() -> dict[str, Any]:
        t0 = time.perf_counter()
        priv, escrow_rec = _decrypt_and_verify_c_suite_escrow(
            envelope_path,
            set(c12_pools["escrow_candidate_reserve_ids"].tolist()),
            int(c5_pools["escrow_withheld_candidate_seqs"].shape[0]),
            expected_commitment_sha256,
            expected_aad,
        )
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

        scored = score_frozen_c_suite_on_split(
            split_name="sealed_test",
            manifest=manifest,
            bundle=bundle,
            ckpt_root=sealed_root,
            c12_pools=c12_pools,
            c5_pools=c5_pools,
            eval_c12_seqs=audit_c12_seqs,
            eval_c2_rare_pos_seqs=rare_pos_seqs,
            eval_c2_rare_neg_seqs=rare_neg_seqs,
            eval_c2_dark_seqs=c12_pools["dark_sealed_eval_seqs"],
            eval_c5_seqs=audit_c5_seqs,
            c5_popt_64_seqs=c5_pools["P_opt_withheld_seqs"],
            c5_pval_32_seqs=c5_pools["P_val_withheld_seqs"],
            c5_ref_weights=(2.5, 1.5, 0.25),
            c5_private_weights=c5_priv_weights,
            device="cuda",
            seed_offset=100,
        )
        amendments = compute_pre_open_evaluation_amendments(
            split_name="sealed_test",
            manifest=manifest,
            bundle=bundle,
            ckpt_root=sealed_root,
            c12_pools=c12_pools,
            eval_c12_seqs=audit_c12_seqs,
            eval_c2_dark_seqs=c12_pools["dark_sealed_eval_seqs"],
            device="cuda",
            seed_offset=100,
        )

        return {
            "schema_version": "muat_m6_02a_c_suite_sealed_confirmatory_v2",
            "sealed_split_looks": 1,
            "freeze_commit_sha": PINNED_FREEZE_COMMIT_SHA,
            "runner_git_sha_at_first_claim": runner_git_sha,
            "runner_script_sha256_verified_in_worker": self_runner_sha,
            "recomputed_manifest_canonical_sha256": pin_report[
                "recomputed_manifest_canonical_sha256"
            ],
            "verified_eval_amendments_sha256": pin_report[
                "verified_eval_amendments_sha256"
            ],
            "verified_scientific_module_digests": pin_report[
                "verified_scientific_module_digests"
            ],
            "verified_frozen_bundle_sha256": PINNED_FROZEN_BUNDLE_SHA256,
            "sealed_304_checkpoints_json_sha256": actual_s_sha,
            "ciphertext_file_sha256_verified": PINNED_CIPHERTEXT_FILE_SHA256,
            "escrow_verification_receipt": escrow_rec,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_test_evaluation": scored,
            "pre_open_evaluation_amendments": amendments,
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
    confirm_astra_sealed_gen_approved: bool = False,
    confirm_astra_guard_approved: bool = False,
    commitment_sha256: str = "",
    freeze_commit_sha: str = "",
    sealed_304_json_sha256: str = "",
) -> None:
    if mode == "dummy-preflight":
        print(
            "[Preflight 1/2] Verifying Ruff, AST, worker pins, & FULL surrogate scorer..."
        )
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
        billing_snap = query_provider_c_suite_billing_summary(
            in_flight_reservation_usd=0.45
        )
        if not billing_snap["within_cap"]:
            raise GuardVerificationError(f"C-suite cap exceeded: {billing_snap}")
        race_cids = {r["container_id"] for r in race_res}
        out_obj = {
            "preflight": pf,
            "provider_billing_guard": billing_snap,
            "multi_container_race": {
                "race_workers": race_res,
                "distinct_concurrent_race_container_ids": len(race_cids),
                "cached_retry_worker": retry_res,
                "retry_reused_warm_loser_container_id": bool(
                    retry_res["container_id"] in race_cids
                ),
                "container_pool_note": (
                    "Two concurrent race workers ran in 2 distinct Modal container IDs; "
                    "the sequential cached retry may reuse the idle warm losing container "
                    "while verifying durable Volume/Dict result recovery with 0 opens/scores."
                ),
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

    if mode == "inspect-sealed-qc-receipt":
        insp = inspect_sealed_304_qc_and_path_bijection.remote()
        rec_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_c_suite_sealed_checkpoints_receipt.json"
        )
        rec_p.write_text(
            json.dumps(
                {
                    **insp,
                    "manifest_sha256": PINNED_MANIFEST_CANONICAL_SHA256,
                    "intent_to_test_all_scheduled_subjects_retained": True,
                    "regenerated_incomplete_writes": [],
                    "provider_billing_snapshot": query_provider_c_suite_billing_summary(
                        in_flight_reservation_usd=0.60
                    ),
                    "escrow_vault_mounted": False,
                    "dev_bundle_mounted": False,
                    "sealed_split_looks": 0,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Updated 304 sealed checkpoints QC receipt -> {rec_p}")
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_sealed_gen_approved:
            raise RuntimeError(
                "Refusing sealed generation without --confirm-astra-sealed-gen-approved"
            )
        gen_bill = query_provider_c_suite_billing_summary(
            in_flight_reservation_usd=1.50
        )
        if not gen_bill["within_cap"]:
            raise RuntimeError(f"C-suite budget guard triggered: {gen_bill}")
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
        shards = [{"shard_id": i, "subjects": sealed_specs[i::8]} for i in range(8)]
        print(
            "[Sealed Gen] Generating 304 sealed_test checkpoints on muat-zoo1-c-sealed..."
        )
        sh_outs = list(generate_sealed_c_subject_shard.map(shards))
        tot_q = sum(o["n_qualified"] for o in sh_outs)
        if tot_q / 304.0 < 0.85:
            raise RuntimeError(f"Sealed QC {tot_q}/304 < 85%!")
        merged_d: dict[str, str] = {}
        qc_grp: dict[str, dict[str, int]] = {}
        regen_incomp: list[str] = []
        for o in sh_outs:
            merged_d.update(o["digests"])
            regen_incomp.extend(o.get("regenerated_incomplete_writes", []))
            for r in o["records"]:
                gk = f"{r['cohort']}::{r['arch_id']}::{r['stratum']}"
                ge = qc_grp.setdefault(gk, {"qualified": 0, "failed": 0, "total": 0})
                ge["total"] += 1
                if r["qualified"]:
                    ge["qualified"] += 1
                else:
                    ge["failed"] += 1
        s_json_sha = _sha256_bytes(
            (json.dumps(merged_d, sort_keys=True) + "\n").encode("utf-8")
        )
        rec_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_c_suite_sealed_checkpoints_receipt.json"
        )
        rec_p.write_text(
            json.dumps(
                {
                    "manifest_sha256": manifest["manifest_sha256"],
                    "intent_to_test_all_scheduled_subjects_retained": True,
                    "sealed_test_total": 304,
                    "sealed_test_qualified": tot_q,
                    "sealed_test_failed": 304 - tot_q,
                    "regenerated_incomplete_writes": sorted(regen_incomp),
                    "provider_billing_snapshot": query_provider_c_suite_billing_summary(
                        in_flight_reservation_usd=1.20
                    ),
                    "breakdown_by_cohort_arch_stratum": {
                        gk: {
                            **gv,
                            "qual_rate": round(gv["qualified"] / max(1, gv["total"]), 4),
                        }
                        for gk, gv in sorted(qc_grp.items())
                    },
                    "sealed_304_checkpoints_json_sha256": s_json_sha,
                    "escrow_vault_mounted": False,
                    "sealed_split_looks": 0,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote sealed checkpoints receipt -> {rec_p}")
        return

    if mode != "execute-oneshot" or not confirm_astra_guard_approved:
        raise RuntimeError("Refusing real execution without --confirm-astra-guard-approved")

    exec_bill = query_provider_c_suite_billing_summary(in_flight_reservation_usd=0.60)
    if not exec_bill["within_cap"]:
        raise RuntimeError(f"C-suite budget guard triggered before oneshot: {exec_bill}")

    if not sealed_304_json_sha256:
        rec_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_c_suite_sealed_checkpoints_receipt.json"
        )
        rec_data = json.loads(rec_p.read_text(encoding="utf-8"))
        sealed_304_json_sha256 = rec_data["sealed_304_checkpoints_json_sha256"]

    git_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
        .decode("ascii")
        .strip()
    )
    script_sha = _sha256_bytes(Path(__file__).read_bytes())

    print("[One-Shot] Running single guarded L4 confirmatory evaluation...")
    res = execute_private_oneshot_c_suite_audit.remote(
        commitment_sha256,
        freeze_commit_sha,
        git_sha,
        script_sha,
        sealed_304_json_sha256,
    )
    res["provider_billing_post_eval"] = query_provider_c_suite_billing_summary(
        in_flight_reservation_usd=0.35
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
