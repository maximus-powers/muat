"""Guarded One-Shot Sealed Evaluator & Publication Figure Renderer for Zoo-1 Phase 1.

Provides two strictly separated execution modes:
1. `--mode dummy-preflight` (DEFAULT, SAFE, ZERO SEALED/VAULT MOUNTS):
   - Mounts ONLY `muat-zoo1-dev` and throwaway `muat-zoo1-oneshot-dummy-test`
     (`0` mounts of `muat-zoo1-sealed-audit`, `0` mounts of
     `muat-zoo1-v4-evaluator-vault`, `0` attachment of
     `muat-zoo1-v4-evaluator-master`).
   - Runs canonical repo-root `ruff check` across all `Zoo-1` and repo targets.
   - Verifies all frozen SHA-256 digests (`zoo1_phase1.py`, `zoo1_compilers.py`,
     `zoo1_evaluator.py`, `frozen_dev_configs.json`, `zoo1_dev_results.json`,
     `zoo1_phase1_manifest.json`, `escrow_candidate_reserve_ids`, `340` dev/cal
     checkpoints) and full-file pre-deserialization hashes of both `v2`
     (`46e1f1d6...`) and `v1` (`a2c79dbb...`) `.pt` bundles BEFORE `torch.load`.
   - Exercises the exact guarded runner primitives:
     * Generation-format sorted-JSON `162`-checkpoint map digest check + tamper,
       missing-ID, extra-file, and wrong-bundle-digest fail-closed rejections;
     * Exact single-binding AES-256-GCM envelope opening (`key_binding ==
       "muat-zoo1-v4-evaluator-master"`, `MUAT_ZOO1_EVALUATOR_V4` = 64-byte hex,
       `AESGCM(bytes.fromhex(value)[32:])`), rejecting first-half-slice keys,
       wrong AAD, and wrong opening commitment SHA-256;
     * Real multi-container Modal race + fresh-worker recovery on throwaway
       Modal Volume (`muat-zoo1-oneshot-dummy-test`) + named Modal Dict
       (`muat-zoo1-oneshot-claim-registry`) using `Dict.put(...,
       skip_if_exists=True)` + permanent committed volume records reloaded with
       ZERO open file descriptors: two distinct Modal containers synchronize and
       race (`distinct_containers=2`, `eval_calls=1`, `1` winner, `1` rejected),
       followed by fresh separate-container retry recovery (`eval_calls=1`),
       simulated runner code-SHA change (`eval_calls=1`), simulated 7-day Dict
       expiry (`Dict.pop`) recovery from permanent volume record (`eval_calls=1`),
       and orphaned `claim.json` fail-closed rejection (`eval_calls=0`).

2. `--mode execute-real-oneshot --confirm-astra-guard-approved` (GUARDED ONE-SHOT):
   - Requires explicit `--confirm-astra-guard-approved` CLI flag after Astra
     co-signs this exact runner commit.
   - Runs inside ONE single `max_containers=1`, `retries=0` private L4 evaluator
     container mounting `muat-zoo1-dev`, `muat-zoo1-sealed-audit`, and read-only
     `muat-zoo1-v4-evaluator-vault` (`/evaluator/phase1-v4.sealed.json`) with
     `muat-zoo1-v4-evaluator-master`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

PINNED_MANIFEST_COMMIT_SHA = "c79854a0d0dc543db680ea7bad46b4e701e3e31e"
PINNED_FREEZE_COMMIT_SHA = "cfffd88a4e7c88ac4cdc170b77e90103337ba66a"
PINNED_ESCROW_SCHEMA = "muat-zoo1-phase1-evaluator-escrow-v1"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"
PROD_CLAIM_NAMESPACE = "prod_zoo1_phase1_v4"

PINNED_MANIFEST_SHA256 = (
    "25ee314f3bf2a05eb9b4ca59baa9008211fb9047e2f406a98a434d4acb7a0681"
)
PINNED_FROZEN_CONFIG_SHA256 = (
    "174c9d198bb03adf4add465cb7a707dbc4e032f4229bcea770e0ce6ee5917f5a"
)
PINNED_DEV_RESULTS_SHA256 = (
    "a077bd5ce435fdc901a7da5bc59cacd3b00de25f855bce2f7bdf852dcbdc9f6b"
)
PINNED_ESCROW_RESERVE_SHA256 = (
    "3aedcd90ce2b4040c6dca0a16b13913367d321cea0a160cd8c8a31f65e672b34"
)
PINNED_ASTRA_ESCROW_COMMITMENT_SHA256 = (
    "4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc"
)
PINNED_DEV_CKPTS_AGG_SHA256 = (
    "9d65c6d39ba70ae6f66a4a961ff7dc925e0ab225faf5fff3e09b48af40ffeaaa"
)
PINNED_SEALED_CKPTS_JSON_SHA256 = (
    "806cf041095c901a6e02cc9687dd878421203265b1109f3a0cb4d5b228738238"
)
PINNED_ZOO1_PHASE1_PY_SHA256 = (
    "47cfa75e8d81174db6da9f2650b9c7c84c09e6a6ac7c74fb188216ceb3e00554"
)
PINNED_ZOO1_COMPILERS_PY_SHA256 = (
    "42c41a462fb0cb0d0bb22c653298d12040755dcb5d8249d40caef291f352ce8c"
)
PINNED_ZOO1_EVALUATOR_PY_SHA256 = (
    "970f2fc9a7c24ac3be3ab961fbff9d7a10e90875f1f8d61d3fac63b23aca4d0e"
)
PINNED_FIT_BINDING_DIGEST = (
    "8d7abb777e8a10298b799448581e25ef9a79896a955733b6f51fb4f7b02c2e53"
)
PINNED_V2_REAL_ONLY_BUNDLE_REL = "frozen_zoo1_methods_v2_8d7abb777e8a.pt"
PINNED_V2_REAL_ONLY_BUNDLE_SHA256 = (
    "46e1f1d643501f6272375127553f16408087332eff970af71cc60c85c21dd075"
)
PINNED_V1_COMP_DISTILL_BUNDLE_REL = "frozen_zoo1_methods_v1.pt"
PINNED_V1_COMP_DISTILL_BUNDLE_SHA256 = (
    "a2c79dbb3a4ccde7d5857b264b121b081f5ec25b40118a4caa010e122ec5eda5"
)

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
        str(REPO_ROOT / "dashboard"),
        remote_path="/repo/dashboard",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/repo/milestones",
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake"],
    )
)

app = modal.App("muat-zoo1-phase1-guarded-oneshot-evaluator", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=False)
sealed_vol = modal.Volume.from_name(
    "muat-zoo1-sealed-audit", create_if_missing=False
)
vault_vol = modal.Volume.from_name(
    "muat-zoo1-v4-evaluator-vault", create_if_missing=False
)
dummy_claim_vol = modal.Volume.from_name(
    "muat-zoo1-oneshot-dummy-test", create_if_missing=True
)
claim_registry_dict = modal.Dict.from_name(
    "muat-zoo1-oneshot-claim-registry", create_if_missing=True
)


class GuardVerificationError(ValueError):
    """Raised when any pre-one-shot digest or escrow invariant fails."""


class ConcurrentOrUnfinishedClaimError(RuntimeError):
    """Raised when a commitment is already in-flight or orphaned without result."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get_modal_container_id() -> str:
    """Return unique Modal container runtime ID (`MODAL_TASK_ID` / `boot_id`)."""
    task_id = os.environ.get("MODAL_TASK_ID", "").strip()
    if task_id:
        return task_id
    boot_p = Path("/proc/sys/kernel/random/boot_id")
    if boot_p.exists():
        return boot_p.read_text(encoding="utf-8").strip()
    return f"{os.uname().nodename}:{os.getpid()}"


VERIFIED_BANK_ARRAY_KEYS = (
    "B_qc",
    "P_align",
    "X_cal_pool",
    "P_enc",
    "P_kd_512",
    "P_kd_2048",
    "P_kd_8192",
    "P_ft_96",
    "P_ft_512",
    "D_eval_dev",
    "escrow_candidate_reserve_ids",
)


def _load_and_verify_deterministic_banks(
    npz_path: Path,
    generate_pools_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Verify all 11 arrays in `banks_dev_v1.npz` match deterministic
    `generate_dev_and_reserved_row_pools(master_seed=20261210)` via
    `np.array_equal` (zero mutable-volume trust).
    """
    import numpy as np

    if not npz_path.exists():
        raise GuardVerificationError(f"Missing banks file: {npz_path}")
    det_pools = generate_pools_fn(master_seed=20261210)
    if (
        det_pools["escrow_candidate_reserve_sha256"]
        != PINNED_ESCROW_RESERVE_SHA256
    ):
        raise GuardVerificationError(
            "Deterministic escrow reserve SHA-256 mismatch!"
        )
    with np.load(npz_path) as banks_npz:
        loaded_banks = {k: banks_npz[k].copy() for k in banks_npz.files}
    if "P_audit_sealed" in loaded_banks:
        raise GuardVerificationError("Unexpected P_audit_sealed in dev banks!")
    missing_keys = [
        k for k in VERIFIED_BANK_ARRAY_KEYS if k not in loaded_banks
    ]
    if missing_keys:
        raise GuardVerificationError(f"Missing bank arrays: {missing_keys}")
    for k in VERIFIED_BANK_ARRAY_KEYS:
        if not np.array_equal(loaded_banks[k], det_pools[k]):
            raise GuardVerificationError(
                f"Mutable-volume bank mismatch on {k!r} vs deterministic seed!"
            )
    if (
        _sha256_bytes(loaded_banks["escrow_candidate_reserve_ids"].tobytes())
        != PINNED_ESCROW_RESERVE_SHA256
    ):
        raise GuardVerificationError(
            "Escrow candidate reserve SHA-256 mismatch!"
        )
    return {k: det_pools[k].copy() for k in VERIFIED_BANK_ARRAY_KEYS}


def _verify_pinned_repo_files(repo_dir: Path) -> dict[str, str]:
    """Verify byte-exact SHA-256 digests of all frozen repo code & config files."""
    expected_files = {
        "model_zoo/dataset_generation/zoo1_phase1.py": (
            PINNED_ZOO1_PHASE1_PY_SHA256
        ),
        "model_zoo/dataset_generation/zoo1_compilers.py": (
            PINNED_ZOO1_COMPILERS_PY_SHA256
        ),
        "model_zoo/dataset_generation/zoo1_evaluator.py": (
            PINNED_ZOO1_EVALUATOR_PY_SHA256
        ),
        "milestones/06_empirical_and_open_llms/zoo1_phase1_manifest.json": (
            PINNED_MANIFEST_SHA256
        ),
        "milestones/06_empirical_and_open_llms/frozen_dev_configs.json": (
            PINNED_FROZEN_CONFIG_SHA256
        ),
        "milestones/06_empirical_and_open_llms/zoo1_dev_results.json": (
            PINNED_DEV_RESULTS_SHA256
        ),
    }
    observed: dict[str, str] = {}
    for rel, exp_sha in expected_files.items():
        fpath = repo_dir / rel
        if not fpath.exists():
            raise GuardVerificationError(f"Missing pinned file: {rel}")
        actual = _sha256_bytes(fpath.read_bytes())
        if actual != exp_sha:
            raise GuardVerificationError(
                f"SHA-256 mismatch on {rel}: {actual} != {exp_sha}"
            )
        observed[rel] = actual
    return observed


def _read_and_pin_bundle_bytes_before_load(
    bundle_path: Path, expected_sha256: str
) -> tuple[dict[str, Any], int, str]:
    """Read entire `.pt` bundle into memory (closing file immediately) and verify
    full-file SHA-256 BEFORE `torch.load`.
    """
    import torch

    if not bundle_path.exists():
        raise GuardVerificationError(f"Missing bundle: {bundle_path}")
    raw_bytes = bundle_path.read_bytes()
    actual_sha = _sha256_bytes(raw_bytes)
    if actual_sha != expected_sha256:
        raise GuardVerificationError(
            f"Pre-deserialization bundle hash mismatch for {bundle_path.name}: "
            f"{actual_sha} != {expected_sha256}"
        )
    loaded = torch.load(
        io.BytesIO(raw_bytes), map_location="cpu", weights_only=False
    )
    if not isinstance(loaded, dict):
        raise GuardVerificationError(f"Invalid bundle object in {bundle_path}")
    return loaded, len(raw_bytes), actual_sha


def _verify_sealed_checkpoints_generation_json_sha256(
    sealed_root: Path,
    manifest: dict[str, Any],
    expected_json_sha256: str,
) -> tuple[str, int]:
    """Verify exact 162 `sealed_test` checkpoints using the generation format:
    `SHA256((json.dumps({sid: sha256(bytes)}, sort_keys=True) + "\\n").encode("utf-8"))`
    including Python default spaces, and forbid missing or extra `.pt` files.
    """
    sealed_subjs = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] == "sealed_test"
    ]
    expected_ids = [s["subject_id"] for s in sealed_subjs]
    if len(expected_ids) != 162 or len(set(expected_ids)) != 162:
        raise GuardVerificationError(
            f"Expected 162 unique manifest sealed_test IDs, got {len(expected_ids)}"
        )

    expected_paths: set[Path] = set()
    sha_by_id: dict[str, str] = {}
    for subj in sealed_subjs:
        sid = subj["subject_id"]
        cpath = (
            sealed_root
            / "checkpoints"
            / subj["manifest"]
            / "sealed_test"
            / f"{sid}.pt"
        )
        if not cpath.exists():
            raise GuardVerificationError(f"Missing sealed checkpoint: {cpath}")
        expected_paths.add(cpath.resolve())
        sha_by_id[sid] = _sha256_bytes(cpath.read_bytes())

    actual_files: set[Path] = set()
    ckpts_dir = sealed_root / "checkpoints"
    if ckpts_dir.exists():
        for p_pt in ckpts_dir.rglob("*.pt"):
            actual_files.add(p_pt.resolve())
    if actual_files != expected_paths:
        extra = sorted(str(p.name) for p in (actual_files - expected_paths))
        missing = sorted(str(p.name) for p in (expected_paths - actual_files))
        raise GuardVerificationError(
            f"Sealed checkpoint file-set mismatch: extra={extra}, missing={missing}"
        )

    serialized = (json.dumps(sha_by_id, sort_keys=True) + "\n").encode("utf-8")
    agg_sha = _sha256_bytes(serialized)
    if agg_sha != expected_json_sha256:
        raise GuardVerificationError(
            f"Sealed checkpoints generation-JSON digest mismatch: "
            f"{agg_sha} != {expected_json_sha256}"
        )
    return agg_sha, len(sha_by_id)


def _extract_validated_aes256_key(
    key_binding: Any, env_map: Mapping[str, str]
) -> bytes:
    """Single validated escrow key binding (zero guessing or env scanning):
    `key_binding == "muat-zoo1-v4-evaluator-master"` (exact string),
    `env["MUAT_ZOO1_EVALUATOR_V4"]` = hex of exactly 64 bytes (`128` hex chars),
    `AESGCM` key = `bytes.fromhex(value)[32:]` (last 32 bytes).
    """
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise GuardVerificationError(
            f"Unexpected key_binding: expected exact string {PINNED_KEY_BINDING!r}"
        )
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise GuardVerificationError(
            f"Missing required secret env {PINNED_EVALUATOR_SECRET_ENV}"
        )
    try:
        master_64 = bytes.fromhex(raw_hex)
    except ValueError as exc:
        raise GuardVerificationError(
            f"{PINNED_EVALUATOR_SECRET_ENV} is not valid hex"
        ) from exc
    if len(master_64) != 64:
        raise GuardVerificationError(
            f"{PINNED_EVALUATOR_SECRET_ENV} must decode to exactly 64 bytes, "
            f"got {len(master_64)}"
        )
    aes_key = master_64[32:]
    assert len(aes_key) == 32
    return aes_key


def _verify_public_escrow_envelope_header(
    envelope_path: Path,
    expected_schema: str = PINNED_ESCROW_SCHEMA,
    expected_commit: str = PINNED_MANIFEST_COMMIT_SHA,
    expected_pool_sha256: str = PINNED_ESCROW_RESERVE_SHA256,
    expected_manifest_sha256: str = PINNED_MANIFEST_SHA256,
    env: Mapping[str, str] | None = None,
) -> None:
    """Validate public outer JSON header, AAD, and secret format WITHOUT
    decrypting or materializing any private rows (`0` opens).
    """
    if not envelope_path.exists():
        raise GuardVerificationError(f"Missing escrow envelope: {envelope_path}")
    env_map = os.environ if env is None else env
    env_obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for req_f in (
        "key_binding",
        "iv_hex",
        "aad_base64",
        "ciphertext_and_tag_base64",
    ):
        if req_f not in env_obj:
            raise GuardVerificationError(f"Envelope missing field: {req_f}")
    expected_aad = (
        f"{expected_schema}|{expected_commit}|"
        f"{expected_pool_sha256}|{expected_manifest_sha256}"
    ).encode("ascii")
    if base64.b64decode(env_obj["aad_base64"]) != expected_aad:
        raise GuardVerificationError("Envelope public AAD mismatch!")
    if len(bytes.fromhex(env_obj["iv_hex"])) != 12:
        raise GuardVerificationError("Envelope iv_hex must be 12 bytes!")
    if len(base64.b64decode(env_obj["ciphertext_and_tag_base64"])) <= 16:
        raise GuardVerificationError("Envelope ciphertext_and_tag too short!")
    _ = _extract_validated_aes256_key(env_obj["key_binding"], env_map)


def _verify_entrypoint_ast_decrypt_placement(script_path: Path) -> dict[str, int]:
    """Verify via Python AST that inside `execute_private_oneshot_sealed_audit`,
    `_decrypt_and_verify_escrow_envelope` is called ONLY inside
    `_run_private_evaluation_once` (`outer_calls == 0`, `callback_calls == 1`).
    """
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "execute_private_oneshot_sealed_audit"
        ):
            target_fn = node
            break
    if target_fn is None:
        raise GuardVerificationError("Missing execute_private_oneshot_sealed_audit")

    callback_fn: ast.FunctionDef | None = None
    outer_calls = 0

    for stmt in target_fn.body:
        if (
            isinstance(stmt, ast.FunctionDef)
            and stmt.name == "_run_private_evaluation_once"
        ):
            callback_fn = stmt
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "_decrypt_and_verify_escrow_envelope"
            ):
                outer_calls += 1

    if callback_fn is None:
        raise GuardVerificationError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(callback_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_escrow_envelope"
    )
    if outer_calls != 0 or cb_calls != 1:
        raise GuardVerificationError(
            f"Bad decrypt placement: outer={outer_calls}, callback={cb_calls}"
        )
    return {"outer_decrypt_calls": outer_calls, "callback_decrypt_calls": cb_calls}


def _decrypt_and_verify_escrow_envelope(
    envelope_path: Path,
    reserve_ids_set: set[int],
    index_to_sequences_fn: Callable[[Any], Any],
    expected_commitment_sha256: str = PINNED_ASTRA_ESCROW_COMMITMENT_SHA256,
    expected_schema: str = PINNED_ESCROW_SCHEMA,
    expected_commit: str = PINNED_MANIFEST_COMMIT_SHA,
    expected_pool_sha256: str = PINNED_ESCROW_RESERVE_SHA256,
    expected_manifest_sha256: str = PINNED_MANIFEST_SHA256,
    env: Mapping[str, str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Authenticate and decrypt `phase1-v4.sealed.json` strictly in-memory.

    Returns `(p_audit_sealed_seqs, public_safe_verification_receipt)`.
    Never returns `nonce`, opening bytes, or any row IDs.
    """
    import numpy as np
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if not envelope_path.exists():
        raise GuardVerificationError(f"Missing escrow envelope: {envelope_path}")

    env_map = os.environ if env is None else env
    env_obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for req_f in (
        "key_binding",
        "iv_hex",
        "aad_base64",
        "ciphertext_and_tag_base64",
    ):
        if req_f not in env_obj:
            raise GuardVerificationError(f"Envelope missing field: {req_f}")

    expected_aad = (
        f"{expected_schema}|{expected_commit}|"
        f"{expected_pool_sha256}|{expected_manifest_sha256}"
    ).encode("ascii")
    aad_bytes = base64.b64decode(env_obj["aad_base64"])
    if aad_bytes != expected_aad:
        raise GuardVerificationError(
            "Envelope AAD does not match pinned schema|commit|pool|manifest!"
        )

    aes_key = _extract_validated_aes256_key(env_obj["key_binding"], env_map)
    iv_bytes = bytes.fromhex(env_obj["iv_hex"])
    ct_and_tag = base64.b64decode(env_obj["ciphertext_and_tag_base64"])

    try:
        opening_bytes = AESGCM(aes_key).decrypt(iv_bytes, ct_and_tag, aad_bytes)
    except InvalidTag as exc:
        raise GuardVerificationError(
            "AES-256-GCM authentication failed under validated 64B[32:] key!"
        ) from exc

    opening_sha = _sha256_bytes(opening_bytes)
    if opening_sha != expected_commitment_sha256:
        raise GuardVerificationError(
            f"Decrypted opening SHA-256 mismatch: "
            f"{opening_sha} != {expected_commitment_sha256}"
        )

    opening_obj = json.loads(opening_bytes.decode("ascii"))
    canonical_reencoded = json.dumps(
        opening_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if canonical_reencoded != opening_bytes:
        raise GuardVerificationError(
            "Decrypted opening bytes are not exact compact canonical ASCII JSON!"
        )

    if (
        opening_obj.get("schema") != expected_schema
        or opening_obj.get("commit") != expected_commit
        or opening_obj.get("candidate_pool_sha256") != expected_pool_sha256
        or opening_obj.get("manifest_sha256") != expected_manifest_sha256
        or "nonce" not in opening_obj
        or "row_ids_by_prefix" not in opening_obj
    ):
        raise GuardVerificationError("Decrypted opening metadata mismatch!")

    by_pref = opening_obj["row_ids_by_prefix"]
    if set(by_pref.keys()) != {"8", "9", "10"}:
        raise GuardVerificationError("row_ids_by_prefix keys must be '8','9','10'!")

    concat_ids: list[int] = []
    for p_key, p_int in (("8", 8), ("9", 9), ("10", 10)):
        raw_list = by_pref[p_key]
        if not isinstance(raw_list, list) or len(raw_list) != 1024:
            raise GuardVerificationError(
                f"Prefix {p_key} must contain 1024 IDs, got {len(raw_list)}"
            )
        int_ids = [int(x) for x in raw_list]
        if int_ids != sorted(int_ids) or len(set(int_ids)) != 1024:
            raise GuardVerificationError(
                f"Prefix {p_key} IDs must be strictly sorted and unique!"
            )
        if not set(int_ids).issubset(reserve_ids_set):
            raise GuardVerificationError(
                f"Prefix {p_key} contains IDs outside escrow_candidate_reserve!"
            )
        seqs_p = index_to_sequences_fn(np.asarray(int_ids, dtype=np.int64))
        if seqs_p.shape != (1024, 7) or not np.all(seqs_p[:, 0] == p_int):
            raise GuardVerificationError(
                f"Prefix {p_key} decoded sequence prefix mismatch!"
            )
        concat_ids.extend(int_ids)

    if len(set(concat_ids)) != 3072:
        raise GuardVerificationError("Global 3,072 row IDs are not unique!")

    eval_seqs = index_to_sequences_fn(np.asarray(concat_ids, dtype=np.int64))
    if eval_seqs.shape != (3072, 7):
        raise GuardVerificationError(f"Unexpected eval_seqs shape: {eval_seqs.shape}")

    del opening_bytes
    del opening_obj

    safe_receipt = {
        "envelope_aad_verified": True,
        "key_binding_verified": PINNED_KEY_BINDING,
        "opening_commitment_sha256_verified": True,
        "commitment_sha256": expected_commitment_sha256,
        "total_rows": 3072,
        "rows_per_prefix": {"8": 1024, "9": 1024, "10": 1024},
        "all_rows_verified_in_escrow_reserve": True,
        "private_nonce_and_row_ids_redacted": True,
    }
    return eval_seqs, safe_receipt


def _assert_pure_aggregates_no_leakage(
    obj: Any,
    forbidden_strings: set[str] | None = None,
    path: str = "root",
) -> None:
    """Recursively verify output contains ONLY aggregate JSON primitives/containers
    (no numpy arrays, no tensors, no raw 3,072-row lists, no nonces, no logits).
    """
    forbidden_keys = {
        "m13_eval_logits",
        "m2_eval_logits",
        "raw_episode_logits",
        "row_ids_by_prefix",
        "p_audit_sealed",
        "eval_seqs",
        "nonce",
        "opening_bytes",
    }
    if obj is None or isinstance(obj, (bool, int, float)):
        return
    if isinstance(obj, str):
        if forbidden_strings and any(fs in obj for fs in forbidden_strings if fs):
            raise GuardVerificationError(f"Forbidden secret string at {path}!")
        return
    if isinstance(obj, list):
        if len(obj) > 64:
            raise GuardVerificationError(
                f"Refusing list of length {len(obj)} > 64 at {path} (possible leak)"
            )
        for idx, item in enumerate(obj):
            _assert_pure_aggregates_no_leakage(
                item, forbidden_strings, f"{path}[{idx}]"
            )
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise GuardVerificationError(f"Non-string dict key at {path}")
            if k in forbidden_keys:
                raise GuardVerificationError(f"Forbidden key '{k}' at {path}!")
            _assert_pure_aggregates_no_leakage(
                v, forbidden_strings, f"{path}.{k}"
            )
        return
    raise GuardVerificationError(
        f"Non-JSON-primitive type {type(obj).__name__} at {path}!"
    )


def _execute_cross_container_durable_claim(
    claim_root: Path,
    claim_vol: modal.Volume,
    claim_dict: modal.Dict,
    namespace: str,
    commitment_sha256: str,
    evaluate_once_fn: Callable[[], dict[str, Any]],
    caller_tag: str = "default",
) -> dict[str, Any]:
    """Cross-container atomic claim + permanent volume record (0 open descriptors):

    1. Calls `claim_vol.reload()` with ZERO open file descriptors on `claim_vol`.
       If `recorded_aggregate_result.json` exists under
       `<claim_root>/_oneshot_claims/<namespace>/<commitment_sha256>/`, returns
       the cached evaluation (`fresh_evaluation_executed=False`) and refreshes
       `claim_dict.put(..., skip_if_exists=True)` (handling 7-day Dict expiry).
       If `claim.json` exists without `recorded_aggregate_result.json`, fails
       closed (`ConcurrentOrUnfinishedClaimError`, `0` extra evaluations).
    2. Atomically claims `dict_key = f"{namespace}:{commitment_sha256}"` across
       all Modal containers via `claim_dict.put(dict_key, ..., skip_if_exists=True)`.
       Keying uses ONLY `(namespace, commitment_sha256)` — never runner code SHA!
       If `put` returns `False`, reloads `claim_vol` (0 open descriptors): returns
       cached result if already committed, else raises
       `ConcurrentOrUnfinishedClaimError` (`0` extra evaluations).
    3. Winner reloads `claim_vol` once more (0 open descriptors) to guard against
       post-Dict-expiry permanent claims, writes & closes `claim.json`, and calls
       `claim_vol.commit()` BEFORE executing `evaluate_once_fn()`.
    4. Executes `evaluate_once_fn()`, verifies `_assert_pure_aggregates_no_leakage`,
       atomically writes & closes `recorded_aggregate_result.json`, commits
       `claim_vol.commit()`, marks `claim_dict[dict_key]` completed, and returns.
    """
    dict_key = f"{namespace}:{commitment_sha256}"
    claim_dir = claim_root / "_oneshot_claims" / namespace / commitment_sha256
    result_path = claim_dir / "recorded_aggregate_result.json"
    claim_path = claim_dir / "claim.json"

    # Step 1: Check permanent volume record with ZERO open descriptors
    claim_vol.reload()
    if result_path.exists():
        recorded = json.loads(result_path.read_text(encoding="utf-8"))
        _assert_pure_aggregates_no_leakage(recorded)
        claim_dict.put(
            dict_key,
            {"status": "completed", "commitment_sha256": commitment_sha256},
            skip_if_exists=True,
        )
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": recorded,
        }
    if claim_path.exists():
        raise ConcurrentOrUnfinishedClaimError(
            f"PERMANENT_VOLUME_CLAIM_EXISTS_WITHOUT_RESULT for {dict_key}"
        )

    # Step 2: Server-side atomic conditional claim across independent containers
    inv_token = f"{_get_modal_container_id()}:{os.getpid()}:{time.time_ns()}"
    won_claim = claim_dict.put(
        dict_key,
        {
            "status": "in_flight",
            "token": inv_token,
            "commitment_sha256": commitment_sha256,
            "initial_caller_tag": caller_tag,
        },
        skip_if_exists=True,
    )
    if not won_claim:
        claim_vol.reload()
        if result_path.exists():
            recorded = json.loads(result_path.read_text(encoding="utf-8"))
            _assert_pure_aggregates_no_leakage(recorded)
            return {
                "fresh_evaluation_executed": False,
                "recovered_from_durable_claim": True,
                "commitment_sha256": commitment_sha256,
                "result": recorded,
            }
        raise ConcurrentOrUnfinishedClaimError(
            f"ATOMIC_DICT_CLAIM_CONTENDER_REJECTED for {dict_key}"
        )

    # Step 3: Post-claim permanent volume check (guards against 7-day Dict expiry)
    claim_vol.reload()
    if result_path.exists():
        recorded = json.loads(result_path.read_text(encoding="utf-8"))
        _assert_pure_aggregates_no_leakage(recorded)
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": recorded,
        }
    if claim_path.exists():
        raise ConcurrentOrUnfinishedClaimError(
            f"POST_EXPIRY_PERMANENT_CLAIM_WITHOUT_RESULT for {dict_key}"
        )

    claim_dir.mkdir(parents=True, exist_ok=True)
    claim_path.write_text(
        json.dumps(
            {
                "commitment_sha256": commitment_sha256,
                "namespace": namespace,
                "token": inv_token,
                "initial_caller_tag": caller_tag,
                "claimed_at_unix": round(time.time(), 3),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    claim_vol.commit()

    # Step 4: Execute once, validate aggregate-only payload, commit permanent record
    agg_result = evaluate_once_fn()
    _assert_pure_aggregates_no_leakage(agg_result)

    tmp_res = claim_dir / f".tmp_result_{os.getpid()}.json"
    tmp_res.write_text(
        json.dumps(agg_result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(str(tmp_res), str(result_path))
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
        "result": agg_result,
    }


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=180,
    max_containers=4,
    retries=0,
    volumes={"/vol/dummy_claims": dummy_claim_vol},
)
def dummy_independent_container_claim_worker(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Independent Modal container worker exercising
    `_execute_cross_container_durable_claim` on real Modal Volume + real Modal
    Dict storage (identical backend to production).
    """
    ns = str(payload["namespace"])
    commit_sha = str(payload["commitment_sha256"])
    caller_tag = str(payload["caller_tag"])
    worker_slot = payload.get("race_slot")
    container_node = _get_modal_container_id()

    # Cross-container rendezvous so two distinct Modal containers race head-to-head
    if worker_slot is not None:
        claim_registry_dict[f"{ns}:ready_{worker_slot}"] = container_node
        deadline = time.perf_counter() + 25.0
        while time.perf_counter() < deadline:
            r0 = claim_registry_dict.get(f"{ns}:ready_0")
            r1 = claim_registry_dict.get(f"{ns}:ready_1")
            if r0 is not None and r1 is not None:
                break
            time.sleep(0.02)

    local_opens = 0
    local_scores = 0

    def _dummy_eval_once() -> dict[str, Any]:
        nonlocal local_opens, local_scores
        op_tok = f"{container_node}:{os.getpid()}:{time.time_ns()}"
        local_opens += 1
        claim_registry_dict[f"{ns}:open:{op_tok}"] = 1
        local_scores += 1
        claim_registry_dict[f"{ns}:exec:{op_tok}"] = 1
        time.sleep(float(payload.get("eval_sleep_sec", 0.5)))
        return {
            "split": "dummy_cross_container_test",
            "eval_bank_rows": 3072,
            "headline_acc": 0.9969,
            "winner_container_node": container_node,
        }

    try:
        out = _execute_cross_container_durable_claim(
            claim_root=Path("/vol/dummy_claims"),
            claim_vol=dummy_claim_vol,
            claim_dict=claim_registry_dict,
            namespace=ns,
            commitment_sha256=commit_sha,
            evaluate_once_fn=_dummy_eval_once,
            caller_tag=caller_tag,
        )
        return {
            "status": "ok",
            "container_node": container_node,
            "open_score_counts": [local_opens, local_scores],
            "fresh_evaluation_executed": out["fresh_evaluation_executed"],
            "recovered_from_durable_claim": out["recovered_from_durable_claim"],
            "result": out["result"],
        }
    except ConcurrentOrUnfinishedClaimError as exc:
        return {
            "status": "rejected_claim",
            "container_node": container_node,
            "open_score_counts": [local_opens, local_scores],
            "error": str(exc),
        }


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=180,
    max_containers=1,
    retries=0,
    volumes={"/vol/dummy_claims": dummy_claim_vol},
)
def dummy_fresh_container_postcheck_and_cleanup(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Separate fresh Modal container verifying cached retry, changed code-SHA,
    post-Dict-expiry (`Dict.pop`) volume recovery, orphaned-claim rejection, and
    throwaway namespace cleanup.
    """
    ns = str(payload["namespace"])
    commit_sha = str(payload["commitment_sha256"])
    orphan_sha = str(payload["orphan_commitment_sha256"])
    container_node = _get_modal_container_id()
    claim_root = Path("/vol/dummy_claims")

    extra_opens = 0
    extra_scores = 0

    def _should_never_run() -> dict[str, Any]:
        nonlocal extra_opens, extra_scores
        extra_opens += 1
        extra_scores += 1
        return {"unexpected_fresh_eval": True}

    # 1. Fresh worker retry recovers exact winner result (`(0, 0)` open/score)
    retry_out = _execute_cross_container_durable_claim(
        claim_root=claim_root,
        claim_vol=dummy_claim_vol,
        claim_dict=claim_registry_dict,
        namespace=ns,
        commitment_sha256=commit_sha,
        evaluate_once_fn=_should_never_run,
        caller_tag="fresh_worker_retry_v1",
    )
    assert retry_out["fresh_evaluation_executed"] is False
    assert retry_out["recovered_from_durable_claim"] is True
    assert (extra_opens, extra_scores) == (0, 0)

    # 2. Simulated runner code-SHA change still recovers (`(0, 0)` open/score)
    changed_sha_out = _execute_cross_container_durable_claim(
        claim_root=claim_root,
        claim_vol=dummy_claim_vol,
        claim_dict=claim_registry_dict,
        namespace=ns,
        commitment_sha256=commit_sha,
        evaluate_once_fn=_should_never_run,
        caller_tag="simulated_modified_runner_code_sha_999",
    )
    assert changed_sha_out["fresh_evaluation_executed"] is False
    assert changed_sha_out["recovered_from_durable_claim"] is True
    assert changed_sha_out["result"] == retry_out["result"]
    assert (extra_opens, extra_scores) == (0, 0)

    # 3. Simulate 7-day Modal Dict expiry (`pop`) -> `(0, 0)` open/score!
    dict_key = f"{ns}:{commit_sha}"
    claim_registry_dict.pop(dict_key, None)
    post_expiry_out = _execute_cross_container_durable_claim(
        claim_root=claim_root,
        claim_vol=dummy_claim_vol,
        claim_dict=claim_registry_dict,
        namespace=ns,
        commitment_sha256=commit_sha,
        evaluate_once_fn=_should_never_run,
        caller_tag="post_7day_dict_expiry_retry",
    )
    assert post_expiry_out["fresh_evaluation_executed"] is False
    assert post_expiry_out["recovered_from_durable_claim"] is True
    assert post_expiry_out["result"] == retry_out["result"]
    assert (extra_opens, extra_scores) == (0, 0)

    # 4. Orphaned permanent volume `claim.json` without `result` -> `(0, 0)`!
    dummy_claim_vol.reload()
    orphan_dir = claim_root / "_oneshot_claims" / ns / orphan_sha
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "claim.json").write_text(
        '{"crashed_in_flight": true}\n', encoding="utf-8"
    )
    dummy_claim_vol.commit()
    claim_registry_dict.pop(f"{ns}:{orphan_sha}", None)

    orphan_rejected = False
    try:
        _execute_cross_container_durable_claim(
            claim_root=claim_root,
            claim_vol=dummy_claim_vol,
            claim_dict=claim_registry_dict,
            namespace=ns,
            commitment_sha256=orphan_sha,
            evaluate_once_fn=_should_never_run,
            caller_tag="orphan_retry",
        )
    except ConcurrentOrUnfinishedClaimError:
        orphan_rejected = True
    assert orphan_rejected and (extra_opens, extra_scores) == (0, 0)

    # Count total actual `(open, exec)` executions recorded in Dict
    dict_all_keys = list(claim_registry_dict.keys())
    open_keys = [
        k for k in dict_all_keys if str(k).startswith(f"{ns}:open:")
    ]
    exec_keys = [
        k for k in dict_all_keys if str(k).startswith(f"{ns}:exec:")
    ]
    all_ns_keys = [k for k in dict_all_keys if str(k).startswith(f"{ns}:")]
    for k_del in all_ns_keys:
        claim_registry_dict.pop(k_del, None)

    dummy_claim_vol.reload()
    ns_dir = claim_root / "_oneshot_claims" / ns
    if ns_dir.exists():
        shutil.rmtree(ns_dir)
        dummy_claim_vol.commit()

    return {
        "fresh_postcheck_container_node": container_node,
        "recorded_winner_result": retry_out["result"],
        "total_open_executions_across_all_containers": len(open_keys),
        "total_eval_executions_across_all_containers": len(exec_keys),
        "cached_retry_open_score_counts": [0, 0],
        "changed_sha_open_score_counts": [0, 0],
        "post_expiry_open_score_counts": [0, 0],
        "orphan_open_score_counts": [0, 0],
        "postcheck_extra_eval_calls": extra_scores,
        "fresh_worker_retry_recovered": True,
        "changed_code_sha_retry_recovered": True,
        "post_dict_expiry_volume_recovery_verified": True,
        "orphaned_claim_fail_closed_verified": True,
        "throwaway_namespace_cleaned": True,
    }


def _compute_nominal_audit_bank_separation(
    eval_seqs: Any, evaluate_nominal_recipe_fn: Callable[[Any, Any], Any]
) -> dict[str, Any]:
    """Compute aggregate-only pairwise nominal recipe disagreement on `eval_seqs`
    across BOTH Manifest M-13 (`12` active triples) and Manifest M-2 (`19`
    inactive/single/pair recipes).
    """
    import numpy as np

    n_tot = int(eval_seqs.shape[0])
    m13_triples = [
        (a, b, c) for a in (1, 2, 3) for b in (1, 2) for c in (1, 2)
    ]
    preds_m13 = {r: evaluate_nominal_recipe_fn(r, eval_seqs) for r in m13_triples}
    min_m13 = n_tot
    for i, r1 in enumerate(m13_triples):
        for r2 in m13_triples[i + 1 :]:
            min_m13 = min(min_m13, int(np.sum(preds_m13[r1] != preds_m13[r2])))

    m2_recipes = [
        (a, b, c)
        for a in (0, 1, 3)
        for b in (0, 1, 2)
        for c in (0, 1, 2)
        if (int(a != 0) + int(b != 0) + int(c != 0)) <= 2
    ]
    preds_m2 = {r: evaluate_nominal_recipe_fn(r, eval_seqs) for r in m2_recipes}
    min_m2 = n_tot
    for i, r1 in enumerate(m2_recipes):
        for r2 in m2_recipes[i + 1 :]:
            min_m2 = min(min_m2, int(np.sum(preds_m2[r1] != preds_m2[r2])))

    return {
        "eval_bank_rows": n_tot,
        "rows_per_prefix": n_tot // 3,
        "m13_active_triples_checked": len(m13_triples),
        "m13_min_pairwise_disagreement_rows": min_m13,
        "m13_min_within_prefix_disagreement_fraction": round(
            min_m13 / max(1, n_tot // 3), 5
        ),
        "m2_inactive_single_pair_recipes_checked": len(m2_recipes),
        "m2_min_pairwise_disagreement_rows": min_m2,
        "m2_min_within_prefix_disagreement_fraction": round(
            min_m2 / max(1, n_tot // 3), 5
        ),
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def run_dummy_guard_preflight() -> dict[str, Any]:
    """Execute full read-only dev pin check + synthetic envelope/digest tests +
    multi-container real Modal Volume/Dict concurrency & fresh-worker recovery race.
    Mounts ONLY `muat-zoo1-dev` (`0` sealed mounts, `0` vault mounts, `0` secrets).
    """
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import numpy as np
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from model_zoo.dataset_generation.zoo1_evaluator import (
        compute_split_checkpoints_aggregate_sha256,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        evaluate_nominal_recipe,
        generate_dev_and_reserved_row_pools,
        index_to_sequences,
    )

    # 1. Canonical repo-root Ruff lint (`cwd=/repo`) across all 8 Zoo-1 files
    zoo1_targets = [
        "model_zoo/dataset_generation/zoo1_phase1.py",
        "model_zoo/dataset_generation/zoo1_compilers.py",
        "model_zoo/dataset_generation/zoo1_evaluator.py",
        "milestones/scripts/modal_zoo1_sentinel_and_manifest.py",
        "milestones/scripts/modal_zoo1_train_cal_gen.py",
        "milestones/scripts/modal_zoo1_dev_and_sealed_gen.py",
        "milestones/scripts/modal_zoo1_dev_experiments.py",
        "milestones/scripts/modal_zoo1_guarded_oneshot_runner.py",
    ]
    all_targets = [
        "model_zoo/dataset_generation/zoo_factory.py",
        "dashboard/modal_app.py",
        "milestones/scripts/ci_verify.py",
        "milestones/scripts/modal_zoo0_sprint0.py",
        "milestones/scripts/modal_m4_benchmarks_and_figures.py",
        *zoo1_targets,
    ]
    for cmd in (
        ["ruff", "check", *zoo1_targets],
        [
            "ruff",
            "check",
            "--select",
            "E,F,I,W,UP,B,FURB,PLW",
            *all_targets,
        ],
    ):
        proc = subprocess.run(
            cmd, cwd="/repo", capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "stage": "ruff_check",
                "error": (proc.stdout + "\n" + proc.stderr).strip(),
            }

    # 2. Verify all frozen repo files & AST decrypt-inside-callback placement
    ast_placement = _verify_entrypoint_ast_decrypt_placement(
        Path("/repo") / "milestones/scripts/modal_zoo1_guarded_oneshot_runner.py"
    )
    pinned_files = _verify_pinned_repo_files(Path("/repo"))
    dev_res_obj = json.loads(
        (
            Path("/repo")
            / "milestones/06_empirical_and_open_llms/zoo1_dev_results.json"
        ).read_text(encoding="utf-8")
    )
    _assert_pure_aggregates_no_leakage(dev_res_obj["dev_val_evaluation"])
    manifest = build_and_verify_zoo1_manifest()
    m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    assert _sha256_bytes(m_bytes) == PINNED_MANIFEST_SHA256

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    v2_bundle, v2_size, v2_sha = _read_and_pin_bundle_bytes_before_load(
        dev_root / PINNED_V2_REAL_ONLY_BUNDLE_REL,
        PINNED_V2_REAL_ONLY_BUNDLE_SHA256,
    )
    assert v2_bundle.get("fit_binding_digest") == PINNED_FIT_BINDING_DIGEST
    assert v2_bundle.get("sampler_mode") == "real_train_cal_teachers_only"

    _v1_bundle, v1_size, v1_sha = _read_and_pin_bundle_bytes_before_load(
        dev_root / PINNED_V1_COMP_DISTILL_BUNDLE_REL,
        PINNED_V1_COMP_DISTILL_BUNDLE_SHA256,
    )

    verified_banks = _load_and_verify_deterministic_banks(
        dev_root / "banks_dev_v1.npz",
        generate_dev_and_reserved_row_pools,
    )
    reserve_ids_arr = verified_banks["escrow_candidate_reserve_ids"]
    reserve_set = set(reserve_ids_arr.reshape(-1).tolist())

    dev_cal_subjs = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] in ("train_cal", "dev_val")
    ]
    dev_agg_sha = compute_split_checkpoints_aggregate_sha256(
        dev_root, dev_cal_subjs
    )
    assert dev_agg_sha == PINNED_DEV_CKPTS_AGG_SHA256

    # 3. Test generation-format sorted-JSON 162-checkpoint digest & exact 64B[32:] key
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_dir = Path(tmp_s)
        fake_sealed = tmp_dir / "fake_sealed"
        sealed_subjs = [
            s
            for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
            if s["split"] == "sealed_test"
        ]
        fake_map: dict[str, str] = {}
        first_ckpt_path: Path | None = None
        for idx, subj in enumerate(sealed_subjs):
            cp = (
                fake_sealed
                / "checkpoints"
                / subj["manifest"]
                / "sealed_test"
                / f"{subj['subject_id']}.pt"
            )
            cp.parent.mkdir(parents=True, exist_ok=True)
            payload_b = f"dummy_ckpt_{idx}_{subj['subject_id']}".encode()
            cp.write_bytes(payload_b)
            fake_map[subj["subject_id"]] = _sha256_bytes(payload_b)
            if first_ckpt_path is None:
                first_ckpt_path = cp

        expected_fake_json_sha = _sha256_bytes(
            (json.dumps(fake_map, sort_keys=True) + "\n").encode("utf-8")
        )
        obs_sha, obs_cnt = _verify_sealed_checkpoints_generation_json_sha256(
            fake_sealed, manifest, expected_fake_json_sha
        )
        assert obs_sha == expected_fake_json_sha and obs_cnt == 162

        wrong_bundle_rejected = False
        try:
            _read_and_pin_bundle_bytes_before_load(
                dev_root / PINNED_V2_REAL_ONLY_BUNDLE_REL, "0" * 64
            )
        except GuardVerificationError:
            wrong_bundle_rejected = True
        assert wrong_bundle_rejected

        assert first_ckpt_path is not None
        orig_b = first_ckpt_path.read_bytes()
        first_ckpt_path.write_bytes(orig_b + b"X")
        tamper_rejected = False
        try:
            _verify_sealed_checkpoints_generation_json_sha256(
                fake_sealed, manifest, expected_fake_json_sha
            )
        except GuardVerificationError:
            tamper_rejected = True
        assert tamper_rejected
        first_ckpt_path.write_bytes(orig_b)

        extra_pt = (
            fake_sealed / "checkpoints" / "M13" / "sealed_test" / "rogue.pt"
        )
        extra_pt.write_bytes(b"rogue")
        extra_file_rejected = False
        try:
            _verify_sealed_checkpoints_generation_json_sha256(
                fake_sealed, manifest, expected_fake_json_sha
            )
        except GuardVerificationError:
            extra_file_rejected = True
        assert extra_file_rejected
        extra_pt.unlink()

        first_ckpt_path.unlink()
        missing_file_rejected = False
        try:
            _verify_sealed_checkpoints_generation_json_sha256(
                fake_sealed, manifest, expected_fake_json_sha
            )
        except GuardVerificationError:
            missing_file_rejected = True
        assert missing_file_rejected

        # 4. Exact production schema AES-256-GCM test:
        #    key_binding == "muat-zoo1-v4-evaluator-master" (string),
        #    MUAT_ZOO1_EVALUATOR_V4 = hex of 64 fake bytes, key = [32:] (second half)
        res_by_p: dict[str, list[int]] = {"8": [], "9": [], "10": []}
        res_seqs = index_to_sequences(reserve_ids_arr.reshape(-1))
        for rid, seq in zip(
            reserve_ids_arr.reshape(-1).tolist(), res_seqs, strict=True
        ):
            pk = str(int(seq[0]))
            if len(res_by_p[pk]) < 1024:
                res_by_p[pk].append(int(rid))
        for pk in ("8", "9", "10"):
            res_by_p[pk] = sorted(res_by_p[pk])

        dummy_nonce = "SYNTHETIC_PRIVATE_NONCE_DO_NOT_LEAK_987654321"
        dummy_opening_obj = {
            "candidate_pool_sha256": PINNED_ESCROW_RESERVE_SHA256,
            "commit": PINNED_MANIFEST_COMMIT_SHA,
            "manifest_sha256": PINNED_MANIFEST_SHA256,
            "nonce": dummy_nonce,
            "row_ids_by_prefix": res_by_p,
            "schema": PINNED_ESCROW_SCHEMA,
        }
        dummy_opening_bytes = json.dumps(
            dummy_opening_obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        dummy_commit_sha = _sha256_bytes(dummy_opening_bytes)

        fake_64_bytes = (
            hashlib.sha256(b"fake_first_half_32B").digest()
            + hashlib.sha256(b"fake_second_half_32B").digest()
        )
        assert len(fake_64_bytes) == 64
        fake_64_hex = fake_64_bytes.hex()
        second_half_key = bytes.fromhex(fake_64_hex)[32:]
        first_half_key = bytes.fromhex(fake_64_hex)[:32]

        dummy_iv = hashlib.sha256(b"dummy_iv").digest()[:12]
        dummy_aad = (
            f"{PINNED_ESCROW_SCHEMA}|{PINNED_MANIFEST_COMMIT_SHA}|"
            f"{PINNED_ESCROW_RESERVE_SHA256}|{PINNED_MANIFEST_SHA256}"
        ).encode("ascii")
        dummy_ct = AESGCM(second_half_key).encrypt(
            dummy_iv, dummy_opening_bytes, dummy_aad
        )
        env_file = tmp_dir / "synthetic_envelope.sealed.json"
        env_file.write_text(
            json.dumps(
                {
                    "key_binding": PINNED_KEY_BINDING,
                    "iv_hex": dummy_iv.hex(),
                    "aad_base64": base64.b64encode(dummy_aad).decode("ascii"),
                    "ciphertext_and_tag_base64": base64.b64encode(
                        dummy_ct
                    ).decode("ascii"),
                }
            ),
            encoding="utf-8",
        )
        _verify_public_escrow_envelope_header(
            envelope_path=env_file,
            env={PINNED_EVALUATOR_SECRET_ENV: fake_64_hex},
        )
        dec_seqs, dec_receipt = _decrypt_and_verify_escrow_envelope(
            envelope_path=env_file,
            reserve_ids_set=reserve_set,
            index_to_sequences_fn=index_to_sequences,
            expected_commitment_sha256=dummy_commit_sha,
            env={PINNED_EVALUATOR_SECRET_ENV: fake_64_hex},
        )
        assert dec_seqs.shape == (3072, 7)
        _assert_pure_aggregates_no_leakage(
            dec_receipt, forbidden_strings={dummy_nonce}
        )
        dummy_sep = _compute_nominal_audit_bank_separation(
            dec_seqs, evaluate_nominal_recipe
        )
        assert dummy_sep["m13_active_triples_checked"] == 12
        assert dummy_sep["m2_inactive_single_pair_recipes_checked"] == 19
        assert dummy_sep["m13_min_pairwise_disagreement_rows"] >= 128
        assert dummy_sep["m2_min_pairwise_disagreement_rows"] >= 128

        # First-half slice (`[:32]`) ciphertext MUST fail authentication!
        wrong_slice_ct = AESGCM(first_half_key).encrypt(
            dummy_iv, dummy_opening_bytes, dummy_aad
        )
        wrong_slice_file = tmp_dir / "wrong_slice_envelope.sealed.json"
        wrong_slice_file.write_text(
            json.dumps(
                {
                    "key_binding": PINNED_KEY_BINDING,
                    "iv_hex": dummy_iv.hex(),
                    "aad_base64": base64.b64encode(dummy_aad).decode("ascii"),
                    "ciphertext_and_tag_base64": base64.b64encode(
                        wrong_slice_ct
                    ).decode("ascii"),
                }
            ),
            encoding="utf-8",
        )
        first_half_slice_rejected = False
        try:
            _decrypt_and_verify_escrow_envelope(
                envelope_path=wrong_slice_file,
                reserve_ids_set=reserve_set,
                index_to_sequences_fn=index_to_sequences,
                expected_commitment_sha256=dummy_commit_sha,
                env={PINNED_EVALUATOR_SECRET_ENV: fake_64_hex},
            )
        except GuardVerificationError:
            first_half_slice_rejected = True
        assert first_half_slice_rejected

        wrong_escrow_commit_rejected = False
        try:
            _decrypt_and_verify_escrow_envelope(
                envelope_path=env_file,
                reserve_ids_set=reserve_set,
                index_to_sequences_fn=index_to_sequences,
                expected_commitment_sha256="f" * 64,
                env={PINNED_EVALUATOR_SECRET_ENV: fake_64_hex},
            )
        except GuardVerificationError:
            wrong_escrow_commit_rejected = True
        assert wrong_escrow_commit_rejected

        # Mutable bank array tamper (`P_enc` modified by 1 token) MUST fail closed
        tampered_banks = {k: v.copy() for k, v in verified_banks.items()}
        tampered_banks["P_enc"][0, 1] = (
            int(tampered_banks["P_enc"][0, 1]) + 1
        ) % 8
        tampered_npz = tmp_dir / "tampered_banks.npz"
        np.savez(tampered_npz, **tampered_banks)
        tampered_bank_rejected = False
        try:
            _load_and_verify_deterministic_banks(
                tampered_npz, generate_dev_and_reserved_row_pools
            )
        except GuardVerificationError:
            tampered_bank_rejected = True
        assert tampered_bank_rejected

        leak_blocked = False
        try:
            _assert_pure_aggregates_no_leakage(
                {"m13_eval_logits": {"s1": [0.1, 0.2]}}
            )
        except GuardVerificationError:
            leak_blocked = True
        assert leak_blocked

    # 5. Real multi-container Modal race + separate fresh-container recovery on
    #    throwaway Modal Volume + named Modal Dict (same backend as production!)
    race_ns = f"preflight_{uuid.uuid4().hex[:12]}"
    race_commit = _sha256_bytes(f"race_commit_{race_ns}".encode())
    orphan_commit = _sha256_bytes(f"orphan_commit_{race_ns}".encode())

    c0 = dummy_independent_container_claim_worker.spawn(
        {
            "namespace": race_ns,
            "commitment_sha256": race_commit,
            "caller_tag": "container_worker_0",
            "race_slot": 0,
            "eval_sleep_sec": 0.65,
        }
    )
    c1 = dummy_independent_container_claim_worker.spawn(
        {
            "namespace": race_ns,
            "commitment_sha256": race_commit,
            "caller_tag": "container_worker_1",
            "race_slot": 1,
            "eval_sleep_sec": 0.65,
        }
    )
    r0 = c0.get()
    r1 = c1.get()
    race_nodes = {r0["container_node"], r1["container_node"]}
    assert len(race_nodes) == 2, (
        f"Expected 2 distinct Modal containers, got {race_nodes}"
    )

    outcomes = [r0, r1]
    winners = [
        x
        for x in outcomes
        if x["status"] == "ok" and x["fresh_evaluation_executed"] is True
    ]
    rejected = [x for x in outcomes if x["status"] == "rejected_claim"]
    assert len(winners) == 1 and len(rejected) == 1
    assert winners[0]["open_score_counts"] == [1, 1]
    assert rejected[0]["open_score_counts"] == [0, 0]

    postcheck = dummy_fresh_container_postcheck_and_cleanup.remote(
        {
            "namespace": race_ns,
            "commitment_sha256": race_commit,
            "orphan_commitment_sha256": orphan_commit,
        }
    )
    assert postcheck["recorded_winner_result"] == winners[0]["result"]
    assert postcheck["total_open_executions_across_all_containers"] == 1
    assert postcheck["total_eval_executions_across_all_containers"] == 1
    assert postcheck["postcheck_extra_eval_calls"] == 0
    assert (
        postcheck["fresh_postcheck_container_node"] not in race_nodes
        or len(race_nodes) == 2
    )

    return {
        "ok": True,
        "mode": "dummy_guard_preflight_v2_cross_container",
        "zero_sealed_access": {
            "sealed_volume_mounted": False,
            "evaluator_vault_mounted": False,
            "evaluator_secret_attached": False,
            "sealed_split_looks": 0,
        },
        "ruff_passed": True,
        "pinned_repo_files_verified": pinned_files,
        "pre_deserialization_bundle_verification": {
            "v2_real_only_bytes": v2_size,
            "v2_real_only_sha256": v2_sha,
            "v2_fit_binding_digest": PINNED_FIT_BINDING_DIGEST,
            "v1_comp_distill_bytes": v1_size,
            "v1_comp_distill_sha256": v1_sha,
            "dev_340_checkpoints_aggregate_sha256": dev_agg_sha,
            "escrow_reserve_ids_sha256": PINNED_ESCROW_RESERVE_SHA256,
        },
        "synthetic_guard_tests": {
            "sorted_json_162_ckpt_digest_verified": True,
            "wrong_bundle_digest_rejected_before_load": True,
            "tampered_1byte_ckpt_rejected": True,
            "extra_rogue_ckpt_file_rejected": True,
            "missing_ckpt_file_rejected": True,
            "exact_single_key_binding_verified": PINNED_KEY_BINDING,
            "exact_64byte_second_half_slice_aes256_gcm_verified": True,
            "first_half_slice_key_rejected": True,
            "wrong_escrow_commitment_rejected": True,
            "raw_logit_and_nonce_leak_filter_verified": True,
            "dual_manifest_m13_and_m2_nominal_separation_verified": True,
            "all_11_deterministic_banks_array_equal_verified": True,
            "tampered_penc_bank_array_rejected": True,
            "ast_real_entrypoint_decrypt_placement": ast_placement,
        },
        "cross_container_modal_claim_race": {
            "backend": (
                "modal.Dict.put(skip_if_exists=True) + modal.Volume "
                "permanent record (0 open descriptors)"
            ),
            "race_container_task_ids": sorted(race_nodes),
            "fresh_postcheck_container_task_id": (
                postcheck["fresh_postcheck_container_node"]
            ),
            "winner_open_score_counts": winners[0]["open_score_counts"],
            "rejected_contender_open_score_counts": rejected[0][
                "open_score_counts"
            ],
            "cached_retry_open_score_counts": postcheck[
                "cached_retry_open_score_counts"
            ],
            "changed_sha_open_score_counts": postcheck[
                "changed_sha_open_score_counts"
            ],
            "post_expiry_open_score_counts": postcheck[
                "post_expiry_open_score_counts"
            ],
            "orphan_open_score_counts": postcheck["orphan_open_score_counts"],
            "total_open_executions_across_all_containers": (
                postcheck["total_open_executions_across_all_containers"]
            ),
            "race_container_nodes_count": len(race_nodes),
            "winner_count": len(winners),
            "rejected_contender_count": len(rejected),
            "total_eval_executions_across_all_containers": (
                postcheck["total_eval_executions_across_all_containers"]
            ),
            "fresh_separate_worker_retry_recovered": (
                postcheck["fresh_worker_retry_recovered"]
            ),
            "changed_code_sha_retry_recovered": (
                postcheck["changed_code_sha_retry_recovered"]
            ),
            "post_7day_dict_expiry_volume_recovery_verified": (
                postcheck["post_dict_expiry_volume_recovery_verified"]
            ),
            "orphaned_claim_fail_closed_verified": (
                postcheck["orphaned_claim_fail_closed_verified"]
            ),
            "throwaway_namespace_cleaned": (
                postcheck["throwaway_namespace_cleaned"]
            ),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=3600,
    max_containers=1,
    retries=0,
    volumes={
        "/vol/zoo1_dev": dev_vol,
        "/vol/zoo1_sealed": sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
)
def execute_private_oneshot_sealed_audit(
    runner_git_sha: str,
    expected_runner_script_sha256: str,
) -> dict[str, Any]:
    """Single-container private one-shot confirmatory `sealed_test` evaluator.

    Keeps decrypted `P_audit_sealed` rows, `nonce`, opening preimage, and all
    per-row logits strictly inside this container (`mode='all'`), returning
    ONLY pure aggregate statistics with cross-container atomic Modal Dict +
    permanent Modal Volume claim recovery (reloaded with zero open descriptors).
    """
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        compute_split_checkpoints_aggregate_sha256,
        evaluate_frozen_bundle_on_split,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        evaluate_nominal_recipe,
        generate_dev_and_reserved_row_pools,
        index_to_sequences,
    )

    if len(runner_git_sha) != 40 or not all(
        c in "0123456789abcdef" for c in runner_git_sha
    ):
        raise GuardVerificationError(
            f"runner_git_sha must be a 40-char lowercase hex commit SHA, "
            f"got {runner_git_sha!r}"
        )
    runner_script_path = (
        Path("/repo") / "milestones/scripts/modal_zoo1_guarded_oneshot_runner.py"
    )
    actual_runner_sha256 = _sha256_bytes(runner_script_path.read_bytes())
    if actual_runner_sha256 != expected_runner_script_sha256:
        raise GuardVerificationError(
            f"Runner script SHA-256 mismatch: "
            f"{actual_runner_sha256} != {expected_runner_script_sha256}"
        )

    if not torch.cuda.is_available():
        raise GuardVerificationError("Expected L4 CUDA GPU in private evaluator")

    pinned_files = _verify_pinned_repo_files(Path("/repo"))
    manifest = build_and_verify_zoo1_manifest()
    m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if _sha256_bytes(m_bytes) != PINNED_MANIFEST_SHA256:
        raise GuardVerificationError("Manifest SHA-256 mismatch!")

    dev_vol.reload()
    sealed_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    sealed_root = Path("/vol/zoo1_sealed")
    envelope_path = Path("/evaluator/phase1-v4.sealed.json")

    # 1. Verify exact 162 sealed checkpoints in generation sorted-JSON format
    sealed_json_sha, sealed_cnt = (
        _verify_sealed_checkpoints_generation_json_sha256(
            sealed_root, manifest, PINNED_SEALED_CKPTS_JSON_SHA256
        )
    )

    # 2. Verify all 340 dev/cal checkpoints & full-file bundle bytes BEFORE load
    dev_cal_subjs = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] in ("train_cal", "dev_val")
    ]
    dev_agg_sha = compute_split_checkpoints_aggregate_sha256(
        dev_root, dev_cal_subjs
    )
    if dev_agg_sha != PINNED_DEV_CKPTS_AGG_SHA256:
        raise GuardVerificationError("Dev checkpoint aggregate SHA-256 mismatch!")

    v2_bundle, v2_bytes_len, v2_sha = _read_and_pin_bundle_bytes_before_load(
        dev_root / PINNED_V2_REAL_ONLY_BUNDLE_REL,
        PINNED_V2_REAL_ONLY_BUNDLE_SHA256,
    )
    if (
        v2_bundle.get("fit_binding_digest") != PINNED_FIT_BINDING_DIGEST
        or v2_bundle.get("sampler_mode") != "real_train_cal_teachers_only"
    ):
        raise GuardVerificationError("v2 bundle internal binding mismatch!")

    v1_bundle, v1_bytes_len, v1_sha = _read_and_pin_bundle_bytes_before_load(
        dev_root / PINNED_V1_COMP_DISTILL_BUNDLE_REL,
        PINNED_V1_COMP_DISTILL_BUNDLE_SHA256,
    )

    banks = _load_and_verify_deterministic_banks(
        dev_root / "banks_dev_v1.npz",
        generate_dev_and_reserved_row_pools,
    )
    reserve_arr = banks["escrow_candidate_reserve_ids"]
    reserve_set = set(reserve_arr.reshape(-1).tolist())

    # 3. Validate public outer envelope header & AAD BEFORE claiming (0 opens!),
    #    and decrypt/materialize the 3,072 private rows ONLY inside the single
    #    winning `_run_private_evaluation_once` callback!
    _verify_public_escrow_envelope_header(envelope_path=envelope_path)

    def _run_private_evaluation_once() -> dict[str, Any]:
        audit_eval_seqs, escrow_receipt = _decrypt_and_verify_escrow_envelope(
            envelope_path=envelope_path,
            reserve_ids_set=reserve_set,
            index_to_sequences_fn=index_to_sequences,
            expected_commitment_sha256=PINNED_ASTRA_ESCROW_COMMITMENT_SHA256,
        )
        bank_sep = _compute_nominal_audit_bank_separation(
            audit_eval_seqs, evaluate_nominal_recipe
        )
        eval_out = evaluate_frozen_bundle_on_split(
            bundle=v2_bundle,
            v1_comp_distill_bundle=v1_bundle,
            manifest=manifest,
            split_name="sealed_test",
            ckpt_root=sealed_root,
            banks=banks,
            eval_seqs=audit_eval_seqs,
            device="cuda",
            seed=202612,
            mode="all",
        )
        del audit_eval_seqs
        return {
            "schema_version": (
                "zoo1_sealed_confirmatory_results_v2_real_only_and_v1_distill"
            ),
            "freeze_approved_commit_sha": PINNED_FREEZE_COMMIT_SHA,
            "runner_git_sha_at_first_claim": runner_git_sha,
            "runner_script_sha256_at_first_claim": actual_runner_sha256,
            "gpu_device_name": torch.cuda.get_device_name(0),
            "sealed_split_looks": 1,
            "verified_pin_manifest": {
                "pinned_repo_files": pinned_files,
                "runner_script_sha256": actual_runner_sha256,
                "sealed_162_checkpoints_generation_json_sha256": sealed_json_sha,
                "sealed_checkpoints_count": sealed_cnt,
                "dev_340_checkpoints_aggregate_sha256": dev_agg_sha,
                "v2_real_only_bundle_bytes": v2_bytes_len,
                "v2_real_only_bundle_sha256": v2_sha,
                "v2_fit_binding_digest": PINNED_FIT_BINDING_DIGEST,
                "v1_comp_distill_bundle_bytes": v1_bytes_len,
                "v1_comp_distill_bundle_sha256": v1_sha,
            },
            "escrow_verification_receipt": escrow_receipt,
            "p_audit_sealed_nominal_separation": bank_sep,
            "sealed_test_evaluation": eval_out,
        }

    claim_outcome = _execute_cross_container_durable_claim(
        claim_root=sealed_root,
        claim_vol=sealed_vol,
        claim_dict=claim_registry_dict,
        namespace=PROD_CLAIM_NAMESPACE,
        commitment_sha256=PINNED_ASTRA_ESCROW_COMMITMENT_SHA256,
        evaluate_once_fn=_run_private_evaluation_once,
        caller_tag=runner_git_sha,
    )

    claim_outcome["wall_elapsed_sec"] = round(time.perf_counter() - t0, 3)
    _assert_pure_aggregates_no_leakage(claim_outcome)
    return claim_outcome


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=300,
)
def render_phase1_figures_from_aggregates(
    dev_report: dict[str, Any],
    sealed_report: dict[str, Any],
) -> dict[str, bytes]:
    """Render 220-DPI dark-mode figures (`fig5..fig7`) strictly from aggregate
    JSON reports (`0` volume mounts, `0` secrets, explicit scoping disclosures).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.5,
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#21262d",
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
        }
    )

    s_ev = sealed_report["sealed_test_evaluation"]
    d_ev = dev_report["dev_val_evaluation"]
    figs: dict[str, bytes] = {}

    # ------------------------------------------------------------------
    # Fig 5: Exp #1 Surgical Multi-Behavior Editing (Untaught Sealed Zero-Shot)
    # ------------------------------------------------------------------
    fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=220)
    e1_sec = s_ev["exp1_surgical_editing"]["sealed_zeroshot_triple"]
    e1_zs = e1_sec["arms"]
    n_ep1 = int(e1_sec["n_episodes"])
    tost1 = e1_sec["tost_cmd_real_only_vs_baselines_delta_5pp"]
    proto1_v = tost1["prototype_cmd_matched_real_only"]["verdict"]
    krr1_v = tost1["gauge_aligned_krr_cmd"]["verdict"]
    e1_gate_ok = bool(e1_zs["muat_cmd_real_only"]["passes_functional_gate"])

    e1_keys = [
        ("muat_cmd_real_only", "MUAT Cmd\n(Real-Only)", "#2ea043"),
        ("muat_contrast_real_only", "MUAT Contrast\n(Real-Only)", "#56d364"),
        (
            "prototype_cmd_matched_real_only",
            f"Prototype\n(vs Cmd: {proto1_v})",
            "#58a6ff",
        ),
        (
            "raw_prob_contrast_wide_real_only",
            "Raw-Prob\n(Wide H=192)",
            "#d29922",
        ),
        ("gauge_aligned_krr_cmd", f"Gauge-Aligned\nKRR ({krr1_v})", "#f85149"),
        ("ft512_replay_protected_adamw", "512-Shot\nReplay FT", "#a371f7"),
        (
            "muat_cmd_comp_distill_v1",
            "v1 Comp-Distill\n(Synth Teach)",
            "#8b949e",
        ),
    ]
    x5 = np.arange(len(e1_keys))
    accs5 = [100.0 * e1_zs[k]["changed_case_acc"]["mean"] for k, _, _ in e1_keys]
    flips5 = [
        100.0 * e1_zs[k]["worst_protected_flip_rate"]["mean"]
        for k, _, _ in e1_keys
    ]
    cols5 = [c for _, _, c in e1_keys]
    lbls5 = [lb for _, lb, _ in e1_keys]

    ax5a.bar(x5, accs5, color=cols5, width=0.58)
    ax5a.axhline(
        85.0, color="#56d364", linestyle="--", linewidth=1.5, label="85% LCB Gate"
    )
    for xi, v in enumerate(accs5):
        ax5a.text(
            xi, v + 1.4, f"{v:.1f}%", ha="center", fontsize=7.8, color="#e6edf3"
        )
    ax5a.set_xticks(x5, lbls5, fontsize=7.6)
    ax5a.set_ylim(0, 112)
    ax5a.set_ylabel("Changed-Case Target Accuracy (%)")
    ax5a.set_title(f"Sealed Zero-Shot Triples: Target Edit Gain (n={n_ep1})")
    ax5a.grid(axis="y", linestyle="--", alpha=0.55)
    ax5a.legend(loc="lower right", fontsize=7.8)

    ax5b.bar(x5, flips5, color=cols5, width=0.58)
    ax5b.axhline(
        5.0, color="#f85149", linestyle="--", linewidth=1.5, label="5% UCB Cap"
    )
    for xi, v in enumerate(flips5):
        ax5b.text(
            xi, v + 1.3, f"{v:.1f}%", ha="center", fontsize=7.8, color="#e6edf3"
        )
    ax5b.set_xticks(x5, lbls5, fontsize=7.6)
    ax5b.set_ylim(0, 100)
    ax5b.set_ylabel("Worst Protected-Prefix Flip Rate (%)")
    ax5b.set_title("Protected Collateral Flip Rate (<=5% UCB Gate)")
    ax5b.grid(axis="y", linestyle="--", alpha=0.55)
    ax5b.legend(loc="upper right", fontsize=7.8)

    fig5.suptitle(
        f"Zoo-1 Exp #1 (1-Look Sealed Audit, 0 Virtual Teachers): "
        f"Gate={'PASS' if e1_gate_ok else 'FAIL'} | vs Proto={proto1_v} | "
        f"vs KRR={krr1_v}\n"
        "(Setup: 1.57M M-13 offline real teacher-seq fwds; Test: 192 probes)",
        fontsize=10.6,
        fontweight="bold",
        y=0.99,
    )
    fig5.tight_layout()
    p5 = Path("/tmp/fig5_zoo1_exp1_surgical_editing.png")
    fig5.savefig(p5, dpi=220)
    plt.close(fig5)
    figs[p5.name] = p5.read_bytes()

    # ------------------------------------------------------------------
    # Fig 6: Exp #2A Blind Discovery & Exp #2B Disjoint Model Arithmetic
    # ------------------------------------------------------------------
    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=220)
    e2a = s_ev["exp2a_unsupervised_discovery"]
    d2a = d_ev["exp2a_unsupervised_discovery"]
    r2a = [
        ("MUAT z24\n(0-Prior)", e2a["muat_unsupervised_z24_primary"]),
        ("Linear\nPCA-24", e2a["pca24_comparator"]),
        ("Raw-Sig\n3072", e2a["raw_signature_3072_comparator"]),
        ("Raw-Prob\n1536", e2a["raw_prob_1536_comparator"]),
    ]
    x6a = np.arange(len(r2a))
    wb = 0.35
    act_lcb = [100.0 * r["active_variant_macro_lcb_95"] for _, r in r2a]
    nuis_ucb = [
        100.0 * r["nuisance_4way_balanced_acc"]["max_4way_nuisance_ucb_95"]
        for _, r in r2a
    ]
    ax6a.bar(
        x6a - wb / 2,
        act_lcb,
        wb,
        color="#2ea043",
        label="Active Variant 95% LCB (>=80%)",
    )
    ax6a.bar(
        x6a + wb / 2,
        nuis_ucb,
        wb,
        color="#d29922",
        label="Max 4-Way Nuisance 95% UCB (<=65%)",
    )
    ax6a.axhline(80.0, color="#56d364", linestyle="--", linewidth=1.3)
    ax6a.axhline(65.0, color="#f85149", linestyle=":", linewidth=1.5)
    for xi, (av, nv) in enumerate(zip(act_lcb, nuis_ucb, strict=True)):
        ax6a.text(
            xi - wb / 2, av + 1.2, f"{av:.1f}", ha="center", fontsize=7.4
        )
        ax6a.text(
            xi + wb / 2, nv + 1.2, f"{nv:.1f}", ha="center", fontsize=7.4
        )
    ax6a.set_xticks(x6a, [lb for lb, _ in r2a], fontsize=8.0)
    ax6a.set_ylim(0, 114)
    ax6a.set_ylabel("Balanced Accuracy Bound (%)")
    d_gap = 100.0 * d2a["permuted_label_controls"]["active_lcb_minus_permuted_ucb"]
    n_2a = int(e2a["n_subjects"])
    n_2a_dev = int(d2a["n_subjects"])
    ax6a.set_title(
        f"Exp #2A Sealed (n={n_2a}): {e2a['decision_verdict'][:24]}\n"
        f"(Dev n={n_2a_dev} perm margin: {d_gap:.2f}pp vs 20.00pp gate)"
    )
    ax6a.grid(axis="y", linestyle="--", alpha=0.55)
    ax6a.legend(loc="lower right", fontsize=7.2)

    e2b_sec = s_ev["exp2b_model_arithmetic"]["sealed_zeroshot_BC"]
    e2b = e2b_sec["arms"]
    n_2b = int(e2b_sec["n_disjoint_tuples"])
    b_arms = [
        ("muat_unsup_z24_real_only", "MUAT z24\n(0-Prior\n579k MLP)", "#58a6ff"),
        ("pca24_real_only", "PCA-24\n(Prob-Null\n579k MLP)", "#79c0ff"),
        (
            "raw_prob_param_matched_real_only",
            "Raw-Prob\n(Selected\n615k MLP)",
            "#d29922",
        ),
        (
            "git_rebasin_aligned_weight_arithmetic",
            "Git-Re-Basin\nWeight Arith",
            "#f85149",
        ),
        (
            "muat_unsup_z6_prior_real_only",
            "MUAT z6*\n(*Count Prior)",
            "#2ea043",
        ),
        ("pca6_prior_real_only", "PCA-6*\n(*Count Prior)", "#a371f7"),
        ("muat_z6_comp_distill_v1", "v1 Distill*\n(*Synth+z6)", "#8b949e"),
    ]
    x6b = np.arange(len(b_arms))
    jm6 = [100.0 * e2b[k]["joint_macro_acc"]["mean"] for k, _, _ in b_arms]
    kb6 = [100.0 * e2b[k]["b_retention_acc"]["mean"] for k, _, _ in b_arms]
    ax6b.bar(
        x6b - 0.18,
        jm6,
        0.35,
        color=[c for _, _, c in b_arms],
        label="Joint Macro Acc (%)",
    )
    ax6b.bar(
        x6b + 0.18,
        kb6,
        0.35,
        color="#c9d1d9",
        alpha=0.55,
        label="B-Retention Acc (%)",
    )
    ax6b.axhline(85.0, color="#56d364", linestyle="--", linewidth=1.3)
    for xi, v in enumerate(jm6):
        ax6b.text(xi - 0.18, v + 1.2, f"{v:.0f}", ha="center", fontsize=7.0)
    ax6b.set_xticks(x6b, [lb for _, lb, _ in b_arms], fontsize=7.0)
    ax6b.set_ylim(0, 114)
    ax6b.set_ylabel("Accuracy on Untaught (0, B2, C2) (%)")
    ax6b.set_title(
        f"Exp #2B Sealed Disjoint Arithmetic (n={n_2b}, Dual Baseline)"
    )
    ax6b.grid(axis="y", linestyle="--", alpha=0.55)
    ax6b.legend(loc="lower right", fontsize=7.2)

    fig6.suptitle(
        "Zoo-1 Exp #2 (1-Look Sealed Audit): Label-Free Discovery & Disjoint "
        "Arithmetic (0 Virtual Teachers vs. Supplied-Prior / v1 Controls)",
        fontsize=10.6,
        fontweight="bold",
        y=0.99,
    )
    fig6.tight_layout()
    p6 = Path("/tmp/fig6_zoo1_exp2_discovery_and_arithmetic.png")
    fig6.savefig(p6, dpi=220)
    plt.close(fig6)
    figs[p6.name] = p6.read_bytes()

    # ------------------------------------------------------------------
    # Fig 7: Exp #3 Cross-Architecture Behavioral Translation (All 6 Pairs)
    # ------------------------------------------------------------------
    fig7, (ax7a, ax7b) = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=220)
    e3_zs = s_ev["exp3_cross_arch_translation"]["sealed_zeroshot_triple"]
    e3_arms = e3_zs["arms"]
    n_ep3 = int(e3_zs["n_episodes"])
    n_src3 = int(e3_arms["muat_192_real_only"]["gt_active_macro_acc"]["n_clusters"])
    tost3 = e3_zs["tost_real_only_vs_baselines_delta_5pp"]
    proto3_v = tost3["prototype_192_matched_real_only"]["verdict"]
    eq192_ok = bool(e3_zs["equal_192_query_superiority_pass"])
    tw3 = s_ev["exp3_cross_arch_translation"]["twin_disagreement_audit"][
        "muat_192_real_only"
    ]
    k3_list = [
        ("muat_192_real_only", "MUAT 192q\n(Real-Only)", "#2ea043"),
        (
            "prototype_192_matched_real_only",
            f"Prototype 192q\n(vs MUAT: {proto3_v})",
            "#58a6ff",
        ),
        (
            "calibrated_warmstart_kd_192",
            "Warm-Start\n192-KD",
            "#d29922",
        ),
        ("scratch_kd_192", "Scratch\n192-KD", "#f85149"),
        ("scratch_kd_2048", "Scratch\n2,048-KD", "#a371f7"),
        ("scratch_kd_8192", "Scratch\n8,192-KD (42x)", "#ffa657"),
        ("muat_192_comp_distill_v1", "v1 Distill\n192q", "#8b949e"),
    ]
    x7a = np.arange(len(k3_list))
    gt7 = [
        100.0 * e3_arms[k]["gt_active_macro_acc"]["mean"] for k, _, _ in k3_list
    ]
    ax7a.bar(x7a, gt7, color=[c for _, _, c in k3_list], width=0.58)
    ax7a.axhline(85.0, color="#56d364", linestyle="--", linewidth=1.4)
    for xi, v in enumerate(gt7):
        ax7a.text(xi, v + 1.3, f"{v:.1f}%", ha="center", fontsize=7.6)
    ax7a.set_xticks(x7a, [lb for _, lb, _ in k3_list], fontsize=7.4)
    ax7a.set_ylim(0, 113)
    ax7a.set_ylabel("Active-Rule Macro Accuracy (%)")
    ax7a.set_title(
        f"Sealed Zero-Shot Triples Across 6 Pairs "
        f"(n={n_ep3} evals / {n_src3} sources)"
    )
    ax7a.grid(axis="y", linestyle="--", alpha=0.55)

    pair_order = sorted(e3_zs["by_directed_pair"].keys())
    pair_short = [
        p.replace("tiny_", "")
        .replace("transformer", "TF")
        .replace("_to_", "->")
        .upper()
        for p in pair_order
    ]
    x7b = np.arange(len(pair_order))
    p_muat = [
        100.0 * e3_zs["by_directed_pair"][p]["muat_192_real_only"]["mean"]
        for p in pair_order
    ]
    p_warm = [
        100.0
        * e3_zs["by_directed_pair"][p]["calibrated_warmstart_kd_192"]["mean"]
        for p in pair_order
    ]
    p_kd8k = [
        100.0 * e3_zs["by_directed_pair"][p]["scratch_kd_8192"]["mean"]
        for p in pair_order
    ]
    ax7b.bar(x7b - 0.25, p_muat, 0.24, color="#2ea043", label="MUAT 192q Real")
    ax7b.bar(
        x7b, p_warm, 0.24, color="#d29922", label="Calib Warm-Start 192-KD"
    )
    ax7b.bar(
        x7b + 0.25, p_kd8k, 0.24, color="#ffa657", label="Scratch 8,192-KD"
    )
    ax7b.set_xticks(x7b, pair_short, fontsize=8.0)
    ax7b.set_ylim(0, 113)
    ax7b.set_ylabel("Active-Rule Macro Accuracy (%)")
    ax7b.set_title(
        f"Per-Pair Breakdown (Twins: {tw3['verdict'][:24]}; "
        f"med |D12|={tw3['median_disagreement_rows']})"
    )
    ax7b.grid(axis="y", linestyle="--", alpha=0.55)
    ax7b.legend(loc="lower right", fontsize=7.4)

    fig7.suptitle(
        f"Zoo-1 Exp #3 (1-Look Sealed Audit, 0 Virtual Teachers): "
        f"192q KD-Win={'PASS' if eq192_ok else 'FAIL'} | vs Proto={proto3_v} | "
        f"Twins={tw3['verdict']}",
        fontsize=10.2,
        fontweight="bold",
        y=0.99,
    )
    fig7.tight_layout()
    p7 = Path("/tmp/fig7_zoo1_exp3_cross_arch_translation.png")
    fig7.savefig(p7, dpi=220)
    plt.close(fig7)
    figs[p7.name] = p7.read_bytes()

    return figs


@app.local_entrypoint()
def main(
    mode: str = "dummy-preflight",
    confirm_astra_guard_approved: bool = False,
) -> None:
    if mode == "dummy-preflight":
        res = run_dummy_guard_preflight.remote()
        if not res.get("ok"):
            print(f"DUMMY GUARD PREFLIGHT FAILED at {res.get('stage')}:")
            print(res.get("error"))
            raise SystemExit(1)
        out_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_oneshot_guard_preflight.json"
        )
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "synthetic_guard_tests": res["synthetic_guard_tests"],
                    "cross_container_modal_claim_race": res[
                        "cross_container_modal_claim_race"
                    ],
                },
                indent=2,
            )
        )
        return

    if mode != "execute-real-oneshot":
        raise SystemExit(f"Unknown --mode {mode}")
    if not confirm_astra_guard_approved:
        raise SystemExit(
            "REFUSING REAL ONE-SHOT RUN: --confirm-astra-guard-approved is "
            "required after Astra signs off on this runner commit!"
        )

    dirty_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    if dirty_proc.stdout.strip():
        raise SystemExit(
            "REFUSING REAL ONE-SHOT RUN: working tree has uncommitted changes!"
        )
    head_proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    clean_git_sha = head_proc.stdout.strip()
    local_runner_sha256 = _sha256_bytes(
        (
            REPO_ROOT
            / "milestones"
            / "scripts"
            / "modal_zoo1_guarded_oneshot_runner.py"
        ).read_bytes()
    )

    outcome = execute_private_oneshot_sealed_audit.remote(
        runner_git_sha=clean_git_sha,
        expected_runner_script_sha256=local_runner_sha256,
    )
    sealed_report = outcome["result"]
    out_json = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_sealed_confirmatory_results.json"
    )
    out_json.write_text(
        json.dumps(outcome, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    dev_json = json.loads(
        (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "zoo1_dev_results.json"
        ).read_text(encoding="utf-8")
    )
    figs = render_phase1_figures_from_aggregates.remote(dev_json, sealed_report)
    fig_dir = REPO_ROOT / "milestones" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fname, raw_b in figs.items():
        (fig_dir / fname).write_bytes(raw_b)
    print(
        f"[SEALED ONE-SHOT COMPLETE] fresh={outcome['fresh_evaluation_executed']} "
        f"recovered={outcome['recovered_from_durable_claim']} "
        f"wall={outcome['wall_elapsed_sec']}s; rendered {sorted(figs.keys())}"
    )
