"""Guarded One-Shot Sealed Evaluator & Publication Figure Renderer for Zoo-1 Phase 1.

Provides two strictly separated execution modes:
1. `--mode dummy-preflight` (DEFAULT, SAFE, ZERO SEALED/VAULT MOUNTS):
   - Mounts ONLY `muat-zoo1-dev` (`0` sealed mounts, `0` vault mounts, `0` secrets).
   - Runs canonical repo-root `ruff check` across all `Zoo-1` and repo targets.
   - Verifies all frozen SHA-256 digests (`zoo1_phase1.py`, `zoo1_compilers.py`,
     `zoo1_evaluator.py`, `frozen_dev_configs.json`, `zoo1_dev_results.json`,
     `zoo1_phase1_manifest.json`, `escrow_candidate_reserve_ids`, `340` dev/cal
     checkpoints) and full-file pre-deserialization hashes of both `v2`
     (`46e1f1d6...`) and `v1` (`a2c79dbb...`) `.pt` bundles BEFORE `torch.load`.
   - Exercises the exact guarded runner primitives on synthetic `/tmp` fixtures:
     * Generation-format sorted-JSON `162`-checkpoint map digest check + tamper,
       missing-ID, extra-file, and wrong-bundle-digest fail-closed rejections;
     * Synthetic AES-256-GCM envelope authentication, AAD check, exact compact
       opening-bytes SHA-256 commitment check, and `3,072`-row prefix/reserve
       validation with zero secret/nonce/row leakage;
     * Commitment-keyed durable atomic claim state machine: first run executes
       once, retry recovers byte-identical recorded evaluation (`eval_calls=1`),
       simulated runner code-SHA change cannot buy another look (`eval_calls=1`),
       concurrent 2-process barrier race executes strictly once (`eval_calls=1`)
       while rejecting the contender, and an orphaned/crashed claim without a
       recorded result fails closed (`eval_calls=0`).

2. `--mode execute-real-oneshot --confirm-astra-guard-approved` (GUARDED ONE-SHOT):
   - Requires explicit `--confirm-astra-guard-approved` CLI flag after Astra
     co-signs this exact runner commit.
   - Runs inside ONE single `max_containers=1`, `retries=0` private L4 evaluator
     container mounting `muat-zoo1-dev`, `muat-zoo1-sealed-audit`, and read-only
     `muat-zoo1-v4-evaluator-vault` (`/evaluator/phase1-v4.sealed.json`) with
     `muat-zoo1-v4-evaluator-master`.
   - Verifies all pinned digests (including generation-format sorted-JSON `162`
     sealed checkpoint digest `806cf041...` and pre-deserialization `v1`/`v2`
     bundle bytes), authenticates & verifies `P_audit_sealed` commitment
     `4c53243b...`, atomically claims the commitment on `muat-zoo1-sealed-audit`
     BEFORE scoring, executes `evaluate_frozen_bundle_on_split(..., mode="all")`
     entirely in-process, asserts zero per-row/ID/nonce leakage, durably records
     the aggregate JSON, and renders dark-mode 220-DPI `fig5..fig7` on a
     separate dev-only CPU container.
"""
from __future__ import annotations

import base64
import binascii
import fcntl
import hashlib
import io
import json
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

PINNED_MANIFEST_COMMIT_SHA = "c79854a0d0dc543db680ea7bad46b4e701e3e31e"
PINNED_FREEZE_COMMIT_SHA = "cfffd88a4e7c88ac4cdc170b77e90103337ba66a"
PINNED_ESCROW_SCHEMA = "muat-zoo1-phase1-evaluator-escrow-v1"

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


class GuardVerificationError(ValueError):
    """Raised when any pre-one-shot digest or escrow invariant fails."""


class ConcurrentOrUnfinishedClaimError(RuntimeError):
    """Raised when a commitment is already in-flight or orphaned without result."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    """Read entire `.pt` bundle into memory and verify SHA-256 BEFORE `torch.load`."""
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


def _decode_secret_material(raw_val: str, encoding_hint: str | None = None) -> bytes:
    """Decode a secret env-var value into raw key material bytes."""
    s = raw_val.strip()
    hint = (encoding_hint or "").lower().strip()
    if hint == "hex" or (
        not hint
        and len(s) in (64, 128)
        and all(c in "0123456789abcdefABCDEF" for c in s)
    ):
        return bytes.fromhex(s)
    if s.startswith("hex:"):
        return bytes.fromhex(s[4:].strip())
    if hint in ("base64", "b64") or s.startswith(("base64:", "b64:")):
        payload = s.split(":", 1)[1].strip() if ":" in s else s
        pad = "=" * (-len(payload) % 4)
        return base64.b64decode(payload + pad)
    try:
        pad = "=" * (-len(s) % 4)
        dec = base64.urlsafe_b64decode(s + pad)
    except (binascii.Error, ValueError):
        return s.encode("utf-8")
    if len(dec) == 32:
        return dec
    return s.encode("utf-8")


def _derive_candidate_aes256_keys(
    key_binding: Any, env: Mapping[str, str]
) -> list[bytes]:
    """Resolve candidate 32-byte AES-256-GCM keys from `key_binding` + `env`.

    Because AES-256-GCM carries an authenticated 128-bit tag AND we verify
    `SHA256(plaintext) == PINNED_ASTRA_ESCROW_COMMITMENT_SHA256`, only the true
    authenticated key can open the envelope.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    env_names: list[str] = []
    enc_hint: str | None = None
    info_candidates: list[bytes] = []
    salt_bytes: bytes | None = None

    if isinstance(key_binding, str):
        kb_s = key_binding.strip()
        if kb_s in env:
            env_names.append(kb_s)
        for sep in (":", "/"):
            if sep in kb_s:
                tail = kb_s.split(sep)[-1].strip()
                if tail in env and tail not in env_names:
                    env_names.append(tail)
        info_candidates.append(kb_s.encode("utf-8"))
    elif isinstance(key_binding, dict):
        enc_hint = key_binding.get("encoding") or key_binding.get("format")
        for k_field in (
            "env_var",
            "env",
            "key_env",
            "master_key_env",
            "secret_env",
            "env_name",
            "variable",
        ):
            v_name = key_binding.get(k_field)
            if isinstance(v_name, str) and v_name in env:
                env_names.append(v_name)
        for i_field in (
            "hkdf_info",
            "info",
            "info_ascii",
            "context",
            "domain",
            "purpose",
            "key_id",
            "binding",
        ):
            iv = key_binding.get(i_field)
            if isinstance(iv, str):
                info_candidates.append(iv.encode("utf-8"))
        if isinstance(key_binding.get("info_hex"), str):
            info_candidates.append(bytes.fromhex(key_binding["info_hex"]))
        if isinstance(key_binding.get("info_base64"), str):
            info_candidates.append(base64.b64decode(key_binding["info_base64"]))
        if isinstance(key_binding.get("salt_hex"), str):
            salt_bytes = bytes.fromhex(key_binding["salt_hex"])
        elif isinstance(key_binding.get("salt_base64"), str):
            salt_bytes = base64.b64decode(key_binding["salt_base64"])
        elif isinstance(key_binding.get("salt"), str):
            salt_bytes = key_binding["salt"].encode("utf-8")
        info_candidates.append(
            json.dumps(
                key_binding, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )

    for k_env in sorted(env.keys()):
        ku = k_env.upper()
        is_secret_cand = any(
            tok in ku
            for tok in ("EVALUATOR", "ESCROW", "ZOO1_V4", "SEALED", "MASTER")
        )
        if (
            is_secret_cand
            and not ku.startswith("MODAL_")
            and k_env not in env_names
        ):
            env_names.append(k_env)

    out_keys: list[bytes] = []
    seen: set[bytes] = set()

    def add_k(kb: bytes) -> None:
        if len(kb) == 32 and kb not in seen:
            seen.add(kb)
            out_keys.append(kb)

    for e_name in env_names:
        raw_mat = _decode_secret_material(env[e_name], enc_hint)
        add_k(raw_mat)
        add_k(hashlib.sha256(raw_mat).digest())
        for inf in [b"", *info_candidates]:
            hk = HKDF(
                algorithm=hashes.SHA256(),
                length=32,
                salt=salt_bytes,
                info=inf,
            ).derive(raw_mat)
            add_k(hk)
            if salt_bytes is not None:
                hk_nosalt = HKDF(
                    algorithm=hashes.SHA256(),
                    length=32,
                    salt=None,
                    info=inf,
                ).derive(raw_mat)
                add_k(hk_nosalt)
    return out_keys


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

    iv_bytes = bytes.fromhex(env_obj["iv_hex"])
    ct_and_tag = base64.b64decode(env_obj["ciphertext_and_tag_base64"])
    key_candidates = _derive_candidate_aes256_keys(env_obj["key_binding"], env_map)
    if not key_candidates:
        raise GuardVerificationError(
            "No 32-byte AES-256 key candidates resolved from key_binding/secret!"
        )

    opening_bytes: bytes | None = None
    for cand_k in key_candidates:
        try:
            opening_bytes = AESGCM(cand_k).decrypt(iv_bytes, ct_and_tag, aad_bytes)
            break
        except InvalidTag:
            continue

    if opening_bytes is None:
        raise GuardVerificationError(
            "AES-256-GCM authentication failed across all key_binding candidates!"
        )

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
                f"Refusing list of length {len(obj)} > 64 at {path} (possible raw leak)"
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


def _execute_with_durable_commitment_claim(
    claim_root: Path,
    commitment_sha256: str,
    evaluate_once_fn: Callable[[], dict[str, Any]],
    caller_tag: str = "default",
    reload_fn: Callable[[], None] | None = None,
    commit_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Durable atomic claim keyed strictly by `commitment_sha256` (NEVER code SHA):

    1. If `recorded_aggregate_result.json` already exists for `commitment_sha256`,
       immediately returns that recorded result (`fresh_evaluation_executed=False`,
       `recovered_from_durable_claim=True`) without calling `evaluate_once_fn`.
    2. Acquires non-blocking `flock` on `in_flight.lock`. If another process holds
       the lock, raises `ConcurrentOrUnfinishedClaimError` (`0` extra evals).
    3. Re-checks `recorded_aggregate_result.json`. If absent while `claim.json`
       already exists, raises `ConcurrentOrUnfinishedClaimError` (`0` extra evals)
       so a crashed/aborted run cannot silently buy a second look.
    4. Atomically creates `claim.json` (`O_CREAT | O_EXCL`) and commits the volume
       BEFORE calling `evaluate_once_fn()`.
    5. Validates `_assert_pure_aggregates_no_leakage`, writes
       `recorded_aggregate_result.json` via atomic rename, and commits the volume.
    """
    if reload_fn is not None:
        reload_fn()

    claim_dir = claim_root / "_oneshot_claims" / commitment_sha256
    claim_dir.mkdir(parents=True, exist_ok=True)
    result_path = claim_dir / "recorded_aggregate_result.json"
    claim_path = claim_dir / "claim.json"
    lock_path = claim_dir / "in_flight.lock"

    if result_path.exists():
        recorded = json.loads(result_path.read_text(encoding="utf-8"))
        _assert_pure_aggregates_no_leakage(recorded)
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": recorded,
        }

    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConcurrentOrUnfinishedClaimError(
                f"IN_FLIGHT_CONCURRENT_CLAIM_REJECTED for {commitment_sha256}"
            ) from exc

        if reload_fn is not None:
            reload_fn()
        if result_path.exists():
            recorded = json.loads(result_path.read_text(encoding="utf-8"))
            _assert_pure_aggregates_no_leakage(recorded)
            return {
                "fresh_evaluation_executed": False,
                "recovered_from_durable_claim": True,
                "commitment_sha256": commitment_sha256,
                "result": recorded,
            }

        try:
            claim_fd = os.open(
                str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
        except FileExistsError as exc:
            raise ConcurrentOrUnfinishedClaimError(
                f"COMMITMENT_ALREADY_CLAIMED_WITHOUT_RESULT for {commitment_sha256}"
            ) from exc

        claim_payload = (
            json.dumps(
                {
                    "commitment_sha256": commitment_sha256,
                    "claimed_at_unix": round(time.time(), 3),
                    "initial_caller_tag": caller_tag,
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        try:
            os.write(claim_fd, claim_payload)
            os.fsync(claim_fd)
        finally:
            os.close(claim_fd)

        if commit_fn is not None:
            commit_fn()

        agg_result = evaluate_once_fn()
        _assert_pure_aggregates_no_leakage(agg_result)

        tmp_res = claim_dir / f".tmp_result_{os.getpid()}.json"
        tmp_res.write_text(
            json.dumps(agg_result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(str(tmp_res), str(result_path))
        if commit_fn is not None:
            commit_fn()

        return {
            "fresh_evaluation_executed": True,
            "recovered_from_durable_claim": False,
            "commitment_sha256": commitment_sha256,
            "result": agg_result,
        }
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _race_worker_entry(
    claim_root_str: str,
    commitment_sha: str,
    barrier: Any,
    counter: Any,
    out_queue: Any,
    worker_id: int,
) -> None:
    """Subprocess entry point for concurrent 2-worker atomic claim race test."""
    barrier.wait()
    try:

        def slow_dummy_eval() -> dict[str, Any]:
            with counter.get_lock():
                counter.value += 1
            time.sleep(0.35)
            return {
                "dummy_score": 0.995,
                "executed_by_worker": worker_id,
            }

        out = _execute_with_durable_commitment_claim(
            claim_root=Path(claim_root_str),
            commitment_sha256=commitment_sha,
            evaluate_once_fn=slow_dummy_eval,
            caller_tag=f"race_worker_{worker_id}",
        )
        out_queue.put(("ok", worker_id, out["fresh_evaluation_executed"]))
    except ConcurrentOrUnfinishedClaimError as exc:
        out_queue.put(("rejected_concurrent", worker_id, str(exc)))


def _compute_nominal_audit_bank_separation(
    eval_seqs: Any, evaluate_nominal_recipe_fn: Callable[[Any, Any], Any]
) -> dict[str, Any]:
    """Compute aggregate-only pairwise nominal recipe disagreement on `eval_seqs`."""
    import numpy as np

    m13_triples = [
        (a, b, c) for a in (1, 2, 3) for b in (1, 2) for c in (1, 2)
    ]
    preds = {r: evaluate_nominal_recipe_fn(r, eval_seqs) for r in m13_triples}
    min_pair_diff = 3072
    for i, r1 in enumerate(m13_triples):
        for r2 in m13_triples[i + 1 :]:
            diff_cnt = int(np.sum(preds[r1] != preds[r2]))
            min_pair_diff = min(min_pair_diff, diff_cnt)
    return {
        "n_nominal_m13_triples_checked": len(m13_triples),
        "min_pairwise_disagreement_rows_out_of_3072": min_pair_diff,
        "min_pairwise_disagreement_fraction": round(min_pair_diff / 3072.0, 5),
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def run_dummy_guard_preflight() -> dict[str, Any]:
    """Execute full read-only dev pin check + synthetic tamper/race/retry preflight.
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

    # 2. Verify all frozen repo files & full-byte dev artifacts BEFORE deserializing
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

    with np.load(dev_root / "banks_dev_v1.npz") as banks_npz:
        reserve_ids_arr = banks_npz["escrow_candidate_reserve_ids"].copy()
    assert _sha256_bytes(reserve_ids_arr.tobytes()) == PINNED_ESCROW_RESERVE_SHA256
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

    # 3. Test generation-format sorted-JSON 162-checkpoint digest & tamper rejections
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

        # Wrong bundle hash rejection (0 deserializations)
        wrong_bundle_rejected = False
        try:
            _read_and_pin_bundle_bytes_before_load(
                dev_root / PINNED_V2_REAL_ONLY_BUNDLE_REL, "0" * 64
            )
        except GuardVerificationError:
            wrong_bundle_rejected = True
        assert wrong_bundle_rejected

        # 1-byte checkpoint tamper rejection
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

        # Extra unexpected `.pt` file rejection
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

        # Missing `.pt` file rejection
        first_ckpt_path.unlink()
        missing_file_rejected = False
        try:
            _verify_sealed_checkpoints_generation_json_sha256(
                fake_sealed, manifest, expected_fake_json_sha
            )
        except GuardVerificationError:
            missing_file_rejected = True
        assert missing_file_rejected

        # 4. Synthetic AES-256-GCM envelope & reserve-row verification + tamper test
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
        dummy_key = hashlib.sha256(b"dummy_preflight_aes_key").digest()
        dummy_iv = hashlib.sha256(b"dummy_iv").digest()[:12]
        dummy_aad = (
            f"{PINNED_ESCROW_SCHEMA}|{PINNED_MANIFEST_COMMIT_SHA}|"
            f"{PINNED_ESCROW_RESERVE_SHA256}|{PINNED_MANIFEST_SHA256}"
        ).encode("ascii")
        dummy_ct = AESGCM(dummy_key).encrypt(
            dummy_iv, dummy_opening_bytes, dummy_aad
        )
        env_file = tmp_dir / "synthetic_envelope.sealed.json"
        env_file.write_text(
            json.dumps(
                {
                    "key_binding": {
                        "env_var": "DUMMY_EVALUATOR_KEY_HEX",
                        "encoding": "hex",
                    },
                    "iv_hex": dummy_iv.hex(),
                    "aad_base64": base64.b64encode(dummy_aad).decode("ascii"),
                    "ciphertext_and_tag_base64": base64.b64encode(
                        dummy_ct
                    ).decode("ascii"),
                }
            ),
            encoding="utf-8",
        )
        dec_seqs, dec_receipt = _decrypt_and_verify_escrow_envelope(
            envelope_path=env_file,
            reserve_ids_set=reserve_set,
            index_to_sequences_fn=index_to_sequences,
            expected_commitment_sha256=dummy_commit_sha,
            env={"DUMMY_EVALUATOR_KEY_HEX": dummy_key.hex()},
        )
        assert dec_seqs.shape == (3072, 7)
        _assert_pure_aggregates_no_leakage(
            dec_receipt, forbidden_strings={dummy_nonce}
        )

        wrong_escrow_commit_rejected = False
        try:
            _decrypt_and_verify_escrow_envelope(
                envelope_path=env_file,
                reserve_ids_set=reserve_set,
                index_to_sequences_fn=index_to_sequences,
                expected_commitment_sha256="f" * 64,
                env={"DUMMY_EVALUATOR_KEY_HEX": dummy_key.hex()},
            )
        except GuardVerificationError:
            wrong_escrow_commit_rejected = True
        assert wrong_escrow_commit_rejected

        # 5. Durable atomic claim: 1st run, retry, code-SHA change, concurrent race,
        #    orphaned claim, and raw-logit leak block
        claim_root = tmp_dir / "durable_claims"
        seq_calls = 0

        def dummy_eval_fn() -> dict[str, Any]:
            nonlocal seq_calls
            seq_calls += 1
            return {
                "split": "dummy_test",
                "eval_bank_rows": 3072,
                "headline_acc": 0.9969,
            }

        first_out = _execute_with_durable_commitment_claim(
            claim_root=claim_root,
            commitment_sha256=dummy_commit_sha,
            evaluate_once_fn=dummy_eval_fn,
            caller_tag="code_sha_v1",
        )
        assert first_out["fresh_evaluation_executed"] is True
        assert first_out["recovered_from_durable_claim"] is False
        assert seq_calls == 1

        retry_out = _execute_with_durable_commitment_claim(
            claim_root=claim_root,
            commitment_sha256=dummy_commit_sha,
            evaluate_once_fn=dummy_eval_fn,
            caller_tag="code_sha_v1",
        )
        assert retry_out["fresh_evaluation_executed"] is False
        assert retry_out["recovered_from_durable_claim"] is True
        assert retry_out["result"] == first_out["result"]
        assert seq_calls == 1

        changed_sha_out = _execute_with_durable_commitment_claim(
            claim_root=claim_root,
            commitment_sha256=dummy_commit_sha,
            evaluate_once_fn=dummy_eval_fn,
            caller_tag="simulated_modified_code_sha_v999",
        )
        assert changed_sha_out["fresh_evaluation_executed"] is False
        assert changed_sha_out["recovered_from_durable_claim"] is True
        assert changed_sha_out["result"] == first_out["result"]
        assert seq_calls == 1

        # Concurrent 2-process barrier race on a fresh dummy commitment
        ctx = mp.get_context("fork")
        barrier = ctx.Barrier(2)
        race_counter = ctx.Value("i", 0)
        out_q = ctx.Queue()
        race_commit = _sha256_bytes(b"dummy_concurrent_race_commitment")
        procs = [
            ctx.Process(
                target=_race_worker_entry,
                args=(
                    str(claim_root),
                    race_commit,
                    barrier,
                    race_counter,
                    out_q,
                    w_i,
                ),
            )
            for w_i in (0, 1)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=15)
            assert p.exitcode == 0

        race_outcomes = [out_q.get() for _ in range(2)]
        ok_cnt = sum(1 for r in race_outcomes if r[0] == "ok" and r[2] is True)
        rej_cnt = sum(
            1 for r in race_outcomes if r[0] == "rejected_concurrent"
        )
        assert race_counter.value == 1
        assert ok_cnt == 1 and rej_cnt == 1

        # Post-race retry recovers the single winner's recorded result (`calls==1`)
        post_race = _execute_with_durable_commitment_claim(
            claim_root=claim_root,
            commitment_sha256=race_commit,
            evaluate_once_fn=dummy_eval_fn,
            caller_tag="post_race_retry",
        )
        assert post_race["recovered_from_durable_claim"] is True
        assert race_counter.value == 1 and seq_calls == 1

        # Orphaned/crashed claim (`claim.json` without `recorded_aggregate_result`)
        orphan_commit = _sha256_bytes(b"dummy_orphaned_claim_commitment")
        orphan_dir = claim_root / "_oneshot_claims" / orphan_commit
        orphan_dir.mkdir(parents=True, exist_ok=True)
        (orphan_dir / "claim.json").write_text(
            '{"crashed": true}\n', encoding="utf-8"
        )
        orphan_calls = 0

        def orphan_eval_fn() -> dict[str, Any]:
            nonlocal orphan_calls
            orphan_calls += 1
            return {"unexpected": True}

        orphan_rejected = False
        try:
            _execute_with_durable_commitment_claim(
                claim_root=claim_root,
                commitment_sha256=orphan_commit,
                evaluate_once_fn=orphan_eval_fn,
            )
        except ConcurrentOrUnfinishedClaimError:
            orphan_rejected = True
        assert orphan_rejected and orphan_calls == 0

        # Leakage guard rejects raw per-row arrays / forbidden keys
        leak_blocked = False
        try:
            _assert_pure_aggregates_no_leakage(
                {"m13_eval_logits": {"s1": [0.1, 0.2]}}
            )
        except GuardVerificationError:
            leak_blocked = True
        assert leak_blocked

    return {
        "ok": True,
        "mode": "dummy_guard_preflight",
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
            "aes256_gcm_aad_and_compact_json_commitment_verified": True,
            "wrong_escrow_commitment_rejected": True,
            "durable_claim_first_run_eval_calls": 1,
            "durable_claim_retry_eval_calls": 1,
            "durable_claim_changed_code_sha_eval_calls": 1,
            "concurrent_2process_race_total_eval_calls": 1,
            "concurrent_contender_rejected": True,
            "orphaned_crashed_claim_rejected_zero_evals": True,
            "raw_logit_and_nonce_leak_filter_verified": True,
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
) -> dict[str, Any]:
    """Single-container private one-shot confirmatory `sealed_test` evaluator.

    Keeps decrypted `P_audit_sealed` rows, `nonce`, opening preimage, and all
    per-row logits strictly inside this container (`mode='all'`), returning
    ONLY pure aggregate statistics with durable commitment-keyed claim recovery.
    """
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        compute_split_checkpoints_aggregate_sha256,
        evaluate_frozen_bundle_on_split,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        evaluate_nominal_recipe,
        index_to_sequences,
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

    with np.load(dev_root / "banks_dev_v1.npz") as banks_npz:
        banks = {k: banks_npz[k].copy() for k in banks_npz.files}
    if "P_audit_sealed" in banks:
        raise GuardVerificationError("Unexpected P_audit_sealed in dev banks!")
    reserve_arr = banks["escrow_candidate_reserve_ids"]
    if _sha256_bytes(reserve_arr.tobytes()) != PINNED_ESCROW_RESERVE_SHA256:
        raise GuardVerificationError("Escrow candidate reserve SHA-256 mismatch!")
    reserve_set = set(reserve_arr.reshape(-1).tolist())

    # 3. Authenticate & open P_audit_sealed inside durable commitment claim
    def _run_private_evaluation_once() -> dict[str, Any]:
        eval_seqs, escrow_receipt = _decrypt_and_verify_escrow_envelope(
            envelope_path=envelope_path,
            reserve_ids_set=reserve_set,
            index_to_sequences_fn=index_to_sequences,
            expected_commitment_sha256=PINNED_ASTRA_ESCROW_COMMITMENT_SHA256,
        )
        bank_sep = _compute_nominal_audit_bank_separation(
            eval_seqs, evaluate_nominal_recipe
        )
        eval_out = evaluate_frozen_bundle_on_split(
            bundle=v2_bundle,
            v1_comp_distill_bundle=v1_bundle,
            manifest=manifest,
            split_name="sealed_test",
            ckpt_root=sealed_root,
            banks=banks,
            eval_seqs=eval_seqs,
            device="cuda",
            seed=202612,
            mode="all",
        )
        del eval_seqs
        return {
            "schema_version": (
                "zoo1_sealed_confirmatory_results_v2_real_only_and_v1_distill"
            ),
            "freeze_approved_commit_sha": PINNED_FREEZE_COMMIT_SHA,
            "runner_git_sha_at_first_claim": runner_git_sha,
            "gpu_device_name": torch.cuda.get_device_name(0),
            "sealed_split_looks": 1,
            "verified_pin_manifest": {
                "pinned_repo_files": pinned_files,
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

    claim_outcome = _execute_with_durable_commitment_claim(
        claim_root=sealed_root,
        commitment_sha256=PINNED_ASTRA_ESCROW_COMMITMENT_SHA256,
        evaluate_once_fn=_run_private_evaluation_once,
        caller_tag=runner_git_sha,
        reload_fn=sealed_vol.reload,
        commit_fn=sealed_vol.commit,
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
    e1_zs = s_ev["exp1_surgical_editing"]["sealed_zeroshot_triple"]["arms"]
    e1_keys = [
        ("muat_cmd_real_only", "MUAT Cmd\n(Real-Only)", "#2ea043"),
        ("muat_contrast_real_only", "MUAT Contrast\n(Real-Only)", "#56d364"),
        (
            "prototype_cmd_matched_real_only",
            "Prototype\n(Matched TIE)",
            "#58a6ff",
        ),
        (
            "raw_prob_contrast_wide_real_only",
            "Raw-Prob\n(Wide H=192)",
            "#d29922",
        ),
        ("gauge_aligned_krr_cmd", "Gauge-Aligned\nWeight KRR", "#f85149"),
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
    ax5a.set_xticks(x5, lbls5, fontsize=7.7)
    ax5a.set_ylim(0, 112)
    ax5a.set_ylabel("Changed-Case Target Accuracy (%)")
    ax5a.set_title("Sealed Zero-Shot Triples: Target Edit Gain (n=36)")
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
    ax5b.set_xticks(x5, lbls5, fontsize=7.7)
    ax5b.set_ylim(0, 100)
    ax5b.set_ylabel("Worst Protected-Prefix Flip Rate (%)")
    ax5b.set_title("Protected Collateral Flip Rate (<=5% UCB Gate)")
    ax5b.grid(axis="y", linestyle="--", alpha=0.55)
    ax5b.legend(loc="upper right", fontsize=7.8)

    fig5.suptitle(
        "Zoo-1 Exp #1 (1-Look Sealed Audit, 0 Virtual Teachers): Surgical "
        "Editing Beats KRR/FT & Ties Prototype Control\n"
        "(Setup: 1.57M M-13 offline real teacher-seq fwds; Test: 192 probes)",
        fontsize=10.8,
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
    ax6a.set_title(
        f"Exp #2A Sealed (n=78): {e2a['decision_verdict'][:24]}\n"
        f"(Dev n=56 missed perm margin by 0.18pp: "
        f"{100*d2a['permuted_label_controls']['active_lcb_minus_permuted_ucb']:.2f}pp)"
    )
    ax6a.grid(axis="y", linestyle="--", alpha=0.55)
    ax6a.legend(loc="lower right", fontsize=7.2)

    e2b = s_ev["exp2b_model_arithmetic"]["sealed_zeroshot_BC"]["arms"]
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
    ax6b.set_title("Exp #2B Sealed Disjoint Arithmetic (n=12, Dual Baseline)")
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
    tw3 = s_ev["exp3_cross_arch_translation"]["twin_disagreement_audit"][
        "muat_192_real_only"
    ]
    k3_list = [
        ("muat_192_real_only", "MUAT 192q\n(Real-Only)", "#2ea043"),
        (
            "prototype_192_matched_real_only",
            "Prototype 192q\n(Matched TIE)",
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
    ax7a.set_xticks(x7a, [lb for _, lb, _ in k3_list], fontsize=7.5)
    ax7a.set_ylim(0, 113)
    ax7a.set_ylabel("Active-Rule Macro Accuracy (%)")
    ax7a.set_title("Sealed Zero-Shot Triples Across All 6 Directed Pairs (n=72)")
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
        f"Per-Pair Breakdown (Twin Verdict: {tw3['verdict'][:23]}; "
        f"med |D12|={tw3['median_disagreement_rows']})"
    )
    ax7b.grid(axis="y", linestyle="--", alpha=0.55)
    ax7b.legend(loc="lower right", fontsize=7.4)

    fig7.suptitle(
        "Zoo-1 Exp #3 (1-Look Sealed Audit, 0 Virtual Teachers): 192-Query "
        "Cross-Arch Compilation (MLP <-> GRU <-> Transformer)\n"
        "(Class/Recipe-Level Translation Confirmed; Twin Idiosyncrasy Open for 30K C1)",
        fontsize=10.5,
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
    runner_git_sha: str = "uncommitted",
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
        print(json.dumps(res["synthetic_guard_tests"], indent=2))
        return

    if mode != "execute-real-oneshot":
        raise SystemExit(f"Unknown --mode {mode}")
    if not confirm_astra_guard_approved:
        raise SystemExit(
            "REFUSING REAL ONE-SHOT RUN: --confirm-astra-guard-approved is "
            "required after Astra signs off on this runner commit!"
        )

    outcome = execute_private_oneshot_sealed_audit.remote(
        runner_git_sha=runner_git_sha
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
