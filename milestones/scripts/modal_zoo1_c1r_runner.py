"""Modal Runner for Zoo-1 C1-R (~30K Independent-Block Pooled Simplex Replication).

Modes:
1. `--mode build-manifest-and-smoke` (DEFAULT, CPU-ONLY, $0 GPU, 0 VOLUMES):
   - Runs repo-root `ruff check` on `zoo1_c1r_replication.py` and this runner.
   - Builds deterministic `360`-slot (`8` dev + `16` sealed independent blocks)
     `zoo1_c1r_manifest.json` and verifies all 6 row pools are pairwise disjoint.
   - Executes cold active-toggle & non-interference tests:
     (a) `sampled512_conditional_simplex_pooled` has `0.0` sensitivity to overwriting
         undisclosed `oneshot_exact_probs`,
     (b) `sampled512_conditional_simplex_pooled` changes output strictly when `512`-draw
         counts flip `W+ <-> W-`,
     (c) boundary gap-clustering recovers `48/192` `q_mod == 0` rows without `q_mod`,
     (d) AST check verifies `_decrypt_and_verify_c1r_escrow` is called `0` times outside
         and `1` time inside `_run_private_evaluation_once`.
2. `--mode run-dev-only --confirm-astra-c1r-manifest-cosigned`:
   - Trains ONLY the `104` unique `dev_val` checkpoints (`120` slots across `8`
     independent blocks) on `muat-zoo1-c1r-dev` (`0` sealed/vault mounts, `0` sealed
     checkpoints generated!) and scores `score_c1r_on_split("dev_val", ...)`.
3. `--mode dummy-preflight`:
   - Verifies `64B[32:]` AES-256-GCM dummy envelope, full `score_c1r_on_split` surrogate
     dry-run, and 2-container Modal race + retry (`total_opens=1, total_scores=1`).
4. `--mode generate-sealed-only --confirm-astra-c1r-sealed-gen-approved`:
   - Trains the `208` unique `sealed_test` checkpoints (`240` slots across `16`
     independent blocks) on `muat-zoo1-c1r-sealed` (`0` vault mount, `0` escrow open!).
5. `--mode execute-oneshot --confirm-astra-c1r-oneshot-approved`:
   - Single guarded `0 -> 1` evaluation on `/evaluator/c1r-v1.sealed.json`.
"""
from __future__ import annotations

import ast
import base64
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
HARD_C1R_CAP_USD = 1.20
PINNED_ESCROW_SCHEMA = "muat-zoo1-c1r-evaluator-escrow-v1"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"
PROD_C1R_NAMESPACE = "prod_zoo1_c1r_v1"

C1R_SCIENTIFIC_MODULES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_c1r_replication.py",
]
C1R_RUFF_FILES = [
    *C1R_SCIENTIFIC_MODULES,
    "milestones/scripts/modal_zoo1_c1r_runner.py",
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

app = modal.App("muat-zoo1-c1r-replication-runner", image=image)
c1r_dev_vol = modal.Volume.from_name("muat-zoo1-c1r-dev", create_if_missing=True)
c1r_sealed_vol = modal.Volume.from_name("muat-zoo1-c1r-sealed", create_if_missing=True)
dummy_vol = modal.Volume.from_name(
    "muat-zoo1-oneshot-dummy-test", create_if_missing=True
)
vault_vol = modal.Volume.from_name(
    "muat-zoo1-v4-evaluator-vault", create_if_missing=True
)
claim_registry_dict = modal.Dict.from_name(
    "muat-zoo1-oneshot-claim-registry", create_if_missing=True
)


class C1RGuardError(RuntimeError):
    """Raised when any C1-R guard, hash, or billing check fails."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get_container_id() -> str:
    tid = os.environ.get("MODAL_TASK_ID", "").strip()
    if tid:
        return tid
    boot = Path("/proc/sys/kernel/random/boot_id")
    if boot.exists():
        return boot.read_text(encoding="utf-8").strip()
    return f"local-{os.getpid()}"


def query_provider_c1r_billing_summary(
    in_flight_reservation_usd: float = 0.25,
) -> dict[str, Any]:
    """Fail-closed lowercase Modal provider billing check for `*c1r*` apps."""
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
        raise C1RGuardError(f"Modal billing CLI failed: {proc.stderr}")
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise C1RGuardError("Malformed Modal billing JSON!")
    total = 0.0
    for row in rows:
        if (
            not isinstance(row, dict)
            or "description" not in row
            or "cost" not in row
            or "object_id" not in row
        ):
            raise C1RGuardError(f"Malformed billing row: {row!r}")
        c_val = float(row["cost"])
        if not math.isfinite(c_val) or c_val < 0.0:
            raise C1RGuardError(f"Invalid cost: {row!r}")
        if "c1r" in str(row["description"]).lower():
            total += c_val
    tot_plus_res = round(total + in_flight_reservation_usd, 8)
    return {
        "settled_c1r_usd": round(total, 8),
        "in_flight_reservation_usd": round(in_flight_reservation_usd, 4),
        "settled_plus_reservation_usd": tot_plus_res,
        "hard_c1r_cap_usd": HARD_C1R_CAP_USD,
        "within_cap": bool(tot_plus_res <= HARD_C1R_CAP_USD),
    }


def _extract_aes256_key(key_binding: Any, env_map: Mapping[str, str]) -> bytes:
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise C1RGuardError(f"Invalid key_binding {key_binding!r}")
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise C1RGuardError(f"Missing {PINNED_EVALUATOR_SECRET_ENV}")
    master = bytes.fromhex(raw_hex)
    if len(master) != 64:
        raise C1RGuardError("Master secret must be 64 bytes")
    return master[32:]


def _verify_c1r_ast_placement(script_path: Path) -> dict[str, int]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "execute_private_oneshot_c1r_audit"
        ):
            target_fn = node
            break
    if target_fn is None:
        raise C1RGuardError("Missing execute_private_oneshot_c1r_audit")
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
                and sub.func.id == "_decrypt_and_verify_c1r_escrow"
            ):
                outer_calls += 1
    if cb_fn is None:
        raise C1RGuardError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_c1r_escrow"
    )
    if outer_calls != 0 or cb_calls != 1:
        raise C1RGuardError(f"AST mismatch: outer={outer_calls}, cb={cb_calls}")
    return {"outer_decrypt_calls": outer_calls, "callback_decrypt_calls": cb_calls}


def _decrypt_and_verify_c1r_escrow(
    envelope_path: Path,
    reserve_id_set: set[int],
    expected_commitment_sha256: str,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    aad_b = base64.b64decode(obj["aad_base64"])
    if aad_b != expected_aad_str.encode("ascii"):
        raise C1RGuardError("AAD mismatch!")
    aes_key = _extract_aes256_key(obj["key_binding"], env_map)
    iv_b = bytes.fromhex(obj["iv_hex"])
    ct_b = base64.b64decode(obj["ciphertext_and_tag_base64"])
    try:
        op_b = AESGCM(aes_key).decrypt(iv_b, ct_b, aad_b)
    except InvalidTag as exc:
        raise C1RGuardError("Invalid AES-GCM tag!") from exc
    if _sha256_bytes(op_b) != expected_commitment_sha256:
        raise C1RGuardError("Opening commitment SHA-256 mismatch!")
    op = json.loads(op_b.decode("utf-8"))
    rids = [int(x) for x in op["c1r_audit_row_ids"]]
    if len(rids) != 3072 or len(set(rids)) != 3072:
        raise C1RGuardError("c1r_audit_row_ids must be 3072 unique IDs!")
    if not set(rids).issubset(reserve_id_set):
        raise C1RGuardError("c1r_audit_row_ids outside escrow reserve!")
    return rids, {
        "commitment_sha256": expected_commitment_sha256,
        "envelope_aad_verified": True,
        "c1r_audit_rows": 3072,
        "private_nonce_and_row_ids_redacted": True,
    }


def _assert_pure_aggregates(obj: Any, path: str = "root") -> None:
    forbidden = {"c1r_audit_row_ids", "escrow_nonce", "nonce", "opening_bytes"}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return
    if isinstance(obj, list):
        if len(obj) > 64:
            raise C1RGuardError(f"List length {len(obj)} > 64 at {path}")
        for i, v in enumerate(obj):
            _assert_pure_aggregates(v, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or k in forbidden:
                raise C1RGuardError(f"Forbidden key {k!r} at {path}")
            _assert_pure_aggregates(v, f"{path}.{k}")
        return
    raise C1RGuardError(f"Non-JSON type {type(obj).__name__} at {path}")


def _execute_durable_claim(
    claim_root: Path,
    claim_vol: modal.Volume,
    claim_dict: modal.Dict,
    namespace: str,
    commitment_sha256: str,
    evaluate_once_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    dict_key = f"{namespace}:{commitment_sha256}"
    claim_dir = claim_root / "_oneshot_claims" / namespace / commitment_sha256
    res_p = claim_dir / "recorded_aggregate_result.json"
    claim_p = claim_dir / "claim.json"

    claim_vol.reload()
    if res_p.exists():
        return {
            "commitment_sha256": commitment_sha256,
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "result": json.loads(res_p.read_text(encoding="utf-8")),
        }

    token = f"{_get_container_id()}:{uuid.uuid4().hex}"
    won = claim_dict.put(
        dict_key,
        {"status": "IN_FLIGHT", "token": token, "ts": time.time()},
        skip_if_exists=True,
    )
    if not won:
        claim_vol.reload()
        if res_p.exists():
            return {
                "commitment_sha256": commitment_sha256,
                "fresh_evaluation_executed": False,
                "recovered_from_durable_claim": True,
                "result": json.loads(res_p.read_text(encoding="utf-8")),
            }
        raise C1RGuardError(f"Commitment {commitment_sha256} already claimed!")

    if claim_p.exists():
        raise C1RGuardError(f"Durable volume claim already exists at {claim_p}!")

    claim_dir.mkdir(parents=True, exist_ok=True)
    claim_p.write_text(json.dumps({"token": token}) + "\n", encoding="utf-8")
    claim_vol.commit()

    res_obj = evaluate_once_fn()
    _assert_pure_aggregates(res_obj)
    res_p.write_text(
        json.dumps(res_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    claim_vol.commit()
    claim_dict[dict_key] = {"status": "COMMITTED", "token": token}
    return {
        "commitment_sha256": commitment_sha256,
        "fresh_evaluation_executed": True,
        "recovered_from_durable_claim": False,
        "result": res_obj,
    }


def _verify_c1r_pre_claim_public_pins(
    repo_root: Path,
    env_path: Path,
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_module_digests: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, str]]:
    """Enforce ALL public pins BEFORE durable claim (`0` opens / `0` scores on tamper!)."""
    from model_zoo.dataset_generation.zoo1_c1r_replication import (
        build_c1r_manifest,
        generate_c1r_row_pools,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json

    for pin_name, pin_val in (
        ("expected_commitment_sha256", expected_commitment_sha256),
        ("expected_runner_sha256", expected_runner_sha256),
        ("expected_manifest_sha256", expected_manifest_sha256),
        ("expected_reserve_sha256", expected_reserve_sha256),
        ("expected_ciphertext_file_sha256", expected_ciphertext_file_sha256),
    ):
        if not isinstance(pin_val, str) or len(pin_val) != 64:
            raise C1RGuardError(f"Mandatory 64-hex pin missing/invalid: {pin_name}")
    if not freeze_commit_sha or len(freeze_commit_sha) < 7:
        raise C1RGuardError("Mandatory freeze_commit_sha missing!")

    self_sha = _sha256_bytes(
        (repo_root / "milestones/scripts/modal_zoo1_c1r_runner.py").read_bytes()
    )
    if self_sha != expected_runner_sha256:
        raise C1RGuardError(f"Runner SHA {self_sha} != {expected_runner_sha256}")

    if set(expected_module_digests.keys()) != set(C1R_SCIENTIFIC_MODULES):
        raise C1RGuardError("expected_module_digests keys != C1R_SCIENTIFIC_MODULES")
    act_mods: dict[str, str] = {}
    for rel in C1R_SCIENTIFIC_MODULES:
        act_sha = _sha256_bytes((repo_root / rel).read_bytes())
        if act_sha != expected_module_digests[rel]:
            raise C1RGuardError(
                f"Scientific module tamper on {rel}: {act_sha} != {expected_module_digests[rel]}"
            )
        act_mods[rel] = act_sha

    manifest = json.loads(
        (
            repo_root / "milestones/06_empirical_and_open_llms/zoo1_c1r_manifest.json"
        ).read_text(encoding="utf-8")
    )
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_man_sha = sha256_canonical_json(manifest_body)
    regenerated_man_sha = build_c1r_manifest()["manifest_sha256"]
    if (
        recomputed_man_sha != expected_manifest_sha256
        or manifest.get("manifest_sha256") != expected_manifest_sha256
        or regenerated_man_sha != expected_manifest_sha256
    ):
        raise C1RGuardError("Recomputed canonical manifest SHA-256 mismatch!")

    pools = generate_c1r_row_pools()
    act_res_sha = pools["pool_digests"]["escrow_candidate_reserve_c1r_sha256"]
    if act_res_sha != expected_reserve_sha256:
        raise C1RGuardError(f"Reserve SHA {act_res_sha} != {expected_reserve_sha256}")

    if not env_path.exists():
        raise C1RGuardError(f"Missing escrow envelope {env_path}")
    raw_ct_file = env_path.read_bytes()
    act_ct_sha = _sha256_bytes(raw_ct_file)
    if act_ct_sha != expected_ciphertext_file_sha256:
        raise C1RGuardError(
            f"Ciphertext SHA {act_ct_sha} != {expected_ciphertext_file_sha256}"
        )
    aad_str = (
        f"{PINNED_ESCROW_SCHEMA}|{freeze_commit_sha}|"
        f"{act_res_sha}|{recomputed_man_sha}"
    )
    env_obj = json.loads(raw_ct_file.decode("utf-8"))
    if env_obj.get("key_binding") != PINNED_KEY_BINDING:
        raise C1RGuardError("Public header key_binding mismatch!")
    if base64.b64decode(env_obj.get("aad_base64", "")) != aad_str.encode("ascii"):
        raise C1RGuardError("Public header AAD mismatch!")

    return manifest, pools, aad_str, act_mods


@app.function(cpu=2.0, memory=4096, timeout=300)
def build_c1r_manifest_and_cpu_smoke() -> dict[str, Any]:
    """Zero-GPU pre-data manifest builder + Ruff + cold non-interference unit checks."""
    import sys

    proc = subprocess.run(
        ["ruff", "check", *C1R_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise C1RGuardError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

    ast_chk = _verify_c1r_ast_placement(
        Path("/repo/milestones/scripts/modal_zoo1_c1r_runner.py")
    )

    sys.path.insert(0, "/repo")
    import numpy as np

    from model_zoo.dataset_generation.zoo1_c1r_replication import (
        BOUNDARY_AXES_GRID_9,
        build_c1r_manifest,
        generate_c1r_row_pools,
        infer_gap_pooled_conditional_simplex_05,
        predict_c1r_arm_penc_probs,
    )
    from model_zoo.dataset_generation.zoo1_c_compilers import (
        predict_c1_surface_from_opaque_packet,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c1_target_probs,
        c12_index_to_sequences,
        generate_c12_row_pools,
    )

    pools = generate_c1r_row_pools()
    manifest = build_c1r_manifest()
    penc_seqs = c12_index_to_sequences(pools["P_enc_c1r_ids"])
    diag32 = manifest["disclosed_diag32_indices"]

    # Cold synthetic non-interference & active-toggle checks on `sampled512_conditional_simplex_pooled`
    ax_sigs = np.stack(
        [c1_target_probs(penc_seqs, u, v, 1.0, 0) for (u, v) in BOUNDARY_AXES_GRID_9],
        axis=0,
    ).astype(np.float32)
    ax_uv = np.asarray(BOUNDARY_AXES_GRID_9, dtype=np.float32)
    p05_wp = c1_target_probs(penc_seqs, 0.5, 0.5, 1.0, 0)
    p05_wm = c1_target_probs(penc_seqs, 0.5, 0.5, -1.0, 0)
    src_p = c1_target_probs(penc_seqs, 0.0, 0.75, 1.0, 1)

    rng = np.random.default_rng(12345)
    emp_wp = np.stack(
        [rng.multinomial(16, p05_wp[r]) / 16.0 for r in diag32], axis=0
    ).astype(np.float32)
    emp_wm = np.stack(
        [rng.multinomial(16, p05_wm[r]) / 16.0 for r in diag32], axis=0
    ).astype(np.float32)

    pkt_a = {
        "axes_sigs": ax_sigs,
        "axes_uv": ax_uv,
        "oneshot_exact_probs": p05_wp,
        "diag32_sampled512_probs": emp_wp,
    }
    # Overwrite undisclosed `oneshot_exact_probs` completely while keeping `emp_wp` fixed!
    pkt_b = {
        "axes_sigs": ax_sigs,
        "axes_uv": ax_uv,
        "oneshot_exact_probs": p05_wm * 0.1 + 0.1125,
        "diag32_sampled512_probs": emp_wp,
    }
    pkt_c = {
        "axes_sigs": ax_sigs,
        "axes_uv": ax_uv,
        "oneshot_exact_probs": p05_wp,
        "diag32_sampled512_probs": emp_wm,
    }
    out_a, gsz_a = predict_c1r_arm_penc_probs(
        "sampled512_conditional_simplex_pooled",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_a,
        diag32,
    )
    out_b, _ = predict_c1r_arm_penc_probs(
        "sampled512_conditional_simplex_pooled",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_b,
        diag32,
    )
    out_c, _ = predict_c1r_arm_penc_probs(
        "sampled512_conditional_simplex_pooled",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_c,
        diag32,
    )
    exact_logit_leak_diff = float(np.max(np.abs(out_a - out_b)))
    sign_toggle_diff = float(np.max(np.abs(out_a - out_c)))
    assert exact_logit_leak_diff == 0.0, "Exact-logit leakage in sampled512 arm!"
    assert sign_toggle_diff > 0.35, f"Sampled512 active-toggle too weak: {sign_toggle_diff}"
    assert gsz_a == 48, f"Expected gap clustering to recover 48 joint rows, got {gsz_a}"

    # True masked-sample vs 0.75-prob + 0.25-log blend parity test (Astra item i):
    pooled_05, _, _ = infer_gap_pooled_conditional_simplex_05(
        ax_sigs, ax_uv, emp_wp, diag32
    )
    masked_only_pkt = {
        "axes_sigs": ax_sigs,
        "axes_uv": ax_uv,
        "oneshot_exact_probs": pooled_05,
    }
    out_blend = predict_c1_surface_from_opaque_packet(
        "joint_1shot_exact_logits", src_p, 0.0, 0.75, 1.0, 1.0, masked_only_pkt
    )
    out_poly_only = predict_c1_surface_from_opaque_packet(
        "degree2_tensor_poly_1shot", src_p, 0.0, 0.75, 1.0, 1.0, masked_only_pkt
    )
    blend_parity_diff = float(np.max(np.abs(out_a - out_blend)))
    vs_pure_poly_diff = float(np.max(np.abs(out_a - out_poly_only)))
    # Also test a peaked non-quadratic synthetic source (where 0.25 log-shift diverges
    # strongly from pure linear probability-shift, reproducing Astra's ~0.18 cold test!):
    peaked_src = np.full((192, 8), 0.002, dtype=np.float32)
    peaked_src[:, 0] = 0.986
    out_peak_primary, _ = predict_c1r_arm_penc_probs(
        "sampled512_conditional_simplex_pooled",
        peaked_src,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_a,
        diag32,
    )
    out_peak_poly = predict_c1_surface_from_opaque_packet(
        "degree2_tensor_poly_1shot", peaked_src, 0.0, 0.75, 1.0, 1.0, masked_only_pkt
    )
    vs_pure_poly_peaked_diff = float(np.max(np.abs(out_peak_primary - out_peak_poly)))
    assert blend_parity_diff == 0.0, f"Masked-sample vs blend mismatch: {blend_parity_diff}"
    assert vs_pure_poly_diff > 5e-4, f"Analytic blend vs poly diff too small: {vs_pure_poly_diff}"
    assert vs_pure_poly_peaked_diff > 0.05, (
        f"Peaked synthetic blend vs pure polynomial diff too small: {vs_pure_poly_peaked_diff}"
    )

    # Explicit 108-pair cross-generation zero-overlap audit vs M6-02A (Astra item ii):
    prior_m602a = generate_c12_row_pools(master_seed=20261220)
    prior_named = {
        k: set(np.asarray(v, dtype=np.int64).tolist())
        for k, v in sorted(prior_m602a.items())
        if k.endswith("_ids")
    }
    new_named = {
        k: set(np.asarray(pools[k], dtype=np.int64).tolist())
        for k in (
            "U_train_ids",
            "X_qc_ids",
            "P_enc_c1r_ids",
            "P_opt_192_c1r_ids",
            "D_eval_dev_c1r_ids",
            "escrow_candidate_reserve_c1r_ids",
        )
    }
    n_pair_checks = 0
    max_overlap = 0
    for nk, ns in new_named.items():
        for ok, os_set in prior_named.items():
            ov = len(ns & os_set)
            assert ov == 0, f"Overlap {ov} between {nk} and {ok}"
            max_overlap = max(max_overlap, ov)
            n_pair_checks += 1

    # Explicit whole-block sharding unique-binding check (Astra item iii):
    dev_subs = [s for s in manifest["subjects"] if s["split"] == "dev_val"]
    sealed_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
    dev_shards = _build_whole_block_shards(dev_subs, n_shards=8)
    sealed_shards = _build_whole_block_shards(sealed_subs, n_shards=8)
    dev_cold = sum(
        len({_expected_c1r_binding(s, pools["pool_digests"]) for s in sh["subjects"]})
        for sh in dev_shards
    )
    sealed_cold = sum(
        len({_expected_c1r_binding(s, pools["pool_digests"]) for s in sh["subjects"]})
        for sh in sealed_shards
    )
    assert dev_cold == 104, f"Expected 104 dev cold trainings, got {dev_cold}"
    assert sealed_cold == 208, f"Expected 208 sealed cold trainings, got {sealed_cold}"
    assert {s["arch_id"] for s in dev_shards[0]["subjects"]} == {"c_mlp_30k"}
    assert {s["arch_id"] for s in dev_shards[1]["subjects"]} == {"c_tf_30k"}

    mod_digests = {
        rel: _sha256_bytes((Path("/repo") / rel).read_bytes())
        for rel in C1R_SCIENTIFIC_MODULES
    }
    return {
        "manifest": manifest,
        "smoke_checks": {
            "ruff_passed": True,
            "ast_decrypt_placement": ast_chk,
            "sampled512_undisclosed_exact_logit_sensitivity": exact_logit_leak_diff,
            "sampled512_vs_masked_joint_blend_max_diff": blend_parity_diff,
            "sampled512_vs_pure_degree2_poly_analytic_diff": round(vs_pure_poly_diff, 6),
            "sampled512_vs_pure_degree2_poly_peaked_synthetic_diff": round(
                vs_pure_poly_peaked_diff, 6
            ),
            "sampled512_wplus_vs_wminus_active_toggle_max_shift": round(
                sign_toggle_diff, 6
            ),
            "gap_clustering_recovered_joint_rows": gsz_a,
            "cross_generation_m602a_pool_pair_checks": n_pair_checks,
            "cross_generation_m602a_max_overlap_rows": max_overlap,
            "whole_block_sharding_unique_trainings": {
                "dev_val_cold_trainings_across_8_shards": dev_cold,
                "sealed_test_cold_trainings_across_8_shards": sealed_cold,
                "sentinel_wave0_arches": ["c_mlp_30k", "c_tf_30k"],
            },
            "scientific_module_digests": mod_digests,
        },
    }


def _expected_c1r_binding(
    spec: dict[str, Any], pool_digests: dict[str, str]
) -> str:
    spec_key = {
        k: v
        for k, v in spec.items()
        if k
        not in (
            "subject_id",
            "world_sign",
            "twin_pair_id",
            "target_u",
            "target_v",
            "flip_target_u",
            "flip_target_v",
            "flip_hold_is_v",
            "sample512_seed",
        )
    }
    if float(spec["u"]) * float(spec["v"]) != 0.0:
        spec_key["world_sign"] = float(spec["world_sign"])
    return _sha256_bytes(
        json.dumps(
            {
                "rule_version": "muat_m6_02a_c1r_independent_block_v1",
                "spec_key": spec_key,
                "U_train_sha256": pool_digests["U_train_sha256"],
                "X_qc_sha256": pool_digests["X_qc_sha256"],
                "escrow_sha256": pool_digests["escrow_candidate_reserve_c1r_sha256"],
            },
            sort_keys=True,
        ).encode("utf-8")
    )


def _build_whole_block_shards(
    split_subs: list[dict[str, Any]], n_shards: int = 8
) -> list[dict[str, Any]]:
    """Partition by WHOLE `cluster_block_id`, interleaved `(MLP, TF, MLP, TF, ...)`.

    Guarantees:
    - Every paired `W+/W-` boundary source twin sits on the SAME worker (`104` cold
      trainings across 8 `dev_val` shards, `208` across 8 `sealed_test` shards).
    - `shards[:2]` is always `1` complete `c_mlp_30k` block + `1` complete `c_tf_30k`
      block for metered Wave-0 sentinel cost verification!
    """
    by_blk: dict[str, list[dict[str, Any]]] = {}
    for s in split_subs:
        by_blk.setdefault(s["cluster_block_id"], []).append(s)
    mlp_blks = sorted(k for k, v in by_blk.items() if v[0]["arch_id"] == "c_mlp_30k")
    tf_blks = sorted(k for k, v in by_blk.items() if v[0]["arch_id"] == "c_tf_30k")
    assert len(mlp_blks) == len(tf_blks)
    interleaved: list[str] = []
    for mb, tb in zip(mlp_blks, tf_blks, strict=True):
        interleaved.extend([mb, tb])
    assert len(interleaved) % n_shards == 0
    blks_per_shard = len(interleaved) // n_shards
    shards: list[dict[str, Any]] = []
    for sh_i in range(n_shards):
        chosen = interleaved[sh_i * blks_per_shard : (sh_i + 1) * blks_per_shard]
        sh_subs: list[dict[str, Any]] = []
        for bid in chosen:
            sh_subs.extend(by_blk[bid])
        shards.append({"shard_id": sh_i, "block_ids": chosen, "subjects": sh_subs})
    return shards


def _assert_paired_boundary_source_digests_equal(
    split_subs: list[dict[str, Any]], digests_map: Mapping[str, str]
) -> int:
    """Assert every paired `W+/W-` boundary source twin has identical file SHA-256."""
    blk_ids = sorted({s["cluster_block_id"] for s in split_subs})
    n_pairs = 0
    for bid in blk_ids:
        for sib_k in (0, 1):
            kp = f"{bid}_src_Wplus_s{sib_k}"
            km = f"{bid}_src_Wminus_s{sib_k}"
            if digests_map.get(kp) != digests_map.get(km) or not digests_map.get(kp):
                raise C1RGuardError(
                    f"Paired boundary source digest mismatch: {kp}={digests_map.get(kp)} "
                    f"vs {km}={digests_map.get(km)}"
                )
            n_pairs += 1
    return n_pairs


def _train_c1r_shard_impl(payload: dict[str, Any], ckpt_dir: Path) -> dict[str, Any]:
    import sys

    t_start = time.perf_counter()
    sys.path.insert(0, "/repo")
    import torch

    from model_zoo.dataset_generation.zoo1_c1r_replication import generate_c1r_row_pools
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c1_target_probs,
        c12_index_to_sequences,
        train_c_subject,
    )

    device = "cuda"
    pools = generate_c1r_row_pools()
    tr_seqs = c12_index_to_sequences(pools["U_train_ids"])
    qc_seqs = c12_index_to_sequences(pools["X_qc_ids"])
    x_tr = torch.from_numpy(tr_seqs).long().to(device)
    x_qc = torch.from_numpy(qc_seqs).long().to(device)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    mem_cache: dict[str, bytes] = {}
    regen_incomp: list[str] = []
    n_qual = 0
    n_fresh_trained = 0
    n_cached_reused = 0

    for spec in payload["subjects"]:
        sid = spec["subject_id"]
        out_p = ckpt_dir / f"{sid}.pt"
        exp_bind = _expected_c1r_binding(spec, pools["pool_digests"])

        if out_p.exists():
            try:
                raw_old = out_p.read_bytes()
                bl = torch.load(
                    io.BytesIO(raw_old), map_location="cpu", weights_only=True
                )
            except (RuntimeError, EOFError, zipfile.BadZipFile, pickle.UnpicklingError):
                regen_incomp.append(sid)
                bl = None
                raw_old = b""
            if (
                isinstance(bl, dict)
                and "state_dict" in bl
                and bl.get("binding_digest") == exp_bind
                and isinstance(bl.get("qualified"), bool)
            ):
                if float(spec["u"]) * float(spec["v"]) == 0.0:
                    mem_cache[exp_bind] = raw_old
                digests[sid] = _sha256_bytes(raw_old)
                q_flag = bool(bl["qualified"])
                if q_flag:
                    n_qual += 1
                n_cached_reused += 1
                records.append(
                    {
                        "subject_id": sid,
                        "arch_id": spec["arch_id"],
                        "role": spec["role"],
                        "qualified": q_flag,
                        "qc_js": float(bl.get("qc_js", -1.0)),
                        "cached": True,
                    }
                )
                continue

        if exp_bind in mem_cache:
            raw_c = mem_cache[exp_bind]
            out_p.write_bytes(raw_c)
            digests[sid] = _sha256_bytes(raw_c)
            bl_c = torch.load(io.BytesIO(raw_c), map_location="cpu", weights_only=True)
            q_flag = bool(bl_c["qualified"])
            if q_flag:
                n_qual += 1
            records.append(
                {
                    "subject_id": sid,
                    "arch_id": spec["arch_id"],
                    "role": spec["role"],
                    "qualified": q_flag,
                    "qc_js": float(bl_c.get("qc_js", -1.0)),
                    "cached": False,
                }
            )
            continue

        p_tr = torch.from_numpy(
            c1_target_probs(
                tr_seqs, spec["u"], spec["v"], spec["world_sign"], spec["sib_id"]
            )
        ).to(device)
        p_qc = torch.from_numpy(
            c1_target_probs(
                qc_seqs, spec["u"], spec["v"], spec["world_sign"], spec["sib_id"]
            )
        ).to(device)

        m, qc_metrics = train_c_subject(
            spec["arch_id"],
            x_tr,
            p_tr,
            x_qc,
            p_qc,
            lineage_seed=int(spec["lineage_seed"]),
            epochs=52,
            batch_size=512,
        )
        n_fresh_trained += 1
        js_val = float(qc_metrics["qc_js_divergence"])
        qual = bool(js_val <= 0.035)
        if qual:
            n_qual += 1

        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                "binding_digest": exp_bind,
                "qualified": qual,
                "qc_js": round(js_val, 6),
            },
            out_p,
        )
        raw_new = out_p.read_bytes()
        if float(spec["u"]) * float(spec["v"]) == 0.0:
            mem_cache[exp_bind] = raw_new
        digests[sid] = _sha256_bytes(raw_new)
        records.append(
            {
                "subject_id": sid,
                "arch_id": spec["arch_id"],
                "role": spec["role"],
                "qualified": qual,
                "qc_js": round(js_val, 6),
                "cached": False,
            }
        )

    return {
        "n_total": len(payload["subjects"]),
        "n_qualified": n_qual,
        "n_fresh_trained": n_fresh_trained,
        "n_cached_reused": n_cached_reused,
        "gpu_elapsed_sec": round(time.perf_counter() - t_start, 3),
        "regenerated_incomplete_writes": regen_incomp,
        "digests": digests,
        "records": records,
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/c1r_dev": c1r_dev_vol},
)
def train_c1r_dev_shard(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] == "dev_val"
    out = _train_c1r_shard_impl(payload, Path("/vol/c1r_dev/checkpoints"))
    c1r_dev_vol.commit()
    return out


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1200,
    volumes={"/vol/c1r_dev": c1r_dev_vol.read_only()},
)
def evaluate_c1r_dev_split() -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1r_replication import (
        generate_c1r_row_pools,
        score_c1r_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
        sha256_canonical_json,
    )

    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c1r_manifest.json"
        ).read_text(encoding="utf-8")
    )
    pools = generate_c1r_row_pools()
    ckpt_root = Path("/vol/c1r_dev/checkpoints")
    dev_subs = [s for s in manifest["subjects"] if s["split"] == "dev_val"]
    dmap = {}
    for s in dev_subs:
        p = ckpt_root / f"{s['subject_id']}.pt"
        dmap[s["subject_id"]] = _sha256_bytes(p.read_bytes())
    assert len(dmap) == 120
    n_eq_pairs = _assert_paired_boundary_source_digests_equal(dev_subs, dmap)
    assert n_eq_pairs == 16
    scored = score_c1r_on_split(
        "dev_val",
        manifest,
        ckpt_root,
        pools,
        c12_index_to_sequences(pools["D_eval_dev_c1r_ids"]),
        device="cuda",
    )
    _assert_pure_aggregates(scored)
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_120_checkpoints_agg_sha256": sha256_canonical_json(dmap),
        "boundary_wplus_wminus_byte_identical_pairs": n_eq_pairs,
        "dev_val_evaluation": scored,
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/c1r_sealed": c1r_sealed_vol},
)
def train_c1r_sealed_shard(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] == "sealed_test"
    out = _train_c1r_shard_impl(payload, Path("/vol/c1r_sealed/checkpoints"))
    c1r_sealed_vol.commit()
    return out


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=300,
    max_containers=4,
    volumes={"/vol/dummy": dummy_vol},
)
def _race_c1r_dummy_worker(payload: dict[str, Any]) -> dict[str, Any]:
    rem = float(payload["barrier_epoch"]) - time.time()
    if rem > 0:
        time.sleep(min(rem, 10.0))
    opens = 0
    scores = 0

    def _cb() -> dict[str, Any]:
        nonlocal opens, scores
        opens += 1
        scores += 1
        return {"ok": True}

    try:
        res = _execute_durable_claim(
            Path("/vol/dummy"),
            dummy_vol,
            claim_registry_dict,
            payload["namespace"],
            payload["commitment"],
            _cb,
        )
        return {
            "container_id": _get_container_id(),
            "status": "won_or_cached",
            "fresh": bool(res["fresh_evaluation_executed"]),
            "opens": opens,
            "scores": scores,
        }
    except C1RGuardError:
        return {
            "container_id": _get_container_id(),
            "status": "rejected_contender",
            "fresh": False,
            "opens": opens,
            "scores": scores,
        }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1200,
    volumes={"/vol/c1r_dev": c1r_dev_vol.read_only()},
)
def run_c1r_dummy_preflight() -> dict[str, Any]:
    import sys

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1r_replication import (
        generate_c1r_row_pools,
        score_c1r_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import c12_index_to_sequences

    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c1r_manifest.json"
        ).read_text(encoding="utf-8")
    )
    pools = generate_c1r_row_pools()

    fake_hex = ("33" * 32) + ("44" * 32)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_hex}
    non_esc = sorted(pools["U_train_ids"][:3072].tolist())
    dummy_op = {"c1r_audit_row_ids": non_esc, "escrow_nonce": "dummy_c1r"}
    op_b = json.dumps(dummy_op, sort_keys=True, separators=(",", ":")).encode("ascii")
    comm = _sha256_bytes(op_b)
    res_sha = pools["pool_digests"]["escrow_candidate_reserve_c1r_sha256"]
    aad = f"{PINNED_ESCROW_SCHEMA}|dummy00|{res_sha}|{manifest['manifest_sha256']}"
    iv = b"\x05" * 12
    ct = AESGCM(bytes.fromhex(fake_hex)[32:]).encrypt(iv, op_b, aad.encode("ascii"))
    tp = Path("/tmp/dummy_c1r_escrow.json")
    tp.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": iv.hex(),
                "aad_base64": base64.b64encode(aad.encode("ascii")).decode("ascii"),
                "ciphertext_and_tag_base64": base64.b64encode(ct).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    ct_sha = _sha256_bytes(tp.read_bytes())
    runner_sha = _sha256_bytes(
        Path("/repo/milestones/scripts/modal_zoo1_c1r_runner.py").read_bytes()
    )
    mod_digs = {
        rel: _sha256_bytes((Path("/repo") / rel).read_bytes())
        for rel in C1R_SCIENTIFIC_MODULES
    }
    # Verify happy-path pre-claim public pin check AND 4 tamper cases (0 opens, 0 scores!)
    _verify_c1r_pre_claim_public_pins(
        Path("/repo"),
        tp,
        "dummy00",
        comm,
        runner_sha,
        manifest["manifest_sha256"],
        res_sha,
        ct_sha,
        mod_digs,
    )
    bad_mods = dict(mod_digs)
    bad_mods[C1R_SCIENTIFIC_MODULES[-1]] = "0" * 64
    tamper_cases = [
        ("empty_ciphertext_pin", (comm, runner_sha, manifest["manifest_sha256"], res_sha, "", mod_digs)),
        ("wrong_ciphertext_pin", (comm, runner_sha, manifest["manifest_sha256"], res_sha, "1" * 64, mod_digs)),
        ("wrong_manifest_pin", (comm, runner_sha, "2" * 64, res_sha, ct_sha, mod_digs)),
        ("wrong_reserve_pin", (comm, runner_sha, manifest["manifest_sha256"], "3" * 64, ct_sha, mod_digs)),
        ("tampered_module_pin", (comm, runner_sha, manifest["manifest_sha256"], res_sha, ct_sha, bad_mods)),
    ]
    for tname, targs in tamper_cases:
        tamper_rejected = False
        try:
            _verify_c1r_pre_claim_public_pins(Path("/repo"), tp, "dummy00", *targs)
        except C1RGuardError:
            tamper_rejected = True
        assert tamper_rejected, f"Tamper case {tname} was NOT rejected pre-claim!"

    rids, rec = _decrypt_and_verify_c1r_escrow(
        tp, set(pools["U_train_ids"].tolist()), comm, aad, env=fake_env
    )
    assert len(rids) == 3072 and rec["envelope_aad_verified"] is True

    scored = score_c1r_on_split(
        "dev_val",
        manifest,
        Path("/vol/c1r_dev/checkpoints"),
        pools,
        c12_index_to_sequences(pools["D_eval_dev_c1r_ids"]),
        device="cuda",
    )
    _assert_pure_aggregates(scored)
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "reserve_sha256": res_sha,
        "verified_runner_script_sha256": runner_sha,
        "verified_scientific_module_digests": mod_digs,
        "pre_claim_public_tamper_cases_rejected": len(tamper_cases),
        "surrogate_dryrun_passed": True,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
    volumes={
        "/vol/c1r_sealed": c1r_sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
)
def execute_private_oneshot_c1r_audit(
    expected_commitment_sha256: str,
    freeze_commit_sha: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_sealed_240_json_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    """Single guarded `0 -> 1` confirmatory opening of `/evaluator/c1r-v1.sealed.json`."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1r_replication import score_c1r_on_split
    from model_zoo.dataset_generation.zoo1_c_tasks import c12_index_to_sequences

    env_path = Path("/evaluator/c1r-v1.sealed.json")
    vault_vol.reload()
    manifest, pools, aad_str, act_mods = _verify_c1r_pre_claim_public_pins(
        Path("/repo"),
        env_path,
        freeze_commit_sha,
        expected_commitment_sha256,
        expected_runner_sha256,
        expected_manifest_sha256,
        expected_reserve_sha256,
        expected_ciphertext_file_sha256,
        expected_module_digests,
    )
    self_sha = expected_runner_sha256

    c1r_sealed_vol.reload()
    sealed_root = Path("/vol/c1r_sealed/checkpoints")
    s_digests: dict[str, str] = {}
    exp_paths: set[Path] = set()
    sealed_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
    for s in sealed_subs:
        sp = (sealed_root / f"{s['subject_id']}.pt").resolve()
        if not sp.exists():
            raise C1RGuardError(f"Missing sealed ckpt {sp}")
        exp_paths.add(sp)
        s_digests[s["subject_id"]] = _sha256_bytes(sp.read_bytes())
    actual_pts = {p.resolve() for p in sealed_root.rglob("*.pt")}
    if actual_pts != exp_paths or len(s_digests) != 240:
        raise C1RGuardError("240-checkpoint set bijection mismatch!")
    n_eq_sealed = _assert_paired_boundary_source_digests_equal(sealed_subs, s_digests)
    if n_eq_sealed != 32:
        raise C1RGuardError(f"Expected 32 equal boundary source pairs, got {n_eq_sealed}")
    actual_240_sha = _sha256_bytes(
        (json.dumps(s_digests, sort_keys=True) + "\n").encode("utf-8")
    )
    if actual_240_sha != expected_sealed_240_json_sha256:
        raise C1RGuardError("240-checkpoint aggregate SHA mismatch!")

    def _run_private_evaluation_once() -> dict[str, Any]:
        t0 = time.perf_counter()
        vault_vol.reload()
        rids, esc_rec = _decrypt_and_verify_c1r_escrow(
            env_path,
            set(pools["escrow_candidate_reserve_c1r_ids"].tolist()),
            expected_commitment_sha256,
            aad_str,
        )
        eval_seqs = c12_index_to_sequences(rids)
        scored = score_c1r_on_split(
            "sealed_test",
            manifest,
            sealed_root,
            pools,
            eval_seqs,
            device="cuda",
        )
        return {
            "freeze_commit_sha": freeze_commit_sha,
            "runner_script_sha256_verified": self_sha,
            "scientific_module_digests_verified": act_mods,
            "manifest_sha256": expected_manifest_sha256,
            "reserve_sha256_verified": expected_reserve_sha256,
            "ciphertext_file_sha256_verified": expected_ciphertext_file_sha256,
            "sealed_240_checkpoints_json_sha256": actual_240_sha,
            "boundary_wplus_wminus_byte_identical_pairs": n_eq_sealed,
            "escrow_verification_receipt": esc_rec,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_test_evaluation": scored,
        }

    return _execute_durable_claim(
        Path("/vol/c1r_sealed"),
        c1r_sealed_vol,
        claim_registry_dict,
        PROD_C1R_NAMESPACE,
        expected_commitment_sha256,
        _run_private_evaluation_once,
    )


@app.local_entrypoint()
def main(
    mode: str = "build-manifest-and-smoke",
    confirm_astra_c1r_manifest_cosigned: bool = False,
    confirm_astra_c1r_sealed_gen_approved: bool = False,
    confirm_astra_c1r_oneshot_approved: bool = False,
    commitment_sha256: str = "",
    freeze_commit_sha: str = "",
    sealed_240_json_sha256: str = "",
    ciphertext_file_sha256: str = "",
) -> None:
    out_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    if mode == "build-manifest-and-smoke":
        res = build_c1r_manifest_and_cpu_smoke.remote()
        man_p = out_dir / "zoo1_c1r_manifest.json"
        man_p.write_text(
            json.dumps(res["manifest"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        smk_p = out_dir / "zoo1_c1r_preopen_smoke.json"
        smk_p.write_text(
            json.dumps(
                {
                    "manifest_sha256": res["manifest"]["manifest_sha256"],
                    "counts": res["manifest"]["counts"],
                    **res["smoke_checks"],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {man_p} (SHA-256={res['manifest']['manifest_sha256']})")
        print(f"Wrote {smk_p}")
        return

    if mode == "run-dev-only":
        if not confirm_astra_c1r_manifest_cosigned:
            raise RuntimeError("Requires --confirm-astra-c1r-manifest-cosigned")
        bill = query_provider_c1r_billing_summary(in_flight_reservation_usd=0.25)
        if not bill["within_cap"]:
            raise RuntimeError(f"C1-R budget cap exceeded: {bill}")
        manifest = json.loads(
            (out_dir / "zoo1_c1r_manifest.json").read_text(encoding="utf-8")
        )
        dev_subs = [s for s in manifest["subjects"] if s["split"] == "dev_val"]
        shards = _build_whole_block_shards(dev_subs, n_shards=8)
        # Stage 1: Metered Wave-0 Sentinel (1 MLP block + 1 TF block = 26 unique ckpts)
        sent_outs = list(train_c1r_dev_shard.map(shards[:2]))
        sent_gpu_sec = sum(float(o["gpu_elapsed_sec"]) for o in sent_outs)
        # 24 total blocks across dev(8) + sealed(16) = 12x the 2-block sentinel!
        # Modal L4 + 2 CPU + 4 GiB RAM ~= $0.88/hr = $0.0002444/sec, plus $0.12 eval margin
        proj_train_and_eval_usd = round(12.0 * sent_gpu_sec * (0.88 / 3600.0) + 0.12, 6)
        bill_mid = query_provider_c1r_billing_summary(in_flight_reservation_usd=0.0)
        if bill_mid["settled_c1r_usd"] + proj_train_and_eval_usd > HARD_C1R_CAP_USD:
            raise RuntimeError(
                f"Sentinel cost gate tripped: settled={bill_mid['settled_c1r_usd']} + "
                f"projected={proj_train_and_eval_usd} > {HARD_C1R_CAP_USD}!"
            )
        rem_outs = list(train_c1r_dev_shard.map(shards[2:]))
        sh_outs = sent_outs + rem_outs
        tot_q = sum(o["n_qualified"] for o in sh_outs)
        if tot_q / len(dev_subs) < 0.85:
            raise RuntimeError(f"C1-R dev QC {tot_q}/{len(dev_subs)} < 85%!")
        dev_recs = [r for o in sh_outs for r in o["records"]]
        dev_strata: dict[str, dict[str, int]] = {}
        dev_failed: list[str] = []
        for r in dev_recs:
            sk = f"{r['arch_id']}:{r['role']}"
            st = dev_strata.setdefault(sk, {"qualified": 0, "total": 0})
            st["total"] += 1
            if r["qualified"]:
                st["qualified"] += 1
            else:
                dev_failed.append(r["subject_id"])
        ev = evaluate_c1r_dev_split.remote()
        ev["dev_qc"] = {
            "qualified": tot_q,
            "total": len(dev_subs),
            "first_wave_fresh_trained": sum(o["n_fresh_trained"] for o in sh_outs),
            "cached_reused_slots": sum(o["n_cached_reused"] for o in sh_outs),
            "sentinel_2block_gpu_sec": round(sent_gpu_sec, 3),
            "projected_full_c1r_usd_from_sentinel": proj_train_and_eval_usd,
            "qc_by_arch_and_role": dev_strata,
            "failed_subject_ids_retained": sorted(dev_failed),
        }
        ev["provider_billing"] = query_provider_c1r_billing_summary(0.20)
        dev_p = out_dir / "zoo1_c1r_dev_results.json"
        dev_p.write_text(
            json.dumps(ev, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Wrote C1-R dev results -> {dev_p}")
        return

    if mode == "dummy-preflight":
        pf = run_c1r_dummy_preflight.remote()
        ns = f"dummy_c1r_{uuid.uuid4().hex[:10]}"
        comm = _sha256_bytes(ns.encode("ascii"))
        bar = time.time() + 4.0
        r_res = list(
            _race_c1r_dummy_worker.map(
                [
                    {"namespace": ns, "commitment": comm, "barrier_epoch": bar},
                    {"namespace": ns, "commitment": comm, "barrier_epoch": bar},
                ]
            )
        )
        ret = _race_c1r_dummy_worker.remote(
            {"namespace": ns, "commitment": comm, "barrier_epoch": time.time()}
        )
        assert sum(r["opens"] for r in r_res) + ret["opens"] == 1
        assert sum(r["scores"] for r in r_res) + ret["scores"] == 1
        pf_p = out_dir / "zoo1_c1r_oneshot_preflight.json"
        pf_p.write_text(
            json.dumps(
                {
                    "preflight": pf,
                    "race_workers": r_res,
                    "retry_worker": ret,
                    "provider_billing": query_provider_c1r_billing_summary(0.20),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote C1-R preflight -> {pf_p}")
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_c1r_sealed_gen_approved:
            raise RuntimeError("Requires --confirm-astra-c1r-sealed-gen-approved")
        manifest = json.loads(
            (out_dir / "zoo1_c1r_manifest.json").read_text(encoding="utf-8")
        )
        s_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
        shards = _build_whole_block_shards(s_subs, n_shards=8)
        sh_outs = list(train_c1r_sealed_shard.map(shards))
        tot_q = sum(o["n_qualified"] for o in sh_outs)
        if tot_q / len(s_subs) < 0.85:
            raise RuntimeError(f"C1-R sealed QC {tot_q}/{len(s_subs)} < 85%!")
        merged_d = {}
        all_recs = []
        for o in sh_outs:
            merged_d.update(o["digests"])
            all_recs.extend(o["records"])
        n_eq_sealed = _assert_paired_boundary_source_digests_equal(s_subs, merged_d)
        assert n_eq_sealed == 32
        by_strata: dict[str, dict[str, int]] = {}
        failed_ids: list[str] = []
        for r in all_recs:
            sk = f"{r['arch_id']}:{r['role']}"
            st = by_strata.setdefault(sk, {"qualified": 0, "total": 0})
            st["total"] += 1
            if r["qualified"]:
                st["qualified"] += 1
            else:
                failed_ids.append(r["subject_id"])
        s240_sha = _sha256_bytes(
            (json.dumps(merged_d, sort_keys=True) + "\n").encode("utf-8")
        )
        rec_p = out_dir / "zoo1_c1r_sealed_checkpoints_receipt.json"
        rec_p.write_text(
            json.dumps(
                {
                    "manifest_sha256": manifest["manifest_sha256"],
                    "sealed_test_total": len(s_subs),
                    "sealed_test_qualified": tot_q,
                    "first_wave_fresh_trained": sum(
                        o["n_fresh_trained"] for o in sh_outs
                    ),
                    "cached_reused_slots": sum(o["n_cached_reused"] for o in sh_outs),
                    "boundary_wplus_wminus_byte_identical_pairs": n_eq_sealed,
                    "qc_by_arch_and_role": by_strata,
                    "failed_subject_ids_retained": sorted(failed_ids),
                    "sealed_240_checkpoints_json_sha256": s240_sha,
                    "provider_billing": query_provider_c1r_billing_summary(0.25),
                    "sealed_split_looks": 0,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote C1-R sealed ckpt receipt -> {rec_p}")
        return

    if mode != "execute-oneshot" or not confirm_astra_c1r_oneshot_approved:
        raise RuntimeError("Requires --mode execute-oneshot --confirm-astra-c1r-oneshot-approved")
    runner_sha = _sha256_bytes(Path(__file__).read_bytes())
    pf_meta = json.loads(
        (out_dir / "zoo1_c1r_oneshot_preflight.json").read_text(encoding="utf-8")
    )["preflight"]
    res = execute_private_oneshot_c1r_audit.remote(
        commitment_sha256,
        freeze_commit_sha,
        runner_sha,
        pf_meta["manifest_sha256"],
        pf_meta["reserve_sha256"],
        sealed_240_json_sha256,
        ciphertext_file_sha256,
        pf_meta["verified_scientific_module_digests"],
    )
    res["provider_billing_post_eval"] = query_provider_c1r_billing_summary(0.20)
    out_p = out_dir / "zoo1_c1r_sealed_confirmatory_results.json"
    out_p.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote C1-R confirmatory receipt -> {out_p}")
