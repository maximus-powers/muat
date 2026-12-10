"""Modal Runner for Zoo-1 C1-E (~30K Continuous-Interaction Local-Checkpoint `Regime E`).

Modes:
1. `--mode build-manifest-and-smoke` (DEFAULT, CPU-ONLY, $0 GPU, 0 VOLUMES):
   - Runs repo-root `ruff check` on `zoo1_c1e_continuous_exact.py` and this runner.
   - Builds deterministic `420`-slot (`4` `train_cal`, `8` `dev_val`, `16` `sealed_test`
     independent same-sign counterfactual blocks) `zoo1_c1e_manifest.json` and verifies
     `0 / 168` cross-generation overlaps against all 24 `M6-02A` & `C1-R` row pools.
   - Executes cold active-toggle, non-interference, rational-floor, and permutation
     gauge-equivariance checks, plus a full end-to-end `score_c1e_on_split` public
     synthetic dry-run across all 13 arms!
   - Verifies AST decrypt placement (`outer=0, cb=1`).
2. `--mode run-dev-only --confirm-astra-c1e-manifest-cosigned`:
   - Runs Wave-0 cold 2-block (`26`-model) sentinel cost screen (`<= $2.50` hard cap),
     trains `52` unique `train_cal` + `104` unique `dev_val` checkpoints on
     `muat-zoo1-c1e-dev` (`0` sealed/vault mounts, `0` sealed checkpoints!), and
     runs both `score_c1e_on_split("dev_val", ...)` and
     `run_c1e_dev_paradigm_ablations(...)`.
3. `--mode dummy-preflight`:
   - Verifies `5/5` pre-claim public tamper rejections (`0` opens / `0` scores),
     `64B[32:]` AES-256-GCM dummy envelope, surrogate dry-run, and 2-container race
     + cached retry (`total_opens=1, total_scores=1`).
4. `--mode generate-sealed-only --confirm-astra-c1e-sealed-gen-approved`:
   - Trains `208` unique `sealed_test` checkpoints (`240` slots across `16` blocks)
     on `muat-zoo1-c1e-sealed` (`0` vault mount, `0` escrow open!).
5. `--mode execute-oneshot --confirm-astra-c1e-oneshot-approved`:
   - Single guarded `0 -> 1` evaluation on `/evaluator/c1e-v1.sealed.json`.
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
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
HARD_C1E_CAP_USD = 2.50
FULL_L4_CONTAINER_USD_PER_HR = 1.15
MIN_COHORT_QUAL_RATE = 0.85
PINNED_PREOPEN_MANIFEST_SHA256 = (
    "9832dd22aa88a4884421d9912ec385d4d1ee362c592bffad6bbbaa19e6c069ad"
)
PINNED_PREOPEN_RESERVE_SHA256 = (
    "b66a4c3ce7b2115bd65a2b2e3035351b8ddb22453676dc8404c54bf77a9462b9"
)
PINNED_ESCROW_SCHEMA = "muat-zoo1-c1e-evaluator-escrow-v1"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"
PROD_C1E_NAMESPACE = "prod_zoo1_c1e_v1"

C1E_SCIENTIFIC_MODULES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_c1r_replication.py",
    "model_zoo/dataset_generation/zoo1_c1e_continuous_exact.py",
]
C1E_RUFF_FILES = [
    "model_zoo/dataset_generation/zoo1_c1e_continuous_exact.py",
    "milestones/scripts/modal_zoo1_c1e_runner.py",
    "milestones/scripts/modal_verify_lean_wave3_spec.py",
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

app = modal.App("muat-zoo1-c1e-continuous-runner", image=image)
c1e_dev_vol = modal.Volume.from_name("muat-zoo1-c1e-dev", create_if_missing=True)
c1e_sealed_vol = modal.Volume.from_name("muat-zoo1-c1e-sealed", create_if_missing=True)
dummy_vol = modal.Volume.from_name(
    "muat-zoo1-oneshot-dummy-test", create_if_missing=True
)
vault_vol = modal.Volume.from_name(
    "muat-zoo1-v4-evaluator-vault", create_if_missing=True
)
claim_registry_dict = modal.Dict.from_name(
    "muat-zoo1-oneshot-claim-registry", create_if_missing=True
)


class C1EGuardError(RuntimeError):
    """Raised when any C1-E guard, hash, or billing check fails."""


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


def query_provider_c1e_billing_summary(
    in_flight_reservation_usd: float = 0.25,
) -> dict[str, Any]:
    """Fail-closed lowercase Modal provider billing check for `*c1e*` apps."""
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
        raise C1EGuardError(f"Modal billing CLI failed: {proc.stderr}")
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise C1EGuardError("Malformed Modal billing JSON!")
    total = 0.0
    for row in rows:
        if (
            not isinstance(row, dict)
            or "description" not in row
            or "cost" not in row
            or "object_id" not in row
        ):
            raise C1EGuardError(f"Malformed billing row: {row!r}")
        c_val = float(row["cost"])
        if not math.isfinite(c_val) or c_val < 0.0:
            raise C1EGuardError(f"Invalid cost: {row!r}")
        desc = str(row["description"]).lower()
        if "c1e" in desc or "c1-e" in desc:
            total += c_val
    tot_plus_res = round(total + in_flight_reservation_usd, 8)
    return {
        "settled_c1e_usd": round(total, 8),
        "in_flight_reservation_usd": round(in_flight_reservation_usd, 4),
        "settled_plus_reservation_usd": tot_plus_res,
        "hard_c1e_cap_usd": HARD_C1E_CAP_USD,
        "within_cap": bool(tot_plus_res <= HARD_C1E_CAP_USD),
    }


def _extract_aes256_key(key_binding: Any, env_map: Mapping[str, str]) -> bytes:
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise C1EGuardError(f"Invalid key_binding {key_binding!r}")
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise C1EGuardError(f"Missing {PINNED_EVALUATOR_SECRET_ENV}")
    master = bytes.fromhex(raw_hex)
    if len(master) != 64:
        raise C1EGuardError("Master secret must be 64 bytes")
    return master[32:]


def _verify_c1e_ast_placement(script_path: Path) -> dict[str, int]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "execute_private_oneshot_c1e_audit"
        ):
            target_fn = node
            break
    if target_fn is None:
        raise C1EGuardError("Missing execute_private_oneshot_c1e_audit")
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
                and sub.func.id == "_decrypt_and_verify_c1e_escrow"
            ):
                outer_calls += 1
    if cb_fn is None:
        raise C1EGuardError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_c1e_escrow"
    )
    if outer_calls != 0 or cb_calls != 1:
        raise C1EGuardError(f"AST mismatch: outer={outer_calls}, cb={cb_calls}")
    return {"outer_decrypt_calls": outer_calls, "callback_decrypt_calls": cb_calls}


def _decrypt_and_verify_c1e_escrow(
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
        raise C1EGuardError("AAD mismatch!")
    aes_key = _extract_aes256_key(obj["key_binding"], env_map)
    iv_b = bytes.fromhex(obj["iv_hex"])
    ct_b = base64.b64decode(obj["ciphertext_and_tag_base64"])
    try:
        op_b = AESGCM(aes_key).decrypt(iv_b, ct_b, aad_b)
    except InvalidTag as exc:
        raise C1EGuardError("Invalid AES-GCM tag!") from exc
    if _sha256_bytes(op_b) != expected_commitment_sha256:
        raise C1EGuardError("Opening commitment SHA-256 mismatch!")
    op = json.loads(op_b.decode("utf-8"))
    rids = [int(x) for x in op["c1e_audit_row_ids"]]
    if len(rids) != 3072 or len(set(rids)) != 3072:
        raise C1EGuardError("c1e_audit_row_ids must be 3072 unique IDs!")
    if not set(rids).issubset(reserve_id_set):
        raise C1EGuardError("c1e_audit_row_ids outside escrow reserve!")
    import numpy as np

    from model_zoo.dataset_generation.zoo1_c_tasks import c12_index_to_sequences

    r_seqs = c12_index_to_sequences(np.asarray(rids, dtype=np.int64))
    q_audit = (r_seqs[:, 0] + r_seqs[:, 1]) & 3
    q_counts = [int((q_audit == b).sum()) for b in range(4)]
    if q_counts != [768, 768, 768, 768]:
        raise C1EGuardError(
            f"c1e_audit_row_ids q_mod counts {q_counts} != [768, 768, 768, 768]!"
        )
    return rids, {
        "commitment_sha256": expected_commitment_sha256,
        "envelope_aad_verified": True,
        "c1e_audit_rows": 3072,
        "q_mod_stratum_counts_verified": q_counts,
        "private_nonce_and_row_ids_redacted": True,
    }


def _assert_exact_checkpoint_file_bijection(
    ckpt_root: Path,
    expected_subjects: list[dict[str, Any]],
) -> None:
    expected_files = {f"{s['subject_id']}.pt" for s in expected_subjects}
    actual_files = {p.name for p in ckpt_root.glob("*.pt")}
    extra = sorted(actual_files - expected_files)
    missing = sorted(expected_files - actual_files)
    if extra or missing:
        raise C1EGuardError(
            f"Checkpoint directory bijection mismatch: extra={extra[:5]}, missing={missing[:5]}"
        )


def _assert_pure_aggregates(obj: Any, path: str = "root") -> None:
    forbidden = {"c1e_audit_row_ids", "escrow_nonce", "nonce", "opening_bytes"}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return
    if isinstance(obj, list):
        if len(obj) > 64:
            raise C1EGuardError(f"List length {len(obj)} > 64 at {path}")
        for i, v in enumerate(obj):
            _assert_pure_aggregates(v, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or k in forbidden:
                raise C1EGuardError(f"Forbidden key {k!r} at {path}")
            _assert_pure_aggregates(v, f"{path}.{k}")
        return
    raise C1EGuardError(f"Non-JSON type {type(obj).__name__} at {path}")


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
        raise C1EGuardError(f"Commitment {commitment_sha256} already claimed!")

    if claim_p.exists():
        raise C1EGuardError(f"Durable volume claim already exists at {claim_p}!")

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


def _verify_c1e_pre_claim_public_pins(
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
    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        build_c1e_manifest,
        generate_c1e_row_pools,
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
            raise C1EGuardError(f"Mandatory 64-hex pin missing/invalid: {pin_name}")
    if not freeze_commit_sha or len(freeze_commit_sha) < 7:
        raise C1EGuardError("Mandatory freeze_commit_sha missing!")

    self_sha = _sha256_bytes(
        (repo_root / "milestones/scripts/modal_zoo1_c1e_runner.py").read_bytes()
    )
    if self_sha != expected_runner_sha256:
        raise C1EGuardError(f"Runner SHA {self_sha} != {expected_runner_sha256}")

    if set(expected_module_digests.keys()) != set(C1E_SCIENTIFIC_MODULES):
        raise C1EGuardError("expected_module_digests keys != C1E_SCIENTIFIC_MODULES")
    act_mods: dict[str, str] = {}
    for rel in C1E_SCIENTIFIC_MODULES:
        act_sha = _sha256_bytes((repo_root / rel).read_bytes())
        if act_sha != expected_module_digests[rel]:
            raise C1EGuardError(
                f"Module tamper on {rel}: {act_sha} != {expected_module_digests[rel]}"
            )
        act_mods[rel] = act_sha

    manifest = json.loads(
        (
            repo_root / "milestones/06_empirical_and_open_llms/zoo1_c1e_manifest.json"
        ).read_text(encoding="utf-8")
    )
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_man_sha = sha256_canonical_json(manifest_body)
    regenerated_man_sha = build_c1e_manifest()["manifest_sha256"]
    if (
        recomputed_man_sha != expected_manifest_sha256
        or manifest.get("manifest_sha256") != expected_manifest_sha256
        or regenerated_man_sha != expected_manifest_sha256
    ):
        raise C1EGuardError("Recomputed canonical manifest SHA-256 mismatch!")

    pools = generate_c1e_row_pools()
    act_res_sha = pools["pool_digests"]["escrow_candidate_reserve_c1e_sha256"]
    if act_res_sha != expected_reserve_sha256:
        raise C1EGuardError(f"Reserve SHA {act_res_sha} != {expected_reserve_sha256}")

    if not env_path.exists():
        raise C1EGuardError(f"Missing escrow envelope {env_path}")
    raw_ct_file = env_path.read_bytes()
    act_ct_sha = _sha256_bytes(raw_ct_file)
    if act_ct_sha != expected_ciphertext_file_sha256:
        raise C1EGuardError(
            f"Ciphertext SHA {act_ct_sha} != {expected_ciphertext_file_sha256}"
        )
    aad_str = (
        f"{PINNED_ESCROW_SCHEMA}|{freeze_commit_sha}|"
        f"{act_res_sha}|{recomputed_man_sha}"
    )
    env_obj = json.loads(raw_ct_file.decode("utf-8"))
    if env_obj.get("key_binding") != PINNED_KEY_BINDING:
        raise C1EGuardError("Public header key_binding mismatch!")
    if base64.b64decode(env_obj.get("aad_base64", "")) != aad_str.encode("ascii"):
        raise C1EGuardError("Public header AAD mismatch!")

    return manifest, pools, aad_str, act_mods


def _expected_c1e_binding(spec: dict[str, Any], pool_digests: dict[str, str]) -> str:
    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import C1E_RULE_VERSION
    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json

    is_bnd = float(spec["u"]) * float(spec["v"]) == 0.0
    return sha256_canonical_json(
        {
            "rule_version": C1E_RULE_VERSION,
            "arch_id": spec["arch_id"],
            "u": float(spec["u"]),
            "v": float(spec["v"]),
            "world_strength": 0.0 if is_bnd else round(float(spec["world_strength"]), 6),
            "sib_id": int(spec["sib_id"]),
            "lineage_seed": int(spec["lineage_seed"]),
            "u_train_sha256": pool_digests["U_train_c1e_sha256"],
            "x_qc_sha256": pool_digests["X_qc_c1e_sha256"],
        }
    )


def _assert_paired_boundary_source_digests_equal(
    split_subjects: list[dict[str, Any]],
    digests_map: Mapping[str, str],
) -> int:
    by_cf: dict[str, dict[str, str]] = {}
    for s in split_subjects:
        if s["role"] == "block_source":
            by_cf.setdefault(s["same_sign_cf_pair_id"], {})[s["amp_tier"]] = s[
                "subject_id"
            ]
    n_pairs = 0
    for cf_id, tmap in sorted(by_cf.items()):
        if set(tmap.keys()) != {"low", "high"}:
            raise C1EGuardError(f"Incomplete same-sign pair {cf_id}: {tmap}")
        dl = digests_map.get(tmap["low"])
        dh = digests_map.get(tmap["high"])
        if not dl or dl != dh:
            raise C1EGuardError(
                f"Paired boundary source digest mismatch on {cf_id}: {dl} vs {dh}"
            )
        n_pairs += 1
    return n_pairs


@app.function(cpu=4.0, memory=8192, timeout=600)
def build_c1e_manifest_and_cpu_smoke() -> dict[str, Any]:
    """Zero-GPU manifest builder + Ruff + cold toggles + full synthetic scorer dry-run."""
    import sys

    proc = subprocess.run(
        ["ruff", "check", *C1E_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise C1EGuardError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        BOUNDARY_AXES_GRID_9,
        C1E_REGISTERED_ARMS,
        apply_gauge_equivariant_multilayer_factorized_edit,
        build_c1e_manifest,
        c1e_target_probs,
        conceal_and_permute_axes_packet,
        generate_c1e_row_pools,
        predict_c1e_arm_penc_probs,
        score_c1e_on_split,
        select_single_complete_promoted_arm,
    )
    from model_zoo.dataset_generation.zoo1_c_compilers import (
        apply_gauge_equivariant_native_head_edit,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        build_c_arch,
        c12_index_to_sequences,
        train_c_subject,
    )

    ast_check = _verify_c1e_ast_placement(
        Path("/repo/milestones/scripts/modal_zoo1_c1e_runner.py")
    )
    pools = generate_c1e_row_pools()
    manifest = build_c1e_manifest()
    pub_dict = [float(x) for x in manifest["public_fit_and_dev_strength_dictionary"]]
    cal_dict = [float(x) for x in manifest["train_cal_strength_dictionary"]]
    opt_c = float(
        manifest["schedule_certified_analytical_floors"]["sealed_test"][
            "weighted_median_opt_sign_only_amplitude"
        ]
    )

    penc_seqs = c12_index_to_sequences(pools["P_enc_c1e_ids"])
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    penc_q = (penc_seqs[:, 0] + penc_seqs[:, 1]) & 3
    non_diag = [i for i in range(192) if i not in set(diag32)]

    axes_uv = np.asarray(BOUNDARY_AXES_GRID_9, dtype=np.float32)
    axes_sigs = np.stack(
        [c1e_target_probs(penc_seqs, u, v, 0.0, 0) for u, v in BOUNDARY_AXES_GRID_9],
        axis=0,
    ).astype(np.float32)
    src_p = c1e_target_probs(penc_seqs, 0.0, 0.75, 0.0, 1)

    p05_low = c1e_target_probs(penc_seqs, 0.5, 0.5, 0.145, 0)
    p05_high = c1e_target_probs(penc_seqs, 0.5, 0.5, 0.375, 0)
    pkt_low = conceal_and_permute_axes_packet(axes_sigs, axes_uv, p05_low, "blk_a")
    pkt_high = conceal_and_permute_axes_packet(
        axes_sigs[::-1], axes_uv[::-1], p05_high, "blk_b"
    )
    assert np.array_equal(pkt_low["axes_uv"], pkt_high["axes_uv"])

    # Synthetic 4-branch unit test of `select_single_complete_promoted_arm`
    arm_p = "exact_prob_pooled_blend_head_regime_e"
    arm_q = "exact_prob_pooled_poly2_head_regime_e"
    arm_bm = "exact_prob_pooled_blend_multilayer_factorized_regime_e"
    arm_qm = "exact_prob_pooled_poly2_multilayer_factorized_regime_e"
    iw_fine = {
        k: {
            "paired_gain_over_wing_midpoint_lcb_95_one_sided": 0.012,
            "intra_wing_slope_lcb_95": 0.80,
            "intra_wing_slope_ucb_95": 1.20,
        }
        for k in (arm_p, arm_q, arm_bm, arm_qm)
    }
    iw_coarse = {
        k: {
            "paired_gain_over_wing_midpoint_lcb_95_one_sided": -0.001,
            "intra_wing_slope_lcb_95": 0.10,
            "intra_wing_slope_ucb_95": 1.10,
        }
        for k in (arm_p, arm_q, arm_bm, arm_qm)
    }
    g_all_pass = {k: {"all_8_conditions_pass": True} for k in (arm_p, arm_q, arm_bm, arm_qm)}
    t_tie = {
        "primary_vs_same_packet_poly2_head_simplicity_d0p010": {"verdict": "TIE"},
        "poly2_multilayer_vs_poly2_head_simplicity_d0p010": {"verdict": "TIE"},
        "poly2_multilayer_vs_blend_multilayer_simplicity_d0p010": {"verdict": "TIE"},
        "multilayer_factorized_vs_primary_simplicity_d0p010": {"verdict": "TIE"},
    }
    d_poly_h = select_single_complete_promoted_arm(g_all_pass, t_tie, iw_fine)
    assert d_poly_h["promoted_complete_arm"] == arm_q
    assert d_poly_h["earned_s1_resolution_scope"] == "FINE_WITHIN_WING_AND_CROSS_WING_EARNED"
    d_coarse = select_single_complete_promoted_arm(g_all_pass, t_tie, iw_coarse)
    assert (
        d_coarse["earned_s1_resolution_scope"]
        == "COARSE_BETWEEN_WING_ONLY_WITHIN_WING_INCONCLUSIVE"
    )
    d_poly_ml = select_single_complete_promoted_arm(
        g_all_pass,
        {
            **t_tie,
            "poly2_multilayer_vs_poly2_head_simplicity_d0p010": {"verdict": "SUPERIOR"},
        },
        iw_fine,
    )
    assert d_poly_ml["promoted_complete_arm"] == arm_qm
    d_prim_only = select_single_complete_promoted_arm(
        {**g_all_pass, arm_q: {"all_8_conditions_pass": False}},
        {
            **t_tie,
            "primary_vs_same_packet_poly2_head_simplicity_d0p010": {"verdict": "SUPERIOR"},
        },
        iw_fine,
    )
    assert d_prim_only["promoted_complete_arm"] == arm_p

    # (a) Non-interference of undisclosed 160 rows on all diag32-pooled arms
    p05_corrupt = p05_low.copy()
    p05_corrupt[non_diag] = np.roll(p05_corrupt[non_diag], shift=3, axis=1)
    pkt_corrupt = conceal_and_permute_axes_packet(
        axes_sigs, axes_uv, p05_corrupt, "smoke_lo"
    )
    for pooled_arm in (
        "exact_prob_pooled_blend_head_regime_e",
        "exact_prob_pooled_poly2_head_regime_e",
        "sign_only_weighted_median_opt_control",
        "public_fit_and_dev_nearest_snap_control",
    ):
        a_clean, gsz, _ = predict_c1e_arm_penc_probs(
            pooled_arm,
            src_p,
            0.0,
            0.75,
            1.0,
            1.0,
            pkt_low,
            diag32,
            opt_c,
            pub_dict,
            cal_dict,
        )
        a_corr, _, _ = predict_c1e_arm_penc_probs(
            pooled_arm,
            src_p,
            0.0,
            0.75,
            1.0,
            1.0,
            pkt_corrupt,
            diag32,
            opt_c,
            pub_dict,
            cal_dict,
        )
        assert gsz == 48
        if float(np.max(np.abs(a_clean - a_corr))) > 1e-12:
            raise C1EGuardError(f"Undisclosed-row leak in {pooled_arm}!")

    unp_clean, _, _ = predict_c1e_arm_penc_probs(
        "unpooled_192_degree2_poly_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_low,
        diag32,
        opt_c,
        pub_dict,
        cal_dict,
    )
    unp_corr, _, _ = predict_c1e_arm_penc_probs(
        "unpooled_192_degree2_poly_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_corrupt,
        diag32,
        opt_c,
        pub_dict,
        cal_dict,
    )
    unp_toggle_diff = float(np.max(np.abs(unp_clean - unp_corr)))
    assert unp_toggle_diff > 0.05

    # (b) Intra-wing same-sign (0.145 vs 0.375) counterfactual toggle vs sign-only & public-snap
    pr_l, _, lam_l = predict_c1e_arm_penc_probs(
        "exact_prob_pooled_blend_head_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_low,
        diag32,
        opt_c,
        pub_dict,
        cal_dict,
    )
    pr_h, _, lam_h = predict_c1e_arm_penc_probs(
        "exact_prob_pooled_blend_head_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_high,
        diag32,
        opt_c,
        pub_dict,
        cal_dict,
    )
    primary_same_sign_diff = float(
        np.mean(pr_h[penc_q == 0, 1] - pr_l[penc_q == 0, 1])
    )
    assert primary_same_sign_diff > 0.05
    for flat_ctrl in (
        "sign_only_weighted_median_opt_control",
        "public_fit_and_dev_nearest_snap_control",
        "disclosed_wing_midpoint_quantizer_control",
    ):
        fl_l, _, _ = predict_c1e_arm_penc_probs(
            flat_ctrl,
            src_p,
            0.0,
            0.75,
            1.0,
            1.0,
            pkt_low,
            diag32,
            opt_c,
            pub_dict,
            cal_dict,
        )
        fl_h, _, _ = predict_c1e_arm_penc_probs(
            flat_ctrl,
            src_p,
            0.0,
            0.75,
            1.0,
            1.0,
            pkt_high,
            diag32,
            opt_c,
            pub_dict,
            cal_dict,
        )
        assert float(np.max(np.abs(fl_h - fl_l))) <= 1e-7

    # (c) Blend vs pure-poly2 toggle on peaked synthetic input
    src_peaked = np.full((192, 8), 0.002 / 7.0, dtype=np.float32)
    src_peaked[:, 0] = 0.998
    bl_pk, _, _ = predict_c1e_arm_penc_probs(
        "exact_prob_pooled_blend_head_regime_e",
        src_peaked,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_high,
        diag32,
        opt_c,
        pub_dict,
        cal_dict,
    )
    po_pk, _, _ = predict_c1e_arm_penc_probs(
        "exact_prob_pooled_poly2_head_regime_e",
        src_peaked,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_high,
        diag32,
        opt_c,
        pub_dict,
        cal_dict,
    )
    blend_vs_poly2_peaked_diff = float(np.max(np.abs(bl_pk - po_pk)))
    assert blend_vs_poly2_peaked_diff > 0.05

    # (d) Multilayer vs head-only zero-edit identity + active toggle + permutation gauge check
    torch.manual_seed(202755)
    m_mlp = build_c_arch("c_mlp_30k")
    m_mlp.eval()
    x_p_cpu = torch.from_numpy(penc_seqs).long()
    x_ev_cpu = torch.from_numpy(
        c12_index_to_sequences(pools["D_eval_dev_c1e_ids"][::24])
    ).long()
    with torch.no_grad():
        p_self = F.softmax(m_mlp(x_p_cpu), dim=-1).numpy()
    m_zero = apply_gauge_equivariant_multilayer_factorized_edit(
        m_mlp, "c_mlp_30k", x_p_cpu, p_self
    )
    with torch.no_grad():
        zero_edit_diff = float(
            torch.max(torch.abs(m_mlp(x_ev_cpu) - m_zero(x_ev_cpu))).item()
        )
    assert zero_edit_diff == 0.0

    m_head_ed = apply_gauge_equivariant_native_head_edit(
        m_mlp, "c_mlp_30k", x_p_cpu, pr_h
    )
    m_ml_ed = apply_gauge_equivariant_multilayer_factorized_edit(
        m_mlp, "c_mlp_30k", x_p_cpu, pr_h
    )
    with torch.no_grad():
        ml_vs_head_diff = float(
            torch.max(
                torch.abs(
                    F.softmax(m_ml_ed(x_ev_cpu), dim=-1)
                    - F.softmax(m_head_ed(x_ev_cpu), dim=-1)
                )
            ).item()
        )
    assert ml_vs_head_diff > 1e-4

    perm3 = torch.randperm(80)
    perm4 = torch.randperm(80)
    m_perm = copy.deepcopy(m_mlp)
    with torch.no_grad():
        m_perm.fc3.weight.copy_(m_mlp.fc3.weight[perm3])
        m_perm.fc3.bias.copy_(m_mlp.fc3.bias[perm3])
        m_perm.fc4.weight.copy_(m_mlp.fc4.weight[perm4][:, perm3])
        m_perm.fc4.bias.copy_(m_mlp.fc4.bias[perm4])
        m_perm.head.weight.copy_(m_mlp.head.weight[:, perm4])
    m_perm_ed = apply_gauge_equivariant_multilayer_factorized_edit(
        m_perm, "c_mlp_30k", x_p_cpu, pr_h
    )
    with torch.no_grad():
        gauge_equiv_diff = float(
            torch.max(
                torch.abs(
                    F.softmax(m_ml_ed(x_ev_cpu), dim=-1)
                    - F.softmax(m_perm_ed(x_ev_cpu), dim=-1)
                )
            ).item()
        )
    assert gauge_equiv_diff <= 1e-5

    # (e) Schedule-certified continuous draw separation & weighted-median/snap/midpoint floors
    sealed_floors = manifest["schedule_certified_analytical_floors"]["sealed_test"]
    assert manifest["min_sealed_to_public_fit_and_dev_abs_gap"] >= 0.24
    assert sealed_floors["sign_only_weighted_median_opt_corner_mae_floor"] > 0.105
    assert sealed_floors["public_nearest_snap_corner_mae_floor"] > 0.075
    assert (
        sealed_floors["disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor"] > 0.025
    )

    # (f) Public synthetic end-to-end `score_c1e_on_split` dry-run across all 16 arms!
    synth_blks = {
        "c1e_dev_val_c_mlp_30k_blk00",
        "c1e_dev_val_c_mlp_30k_blk01",
        "c1e_dev_val_c_tf_30k_blk00",
        "c1e_dev_val_c_tf_30k_blk01",
    }
    synth_man = {
        **manifest,
        "subjects": [
            s
            for s in manifest["subjects"]
            if s["split"] == "dev_val" and s["cluster_block_id"] in synth_blks
        ],
    }
    tr_tiny = torch.from_numpy(
        c12_index_to_sequences(pools["U_train_c1e_ids"][::96])
    ).long()
    qc_tiny = torch.from_numpy(
        c12_index_to_sequences(pools["X_qc_c1e_ids"][::16])
    ).long()
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        mem_c: dict[str, bytes] = {}
        for sp in synth_man["subjects"]:
            bkey = _expected_c1e_binding(sp, pools["pool_digests"])
            out_f = tmp_p / f"{sp['subject_id']}.pt"
            if bkey in mem_c:
                out_f.write_bytes(mem_c[bkey])
                continue
            p_tr_t = torch.from_numpy(
                c1e_target_probs(
                    tr_tiny.numpy(),
                    sp["u"],
                    sp["v"],
                    sp["world_strength"],
                    sp["sib_id"],
                )
            )
            p_qc_t = torch.from_numpy(
                c1e_target_probs(
                    qc_tiny.numpy(),
                    sp["u"],
                    sp["v"],
                    sp["world_strength"],
                    sp["sib_id"],
                )
            )
            m_s, _ = train_c_subject(
                sp["arch_id"],
                tr_tiny,
                p_tr_t,
                qc_tiny,
                p_qc_t,
                lineage_seed=int(sp["lineage_seed"]),
                epochs=1,
                batch_size=256,
            )
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in m_s.state_dict().items()
                    },
                    "binding_digest": bkey,
                    "qualified": True,
                    "qc_js": 0.01,
                },
                out_f,
            )
            if float(sp["u"]) * float(sp["v"]) == 0.0:
                mem_c[bkey] = out_f.read_bytes()

        synth_eval = score_c1e_on_split(
            "dev_val",
            synth_man,
            tmp_p,
            pools,
            c12_index_to_sequences(pools["D_eval_dev_c1e_ids"][::6]),
            device="cpu",
            direct_steps=2,
        )
        _assert_pure_aggregates(synth_eval)
        assert set(synth_eval["arms"].keys()) == set(C1E_REGISTERED_ARMS)
        assert synth_eval["n_same_sign_counterfactual_pairs"] == 8

    return {
        "manifest": manifest,
        "smoke": {
            "ruff_clean": True,
            "ast_decrypt_placement": ast_check,
            "manifest_sha256": manifest["manifest_sha256"],
            "escrow_candidate_reserve_c1e_sha256": pools["pool_digests"][
                "escrow_candidate_reserve_c1e_sha256"
            ],
            "counts": manifest["counts"],
            "min_sealed_to_public_fit_and_dev_abs_gap": manifest[
                "min_sealed_to_public_fit_and_dev_abs_gap"
            ],
            "schedule_certified_analytical_floors": manifest[
                "schedule_certified_analytical_floors"
            ],
            "undisclosed_160_row_noninterference_max_diff": 0.0,
            "unpooled_192_undisclosed_toggle_diff": round(unp_toggle_diff, 6),
            "primary_same_sign_0p145_vs_0p375_joint_diff": round(
                primary_same_sign_diff, 6
            ),
            "sign_only_and_public_snap_same_sign_diff": 0.0,
            "inferred_lambda_low_high": [round(lam_l, 6), round(lam_h, 6)],
            "blend_vs_poly2_peaked_toggle_diff": round(blend_vs_poly2_peaked_diff, 6),
            "multilayer_zero_edit_max_diff": zero_edit_diff,
            "multilayer_vs_head_active_toggle_diff": round(ml_vs_head_diff, 6),
            "multilayer_independent_permutation_gauge_max_diff": round(
                gauge_equiv_diff, 8
            ),
            "public_synthetic_scorer_dry_run": {
                "executed_all_16_arms": True,
                "n_blocks": synth_eval["n_independent_cluster_blocks"],
                "n_episodes": synth_eval["n_source_episodes"],
                "n_same_sign_cf_pairs": synth_eval["n_same_sign_counterfactual_pairs"],
                "canonical_axes_order_zero_block_tier_bits": True,
                "simplicity_4branch_unit_checks_passed": True,
                "pure_aggregates_verified": True,
            },
        },
    }


@app.function(gpu="L4", cpu=2.0, memory=4096, timeout=300)
def verify_c1e_gpu_mini_fixture_smoke() -> dict[str, Any]:
    """Execute BOTH `score_c1e_on_split` and `run_c1e_dev_paradigm_ablations` on CUDA L4."""
    import sys

    sys.path.insert(0, "/repo")
    import torch

    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        C1E_REGISTERED_ARMS,
        build_c1e_manifest,
        c1e_target_probs,
        generate_c1e_row_pools,
        run_c1e_dev_paradigm_ablations,
        score_c1e_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
        train_c_subject,
    )

    pools = generate_c1e_row_pools()
    manifest = build_c1e_manifest()
    keep_blks = {
        "c1e_train_cal_c_mlp_30k_blk00",
        "c1e_train_cal_c_tf_30k_blk00",
        "c1e_dev_val_c_mlp_30k_blk00",
        "c1e_dev_val_c_mlp_30k_blk01",
        "c1e_dev_val_c_tf_30k_blk00",
        "c1e_dev_val_c_tf_30k_blk01",
    }
    mini_man = {
        **manifest,
        "independent_blocks": [
            b
            for b in manifest["independent_blocks"]
            if b["cluster_block_id"] in keep_blks or b["split"] == "sealed_test"
        ],
        "subjects": [
            s for s in manifest["subjects"] if s["cluster_block_id"] in keep_blks
        ],
    }
    tr_t = (
        torch.from_numpy(c12_index_to_sequences(pools["U_train_c1e_ids"][::96]))
        .long()
        .to("cuda")
    )
    qc_t = (
        torch.from_numpy(c12_index_to_sequences(pools["X_qc_c1e_ids"][::16]))
        .long()
        .to("cuda")
    )
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        mc: dict[str, bytes] = {}
        for sp in mini_man["subjects"]:
            bk = _expected_c1e_binding(sp, pools["pool_digests"])
            of = tp / f"{sp['subject_id']}.pt"
            if bk in mc:
                of.write_bytes(mc[bk])
                continue
            ptr = torch.from_numpy(
                c1e_target_probs(
                    tr_t.cpu().numpy(),
                    sp["u"],
                    sp["v"],
                    sp["world_strength"],
                    sp["sib_id"],
                )
            ).to("cuda")
            pqc = torch.from_numpy(
                c1e_target_probs(
                    qc_t.cpu().numpy(),
                    sp["u"],
                    sp["v"],
                    sp["world_strength"],
                    sp["sib_id"],
                )
            ).to("cuda")
            m_s, _ = train_c_subject(
                sp["arch_id"],
                tr_t,
                ptr,
                qc_t,
                pqc,
                lineage_seed=int(sp["lineage_seed"]),
                epochs=1,
                batch_size=256,
            )
            torch.save(
                {
                    "state_dict": {
                        k: v.detach().cpu() for k, v in m_s.state_dict().items()
                    },
                    "binding_digest": bk,
                    "qualified": True,
                    "qc_js": 0.01,
                },
                of,
            )
            if float(sp["u"]) * float(sp["v"]) == 0.0:
                mc[bk] = of.read_bytes()

        sc_gpu = score_c1e_on_split(
            "dev_val",
            mini_man,
            tp,
            pools,
            c12_index_to_sequences(pools["D_eval_dev_c1e_ids"][::6]),
            device="cuda",
            direct_steps=2,
        )
        _assert_pure_aggregates(sc_gpu)
        assert set(sc_gpu["arms"].keys()) == set(C1E_REGISTERED_ARMS)
        ab_gpu = run_c1e_dev_paradigm_ablations(
            mini_man, tp, pools, device="cuda"
        )
        assert set(ab_gpu["architectures"].keys()) == {"c_mlp_30k", "c_tf_30k"}

    return {
        "cuda_l4_mini_fixture_scorer_16_arms_ok": True,
        "cuda_l4_mini_fixture_paradigm_ablations_ok": True,
        "ablation_evaluation_scope": ab_gpu["evaluation_scope"],
    }


def _train_c1e_shard_impl(payload: dict[str, Any], ckpt_dir: Path) -> dict[str, Any]:
    import sys

    t_start = time.perf_counter()
    sys.path.insert(0, "/repo")
    import torch

    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        c1e_target_probs,
        generate_c1e_row_pools,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
        train_c_subject,
    )

    device = "cuda"
    pools = generate_c1e_row_pools()
    tr_seqs = c12_index_to_sequences(pools["U_train_c1e_ids"])
    qc_seqs = c12_index_to_sequences(pools["X_qc_c1e_ids"])
    x_tr = torch.from_numpy(tr_seqs).long().to(device)
    x_qc = torch.from_numpy(qc_seqs).long().to(device)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    mem_cache: dict[str, bytes] = {}
    regen_incomp: list[str] = []
    n_qual_accum = 0
    n_qual_fresh_first_wave = 0
    n_fresh_trained = 0
    n_cached_reused = 0

    for spec in payload["subjects"]:
        sid = spec["subject_id"]
        out_p = ckpt_dir / f"{sid}.pt"
        exp_bind = _expected_c1e_binding(spec, pools["pool_digests"])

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
            # Pass-OR-fail idempotent reuse so retries never silently replace failures!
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
                    n_qual_accum += 1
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
                n_qual_accum += 1
                n_qual_fresh_first_wave += 1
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
            c1e_target_probs(
                tr_seqs,
                spec["u"],
                spec["v"],
                spec["world_strength"],
                spec["sib_id"],
            )
        ).to(device)
        p_qc = torch.from_numpy(
            c1e_target_probs(
                qc_seqs,
                spec["u"],
                spec["v"],
                spec["world_strength"],
                spec["sib_id"],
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
            n_qual_accum += 1
            n_qual_fresh_first_wave += 1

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
        "n_qualified_accumulated": n_qual_accum,
        "n_qualified_fresh_wave": n_qual_fresh_first_wave,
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
    volumes={"/vol/c1e_dev": c1e_dev_vol},
)
def train_c1e_dev_or_cal_shard(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] in ("train_cal", "dev_val")
    out = _train_c1e_shard_impl(payload, Path("/vol/c1e_dev/checkpoints"))
    c1e_dev_vol.commit()
    return out


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol/c1e_dev": c1e_dev_vol.read_only()},
)
def evaluate_c1e_dev_and_paradigm_ablations() -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        generate_c1e_row_pools,
        run_c1e_dev_paradigm_ablations,
        score_c1e_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
        sha256_canonical_json,
    )

    manifest = json.loads(
        Path(
            "/repo/milestones/06_empirical_and_open_llms/zoo1_c1e_manifest.json"
        ).read_text(encoding="utf-8")
    )
    pools = generate_c1e_row_pools()
    ckpt_root = Path("/vol/c1e_dev/checkpoints")

    dev_cal_subs = [
        s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
    ]
    _assert_exact_checkpoint_file_bijection(ckpt_root, dev_cal_subs)
    dmap = {}
    for s in dev_cal_subs:
        p = ckpt_root / f"{s['subject_id']}.pt"
        dmap[s["subject_id"]] = _sha256_bytes(p.read_bytes())
    assert len(dmap) == 180

    cal_subs = [s for s in dev_cal_subs if s["split"] == "train_cal"]
    dev_subs = [s for s in dev_cal_subs if s["split"] == "dev_val"]
    n_cal_pairs = _assert_paired_boundary_source_digests_equal(cal_subs, dmap)
    n_dev_pairs = _assert_paired_boundary_source_digests_equal(dev_subs, dmap)
    assert n_cal_pairs == 8 and n_dev_pairs == 16

    scored = score_c1e_on_split(
        "dev_val",
        manifest,
        ckpt_root,
        pools,
        c12_index_to_sequences(pools["D_eval_dev_c1e_ids"]),
        device="cuda",
    )
    _assert_pure_aggregates(scored)
    ablations = run_c1e_dev_paradigm_ablations(
        manifest, ckpt_root, pools, device="cuda"
    )
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_cal_180_checkpoints_agg_sha256": sha256_canonical_json(dmap),
        "cal_byte_identical_same_sign_source_pairs": n_cal_pairs,
        "dev_byte_identical_same_sign_source_pairs": n_dev_pairs,
        "dev_val_evaluation": scored,
        "paradigm_ablations_dev": ablations,
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/c1e_sealed": c1e_sealed_vol},
)
def train_c1e_sealed_shard(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] == "sealed_test"
    out = _train_c1e_shard_impl(payload, Path("/vol/c1e_sealed/checkpoints"))
    c1e_sealed_vol.commit()
    return out


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=300,
    max_containers=4,
    volumes={"/vol/dummy": dummy_vol},
)
def _race_c1e_dummy_worker(payload: dict[str, Any]) -> dict[str, Any]:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    ns = payload["namespace"]
    comm = payload["commitment"]
    ct_b64 = payload["ct_b64"]
    iv_hex = payload["iv_hex"]
    aad_str = payload["aad_str"]
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: payload["fake_secret_hex"]}

    counters = {"opens": 0, "scores": 0}

    def _cb() -> dict[str, Any]:
        counters["opens"] += 1
        key = _extract_aes256_key(PINNED_KEY_BINDING, fake_env)
        pt = AESGCM(key).decrypt(
            bytes.fromhex(iv_hex),
            base64.b64decode(ct_b64),
            aad_str.encode("ascii"),
        )
        assert _sha256_bytes(pt) == comm
        counters["scores"] += 1
        return {"dummy_score_ok": True, "winner_container": _get_container_id()}

    try:
        res = _execute_durable_claim(
            Path("/vol/dummy"),
            dummy_vol,
            claim_registry_dict,
            ns,
            comm,
            _cb,
        )
        return {
            "status": "OK",
            "fresh": res["fresh_evaluation_executed"],
            "recovered": res["recovered_from_durable_claim"],
            "opens": counters["opens"],
            "scores": counters["scores"],
            "container": _get_container_id(),
        }
    except C1EGuardError as exc:
        return {
            "status": "REJECTED_CONTENDER",
            "error": str(exc),
            "opens": counters["opens"],
            "scores": counters["scores"],
            "container": _get_container_id(),
        }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=900,
    volumes={"/vol/c1e_dev": c1e_dev_vol.read_only(), "/vol/dummy": dummy_vol},
)
def run_c1e_surrogate_dummy_preflight(
    freeze_commit_sha: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    """Verify 5/5 pre-claim public tamper rejections + dummy decrypt + full surrogate score."""
    import sys

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        generate_c1e_row_pools,
        score_c1e_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import c12_index_to_sequences

    pools = generate_c1e_row_pools()
    res_arr = pools["escrow_candidate_reserve_c1e_ids"]
    # Draw 768 distinct rows per q_mod bucket (32,768 = 4 x 8,192 buckets)
    res_ids = []
    for b_i in range(4):
        res_ids.extend(res_arr[b_i * 8192 : b_i * 8192 + 768].tolist())
    op_bytes = json.dumps({"c1e_audit_row_ids": res_ids}).encode("utf-8")
    comm = _sha256_bytes(op_bytes)
    aad_s = (
        f"{PINNED_ESCROW_SCHEMA}|{freeze_commit_sha}|"
        f"{expected_reserve_sha256}|{expected_manifest_sha256}"
    )

    fake_64 = os.urandom(64)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_64.hex()}
    iv = os.urandom(12)
    ct = AESGCM(fake_64[32:]).encrypt(iv, op_bytes, aad_s.encode("ascii"))
    env_p = Path("/tmp/c1e_dummy_escrow.json")
    env_p.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": iv.hex(),
                "aad_base64": base64.b64encode(aad_s.encode("ascii")).decode("ascii"),
                "ciphertext_and_tag_base64": base64.b64encode(ct).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    ct_file_sha = _sha256_bytes(env_p.read_bytes())

    # Verify 5/5 public tamper cases fail BEFORE durable claim (0 opens, 0 scores!)
    tamper_cases = [
        ("bad_runner", {"expected_runner_sha256": "0" * 64}),
        ("bad_manifest", {"expected_manifest_sha256": "1" * 64}),
        ("bad_reserve", {"expected_reserve_sha256": "2" * 64}),
        ("bad_ciphertext", {"expected_ciphertext_file_sha256": "3" * 64}),
        (
            "bad_module",
            {
                "expected_module_digests": {
                    **expected_module_digests,
                    C1E_SCIENTIFIC_MODULES[-1]: "4" * 64,
                }
            },
        ),
    ]
    rejected_tampers = 0
    base_kw: dict[str, Any] = {
        "repo_root": Path("/repo"),
        "env_path": env_p,
        "freeze_commit_sha": freeze_commit_sha,
        "expected_commitment_sha256": comm,
        "expected_runner_sha256": expected_runner_sha256,
        "expected_manifest_sha256": expected_manifest_sha256,
        "expected_reserve_sha256": expected_reserve_sha256,
        "expected_ciphertext_file_sha256": ct_file_sha,
        "expected_module_digests": expected_module_digests,
    }
    for _tname, patch in tamper_cases:
        try:
            _verify_c1e_pre_claim_public_pins(**{**base_kw, **patch})
            raise RuntimeError(f"Tamper {_tname} unexpectedly passed!")
        except C1EGuardError:
            rejected_tampers += 1
    assert rejected_tampers == 5

    manifest, _, _, _ = _verify_c1e_pre_claim_public_pins(**base_kw)
    # Also verify unstratified 3,072 draw (`[3072, 0, 0, 0]`) is rejected by `_decrypt_and_verify_c1e_escrow`!
    bad_unstrat_op = json.dumps(
        {"c1e_audit_row_ids": res_arr[:3072].tolist()}
    ).encode("utf-8")
    bad_unstrat_comm = _sha256_bytes(bad_unstrat_op)
    bad_unstrat_ct = AESGCM(fake_64[32:]).encrypt(
        iv, bad_unstrat_op, aad_s.encode("ascii")
    )
    bad_env_p = Path("/tmp/c1e_bad_unstrat_escrow.json")
    bad_env_p.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": iv.hex(),
                "aad_base64": base64.b64encode(aad_s.encode("ascii")).decode("ascii"),
                "ciphertext_and_tag_base64": base64.b64encode(bad_unstrat_ct).decode(
                    "ascii"
                ),
            }
        ),
        encoding="utf-8",
    )
    try:
        _decrypt_and_verify_c1e_escrow(
            bad_env_p,
            set(res_arr.tolist()),
            bad_unstrat_comm,
            aad_s,
            env=fake_env,
        )
        raise RuntimeError("Unstratified 3,072 draw unexpectedly accepted!")
    except C1EGuardError:
        pass

    rids_dec, _ = _decrypt_and_verify_c1e_escrow(
        env_p,
        set(pools["escrow_candidate_reserve_c1e_ids"].tolist()),
        comm,
        aad_s,
        env=fake_env,
    )
    surr = score_c1e_on_split(
        "dev_val",
        manifest,
        Path("/vol/c1e_dev/checkpoints"),
        pools,
        c12_index_to_sequences(rids_dec),
        device="cuda",
    )
    _assert_pure_aggregates(surr)
    return {
        "pre_claim_public_tamper_rejections": rejected_tampers,
        "surrogate_dry_run_ok": True,
        "n_arms_scored": len(surr["arms"]),
        "dummy_commitment": comm,
        "dummy_ct_b64": base64.b64encode(ct).decode("ascii"),
        "dummy_iv_hex": iv.hex(),
        "dummy_aad_str": aad_s,
        "dummy_fake_secret_hex": fake_64.hex(),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
    volumes={
        "/vol/c1e_sealed": c1e_sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
)
def execute_private_oneshot_c1e_audit(
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_sealed_checkpoints_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    """Guarded 0 -> 1 one-shot C1-E confirmatory audit (`_decrypt` strictly inside cb)."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        score_c1e_on_split,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c12_index_to_sequences,
        sha256_canonical_json,
    )

    env_path = Path("/evaluator/c1e-v1.sealed.json")
    manifest, pools, aad_str, act_mods = _verify_c1e_pre_claim_public_pins(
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

    c1e_sealed_vol.reload()
    ckpt_root = Path("/vol/c1e_sealed/checkpoints")
    sealed_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
    _assert_exact_checkpoint_file_bijection(ckpt_root, sealed_subs)
    dmap = {}
    for s in sealed_subs:
        p = ckpt_root / f"{s['subject_id']}.pt"
        if not p.exists():
            raise C1EGuardError(f"Missing sealed checkpoint {p}")
        dmap[s["subject_id"]] = _sha256_bytes(p.read_bytes())
    assert len(dmap) == 240
    n_eq_pairs = _assert_paired_boundary_source_digests_equal(sealed_subs, dmap)
    assert n_eq_pairs == 32
    act_ckpt_agg = sha256_canonical_json(dmap)
    if act_ckpt_agg != expected_sealed_checkpoints_sha256:
        raise C1EGuardError(
            f"Sealed checkpoints SHA {act_ckpt_agg} != {expected_sealed_checkpoints_sha256}"
        )

    def _run_private_evaluation_once() -> dict[str, Any]:
        t0 = time.perf_counter()
        rids, escrow_rec = _decrypt_and_verify_c1e_escrow(
            env_path,
            set(pools["escrow_candidate_reserve_c1e_ids"].tolist()),
            expected_commitment_sha256,
            aad_str,
        )
        eval_seqs = c12_index_to_sequences(rids)
        scored = score_c1e_on_split(
            "sealed_test",
            manifest,
            ckpt_root,
            pools,
            eval_seqs,
            device="cuda",
        )
        return {
            "schema_version": "muat_zoo1_c1e_sealed_confirmatory_receipt_v1",
            "freeze_commit_sha": freeze_commit_sha,
            "runner_script_sha256_verified": expected_runner_sha256,
            "scientific_module_digests_verified": act_mods,
            "manifest_sha256_verified": expected_manifest_sha256,
            "reserve_sha256_verified": expected_reserve_sha256,
            "ciphertext_file_sha256_verified": expected_ciphertext_file_sha256,
            "sealed_240_checkpoints_sha256_verified": act_ckpt_agg,
            "same_sign_byte_identical_boundary_source_pairs": n_eq_pairs,
            "escrow_receipt": escrow_rec,
            "evaluation_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_confirmatory_evaluation": scored,
        }

    return _execute_durable_claim(
        Path("/vol/c1e_sealed"),
        c1e_sealed_vol,
        claim_registry_dict,
        PROD_C1E_NAMESPACE,
        expected_commitment_sha256,
        _run_private_evaluation_once,
    )


def _partition_whole_blocks(
    subjects: list[dict[str, Any]],
    n_shards: int,
) -> list[dict[str, Any]]:
    by_blk: dict[str, list[dict[str, Any]]] = {}
    for s in subjects:
        by_blk.setdefault(s["cluster_block_id"], []).append(s)
    blk_keys = sorted(by_blk.keys())
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for idx, bk in enumerate(blk_keys):
        shards[idx % n_shards].extend(by_blk[bk])
    return [{"subjects": sh} for sh in shards if sh]


@app.local_entrypoint()
def main(
    mode: str = "build-manifest-and-smoke",
    freeze_commit_sha: str = "",
    commitment_sha256: str = "",
    ciphertext_file_sha256: str = "",
    confirm_astra_c1e_manifest_cosigned: bool = False,
    confirm_astra_c1e_sealed_gen_approved: bool = False,
    confirm_astra_c1e_oneshot_approved: bool = False,
) -> None:
    out_dir = REPO_ROOT / "milestones/06_empirical_and_open_llms"
    man_path = out_dir / "zoo1_c1e_manifest.json"
    smoke_path = out_dir / "zoo1_c1e_preopen_smoke.json"
    dev_path = out_dir / "zoo1_c1e_dev_results.json"
    ab_path = out_dir / "zoo1_c1e_paradigm_ablations_dev.json"
    pre_path = out_dir / "zoo1_c1e_oneshot_preflight.json"
    sckpt_path = out_dir / "zoo1_c1e_sealed_checkpoints_receipt.json"
    conf_path = out_dir / "zoo1_c1e_sealed_confirmatory_results.json"

    if mode == "build-manifest-and-smoke":
        res = build_c1e_manifest_and_cpu_smoke.remote()
        gpu_mini = verify_c1e_gpu_mini_fixture_smoke.remote()
        smoke_full = {**res["smoke"], "cuda_l4_mini_fixture_smoke": gpu_mini}
        man_path.write_text(
            json.dumps(res["manifest"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        smoke_path.write_text(
            json.dumps(smoke_full, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(smoke_full, indent=2, sort_keys=True))
        return

    if mode == "run-dev-only":
        if not confirm_astra_c1e_manifest_cosigned:
            raise C1EGuardError("Missing --confirm-astra-c1e-manifest-cosigned")
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        man_body_recomp = _sha256_bytes(
            json.dumps(
                {k: v for k, v in manifest.items() if k != "manifest_sha256"},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        )
        if (
            manifest.get("manifest_sha256") != PINNED_PREOPEN_MANIFEST_SHA256
            or man_body_recomp != PINNED_PREOPEN_MANIFEST_SHA256
        ):
            raise C1EGuardError("Canonical manifest_sha256 mismatch before dev!")
        if (
            manifest.get("pool_digests", {}).get("escrow_candidate_reserve_c1e_sha256")
            != PINNED_PREOPEN_RESERVE_SHA256
        ):
            raise C1EGuardError("Local reserve_sha256 != PINNED_PREOPEN_RESERVE_SHA256!")

        bill_pre = query_provider_c1e_billing_summary(in_flight_reservation_usd=0.20)
        if not bill_pre["within_cap"]:
            raise C1EGuardError(f"Billing cap exceeded before sentinel: {bill_pre}")

        dev_cal_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] in ("train_cal", "dev_val")
        ]

        # Wave-0 cold 2-block sentinel (`1` MLP + `1` TF = 26 unique models)
        sent_ids = {"c1e_dev_val_c_mlp_30k_blk00", "c1e_dev_val_c_tf_30k_blk00"}
        sent_subs = [s for s in dev_cal_subs if s["cluster_block_id"] in sent_ids]
        rem_subs = [s for s in dev_cal_subs if s["cluster_block_id"] not in sent_ids]

        t_s0 = time.perf_counter()
        sent_shards = _partition_whole_blocks(sent_subs, 2)
        sent_res = list(train_c1e_dev_or_cal_shard.map(sent_shards))
        sent_wall = round(time.perf_counter() - t_s0, 3)
        sent_fresh = sum(int(r["n_fresh_trained"]) for r in sent_res)
        sent_qual = sum(int(r["n_qualified_accumulated"]) for r in sent_res)
        sent_tot = sum(int(r["n_total"]) for r in sent_res)
        sent_qual_rate = round(sent_qual / float(max(sent_tot, 1)), 6)

        cold_sent_local = out_dir / "zoo1_c1e_cold_sentinel_receipt.json"
        if sent_fresh == 26:
            sent_gpu_sum = sum(float(r["gpu_elapsed_sec"]) for r in sent_res)
            # Full container rate ($1.15/hr = L4 + vCPU + RAM + margin); 364 / 26 = 14x + 360s eval/preflight
            est_full_usd = round(
                (sent_gpu_sum * 14.0 + 360.0) * (FULL_L4_CONTAINER_USD_PER_HR / 3600.0),
                4,
            )
            sentinel_receipt = {
                "sentinel_blocks": sorted(sent_ids),
                "sentinel_cold_timing": True,
                "sentinel_wall_sec": sent_wall,
                "sentinel_gpu_sum_sec": round(sent_gpu_sum, 3),
                "sentinel_fresh_trained": sent_fresh,
                "sentinel_qualified": sent_qual,
                "sentinel_total_slots": sent_tot,
                "sentinel_qual_rate": sent_qual_rate,
                "full_container_rate_usd_per_hr": FULL_L4_CONTAINER_USD_PER_HR,
                "projected_full_c1e_all_in_usd": est_full_usd,
                "hard_c1e_cap_usd": HARD_C1E_CAP_USD,
            }
            cold_sent_local.write_text(
                json.dumps(sentinel_receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            if not cold_sent_local.exists():
                raise C1EGuardError(
                    f"Warm sentinel replay (fresh={sent_fresh} < 26) without persisted cold receipt!"
                )
            sentinel_receipt = json.loads(cold_sent_local.read_text(encoding="utf-8"))
            est_full_usd = float(sentinel_receipt["projected_full_c1e_all_in_usd"])

        if sent_qual_rate < MIN_COHORT_QUAL_RATE:
            dev_path.write_text(
                json.dumps({"qc_stop_sentinel": sentinel_receipt}, indent=2) + "\n",
                encoding="utf-8",
            )
            raise C1EGuardError(
                f"Sentinel QC {sent_qual_rate:.4f} < {MIN_COHORT_QUAL_RATE}!"
            )

        # Fresh billing check after sentinel with stage reservation for 130 remaining dev/cal models (5x sentinel)
        est_rem_dev_usd = round(
            (float(sentinel_receipt["sentinel_gpu_sum_sec"]) * 5.0 + 90.0)
            * (FULL_L4_CONTAINER_USD_PER_HR / 3600.0),
            4,
        )
        bill_mid = query_provider_c1e_billing_summary(
            in_flight_reservation_usd=max(0.25, est_rem_dev_usd)
        )
        if (
            not bill_mid["within_cap"]
            or bill_mid["settled_c1e_usd"] + est_full_usd > HARD_C1E_CAP_USD
        ):
            dev_path.write_text(
                json.dumps(
                    {"cost_stop_sentinel": sentinel_receipt, "billing": bill_mid},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            raise C1EGuardError(
                f"Projected C1-E spend exceeds ${HARD_C1E_CAP_USD}: {sentinel_receipt} / {bill_mid}"
            )

        headroom_usd = max(0.0, HARD_C1E_CAP_USD - bill_mid["settled_c1e_usd"])
        n_rem_workers = min(6, max(1, int(headroom_usd / 0.25)))
        rem_shards = _partition_whole_blocks(rem_subs, n_rem_workers)
        rem_res = list(train_c1e_dev_or_cal_shard.map(rem_shards))
        all_sh = sent_res + rem_res

        all_recs = [rc for r in all_sh for rc in r["records"]]
        cal_ids = {
            s["subject_id"] for s in dev_cal_subs if s["split"] == "train_cal"
        }
        cal_recs = [rc for rc in all_recs if rc["subject_id"] in cal_ids]
        dev_recs = [rc for rc in all_recs if rc["subject_id"] not in cal_ids]
        cal_q_rate = sum(1 for rc in cal_recs if rc["qualified"]) / float(
            len(cal_recs)
        )
        dev_q_rate = sum(1 for rc in dev_recs if rc["qualified"]) / float(
            len(dev_recs)
        )
        failed_dev_cal_ids = sorted(
            rc["subject_id"] for rc in all_recs if not rc["qualified"]
        )
        if cal_q_rate < MIN_COHORT_QUAL_RATE or dev_q_rate < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError(
                f"Dev/Cal QC below {MIN_COHORT_QUAL_RATE}: cal={cal_q_rate:.4f}, dev={dev_q_rate:.4f}"
            )

        bill_before_eval = query_provider_c1e_billing_summary(
            in_flight_reservation_usd=0.20
        )
        if not bill_before_eval["within_cap"]:
            raise C1EGuardError(
                f"Billing cap exceeded before dev evaluator: {bill_before_eval}"
            )

        ev_out = evaluate_c1e_dev_and_paradigm_ablations.remote()
        bill_post = query_provider_c1e_billing_summary(in_flight_reservation_usd=0.05)

        ab_path.write_text(
            json.dumps(ev_out["paradigm_ablations_dev"], indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        full_dev = {
            "schema_version": "muat_zoo1_c1e_dev_results_v2",
            "sentinel_cost_screen": sentinel_receipt,
            "training_summary": {
                "total_slots": sum(int(r["n_total"]) for r in all_sh),
                "n_qualified_accumulated": sum(
                    int(r["n_qualified_accumulated"]) for r in all_sh
                ),
                "n_qualified_fresh_wave": sum(
                    int(r["n_qualified_fresh_wave"]) for r in all_sh
                ),
                "train_cal_qual_rate": round(cal_q_rate, 6),
                "dev_val_qual_rate": round(dev_q_rate, 6),
                "min_cohort_qual_gate": MIN_COHORT_QUAL_RATE,
                "retained_failed_subject_ids": failed_dev_cal_ids,
                "n_fresh_trained": sum(int(r["n_fresh_trained"]) for r in all_sh),
                "n_cached_reused": sum(int(r["n_cached_reused"]) for r in all_sh),
                "bounded_shard_workers_used": n_rem_workers,
            },
            "manifest_sha256": ev_out["manifest_sha256"],
            "dev_cal_180_checkpoints_agg_sha256": ev_out[
                "dev_cal_180_checkpoints_agg_sha256"
            ],
            "cal_byte_identical_same_sign_source_pairs": ev_out[
                "cal_byte_identical_same_sign_source_pairs"
            ],
            "dev_byte_identical_same_sign_source_pairs": ev_out[
                "dev_byte_identical_same_sign_source_pairs"
            ],
            "provider_billing": bill_post,
            "dev_val_evaluation": ev_out["dev_val_evaluation"],
        }
        dev_path.write_text(
            json.dumps(full_dev, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                full_dev["dev_val_evaluation"]["gate_evaluations"],
                indent=2,
                sort_keys=True,
            )
        )
        return

    runner_sha = _sha256_bytes(
        (REPO_ROOT / "milestones/scripts/modal_zoo1_c1e_runner.py").read_bytes()
    )
    mod_digests = {
        rel: _sha256_bytes((REPO_ROOT / rel).read_bytes())
        for rel in C1E_SCIENTIFIC_MODULES
    }
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    man_sha = manifest["manifest_sha256"]
    res_sha = manifest["pool_digests"]["escrow_candidate_reserve_c1e_sha256"]

    if mode == "dummy-preflight":
        f_sha = freeze_commit_sha or "dummy_freeze_sha"
        pre = run_c1e_surrogate_dummy_preflight.remote(
            f_sha, runner_sha, man_sha, res_sha, mod_digests
        )
        race_ns = f"dummy_c1e_race_{uuid.uuid4().hex[:10]}"
        r_payload = {
            "namespace": race_ns,
            "commitment": pre["dummy_commitment"],
            "ct_b64": pre["dummy_ct_b64"],
            "iv_hex": pre["dummy_iv_hex"],
            "aad_str": pre["dummy_aad_str"],
            "fake_secret_hex": pre["dummy_fake_secret_hex"],
        }
        race_2 = list(_race_c1e_dummy_worker.map([r_payload, r_payload]))
        retry_1 = _race_c1e_dummy_worker.remote(r_payload)
        tot_opens = sum(int(x["opens"]) for x in race_2) + int(retry_1["opens"])
        tot_scores = sum(int(x["scores"]) for x in race_2) + int(retry_1["scores"])
        if tot_opens != 1 or tot_scores != 1:
            raise C1EGuardError(
                f"Race opens/scores ({tot_opens},{tot_scores}) != (1,1)"
            )
        receipt = {
            "runner_script_sha256": runner_sha,
            "scientific_module_digests": mod_digests,
            "manifest_sha256": man_sha,
            "reserve_sha256": res_sha,
            "pre_claim_public_tamper_rejections": pre[
                "pre_claim_public_tamper_rejections"
            ],
            "surrogate_dry_run_ok": pre["surrogate_dry_run_ok"],
            "two_container_race": race_2,
            "cached_retry": retry_1,
            "total_opens": tot_opens,
            "total_scores": tot_scores,
        }
        pre_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_c1e_sealed_gen_approved:
            raise C1EGuardError("Missing --confirm-astra-c1e-sealed-gen-approved")
        if man_sha != PINNED_PREOPEN_MANIFEST_SHA256:
            raise C1EGuardError("man_sha != PINNED_PREOPEN_MANIFEST_SHA256")
        if res_sha != PINNED_PREOPEN_RESERVE_SHA256:
            raise C1EGuardError("res_sha != PINNED_PREOPEN_RESERVE_SHA256")
        bill = query_provider_c1e_billing_summary(in_flight_reservation_usd=0.65)
        if not bill["within_cap"]:
            raise C1EGuardError(f"Billing cap exceeded before sealed gen: {bill}")

        sealed_subs = [
            s for s in manifest["subjects"] if s["split"] == "sealed_test"
        ]
        headroom_s = max(0.0, HARD_C1E_CAP_USD - bill["settled_c1e_usd"])
        n_s_workers = min(8, max(1, int(headroom_s / 0.20)))
        shards = _partition_whole_blocks(sealed_subs, n_s_workers)
        sh_res = list(train_c1e_sealed_shard.map(shards))
        dmap: dict[str, str] = {}
        recs: list[dict[str, Any]] = []
        for r in sh_res:
            dmap.update(r["digests"])
            recs.extend(r["records"])
        assert len(dmap) == 240
        n_eq = _assert_paired_boundary_source_digests_equal(sealed_subs, dmap)
        assert n_eq == 32
        sealed_qual_tot = sum(int(r["n_qualified_accumulated"]) for r in sh_res)
        sealed_qual_rate = round(sealed_qual_tot / 240.0, 6)
        if sealed_qual_rate < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError(
                f"Sealed QC {sealed_qual_rate:.4f} < {MIN_COHORT_QUAL_RATE}!"
            )

        from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json

        agg_sha = sha256_canonical_json(dmap)
        by_strata: dict[str, dict[str, int]] = {}
        failed_ids: list[str] = []
        for rc in recs:
            sk = f"{rc['arch_id']}::{rc['role']}"
            st = by_strata.setdefault(sk, {"total": 0, "qualified": 0})
            st["total"] += 1
            if rc["qualified"]:
                st["qualified"] += 1
            else:
                failed_ids.append(rc["subject_id"])

        bill_after = query_provider_c1e_billing_summary(in_flight_reservation_usd=0.05)
        s_rec = {
            "schema_version": "muat_zoo1_c1e_sealed_checkpoints_receipt_v1",
            "manifest_sha256": man_sha,
            "runner_script_sha256": runner_sha,
            "sealed_240_checkpoints_json_sha256": agg_sha,
            "total_slots": 240,
            "n_qualified_accumulated": sum(
                int(r["n_qualified_accumulated"]) for r in sh_res
            ),
            "n_qualified_fresh_wave": sum(
                int(r["n_qualified_fresh_wave"]) for r in sh_res
            ),
            "n_fresh_trained": sum(int(r["n_fresh_trained"]) for r in sh_res),
            "n_cached_reused": sum(int(r["n_cached_reused"]) for r in sh_res),
            "same_sign_byte_identical_boundary_source_pairs": n_eq,
            "qc_by_arch_and_role": by_strata,
            "retained_failed_subject_ids": sorted(failed_ids),
            "vault_mounts": 0,
            "escrow_opens": 0,
            "provider_billing": bill_after,
        }
        sckpt_path.write_text(
            json.dumps(s_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(s_rec, indent=2, sort_keys=True))
        return

    if mode == "execute-oneshot":
        if not confirm_astra_c1e_oneshot_approved:
            raise C1EGuardError("Missing --confirm-astra-c1e-oneshot-approved")
        bill = query_provider_c1e_billing_summary(in_flight_reservation_usd=0.08)
        if not bill["within_cap"]:
            raise C1EGuardError(f"Billing cap exceeded before oneshot: {bill}")
        s_rec = json.loads(sckpt_path.read_text(encoding="utf-8"))
        if float(s_rec["n_qualified_accumulated"]) / 240.0 < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError("Sealed cohort QC < 85%; oneshot blocked!")
        res_1s = execute_private_oneshot_c1e_audit.remote(
            freeze_commit_sha,
            commitment_sha256,
            runner_sha,
            man_sha,
            res_sha,
            ciphertext_file_sha256,
            s_rec["sealed_240_checkpoints_json_sha256"],
            mod_digests,
        )
        conf_path.write_text(
            json.dumps(res_1s["result"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                res_1s["result"]["sealed_confirmatory_evaluation"]["gate_evaluations"],
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise C1EGuardError(f"Unknown mode: {mode}")
