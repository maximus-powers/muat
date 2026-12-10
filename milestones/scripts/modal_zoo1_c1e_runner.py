"""Modal Runner for Zoo-1 C1-E (~30K Continuous-Interaction Local-Checkpoint `Regime E`).

Modes:
1. `--mode build-manifest-and-smoke` (DEFAULT, CPU-ONLY + mini-fixture smoke):
   - Runs repo-root `ruff check` on `zoo1_c1e_continuous_exact.py` and this runner.
   - Builds deterministic `420`-slot (`4` `train_cal`, `8` `dev_val`, `16` `sealed_test`
     independent same-sign counterfactual blocks) `zoo1_c1e_manifest.json` and verifies
     `0 / 168` cross-generation overlaps against all 24 `M6-02A` & `C1-R` row pools.
   - Executes cold active-toggle, non-interference, rational-floor, and permutation
     gauge-equivariance checks, plus a full end-to-end `score_c1e_on_split` public
     synthetic dry-run across all 16 arms!
   - Verifies AST decrypt placement (`outer=0, cb=1`).
2. `--mode run-sentinel-only --confirm-astra-c1e-sentinel-approved`:
   - Bounded Wave-0 cold 2-block (`26` unique cold models) sentinel (`timeout=480s`,
     worst-case reservation `2 x $0.162917 = $0.325833 <= $2.50`), persisting
     `zoo1_c1e_cold_sentinel_receipt.json` and `zoo1_c1e_billing_ledger.json`,
     and stopping without auto-advancing.
3. `--mode run-dev-remaining --confirm-astra-c1e-dev-remaining-approved`:
   - Reuses all `30` cached sentinel slots (`0` retraining), projects only remaining
     untrained unique models, trains remaining `10` `train_cal + dev_val` blocks (`130`
     unique models) in sequential timeout-bounded sub-batches (`<= 5` 1-block workers,
     `timeout=480s`) with unsettled reservation tracking, rechecks `>= 85%` QC & billing
     before `evaluate_c1e_dev_and_paradigm_ablations` (`timeout=540s`), and retains
     all intermediate receipts on any failed gate.
4. `--mode dummy-preflight`:
   - Verifies `5/5` pre-claim public tamper rejections (`0` opens / `0` scores),
     `64B[32:]` AES-256-GCM dummy envelope, surrogate dry-run, and 2-container race
     + cached retry (`total_opens=1, total_scores=1`).
5. `--mode generate-sealed-only --confirm-astra-c1e-sealed-gen-approved`:
   - Trains `208` unique `sealed_test` checkpoints (`240` slots across `16` blocks)
     on `muat-zoo1-c1e-sealed` (`0` vault mount, `0` escrow open!) in sequential
     timeout-bounded sub-batches (`<= 5` 1-block workers, `timeout=480s`).
6. `--mode execute-oneshot --confirm-astra-c1e-oneshot-approved`:
   - Single guarded `0 -> 1` evaluation (`timeout=540s`) on `/evaluator/c1e-v1.sealed.json`.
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
CPU_HELPER_CONTAINER_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0
SHARD_WORKER_TIMEOUT_SEC = 480
EVAL_WORKER_TIMEOUT_SEC = 540
PREFLIGHT_GPU_TIMEOUT_SEC = 480
DUMMY_CPU_TIMEOUT_SEC = 180
INSPECT_CPU_TIMEOUT_SEC = 180
MAX_CONCURRENT_SHARD_WORKERS = 5
EXTERNAL_REVIEW_CPU_BUFFER_USD = 0.02
MIN_COHORT_QUAL_RATE = 0.85
SENTINEL_BLOCK_IDS = (
    "c1e_dev_val_c_mlp_30k_blk00",
    "c1e_dev_val_c_tf_30k_blk00",
)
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
    "milestones/scripts/modal_verify_lean_wave3_proofs.py",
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


def _worker_batch_upper_bound_usd(
    n_workers: int,
    timeout_sec: int,
    rate_usd_per_hr: float = FULL_L4_CONTAINER_USD_PER_HR,
) -> float:
    """Actual hard upper bound for `n_workers` running up to `timeout_sec` + boot/teardown overhead."""
    if n_workers <= 0:
        return 0.0
    return round(
        float(n_workers)
        * ((float(timeout_sec) + CONTAINER_OVERHEAD_SEC) / 3600.0)
        * float(rate_usd_per_hr),
        6,
    )


def query_provider_c1e_settled_by_app() -> dict[str, Any]:
    """Fail-closed lowercase Modal provider billing query grouped by `object_id` for `*c1e*` apps."""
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
    by_app: dict[str, float] = {}
    by_app_desc: dict[str, str] = {}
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
        desc = str(row["description"])
        desc_l = desc.lower()
        if "c1e" in desc_l or "c1-e" in desc_l:
            oid = str(row["object_id"]).strip()
            if not oid:
                raise C1EGuardError(f"Empty object_id in C1-E billing row: {row!r}")
            by_app[oid] = round(by_app.get(oid, 0.0) + c_val, 8)
            by_app_desc[oid] = desc
            total += c_val
    return {
        "settled_c1e_total_usd": round(total, 8),
        "settled_by_app_id": by_app,
        "settled_desc_by_app_id": by_app_desc,
    }


def _load_c1e_billing_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise C1EGuardError(f"Corrupt C1-E billing ledger at {ledger_path}")
        return data
    return {
        "schema_version": "muat_zoo1_c1e_billing_ledger_v1",
        "hard_c1e_cap_usd": HARD_C1E_CAP_USD,
        "full_l4_container_usd_per_hr": FULL_L4_CONTAINER_USD_PER_HR,
        "container_overhead_sec": CONTAINER_OVERHEAD_SEC,
        "shard_worker_timeout_sec": SHARD_WORKER_TIMEOUT_SEC,
        "eval_worker_timeout_sec": EVAL_WORKER_TIMEOUT_SEC,
        "entries": [],
    }


def _save_c1e_billing_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    tmp_p = ledger_path.with_suffix(".json.tmp")
    tmp_p.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_p.replace(ledger_path)


def compute_effective_c1e_spend_summary(
    ledger_path: Path,
    next_stage_upper_bound_usd: float = 0.0,
    downstream_reserve_usd: float = 0.0,
) -> dict[str, Any]:
    """Reconcile settled provider spend with unsettled/in-flight local reservations by `app_id`.

    - Any `*c1e*` `object_id` outside `ledger` (e.g., pre-ledger mini-fixture smoke or
      Astra's independent `*c1e*` verifier apps) contributes 100% of its provider-settled
      spend, floored by `EXTERNAL_REVIEW_CPU_BUFFER_USD` (`$0.02`) for external verifier
      apps not yet settled.
    - Each `app_id` in `ledger` contributes `max(provider_settled[app_id], sum_batches_charge)`,
      where each batch charges its full timeout+overhead `reserved_upper_bound_usd` while
      `IN_FLIGHT` (or on abnormal exit) and `(elapsed_sec + CONTAINER_OVERHEAD_SEC) * rate`
      once `COMPLETED_LOCAL`. Unsettled charges never vanish before hourly settlement, and
      settled charges are never double-counted against the same `app_id`.
    """
    prov = query_provider_c1e_settled_by_app()
    settled_by_app = prov["settled_by_app_id"]
    desc_by_app = prov["settled_desc_by_app_id"]
    ledger = _load_c1e_billing_ledger(ledger_path)

    local_by_app: dict[str, float] = {}
    inflight_entries = 0
    for ent in ledger["entries"]:
        aid = str(ent["app_id"])
        st = str(ent.get("status", "IN_FLIGHT"))
        if st == "COMPLETED_LOCAL":
            chg = float(ent["metered_upper_usd"])
        else:
            chg = float(ent["reserved_upper_bound_usd"])
            inflight_entries += 1
        local_by_app[aid] = round(local_by_app.get(aid, 0.0) + chg, 8)

    preledger_our_runner_settled_usd = 0.0
    external_settled_usd = 0.0
    for aid, scost in settled_by_app.items():
        if aid in local_by_app:
            continue
        if desc_by_app.get(aid, "") == "muat-zoo1-c1e-continuous-runner":
            preledger_our_runner_settled_usd += scost
        else:
            external_settled_usd += scost

    external_with_buffer_usd = max(EXTERNAL_REVIEW_CPU_BUFFER_USD, external_settled_usd)

    reconciled_ledger_apps_usd = 0.0
    unsettled_local_excess_usd = 0.0
    for aid, lcost in local_by_app.items():
        scost = settled_by_app.get(aid, 0.0)
        reconciled_ledger_apps_usd += max(scost, lcost)
        unsettled_local_excess_usd += max(0.0, lcost - scost)

    effective_spent = round(
        preledger_our_runner_settled_usd
        + external_with_buffer_usd
        + reconciled_ledger_apps_usd,
        6,
    )
    worst_case_committed = round(
        effective_spent
        + float(next_stage_upper_bound_usd)
        + float(downstream_reserve_usd),
        6,
    )
    return {
        "provider_settled_c1e_usd": prov["settled_c1e_total_usd"],
        "preledger_runner_settled_usd": round(preledger_our_runner_settled_usd, 6),
        "external_c1e_settled_usd": round(external_settled_usd, 6),
        "external_c1e_with_buffer_usd": round(external_with_buffer_usd, 6),
        "unsettled_local_excess_usd": round(unsettled_local_excess_usd, 6),
        "inflight_or_failed_unsettled_entries": inflight_entries,
        "effective_spent_usd": effective_spent,
        "next_stage_upper_bound_usd": round(float(next_stage_upper_bound_usd), 6),
        "downstream_reserve_usd": round(float(downstream_reserve_usd), 6),
        "worst_case_committed_usd": worst_case_committed,
        "remaining_headroom_after_committed_usd": round(
            HARD_C1E_CAP_USD - worst_case_committed, 6
        ),
        "hard_c1e_cap_usd": HARD_C1E_CAP_USD,
        "within_cap": bool(worst_case_committed <= HARD_C1E_CAP_USD),
    }


def _reserve_c1e_stage_before_launch(
    ledger_path: Path,
    stage: str,
    n_workers: int,
    timeout_sec: int,
    rate_usd_per_hr: float = FULL_L4_CONTAINER_USD_PER_HR,
    downstream_reserve_usd: float = 0.0,
    on_fail_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Persist worst-case `IN_FLIGHT` reservation BEFORE spawning any Modal worker."""
    aid = str(app.app_id or "").strip()
    if not aid:
        raise C1EGuardError("Modal app.app_id missing; refusing untracked dispatch!")
    upper_usd = _worker_batch_upper_bound_usd(n_workers, timeout_sec, rate_usd_per_hr)
    summary = compute_effective_c1e_spend_summary(
        ledger_path,
        next_stage_upper_bound_usd=upper_usd,
        downstream_reserve_usd=downstream_reserve_usd,
    )
    if not summary["within_cap"]:
        if on_fail_callback is not None:
            on_fail_callback(summary)
        raise C1EGuardError(
            f"Worst-case C1-E budget gate blocked stage '{stage}': {summary}"
        )
    ledger = _load_c1e_billing_ledger(ledger_path)
    entry_id = f"{stage}:{uuid.uuid4().hex[:10]}"
    ledger["entries"].append(
        {
            "entry_id": entry_id,
            "app_id": aid,
            "stage": stage,
            "status": "IN_FLIGHT",
            "n_workers": int(n_workers),
            "timeout_sec": int(timeout_sec),
            "container_overhead_sec": CONTAINER_OVERHEAD_SEC,
            "rate_usd_per_hr": float(rate_usd_per_hr),
            "reserved_upper_bound_usd": upper_usd,
            "metered_upper_usd": upper_usd,
            "provider_settled_at_dispatch_usd": summary["provider_settled_c1e_usd"],
            "effective_spent_before_dispatch_usd": summary["effective_spent_usd"],
            "dispatched_at_unix": round(time.time(), 3),
        }
    )
    _save_c1e_billing_ledger(ledger_path, ledger)
    return entry_id, summary


def _finalize_c1e_stage_after_return(
    ledger_path: Path,
    entry_id: str,
    worker_elapsed_secs: list[float],
    rate_usd_per_hr: float = FULL_L4_CONTAINER_USD_PER_HR,
) -> dict[str, Any]:
    """Convert `IN_FLIGHT` timeout reservation to conservative metered container charge."""
    ledger = _load_c1e_billing_ledger(ledger_path)
    found = False
    for ent in ledger["entries"]:
        if ent.get("entry_id") == entry_id:
            res_ub = float(ent["reserved_upper_bound_usd"])
            metered = round(
                sum(
                    ((max(0.0, float(s)) + CONTAINER_OVERHEAD_SEC) / 3600.0)
                    * float(rate_usd_per_hr)
                    for s in worker_elapsed_secs
                ),
                6,
            )
            ent["status"] = "COMPLETED_LOCAL"
            ent["worker_elapsed_secs"] = [round(float(s), 3) for s in worker_elapsed_secs]
            ent["metered_upper_usd"] = min(res_ub, max(0.0001, metered))
            ent["completed_at_unix"] = round(time.time(), 3)
            found = True
            break
    if not found:
        raise C1EGuardError(f"Missing billing ledger entry {entry_id}")
    _save_c1e_billing_ledger(ledger_path, ledger)
    return compute_effective_c1e_spend_summary(ledger_path)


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


@app.function(cpu=1.0, memory=1024, timeout=INSPECT_CPU_TIMEOUT_SEC)
def verify_c1e_runner_ruff_and_ast() -> dict[str, Any]:
    """Fast CPU-only Ruff + AST placement check before spawning any GPU workers."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["ruff", "check", *C1E_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise C1EGuardError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")
    ast_check = _verify_c1e_ast_placement(
        Path("/repo/milestones/scripts/modal_zoo1_c1e_runner.py")
    )
    return {
        "ruff_clean": True,
        "ast_decrypt_placement": ast_check,
        "cpu_elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _inspect_cached_subjects_impl(
    subjects: list[dict[str, Any]],
    ckpt_dir: Path,
) -> dict[str, Any]:
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import torch

    from model_zoo.dataset_generation.zoo1_c1e_continuous_exact import (
        generate_c1e_row_pools,
    )

    pools = generate_c1e_row_pools()
    pool_digests = pools["pool_digests"]
    cached_digests: dict[str, str] = {}
    cached_records: list[dict[str, Any]] = []
    uncached_subjects: list[dict[str, Any]] = []
    corrupt_or_incomplete_ids: list[str] = []

    for spec in subjects:
        sid = spec["subject_id"]
        out_p = ckpt_dir / f"{sid}.pt"
        exp_bind = _expected_c1e_binding(spec, pool_digests)
        if not out_p.exists():
            uncached_subjects.append(spec)
            continue
        try:
            raw_b = out_p.read_bytes()
            bl = torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=True)
        except (RuntimeError, EOFError, zipfile.BadZipFile, pickle.UnpicklingError):
            corrupt_or_incomplete_ids.append(sid)
            uncached_subjects.append(spec)
            continue
        if (
            isinstance(bl, dict)
            and "state_dict" in bl
            and bl.get("binding_digest") == exp_bind
            and isinstance(bl.get("qualified"), bool)
        ):
            cached_digests[sid] = _sha256_bytes(raw_b)
            cached_records.append(
                {
                    "subject_id": sid,
                    "arch_id": spec["arch_id"],
                    "role": spec["role"],
                    "qualified": bool(bl["qualified"]),
                    "qc_js": float(bl.get("qc_js", -1.0)),
                    "cached": True,
                }
            )
        else:
            corrupt_or_incomplete_ids.append(sid)
            uncached_subjects.append(spec)

    uncached_block_ids = sorted({s["cluster_block_id"] for s in uncached_subjects})
    uncached_blk_set = set(uncached_block_ids)
    # Any block with >=1 uncached slot is dispatched as a whole block so in-worker paired
    # boundary-source cache sharing holds; already-valid slots inside that block reuse on disk.
    pending_block_subjects = [
        s for s in subjects if s["cluster_block_id"] in uncached_blk_set
    ]
    fully_cached_records = [
        rc
        for rc, sp in zip(
            cached_records,
            [s for s in subjects if s["subject_id"] in cached_digests],
            strict=True,
        )
        if sp["cluster_block_id"] not in uncached_blk_set
    ]
    fully_cached_digests = {
        s["subject_id"]: cached_digests[s["subject_id"]]
        for s in subjects
        if s["subject_id"] in cached_digests
        and s["cluster_block_id"] not in uncached_blk_set
    }
    rem_unique_bindings = {
        _expected_c1e_binding(s, pool_digests) for s in uncached_subjects
    }
    return {
        "n_inspected_slots": len(subjects),
        "n_cached_valid_slots": len(cached_digests),
        "n_uncached_slots": len(uncached_subjects),
        "n_remaining_unique_models": len(rem_unique_bindings),
        "uncached_block_ids": uncached_block_ids,
        "corrupt_or_incomplete_ids": corrupt_or_incomplete_ids,
        "fully_cached_digests": fully_cached_digests,
        "fully_cached_records": fully_cached_records,
        "pending_block_subjects": pending_block_subjects,
        "cpu_elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/vol/c1e_dev": c1e_dev_vol.read_only()},
)
def inspect_c1e_dev_cached_subjects(subjects: list[dict[str, Any]]) -> dict[str, Any]:
    return _inspect_cached_subjects_impl(subjects, Path("/vol/c1e_dev/checkpoints"))


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/vol/c1e_sealed": c1e_sealed_vol.read_only()},
)
def inspect_c1e_sealed_cached_subjects(
    subjects: list[dict[str, Any]],
) -> dict[str, Any]:
    return _inspect_cached_subjects_impl(subjects, Path("/vol/c1e_sealed/checkpoints"))


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=SHARD_WORKER_TIMEOUT_SEC,
    max_containers=MAX_CONCURRENT_SHARD_WORKERS,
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
    timeout=EVAL_WORKER_TIMEOUT_SEC,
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

    t0 = time.perf_counter()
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
        "gpu_elapsed_sec": round(time.perf_counter() - t0, 3),
        "dev_val_evaluation": scored,
        "paradigm_ablations_dev": ablations,
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=SHARD_WORKER_TIMEOUT_SEC,
    max_containers=MAX_CONCURRENT_SHARD_WORKERS,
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
    timeout=DUMMY_CPU_TIMEOUT_SEC,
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
    timeout=PREFLIGHT_GPU_TIMEOUT_SEC,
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
    t_surr0 = time.perf_counter()
    surr = score_c1e_on_split(
        "dev_val",
        manifest,
        Path("/vol/c1e_dev/checkpoints"),
        pools,
        c12_index_to_sequences(rids_dec),
        device="cuda",
    )
    _assert_pure_aggregates(surr)
    for g_arm in (
        "primary_pooled_blend_head",
        "same_packet_pooled_poly2_head",
        "same_packet_blend_multilayer_factorized",
        "same_packet_poly2_multilayer_factorized",
    ):
        pci = surr["gate_evaluations"][g_arm].get("paired_control_intervals", {})
        if len(pci) != 7:
            raise C1EGuardError(f"Missing 7 paired_control_intervals on {g_arm}")
    return {
        "pre_claim_public_tamper_rejections": rejected_tampers,
        "surrogate_dry_run_ok": True,
        "paired_control_intervals_all_4_complete_arms_verified": True,
        "n_arms_scored": len(surr["arms"]),
        "gpu_elapsed_sec": round(time.perf_counter() - t_surr0, 3),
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
    timeout=EVAL_WORKER_TIMEOUT_SEC,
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


def _single_block_payloads(subjects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_blk: dict[str, list[dict[str, Any]]] = {}
    for s in subjects:
        by_blk.setdefault(s["cluster_block_id"], []).append(s)
    return [
        {"cluster_block_id": bk, "subjects": by_blk[bk]}
        for bk in sorted(by_blk.keys())
    ]


def _verify_local_pinned_manifest(man_path: Path) -> dict[str, Any]:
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
        raise C1EGuardError("Canonical manifest_sha256 mismatch against pinned co-sign!")
    if (
        manifest.get("pool_digests", {}).get("escrow_candidate_reserve_c1e_sha256")
        != PINNED_PREOPEN_RESERVE_SHA256
    ):
        raise C1EGuardError("Local reserve_sha256 != PINNED_PREOPEN_RESERVE_SHA256!")
    return manifest


def _run_guarded_single_block_subbatches(
    pending_subjects: list[dict[str, Any]],
    shard_modal_fn: modal.Function,
    ledger_path: Path,
    stage_prefix: str,
    downstream_reserve_usd: float,
    partial_receipt_path: Path,
    prior_digests: Mapping[str, str],
    prior_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Dispatch 1-block-per-worker tasks in sequential worst-case-bounded sub-batches.

    Every sub-batch persists an `IN_FLIGHT` reservation for
    `n_sub * ((SHARD_WORKER_TIMEOUT_SEC + CONTAINER_OVERHEAD_SEC) / 3600) * $1.15`
    and guarantees `effective_spent_usd + subbatch_upper_bound + downstream_reserve <= $2.50`
    BEFORE `.map(...)` is called. If headroom shrinks, sub-batch worker count shrinks
    automatically; if `< 1` worker fits, partial state is saved to disk before raising.
    """
    block_tasks = _single_block_payloads(pending_subjects)
    single_ub = _worker_batch_upper_bound_usd(
        1, SHARD_WORKER_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
    )
    completed_results: list[dict[str, Any]] = []
    accum_digests = dict(prior_digests)
    accum_records = list(prior_records)
    idx = 0
    sub_idx = 0
    max_batch_used = 0

    while idx < len(block_tasks):
        cur_bill = compute_effective_c1e_spend_summary(ledger_path)
        avail_for_shards = (
            HARD_C1E_CAP_USD
            - float(cur_bill["effective_spent_usd"])
            - float(downstream_reserve_usd)
        )
        max_affordable = math.floor(avail_for_shards / single_ub + 1e-9)
        if max_affordable < 1:
            partial_receipt_path.write_text(
                json.dumps(
                    {
                        "status": "COST_GATE_STOP_BEFORE_SUBBATCH",
                        "stage_prefix": stage_prefix,
                        "completed_blocks_in_run": idx,
                        "total_pending_blocks": len(block_tasks),
                        "retained_completed_slots": len(accum_records),
                        "retained_digests_count": len(accum_digests),
                        "billing_summary": cur_bill,
                        "required_single_worker_upper_bound_usd": single_ub,
                        "downstream_reserve_usd": downstream_reserve_usd,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            raise C1EGuardError(
                f"Insufficient worst-case headroom for next '{stage_prefix}' worker: {cur_bill}"
            )
        n_sub = min(
            len(block_tasks) - idx,
            MAX_CONCURRENT_SHARD_WORKERS,
            max_affordable,
        )
        max_batch_used = max(max_batch_used, n_sub)
        sub_tasks = block_tasks[idx : idx + n_sub]
        entry_id, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage=f"{stage_prefix}_subbatch_{sub_idx:02d}_{n_sub}w",
            n_workers=n_sub,
            timeout_sec=SHARD_WORKER_TIMEOUT_SEC,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
            downstream_reserve_usd=downstream_reserve_usd,
        )
        t_b0 = time.perf_counter()
        sub_res = list(shard_modal_fn.map(sub_tasks))
        sub_wall = time.perf_counter() - t_b0
        # Conservative per-worker elapsed: at least internal gpu_elapsed_sec (and capture wall floor)
        per_worker_floor = sub_wall / float(max(1, n_sub))
        elapsed_list = [
            max(float(r["gpu_elapsed_sec"]), per_worker_floor) for r in sub_res
        ]
        _finalize_c1e_stage_after_return(
            ledger_path,
            entry_id,
            elapsed_list,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )
        for r in sub_res:
            completed_results.append(r)
            accum_digests.update(r["digests"])
            accum_records.extend(r["records"])
        idx += n_sub
        sub_idx += 1

    return completed_results, max_batch_used


def _qc_strata_summary(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    by_strata: dict[str, dict[str, int]] = {}
    for rc in records:
        sk = f"{rc['arch_id']}::{rc['role']}"
        st = by_strata.setdefault(sk, {"total": 0, "qualified": 0})
        st["total"] += 1
        if rc["qualified"]:
            st["qualified"] += 1
    return by_strata


@app.local_entrypoint()
def main(
    mode: str = "build-manifest-and-smoke",
    freeze_commit_sha: str = "",
    commitment_sha256: str = "",
    ciphertext_file_sha256: str = "",
    confirm_astra_c1e_sentinel_approved: bool = False,
    confirm_astra_c1e_dev_remaining_approved: bool = False,
    confirm_astra_c1e_manifest_cosigned: bool = False,
    confirm_astra_c1e_sealed_gen_approved: bool = False,
    confirm_astra_c1e_oneshot_approved: bool = False,
) -> None:
    out_dir = REPO_ROOT / "milestones/06_empirical_and_open_llms"
    man_path = out_dir / "zoo1_c1e_manifest.json"
    smoke_path = out_dir / "zoo1_c1e_preopen_smoke.json"
    ledger_path = out_dir / "zoo1_c1e_billing_ledger.json"
    cold_sent_local = out_dir / "zoo1_c1e_cold_sentinel_receipt.json"
    dev_train_rec_path = out_dir / "zoo1_c1e_dev_training_receipt.json"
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
        _ = confirm_astra_c1e_manifest_cosigned
        raise C1EGuardError(
            "Auto-advancing '--mode run-dev-only' is disabled per Astra budget guard. "
            "Use '--mode run-sentinel-only --confirm-astra-c1e-sentinel-approved' first, "
            "then '--mode run-dev-remaining --confirm-astra-c1e-dev-remaining-approved'."
        )

    if mode == "run-sentinel-only":
        if not confirm_astra_c1e_sentinel_approved:
            raise C1EGuardError("Missing --confirm-astra-c1e-sentinel-approved")
        manifest = _verify_local_pinned_manifest(man_path)

        # 1. Fast CPU Ruff + AST check & volume cache inspection (metered in ledger)
        eid_lint, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="sentinel_cpu_ruff_and_ast",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        lint_res = verify_c1e_runner_ruff_and_ast.remote()
        _finalize_c1e_stage_after_return(
            ledger_path,
            eid_lint,
            [float(lint_res["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        sent_ids = set(SENTINEL_BLOCK_IDS)
        sent_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] in ("train_cal", "dev_val")
            and s["cluster_block_id"] in sent_ids
        ]
        assert len(sent_subs) == 30

        eid_insp, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="sentinel_cpu_cache_inspect",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        insp = inspect_c1e_dev_cached_subjects.remote(sent_subs)
        _finalize_c1e_stage_after_return(
            ledger_path,
            eid_insp,
            [float(insp["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        t_s0 = time.perf_counter()
        if insp["pending_block_subjects"]:
            sent_res, _ = _run_guarded_single_block_subbatches(
                insp["pending_block_subjects"],
                train_c1e_dev_or_cal_shard,
                ledger_path=ledger_path,
                stage_prefix="sentinel_2blk",
                downstream_reserve_usd=0.0,
                partial_receipt_path=cold_sent_local,
                prior_digests=insp["fully_cached_digests"],
                prior_records=insp["fully_cached_records"],
            )
        else:
            sent_res = []
        sent_wall = round(time.perf_counter() - t_s0, 3)

        sent_digests = dict(insp["fully_cached_digests"])
        sent_records = list(insp["fully_cached_records"])
        for r in sent_res:
            sent_digests.update(r["digests"])
            sent_records.extend(r["records"])
        assert len(sent_digests) == 30 and len(sent_records) == 30
        n_sent_pairs = _assert_paired_boundary_source_digests_equal(
            sent_subs, sent_digests
        )
        assert n_sent_pairs == 4

        sent_fresh = sum(int(r["n_fresh_trained"]) for r in sent_res)
        sent_qual = sum(1 for rc in sent_records if rc["qualified"])
        sent_tot = len(sent_records)
        sent_qual_rate = round(sent_qual / float(sent_tot), 6)
        failed_sent_ids = sorted(
            rc["subject_id"] for rc in sent_records if not rc["qualified"]
        )
        bill_after_sent = compute_effective_c1e_spend_summary(ledger_path)

        if sent_fresh == 26:
            sent_gpu_sum = sum(float(r["gpu_elapsed_sec"]) for r in sent_res)
            per_model_cold_sec = sent_gpu_sum / 26.0
            # Count ONLY remaining untrained work (130 remaining dev/cal + 208 sealed = 338 unique models
            # across 26 remaining blocks, plus dev eval + dummy preflight + sealed oneshot = ~300s GPU).
            rem_dev_eval_sec = (
                130.0 * per_model_cold_sec
                + 10.0 * CONTAINER_OVERHEAD_SEC
                + 150.0
                + CONTAINER_OVERHEAD_SEC
            )
            rem_sealed_and_audit_sec = (
                208.0 * per_model_cold_sec
                + 16.0 * CONTAINER_OVERHEAD_SEC
                + 150.0
                + 2.0 * CONTAINER_OVERHEAD_SEC
            )
            proj_rem_dev_usd = round(
                rem_dev_eval_sec * (FULL_L4_CONTAINER_USD_PER_HR / 3600.0), 4
            )
            proj_rem_full_usd = round(
                (rem_dev_eval_sec + rem_sealed_and_audit_sec)
                * (FULL_L4_CONTAINER_USD_PER_HR / 3600.0),
                4,
            )
            proj_total_all_in_usd = round(
                float(bill_after_sent["effective_spent_usd"]) + proj_rem_full_usd, 4
            )
            sentinel_receipt = {
                "schema_version": "muat_zoo1_c1e_cold_sentinel_receipt_v1",
                "manifest_sha256": manifest["manifest_sha256"],
                "runner_script_sha256": _sha256_bytes(
                    (
                        REPO_ROOT / "milestones/scripts/modal_zoo1_c1e_runner.py"
                    ).read_bytes()
                ),
                "sentinel_blocks": sorted(sent_ids),
                "sentinel_cold_timing": True,
                "sentinel_wall_sec": sent_wall,
                "sentinel_gpu_sum_sec": round(sent_gpu_sum, 3),
                "per_unique_model_cold_gpu_sec": round(per_model_cold_sec, 4),
                "sentinel_fresh_trained": sent_fresh,
                "sentinel_cached_reused": sum(
                    int(r["n_cached_reused"]) for r in sent_res
                ),
                "sentinel_qualified": sent_qual,
                "sentinel_total_slots": sent_tot,
                "sentinel_qual_rate": sent_qual_rate,
                "sentinel_byte_identical_boundary_source_pairs": n_sent_pairs,
                "sentinel_qc_by_arch_and_role": _qc_strata_summary(sent_records),
                "retained_failed_sentinel_subject_ids": failed_sent_ids,
                "sentinel_30_slots_digests_sha256": _sha256_bytes(
                    json.dumps(
                        sent_digests, sort_keys=True, separators=(",", ":")
                    ).encode("ascii")
                ),
                "shard_worker_timeout_sec": SHARD_WORKER_TIMEOUT_SEC,
                "single_shard_worker_upper_bound_usd": _worker_batch_upper_bound_usd(
                    1, SHARD_WORKER_TIMEOUT_SEC
                ),
                "full_container_rate_usd_per_hr": FULL_L4_CONTAINER_USD_PER_HR,
                "billing_after_sentinel": bill_after_sent,
                "projected_remaining_dev_and_eval_usd": proj_rem_dev_usd,
                "projected_remaining_full_c1e_usd": proj_rem_full_usd,
                "projected_total_c1e_all_in_no_double_count_usd": proj_total_all_in_usd,
                "hard_c1e_cap_usd": HARD_C1E_CAP_USD,
                "passes_sentinel_qc_and_projection_gate": bool(
                    sent_qual_rate >= MIN_COHORT_QUAL_RATE
                    and proj_total_all_in_usd <= HARD_C1E_CAP_USD
                ),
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
            sentinel_receipt["latest_warm_reuse_billing"] = bill_after_sent

        if sent_qual_rate < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError(
                f"Sentinel QC {sent_qual_rate:.4f} < {MIN_COHORT_QUAL_RATE}; cold receipt retained at {cold_sent_local}!"
            )
        if (
            float(sentinel_receipt["projected_total_c1e_all_in_no_double_count_usd"])
            > HARD_C1E_CAP_USD
        ):
            raise C1EGuardError(
                f"Projected C1-E all-in spend exceeds ${HARD_C1E_CAP_USD}; cold receipt retained at {cold_sent_local}!"
            )
        print(json.dumps(sentinel_receipt, indent=2, sort_keys=True))
        return

    if mode == "run-dev-remaining":
        if not confirm_astra_c1e_dev_remaining_approved:
            raise C1EGuardError("Missing --confirm-astra-c1e-dev-remaining-approved")
        manifest = _verify_local_pinned_manifest(man_path)
        if not cold_sent_local.exists():
            raise C1EGuardError(
                f"Missing persisted cold sentinel receipt at {cold_sent_local}; run-sentinel-only first!"
            )
        sentinel_receipt = json.loads(cold_sent_local.read_text(encoding="utf-8"))
        per_model_cold_sec = float(sentinel_receipt["per_unique_model_cold_gpu_sec"])

        dev_cal_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] in ("train_cal", "dev_val")
        ]
        assert len(dev_cal_subs) == 180

        # Inspect already-cached valid slots on /vol/c1e_dev/checkpoints (reusing all 30 sentinel
        # slots and any prior completed blocks on resume without spawning GPU containers for them!)
        eid_insp, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="dev_remaining_cpu_cache_inspect",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        insp_dev = inspect_c1e_dev_cached_subjects.remote(dev_cal_subs)
        _finalize_c1e_stage_after_return(
            ledger_path,
            eid_insp,
            [float(insp_dev["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        n_rem_dev_unique = int(insp_dev["n_remaining_unique_models"])
        n_rem_dev_blocks = len(insp_dev["uncached_block_ids"])
        eval_upper_usd = _worker_batch_upper_bound_usd(
            1, EVAL_WORKER_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
        )

        # Remaining-work-only projection (ZERO re-counting of already-trained checkpoints!)
        rem_dev_plus_eval_proj_usd = round(
            (
                n_rem_dev_unique * per_model_cold_sec
                + n_rem_dev_blocks * CONTAINER_OVERHEAD_SEC
                + 150.0
                + CONTAINER_OVERHEAD_SEC
            )
            * (FULL_L4_CONTAINER_USD_PER_HR / 3600.0),
            6,
        )
        bill_before_rem = compute_effective_c1e_spend_summary(ledger_path)
        if (
            float(bill_before_rem["effective_spent_usd"]) + rem_dev_plus_eval_proj_usd
            > HARD_C1E_CAP_USD
        ):
            dev_train_rec_path.write_text(
                json.dumps(
                    {
                        "status": "PROJECTED_REMAINING_COST_STOP",
                        "n_remaining_dev_unique_models": n_rem_dev_unique,
                        "projected_remaining_dev_plus_eval_usd": rem_dev_plus_eval_proj_usd,
                        "billing": bill_before_rem,
                        "sentinel_receipt": sentinel_receipt,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            raise C1EGuardError(
                f"Remaining dev+eval projection exceeds ${HARD_C1E_CAP_USD}: {bill_before_rem}"
            )

        if insp_dev["pending_block_subjects"]:
            rem_res, max_batch_w = _run_guarded_single_block_subbatches(
                insp_dev["pending_block_subjects"],
                train_c1e_dev_or_cal_shard,
                ledger_path=ledger_path,
                stage_prefix="dev_cal_rem",
                downstream_reserve_usd=eval_upper_usd,
                partial_receipt_path=dev_train_rec_path,
                prior_digests=insp_dev["fully_cached_digests"],
                prior_records=insp_dev["fully_cached_records"],
            )
        else:
            rem_res = []
            max_batch_w = 0

        all_digests = dict(insp_dev["fully_cached_digests"])
        all_recs = list(insp_dev["fully_cached_records"])
        for r in rem_res:
            all_digests.update(r["digests"])
            all_recs.extend(r["records"])
        assert len(all_digests) == 180 and len(all_recs) == 180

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
        training_summary = {
            "total_slots": 180,
            "n_qualified_accumulated": sum(1 for rc in all_recs if rc["qualified"]),
            "n_qualified_fresh_in_this_run": sum(
                int(r["n_qualified_fresh_wave"]) for r in rem_res
            ),
            "train_cal_qual_rate": round(cal_q_rate, 6),
            "dev_val_qual_rate": round(dev_q_rate, 6),
            "min_cohort_qual_gate": MIN_COHORT_QUAL_RATE,
            "qc_by_arch_and_role": _qc_strata_summary(all_recs),
            "retained_failed_subject_ids": failed_dev_cal_ids,
            "n_fresh_trained_in_this_run": sum(
                int(r["n_fresh_trained"]) for r in rem_res
            ),
            "n_cached_reused_slots": len(insp_dev["fully_cached_records"])
            + sum(int(r["n_cached_reused"]) for r in rem_res),
            "max_concurrent_subbatch_workers_used": max_batch_w,
            "shard_worker_timeout_sec": SHARD_WORKER_TIMEOUT_SEC,
        }
        bill_pre_eval = compute_effective_c1e_spend_summary(
            ledger_path, next_stage_upper_bound_usd=eval_upper_usd
        )
        # Always persist completed dev/cal training summary BEFORE QC or pre-eval budget gate!
        dev_train_rec_path.write_text(
            json.dumps(
                {
                    "schema_version": "muat_zoo1_c1e_dev_training_receipt_v1",
                    "manifest_sha256": manifest["manifest_sha256"],
                    "sentinel_cost_screen": sentinel_receipt,
                    "training_summary": training_summary,
                    "billing_before_dev_evaluator": bill_pre_eval,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        if cal_q_rate < MIN_COHORT_QUAL_RATE or dev_q_rate < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError(
                f"Dev/Cal QC below {MIN_COHORT_QUAL_RATE}: cal={cal_q_rate:.4f}, dev={dev_q_rate:.4f} "
                f"(receipt retained at {dev_train_rec_path})"
            )

        eid_eval, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="dev_evaluator_and_paradigm_ablations",
            n_workers=1,
            timeout_sec=EVAL_WORKER_TIMEOUT_SEC,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )
        t_ev0 = time.perf_counter()
        ev_out = evaluate_c1e_dev_and_paradigm_ablations.remote()
        ev_wall = time.perf_counter() - t_ev0
        bill_post = _finalize_c1e_stage_after_return(
            ledger_path,
            eid_eval,
            [max(float(ev_out.get("gpu_elapsed_sec", 0.0)), ev_wall)],
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )

        ab_path.write_text(
            json.dumps(ev_out["paradigm_ablations_dev"], indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        full_dev = {
            "schema_version": "muat_zoo1_c1e_dev_results_v3",
            "sentinel_cost_screen": sentinel_receipt,
            "training_summary": training_summary,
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
            "provider_and_ledger_billing": bill_post,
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
    manifest = _verify_local_pinned_manifest(man_path)
    man_sha = manifest["manifest_sha256"]
    res_sha = manifest["pool_digests"]["escrow_candidate_reserve_c1e_sha256"]

    if mode == "dummy-preflight":
        eid_lint, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="dummy_preflight_cpu_ruff_and_ast",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        lint_pre = verify_c1e_runner_ruff_and_ast.remote()
        _finalize_c1e_stage_after_return(
            ledger_path,
            eid_lint,
            [float(lint_pre["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        f_sha = freeze_commit_sha or "dummy_freeze_sha"
        race_cpu_ub = _worker_batch_upper_bound_usd(
            3, DUMMY_CPU_TIMEOUT_SEC, CPU_HELPER_CONTAINER_USD_PER_HR
        )
        eid_pre, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="dummy_preflight_surrogate_gpu",
            n_workers=1,
            timeout_sec=PREFLIGHT_GPU_TIMEOUT_SEC,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
            downstream_reserve_usd=race_cpu_ub,
        )
        t_p0 = time.perf_counter()
        pre = run_c1e_surrogate_dummy_preflight.remote(
            f_sha, runner_sha, man_sha, res_sha, mod_digests
        )
        p_wall = time.perf_counter() - t_p0
        _finalize_c1e_stage_after_return(
            ledger_path,
            eid_pre,
            [max(float(pre.get("gpu_elapsed_sec", 0.0)), p_wall)],
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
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
        eid_race, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="dummy_preflight_cpu_race_and_retry",
            n_workers=3,
            timeout_sec=DUMMY_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        t_r0 = time.perf_counter()
        race_2 = list(_race_c1e_dummy_worker.map([r_payload, r_payload]))
        retry_1 = _race_c1e_dummy_worker.remote(r_payload)
        r_wall = time.perf_counter() - t_r0
        bill_after_pre = _finalize_c1e_stage_after_return(
            ledger_path,
            eid_race,
            [r_wall, r_wall, r_wall],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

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
            "paired_control_intervals_all_4_complete_arms_verified": pre[
                "paired_control_intervals_all_4_complete_arms_verified"
            ],
            "ruff_and_ast_verified": lint_pre,
            "two_container_race": race_2,
            "cached_retry": retry_1,
            "total_opens": tot_opens,
            "total_scores": tot_scores,
            "provider_and_ledger_billing": bill_after_pre,
        }
        pre_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_c1e_sealed_gen_approved:
            raise C1EGuardError("Missing --confirm-astra-c1e-sealed-gen-approved")
        sealed_subs = [
            s for s in manifest["subjects"] if s["split"] == "sealed_test"
        ]
        assert len(sealed_subs) == 240

        eid_sinsp, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="sealed_gen_cpu_cache_inspect",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        insp_s = inspect_c1e_sealed_cached_subjects.remote(sealed_subs)
        _finalize_c1e_stage_after_return(
            ledger_path,
            eid_sinsp,
            [float(insp_s["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        oneshot_upper_usd = _worker_batch_upper_bound_usd(
            1, EVAL_WORKER_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
        )
        if cold_sent_local.exists():
            s_cold = json.loads(cold_sent_local.read_text(encoding="utf-8"))
            pm_sec = float(s_cold["per_unique_model_cold_gpu_sec"])
            n_rem_s = int(insp_s["n_remaining_unique_models"])
            n_rem_s_blks = len(insp_s["uncached_block_ids"])
            rem_s_proj = round(
                (
                    n_rem_s * pm_sec
                    + n_rem_s_blks * CONTAINER_OVERHEAD_SEC
                    + 90.0
                    + CONTAINER_OVERHEAD_SEC
                )
                * (FULL_L4_CONTAINER_USD_PER_HR / 3600.0),
                6,
            )
            b_pre_s = compute_effective_c1e_spend_summary(ledger_path)
            if float(b_pre_s["effective_spent_usd"]) + rem_s_proj > HARD_C1E_CAP_USD:
                sckpt_path.write_text(
                    json.dumps(
                        {
                            "status": "PROJECTED_SEALED_COST_STOP",
                            "n_remaining_sealed_unique_models": n_rem_s,
                            "projected_remaining_sealed_plus_oneshot_usd": rem_s_proj,
                            "billing": b_pre_s,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                raise C1EGuardError(
                    f"Projected remaining sealed+oneshot spend exceeds ${HARD_C1E_CAP_USD}: {b_pre_s}"
                )

        if insp_s["pending_block_subjects"]:
            sh_res, max_s_batch_w = _run_guarded_single_block_subbatches(
                insp_s["pending_block_subjects"],
                train_c1e_sealed_shard,
                ledger_path=ledger_path,
                stage_prefix="sealed_gen",
                downstream_reserve_usd=oneshot_upper_usd,
                partial_receipt_path=sckpt_path,
                prior_digests=insp_s["fully_cached_digests"],
                prior_records=insp_s["fully_cached_records"],
            )
        else:
            sh_res = []
            max_s_batch_w = 0

        dmap = dict(insp_s["fully_cached_digests"])
        recs = list(insp_s["fully_cached_records"])
        for r in sh_res:
            dmap.update(r["digests"])
            recs.extend(r["records"])
        assert len(dmap) == 240 and len(recs) == 240
        n_eq = _assert_paired_boundary_source_digests_equal(sealed_subs, dmap)
        assert n_eq == 32
        sealed_qual_tot = sum(1 for rc in recs if rc["qualified"])
        sealed_qual_rate = round(sealed_qual_tot / 240.0, 6)

        agg_sha = _sha256_bytes(
            json.dumps(
                dmap, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("ascii")
        )
        by_strata = _qc_strata_summary(recs)
        failed_ids = sorted(
            rc["subject_id"] for rc in recs if not rc["qualified"]
        )

        bill_after = compute_effective_c1e_spend_summary(
            ledger_path, next_stage_upper_bound_usd=oneshot_upper_usd
        )
        s_rec = {
            "schema_version": "muat_zoo1_c1e_sealed_checkpoints_receipt_v2",
            "manifest_sha256": man_sha,
            "runner_script_sha256": runner_sha,
            "sealed_240_checkpoints_json_sha256": agg_sha,
            "total_slots": 240,
            "n_qualified_accumulated": sealed_qual_tot,
            "n_qualified_fresh_wave": sum(
                int(r["n_qualified_fresh_wave"]) for r in sh_res
            ),
            "sealed_qual_rate": sealed_qual_rate,
            "n_fresh_trained": sum(int(r["n_fresh_trained"]) for r in sh_res),
            "n_cached_reused": len(insp_s["fully_cached_records"])
            + sum(int(r["n_cached_reused"]) for r in sh_res),
            "max_concurrent_subbatch_workers_used": max_s_batch_w,
            "shard_worker_timeout_sec": SHARD_WORKER_TIMEOUT_SEC,
            "same_sign_byte_identical_boundary_source_pairs": n_eq,
            "qc_by_arch_and_role": by_strata,
            "retained_failed_subject_ids": failed_ids,
            "vault_mounts": 0,
            "escrow_opens": 0,
            "provider_and_ledger_billing": bill_after,
        }
        # Persist receipt BEFORE checking >=85% QC gate so results are retained on failure!
        sckpt_path.write_text(
            json.dumps(s_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if sealed_qual_rate < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError(
                f"Sealed QC {sealed_qual_rate:.4f} < {MIN_COHORT_QUAL_RATE} (receipt retained at {sckpt_path})!"
            )
        print(json.dumps(s_rec, indent=2, sort_keys=True))
        return

    if mode == "execute-oneshot":
        if not confirm_astra_c1e_oneshot_approved:
            raise C1EGuardError("Missing --confirm-astra-c1e-oneshot-approved")
        s_rec = json.loads(sckpt_path.read_text(encoding="utf-8"))
        if float(s_rec["n_qualified_accumulated"]) / 240.0 < MIN_COHORT_QUAL_RATE:
            raise C1EGuardError("Sealed cohort QC < 85%; oneshot blocked!")
        eid_1s, _ = _reserve_c1e_stage_before_launch(
            ledger_path,
            stage="sealed_oneshot_confirmatory_audit",
            n_workers=1,
            timeout_sec=EVAL_WORKER_TIMEOUT_SEC,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )
        t_1s0 = time.perf_counter()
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
        wall_1s = time.perf_counter() - t_1s0
        ev_sec_1s = float(res_1s["result"].get("evaluation_elapsed_sec", 0.0))
        bill_after_1s = _finalize_c1e_stage_after_return(
            ledger_path,
            eid_1s,
            [max(ev_sec_1s, wall_1s)],
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )
        cb_res_bytes = (
            json.dumps(res_1s["result"], indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        conf_payload = {
            **res_1s["result"],
            "guard_delivery_provenance": {
                "fresh_evaluation_executed": bool(
                    res_1s["fresh_evaluation_executed"]
                ),
                "recovered_from_durable_claim": bool(
                    res_1s["recovered_from_durable_claim"]
                ),
                "delivery_modal_app_id": str(app.app_id or ""),
                "recorded_durable_callback_result_sha256": _sha256_bytes(
                    cb_res_bytes
                ),
                "post_oneshot_provider_and_ledger_billing": bill_after_1s,
            },
        }
        _assert_pure_aggregates(conf_payload)
        conf_path.write_text(
            json.dumps(conf_payload, indent=2, sort_keys=True) + "\n",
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
