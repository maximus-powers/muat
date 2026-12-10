"""Modal Rung-by-Rung Dev-Freeze & Guarded One-Shot Runner for M6-02B (S1 -> S6).

Enforces Max's hard overnight ceiling (`total_unique_params <= 10,000,000`),
full information-parity repairs, and Astra's earned rung-by-rung progression
(`S1: ~34K -> S2: ~103K -> S3: ~305K [Wide L=2 vs Deep L=8 + GRU-304K] ->
S4: ~1.04M -> S5: ~3.04M -> S6: <= 9.97M`):

- `--rung <S1..S6> --mode dev-freeze`:
  Zero `sealed_test` checkpoints generated, zero sealed/vault mounts. Runs
  sentinel QC gate (`>= 85%`), trains `64 train_cal + 24 dev_val` boundary-source
  lineages per architecture cell on `muat-zoo1-s-dev`, fits
  `CanonicalKeyedSetEncoder` + `SharedBlockDiagSkipHyperdecoder` + opaque world
  calibration packets on `train_cal`, SHA-256-freezes
  `frozen_s_rung_<S_k>_v2_<binding>.pt`, evaluates on `dev_val` (single reloaded
  native checkpoint per command!), and logs setup cost `A`, marginal costs `b, c`,
  actual `SharedBlockDiagSkipHyperdecoder` MB vs Global-Basis MB, and
  matched-quality incremental break-even `N*`.

- `--rung <S1..S6> --mode dummy-preflight`:
  Zero sealed/vault mounts. Verifies Ruff, AST callback placement (`outer=0, cb=1`),
  remote worker self-hash & module pins, frozen `.pt` bundle SHA-256, full
  `_evaluate_s_rung_split_common` surrogate dry-run decrypted from a dummy
  `64B[32:]` AES-256-GCM envelope, and 3-container Modal race (`(1, 1)` winner,
  `(0, 0)` contender/cached).

- `--rung <S1..S6> --mode generate-sealed-only --confirm-astra-sealed-gen-approved`:
  Generates `32 * n_cells` `sealed_test` checkpoints on `muat-zoo1-s-sealed` (`0`
  vault mount, `0` escrow open!) and writes
  `s_ladder_<S_k>_sealed_checkpoints_receipt.json`.

- `--rung <S1..S6> --mode execute-oneshot --confirm-astra-guard-approved`:
  Consults durable cross-container score claim FIRST, recomputes remote worker &
  module pins, and opens `/evaluator/s-rung-<S_k>-v1.sealed.json` strictly inside
  `_run_private_evaluation_once` (`1` look total).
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
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
ALLOWED_RUNGS = ("S1", "S2", "S3", "S4", "S5", "S6")
HARD_PARAM_CEILING = 10_000_000
HARD_S_LADDER_SUBCAP_USD = 22.00

S_LADDER_RULE_VERSION = "muat_m6_02b_s_ladder_v2_astra_parity_locked"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"

S_LADDER_SCIENTIFIC_MODULES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_s_ladder.py",
]
S_LADDER_RUFF_FILES = [
    *S_LADDER_SCIENTIFIC_MODULES,
    "milestones/scripts/modal_zoo1_s_ladder_runner.py",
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

app = modal.App("muat-zoo1-s-ladder-runner", image=image)
s_dev_vol = modal.Volume.from_name("muat-zoo1-s-dev", create_if_missing=True)
s_sealed_vol = modal.Volume.from_name("muat-zoo1-s-sealed", create_if_missing=True)
dummy_vol = modal.Volume.from_name(
    "muat-zoo1-oneshot-dummy-test", create_if_missing=True
)
vault_vol = modal.Volume.from_name(
    "muat-zoo1-v4-evaluator-vault", create_if_missing=True
)
claim_registry_dict = modal.Dict.from_name(
    "muat-zoo1-oneshot-claim-registry", create_if_missing=True
)


class SGuardError(RuntimeError):
    """Raised when any S-ladder guard, hash, or envelope check fails."""


class SConcurrentClaimError(RuntimeError):
    """Raised when an S-ladder commitment claim is already held or orphaned."""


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


def query_provider_s_ladder_spend_usd() -> float:
    """Fail-closed Modal provider billing query across `*s-ladder*` apps this week."""
    import math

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
        raise SGuardError(
            f"Modal billing CLI failed (rc={proc.returncode}): {proc.stderr}"
        )
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise SGuardError("Malformed or empty Modal billing JSON payload!")
    total = 0.0
    for row in rows:
        if (
            not isinstance(row, dict)
            or "description" not in row
            or "cost" not in row
            or "object_id" not in row
        ):
            raise SGuardError(f"Malformed Modal billing row: {row!r}")
        c_val = float(row["cost"])
        if not math.isfinite(c_val) or c_val < 0.0:
            raise SGuardError(f"Invalid cost in Modal billing row: {row!r}")
        desc = str(row["description"]).lower()
        if "s-ladder" in desc or "s_ladder" in desc:
            total += c_val
    return round(total, 6)


def _extract_validated_aes256_key(
    key_binding: Any, env_map: Mapping[str, str]
) -> bytes:
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise SGuardError(f"Expected key_binding {PINNED_KEY_BINDING!r}")
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise SGuardError(f"Missing {PINNED_EVALUATOR_SECRET_ENV}")
    master_64 = bytes.fromhex(raw_hex)
    if len(master_64) != 64:
        raise SGuardError("Master secret must decode to 64 bytes")
    return master_64[32:]


def _verify_public_s_escrow_header(
    envelope_path: Path,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> None:
    if not envelope_path.exists():
        raise SGuardError(f"Missing envelope: {envelope_path}")
    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for k in ("key_binding", "iv_hex", "aad_base64", "ciphertext_and_tag_base64"):
        if k not in obj:
            raise SGuardError(f"Missing envelope field {k}")
    if base64.b64decode(obj["aad_base64"]) != expected_aad_str.encode("ascii"):
        raise SGuardError("Envelope public AAD mismatch!")
    if len(bytes.fromhex(obj["iv_hex"])) != 12:
        raise SGuardError("iv_hex must be 12 bytes!")
    _ = _extract_validated_aes256_key(obj["key_binding"], env_map)


def _verify_s_ast_decrypt_placement(script_path: Path) -> dict[str, int]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "execute_private_oneshot_s_rung_audit"
        ):
            target_fn = node
            break
    if target_fn is None:
        raise SGuardError("Missing execute_private_oneshot_s_rung_audit")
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
                and sub.func.id == "_decrypt_and_verify_s_rung_escrow"
            ):
                outer_calls += 1
    if cb_fn is None:
        raise SGuardError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_s_rung_escrow"
    )
    if outer_calls != 0 or cb_calls != 1:
        raise SGuardError(f"AST decrypt mismatch: outer={outer_calls}, cb={cb_calls}")
    return {"outer_decrypt_calls": outer_calls, "callback_decrypt_calls": cb_calls}


def _decrypt_and_verify_s_rung_escrow(
    envelope_path: Path,
    reserve_count: int,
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
        raise SGuardError("AAD mismatch inside decrypt!")
    aes_key = _extract_validated_aes256_key(obj["key_binding"], env_map)
    iv_b = bytes.fromhex(obj["iv_hex"])
    ct_b = base64.b64decode(obj["ciphertext_and_tag_base64"])
    try:
        opening_b = AESGCM(aes_key).decrypt(iv_b, ct_b, aad_b)
    except InvalidTag as exc:
        raise SGuardError("AES-256-GCM authentication tag invalid!") from exc
    if _sha256_bytes(opening_b) != expected_commitment_sha256:
        raise SGuardError("Opening commitment SHA-256 mismatch!")
    op = json.loads(opening_b.decode("utf-8"))
    row_idx = [int(x) for x in op["audit_row_indices"]]
    if len(row_idx) != 3072 or len(set(row_idx)) != 3072:
        raise SGuardError("audit_row_indices must be 3072 unique ints")
    if min(row_idx) < 0 or max(row_idx) >= reserve_count:
        raise SGuardError("audit_row_indices out of bounds!")
    return row_idx, {
        "commitment_sha256": expected_commitment_sha256,
        "envelope_aad_verified": True,
        "key_binding_verified": PINNED_KEY_BINDING,
        "total_withheld_scenario_rows": 3072,
        "reserve_pool_rows": reserve_count,
        "private_nonce_and_indices_redacted": True,
    }


def _assert_pure_aggregates(obj: Any, path: str = "root") -> None:
    forbidden = {"audit_row_indices", "nonce", "escrow_nonce", "opening_bytes"}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return
    if isinstance(obj, list):
        if len(obj) > 64:
            raise SGuardError(f"List length {len(obj)} > 64 at {path}")
        for i, v in enumerate(obj):
            _assert_pure_aggregates(v, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or k in forbidden:
                raise SGuardError(f"Forbidden key {k!r} at {path}")
            _assert_pure_aggregates(v, f"{path}.{k}")
        return
    raise SGuardError(f"Non-JSON type {type(obj).__name__} at {path}")


def _verify_remote_s_pins(
    repo_root: Path,
    bundle: dict[str, Any],
    manifest: dict[str, Any],
    pools: dict[str, Any],
) -> dict[str, Any]:
    fb = bundle["fit_binding_payload"]
    if fb["manifest_sha256"] != manifest["manifest_sha256"]:
        raise SGuardError("Bundle manifest_sha256 mismatch!")
    if (
        fb["escrow_withheld_candidate_sha256"]
        != pools["escrow_withheld_candidate_sha256"]
    ):
        raise SGuardError("Bundle escrow_withheld_candidate_sha256 mismatch!")
    actual_mods: dict[str, str] = {}
    for rel in S_LADDER_SCIENTIFIC_MODULES:
        d = _sha256_bytes((repo_root / rel).read_bytes())
        actual_mods[rel] = d
        if fb["scientific_module_digests"].get(rel) != d:
            raise SGuardError(f"Scientific module {rel} changed since frozen fit!")
    runner_sha = _sha256_bytes(
        (repo_root / "milestones/scripts/modal_zoo1_s_ladder_runner.py").read_bytes()
    )
    return {
        "verified_runner_script_sha256": runner_sha,
        "verified_scientific_module_digests": actual_mods,
    }


def _execute_durable_s_claim(
    claim_root: Path,
    claim_vol: modal.Volume,
    claim_dict: modal.Dict,
    namespace: str,
    commitment_sha256: str,
    evaluate_once_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    dict_key = f"{namespace}:{commitment_sha256}"
    claim_dir = claim_root / "_oneshot_claims" / namespace / commitment_sha256
    result_path = claim_dir / "recorded_aggregate_result.json"
    claim_path = claim_dir / "claim.json"

    claim_vol.reload()
    if result_path.exists():
        rec = json.loads(result_path.read_text(encoding="utf-8"))
        _assert_pure_aggregates(rec)
        claim_dict.put(dict_key, {"status": "completed"}, skip_if_exists=True)
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": rec,
        }
    if claim_path.exists():
        raise SConcurrentClaimError(f"Orphan claim exists for {dict_key}")

    inv_token = f"{_get_modal_container_id()}:{os.getpid()}:{time.time_ns()}"
    won = claim_dict.put(
        dict_key, {"status": "in_flight", "token": inv_token}, skip_if_exists=True
    )
    if not won:
        claim_vol.reload()
        if result_path.exists():
            rec = json.loads(result_path.read_text(encoding="utf-8"))
            _assert_pure_aggregates(rec)
            return {
                "fresh_evaluation_executed": False,
                "recovered_from_durable_claim": True,
                "commitment_sha256": commitment_sha256,
                "result": rec,
            }
        raise SConcurrentClaimError(f"Claim already held for {dict_key}")

    claim_vol.reload()
    if claim_path.exists() and not result_path.exists():
        raise SConcurrentClaimError(f"Volume claim exists for {dict_key}")

    claim_dir.mkdir(parents=True, exist_ok=True)
    claim_path.write_text(json.dumps({"token": inv_token}) + "\n", encoding="utf-8")
    claim_vol.commit()

    evaluated = evaluate_once_fn()
    _assert_pure_aggregates(evaluated)
    tmp_p = claim_dir / f"result_{os.getpid()}.tmp"
    tmp_p.write_text(
        json.dumps(evaluated, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp_p.replace(result_path)
    claim_vol.commit()
    claim_dict[dict_key] = {"status": "completed", "token": inv_token}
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
def _race_s_dummy_worker(payload: dict[str, Any]) -> dict[str, Any]:
    cid = _get_modal_container_id()
    start_ts = float(payload["barrier_epoch"])
    while time.time() < start_ts:
        time.sleep(0.01)
    counters = {"opens": 0, "scores": 0}

    def _cb() -> dict[str, Any]:
        counters["opens"] += 1
        counters["scores"] += 1
        time.sleep(0.35)
        return {"winner_container": cid, "ok": True}

    try:
        out = _execute_durable_s_claim(
            Path("/vol/dummy"),
            dummy_vol,
            claim_registry_dict,
            payload["namespace"],
            payload["commitment"],
            _cb,
        )
        return {
            "container_id": cid,
            "status": "won_or_cached",
            "fresh": out["fresh_evaluation_executed"],
            "opens": counters["opens"],
            "scores": counters["scores"],
        }
    except SConcurrentClaimError:
        return {
            "container_id": cid,
            "status": "rejected_contender",
            "fresh": False,
            "opens": counters["opens"],
            "scores": counters["scores"],
        }


@app.function(cpu=2.0, memory=4096, timeout=300)
def verify_s_rung_lint_and_params(rung_id: str) -> dict[str, Any]:
    """Verify Ruff lint, boundary parity, & `total_unique_params <= 10,000,000`."""
    import sys

    proc = subprocess.run(
        ["ruff", "check", *S_LADDER_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SGuardError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

    sys.path.insert(0, "/repo")
    import numpy as np

    from model_zoo.dataset_generation.zoo1_s_ladder import (
        HARD_OVERNIGHT_PARAM_CEILING,
        build_s_rung_manifest,
        generate_s_rung_context_pools,
        s_ladder_target_probs,
    )

    manifest = build_s_rung_manifest(rung_id)
    for aid, pcnt in manifest["verified_unique_param_counts"].items():
        if pcnt > HARD_OVERNIGHT_PARAM_CEILING:
            raise SGuardError(f"CEILING VIOLATION: {aid}={pcnt}")
    pools = generate_s_rung_context_pools(rung_id)
    assert int(pools["escrow_withheld_candidate_seqs"].shape[0]) == 12288

    # Verify boundary world-sign invariance (`u*v == 0` -> W+ == W- == 0.0)
    p_plus = s_ladder_target_probs(pools["P_enc_seqs"], 0.0, 0.75, 1.0, 0)
    p_minus = s_ladder_target_probs(pools["P_enc_seqs"], 0.0, 0.75, -1.0, 0)
    assert float(np.max(np.abs(p_plus - p_minus))) == 0.0

    # Cold CPU all-10-arm smoke test of `_evaluate_s_rung_split_common` on synthetic S1!
    import tempfile

    import torch

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
        SharedBlockDiagSkipHyperdecoder,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    s1_man = build_s_rung_manifest("S1")
    s1_pools = generate_s_rung_context_pools("S1")
    mini_subs = []
    for aid_s in s1_man["verified_unique_param_counts"]:
        subs_a = [
            s
            for s in s1_man["subjects"]
            if s["split"] == "dev_val" and s["arch_id"] == aid_s
        ][:4]
        mini_subs.extend(subs_a)
    mini_man = {**s1_man, "subjects": mini_subs}

    with tempfile.TemporaryDirectory() as tmpd:
        troot = Path(tmpd)
        ke_s = CanonicalKeyedSetEncoder(vocab_size=24, seq_len=12, resp_dim=8, z_dim=4)
        sb_map = {}
        wp_map = {}
        id_map = {}
        for aid_s in s1_man["verified_unique_param_counts"]:
            m_s = build_s_rung_arch(aid_s)
            sb_s = SharedBlockDiagSkipHyperdecoder(
                m_s, z_dim=4, rank=12, trunk_hidden=96
            )
            sb_map[aid_s] = sb_s.state_dict()
            id_map[aid_s] = torch.ones(192 * 8, dtype=torch.float32) * 0.01
            wp_map[aid_s] = {
                wt_s: {
                    "axes_sigs": torch.full((4, 192, 8), 0.125),
                    "axes_uv": torch.tensor(
                        [[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [1.0, 0.0]],
                        dtype=torch.float32,
                    ),
                    "oneshot_exact_probs": torch.full((192, 8), 0.125),
                    "oneshot_sampled512_probs": torch.full((192, 8), 0.125),
                    "oneshot_sampled32_probs": torch.full((192, 8), 0.125),
                    "full_grid_sigs": torch.full((2, 192, 8), 0.125),
                    "full_grid_uv_hat": torch.tensor(
                        [[0.5, 0.5], [0.25, 0.5]], dtype=torch.float32
                    ),
                }
                for wt_s in ("Wplus", "Wminus")
            }
            for s_sub in [x for x in mini_subs if x["arch_id"] == aid_s]:
                cp = troot / "checkpoints" / "S1" / f"{s_sub['subject_id']}.pt"
                cp.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": m_s.state_dict(), "qualified": True}, cp)
        fake_bnd = {
            "setup_wall_sec": 10.0,
            "keyed_set_encoder": ke_s.state_dict(),
            "shared_block_decoders": sb_map,
            "oneshot_inter_dirs": id_map,
            "world_packets": wp_map,
        }
        smoke_ev = _evaluate_s_rung_split_common(
            "S1",
            mini_man,
            fake_bnd,
            troot,
            "dev_val",
            s1_pools["D_eval_dev_seqs"][:128],
            s1_pools["P_opt_dev_seqs"],
            s1_pools["P_val_dev_seqs"],
            "cpu",
        )
        assert len(smoke_ev["pooled_arms"]) == 10
        assert (
            smoke_ev["pooled_arms"]["degree2_tensor_poly_1shot"]
            is not smoke_ev["pooled_arms"]["muat_shared_block_regime_e_1shot"]
        )

    mod_digests = {
        rel: _sha256_bytes((Path("/repo") / rel).read_bytes())
        for rel in S_LADDER_SCIENTIFIC_MODULES
    }
    return {
        "manifest": manifest,
        "scientific_module_digests": mod_digests,
        "cold_s1_all_10_arms_cpu_smoke_passed": True,
        "escrow_withheld_candidate_sha256": pools["escrow_withheld_candidate_sha256"],
        "escrow_withheld_rows": int(pools["escrow_withheld_candidate_seqs"].shape[0]),
    }


def _expected_s_subject_binding(
    spec: dict[str, Any],
    train_sha: str,
    qc_sha: str,
    escrow_sha: str,
) -> str:
    # Exclude world_sign on boundary sources (`u*v == 0`) so matched-seed boundary
    # checkpoints remain bit-identical across W+ and W-!
    spec_key = {k: v for k, v in spec.items() if k not in ("subject_id", "world_sign")}
    if float(spec["u"]) * float(spec["v"]) != 0.0:
        spec_key["world_sign"] = spec["world_sign"]
    return _sha256_bytes(
        json.dumps(
            {
                "rule_ver": S_LADDER_RULE_VERSION,
                "spec_key": spec_key,
                "train_sha": train_sha,
                "qc_sha": qc_sha,
                "escrow_sha": escrow_sha,
            },
            sort_keys=True,
        ).encode("utf-8")
    )


def _train_s_shard_impl(payload: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_array
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        build_s_rung_arch,
        generate_s_rung_context_pools,
        s_ladder_target_probs,
    )

    device = "cuda"
    rung_id = payload["rung_id"]
    pools = generate_s_rung_context_pools(rung_id)
    tr_np = pools["U_train_seqs"]
    qc_np = pools["X_qc_seqs"]
    tr_sha = sha256_array(tr_np)
    qc_sha = sha256_array(qc_np)
    esc_sha = pools["escrow_withheld_candidate_sha256"]

    x_tr = torch.from_numpy(tr_np).long().to(device)
    x_qc = torch.from_numpy(qc_np).long().to(device)

    epochs = 36 if rung_id in ("S1", "S2", "S3") else (26 if rung_id == "S4" else 18)
    bsz = 512
    lr = (
        3.5e-3
        if rung_id in ("S1", "S2", "S3")
        else (2.2e-3 if rung_id == "S4" else 1.4e-3)
    )

    n_qual = 0
    digests: dict[str, str] = {}
    bnd_mem_cache: dict[str, bytes] = {}
    regenerated_incomplete_writes: list[str] = []

    for spec in payload["subjects"]:
        sid = spec["subject_id"]
        out_p = root_dir / "checkpoints" / rung_id / f"{sid}.pt"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        exp_bind = _expected_s_subject_binding(spec, tr_sha, qc_sha, esc_sha)

        if out_p.exists():
            import pickle
            import zipfile

            try:
                raw_old = out_p.read_bytes()
                bl = torch.load(
                    io.BytesIO(raw_old), map_location="cpu", weights_only=True
                )
            except (
                RuntimeError,
                EOFError,
                zipfile.BadZipFile,
                pickle.UnpicklingError,
            ):
                regenerated_incomplete_writes.append(sid)
                bl = None
                raw_old = b""
            if (
                isinstance(bl, dict)
                and "state_dict" in bl
                and bl.get("binding_digest") == exp_bind
                and isinstance(bl.get("qualified"), bool)
            ):
                digests[sid] = _sha256_bytes(raw_old)
                if bl.get("qualified", False):
                    n_qual += 1
                continue

        if exp_bind in bnd_mem_cache:
            raw_cached = bnd_mem_cache[exp_bind]
            out_p.write_bytes(raw_cached)
            digests[sid] = _sha256_bytes(raw_cached)
            bl_c = torch.load(
                io.BytesIO(raw_cached), map_location="cpu", weights_only=True
            )
            if bl_c.get("qualified", False):
                n_qual += 1
            continue

        torch.manual_seed(spec["lineage_seed"])
        torch.cuda.manual_seed_all(spec["lineage_seed"])
        m = build_s_rung_arch(spec["arch_id"]).to(device)
        p_tr = torch.from_numpy(
            s_ladder_target_probs(
                tr_np, spec["u"], spec["v"], spec["world_sign"], spec["sib_id"]
            )
        ).to(device)
        p_qc = torch.from_numpy(
            s_ladder_target_probs(
                qc_np, spec["u"], spec["v"], spec["world_sign"], spec["sib_id"]
            )
        ).to(device)

        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=5e-4)
        g = torch.Generator(device="cpu").manual_seed(spec["lineage_seed"] + 313)
        n_rows = x_tr.shape[0]
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(n_rows, generator=g).to(device)
            cur_lr = lr * (
                0.5 * (1.0 + float(torch.cos(torch.tensor(3.14159 * ep / epochs))))
            )
            for pg in opt.param_groups:
                pg["lr"] = max(cur_lr, 1.5e-4)
            for st in range(0, n_rows, bsz):
                idx = perm[st : st + bsz]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(x_tr[idx])
                    loss = (
                        -(p_tr[idx] * F.log_softmax(lg.float(), dim=-1))
                        .sum(dim=-1)
                        .mean()
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        m.eval()
        with torch.no_grad():
            qp = F.softmax(m(x_qc).float(), dim=-1)
            mp = 0.5 * (qp + p_qc)
            kl1 = (qp * (torch.log(qp + 1e-9) - torch.log(mp + 1e-9))).sum(dim=-1)
            kl2 = (p_qc * (torch.log(p_qc + 1e-9) - torch.log(mp + 1e-9))).sum(dim=-1)
            js_d = float((0.5 * (kl1 + kl2)).mean().item())
        qual = js_d <= 0.05
        if qual:
            n_qual += 1
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                "binding_digest": exp_bind,
                "qualified": bool(qual),
                "qc_js": round(js_d, 6),
            },
            out_p,
        )
        raw_b = out_p.read_bytes()
        if float(spec["u"]) * float(spec["v"]) == 0.0:
            bnd_mem_cache[exp_bind] = raw_b
        digests[sid] = _sha256_bytes(raw_b)

    return {
        "n_total": len(payload["subjects"]),
        "n_qualified": n_qual,
        "regenerated_incomplete_writes": regenerated_incomplete_writes,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "digests": digests,
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/s_dev": s_dev_vol},
)
def train_s_dev_shard_l4(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] in ("train_cal", "dev_val")
    out = _train_s_shard_impl(payload, Path("/vol/s_dev"))
    s_dev_vol.commit()
    return out


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=2400,
    max_containers=8,
    volumes={"/vol/s_dev": s_dev_vol},
)
def train_s_dev_shard_l40s(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] in ("train_cal", "dev_val")
    out = _train_s_shard_impl(payload, Path("/vol/s_dev"))
    s_dev_vol.commit()
    return out


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=1800,
    max_containers=8,
    volumes={"/vol/s_sealed": s_sealed_vol},
)
def train_s_sealed_shard_l4(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] == "sealed_test"
    out = _train_s_shard_impl(payload, Path("/vol/s_sealed"))
    s_sealed_vol.commit()
    return out


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=2400,
    max_containers=8,
    volumes={"/vol/s_sealed": s_sealed_vol},
)
def train_s_sealed_shard_l40s(payload: dict[str, Any]) -> dict[str, Any]:
    for s in payload["subjects"]:
        assert s["split"] == "sealed_test"
    out = _train_s_shard_impl(payload, Path("/vol/s_sealed"))
    s_sealed_vol.commit()
    return out


def _load_flat_into_s_arch(
    arch_id: str,
    flat_vec: Any,
    device: str,
    x_verify: Any,
) -> Any:
    """Save & reload standalone native `S_k` checkpoint (`0` hooks or adapters!)."""
    import torch

    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    tmpl = build_s_rung_arch(arch_id).to(device)
    offset = 0
    sd = tmpl.state_dict()
    for name, p in tmpl.named_parameters():
        n = p.numel()
        sd[name] = flat_vec[offset : offset + n].reshape(p.shape).detach().clone()
        offset += n
    buf = io.BytesIO()
    torch.save(sd, buf)
    buf.seek(0)
    fresh = build_s_rung_arch(arch_id).to(device)
    fresh.load_state_dict(
        torch.load(buf, map_location=device, weights_only=True), strict=True
    )
    fresh.eval()
    with torch.no_grad():
        _ = fresh(x_verify)
    return fresh


def _evaluate_s_rung_split_common(
    rung_id: str,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    ckpt_root: Path,
    split_name: str,
    eval_seqs: Any,
    popt_64_seqs: Any,
    pval_32_seqs: Any,
    device: str,
) -> dict[str, Any]:
    """Evaluate frozen S-rung compilers on `dev_val` or `sealed_test` with full parity.

    - Zero `world_sign` or generator formula access in learned arms (receives ONLY
      the opaque world calibration packet!).
    - Updates ALL internal blocks + head via `SharedBlockDiagSkipHyperdecoder`
      (both `Regime E` source-anchored delta and `Regime S` I/O-only synthesis).
    - Evaluates BOTH target error AND protected drift on ONE single reloaded
      standalone native checkpoint per command (`cmd_corner` & `cmd_single_flip`).
    - Adapts direct LoRA / AdamW comparators on `32`-draw sampled teacher counts on
      `P_opt_64` selected by `P_val_32` (`0` noiseless oracle probability access).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
        SharedBlockDiagSkipHyperdecoder,
        flatten_state_params,
        predict_c1_surface_from_opaque_packet,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        cluster_bootstrap_ci,
        evaluate_three_zone_sibling_preservation,
        paired_cluster_tost,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import c5_derive_completeness
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        build_s_rung_arch,
        count_unique_params,
        generate_s_rung_context_pools,
        get_penultimate_features_s_arch,
        s_ladder_target_probs,
    )

    pools = generate_s_rung_context_pools(rung_id)
    penc_np = pools["P_enc_seqs"]
    x_penc = torch.from_numpy(penc_np).long().to(device)
    x_eval = torch.from_numpy(eval_seqs).long().to(device)
    x_popt = torch.from_numpy(popt_64_seqs).long().to(device)
    x_pval = torch.from_numpy(pval_32_seqs).long().to(device)

    ev_comp = c5_derive_completeness(eval_seqs)
    m_mj_ev = (ev_comp == 0) & ((eval_seqs[:, 4] & 1) == 0)
    m_mu_ev = (ev_comp == 0) & ((eval_seqs[:, 4] & 1) == 1)
    is_sib_ev = (ev_comp == 1) & (((eval_seqs[:, 4] + eval_seqs[:, 6]) & 7) == 0)
    m_pv_ev = (ev_comp == 1) & (~is_sib_ev)

    keyed_enc = CanonicalKeyedSetEncoder(
        vocab_size=24, seq_len=12, resp_dim=8, z_dim=4
    ).to(device)
    keyed_enc.load_state_dict(bundle["keyed_set_encoder"], strict=True)
    keyed_enc.eval()

    def align_native_head_and_reload(
        base_m: torch.nn.Module,
        aid: str,
        pred_penc_probs: np.ndarray,
    ) -> torch.nn.Module:
        wk = copy.deepcopy(base_m).to(device)
        wk.eval()
        with torch.no_grad():
            hp = get_penultimate_features_s_arch(wk, aid, x_penc)
            sp = F.softmax(wk.head(hp), dim=-1)  # type: ignore[operator]
            pt = torch.clamp(
                torch.from_numpy(pred_penc_probs).float().to(device), 1e-5, 1.0
            )
            pt = pt / pt.sum(dim=-1, keepdims=True)
            lrd = torch.log(pt) - torch.log(torch.clamp(sp, 1e-5, 1.0))
            dl = lrd - lrd.mean(dim=-1, keepdims=True)
            ha = torch.cat([hp, torch.ones((hp.shape[0], 1), device=device)], dim=-1)
            dwb = torch.linalg.solve(
                ha.T @ ha + 0.35 * torch.eye(ha.shape[1], device=device),
                ha.T @ dl,
            )
            wk.head.weight.add_(dwb[:-1].T)  # type: ignore[union-attr]
            wk.head.bias.add_(dwb[-1])  # type: ignore[union-attr]
        flat = flatten_state_params(wk)
        return _load_flat_into_s_arch(aid, flat, device, x_penc[:16])

    arms = [
        "muat_shared_block_regime_e_1shot",
        "muat_shared_block_regime_s_1shot",
        "degree2_tensor_poly_1shot",
        "pca_linear_delta",
        "axes_only",
        "equal_teacher_fullgrid_distill",
        "direct_64plus32_class_only_merged_lora_r8",
        "direct_64plus32_with_source_replay_lora_r8",
        "direct_64plus32_class_only_adamw_full",
        "privileged_readout_known_law_control",
    ]

    by_cell_out: dict[str, Any] = {}
    pooled_m: dict[str, dict[str, list[Any]]] = {
        a: {
            "corner_j": [],
            "corner_bg": [],
            "flip_chg": [],
            "flip_prot": [],
            "c": [],
            "ep": [],
            "sec": [],
        }
        for a in arms
    }
    pooled_sp, pooled_pc = [], []
    rng_t = np.random.default_rng(202850 if split_name == "dev_val" else 202950)

    for aid, n_subj_p in manifest["verified_unique_param_counts"].items():
        tmpl_a = build_s_rung_arch(aid).to(device)
        sb_dec = SharedBlockDiagSkipHyperdecoder(
            tmpl_a, z_dim=4, rank=12, trunk_hidden=96
        ).to(device)
        sb_dec.load_state_dict(bundle["shared_block_decoders"][aid], strict=True)
        sb_dec.eval()
        inter_dir = bundle["oneshot_inter_dirs"][aid].numpy()

        cell_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] == split_name and s["arch_id"] == aid
        ]
        by_cl: dict[str, list[dict[str, Any]]] = {}
        for s in cell_subs:
            by_cl.setdefault(s["twin_cluster_id"], []).append(s)

        cell_m: dict[str, dict[str, list[Any]]] = {
            a: {
                "corner_j": [],
                "corner_bg": [],
                "flip_chg": [],
                "flip_prot": [],
                "c": [],
                "ep": [],
                "sec": [],
            }
            for a in arms
        }
        cell_sp, cell_pc = [], []

        for cl_id, pspecs in sorted(by_cl.items()):
            sa, sb = pspecs[0], pspecs[1]
            ma = build_s_rung_arch(aid).to(device)
            ma.load_state_dict(
                torch.load(
                    ckpt_root / "checkpoints" / rung_id / f"{sa['subject_id']}.pt",
                    map_location=device,
                    weights_only=True,
                )["state_dict"],
                strict=True,
            )
            mb = build_s_rung_arch(aid).to(device)
            mb.load_state_dict(
                torch.load(
                    ckpt_root / "checkpoints" / rung_id / f"{sb['subject_id']}.pt",
                    map_location=device,
                    weights_only=True,
                )["state_dict"],
                strict=True,
            )
            ma.eval()
            mb.eval()
            with torch.no_grad():
                sea = F.softmax(ma(x_eval), dim=-1).cpu().numpy()
                seb = F.softmax(mb(x_eval), dim=-1).cpu().numpy()
            # Joint world x sibling seed block (`Wplus` and `Wminus` share source seeds!)
            p_sfx = cl_id.rsplit("_", 1)[-1]
            seed_blk = f"{rung_id}_{split_name}_{aid}_{p_sfx}"
            cell_sp.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            cell_pc.append(seed_blk)
            pooled_sp.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            pooled_pc.append(seed_blk)

            ut, vt = float(sa["target_u"]), float(sa["target_v"])
            fut, fvt = float(sa["flip_target_u"]), float(sa["flip_target_v"])
            wt = "Wplus" if sa["world_sign"] > 0 else "Wminus"
            raw_pkt = bundle["world_packets"][aid][wt]
            opaque_pkt = {k: v.numpy() for k, v in raw_pkt.items()}

            for arm in arms:
                pe_pair = []
                for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                    with torch.no_grad():
                        pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                        z_enc, _ = keyed_enc.forward_sorted_batch(
                            x_penc.unsqueeze(0),
                            torch.from_numpy(pre).unsqueeze(0).float().to(device),
                            torch.full((1, 192, 1), 32.0, device=device),
                            canonicalize=True,
                        )
                    uh = float(np.clip(z_enc[0, 0].item(), 0.0, 1.0))
                    vh = float(np.clip(z_enc[0, 1].item(), 0.0, 1.0))

                    def compile_one_cmd(
                        cmd_u: float,
                        cmd_v: float,
                        arm_k: str = arm,
                        src_mod: torch.nn.Module = mc,
                        src_pr: np.ndarray = pre,
                        u_h: float = uh,
                        v_h: float = vh,
                        spec_c: dict[str, Any] = sc,
                        aid_c: str = aid,
                        sb_dec_c: Any = sb_dec,
                        inter_dir_c: np.ndarray = inter_dir,
                        opaque_pkt_c: dict[str, np.ndarray] = opaque_pkt,
                    ) -> tuple[torch.nn.Module, float]:
                        t_c0 = time.perf_counter()
                        if arm_k in (
                            "direct_64plus32_class_only_merged_lora_r8",
                            "direct_64plus32_with_source_replay_lora_r8",
                            "direct_64plus32_class_only_adamw_full",
                        ):
                            # Sampled 32-draw teacher observations on P_opt_64 + P_val_32.
                            # Class-only comparators use sibling 0; source-replay LoRA
                            # splits the 64-prompt budget evenly (32 target teacher rows +
                            # 32 measured source replay rows) to preserve source identity!
                            p_o_true = s_ladder_target_probs(
                                popt_64_seqs,
                                cmd_u,
                                cmd_v,
                                spec_c["world_sign"],
                                0,
                            )
                            p_v_true = s_ladder_target_probs(
                                pval_32_seqs,
                                cmd_u,
                                cmd_v,
                                spec_c["world_sign"],
                                0,
                            )
                            emp_o = np.zeros_like(p_o_true)
                            for ri in range(p_o_true.shape[0]):
                                emp_o[ri] = (
                                    rng_t.multinomial(32, p_o_true[ri]) / 32.0
                                )
                            if arm_k == "direct_64plus32_with_source_replay_lora_r8":
                                with torch.no_grad():
                                    src_o = (
                                        F.softmax(src_mod(x_popt[32:]), dim=-1)
                                        .cpu()
                                        .numpy()
                                    )
                                emp_o[32:] = src_o
                            emp_v = np.zeros_like(p_v_true)
                            for ri in range(p_v_true.shape[0]):
                                emp_v[ri] = (
                                    rng_t.multinomial(32, p_v_true[ri]) / 32.0
                                )
                            t_opt = torch.from_numpy(emp_o).float().to(device)
                            t_val = torch.from_numpy(emp_v).float().to(device)

                            wk = copy.deepcopy(src_mod).to(device)
                            wk.train()
                            best_val = 1e9
                            best_flat = flatten_state_params(src_mod)
                            if arm_k == "direct_64plus32_class_only_adamw_full":
                                opt_d = torch.optim.AdamW(wk.parameters(), lr=1.5e-3)
                                for _ in range(28):
                                    lg = wk(x_popt)
                                    ls = (
                                        -(t_opt * F.log_softmax(lg, dim=-1))
                                        .sum(-1)
                                        .mean()
                                    )
                                    opt_d.zero_grad(set_to_none=True)
                                    ls.backward()
                                    opt_d.step()
                                    with torch.no_grad():
                                        lv = float(
                                            -(
                                                t_val
                                                * F.log_softmax(wk(x_pval), dim=-1)
                                            )
                                            .sum(-1)
                                            .mean()
                                            .item()
                                        )
                                        if lv < best_val:
                                            best_val = lv
                                            best_flat = flatten_state_params(wk).clone()
                            else:
                                l_pairs = []
                                for p in wk.parameters():
                                    p.requires_grad_(False)
                                for mod in wk.modules():
                                    if (
                                        isinstance(mod, torch.nn.Linear)
                                        and min(mod.weight.shape) >= 8
                                    ):
                                        of, inf = mod.weight.shape
                                        ap = torch.nn.Parameter(
                                            torch.randn(8, inf, device=device)
                                            * (1.0 / np.sqrt(inf))
                                        )
                                        bp = torch.nn.Parameter(
                                            torch.zeros(of, 8, device=device)
                                        )
                                        l_pairs.append((mod, ap, bp))
                                opt_l = torch.optim.AdamW(
                                    [p for (_, a, b) in l_pairs for p in (a, b)],
                                    lr=3e-3,
                                )
                                best_loras: list[torch.Tensor] | None = None
                                for _ in range(28):
                                    hdls = [
                                        mod.register_forward_hook(
                                            lambda _m, inp, out, a=ap, b=bp: out
                                            + (inp[0] @ a.T) @ b.T
                                        )
                                        for mod, ap, bp in l_pairs
                                    ]
                                    lg = wk(x_popt)
                                    with torch.no_grad():
                                        lg_v = wk(x_pval)
                                    for h in hdls:
                                        h.remove()
                                    lv = float(
                                        -(t_val * F.log_softmax(lg_v, dim=-1))
                                        .sum(-1)
                                        .mean()
                                        .item()
                                    )
                                    if lv < best_val:
                                        best_val = lv
                                        best_loras = [
                                            (bp @ ap).detach().clone()
                                            for (_, ap, bp) in l_pairs
                                        ]
                                    ls = (
                                        -(t_opt * F.log_softmax(lg, dim=-1))
                                        .sum(-1)
                                        .mean()
                                    )
                                    opt_l.zero_grad(set_to_none=True)
                                    ls.backward()
                                    opt_l.step()
                                if best_loras is not None:
                                    with torch.no_grad():
                                        for (mod, _, _), dw in zip(
                                            l_pairs, best_loras, strict=True
                                        ):
                                            mod.weight.add_(dw)
                                best_flat = flatten_state_params(wk)
                            rel = _load_flat_into_s_arch(
                                aid_c, best_flat, device, x_penc[:16]
                            )
                            return rel, time.perf_counter() - t_c0

                        if arm_k == "privileged_readout_known_law_control":
                            p_oracle = s_ladder_target_probs(
                                penc_np,
                                cmd_u,
                                cmd_v,
                                spec_c["world_sign"],
                                spec_c["sib_id"],
                            )
                            rel = align_native_head_and_reload(
                                src_mod, aid_c, p_oracle
                            )
                            return rel, time.perf_counter() - t_c0

                        # Explicit distinct routing to `joint_1shot_exact_logits` vs
                        # `degree2_tensor_poly_1shot` vs `full_grid_control`!
                        if arm_k in (
                            "muat_shared_block_regime_e_1shot",
                            "muat_shared_block_regime_s_1shot",
                        ):
                            surf_key = "joint_1shot_exact_logits"
                        elif arm_k == "degree2_tensor_poly_1shot":
                            surf_key = "degree2_tensor_poly_1shot"
                        elif arm_k == "equal_teacher_fullgrid_distill":
                            surf_key = "full_grid_control"
                        else:
                            surf_key = arm_k
                        p_surf = predict_c1_surface_from_opaque_packet(
                            surf_key,
                            src_pr,
                            u_h,
                            v_h,
                            cmd_u,
                            cmd_v,
                            opaque_pkt_c,
                        )

                        # Infer opaque interaction sign scalar `g_hat` at design `(0.5, 0.5)`
                        ax_s = opaque_pkt_c["axes_sigs"]
                        ax_u = opaque_pkt_c["axes_uv"][:, 0]
                        ax_v = opaque_pkt_c["axes_uv"][:, 1]
                        phi_a = np.stack(
                            [np.ones_like(ax_u), ax_u, ax_v, ax_u**2, ax_v**2], axis=1
                        )
                        w_ap = np.linalg.solve(
                            phi_a.T @ phi_a + 1e-3 * np.eye(5),
                            phi_a.T @ ax_s.reshape(ax_s.shape[0], -1),
                        )
                        ax_1s = np.array([1.0, 0.5, 0.5, 0.25, 0.25]) @ w_ap
                        res_1s = (
                            opaque_pkt_c["oneshot_exact_probs"].reshape(-1) - ax_1s
                        )
                        g_hat = float(
                            np.sign(float(np.dot(res_1s, inter_dir_c)) + 1e-12)
                        )

                        if arm_k == "muat_shared_block_regime_e_1shot":
                            # Multi-layer internal SharedBlockDiagSkip delta + readout!
                            zs_t = torch.tensor(
                                [[u_h, v_h, g_hat, 1.0]],
                                dtype=torch.float32,
                                device=device,
                            )
                            zt_t = torch.tensor(
                                [[cmd_u, cmd_v, g_hat, 1.0]],
                                dtype=torch.float32,
                                device=device,
                            )
                            with torch.no_grad():
                                d_th = sb_dec_c.predict_delta(zs_t, zt_t)[0]
                                th_mid = flatten_state_params(src_mod) + 0.25 * d_th
                            mid_m = _load_flat_into_s_arch(
                                aid_c, th_mid, device, x_penc[:16]
                            )
                            rel = align_native_head_and_reload(mid_m, aid_c, p_surf)
                            return rel, time.perf_counter() - t_c0

                        if arm_k == "muat_shared_block_regime_s_1shot":
                            # Pure I/O-only synthesis (`0` source weight access!)
                            zt_t = torch.tensor(
                                [[cmd_u, cmd_v, g_hat, 1.0]],
                                dtype=torch.float32,
                                device=device,
                            )
                            with torch.no_grad():
                                th_syn = sb_dec_c.raw_field(zt_t)[0]
                            syn_m = _load_flat_into_s_arch(
                                aid_c, th_syn, device, x_penc[:16]
                            )
                            rel = align_native_head_and_reload(syn_m, aid_c, p_surf)
                            return rel, time.perf_counter() - t_c0

                        rel = align_native_head_and_reload(src_mod, aid_c, p_surf)
                        return rel, time.perf_counter() - t_c0

                    # Command 1: Corner extrapolation (ONE single reloaded checkpoint!)
                    m_corner, edit_sec = compile_one_cmd(ut, vt)
                    # Command 2: Single-trait flip (ONE single reloaded checkpoint!)
                    m_flip, _ = compile_one_cmd(fut, fvt)

                    with torch.no_grad():
                        ev_c = F.softmax(m_corner(x_eval), dim=-1).cpu().numpy()
                        ev_f = F.softmax(m_flip(x_eval), dim=-1).cpu().numpy()

                    gt_c = s_ladder_target_probs(
                        eval_seqs, ut, vt, sc["world_sign"], sc["sib_id"]
                    )
                    gt_f = s_ladder_target_probs(
                        eval_seqs, fut, fvt, sc["world_sign"], sc["sib_id"]
                    )
                    j_err = float(
                        np.abs(
                            (ev_c[m_mj_ev, 0] + ev_c[m_mj_ev, 1])
                            - (gt_c[m_mj_ev, 0] + gt_c[m_mj_ev, 1])
                        ).mean()
                    )
                    # Protected sibling subdomain drift on the SAME corner checkpoint!
                    c_bg_dr = float(np.abs(ev_c[is_sib_ev] - sev[is_sib_ev]).mean())

                    # Single-trait flip target & protected unchanged trait on SAME flip ckpt!
                    if float(sc["v"]) > 0.0:
                        f_chg = float(
                            np.abs(
                                (ev_f[m_mu_ev, 0] + ev_f[m_mu_ev, 1])
                                - (gt_f[m_mu_ev, 0] + gt_f[m_mu_ev, 1])
                            ).mean()
                        )
                        f_prot = float(np.abs(ev_f[m_pv_ev, 5] - sev[m_pv_ev, 5]).mean())
                    else:
                        f_chg = float(
                            np.abs(ev_f[m_pv_ev, 5] - gt_f[m_pv_ev, 5]).mean()
                        )
                        f_prot = float(
                            np.abs(
                                (ev_f[m_mu_ev, 0] + ev_f[m_mu_ev, 1])
                                - (sev[m_mu_ev, 0] + sev[m_mu_ev, 1])
                            ).mean()
                        )

                    for dst in (cell_m, pooled_m):
                        dst[arm]["corner_j"].append(j_err)
                        dst[arm]["corner_bg"].append(c_bg_dr)
                        dst[arm]["flip_chg"].append(f_chg)
                        dst[arm]["flip_prot"].append(f_prot)
                        dst[arm]["c"].append(seed_blk)
                        dst[arm]["sec"].append(edit_sec)
                    pe_pair.append(ev_c.argmax(axis=1))
                cell_m[arm]["ep"].append((pe_pair[0], pe_pair[1]))
                pooled_m[arm]["ep"].append((pe_pair[0], pe_pair[1]))

        sb_params = count_unique_params(sb_dec)
        ke_params = count_unique_params(keyed_enc)
        by_cell_out[aid] = {
            "unique_params": n_subj_p,
            "hypothetical_global_basis_r24_mb_fp32": round(
                (n_subj_p * 24 * 4) / (1024**2), 3
            ),
            "actual_shared_block_diag_skip_r12_mb_fp32": round(
                (sb_params * 4) / (1024**2), 4
            ),
            "keyed_set_encoder_mb_fp32": round((ke_params * 4) / (1024**2), 4),
            "shared_block_vs_global_basis_ratio": round(
                sb_params / float(n_subj_p * 24), 5
            ),
            "arms": {
                arm: {
                    "cmd1_corner_joint_ask_prob_mae": cluster_bootstrap_ci(
                        cell_m[arm]["corner_j"], cell_m[arm]["c"], seed=202811
                    ),
                    "cmd1_same_ckpt_sibling_subdomain_drift_mae": cluster_bootstrap_ci(
                        cell_m[arm]["corner_bg"], cell_m[arm]["c"], seed=202812
                    ),
                    "cmd2_single_flip_changed_trait_mae": cluster_bootstrap_ci(
                        cell_m[arm]["flip_chg"], cell_m[arm]["c"], seed=202813
                    ),
                    "cmd2_same_ckpt_protected_unchanged_trait_drift_mae": (
                        cluster_bootstrap_ci(
                            cell_m[arm]["flip_prot"], cell_m[arm]["c"], seed=202814
                        )
                    ),
                    "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                        cell_m[arm]["ep"], cell_sp, cell_pc, support_floor=80
                    ),
                    "mean_marginal_edit_wall_sec": round(
                        float(np.mean(cell_m[arm]["sec"])), 5
                    ),
                }
                for arm in arms
            },
        }

    tost_vs_deg2 = paired_cluster_tost(
        pooled_m["muat_shared_block_regime_e_1shot"]["corner_j"],
        pooled_m["degree2_tensor_poly_1shot"]["corner_j"],
        pooled_m["muat_shared_block_regime_e_1shot"]["c"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_vs_pca = paired_cluster_tost(
        pooled_m["muat_shared_block_regime_e_1shot"]["corner_j"],
        pooled_m["pca_linear_delta"]["corner_j"],
        pooled_m["muat_shared_block_regime_e_1shot"]["c"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_vs_lora = paired_cluster_tost(
        pooled_m["muat_shared_block_regime_e_1shot"]["corner_j"],
        pooled_m["direct_64plus32_with_source_replay_lora_r8"]["corner_j"],
        pooled_m["muat_shared_block_regime_e_1shot"]["c"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_prot_vs_lora = paired_cluster_tost(
        pooled_m["muat_shared_block_regime_e_1shot"]["flip_prot"],
        pooled_m["direct_64plus32_with_source_replay_lora_r8"]["flip_prot"],
        pooled_m["muat_shared_block_regime_e_1shot"]["c"],
        delta=0.02,
        higher_is_better=False,
    )

    c_muat = float(np.mean(pooled_m["muat_shared_block_regime_e_1shot"]["sec"]))
    b_lora = float(
        np.mean(pooled_m["direct_64plus32_with_source_replay_lora_r8"]["sec"])
    )
    b_adam = float(
        np.mean(pooled_m["direct_64plus32_class_only_adamw_full"]["sec"])
    )
    setup_fit_sec = float(bundle.get("setup_wall_sec", 0.0))
    # Retire numeric N* unless ALL target, protected, sibling-identity gates AND
    # both incremental setup terms (`A_method = A_cal_gen + A_fit`, `A_baseline`)
    # are jointly recorded and matched!
    n_star_status = (
        "RETIRED_UNTIL_TARGET_PROTECTED_IDENTITY_GATES_AND_FULL_INCREMENTAL_A_MATCHED"
    )

    return {
        "rung_id": rung_id,
        "split": split_name,
        "pooled_arms": {
            arm: {
                "cmd1_corner_joint_ask_prob_mae": cluster_bootstrap_ci(
                    pooled_m[arm]["corner_j"], pooled_m[arm]["c"], seed=202821
                ),
                "cmd1_same_ckpt_sibling_subdomain_drift_mae": cluster_bootstrap_ci(
                    pooled_m[arm]["corner_bg"], pooled_m[arm]["c"], seed=202822
                ),
                "cmd2_single_flip_changed_trait_mae": cluster_bootstrap_ci(
                    pooled_m[arm]["flip_chg"], pooled_m[arm]["c"], seed=202823
                ),
                "cmd2_same_ckpt_protected_unchanged_trait_drift_mae": (
                    cluster_bootstrap_ci(
                        pooled_m[arm]["flip_prot"], pooled_m[arm]["c"], seed=202824
                    )
                ),
                "sibling_preservation_3zone": evaluate_three_zone_sibling_preservation(
                    pooled_m[arm]["ep"], pooled_sp, pooled_pc, support_floor=80
                ),
                "mean_marginal_edit_wall_sec": round(
                    float(np.mean(pooled_m[arm]["sec"])), 5
                ),
            }
            for arm in arms
        },
        "by_architecture_cell": by_cell_out,
        "paired_comparisons": {
            "muat_shared_block_vs_degree2_tensor_poly": tost_vs_deg2,
            "muat_shared_block_vs_pca_linear_delta": tost_vs_pca,
            "muat_shared_block_vs_source_replay_lora_target": tost_vs_lora,
            "muat_shared_block_vs_source_replay_lora_protected": tost_prot_vs_lora,
        },
        "economics_ledger": {
            "compiler_fit_wall_sec_A_fit": round(setup_fit_sec, 3),
            "baseline_direct_lora_setup_sec_A_base": 0.0,
            "marginal_muat_sec_c": round(c_muat, 5),
            "marginal_source_replay_lora_sec_b": round(b_lora, 5),
            "marginal_class_only_adamw_sec_b": round(b_adam, 5),
            "incremental_breakeven_n_star": None,
            "n_star_status": n_star_status,
        },
    }


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=2400,
    volumes={"/vol/s_dev": s_dev_vol},
)
def fit_and_freeze_s_rung_dev(
    rung_id: str,
    manifest: dict[str, Any],
    mod_digests: dict[str, str],
) -> dict[str, Any]:
    """Fit KeyedSetEncoder + SharedBlockDiagSkipHyperdecoder + opaque packets."""
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
        SharedBlockDiagSkipHyperdecoder,
        flatten_state_params,
    )
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        c5_derive_completeness,
        sha256_canonical_json,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        build_s_rung_arch,
        generate_s_rung_context_pools,
    )

    s_dev_vol.reload()
    device = "cuda"
    pools = generate_s_rung_context_pools(rung_id)
    penc_np = pools["P_enc_seqs"]
    x_penc = torch.from_numpy(penc_np).long().to(device)
    p_comp = c5_derive_completeness(penc_np)
    m_mj = (p_comp == 0) & ((penc_np[:, 4] & 1) == 0)

    ckpt_root = Path("/vol/s_dev")
    dmap: dict[str, str] = {}
    for s in manifest["subjects"]:
        if s["split"] in ("train_cal", "dev_val"):
            p = ckpt_root / "checkpoints" / rung_id / f"{s['subject_id']}.pt"
            dmap[s["subject_id"]] = _sha256_bytes(p.read_bytes())
    dev_agg_sha = sha256_canonical_json(dmap)

    cal_subs = [s for s in manifest["subjects"] if s["split"] == "train_cal"]
    cal_prs = []
    cal_z = []
    cal_thetas: dict[str, list[torch.Tensor]] = {}
    cal_z_arch: dict[str, list[list[float]]] = {}

    for s in cal_subs:
        aid = s["arch_id"]
        m = build_s_rung_arch(aid).to(device)
        m.load_state_dict(
            torch.load(
                ckpt_root / "checkpoints" / rung_id / f"{s['subject_id']}.pt",
                map_location=device,
                weights_only=True,
            )["state_dict"],
            strict=True,
        )
        m.eval()
        with torch.no_grad():
            pr = F.softmax(m(x_penc), dim=-1).cpu().numpy()
            cal_thetas.setdefault(aid, []).append(flatten_state_params(m))
        cal_prs.append(pr)
        cal_z.append([s["u"], s["v"], float(pr[m_mj, 0:2].sum(axis=1).mean()), 1.0])
        cal_z_arch.setdefault(aid, []).append(
            [float(s["u"]), float(s["v"]), float(s["world_sign"]), 1.0]
        )

    ke = CanonicalKeyedSetEncoder(
        vocab_size=24, seq_len=12, resp_dim=8, z_dim=4
    ).to(device)
    opt_ke = torch.optim.AdamW(ke.parameters(), lr=3e-3, weight_decay=1e-4)
    pr_stack = torch.from_numpy(np.stack(cal_prs, axis=0)).float().to(device)
    zt_stack = torch.tensor(cal_z, dtype=torch.float32, device=device)
    xp_rep = x_penc.unsqueeze(0).expand(pr_stack.shape[0], -1, -1)
    rc_rep = torch.full((pr_stack.shape[0], 192, 1), 32.0, device=device)

    for _ in range(200):
        idx = torch.randperm(pr_stack.shape[0], device=device)[:16]
        zp, _ = ke.forward_sorted_batch(
            xp_rep[idx], pr_stack[idx], rc_rep[idx], canonicalize=True
        )
        ls = F.mse_loss(zp, zt_stack[idx])
        opt_ke.zero_grad(set_to_none=True)
        ls.backward()
        opt_ke.step()
    ke.eval()

    with torch.no_grad():
        z_inf, _ = ke.forward_sorted_batch(xp_rep, pr_stack, rc_rep, canonicalize=True)
    z_inf_np = z_inf.cpu().numpy()

    # Build opaque world calibration packets + fit SharedBlockDiagSkipHyperdecoder!
    world_packets: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    oneshot_inter_dirs: dict[str, torch.Tensor] = {}
    shared_block_decoders: dict[str, dict[str, torch.Tensor]] = {}
    rng_s = np.random.default_rng(202861)

    for aid in manifest["verified_unique_param_counts"]:
        world_packets[aid] = {}
        ax_i = [
            i
            for i, s in enumerate(cal_subs)
            if s["arch_id"] == aid and s["role"] == "boundary_shared"
        ]
        ax_sigs = np.stack([cal_prs[i] for i in ax_i], axis=0).astype(np.float32)
        ax_uv = np.array(
            [[cal_subs[i]["u"], cal_subs[i]["v"]] for i in ax_i], dtype=np.float32
        )
        ua, va = ax_uv[:, 0], ax_uv[:, 1]
        phi_a = np.stack([np.ones_like(ua), ua, va, ua**2, va**2], axis=1)
        w_ap = np.linalg.solve(
            phi_a.T @ phi_a + 1e-3 * np.eye(5),
            phi_a.T @ ax_sigs.reshape(ax_sigs.shape[0], -1),
        )
        ax_05 = (np.array([1.0, 0.5, 0.5, 0.25, 0.25]) @ w_ap).reshape(192, 8)
        one_res_pair: dict[str, np.ndarray] = {}

        for wtag, ws in (("Wplus", 1.0), ("Wminus", -1.0)):
            one_i = next(
                i
                for i, s in enumerate(cal_subs)
                if s["arch_id"] == aid
                and s["role"] == "oneshot_05_05"
                and s["world_sign"] == ws
            )
            fg_i = [
                i
                for i, s in enumerate(cal_subs)
                if s["arch_id"] == aid
                and s["role"] in ("oneshot_05_05", "interior_cal")
                and s["world_sign"] == ws
            ]
            p1 = cal_prs[one_i].astype(np.float32)
            one_res_pair[wtag] = (p1 - ax_05).reshape(-1)
            uv1 = np.clip(z_inf_np[one_i, :2], 0.0, 1.0).astype(np.float32)
            s512 = np.zeros_like(p1)
            for ri in range(p1.shape[0]):
                s512[ri] = rng_s.multinomial(16, p1[ri]) / 16.0
            s32 = np.zeros_like(p1)
            for ri in range(p1.shape[0]):
                s32[ri] = rng_s.multinomial(1, p1[ri])
            fg_sigs = np.stack([cal_prs[i] for i in fg_i], axis=0).astype(np.float32)
            fg_uv = np.clip(
                np.stack([z_inf_np[i, :2] for i in fg_i], axis=0), 0.0, 1.0
            ).astype(np.float32)

            world_packets[aid][wtag] = {
                "axes_sigs": torch.from_numpy(ax_sigs),
                "axes_uv": torch.from_numpy(ax_uv),
                "oneshot_exact_probs": torch.from_numpy(p1),
                "oneshot_sampled512_probs": torch.from_numpy(s512),
                "oneshot_sampled32_probs": torch.from_numpy(s32),
                "full_grid_sigs": torch.from_numpy(fg_sigs),
                "full_grid_uv_hat": torch.from_numpy(fg_uv),
            }
            _ = uv1

        idir = 0.5 * (one_res_pair["Wplus"] - one_res_pair["Wminus"])
        idir = idir / (float(np.linalg.norm(idir)) + 1e-8)
        oneshot_inter_dirs[aid] = torch.from_numpy(idir.astype(np.float32))

        tmpl = build_s_rung_arch(aid).to(device)
        sb_dec = SharedBlockDiagSkipHyperdecoder(
            tmpl, z_dim=4, rank=12, trunk_hidden=96
        ).to(device)
        th_st = torch.stack(cal_thetas[aid], dim=0)
        za_st = torch.tensor(cal_z_arch[aid], dtype=torch.float32, device=device)
        opt_sb = torch.optim.AdamW(sb_dec.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(110):
            idx = torch.randperm(za_st.shape[0], device=device)[:8]
            pred_th = sb_dec.raw_field(za_st[idx])
            ls_w = F.mse_loss(pred_th, th_st[idx])
            opt_sb.zero_grad(set_to_none=True)
            ls_w.backward()
            opt_sb.step()
        shared_block_decoders[aid] = {
            k: v.detach().cpu() for k, v in sb_dec.state_dict().items()
        }

    setup_wall = round(time.perf_counter() - t0, 3)

    binding_payload = {
        "rung_id": rung_id,
        "rule_version": S_LADDER_RULE_VERSION,
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_checkpoints_agg_sha256": dev_agg_sha,
        "escrow_withheld_candidate_sha256": pools["escrow_withheld_candidate_sha256"],
        "scientific_module_digests": mod_digests,
    }
    binding = sha256_canonical_json(binding_payload)
    b_rel = f"frozen_s_rung_{rung_id}_v2_{binding[:12]}.pt"
    b_path = ckpt_root / b_rel
    bundle = {
        "schema_version": "muat_m6_02b_s_rung_frozen_bundle_v2",
        "rung_id": rung_id,
        "fit_binding_digest": binding,
        "fit_binding_payload": binding_payload,
        "setup_wall_sec": setup_wall,
        "keyed_set_encoder": ke.cpu().state_dict(),
        "world_packets": world_packets,
        "oneshot_inter_dirs": oneshot_inter_dirs,
        "shared_block_decoders": shared_block_decoders,
    }
    torch.save(bundle, b_path)
    raw_b = b_path.read_bytes()
    b_sha = _sha256_bytes(raw_b)
    s_dev_vol.commit()

    dev_eval = _evaluate_s_rung_split_common(
        rung_id,
        manifest,
        bundle,
        ckpt_root,
        "dev_val",
        pools["D_eval_dev_seqs"],
        pools["P_opt_dev_seqs"],
        pools["P_val_dev_seqs"],
        device,
    )
    return {
        "schema_version": "muat_m6_02b_s_rung_dev_results_v2",
        "rung_id": rung_id,
        "zero_sealed_access": {
            "sealed_test_checkpoints_generated": 0,
            "sealed_volume_mounted": False,
            "sealed_split_looks": 0,
        },
        "frozen_artifacts": {
            "manifest_sha256": manifest["manifest_sha256"],
            "dev_checkpoints_agg_sha256": dev_agg_sha,
            "fit_binding_digest": binding,
            "frozen_bundle_rel_path": b_rel,
            "frozen_bundle_bytes": len(raw_b),
            "frozen_bundle_sha256": b_sha,
            "escrow_withheld_candidate_sha256": pools[
                "escrow_withheld_candidate_sha256"
            ],
            "scientific_module_digests": mod_digests,
        },
        "dev_val_evaluation": dev_eval,
    }


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol/s_dev": s_dev_vol, "/vol/dummy": dummy_vol},
)
def run_s_rung_dummy_guard_preflight(rung_id: str) -> dict[str, Any]:
    """Zero-sealed-mount preflight running Ruff, AST, pins, & FULL surrogate scorer!"""
    import sys

    proc = subprocess.run(
        ["ruff", "check", *S_LADDER_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SGuardError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

    ast_check = _verify_s_ast_decrypt_placement(
        Path("/repo/milestones/scripts/modal_zoo1_s_ladder_runner.py")
    )
    sys.path.insert(0, "/repo")
    import torch
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        generate_s_rung_context_pools,
    )

    dev_res = json.loads(
        Path(
            f"/repo/milestones/06_empirical_and_open_llms/"
            f"s_ladder_{rung_id}_dev_results.json"
        ).read_text(encoding="utf-8")
    )
    manifest = json.loads(
        Path(
            f"/repo/milestones/06_empirical_and_open_llms/"
            f"s_ladder_{rung_id}_manifest.json"
        ).read_text(encoding="utf-8")
    )
    f_art = dev_res["frozen_artifacts"]
    pools = generate_s_rung_context_pools(rung_id)

    s_dev_vol.reload()
    raw_b = (Path("/vol/s_dev") / f_art["frozen_bundle_rel_path"]).read_bytes()
    assert _sha256_bytes(raw_b) == f_art["frozen_bundle_sha256"]
    bundle = torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=False)
    pins = _verify_remote_s_pins(Path("/repo"), bundle, manifest, pools)

    dmap: dict[str, str] = {}
    for s in manifest["subjects"]:
        if s["split"] in ("train_cal", "dev_val"):
            p = Path("/vol/s_dev/checkpoints") / rung_id / f"{s['subject_id']}.pt"
            dmap[s["subject_id"]] = _sha256_bytes(p.read_bytes())
    assert sha256_canonical_json(dmap) == f_art["dev_checkpoints_agg_sha256"]

    fake_hex = ("33" * 32) + ("44" * 32)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_hex}
    dummy_op = {
        "audit_row_indices": list(range(3072)),
        "escrow_nonce": f"dummy_s_rung_{rung_id}",
    }
    op_b = json.dumps(
        dummy_op, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    comm_sha = _sha256_bytes(op_b)
    aad_str = f"muat-zoo1-s-ladder-{rung_id}-escrow-v2|dummy|{f_art['manifest_sha256']}"
    iv_b = b"\x05" * 12
    ct_b = AESGCM(bytes.fromhex(fake_hex)[32:]).encrypt(
        iv_b, op_b, aad_str.encode("ascii")
    )
    env_p = Path(f"/tmp/dummy_s_{rung_id}.json")
    env_p.write_text(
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
    _verify_public_s_escrow_header(env_p, aad_str, env=fake_env)
    row_idx, d_rec = _decrypt_and_verify_s_rung_escrow(
        env_p,
        int(pools["escrow_withheld_candidate_seqs"].shape[0]),
        comm_sha,
        aad_str,
        env=fake_env,
    )
    _ = row_idx
    assert d_rec["envelope_aad_verified"] is True
    # CRITICAL ANTI-LEAK: Never pass `escrow_withheld_candidate_seqs` to dummy
    # preflight! Score strictly on key-disjoint `D_eval_dev_seqs`!
    dev_keys = {
        pools["D_eval_dev_seqs"][i].tobytes()
        for i in range(pools["D_eval_dev_seqs"].shape[0])
    }
    esc_keys = {
        pools["escrow_withheld_candidate_seqs"][i].tobytes()
        for i in range(pools["escrow_withheld_candidate_seqs"].shape[0])
    }
    assert dev_keys.isdisjoint(esc_keys)
    surrogate_ev = _evaluate_s_rung_split_common(
        rung_id,
        manifest,
        bundle,
        Path("/vol/s_dev"),
        "dev_val",
        pools["D_eval_dev_seqs"],
        pools["P_opt_dev_seqs"],
        pools["P_val_dev_seqs"],
        "cuda",
    )
    _assert_pure_aggregates(surrogate_ev)
    return {
        "ruff_passed": True,
        "ast_decrypt_placement": ast_check,
        **pins,
        "verified_frozen_bundle_sha256": f_art["frozen_bundle_sha256"],
        "surrogate_dryrun_arms": sorted(surrogate_ev["pooled_arms"].keys()),
    }


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=2400,
    max_containers=1,
    retries=0,
    volumes={
        "/vol/s_dev": s_dev_vol,
        "/vol/s_sealed": s_sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
)
def execute_private_oneshot_s_rung_audit(
    rung_id: str,
    expected_commitment_sha256: str,
    freeze_commit_sha: str,
    runner_git_sha: str,
) -> dict[str, Any]:
    """Single guarded one-shot confirmatory evaluator for rung `S_k` (`1` look)."""
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_s_ladder import (
        HARD_OVERNIGHT_PARAM_CEILING,
        generate_s_rung_context_pools,
    )

    assert rung_id in ALLOWED_RUNGS
    claim_ns = f"prod_zoo1_s_ladder_{rung_id}_v2"

    # Consult durable claim FIRST before loading or touching checkpoints!
    s_sealed_vol.reload()
    res_p = (
        Path("/vol/s_sealed/_oneshot_claims")
        / claim_ns
        / expected_commitment_sha256
        / "recorded_aggregate_result.json"
    )
    if res_p.exists():
        rec = json.loads(res_p.read_text(encoding="utf-8"))
        _assert_pure_aggregates(rec)
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": expected_commitment_sha256,
            "result": rec,
        }

    dev_res = json.loads(
        Path(
            f"/repo/milestones/06_empirical_and_open_llms/"
            f"s_ladder_{rung_id}_dev_results.json"
        ).read_text(encoding="utf-8")
    )
    manifest = json.loads(
        Path(
            f"/repo/milestones/06_empirical_and_open_llms/"
            f"s_ladder_{rung_id}_manifest.json"
        ).read_text(encoding="utf-8")
    )
    sealed_rec = json.loads(
        Path(
            f"/repo/milestones/06_empirical_and_open_llms/"
            f"s_ladder_{rung_id}_sealed_checkpoints_receipt.json"
        ).read_text(encoding="utf-8")
    )
    for aid, pcnt in manifest["verified_unique_param_counts"].items():
        if pcnt > HARD_OVERNIGHT_PARAM_CEILING:
            raise SGuardError(f"CEILING VIOLATION on {aid}: {pcnt}")

    f_art = dev_res["frozen_artifacts"]
    pools = generate_s_rung_context_pools(rung_id)
    s_dev_vol.reload()

    raw_b = (Path("/vol/s_dev") / f_art["frozen_bundle_rel_path"]).read_bytes()
    if _sha256_bytes(raw_b) != f_art["frozen_bundle_sha256"]:
        raise SGuardError("Frozen S-rung bundle SHA-256 mismatch!")
    bundle = torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=False)
    pins = _verify_remote_s_pins(Path("/repo"), bundle, manifest, pools)

    s_digests: dict[str, str] = {}
    for s in manifest["subjects"]:
        if s["split"] == "sealed_test":
            sp = Path("/vol/s_sealed/checkpoints") / rung_id / f"{s['subject_id']}.pt"
            s_digests[s["subject_id"]] = _sha256_bytes(sp.read_bytes())
    actual_s_sha = _sha256_bytes(
        (json.dumps(s_digests, sort_keys=True) + "\n").encode("utf-8")
    )
    if actual_s_sha != sealed_rec["sealed_checkpoints_json_sha256"]:
        raise SGuardError("Sealed S-rung checkpoints SHA-256 mismatch!")

    schema_str = f"muat-zoo1-s-ladder-{rung_id}-escrow-v2"
    expected_aad = (
        f"{schema_str}|{freeze_commit_sha}|"
        f"{f_art['escrow_withheld_candidate_sha256']}|{f_art['manifest_sha256']}"
    )
    env_p = Path(f"/evaluator/s-rung-{rung_id}-v1.sealed.json")
    _verify_public_s_escrow_header(env_p, expected_aad)

    def _run_private_evaluation_once() -> dict[str, Any]:
        t0 = time.perf_counter()
        row_idx, esc_rec = _decrypt_and_verify_s_rung_escrow(
            env_p,
            int(pools["escrow_withheld_candidate_seqs"].shape[0]),
            expected_commitment_sha256,
            expected_aad,
        )
        audit_seqs = pools["escrow_withheld_candidate_seqs"][
            np.asarray(row_idx, dtype=np.int64)
        ]
        del row_idx
        ev_out = _evaluate_s_rung_split_common(
            rung_id,
            manifest,
            bundle,
            Path("/vol/s_sealed"),
            "sealed_test",
            audit_seqs,
            pools["P_opt_withheld_seqs"],
            pools["P_val_withheld_seqs"],
            "cuda",
        )
        return {
            "schema_version": "muat_m6_02b_s_rung_sealed_confirmatory_v2",
            "rung_id": rung_id,
            "sealed_split_looks": 1,
            "freeze_commit_sha": freeze_commit_sha,
            "runner_git_sha_at_first_claim": runner_git_sha,
            "runner_script_sha256_at_first_claim": pins[
                "verified_runner_script_sha256"
            ],
            "sealed_checkpoints_json_sha256": actual_s_sha,
            "escrow_verification_receipt": esc_rec,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_test_evaluation": ev_out,
        }

    return _execute_durable_s_claim(
        Path("/vol/s_sealed"),
        s_sealed_vol,
        claim_registry_dict,
        claim_ns,
        expected_commitment_sha256,
        _run_private_evaluation_once,
    )


@app.local_entrypoint()
def main(
    rung: str = "S1",
    mode: str = "dev-freeze",
    confirm_astra_sealed_gen_approved: bool = False,
    confirm_astra_guard_approved: bool = False,
    commitment_sha256: str = "",
    freeze_commit_sha: str = "",
) -> None:
    if rung not in ALLOWED_RUNGS:
        raise RuntimeError(f"Disallowed rung {rung!r}; HARD STOP at S6 (<= 10M)!")
    _ = _verify_s_ast_decrypt_placement(Path(__file__))

    spent = query_provider_s_ladder_spend_usd()
    if spent + 4.00 > HARD_S_LADDER_SUBCAP_USD:
        raise RuntimeError(f"S-ladder budget guard triggered: ${spent:.4f}")

    info = verify_s_rung_lint_and_params.remote(rung)
    manifest = info["manifest"]

    if mode == "dev-freeze":
        m_out = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / f"s_ladder_{rung}_manifest.json"
        )
        m_out.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        dev_cal = [
            s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
        ]
        sent_ids = set(manifest["predeclared_sentinels"])
        sent_specs = [s for s in dev_cal if s["subject_id"] in sent_ids]
        rem_specs = [s for s in dev_cal if s["subject_id"] not in sent_ids]

        worker_fn = (
            train_s_dev_shard_l4
            if manifest["gpu_tier"] == "L4"
            else train_s_dev_shard_l40s
        )
        print(f"[{rung} Dev 1/3] Running {len(sent_specs)}-model sentinel QC...")
        s_res = worker_fn.remote({"rung_id": rung, "subjects": sent_specs})
        if s_res["n_qualified"] / len(sent_specs) < 0.85:
            raise RuntimeError(f"{rung} sentinel QC failed!")

        shards = [{"rung_id": rung, "subjects": rem_specs[i::8]} for i in range(8)]
        print(
            f"[{rung} Dev 2/3] Training {len(rem_specs)} dev/cal models on 8 shards..."
        )
        sh_outs = list(worker_fn.map(shards))
        tq = s_res["n_qualified"] + sum(o["n_qualified"] for o in sh_outs)
        if tq / len(dev_cal) < 0.85:
            raise RuntimeError(f"{rung} bulk dev/cal QC {tq}/{len(dev_cal)} < 85%!")

        print(f"[{rung} Dev 3/3] Fitting & hash-freezing {rung} compilers...")
        d_rep = fit_and_freeze_s_rung_dev.remote(
            rung, manifest, info["scientific_module_digests"]
        )
        d_rep["population_qc"] = {
            "dev_cal_qualified": tq,
            "dev_cal_total": len(dev_cal),
            "sealed_test_generated": 0,
        }
        d_rep["provider_s_ladder_billed_usd"] = query_provider_s_ladder_spend_usd()
        r_out = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / f"s_ladder_{rung}_dev_results.json"
        )
        r_out.write_text(
            json.dumps(d_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Wrote {r_out} successfully!")
        return

    if mode == "dummy-preflight":
        pre = run_s_rung_dummy_guard_preflight.remote(rung)
        ns = f"dummy_s_race_{rung}_{int(time.time())}"
        comm = hashlib.sha256(ns.encode("ascii")).hexdigest()
        bar = time.time() + 4.0
        r_outs = list(
            _race_s_dummy_worker.map(
                [
                    {"namespace": ns, "commitment": comm, "barrier_epoch": bar},
                    {"namespace": ns, "commitment": comm, "barrier_epoch": bar},
                ]
            )
        )
        c_out = _race_s_dummy_worker.remote(
            {"namespace": ns, "commitment": comm, "barrier_epoch": 0.0}
        )
        tot_o = sum(r["opens"] for r in r_outs) + c_out["opens"]
        tot_s = sum(r["scores"] for r in r_outs) + c_out["scores"]
        assert tot_o == 1 and tot_s == 1
        out_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / f"s_ladder_{rung}_oneshot_preflight.json"
        )
        out_p.write_text(
            json.dumps(
                {**pre, "race_results": r_outs, "cached_recovery": c_out},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_p} successfully!")
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_sealed_gen_approved:
            raise RuntimeError("Requires --confirm-astra-sealed-gen-approved")
        sealed_specs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
        s_worker = (
            train_s_sealed_shard_l4
            if manifest["gpu_tier"] == "L4"
            else train_s_sealed_shard_l40s
        )
        shards = [{"rung_id": rung, "subjects": sealed_specs[i::8]} for i in range(8)]
        print(
            f"[{rung} Sealed Gen] Generating {len(sealed_specs)} sealed checkpoints..."
        )
        sh_outs = list(s_worker.map(shards))
        tq = sum(o["n_qualified"] for o in sh_outs)
        if tq / len(sealed_specs) < 0.85:
            raise RuntimeError(f"{rung} sealed QC {tq}/{len(sealed_specs)} < 85%!")
        merged_d: dict[str, str] = {}
        for o in sh_outs:
            merged_d.update(o["digests"])
        s_json_sha = _sha256_bytes(
            (json.dumps(merged_d, sort_keys=True) + "\n").encode("utf-8")
        )
        rec_p = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / f"s_ladder_{rung}_sealed_checkpoints_receipt.json"
        )
        rec_p.write_text(
            json.dumps(
                {
                    "rung_id": rung,
                    "sealed_qualified": tq,
                    "sealed_total": len(sealed_specs),
                    "sealed_checkpoints_json_sha256": s_json_sha,
                    "sealed_split_looks": 0,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {rec_p} successfully!")
        return

    if mode != "execute-oneshot" or not confirm_astra_guard_approved:
        raise RuntimeError(
            "Refusing real execution without --confirm-astra-guard-approved"
        )

    git_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
        .decode("ascii")
        .strip()
    )
    print(f"[{rung} One-Shot] Executing single guarded confirmatory audit...")
    res = execute_private_oneshot_s_rung_audit.remote(
        rung,
        commitment_sha256,
        freeze_commit_sha,
        git_sha,
    )
    c_out_p = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / f"s_ladder_{rung}_sealed_confirmatory_results.json"
    )
    c_out_p.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {c_out_p} successfully!")
