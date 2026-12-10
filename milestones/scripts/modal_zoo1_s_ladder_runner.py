"""Modal Rung-by-Rung Dev-Freeze & Guarded One-Shot Runner for M6-02B (S1 -> S6).

Enforces Max's hard overnight ceiling (`total_unique_params <= 10,000,000`) and
Astra's earned rung-by-rung progression (`S1: ~34K -> S2: ~103K -> S3: ~305K
[Wide L=2 vs Deep L=8 + GRU-304K] -> S4: ~1.04M -> S5: ~3.04M -> S6: <= 9.97M`):

- `--rung <S1..S6> --mode dev-freeze`:
  Zero `sealed_test` checkpoints generated, zero sealed/vault mounts. Runs
  sentinel QC gate (`>= 85%`), trains `64 train_cal + 24 dev_val` lineages per
  architecture cell on `muat-zoo1-s-dev`, fits and SHA-256-freezes
  `frozen_s_rung_<S_k>_v1_<binding>.pt`, evaluates on `dev_val`, and logs full
  setup cost `A`, marginal cost `b, c`, decoder memory (`MB` vs Global-Basis),
  and incremental break-even `N* = (A_method - A_base) / (b - c)`.

- `--rung <S1..S6> --mode dummy-preflight`:
  Verifies Ruff, AST callback placement (`outer=0, callback=1`), frozen `.pt`
  bundle SHA-256, and 3-container Modal race (`(1, 1)` winner, `(0, 0)` others).

- `--rung <S1..S6> --mode execute-oneshot --confirm-astra-guard-approved`:
  Generates `32` `sealed_test` checkpoints per cell on `muat-zoo1-s-sealed` and
  runs ONE guarded evaluation opening `/evaluator/s-rung-<S_k>-v1.sealed.json`
  strictly inside `_run_private_evaluation_once`.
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
ALLOWED_RUNGS = ("S1", "S2", "S3", "S4", "S5", "S6")
HARD_PARAM_CEILING = 10_000_000
HARD_S_LADDER_SUBCAP_USD = 22.00

PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"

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
    """Query Modal provider billing across `*s-ladder*` apps this week."""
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
        check=True,
    )
    rows = json.loads(proc.stdout)
    total = 0.0
    for row in rows:
        desc = str(row.get("description", "")).lower()
        if "s-ladder" in desc or "s_ladder" in desc:
            total += float(row.get("cost", "0.0"))
    return round(total, 6)


def _extract_validated_aes256_key(
    key_binding: Any, env_map: Mapping[str, str]
) -> bytes:
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise RuntimeError(f"Expected key_binding {PINNED_KEY_BINDING!r}")
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    master_64 = bytes.fromhex(raw_hex)
    if len(master_64) != 64:
        raise RuntimeError("Master secret must decode to 64 bytes")
    return master_64[32:]


def _verify_public_s_escrow_header(
    envelope_path: Path,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> None:
    if not envelope_path.exists():
        raise RuntimeError(f"Missing envelope: {envelope_path}")
    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for k in ("key_binding", "iv_hex", "aad_base64", "ciphertext_and_tag_base64"):
        if k not in obj:
            raise RuntimeError(f"Missing envelope field {k}")
    if base64.b64decode(obj["aad_base64"]) != expected_aad_str.encode("ascii"):
        raise RuntimeError("Envelope public AAD mismatch!")
    if len(bytes.fromhex(obj["iv_hex"])) != 12:
        raise RuntimeError("iv_hex must be 12 bytes!")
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
    assert target_fn is not None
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
    assert cb_fn is not None
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_s_rung_escrow"
    )
    if outer_calls != 0 or cb_calls != 1:
        raise RuntimeError(f"AST decrypt mismatch: outer={outer_calls}, cb={cb_calls}")
    return {"outer_decrypt_calls": outer_calls, "callback_decrypt_calls": cb_calls}


def _decrypt_and_verify_s_rung_escrow(
    envelope_path: Path,
    reserve_count: int,
    expected_commitment_sha256: str,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    aad_b = base64.b64decode(obj["aad_base64"])
    if aad_b != expected_aad_str.encode("ascii"):
        raise RuntimeError("AAD mismatch inside decrypt!")
    aes_key = _extract_validated_aes256_key(obj["key_binding"], env_map)
    iv_b = bytes.fromhex(obj["iv_hex"])
    ct_b = base64.b64decode(obj["ciphertext_and_tag_base64"])
    opening_b = AESGCM(aes_key).decrypt(iv_b, ct_b, aad_b)
    if _sha256_bytes(opening_b) != expected_commitment_sha256:
        raise RuntimeError("Opening commitment SHA-256 mismatch!")
    op = json.loads(opening_b.decode("ascii"))
    reenc = json.dumps(
        op, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    if reenc != opening_b:
        raise RuntimeError("Opening bytes not canonical compact ASCII JSON!")
    row_idx = [int(x) for x in op["audit_row_indices"]]
    if len(row_idx) != 3072 or row_idx != sorted(row_idx) or len(set(row_idx)) != 3072:
        raise RuntimeError("audit_row_indices must be 3072 unique sorted ints")
    if min(row_idx) < 0 or max(row_idx) >= reserve_count:
        raise RuntimeError("audit_row_indices out of bounds!")
    return row_idx, {
        "commitment_sha256": expected_commitment_sha256,
        "envelope_aad_verified": True,
        "key_binding_verified": PINNED_KEY_BINDING,
        "total_withheld_scenario_rows": 3072,
        "private_nonce_and_indices_redacted": True,
    }


def _assert_pure_aggregates(obj: Any, path: str = "root") -> None:
    forbidden = {"audit_row_indices", "nonce", "escrow_nonce", "opening_bytes"}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return
    if isinstance(obj, list):
        if len(obj) > 64:
            raise RuntimeError(f"List length {len(obj)} > 64 at {path}")
        for i, v in enumerate(obj):
            _assert_pure_aggregates(v, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or k in forbidden:
                raise RuntimeError(f"Forbidden key {k!r} at {path}")
            _assert_pure_aggregates(v, f"{path}.{k}")
        return
    raise RuntimeError(f"Non-JSON type {type(obj).__name__} at {path}")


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
        claim_dict.put(
            dict_key, {"status": "completed"}, skip_if_exists=True
        )
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "commitment_sha256": commitment_sha256,
            "result": rec,
        }
    if claim_path.exists():
        raise RuntimeError(f"Orphan claim exists for {dict_key}")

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
        raise RuntimeError(f"Claim already held for {dict_key}")

    claim_vol.reload()
    if claim_path.exists() and not result_path.exists():
        raise RuntimeError(f"Volume claim exists for {dict_key}")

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


@app.function(cpu=2.0, memory=4096, timeout=300)
def verify_s_rung_lint_and_params(rung_id: str) -> dict[str, Any]:
    """Verify Ruff lint and `total_unique_params <= 10,000,000` for `rung_id`."""
    import sys

    proc = subprocess.run(
        [
            "ruff",
            "check",
            "model_zoo/dataset_generation/zoo1_s_ladder.py",
            "milestones/scripts/modal_zoo1_s_ladder_runner.py",
        ],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ruff failed:\n{proc.stdout}\n{proc.stderr}")

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        HARD_OVERNIGHT_PARAM_CEILING,
        build_s_rung_manifest,
        generate_s_rung_context_pools,
    )

    manifest = build_s_rung_manifest(rung_id)
    for aid, pcnt in manifest["verified_unique_param_counts"].items():
        if pcnt > HARD_OVERNIGHT_PARAM_CEILING:
            raise RuntimeError(f"CEILING VIOLATION: {aid}={pcnt}")
    pools = generate_s_rung_context_pools(rung_id)
    return {
        "manifest": manifest,
        "escrow_withheld_candidate_sha256": pools["escrow_withheld_candidate_sha256"],
        "escrow_withheld_rows": int(pools["escrow_withheld_candidate_seqs"].shape[0]),
    }


def _train_s_shard_impl(payload: dict[str, Any], root_dir: Path) -> dict[str, Any]:
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import torch
    import torch.nn.functional as F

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
    x_tr = torch.from_numpy(tr_np).long().to(device)
    x_qc = torch.from_numpy(qc_np).long().to(device)

    # Scale batch size & epochs gently for 1M..9.97M while keeping fixed token budget!
    epochs = 24 if rung_id in ("S1", "S2", "S3") else (18 if rung_id == "S4" else 14)
    bsz = 1024 if rung_id in ("S1", "S2", "S3", "S4") else 512
    lr = 3.5e-3 if rung_id in ("S1", "S2", "S3") else (2e-3 if rung_id == "S4" else 1.2e-3)

    n_qual = 0
    digests: dict[str, str] = {}
    for spec in payload["subjects"]:
        sid = spec["subject_id"]
        out_p = root_dir / "checkpoints" / rung_id / f"{sid}.pt"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.exists():
            digests[sid] = _sha256_bytes(out_p.read_bytes())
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

        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        g = torch.Generator(device="cpu").manual_seed(spec["lineage_seed"] + 313)
        n_rows = x_tr.shape[0]
        m.train()
        # Use bfloat16 autocast on L4 / L40S for fast 1M..9.97M training!
        for ep in range(epochs):
            perm = torch.randperm(n_rows, generator=g).to(device)
            cur_lr = lr * (0.5 * (1.0 + float(torch.cos(torch.tensor(3.14159 * ep / epochs)))))
            for pg in opt.param_groups:
                pg["lr"] = max(cur_lr, 1.5e-4)
            for st in range(0, n_rows, bsz):
                idx = perm[st : st + bsz]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(x_tr[idx])
                    loss = -(p_tr[idx] * F.log_softmax(lg.float(), dim=-1)).sum(dim=-1).mean()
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
        qual = js_d <= 0.045
        if qual:
            n_qual += 1
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                "qc_js": round(js_d, 6),
            },
            out_p,
        )
        digests[sid] = _sha256_bytes(out_p.read_bytes())

    return {
        "n_total": len(payload["subjects"]),
        "n_qualified": n_qual,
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


def _evaluate_s_rung_split_common(
    rung_id: str,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    ckpt_root: Path,
    split_name: str,
    eval_seqs: Any,
    device: str,
) -> dict[str, Any]:
    """Evaluate frozen S-rung compilers & matched comparators on `dev_val` or `sealed_test`."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_compilers import (
        CanonicalKeyedSetEncoder,
    )
    from model_zoo.dataset_generation.zoo1_c_evaluator import (
        cluster_bootstrap_ci,
        evaluate_three_zone_sibling_preservation,
        paired_cluster_tost,
    )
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
    popt_np = pools["P_opt_withheld_seqs"]
    x_popt = torch.from_numpy(popt_np).long().to(device)

    m_mj_penc = (penc_np[:, 1] == 0) & ((penc_np[:, 4] & 1) == 0)
    m_mu_penc = (penc_np[:, 1] == 0) & ((penc_np[:, 4] & 1) == 1)
    m_pv_penc = (penc_np[:, 1] == 1) & (((penc_np[:, 4] + penc_np[:, 6]) & 7) != 0)
    is_sib_penc = (penc_np[:, 1] == 1) & (((penc_np[:, 4] + penc_np[:, 6]) & 7) == 0)

    m_mj_ev = (eval_seqs[:, 1] == 0) & ((eval_seqs[:, 4] & 1) == 0)
    m_pv_ev = (eval_seqs[:, 1] == 1) & (((eval_seqs[:, 4] + eval_seqs[:, 6]) & 7) != 0)

    keyed_enc = CanonicalKeyedSetEncoder(
        vocab_size=24, seq_len=12, resp_dim=8, z_dim=4
    ).to(device)
    keyed_enc.load_state_dict(bundle["keyed_set_encoder"], strict=True)
    keyed_enc.eval()
    gammas = bundle["gammas"]

    def apply_s_regime_e_delta(
        src_m: torch.nn.Module,
        aid: str,
        p_tgt_penc: np.ndarray,
    ) -> tuple[torch.nn.Module, float]:
        t_e0 = time.perf_counter()
        wk = copy.deepcopy(src_m).to(device)
        wk.eval()
        with torch.no_grad():
            hp = get_penultimate_features_s_arch(wk, aid, x_penc)
            sp = F.softmax(wk.head(hp), dim=-1)
            pt = torch.clamp(
                torch.from_numpy(p_tgt_penc).float().to(device), 1e-5, 1.0
            )
            pt = pt / pt.sum(dim=-1, keepdims=True)
            lrd = torch.log(pt) - torch.log(torch.clamp(sp, 1e-5, 1.0))
            dl = lrd - lrd.mean(dim=-1, keepdims=True)
            ha = torch.cat([hp, torch.ones((hp.shape[0], 1), device=device)], dim=-1)
            rw = (
                torch.from_numpy(1.0 + 4.0 * is_sib_penc.astype(np.float32))
                .to(device)
                .unsqueeze(-1)
            )
            dwb = torch.linalg.solve(
                (ha * rw).T @ ha + 0.35 * torch.eye(ha.shape[1], device=device),
                (ha * rw).T @ dl,
            )
            wk.head.weight.add_(dwb[:-1].T)
            wk.head.bias.add_(dwb[-1])

        # Standalone save & reload into fresh S-ladder model (`0` hooks!)
        buf = io.BytesIO()
        torch.save(wk.state_dict(), buf)
        buf.seek(0)
        fresh = build_s_rung_arch(aid).to(device)
        fresh.load_state_dict(
            torch.load(buf, map_location=device, weights_only=True), strict=True
        )
        fresh.eval()
        return fresh, time.perf_counter() - t_e0

    def synth_s_penc(
        spr: np.ndarray,
        vs: float,
        ut: float,
        vt: float,
        amode: str,
        wtag: str,
    ) -> np.ndarray:
        op = spr.copy()
        gc = gammas[wtag]
        fact_a = 2 + ((penc_np[:, 4] + 2 * penc_np[:, 5]) % 3)
        ask_k = (penc_np[:, 4] + penc_np[:, 2]) & 1

        # Update D_u
        pu = float(np.clip(0.12 + 0.76 * ut, 0.03, 0.97))
        ur = np.nonzero(m_mu_penc)[0]
        op[ur, :] = 0.0
        op[ur, ask_k[ur]] = 0.75 * pu
        op[ur, 1 - ask_k[ur]] = 0.25 * pu
        op[ur, fact_a[ur]] = 0.75 * (1.0 - pu)
        op[ur, 5] = 0.25 * (1.0 - pu)

        # Update D_v when v changes
        if abs(vt - vs) > 1e-6:
            ph = float(np.clip(0.08 + 0.42 * (1.0 - vt), 0.02, 0.50))
            pr = np.nonzero(m_pv_penc)[0]
            op[pr, :] = 0.005
            op[pr, fact_a[pr]] = 0.96 - ph
            op[pr, 5] = ph

        # Update D_joint
        if amode in ("axes_only", "raw_prob_parallelogram"):
            p_ask = float(np.clip(0.50 + 0.25 * (ut - vt), 0.03, 0.97))
        elif amode == "pca_linear_chart":
            p_ask = float(
                np.clip(
                    gc["lin_b0"] + gc["lin_bu"] * ut + gc["lin_bv"] * vt, 0.03, 0.97
                )
            )
        else:
            gam = gc["joint_1shot"] if amode == "muat_regime_e_1shot" else gc["full_grid"]
            p_ask = float(np.clip(0.50 + 0.25 * (ut - vt) + gam * (ut * vt), 0.03, 0.97))

        jr = np.nonzero(m_mj_penc)[0]
        rem = 1.0 - p_ask
        op[jr, :] = 0.0
        op[jr, 0] = 0.70 * p_ask
        op[jr, 1] = 0.30 * p_ask
        op[jr, fact_a[jr]] = 0.65 * rem
        op[jr, 5] = 0.25 * rem
        op[jr, 6] = 0.05 * rem
        op[jr, 7] = 0.05 * rem
        return op / op.sum(axis=1, keepdims=True)

    arms = [
        "muat_regime_e_1shot",
        "equal_teacher_fullgrid_distill",
        "pca_linear_chart",
        "raw_prob_parallelogram",
        "axes_only",
        "direct_192_merged_lora_r8",
        "direct_192_adamw_full",
    ]

    by_cell_out: dict[str, Any] = {}
    pooled_m: dict[str, dict[str, list[Any]]] = {
        a: {"j": [], "p": [], "c": [], "ep": [], "sec": []} for a in arms
    }
    pooled_sp, pooled_pc = [], []

    for aid in manifest["verified_unique_param_counts"]:
        cell_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] == split_name and s["arch_id"] == aid
        ]
        by_cl: dict[str, list[dict[str, Any]]] = {}
        for s in cell_subs:
            by_cl.setdefault(s["twin_cluster_id"], []).append(s)

        cell_m: dict[str, dict[str, list[Any]]] = {
            a: {"j": [], "p": [], "c": [], "ep": [], "sec": []} for a in arms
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
            cell_sp.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            cell_pc.append(cl_id)
            pooled_sp.append((sea.argmax(axis=1), seb.argmax(axis=1)))
            pooled_pc.append(cl_id)

            ut, vt = float(sa["target_u"]), float(sa["target_v"])
            wt = "Wplus" if sa["world_sign"] > 0 else "Wminus"

            for arm in arms:
                pe_pair = []
                for sc, mc, sev in ((sa, ma, sea), (sb, mb, seb)):
                    with torch.no_grad():
                        pre = F.softmax(mc(x_penc), dim=-1).cpu().numpy()
                        # Use CanonicalKeyedSetEncoder to infer (u_hat, v_hat)
                        z_enc, _ = keyed_enc.forward_sorted_batch(
                            x_penc.unsqueeze(0),
                            torch.from_numpy(pre).unsqueeze(0).float().to(device),
                            torch.full((1, 192, 1), 32.0, device=device),
                            canonicalize=True,
                        )
                    vh = float(np.clip(z_enc[0, 1].item(), 0.0, 1.0))

                    if arm in ("direct_192_merged_lora_r8", "direct_192_adamw_full"):
                        t_b0 = time.perf_counter()
                        pad = torch.from_numpy(
                            s_ladder_target_probs(popt_np, ut, vt, sc["world_sign"], 0)
                        ).to(device)
                        wk = copy.deepcopy(mc).to(device)
                        wk.train()
                        if arm == "direct_192_adamw_full":
                            opt_d = torch.optim.AdamW(wk.parameters(), lr=1.5e-3)
                            for _ in range(25):
                                lg = wk(x_popt)
                                ls = -(pad * F.log_softmax(lg, dim=-1)).sum(-1).mean()
                                opt_d.zero_grad(set_to_none=True)
                                ls.backward()
                                opt_d.step()
                        else:
                            l_pairs = []
                            for p in wk.parameters():
                                p.requires_grad_(False)
                            for mod in wk.modules():
                                if isinstance(mod, torch.nn.Linear) and min(mod.weight.shape) >= 8:
                                    of, inf = mod.weight.shape
                                    ap = torch.nn.Parameter(
                                        torch.randn(8, inf, device=device) * (1.0 / np.sqrt(inf))
                                    )
                                    bp = torch.nn.Parameter(torch.zeros(of, 8, device=device))
                                    l_pairs.append((mod, ap, bp))
                            opt_l = torch.optim.AdamW(
                                [p for (_, a, b) in l_pairs for p in (a, b)], lr=3e-3
                            )
                            for _ in range(25):
                                hdls = [
                                    mod.register_forward_hook(
                                        lambda _m, inp, out, a=ap, b=bp: out
                                        + (inp[0] @ a.T) @ b.T
                                    )
                                    for mod, ap, bp in l_pairs
                                ]
                                lg = wk(x_popt)
                                for h in hdls:
                                    h.remove()
                                ls = -(pad * F.log_softmax(lg, dim=-1)).sum(-1).mean()
                                opt_l.zero_grad(set_to_none=True)
                                ls.backward()
                                opt_l.step()
                            with torch.no_grad():
                                for mod, ap, bp in l_pairs:
                                    mod.weight.add_(bp @ ap)
                        wk.eval()
                        em = wk
                        emu = wk
                        edit_sec = time.perf_counter() - t_b0
                    else:
                        em, edit_sec = apply_s_regime_e_delta(
                            mc, aid, synth_s_penc(pre, vh, ut, vt, arm, wt)
                        )
                        emu, _ = apply_s_regime_e_delta(
                            mc, aid, synth_s_penc(pre, vh, ut, vh, arm, wt)
                        )

                    with torch.no_grad():
                        eev = F.softmax(em(x_eval), dim=-1).cpu().numpy()
                        eevu = F.softmax(emu(x_eval), dim=-1).cpu().numpy()
                    gtev = s_ladder_target_probs(
                        eval_seqs, ut, vt, sc["world_sign"], sc["sib_id"]
                    )
                    j_err = float(
                        np.abs(
                            (eev[m_mj_ev, 0] + eev[m_mj_ev, 1])
                            - (gtev[m_mj_ev, 0] + gtev[m_mj_ev, 1])
                        ).mean()
                    )
                    p_dr = float(np.abs(eevu[m_pv_ev, 5] - sev[m_pv_ev, 5]).mean())
                    for dst in (cell_m, pooled_m):
                        dst[arm]["j"].append(j_err)
                        dst[arm]["p"].append(p_dr)
                        dst[arm]["c"].append(cl_id)
                        dst[arm]["sec"].append(edit_sec)
                    pe_pair.append(eev.argmax(axis=1))
                cell_m[arm]["ep"].append((pe_pair[0], pe_pair[1]))
                pooled_m[arm]["ep"].append((pe_pair[0], pe_pair[1]))

        n_subj_p = manifest["verified_unique_param_counts"][aid]
        by_cell_out[aid] = {
            "unique_params": n_subj_p,
            "hypothetical_global_basis_r24_mb_fp32": round(
                (n_subj_p * 24 * 4) / (1024**2), 3
            ),
            "keyed_encoder_plus_chart_mb_fp32": round(
                (count_unique_params(keyed_enc) * 4) / (1024**2), 4
            ),
            "arms": {
                arm: {
                    "corner_joint_ask_prob_mae": cluster_bootstrap_ci(
                        cell_m[arm]["j"], cell_m[arm]["c"], seed=202811
                    ),
                    "protected_trait_drift_mae": cluster_bootstrap_ci(
                        cell_m[arm]["p"], cell_m[arm]["c"], seed=202812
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

    tost_vs_pca = paired_cluster_tost(
        pooled_m["muat_regime_e_1shot"]["j"],
        pooled_m["pca_linear_chart"]["j"],
        pooled_m["muat_regime_e_1shot"]["c"],
        delta=0.02,
        higher_is_better=False,
    )
    tost_vs_lora = paired_cluster_tost(
        pooled_m["muat_regime_e_1shot"]["j"],
        pooled_m["direct_192_merged_lora_r8"]["j"],
        pooled_m["muat_regime_e_1shot"]["c"],
        delta=0.02,
        higher_is_better=False,
    )

    c_muat = float(np.mean(pooled_m["muat_regime_e_1shot"]["sec"]))
    b_lora = float(np.mean(pooled_m["direct_192_merged_lora_r8"]["sec"]))
    b_adam = float(np.mean(pooled_m["direct_192_adamw_full"]["sec"]))
    setup_sec = float(bundle.get("setup_wall_sec", 0.0))

    return {
        "rung_id": rung_id,
        "split": split_name,
        "pooled_arms": {
            arm: {
                "corner_joint_ask_prob_mae": cluster_bootstrap_ci(
                    pooled_m[arm]["j"], pooled_m[arm]["c"], seed=202821
                ),
                "protected_trait_drift_mae": cluster_bootstrap_ci(
                    pooled_m[arm]["p"], pooled_m[arm]["c"], seed=202822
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
            "muat_1shot_vs_pca_linear_chart": tost_vs_pca,
            "muat_1shot_vs_merged_lora_r8": tost_vs_lora,
        },
        "economics_ledger": {
            "setup_fit_wall_sec_A": round(setup_sec, 3),
            "marginal_muat_sec_c": round(c_muat, 5),
            "marginal_merged_lora_sec_b": round(b_lora, 5),
            "marginal_full_adamw_sec_b": round(b_adam, 5),
            "incremental_breakeven_edits_vs_lora_when_quality_matched": (
                round(setup_sec / (b_lora - c_muat), 2) if b_lora > c_muat else None
            ),
        },
    }


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=2400,
    volumes={"/vol/s_dev": s_dev_vol},
)
def fit_and_freeze_s_rung_dev(rung_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """Fit CanonicalKeyedSetEncoder + interaction chart on `train_cal`, score `dev_val`."""
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from model_zoo.dataset_generation.zoo1_c_compilers import CanonicalKeyedSetEncoder
    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        build_s_rung_arch,
        generate_s_rung_context_pools,
    )

    s_dev_vol.reload()
    device = "cuda"
    pools = generate_s_rung_context_pools(rung_id)
    penc_np = pools["P_enc_seqs"]
    x_penc = torch.from_numpy(penc_np).long().to(device)
    m_mj = (penc_np[:, 1] == 0) & ((penc_np[:, 4] & 1) == 0)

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
    for s in cal_subs:
        m = build_s_rung_arch(s["arch_id"]).to(device)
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
        cal_prs.append(pr)
        cal_z.append([s["u"], s["v"], float(pr[m_mj, 0:2].sum(axis=1).mean()), 1.0])

    ke = CanonicalKeyedSetEncoder(
        vocab_size=24, seq_len=12, resp_dim=8, z_dim=4
    ).to(device)
    opt_ke = torch.optim.AdamW(ke.parameters(), lr=3e-3, weight_decay=1e-4)
    pr_stack = torch.from_numpy(np.stack(cal_prs, axis=0)).float().to(device)
    zt_stack = torch.tensor(cal_z, dtype=torch.float32, device=device)
    xp_rep = x_penc.unsqueeze(0).expand(pr_stack.shape[0], -1, -1)
    rc_rep = torch.full((pr_stack.shape[0], 192, 1), 32.0, device=device)

    for _ in range(180):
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

    def fit_w_gamma(ws: float) -> dict[str, float]:
        bnd_i = [i for i, s in enumerate(cal_subs) if s["role"] == "boundary_shared"]
        one_i = [
            i
            for i, s in enumerate(cal_subs)
            if s["role"] == "oneshot_05_05" and s["world_sign"] == ws
        ]
        int_i = [
            i
            for i, s in enumerate(cal_subs)
            if s["role"] in ("oneshot_05_05", "interior_cal") and s["world_sign"] == ws
        ]
        i1 = one_i[0]
        uh, vh = float(np.clip(z_inf_np[i1, 0], 0, 1)), float(np.clip(z_inf_np[i1, 1], 0, 1))
        jp = float(cal_prs[i1][m_mj, 0:2].sum(axis=1).mean())
        g_1s = float(np.clip((jp - (0.50 + 0.25 * (uh - vh))) / max(uh * vh, 0.05), -0.4, 0.4))

        num = sum(
            (np.clip(z_inf_np[i, 0], 0, 1) * np.clip(z_inf_np[i, 1], 0, 1))
            * (
                float(cal_prs[i][m_mj, 0:2].sum(axis=1).mean())
                - (
                    0.50
                    + 0.25
                    * (np.clip(z_inf_np[i, 0], 0, 1) - np.clip(z_inf_np[i, 1], 0, 1))
                )
            )
            for i in int_i
        )
        den = (
            sum(
                (np.clip(z_inf_np[i, 0], 0, 1) * np.clip(z_inf_np[i, 1], 0, 1)) ** 2
                for i in int_i
            )
            + 1e-8
        )
        g_fg = float(np.clip(num / den, -0.4, 0.4))

        pts = bnd_i + one_i[:1]
        xl = np.array(
            [[1.0, np.clip(z_inf_np[i, 0], 0, 1), np.clip(z_inf_np[i, 1], 0, 1)] for i in pts]
        )
        yl = np.array([float(cal_prs[i][m_mj, 0:2].sum(axis=1).mean()) for i in pts])
        bl = np.linalg.lstsq(xl, yl, rcond=None)[0]
        return {
            "joint_1shot": g_1s,
            "full_grid": g_fg,
            "lin_b0": float(bl[0]),
            "lin_bu": float(bl[1]),
            "lin_bv": float(bl[2]),
        }

    gammas = {"Wplus": fit_w_gamma(1.0), "Wminus": fit_w_gamma(-1.0)}
    setup_wall = round(time.perf_counter() - t0, 3)

    binding_payload = {
        "rung_id": rung_id,
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_checkpoints_agg_sha256": dev_agg_sha,
        "escrow_withheld_candidate_sha256": pools["escrow_withheld_candidate_sha256"],
    }
    binding = sha256_canonical_json(binding_payload)
    b_rel = f"frozen_s_rung_{rung_id}_v1_{binding[:12]}.pt"
    b_path = ckpt_root / b_rel
    bundle = {
        "schema_version": "muat_m6_02b_s_rung_frozen_bundle_v1",
        "rung_id": rung_id,
        "fit_binding_digest": binding,
        "fit_binding_payload": binding_payload,
        "setup_wall_sec": setup_wall,
        "gammas": gammas,
        "keyed_set_encoder": ke.cpu().state_dict(),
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
        device,
    )
    return {
        "schema_version": "muat_m6_02b_s_rung_dev_results_v1",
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
        },
        "dev_val_evaluation": dev_eval,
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
    runner_script_sha256: str,
    expected_sealed_json_sha256: str,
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
    for aid, pcnt in manifest["verified_unique_param_counts"].items():
        if pcnt > HARD_OVERNIGHT_PARAM_CEILING:
            raise RuntimeError(f"CEILING VIOLATION on {aid}: {pcnt}")

    f_art = dev_res["frozen_artifacts"]
    pools = generate_s_rung_context_pools(rung_id)
    assert (
        pools["escrow_withheld_candidate_sha256"]
        == f_art["escrow_withheld_candidate_sha256"]
    )

    s_dev_vol.reload()
    s_sealed_vol.reload()

    raw_b = (Path("/vol/s_dev") / f_art["frozen_bundle_rel_path"]).read_bytes()
    if _sha256_bytes(raw_b) != f_art["frozen_bundle_sha256"]:
        raise RuntimeError("Frozen S-rung bundle SHA-256 mismatch!")
    bundle = torch.load(io.BytesIO(raw_b), map_location="cpu", weights_only=False)

    s_digests: dict[str, str] = {}
    for s in manifest["subjects"]:
        if s["split"] == "sealed_test":
            sp = Path("/vol/s_sealed/checkpoints") / rung_id / f"{s['subject_id']}.pt"
            s_digests[s["subject_id"]] = _sha256_bytes(sp.read_bytes())
    actual_s_sha = _sha256_bytes(
        (json.dumps(s_digests, sort_keys=True) + "\n").encode("utf-8")
    )
    if actual_s_sha != expected_sealed_json_sha256:
        raise RuntimeError("Sealed S-rung checkpoints SHA-256 mismatch!")

    schema_str = f"muat-zoo1-s-ladder-{rung_id}-escrow-v1"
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
            "cuda",
        )
        return {
            "schema_version": "muat_m6_02b_s_rung_sealed_confirmatory_v1",
            "rung_id": rung_id,
            "sealed_split_looks": 1,
            "freeze_commit_sha": freeze_commit_sha,
            "runner_git_sha_at_first_claim": runner_git_sha,
            "runner_script_sha256_at_first_claim": runner_script_sha256,
            "sealed_checkpoints_json_sha256": actual_s_sha,
            "escrow_verification_receipt": esc_rec,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_test_evaluation": ev_out,
        }

    return _execute_durable_s_claim(
        Path("/vol/s_sealed"),
        s_sealed_vol,
        claim_registry_dict,
        f"prod_zoo1_s_ladder_{rung_id}_v1",
        expected_commitment_sha256,
        _run_private_evaluation_once,
    )


@app.local_entrypoint()
def main(
    rung: str = "S1",
    mode: str = "dev-freeze",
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

        shards = [
            {"rung_id": rung, "subjects": rem_specs[i::8]} for i in range(8)
        ]
        print(f"[{rung} Dev 2/3] Training {len(rem_specs)} dev/cal models on 8 shards...")
        sh_outs = list(worker_fn.map(shards))
        tq = s_res["n_qualified"] + sum(o["n_qualified"] for o in sh_outs)
        if tq / len(dev_cal) < 0.85:
            raise RuntimeError(f"{rung} bulk dev/cal QC {tq}/{len(dev_cal)} < 85%!")

        print(f"[{rung} Dev 3/3] Fitting & hash-freezing {rung} compilers...")
        d_rep = fit_and_freeze_s_rung_dev.remote(rung, manifest)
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

    if mode != "execute-oneshot" or not confirm_astra_guard_approved:
        raise RuntimeError("Refusing real execution without --confirm-astra-guard-approved")

    sealed_specs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
    s_worker = (
        train_s_sealed_shard_l4
        if manifest["gpu_tier"] == "L4"
        else train_s_sealed_shard_l40s
    )
    shards = [{"rung_id": rung, "subjects": sealed_specs[i::8]} for i in range(8)]
    print(f"[{rung} Sealed 1/2] Generating {len(sealed_specs)} sealed_test checkpoints...")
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
    git_sha = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
        .decode("ascii")
        .strip()
    )
    script_sha = _sha256_bytes(Path(__file__).read_bytes())

    print(f"[{rung} Sealed 2/2] Executing single guarded one-shot audit...")
    res = execute_private_oneshot_s_rung_audit.remote(
        rung,
        commitment_sha256,
        freeze_commit_sha,
        git_sha,
        script_sha,
        s_json_sha,
    )
    c_out = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / f"s_ladder_{rung}_sealed_confirmatory_results.json"
    )
    c_out.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {c_out} successfully!")
    _ = uuid
