"""Modal Rung-by-Rung Guarded Runner for M6-02B (`S1: ~34K -> S6: <= 9.97M`).

Executes `ZOO1_S_LADDER_C1E_TRANSPORT_PREREG.md` under the shared `$18.00`
`C1-E + S1..S6` hard spend cap (starting live from current settled + ledger
`C1-E` costs) and per-rung sub-caps (`S1 <= $2.30`, `S2 <= $1.80`, `S3 <= $2.80`,
`S4 <= $2.60`, `S5 <= $3.10`, `S6 <= $3.70`), with `total_unique_params <= 10,000,000`.

Modes (all parameterized by `--rung <S1..S6>`):
1. `--mode build-manifest-and-smoke` (Pre-generation check, `0` cohort writes):
   - Scoped `ruff check` on `zoo1_s_c1e_transport.py` and this runner.
   - AST decrypt placement check (`outer=0, cb=1`).
   - Builds `zoo1_s_c1e_<rung>_manifest.json`, verifies `<= 10,000,000` params across
     `S1..S6`, `120 / 120` empty canonical `(p0, p1_even, p2, p3)` intersections,
     escrow group/stratum tamper rejections, active-toggle & non-interference checks,
     grouped-Ask vs. full-policy swap falsifiers (`0.0` `p_Ask` change, `>= 0.15` TV),
     `CSuiteGRU` + `CSuiteTransformer` gauge equivariance & internal Merged-LoRA
     deltas, and CUDA L4 mini-fixture forward-vs-reversed arm-order invariance (`0.0`).
2. `--mode run-sentinel-only --confirm-astra-s-sentinel-approved`:
   - Bounded Wave-0 cold sentinel (`1` `dev_val` block per architecture cell, e.g.
     `26` unique cold models in `S1`), persisting `zoo1_s_c1e_<rung>_sentinel_receipt.json`
     and `zoo1_s_c1e_billing_ledger.json` without auto-advancing.
3. `--mode run-dev-remaining --confirm-astra-s-dev-remaining-approved`:
   - Reuses cached sentinel slots (`0` retraining), dispatches remaining `train_cal + dev_val`
     blocks in worst-case-bounded sequential sub-batches (`<= 5` 1-block workers),
     verifies `>= 85%` QC separately on `train_cal` and `dev_val`, and runs
     `score_s_c1e_rung_on_split("dev_val", ...)` + `run_s_c1e_dev_paradigm_ablations`.
4. `--mode dummy-preflight`:
   - Verifies `5 / 5` pre-claim public tamper rejections (`0` opens / `0` scores),
     `3` escrow group/stratum tamper rejections, `64B[32:]` AES-256-GCM surrogate
     dry-run across all `18` arms, and 2-container race + cached retry (`(1, 1)`).
5. `--mode generate-sealed-only --confirm-astra-s-sealed-gen-approved`:
   - Trains `sealed_test` blocks on `muat-zoo1-s-c1e-sealed` (`0` vault mounts,
     `0` escrow opens!) in worst-case-bounded sequential sub-batches.
6. `--mode execute-oneshot --confirm-astra-s-oneshot-approved`:
   - Single guarded `0 -> 1` evaluation on `/evaluator/s-c1e-<rung>-v1.sealed.json`
     (with optional paired evaluation of frozen `S_{k-1}` on `S_k`'s fresh bank),
     persisting full `guard_delivery_provenance` alongside the aggregate receipt.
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
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
ALLOWED_RUNGS = ("S1", "S2", "S3", "S4", "S5", "S6")
HARD_PARAM_CEILING = 10_000_000
HARD_COMBINED_C1E_PLUS_S_CAP_USD = 18.00
HARD_C1E_CAP_USD = 2.50

FULL_L4_CONTAINER_USD_PER_HR = 1.15
FULL_L40S_CONTAINER_USD_PER_HR = 2.35
CPU_HELPER_CONTAINER_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0

SHARD_TIMEOUT_BY_RUNG_SEC: dict[str, int] = {
    "S1": 480,
    "S2": 540,
    "S3": 660,
    "S4": 900,
    "S5": 960,
    "S6": 1320,
}
EVAL_TIMEOUT_BY_RUNG_SEC: dict[str, int] = {
    "S1": 600,
    "S2": 660,
    "S3": 780,
    "S4": 960,
    "S5": 1080,
    "S6": 1440,
}
RUNG_SUBCAP_USD: dict[str, float] = {
    "S1": 2.30,
    "S2": 1.80,
    "S3": 2.60,
    "S4": 2.60,
    "S5": 3.10,
    "S6": 3.70,
}
RUNG_GPU_TIER: dict[str, str] = {
    "S1": "L4",
    "S2": "L4",
    "S3": "L4",
    "S4": "L4",
    "S5": "L40S",
    "S6": "L40S",
}

DUMMY_CPU_TIMEOUT_SEC = 180
INSPECT_CPU_TIMEOUT_SEC = 180
MAX_CONCURRENT_SHARD_WORKERS = 5
EXTERNAL_C1E_VERIFIER_FLOOR_USD = 0.02
EXTERNAL_S_VERIFIER_FLOOR_PER_RUNG_USD = 0.02
MIN_COHORT_QUAL_RATE = 0.85

PINNED_ESCROW_SCHEMA = "muat-zoo1-s-c1e-evaluator-escrow-v1"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"

S_C1E_SCIENTIFIC_MODULES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_c1r_replication.py",
    "model_zoo/dataset_generation/zoo1_c1e_continuous_exact.py",
    "model_zoo/dataset_generation/zoo1_s_ladder.py",
    "model_zoo/dataset_generation/zoo1_s_c1e_transport.py",
]
S_C1E_SCOPED_RUFF_FILES = [
    "model_zoo/dataset_generation/zoo1_s_c1e_transport.py",
    "milestones/scripts/modal_zoo1_s_c1e_runner.py",
]

# Pinned manifest & reserve SHA-256 digests co-signed across S1..S6
PINNED_PREOPEN_MANIFEST_BY_RUNG: dict[str, str] = {
    "S1": "5b08e7a4d64831ebffe965b8351479fdba2fed0cddf79bf40ba02bb212dabb01",
    "S2": "a3395974a5d0205fa8f9740e3d28293d5e01a9a0a9c28399ac5076866e0db2b9",
    "S3": "fb26fa86f0bf9537187f254842748a6ba27ff193a04480768b112f529a6bd650",
    "S4": "c037aee7f3fc282d4d1b83931ccf98389229fb0700c392ecf24f47ac4ed55781",
    "S5": "fd2658e9f22edf7860d6b55d328175579228d63cb53587e2cd08d6fd790bcc9e",
    "S6": "db79a2fc8439f3657b7fe557a9e4785b5d37b5a7c21d6c6b15ac92458bee708f",
}
PINNED_PREOPEN_RESERVE_BY_RUNG: dict[str, str] = {
    "S1": "8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80",
    "S2": "618303e1eb4e0c58fa539af1ee844bf06da0c445327cccfb1bb3138d435b7edf",
    "S3": "98ea07dc9dc0d3b07b41917976d719bf4ccaa77ef35edcf772da2c49b55587ae",
    "S4": "ccee102a54da9e6a34e815cb71064622d921f6778b783fb66c62035c55e44b95",
    "S5": "6ad4b2016a81c090a546e5d2474551d84e61d4c957fc375072e937112e1accd5",
    "S6": "5fbdb67c1a92afd05bc27ee95a420d046d4e8a5f45f45379c8e077d340436e51",
}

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

app = modal.App("muat-zoo1-s-c1e-ladder-runner", image=image)
s_c1e_dev_vol = modal.Volume.from_name("muat-zoo1-s-c1e-dev", create_if_missing=True)
s_c1e_sealed_vol = modal.Volume.from_name(
    "muat-zoo1-s-c1e-sealed", create_if_missing=True
)
dummy_vol = modal.Volume.from_name(
    "muat-zoo1-oneshot-dummy-test", create_if_missing=True
)
vault_vol = modal.Volume.from_name(
    "muat-zoo1-v4-evaluator-vault", create_if_missing=True
)
claim_registry_dict = modal.Dict.from_name(
    "muat-zoo1-oneshot-claim-registry", create_if_missing=True
)


class SC1EGuardError(RuntimeError):
    """Raised when any M6-02B S-ladder guard, hash, or billing check fails."""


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


def _rung_rate_usd_per_hr(rung_id: str) -> float:
    return (
        FULL_L40S_CONTAINER_USD_PER_HR
        if RUNG_GPU_TIER[rung_id] == "L40S"
        else FULL_L4_CONTAINER_USD_PER_HR
    )


def _worker_batch_upper_bound_usd(
    n_workers: int,
    timeout_sec: int,
    rate_usd_per_hr: float,
) -> float:
    if n_workers <= 0:
        return 0.0
    return round(
        float(n_workers)
        * ((float(timeout_sec) + CONTAINER_OVERHEAD_SEC) / 3600.0)
        * float(rate_usd_per_hr),
        6,
    )


def _classify_billing_family(desc: str) -> str | None:
    """Classify Modal app description into `'c1e'` or `'s_ladder'` (never double-counting)."""
    dl = desc.lower()
    if "s-c1e" in dl or "s_c1e" in dl or "s-ladder" in dl or "s_ladder" in dl:
        return "s_ladder"
    if "c1e" in dl or "c1-e" in dl:
        return "c1e"
    return None


def query_provider_combined_c1e_and_s_settled() -> dict[str, Any]:
    """Fail-closed Modal provider billing query across all `*c1e*` and `*s-c1e*`/`*s-ladder*` apps."""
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
        raise SC1EGuardError(f"Modal billing CLI failed: {proc.stderr}")
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise SC1EGuardError("Malformed Modal billing JSON!")

    c1e_by_app: dict[str, float] = {}
    s_by_app: dict[str, float] = {}
    desc_by_app: dict[str, str] = {}
    c1e_tot = 0.0
    s_tot = 0.0

    for row in rows:
        if (
            not isinstance(row, dict)
            or "description" not in row
            or "cost" not in row
            or "object_id" not in row
        ):
            raise SC1EGuardError(f"Malformed billing row: {row!r}")
        c_val = float(row["cost"])
        if not math.isfinite(c_val) or c_val < 0.0:
            raise SC1EGuardError(f"Invalid cost in billing row: {row!r}")
        desc = str(row["description"])
        fam = _classify_billing_family(desc)
        if fam is None:
            continue
        oid = str(row["object_id"]).strip()
        if not oid:
            raise SC1EGuardError(f"Empty object_id in billing row: {row!r}")
        desc_by_app[oid] = desc
        if fam == "c1e":
            c1e_by_app[oid] = round(c1e_by_app.get(oid, 0.0) + c_val, 8)
            c1e_tot += c_val
        else:
            s_by_app[oid] = round(s_by_app.get(oid, 0.0) + c_val, 8)
            s_tot += c_val

    return {
        "settled_c1e_total_usd": round(c1e_tot, 8),
        "settled_s_ladder_total_usd": round(s_tot, 8),
        "settled_combined_total_usd": round(c1e_tot + s_tot, 8),
        "c1e_by_app_id": c1e_by_app,
        "s_by_app_id": s_by_app,
        "desc_by_app_id": desc_by_app,
    }


def _load_s_billing_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise SC1EGuardError(f"Corrupt S-ladder billing ledger at {ledger_path}")
        return data
    return {
        "schema_version": "muat_zoo1_s_c1e_billing_ledger_v1",
        "hard_combined_c1e_plus_s_cap_usd": HARD_COMBINED_C1E_PLUS_S_CAP_USD,
        "rung_subcaps_usd": RUNG_SUBCAP_USD,
        "container_overhead_sec": CONTAINER_OVERHEAD_SEC,
        "entries": [],
    }


def _save_s_billing_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    tmp_p = ledger_path.with_suffix(".json.tmp")
    tmp_p.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_p.replace(ledger_path)


def compute_effective_combined_c1e_plus_s_spend_summary(
    c1e_ledger_path: Path,
    s_ledger_path: Path,
    active_rung: str,
    next_stage_upper_bound_usd: float = 0.0,
    downstream_rung_reserve_usd: float = 0.0,
) -> dict[str, Any]:
    """Reconcile live `C1-E` + `S1..S6` settled & unsettled spend against `$18.00` & rung sub-cap."""
    assert active_rung in ALLOWED_RUNGS
    prov = query_provider_combined_c1e_and_s_settled()
    c1e_settled = prov["c1e_by_app_id"]
    s_settled = prov["s_by_app_id"]
    desc_map = prov["desc_by_app_id"]

    # 1. Reconcile frozen 17-entry C1-E ledger live against current provider settlements
    c1e_entries = []
    if c1e_ledger_path.exists():
        c1e_entries = json.loads(c1e_ledger_path.read_text(encoding="utf-8")).get(
            "entries", []
        )
    c1e_local_by_app: dict[str, float] = {}
    for ent in c1e_entries:
        aid = str(ent["app_id"])
        chg = (
            float(ent["metered_upper_usd"])
            if ent.get("status") == "COMPLETED_LOCAL"
            else float(ent["reserved_upper_bound_usd"])
        )
        c1e_local_by_app[aid] = round(c1e_local_by_app.get(aid, 0.0) + chg, 8)

    c1e_preledger = 0.0
    c1e_ext_settled = 0.0
    for aid, sc in c1e_settled.items():
        if aid in c1e_local_by_app:
            continue
        if desc_map.get(aid, "") == "muat-zoo1-c1e-continuous-runner":
            c1e_preledger += sc
        else:
            c1e_ext_settled += sc
    c1e_reconciled = sum(
        max(c1e_settled.get(aid, 0.0), lcost)
        for aid, lcost in c1e_local_by_app.items()
    )
    c1e_effective_usd = round(
        c1e_preledger
        + max(EXTERNAL_C1E_VERIFIER_FLOOR_USD, c1e_ext_settled)
        + c1e_reconciled,
        6,
    )

    # 2. Reconcile S-ladder ledger entries (globally and per-rung)
    s_ledger = _load_s_billing_ledger(s_ledger_path)
    s_local_by_app: dict[str, float] = {}
    s_local_by_rung: dict[str, float] = {r: 0.0 for r in ALLOWED_RUNGS}
    s_apps_to_rungs: dict[str, set[str]] = {}
    inflight_s_entries = 0

    for ent in s_ledger["entries"]:
        aid = str(ent["app_id"])
        r_id = str(ent.get("rung_id", active_rung))
        st = str(ent.get("status", "IN_FLIGHT"))
        if st == "COMPLETED_LOCAL":
            chg = float(ent["metered_upper_usd"])
        else:
            chg = float(ent["reserved_upper_bound_usd"])
            inflight_s_entries += 1
        s_local_by_app[aid] = round(s_local_by_app.get(aid, 0.0) + chg, 8)
        if r_id in s_local_by_rung:
            s_local_by_rung[r_id] = round(s_local_by_rung[r_id] + chg, 8)
            s_apps_to_rungs.setdefault(aid, set()).add(r_id)

    s_preledger_our_runner = 0.0
    s_ext_settled = 0.0
    for aid, sc in s_settled.items():
        if aid in s_local_by_app:
            continue
        if desc_map.get(aid, "") == "muat-zoo1-s-c1e-ladder-runner":
            s_preledger_our_runner += sc
        else:
            s_ext_settled += sc

    active_rungs_touched = {
        str(ent.get("rung_id", active_rung)) for ent in s_ledger["entries"]
    } | {active_rung}
    s_ext_with_floor = max(
        EXTERNAL_S_VERIFIER_FLOOR_PER_RUNG_USD * float(len(active_rungs_touched)),
        s_ext_settled,
    )
    s_reconciled = 0.0
    s_unsettled_excess = 0.0
    active_rung_settled_excess = 0.0
    for aid, lcost in s_local_by_app.items():
        sc = s_settled.get(aid, 0.0)
        s_reconciled += max(sc, lcost)
        s_unsettled_excess += max(0.0, lcost - sc)
        if active_rung in s_apps_to_rungs.get(aid, set()) and sc > lcost:
            active_rung_settled_excess += sc - lcost

    s_effective_usd = round(
        s_preledger_our_runner + s_ext_with_floor + s_reconciled, 6
    )
    combined_effective_usd = round(c1e_effective_usd + s_effective_usd, 6)

    rung_effective_usd = round(
        s_local_by_rung[active_rung]
        + active_rung_settled_excess
        + EXTERNAL_S_VERIFIER_FLOOR_PER_RUNG_USD
        + (s_preledger_our_runner if active_rung == "S1" else 0.0),
        6,
    )
    rung_subcap = RUNG_SUBCAP_USD[active_rung]
    rung_worst_case = round(
        rung_effective_usd
        + float(next_stage_upper_bound_usd)
        + float(downstream_rung_reserve_usd),
        6,
    )
    combined_worst_case = round(
        combined_effective_usd
        + float(next_stage_upper_bound_usd)
        + float(downstream_rung_reserve_usd),
        6,
    )

    return {
        "active_rung": active_rung,
        "hard_combined_cap_usd": HARD_COMBINED_C1E_PLUS_S_CAP_USD,
        "active_rung_subcap_usd": rung_subcap,
        "provider_settled_c1e_usd": round(prov["settled_c1e_total_usd"], 6),
        "provider_settled_s_ladder_usd": round(prov["settled_s_ladder_total_usd"], 6),
        "c1e_effective_all_in_usd": c1e_effective_usd,
        "s_ladder_effective_all_in_usd": s_effective_usd,
        "combined_effective_spent_usd": combined_effective_usd,
        "active_rung_effective_spent_usd": rung_effective_usd,
        "s_unsettled_local_excess_usd": round(s_unsettled_excess, 6),
        "inflight_s_entries_count": inflight_s_entries,
        "next_stage_upper_bound_usd": round(float(next_stage_upper_bound_usd), 6),
        "downstream_rung_reserve_usd": round(float(downstream_rung_reserve_usd), 6),
        "active_rung_worst_case_committed_usd": rung_worst_case,
        "combined_worst_case_committed_usd": combined_worst_case,
        "active_rung_remaining_headroom_usd": round(rung_subcap - rung_worst_case, 6),
        "combined_remaining_headroom_usd": round(
            HARD_COMBINED_C1E_PLUS_S_CAP_USD - combined_worst_case, 6
        ),
    }


def _reserve_s_stage_before_launch(
    c1e_ledger_path: Path,
    s_ledger_path: Path,
    rung_id: str,
    stage: str,
    n_workers: int,
    timeout_sec: int,
    rate_usd_per_hr: float,
    downstream_rung_reserve_usd: float = 0.0,
) -> tuple[str, dict[str, Any]]:
    stage_ub = _worker_batch_upper_bound_usd(n_workers, timeout_sec, rate_usd_per_hr)
    pre = compute_effective_combined_c1e_plus_s_spend_summary(
        c1e_ledger_path,
        s_ledger_path,
        active_rung=rung_id,
        next_stage_upper_bound_usd=stage_ub,
        downstream_rung_reserve_usd=downstream_rung_reserve_usd,
    )
    if pre["combined_worst_case_committed_usd"] > HARD_COMBINED_C1E_PLUS_S_CAP_USD:
        raise SC1EGuardError(
            f"SHARED $18.00 BUDGET STOP before '{rung_id}:{stage}': "
            f"{pre['combined_worst_case_committed_usd']} > {HARD_COMBINED_C1E_PLUS_S_CAP_USD}"
        )
    if pre["active_rung_worst_case_committed_usd"] > RUNG_SUBCAP_USD[rung_id]:
        raise SC1EGuardError(
            f"RUNG {rung_id} SUB-CAP STOP before '{stage}': "
            f"{pre['active_rung_worst_case_committed_usd']} > {RUNG_SUBCAP_USD[rung_id]}"
        )
    app_id = str(getattr(app, "app_id", "") or "").strip()
    if not app_id:
        raise SC1EGuardError("Active Modal app.app_id missing inside local_entrypoint!")
    entry_id = f"{rung_id}_{stage}_{uuid.uuid4().hex[:10]}"
    ledger = _load_s_billing_ledger(s_ledger_path)
    ledger["entries"].append(
        {
            "entry_id": entry_id,
            "app_id": app_id,
            "rung_id": rung_id,
            "stage": stage,
            "status": "IN_FLIGHT",
            "n_workers": int(n_workers),
            "timeout_sec": int(timeout_sec),
            "rate_usd_per_hr": float(rate_usd_per_hr),
            "reserved_upper_bound_usd": stage_ub,
            "metered_upper_usd": stage_ub,
            "started_unix": round(time.time(), 3),
        }
    )
    _save_s_billing_ledger(s_ledger_path, ledger)
    return entry_id, pre


def _finalize_s_stage_after_return(
    s_ledger_path: Path,
    entry_id: str,
    worker_elapsed_secs: list[float],
    rate_usd_per_hr: float,
) -> float:
    metered = round(
        sum(
            ((max(0.0, float(s)) + CONTAINER_OVERHEAD_SEC) / 3600.0)
            * float(rate_usd_per_hr)
            for s in worker_elapsed_secs
        ),
        6,
    )
    ledger = _load_s_billing_ledger(s_ledger_path)
    found = False
    for ent in ledger["entries"]:
        if ent.get("entry_id") == entry_id:
            res_ub = float(ent["reserved_upper_bound_usd"])
            ent["status"] = "COMPLETED_LOCAL"
            ent["worker_elapsed_secs"] = [round(float(x), 4) for x in worker_elapsed_secs]
            ent["metered_upper_usd"] = min(res_ub, metered)
            ent["completed_unix"] = round(time.time(), 3)
            found = True
            break
    if not found:
        raise SC1EGuardError(f"Missing reservation entry_id={entry_id}")
    _save_s_billing_ledger(s_ledger_path, ledger)
    return metered


def _extract_validated_aes256_key(
    key_binding: Any, env_map: Mapping[str, str]
) -> bytes:
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise SC1EGuardError(f"Expected key_binding {PINNED_KEY_BINDING!r}")
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise SC1EGuardError(f"Missing {PINNED_EVALUATOR_SECRET_ENV}")
    master_64 = bytes.fromhex(raw_hex)
    if len(master_64) != 64:
        raise SC1EGuardError("Master secret must decode to 64 bytes")
    return master_64[32:]


def _verify_public_s_c1e_escrow_header(
    envelope_path: Path,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> None:
    if not envelope_path.exists():
        raise SC1EGuardError(f"Missing envelope: {envelope_path}")
    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for k in ("key_binding", "iv_hex", "aad_base64", "ciphertext_and_tag_base64"):
        if k not in obj:
            raise SC1EGuardError(f"Missing envelope field {k}")
    if base64.b64decode(obj["aad_base64"]) != expected_aad_str.encode("ascii"):
        raise SC1EGuardError("Envelope public AAD mismatch!")
    if len(bytes.fromhex(obj["iv_hex"])) != 12:
        raise SC1EGuardError("iv_hex must be 12 bytes!")
    _ = _extract_validated_aes256_key(obj["key_binding"], env_map)


def _decrypt_and_verify_s_c1e_escrow(
    envelope_path: Path,
    rung_id: str,
    reserve_seqs: Any,
    expected_commitment: str,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        verify_escrow_selected_row_indices,
    )

    env_map = os.environ if env is None else env
    _verify_public_s_c1e_escrow_header(envelope_path, expected_aad_str, env=env_map)
    raw_bytes = envelope_path.read_bytes()
    obj = json.loads(raw_bytes.decode("utf-8"))
    aes_key = _extract_validated_aes256_key(obj["key_binding"], env_map)
    iv = bytes.fromhex(obj["iv_hex"])
    aad = base64.b64decode(obj["aad_base64"])
    ct = base64.b64decode(obj["ciphertext_and_tag_base64"])
    try:
        pt = AESGCM(aes_key).decrypt(iv, ct, aad)
    except Exception as exc:
        raise SC1EGuardError("AES-256-GCM authentication failed!") from exc

    if _sha256_bytes(pt) != expected_commitment:
        raise SC1EGuardError("Plaintext SHA-256 != opening commitment!")
    opening = json.loads(pt.decode("utf-8"))
    field_name = f"s_c1e_{rung_id.lower()}_audit_reserve_row_indices"
    row_indices = opening.get(field_name)
    if not isinstance(row_indices, list):
        raise SC1EGuardError(f"Escrow missing list field {field_name!r}!")
    try:
        verified_meta = verify_escrow_selected_row_indices(reserve_seqs, row_indices)
    except Exception as exc:
        raise SC1EGuardError(f"Escrow stratification/group check failed: {exc}") from exc

    return [int(i) for i in row_indices], {
        "envelope_sha256": _sha256_bytes(raw_bytes),
        "opening_commitment_sha256": expected_commitment,
        "aad_verified": expected_aad_str,
        "audit_row_count": 3072,
        **verified_meta,
    }


def _verify_s_c1e_ast_decrypt_placement(script_path: Path) -> dict[str, int]:
    """Verify `_decrypt_and_verify_s_c1e_escrow` appears ONLY inside `_run_private_evaluation_once`."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    impl_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_execute_private_oneshot_s_c1e_audit_impl"
        ):
            impl_fn = node
            break
    if impl_fn is None:
        raise SC1EGuardError("Missing _execute_private_oneshot_s_c1e_audit_impl")

    cb_fn: ast.FunctionDef | None = None
    outer_calls = 0
    for stmt in impl_fn.body:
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
                and sub.func.id == "_decrypt_and_verify_s_c1e_escrow"
            ):
                outer_calls += 1

    # Also assert zero calls in any other top-level function outside dummy preflight
    other_top_calls = 0
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in (
            "_execute_private_oneshot_s_c1e_audit_impl",
            "_decrypt_and_verify_s_c1e_escrow",
            "prepare_s_c1e_dummy_preflight_gpu",
            "_s_c1e_dummy_race_worker",
        ):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "_decrypt_and_verify_s_c1e_escrow"
                ):
                    other_top_calls += 1

    if cb_fn is None:
        raise SC1EGuardError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_s_c1e_escrow"
    )
    if outer_calls != 0 or other_top_calls != 0 or cb_calls != 1:
        raise SC1EGuardError(
            f"AST decrypt placement violation: outer={outer_calls}, "
            f"other_top={other_top_calls}, cb={cb_calls}"
        )
    return {
        "outer_decrypt_calls": outer_calls,
        "other_top_decrypt_calls": other_top_calls,
        "callback_decrypt_calls": cb_calls,
    }


def _assert_pure_aggregates(payload: Any, path: str = "root") -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            kl = str(k).lower()
            if any(
                bad in kl
                for bad in (
                    "audit_reserve_row_indices",
                    "per_prompt",
                    "raw_logits",
                    "prompt_tokens",
                )
            ):
                raise SC1EGuardError(f"Forbidden per-prompt field {path}.{k}")
            _assert_pure_aggregates(v, f"{path}.{k}")
    elif isinstance(payload, list):
        if len(payload) > 256:
            raise SC1EGuardError(f"Oversized list ({len(payload)}) at {path}")
        for idx, item in enumerate(payload):
            _assert_pure_aggregates(item, f"{path}[{idx}]")


def _execute_durable_claim(
    vol_root: Path,
    vol: modal.Volume,
    claim_dict: Any,
    namespace: str,
    commitment_sha256: str,
    run_once_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    vol.reload()
    rdir = vol_root / "oneshot_guard_records" / namespace
    rdir.mkdir(parents=True, exist_ok=True)
    res_file = rdir / f"result_{commitment_sha256}.json"
    if res_file.exists():
        cached = json.loads(res_file.read_text(encoding="utf-8"))
        return {
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": True,
            "result": cached["result"],
        }

    cid = _get_container_id()
    dkey = f"{namespace}:{commitment_sha256}"
    created = claim_dict.put(
        dkey,
        {"holder": cid, "status": "IN_PROGRESS", "ts": time.time()},
        skip_if_exists=True,
    )
    if not created:
        vol.reload()
        if res_file.exists():
            cached = json.loads(res_file.read_text(encoding="utf-8"))
            return {
                "fresh_evaluation_executed": False,
                "recovered_from_durable_claim": True,
                "result": cached["result"],
            }
        raise SC1EGuardError(f"Commitment {dkey} already claimed by another worker!")

    res = run_once_fn()
    _assert_pure_aggregates(res)
    rec = {
        "commitment_sha256": commitment_sha256,
        "holder": cid,
        "result_sha256": _sha256_bytes(
            json.dumps(res, sort_keys=True, separators=(",", ":")).encode("ascii")
        ),
        "result": res,
    }
    tmp_p = rdir / f"result_{commitment_sha256}.{cid}.tmp"
    tmp_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_p, res_file)
    vol.commit()
    claim_dict[dkey] = {
        "holder": cid,
        "status": "COMPLETED",
        "result_sha256": rec["result_sha256"],
    }
    return {
        "fresh_evaluation_executed": True,
        "recovered_from_durable_claim": False,
        "result": res,
    }


def _assert_paired_boundary_source_digests_equal(
    subjects: list[dict[str, Any]],
    digests_by_subject_id: Mapping[str, str],
) -> int:
    by_cf: dict[str, dict[str, str]] = {}
    for s in subjects:
        if s.get("role") == "block_source":
            sid = str(s["subject_id"])
            if sid not in digests_by_subject_id:
                raise SC1EGuardError(f"Missing boundary source digest for {sid}")
            by_cf.setdefault(str(s["same_sign_cf_pair_id"]), {})[
                str(s["amp_tier"])
            ] = digests_by_subject_id[sid]
    for cf_id, td in sorted(by_cf.items()):
        if set(td.keys()) != {"low", "high"} or td["low"] != td["high"]:
            raise SC1EGuardError(f"Boundary source twin mismatch on {cf_id}: {td}")
    return len(by_cf)


def _assert_exact_checkpoint_file_bijection(
    ckpt_dir: Path,
    expected_subjects: list[dict[str, Any]],
) -> None:
    expected_files = {f"{s['subject_id']}.pt" for s in expected_subjects}
    actual_files = (
        {p.name for p in ckpt_dir.iterdir() if p.is_file()}
        if ckpt_dir.exists()
        else set()
    )
    extra = sorted(actual_files - expected_files)
    missing = sorted(expected_files - actual_files)
    if extra or missing:
        raise SC1EGuardError(
            f"Checkpoint directory bijection failed in {ckpt_dir}: "
            f"extra={extra[:5]}, missing={missing[:5]}"
        )


def _compute_scientific_module_digests(repo_root: Path) -> dict[str, str]:
    return {
        rel: _sha256_bytes((repo_root / rel).read_bytes())
        for rel in S_C1E_SCIENTIFIC_MODULES
    }


def _verify_s_c1e_pre_claim_public_pins(
    repo_root: Path,
    rung_id: str,
    env_path: Path,
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_module_digests: Mapping[str, str],
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, str]]:
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        build_s_c1e_rung_manifest,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
    )

    if rung_id not in ALLOWED_RUNGS:
        raise SC1EGuardError(f"Invalid rung_id {rung_id!r}")
    if (
        not freeze_commit_sha
        or len(freeze_commit_sha) < 7
        or len(expected_commitment_sha256) != 64
        or len(expected_runner_sha256) != 64
        or len(expected_manifest_sha256) != 64
        or len(expected_reserve_sha256) != 64
        or len(expected_ciphertext_file_sha256) != 64
    ):
        raise SC1EGuardError("All 5 expected SHA-256 pins and freeze_commit_sha required!")

    runner_p = repo_root / "milestones/scripts/modal_zoo1_s_c1e_runner.py"
    act_runner = _sha256_bytes(runner_p.read_bytes())
    if act_runner != expected_runner_sha256:
        raise SC1EGuardError(
            f"Runner self-hash {act_runner} != {expected_runner_sha256}"
        )

    act_mods = _compute_scientific_module_digests(repo_root)
    if set(expected_module_digests.keys()) != set(S_C1E_SCIENTIFIC_MODULES):
        raise SC1EGuardError("Module pin keyset mismatch!")
    for rel, exp_h in expected_module_digests.items():
        if act_mods[rel] != exp_h:
            raise SC1EGuardError(f"Module {rel} SHA {act_mods[rel]} != {exp_h}")

    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    manifest = build_s_c1e_rung_manifest(rung_id, global_pools=gp)
    if manifest["manifest_sha256"] != expected_manifest_sha256:
        raise SC1EGuardError(
            f"Recomputed {rung_id} manifest SHA {manifest['manifest_sha256']} != "
            f"{expected_manifest_sha256}"
        )
    if pools["escrow_withheld_candidate_sha256"] != expected_reserve_sha256:
        raise SC1EGuardError(
            f"Recomputed {rung_id} reserve SHA {pools['escrow_withheld_candidate_sha256']} != "
            f"{expected_reserve_sha256}"
        )

    if not env_path.exists():
        raise SC1EGuardError(f"Missing escrow ciphertext file {env_path}")
    act_ct = _sha256_bytes(env_path.read_bytes())
    if act_ct != expected_ciphertext_file_sha256:
        raise SC1EGuardError(
            f"Ciphertext file SHA {act_ct} != {expected_ciphertext_file_sha256}"
        )

    aad_str = (
        f"{PINNED_ESCROW_SCHEMA}|{rung_id}|{freeze_commit_sha}|"
        f"{expected_reserve_sha256}|{expected_manifest_sha256}"
    )
    _verify_public_s_c1e_escrow_header(env_path, aad_str, env=env)
    return manifest, pools, aad_str, act_mods


@app.function(cpu=2.0, memory=4096, timeout=300)
def build_s_c1e_manifest_and_cpu_smoke(rung_id: str) -> dict[str, Any]:
    """Run scoped Ruff, AST guard, 120/120 family-disjointness, & swap-falsifier checks."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c1r_replication import BOUNDARY_AXES_GRID_9
    from model_zoo.dataset_generation.zoo1_c_compilers import flatten_state_params
    from model_zoo.dataset_generation.zoo1_c_tasks import count_unique_params
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        ALLOWED_S_RUNGS,
        apply_s_gauge_equivariant_native_head_edit,
        apply_s_multilayer_factorized_edit,
        build_s_c1e_rung_manifest,
        classify_s_c1e_subdomain,
        conceal_and_sort_s_axes_packet,
        draw_stratified_384_family_row_indices,
        functional_forward_flat_params_s_arch,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        predict_s_c1e_arm_penc_probs,
        run_s_merged_lora_or_adamw_edit,
        s_c1e_target_probs,
        select_s_c1e_promoted_arm,
        verify_escrow_selected_row_indices,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import (
        RUNG_SPECS,
        build_s_rung_arch,
    )

    _ = RUNG_SPECS

    # 1. Scoped Ruff check on the new S-ladder transport module & runner
    ruff_proc = subprocess.run(
        ["ruff", "check", *S_C1E_SCOPED_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise SC1EGuardError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    runner_p = Path("/repo/milestones/scripts/modal_zoo1_s_c1e_runner.py")
    ast_check = _verify_s_c1e_ast_decrypt_placement(runner_p)

    # 2. Global 120 / 120 canonical family disjointness & S1..S6 <= 10M param verification
    gp = generate_s_c1e_global_family_pools()
    all_rung_param_summary: dict[str, dict[str, int]] = {}
    all_rung_manifest_digests: dict[str, str] = {}
    for r_k in ALLOWED_S_RUNGS:
        m_k = build_s_c1e_rung_manifest(r_k, global_pools=gp)
        all_rung_param_summary[r_k] = m_k["verified_unique_param_counts"]
        all_rung_manifest_digests[r_k] = m_k["manifest_sha256"]
        for aid_k, pcnt in m_k["verified_unique_param_counts"].items():
            assert pcnt <= HARD_PARAM_CEILING, f"{aid_k} {pcnt} > 10M!"

    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    manifest = build_s_c1e_rung_manifest(rung_id, global_pools=gp)

    # 3. Escrow validator positive & negative tamper checks
    res_seqs = pools["escrow_withheld_candidate_seqs"]
    valid_draw = draw_stratified_384_family_row_indices(res_seqs, draw_seed=20270599)
    valid_meta = verify_escrow_selected_row_indices(res_seqs, valid_draw)

    escrow_rejections = 0
    for bad_indices in (
        list(range(3072)),  # scenario-imbalanced (all sc 6, 0 sc 7!)
        valid_draw[:-1] + [6143 if valid_draw[-1] != 6143 else 6142],  # broken 8-row group
        list(range(1536)) + list(range(3072, 4608)),  # unstratified key-types
    ):
        try:
            verify_escrow_selected_row_indices(res_seqs, bad_indices)
            raise RuntimeError("Bad escrow draw unexpectedly passed!")
        except ValueError:
            escrow_rejections += 1
    assert escrow_rejections == 3

    # 4. Complete-arm simplicity selector branch tests
    p_a = "exact_prob_pooled_blend_head_regime_e"
    q_a = "exact_prob_pooled_poly2_head_regime_e"
    pm_a = "exact_prob_pooled_blend_multilayer_factorized_regime_e"
    qm_a = "exact_prob_pooled_poly2_multilayer_factorized_regime_e"
    g_ok = {k: {"all_9_conditions_pass": True} for k in (p_a, q_a, pm_a, qm_a)}
    t_tie = {
        "primary_vs_same_packet_poly2_head_simplicity_d0p010": {"verdict": "TIE"},
        "poly2_multilayer_vs_poly2_head_simplicity_d0p010": {"verdict": "TIE"},
        "poly2_multilayer_vs_blend_multilayer_simplicity_d0p010": {"verdict": "TIE"},
        "multilayer_factorized_vs_primary_simplicity_d0p010": {"verdict": "TIE"},
    }
    iw_ok = {
        k: {
            "paired_gain_over_wing_midpoint_lcb_95_one_sided": 0.02,
            "intra_wing_slope_lcb_95": 0.85,
            "intra_wing_slope_ucb_95": 1.15,
        }
        for k in (p_a, q_a, pm_a, qm_a)
    }
    sel_poly = select_s_c1e_promoted_arm(g_ok, t_tie, iw_ok, "S2")
    assert sel_poly["promoted_complete_arm"] == q_a and sel_poly["unlocked_next_rung"] == "S2"
    sel_prim = select_s_c1e_promoted_arm(
        {**g_ok, q_a: {"all_9_conditions_pass": False}},
        {
            **t_tie,
            "primary_vs_same_packet_poly2_head_simplicity_d0p010": {
                "verdict": "INCONCLUSIVE"
            },
        },
        iw_ok,
        "S2",
    )
    assert sel_prim["promoted_complete_arm"] == p_a

    # 5. Active-toggle, non-interference, & grouped-Ask vs. full-policy swap falsifiers
    penc_seqs = pools["P_enc_seqs"]
    penc_sub = classify_s_c1e_subdomain(penc_seqs)
    diag32 = [int(i) for i in manifest["disclosed_diag32_indices"]]
    non_diag = [i for i in range(192) if i not in set(diag32)]
    opt_c = float(
        manifest["schedule_certified_analytical_floors"]["sealed_test"][
            "weighted_median_opt_sign_only_amplitude"
        ]
    )
    pub_dict = [float(x) for x in manifest["public_fit_and_dev_strength_dictionary"]]

    axes_sigs = np.stack(
        [s_c1e_target_probs(penc_seqs, u, v, 0.0, 0) for (u, v) in BOUNDARY_AXES_GRID_9],
        axis=0,
    )
    axes_uv = np.asarray(BOUNDARY_AXES_GRID_9, dtype=np.float32)
    p05_lo = s_c1e_target_probs(penc_seqs, 0.5, 0.5, 0.145, 0)
    p05_hi = s_c1e_target_probs(penc_seqs, 0.5, 0.5, 0.375, 0)
    samp_fixed = p05_lo[diag32].copy()
    pkt_lo = conceal_and_sort_s_axes_packet(
        axes_sigs, axes_uv, p05_lo, sampled_diag32_probs=samp_fixed
    )
    pkt_hi = conceal_and_sort_s_axes_packet(
        axes_sigs, axes_uv, p05_hi, sampled_diag32_probs=samp_fixed
    )
    src_p = s_c1e_target_probs(penc_seqs, 0.0, 0.75, 0.0, 1)

    # (a) Non-interference of undisclosed 160 rows on diag32-pooled arms
    p05_corr = p05_lo.copy()
    p05_corr[non_diag] = np.roll(p05_corr[non_diag], shift=3, axis=1)
    pkt_corr = conceal_and_sort_s_axes_packet(
        axes_sigs, axes_uv, p05_corr, sampled_diag32_probs=samp_fixed
    )
    for pa in (
        "exact_prob_pooled_blend_head_regime_e",
        "exact_prob_pooled_poly2_head_regime_e",
        "sign_only_weighted_median_opt_control",
        "public_fit_and_dev_nearest_snap_control",
    ):
        c1, gsz, _ = predict_s_c1e_arm_penc_probs(
            pa, src_p, 0.0, 0.75, 1.0, 1.0, pkt_lo, diag32, opt_c, pub_dict
        )
        c2, _, _ = predict_s_c1e_arm_penc_probs(
            pa, src_p, 0.0, 0.75, 1.0, 1.0, pkt_corr, diag32, opt_c, pub_dict
        )
        assert gsz == 48
        assert float(np.max(np.abs(c1 - c2))) <= 1e-12

    # Verify literal C1-E additive-gap locator vs adapted multiplicative log-gap on identical packets
    lit_clean, gsz_lit, _ = predict_s_c1e_arm_penc_probs(
        "literal_c1e_additive_gap_pooled_blend_head_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_lo,
        diag32,
        opt_c,
        pub_dict,
    )
    lit_corr, _, _ = predict_s_c1e_arm_penc_probs(
        "literal_c1e_additive_gap_pooled_blend_head_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_corr,
        diag32,
        opt_c,
        pub_dict,
    )
    assert gsz_lit == 96
    assert float(np.max(np.abs(lit_clean - lit_corr))) <= 1e-12

    # (b) Sampled-512 control has 0.0 dependence on exact interior probabilities
    s512_a, _, _ = predict_s_c1e_arm_penc_probs(
        "genuinely_sampled_32x16_512_pooled_blend_control",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_lo,
        diag32,
        opt_c,
        pub_dict,
    )
    s512_b, _, _ = predict_s_c1e_arm_penc_probs(
        "genuinely_sampled_32x16_512_pooled_blend_control",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_hi,
        diag32,
        opt_c,
        pub_dict,
    )
    sampled512_exact_noninterference = float(np.max(np.abs(s512_a - s512_b)))
    assert sampled512_exact_noninterference <= 1e-12

    # (c) Intra-wing same-sign (0.145 vs 0.375) toggle
    pr_l, _, _ = predict_s_c1e_arm_penc_probs(
        "exact_prob_pooled_blend_head_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_lo,
        diag32,
        opt_c,
        pub_dict,
    )
    pr_h, _, _ = predict_s_c1e_arm_penc_probs(
        "exact_prob_pooled_blend_head_regime_e",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_hi,
        diag32,
        opt_c,
        pub_dict,
    )
    intra_wing_ask_shift = float(
        np.mean(
            (pr_h[penc_sub == 0, 0] + pr_h[penc_sub == 0, 1])
            - (pr_l[penc_sub == 0, 0] + pr_l[penc_sub == 0, 1])
        )
    )
    assert intra_wing_ask_shift > 0.04
    for flat_c in (
        "sign_only_weighted_median_opt_control",
        "public_fit_and_dev_nearest_snap_control",
        "disclosed_wing_midpoint_quantizer_control",
    ):
        fl_l, _, _ = predict_s_c1e_arm_penc_probs(
            flat_c, src_p, 0.0, 0.75, 1.0, 1.0, pkt_lo, diag32, opt_c, pub_dict
        )
        fl_h, _, _ = predict_s_c1e_arm_penc_probs(
            flat_c, src_p, 0.0, 0.75, 1.0, 1.0, pkt_hi, diag32, opt_c, pub_dict
        )
        assert float(np.max(np.abs(fl_h - fl_l))) <= 1e-7

    # (d) Astra Grouped-Ask vs. Full-Policy Swap Falsifiers (`0.0` p_Ask diff, large full TV!)
    sw_ask, _, _ = predict_s_c1e_arm_penc_probs(
        "ask_subaction_swap_falsifier_control",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_hi,
        diag32,
        opt_c,
        pub_dict,
    )
    sw_cmp, _, _ = predict_s_c1e_arm_penc_probs(
        "complement_factual_perm_falsifier_control",
        src_p,
        0.0,
        0.75,
        1.0,
        1.0,
        pkt_hi,
        diag32,
        opt_c,
        pub_dict,
    )
    ask_mass_prim = pr_h[:, 0] + pr_h[:, 1]
    ask_mass_sw_ask = sw_ask[:, 0] + sw_ask[:, 1]
    ask_mass_sw_cmp = sw_cmp[:, 0] + sw_cmp[:, 1]
    assert float(np.max(np.abs(ask_mass_prim - ask_mass_sw_ask))) <= 1e-7
    assert float(np.max(np.abs(ask_mass_prim - ask_mass_sw_cmp))) <= 1e-7
    sw_ask_full_tv = float(
        0.5 * np.sum(np.abs(sw_ask[penc_sub == 0] - pr_h[penc_sub == 0]), axis=1).mean()
    )
    sw_cmp_full_tv = float(
        0.5 * np.sum(np.abs(sw_cmp[penc_sub == 0] - pr_h[penc_sub == 0]), axis=1).mean()
    )
    assert sw_ask_full_tv > 0.15 and sw_cmp_full_tv > 0.15

    # 6. CSuiteGRU + CSuiteTransformer zero-edit, gauge-equivariance, & internal Merged-LoRA checks
    torch.manual_seed(202777)
    x_p_cpu = torch.from_numpy(penc_seqs).long()
    x_ev_cpu = torch.from_numpy(pools["D_eval_dev_seqs"][::24]).long()

    m_gru = build_s_rung_arch("s1_gru_35k").eval()
    with torch.no_grad():
        gru_ref_out = m_gru(x_ev_cpu)
        gru_func_out = functional_forward_flat_params_s_arch(
            m_gru, flatten_state_params(m_gru), x_ev_cpu
        )
        gru_functional_diff = float(torch.max(torch.abs(gru_ref_out - gru_func_out)).item())
        assert gru_functional_diff <= 1e-5
        p_gru_self = F.softmax(m_gru(x_p_cpu), dim=-1).numpy()

    m_gru_zero = apply_s_multilayer_factorized_edit(
        m_gru, "s1_gru_35k", x_p_cpu, p_gru_self
    )
    with torch.no_grad():
        gru_zero_diff = float(
            torch.max(torch.abs(m_gru(x_ev_cpu) - m_gru_zero(x_ev_cpu))).item()
        )
    assert gru_zero_diff == 0.0

    m_gru_head = apply_s_gauge_equivariant_native_head_edit(
        m_gru, "s1_gru_35k", x_p_cpu, pr_h
    )
    m_gru_ml = apply_s_multilayer_factorized_edit(
        m_gru, "s1_gru_35k", x_p_cpu, pr_h
    )
    with torch.no_grad():
        gru_ml_vs_head_diff = float(
            torch.max(
                torch.abs(
                    F.softmax(m_gru_ml(x_ev_cpu), dim=-1)
                    - F.softmax(m_gru_head(x_ev_cpu), dim=-1)
                )
            ).item()
        )
    assert gru_ml_vs_head_diff > 1e-4

    # Exact GRU hidden-unit permutation `(P_0, P_1)` gauge equivariance check!
    h_d = m_gru.gru.hidden_size  # type: ignore[union-attr]
    perm0 = torch.randperm(h_d)
    perm1 = torch.randperm(h_d)
    perm0_3 = torch.cat([perm0, perm0 + h_d, perm0 + 2 * h_d], dim=0)
    perm1_3 = torch.cat([perm1, perm1 + h_d, perm1 + 2 * h_d], dim=0)
    m_gru_perm = copy.deepcopy(m_gru)
    with torch.no_grad():
        m_gru_perm.gru.weight_ih_l0.copy_(m_gru.gru.weight_ih_l0[perm0_3])  # type: ignore[union-attr]
        m_gru_perm.gru.bias_ih_l0.copy_(m_gru.gru.bias_ih_l0[perm0_3])  # type: ignore[union-attr]
        m_gru_perm.gru.weight_hh_l0.copy_(m_gru.gru.weight_hh_l0[perm0_3][:, perm0])  # type: ignore[union-attr]
        m_gru_perm.gru.bias_hh_l0.copy_(m_gru.gru.bias_hh_l0[perm0_3])  # type: ignore[union-attr]
        m_gru_perm.gru.weight_ih_l1.copy_(m_gru.gru.weight_ih_l1[perm1_3][:, perm0])  # type: ignore[union-attr]
        m_gru_perm.gru.bias_ih_l1.copy_(m_gru.gru.bias_ih_l1[perm1_3])  # type: ignore[union-attr]
        m_gru_perm.gru.weight_hh_l1.copy_(m_gru.gru.weight_hh_l1[perm1_3][:, perm1])  # type: ignore[union-attr]
        m_gru_perm.gru.bias_hh_l1.copy_(m_gru.gru.bias_hh_l1[perm1_3])  # type: ignore[union-attr]
        m_gru_perm.ln.weight.copy_(m_gru.ln.weight[perm1])  # type: ignore[union-attr]
        m_gru_perm.ln.bias.copy_(m_gru.ln.bias[perm1])  # type: ignore[union-attr]
        m_gru_perm.head.weight.copy_(m_gru.head.weight[:, perm1])  # type: ignore[union-attr]
    with torch.no_grad():
        gru_pre_gauge_diff = float(
            torch.max(torch.abs(m_gru(x_ev_cpu) - m_gru_perm(x_ev_cpu))).item()
        )
    assert gru_pre_gauge_diff <= 1e-5
    m_gru_perm_ml = apply_s_multilayer_factorized_edit(
        m_gru_perm, "s1_gru_35k", x_p_cpu, pr_h
    )
    with torch.no_grad():
        gru_post_gauge_equiv_diff = float(
            torch.max(
                torch.abs(
                    F.softmax(m_gru_ml(x_ev_cpu), dim=-1)
                    - F.softmax(m_gru_perm_ml(x_ev_cpu), dim=-1)
                )
            ).item()
        )
    assert gru_post_gauge_equiv_diff <= 1e-5, (
        f"GRU post-edit gauge diff={gru_post_gauge_equiv_diff}"
    )

    # Verify Merged-LoRA updates BOTH internal GRU weights AND head weights!
    m_gru_lora, lora_info = run_s_merged_lora_or_adamw_edit(
        m_gru,
        "s1_gru_35k",
        x_p_cpu,
        torch.from_numpy(pr_h),
        mode="merged_lora",
        lora_rank=4,
        steps=12,
    )
    gru_ih1_delta = float(
        torch.linalg.norm(
            m_gru_lora.gru.weight_ih_l1 - m_gru.gru.weight_ih_l1  # type: ignore[union-attr]
        ).item()
    )
    gru_head_delta = float(
        torch.linalg.norm(m_gru_lora.head.weight - m_gru.head.weight).item()  # type: ignore[union-attr]
    )
    assert gru_ih1_delta > 1e-4 and gru_head_delta > 1e-4

    _ = count_unique_params
    return {
        "manifest": manifest,
        "smoke": {
            "rung_id": rung_id,
            "scoped_ruff_exit_0": True,
            "scoped_ruff_files": S_C1E_SCOPED_RUFF_FILES,
            "ast_decrypt_placement": ast_check,
            "manifest_sha256": manifest["manifest_sha256"],
            "escrow_withheld_candidate_sha256": pools[
                "escrow_withheld_candidate_sha256"
            ],
            "all_rungs_verified_param_counts": all_rung_param_summary,
            "all_rungs_manifest_sha256": all_rung_manifest_digests,
            "verified_empty_pairwise_canonical_family_intersections": gp[
                "verified_empty_pairwise_canonical_family_intersections"
            ],
            "escrow_tamper_rejections": escrow_rejections,
            "valid_escrow_sample_meta": valid_meta,
            "undisclosed_160_row_noninterference_verified": True,
            "adapted_log_gap_synthetic_group_size": 48,
            "literal_c1e_additive_gap_synthetic_group_size": gsz_lit,
            "sampled512_exact_prob_noninterference_diff": sampled512_exact_noninterference,
            "intra_wing_same_sign_ask_shift": round(intra_wing_ask_shift, 6),
            "ask_subaction_swap_falsifier_full_tv_jump": round(sw_ask_full_tv, 6),
            "complement_factual_perm_falsifier_full_tv_jump": round(sw_cmp_full_tv, 6),
            "gru_functional_forward_diff": gru_functional_diff,
            "gru_zero_edit_diff": gru_zero_diff,
            "gru_multilayer_vs_head_diff": round(gru_ml_vs_head_diff, 6),
            "gru_hidden_permutation_gauge_equiv_diff": gru_post_gauge_equiv_diff,
            "gru_merged_lora_adapted_matrices": lora_info["adapted_2d_matrices"],
            "gru_merged_lora_ih1_norm_delta": round(gru_ih1_delta, 6),
            "gru_merged_lora_head_norm_delta": round(gru_head_delta, 6),
            "runner_sha256": _sha256_bytes(runner_p.read_bytes()),
            "scientific_module_digests": _compute_scientific_module_digests(
                Path("/repo")
            ),
        },
    }


@app.function(gpu="L4", cpu=4.0, memory=8192, timeout=300)
def verify_s_c1e_gpu_mini_fixture_smoke(rung_id: str) -> dict[str, Any]:
    """CUDA L4 mini-fixture smoke: arm-order reversal invariance (`0.0` diff) + ablations."""
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        S_C1E_REGISTERED_ARMS,
        build_s_c1e_rung_manifest,
        expected_s_c1e_subject_binding,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        run_s_c1e_dev_paradigm_ablations,
        s_c1e_target_probs,
        score_s_c1e_rung_on_split,
        train_s_c1e_subject,
    )

    assert torch.cuda.is_available()
    t0 = time.perf_counter()
    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    manifest = build_s_c1e_rung_manifest(rung_id, global_pools=gp)

    # Pick 1 train_cal block + 1 dev_val block per cell (`52` mini 2-epoch models in /tmp)
    keep_blks: set[str] = set()
    for split_n in ("train_cal", "dev_val"):
        seen_a: set[str] = set()
        for b in manifest["independent_blocks"]:
            if b["split"] == split_n and b["arch_id"] not in seen_a:
                keep_blks.add(str(b["cluster_block_id"]))
                seen_a.add(str(b["arch_id"]))

    mini_man = {
        **manifest,
        "independent_blocks": [
            b
            for b in manifest["independent_blocks"]
            if b["cluster_block_id"] in keep_blks
        ],
        "subjects": [
            s
            for s in manifest["subjects"]
            if s["cluster_block_id"] in keep_blks
        ],
    }

    tr_np = pools["U_train_seqs"].reshape(-1, 8, 12)[::32].reshape(-1, 12)
    qc_np = pools["X_qc_seqs"].reshape(-1, 4, 12)[::8].reshape(-1, 12)
    x_tr = torch.from_numpy(tr_np).long().to("cuda")
    x_qc = torch.from_numpy(qc_np).long().to("cuda")
    recipe = manifest["training_recipe"]

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        cache_b: dict[str, bytes] = {}
        for sp in mini_man["subjects"]:
            bkey = expected_s_c1e_subject_binding(sp, pools["pool_digests"], recipe)
            out_f = tmp_p / f"{sp['subject_id']}.pt"
            if bkey in cache_b:
                out_f.write_bytes(cache_b[bkey])
                continue
            eff_lam = (
                0.0
                if float(sp["u"]) * float(sp["v"]) == 0.0
                else float(sp["world_strength"])
            )
            p_tr = torch.from_numpy(
                s_c1e_target_probs(
                    tr_np, sp["u"], sp["v"], eff_lam, int(sp["sib_id"])
                )
            ).to("cuda")
            p_qc = torch.from_numpy(
                s_c1e_target_probs(
                    qc_np, sp["u"], sp["v"], eff_lam, int(sp["sib_id"])
                )
            ).to("cuda")
            m, qcm = train_s_c1e_subject(
                sp["arch_id"],
                x_tr,
                p_tr,
                x_qc,
                p_qc,
                qc_np,
                int(sp["lineage_seed"]),
                epochs=2,
                batch_size=256,
            )
            buf = io.BytesIO()
            torch.save(
                {
                    "subject_id": sp["subject_id"],
                    "binding_sha256": bkey,
                    "qc": qcm,
                    "qualified": qcm["qualified"],
                    "state_dict": {
                        k: v.detach().cpu() for k, v in m.state_dict().items()
                    },
                },
                buf,
            )
            raw = buf.getvalue()
            cache_b[bkey] = raw
            out_f.write_bytes(raw)

        ev_mini = pools["D_eval_dev_seqs"].reshape(384, 8, 12)[::4].reshape(-1, 12)
        fwd_res = score_s_c1e_rung_on_split(
            "dev_val",
            mini_man,
            tmp_p,
            pools,
            ev_mini,
            device="cuda",
            direct_steps=4,
            arms_order=S_C1E_REGISTERED_ARMS,
        )
        rev_res = score_s_c1e_rung_on_split(
            "dev_val",
            mini_man,
            tmp_p,
            pools,
            ev_mini,
            device="cuda",
            direct_steps=4,
            arms_order=tuple(reversed(S_C1E_REGISTERED_ARMS)),
        )
        _assert_pure_aggregates(fwd_res)
        max_order_diff = 0.0
        for a_k in S_C1E_REGISTERED_ARMS:
            d_tv = abs(
                float(fwd_res["arms"][a_k]["corner_target_full_tv"]["mean"])
                - float(rev_res["arms"][a_k]["corner_target_full_tv"]["mean"])
            )
            max_order_diff = max(max_order_diff, d_tv)
        if max_order_diff > 1e-6:
            raise SC1EGuardError(
                f"Arm-order reversal changed scores by {max_order_diff}!"
            )

        ab_mini = run_s_c1e_dev_paradigm_ablations(
            mini_man, tmp_p, pools, device="cuda"
        )
        _assert_pure_aggregates(ab_mini)

    return {
        "cuda_device_name": torch.cuda.get_device_name(0),
        "n_arms_scored": len(fwd_res["arms"]),
        "forward_vs_reversed_arm_order_max_tv_diff": max_order_diff,
        "ablation_arches_verified": sorted(ab_mini["by_arch"].keys()),
        "gpu_elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _inspect_cached_slots_impl(
    rung_id: str,
    subjects: list[dict[str, Any]],
    ckpt_root: Path,
) -> dict[str, Any]:
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        build_s_c1e_rung_manifest,
        expected_s_c1e_subject_binding,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
    )

    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    man = build_s_c1e_rung_manifest(rung_id, global_pools=gp)
    recipe = man["training_recipe"]

    cached_digests: dict[str, str] = {}
    cached_records: list[dict[str, Any]] = []
    pending_subjects: list[dict[str, Any]] = []

    for sp in subjects:
        sid = str(sp["subject_id"])
        bkey = expected_s_c1e_subject_binding(sp, pools["pool_digests"], recipe)
        out_p = ckpt_root / f"{sid}.pt"
        ok = False
        if out_p.exists():
            try:
                raw = out_p.read_bytes()
                bl = torch.load(
                    io.BytesIO(raw), map_location="cpu", weights_only=True
                )
                if (
                    isinstance(bl, dict)
                    and bl.get("binding_sha256") == bkey
                    and isinstance(bl.get("qualified"), bool)
                    and isinstance(bl.get("state_dict"), dict)
                ):
                    cached_digests[sid] = _sha256_bytes(raw)
                    cached_records.append(
                        {
                            "subject_id": sid,
                            "arch_id": sp["arch_id"],
                            "split": sp["split"],
                            "role": sp["role"],
                            "qualified": bool(bl["qualified"]),
                            "reused_from_cache": True,
                            "qc": bl["qc"],
                        }
                    )
                    ok = True
            except (OSError, RuntimeError, ValueError, KeyError, EOFError):
                ok = False
        if not ok:
            pending_subjects.append(sp)

    pending_unique_bindings = len(
        {
            expected_s_c1e_subject_binding(s, pools["pool_digests"], recipe)
            for s in pending_subjects
        }
    )
    return {
        "cached_digests": cached_digests,
        "cached_records": cached_records,
        "pending_subjects": pending_subjects,
        "pending_unique_bindings": pending_unique_bindings,
    }


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol},
)
def inspect_s_c1e_dev_cached_slots(
    rung_id: str, subjects: list[dict[str, Any]]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    s_c1e_dev_vol.reload()
    out = _inspect_cached_slots_impl(
        rung_id, subjects, Path("/vol/s_c1e_dev/checkpoints") / rung_id
    )
    out["cpu_elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return out


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/vol/s_c1e_sealed": s_c1e_sealed_vol},
)
def inspect_s_c1e_sealed_cached_slots(
    rung_id: str, subjects: list[dict[str, Any]]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    s_c1e_sealed_vol.reload()
    out = _inspect_cached_slots_impl(
        rung_id, subjects, Path("/vol/s_c1e_sealed/checkpoints") / rung_id
    )
    out["cpu_elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return out


def _train_s_c1e_single_block_impl(
    payload: dict[str, Any],
    vol: modal.Volume,
    vol_root: Path,
) -> dict[str, Any]:
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        build_s_c1e_rung_manifest,
        expected_s_c1e_subject_binding,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        s_c1e_target_probs,
        train_s_c1e_subject,
    )

    t0 = time.perf_counter()
    rung_id = str(payload["rung_id"])
    blk_id = str(payload["cluster_block_id"])
    subjects = payload["subjects"]
    assert len(subjects) <= 15

    vol.reload()
    ckpt_dir = vol_root / "checkpoints" / rung_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    man = build_s_c1e_rung_manifest(rung_id, global_pools=gp)
    recipe = man["training_recipe"]

    tr_np = pools["U_train_seqs"]
    qc_np = pools["X_qc_seqs"]
    x_tr = torch.from_numpy(tr_np).long().to("cuda")
    x_qc = torch.from_numpy(qc_np).long().to("cuda")

    mem_cache: dict[str, tuple[bytes, dict[str, Any], bool]] = {}
    records: list[dict[str, Any]] = []
    digests: dict[str, str] = {}
    fresh_trained = 0

    for sp in subjects:
        sid = str(sp["subject_id"])
        bkey = expected_s_c1e_subject_binding(sp, pools["pool_digests"], recipe)
        out_p = ckpt_dir / f"{sid}.pt"
        if out_p.exists():
            try:
                raw_b = out_p.read_bytes()
                bl = torch.load(
                    io.BytesIO(raw_b), map_location="cpu", weights_only=True
                )
                if (
                    isinstance(bl, dict)
                    and bl.get("binding_sha256") == bkey
                    and isinstance(bl.get("qualified"), bool)
                ):
                    digests[sid] = _sha256_bytes(raw_b)
                    records.append(
                        {
                            "subject_id": sid,
                            "arch_id": sp["arch_id"],
                            "split": sp["split"],
                            "role": sp["role"],
                            "qualified": bool(bl["qualified"]),
                            "reused_from_cache": True,
                            "qc": bl["qc"],
                        }
                    )
                    continue
            except (OSError, RuntimeError, ValueError, KeyError, EOFError):
                raw_b = b""

        if bkey in mem_cache:
            raw_m, qcm_m, qual_m = mem_cache[bkey]
            tmp_p = ckpt_dir / f"{sid}.{uuid.uuid4().hex[:8]}.tmp"
            tmp_p.write_bytes(raw_m)
            os.replace(tmp_p, out_p)
            digests[sid] = _sha256_bytes(raw_m)
            records.append(
                {
                    "subject_id": sid,
                    "arch_id": sp["arch_id"],
                    "split": sp["split"],
                    "role": sp["role"],
                    "qualified": qual_m,
                    "reused_from_cache": True,
                    "qc": qcm_m,
                }
            )
            continue

        eff_lam = (
            0.0
            if float(sp["u"]) * float(sp["v"]) == 0.0
            else float(sp["world_strength"])
        )
        p_tr = torch.from_numpy(
            s_c1e_target_probs(tr_np, sp["u"], sp["v"], eff_lam, int(sp["sib_id"]))
        ).to("cuda")
        p_qc = torch.from_numpy(
            s_c1e_target_probs(qc_np, sp["u"], sp["v"], eff_lam, int(sp["sib_id"]))
        ).to("cuda")
        model, qcm = train_s_c1e_subject(
            sp["arch_id"],
            x_tr,
            p_tr,
            x_qc,
            p_qc,
            qc_np,
            int(sp["lineage_seed"]),
            epochs=int(recipe["epochs"]),
            batch_size=int(recipe["batch_size"]),
            lr=float(recipe["lr"]),
            warmup_epochs=int(recipe["warmup_epochs"]),
            weight_decay=float(recipe["weight_decay"]),
            grad_clip_norm=float(recipe["grad_clip_norm"]),
        )
        fresh_trained += 1
        qual = bool(qcm["qualified"])
        blob = {
            "binding_sha256": bkey,
            "qualified": qual,
            "qc": qcm,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        buf = io.BytesIO()
        torch.save(blob, buf)
        raw_new = buf.getvalue()
        tmp_p = ckpt_dir / f"{sid}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_p.write_bytes(raw_new)
        os.replace(tmp_p, out_p)
        mem_cache[bkey] = (raw_new, qcm, qual)
        digests[sid] = _sha256_bytes(raw_new)
        records.append(
            {
                "subject_id": sid,
                "arch_id": sp["arch_id"],
                "split": sp["split"],
                "role": sp["role"],
                "qualified": qual,
                "reused_from_cache": False,
                "qc": qcm,
            }
        )

    vol.commit()
    return {
        "rung_id": rung_id,
        "cluster_block_id": blk_id,
        "fresh_unique_models_trained": fresh_trained,
        "gpu_elapsed_sec": round(time.perf_counter() - t0, 3),
        "records": records,
        "digests": digests,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=900,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol},
)
def train_s_c1e_dev_block_l4(payload: dict[str, Any]) -> dict[str, Any]:
    return _train_s_c1e_single_block_impl(
        payload, s_c1e_dev_vol, Path("/vol/s_c1e_dev")
    )


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=1320,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol},
)
def train_s_c1e_dev_block_l40s(payload: dict[str, Any]) -> dict[str, Any]:
    return _train_s_c1e_single_block_impl(
        payload, s_c1e_dev_vol, Path("/vol/s_c1e_dev")
    )


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=900,
    volumes={"/vol/s_c1e_sealed": s_c1e_sealed_vol},
)
def train_s_c1e_sealed_block_l4(payload: dict[str, Any]) -> dict[str, Any]:
    return _train_s_c1e_single_block_impl(
        payload, s_c1e_sealed_vol, Path("/vol/s_c1e_sealed")
    )


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=1320,
    volumes={"/vol/s_c1e_sealed": s_c1e_sealed_vol},
)
def train_s_c1e_sealed_block_l40s(payload: dict[str, Any]) -> dict[str, Any]:
    return _train_s_c1e_single_block_impl(
        payload, s_c1e_sealed_vol, Path("/vol/s_c1e_sealed")
    )


def _evaluate_s_c1e_dev_impl(rung_id: str) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        build_s_c1e_rung_manifest,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        run_s_c1e_dev_paradigm_ablations,
        score_s_c1e_rung_on_split,
    )

    t0 = time.perf_counter()
    s_c1e_dev_vol.reload()
    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    manifest = build_s_c1e_rung_manifest(rung_id, global_pools=gp)
    ckpt_dir = Path("/vol/s_c1e_dev/checkpoints") / rung_id

    dev_cal_subs = [
        s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
    ]
    _assert_exact_checkpoint_file_bijection(ckpt_dir, dev_cal_subs)

    prior_ctx: dict[str, Any] | None = None
    k_ord = int(manifest["rung_order"])
    if k_ord >= 2:
        pr_id = f"S{k_ord - 1}"
        pr_dir = Path("/vol/s_c1e_dev/checkpoints") / pr_id
        if pr_dir.exists():
            prior_ctx = {
                "manifest": build_s_c1e_rung_manifest(pr_id, global_pools=gp),
                "ckpt_root": pr_dir,
                "pools": get_s_c1e_rung_pools(pr_id, global_pools=gp),
            }

    dev_res = score_s_c1e_rung_on_split(
        "dev_val",
        manifest,
        ckpt_dir,
        pools,
        pools["D_eval_dev_seqs"],
        device="cuda",
        prior_rung_context=prior_ctx,
    )
    ab_res = run_s_c1e_dev_paradigm_ablations(
        manifest, ckpt_dir, pools, device="cuda"
    )
    _assert_pure_aggregates(dev_res)
    _assert_pure_aggregates(ab_res)
    return {
        "dev_evaluation": dev_res,
        "paradigm_ablations_dev": ab_res,
        "gpu_elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=960,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol},
)
def evaluate_s_c1e_dev_l4(rung_id: str) -> dict[str, Any]:
    return _evaluate_s_c1e_dev_impl(rung_id)


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=1440,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol},
)
def evaluate_s_c1e_dev_l40s(rung_id: str) -> dict[str, Any]:
    return _evaluate_s_c1e_dev_impl(rung_id)


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={"/vol/s_c1e_dev": s_c1e_dev_vol},
)
def prepare_s_c1e_dummy_preflight_gpu(
    rung_id: str,
    freeze_commit_sha: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    """Verify `5/5` pre-claim public tampers + `3` escrow tampers + full 18-arm surrogate."""
    import sys

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        draw_stratified_384_family_row_indices,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        score_s_c1e_rung_on_split,
    )

    t0 = time.perf_counter()
    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    res_seqs = pools["escrow_withheld_candidate_seqs"]
    drawn_idx = draw_stratified_384_family_row_indices(res_seqs, draw_seed=20270601)

    field_name = f"s_c1e_{rung_id.lower()}_audit_reserve_row_indices"
    op_bytes = json.dumps({field_name: drawn_idx}).encode("utf-8")
    comm = _sha256_bytes(op_bytes)
    aad_s = (
        f"{PINNED_ESCROW_SCHEMA}|{rung_id}|{freeze_commit_sha}|"
        f"{expected_reserve_sha256}|{expected_manifest_sha256}"
    )

    fake_64 = os.urandom(64)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_64.hex()}
    iv = os.urandom(12)
    ct = AESGCM(fake_64[32:]).encrypt(iv, op_bytes, aad_s.encode("ascii"))
    env_p = Path(f"/tmp/s_c1e_{rung_id.lower()}_dummy_escrow.json")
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
                    S_C1E_SCIENTIFIC_MODULES[-1]: "4" * 64,
                }
            },
        ),
    ]
    base_kw: dict[str, Any] = {
        "repo_root": Path("/repo"),
        "rung_id": rung_id,
        "env_path": env_p,
        "freeze_commit_sha": freeze_commit_sha,
        "expected_commitment_sha256": comm,
        "expected_runner_sha256": expected_runner_sha256,
        "expected_manifest_sha256": expected_manifest_sha256,
        "expected_reserve_sha256": expected_reserve_sha256,
        "expected_ciphertext_file_sha256": ct_file_sha,
        "expected_module_digests": expected_module_digests,
        "env": fake_env,
    }
    rejected = 0
    for _tname, patch in tamper_cases:
        try:
            _verify_s_c1e_pre_claim_public_pins(**{**base_kw, **patch})
            raise RuntimeError(f"Tamper {_tname} unexpectedly passed!")
        except SC1EGuardError:
            rejected += 1
    assert rejected == 5

    manifest, _, _, _ = _verify_s_c1e_pre_claim_public_pins(**base_kw)

    # Verify unstratified [0..3071] draw is rejected inside `_decrypt_and_verify_s_c1e_escrow`
    bad_op = json.dumps({field_name: list(range(3072))}).encode("utf-8")
    bad_comm = _sha256_bytes(bad_op)
    bad_ct = AESGCM(fake_64[32:]).encrypt(iv, bad_op, aad_s.encode("ascii"))
    bad_p = Path(f"/tmp/s_c1e_{rung_id.lower()}_bad_unstrat.json")
    bad_p.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": iv.hex(),
                "aad_base64": base64.b64encode(aad_s.encode("ascii")).decode("ascii"),
                "ciphertext_and_tag_base64": base64.b64encode(bad_ct).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    try:
        _decrypt_and_verify_s_c1e_escrow(
            bad_p, rung_id, res_seqs, bad_comm, aad_s, env=fake_env
        )
        raise RuntimeError("Unstratified draw unexpectedly accepted!")
    except SC1EGuardError:
        pass

    rids_dec, _ = _decrypt_and_verify_s_c1e_escrow(
        env_p, rung_id, res_seqs, comm, aad_s, env=fake_env
    )
    s_c1e_dev_vol.reload()
    surr = score_s_c1e_rung_on_split(
        "dev_val",
        manifest,
        Path("/vol/s_c1e_dev/checkpoints") / rung_id,
        pools,
        res_seqs[rids_dec],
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
        if len(pci) != 8:
            raise SC1EGuardError(f"Expected 8 paired_control_intervals on {g_arm}")

    return {
        "pre_claim_public_tamper_rejections": rejected,
        "surrogate_dry_run_ok": True,
        "paired_control_intervals_all_4_complete_arms_verified": True,
        "n_arms_scored": len(surr["arms"]),
        "gpu_elapsed_sec": round(time.perf_counter() - t0, 3),
        "dummy_commitment": comm,
        "dummy_ct_b64": base64.b64encode(ct).decode("ascii"),
        "dummy_iv_hex": iv.hex(),
        "dummy_aad_str": aad_s,
        "dummy_fake_secret_hex": fake_64.hex(),
    }


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=DUMMY_CPU_TIMEOUT_SEC,
    volumes={"/vol/dummy": dummy_vol},
)
def _s_c1e_dummy_race_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
    )

    t0 = time.perf_counter()
    rung_id = str(payload["rung_id"])
    gp = generate_s_c1e_global_family_pools()
    pools = get_s_c1e_rung_pools(rung_id, global_pools=gp)
    env_p = Path(f"/tmp/s_c1e_{rung_id.lower()}_race_dummy.json")
    env_p.write_text(
        json.dumps(
            {
                "key_binding": PINNED_KEY_BINDING,
                "iv_hex": payload["dummy_iv_hex"],
                "aad_base64": base64.b64encode(
                    payload["dummy_aad_str"].encode("ascii")
                ).decode("ascii"),
                "ciphertext_and_tag_base64": payload["dummy_ct_b64"],
            }
        ),
        encoding="utf-8",
    )
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: payload["dummy_fake_secret_hex"]}
    opens = 0
    scores = 0

    def _cb() -> dict[str, Any]:
        nonlocal opens, scores
        rids, meta = _decrypt_and_verify_s_c1e_escrow(
            env_p,
            rung_id,
            pools["escrow_withheld_candidate_seqs"],
            payload["dummy_commitment"],
            payload["dummy_aad_str"],
            env=fake_env,
        )
        opens += 1
        time.sleep(0.35)
        scores += 1
        return {"rows_verified": len(rids), "meta": meta}

    try:
        out = _execute_durable_claim(
            Path("/vol/dummy"),
            dummy_vol,
            claim_registry_dict,
            payload["namespace"],
            payload["dummy_commitment"],
            _cb,
        )
        status = "WINNER" if out["fresh_evaluation_executed"] else "CACHED"
    except SC1EGuardError:
        status = "REJECTED_CONTENDER"

    return {
        "status": status,
        "opens": opens,
        "scores": scores,
        "cpu_elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _execute_private_oneshot_s_c1e_audit_impl(
    rung_id: str,
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_sealed_checkpoints_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    """Guarded `0 -> 1` one-shot `S_k` confirmatory audit (`_decrypt` strictly inside cb)."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        build_s_c1e_rung_manifest,
        generate_s_c1e_global_family_pools,
        get_s_c1e_rung_pools,
        score_s_c1e_rung_on_split,
    )

    env_path = Path(f"/evaluator/s-c1e-{rung_id.lower()}-v1.sealed.json")
    manifest, pools, aad_str, act_mods = _verify_s_c1e_pre_claim_public_pins(
        Path("/repo"),
        rung_id,
        env_path,
        freeze_commit_sha,
        expected_commitment_sha256,
        expected_runner_sha256,
        expected_manifest_sha256,
        expected_reserve_sha256,
        expected_ciphertext_file_sha256,
        expected_module_digests,
    )

    s_c1e_sealed_vol.reload()
    ckpt_root = Path("/vol/s_c1e_sealed/checkpoints") / rung_id
    sealed_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
    _assert_exact_checkpoint_file_bijection(ckpt_root, sealed_subs)

    dmap: dict[str, str] = {}
    for s in sealed_subs:
        p = ckpt_root / f"{s['subject_id']}.pt"
        if not p.exists():
            raise SC1EGuardError(f"Missing sealed checkpoint {p}")
        dmap[s["subject_id"]] = _sha256_bytes(p.read_bytes())
    assert len(dmap) == int(manifest["counts"]["sealed_test_slots"])
    n_eq_pairs = _assert_paired_boundary_source_digests_equal(sealed_subs, dmap)
    assert n_eq_pairs == int(manifest["counts"]["sealed_test_same_sign_counterfactual_pairs"])
    act_ckpt_agg = sha256_canonical_json(dmap)
    if act_ckpt_agg != expected_sealed_checkpoints_sha256:
        raise SC1EGuardError(
            f"Sealed checkpoints SHA {act_ckpt_agg} != {expected_sealed_checkpoints_sha256}"
        )

    prior_ctx: dict[str, Any] | None = None
    k_ord = int(manifest["rung_order"])
    if k_ord >= 2:
        pr_id = f"S{k_ord - 1}"
        pr_dir = Path("/vol/s_c1e_sealed/checkpoints") / pr_id
        if pr_dir.exists():
            gp = generate_s_c1e_global_family_pools()
            prior_ctx = {
                "manifest": build_s_c1e_rung_manifest(pr_id, global_pools=gp),
                "ckpt_root": pr_dir,
                "pools": get_s_c1e_rung_pools(pr_id, global_pools=gp),
            }

    def _run_private_evaluation_once() -> dict[str, Any]:
        t0 = time.perf_counter()
        rids, escrow_rec = _decrypt_and_verify_s_c1e_escrow(
            env_path,
            rung_id,
            pools["escrow_withheld_candidate_seqs"],
            expected_commitment_sha256,
            aad_str,
        )
        eval_seqs = pools["escrow_withheld_candidate_seqs"][rids]
        scored = score_s_c1e_rung_on_split(
            "sealed_test",
            manifest,
            ckpt_root,
            pools,
            eval_seqs,
            device="cuda",
            prior_rung_context=prior_ctx,
        )
        return {
            "schema_version": "muat_zoo1_s_c1e_sealed_confirmatory_receipt_v1",
            "rung_id": rung_id,
            "freeze_commit_sha": freeze_commit_sha,
            "runner_script_sha256_verified": expected_runner_sha256,
            "scientific_module_digests_verified": act_mods,
            "manifest_sha256_verified": expected_manifest_sha256,
            "reserve_sha256_verified": expected_reserve_sha256,
            "ciphertext_file_sha256_verified": expected_ciphertext_file_sha256,
            "sealed_checkpoints_sha256_verified": act_ckpt_agg,
            "same_sign_byte_identical_boundary_source_pairs": n_eq_pairs,
            "escrow_receipt": escrow_rec,
            "evaluation_elapsed_sec": round(time.perf_counter() - t0, 3),
            "sealed_confirmatory_evaluation": scored,
        }

    ns = f"prod_zoo1_s_c1e_{rung_id.lower()}_v1"
    return _execute_durable_claim(
        Path("/vol/s_c1e_sealed"),
        s_c1e_sealed_vol,
        claim_registry_dict,
        ns,
        expected_commitment_sha256,
        _run_private_evaluation_once,
    )


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=960,
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
    volumes={
        "/vol/s_c1e_sealed": s_c1e_sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
)
def execute_private_oneshot_s_c1e_audit_l4(
    rung_id: str,
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_sealed_checkpoints_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    return _execute_private_oneshot_s_c1e_audit_impl(
        rung_id,
        freeze_commit_sha,
        expected_commitment_sha256,
        expected_runner_sha256,
        expected_manifest_sha256,
        expected_reserve_sha256,
        expected_ciphertext_file_sha256,
        expected_sealed_checkpoints_sha256,
        expected_module_digests,
    )


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=1440,
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
    volumes={
        "/vol/s_c1e_sealed": s_c1e_sealed_vol,
        "/evaluator": vault_vol.read_only(),
    },
)
def execute_private_oneshot_s_c1e_audit_l40s(
    rung_id: str,
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_ciphertext_file_sha256: str,
    expected_sealed_checkpoints_sha256: str,
    expected_module_digests: dict[str, str],
) -> dict[str, Any]:
    return _execute_private_oneshot_s_c1e_audit_impl(
        rung_id,
        freeze_commit_sha,
        expected_commitment_sha256,
        expected_runner_sha256,
        expected_manifest_sha256,
        expected_reserve_sha256,
        expected_ciphertext_file_sha256,
        expected_sealed_checkpoints_sha256,
        expected_module_digests,
    )


def _single_block_payloads(
    rung_id: str, subjects: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_blk: dict[str, list[dict[str, Any]]] = {}
    for s in subjects:
        by_blk.setdefault(str(s["cluster_block_id"]), []).append(s)
    return [
        {"rung_id": rung_id, "cluster_block_id": bk, "subjects": by_blk[bk]}
        for bk in sorted(by_blk.keys())
    ]


def _verify_local_rung_manifest(rung_id: str, man_path: Path) -> dict[str, Any]:
    if not man_path.exists():
        raise SC1EGuardError(f"Missing local manifest {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    man_body_recomp = _sha256_bytes(
        json.dumps(
            {k: v for k, v in manifest.items() if k != "manifest_sha256"},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    )
    if manifest.get("manifest_sha256") != man_body_recomp:
        raise SC1EGuardError("Canonical manifest_sha256 self-check mismatch!")
    if (
        rung_id not in PINNED_PREOPEN_MANIFEST_BY_RUNG
        or manifest["manifest_sha256"] != PINNED_PREOPEN_MANIFEST_BY_RUNG[rung_id]
    ):
        raise SC1EGuardError(f"Manifest mismatch vs pinned {rung_id} co-sign!")
    if (
        rung_id not in PINNED_PREOPEN_RESERVE_BY_RUNG
        or manifest.get("pool_digests", {}).get("escrow_withheld_candidate_sha256")
        != PINNED_PREOPEN_RESERVE_BY_RUNG[rung_id]
    ):
        raise SC1EGuardError(f"Reserve mismatch vs pinned {rung_id} co-sign!")
    return manifest


def _run_guarded_single_block_subbatches(
    rung_id: str,
    pending_subjects: list[dict[str, Any]],
    shard_modal_fn: modal.Function,
    c1e_ledger_path: Path,
    s_ledger_path: Path,
    stage_prefix: str,
    downstream_rung_reserve_usd: float,
    partial_receipt_path: Path,
    prior_digests: Mapping[str, str],
    prior_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    block_tasks = _single_block_payloads(rung_id, pending_subjects)
    rate_hr = _rung_rate_usd_per_hr(rung_id)
    t_sec = SHARD_TIMEOUT_BY_RUNG_SEC[rung_id]
    single_ub = _worker_batch_upper_bound_usd(1, t_sec, rate_hr)

    completed_results: list[dict[str, Any]] = []
    accum_digests = dict(prior_digests)
    accum_records = list(prior_records)
    idx = 0
    sub_idx = 0
    max_batch_used = 0

    while idx < len(block_tasks):
        cur_bill = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        avail_comb = (
            HARD_COMBINED_C1E_PLUS_S_CAP_USD
            - float(cur_bill["combined_effective_spent_usd"])
            - float(downstream_rung_reserve_usd)
        )
        avail_rung = (
            RUNG_SUBCAP_USD[rung_id]
            - float(cur_bill["active_rung_effective_spent_usd"])
            - float(downstream_rung_reserve_usd)
        )
        avail = min(avail_comb, avail_rung)
        max_affordable = math.floor(avail / single_ub + 1e-9)
        if max_affordable < 1:
            partial_receipt_path.write_text(
                json.dumps(
                    {
                        "status": "COST_GATE_STOP_BEFORE_SUBBATCH",
                        "rung_id": rung_id,
                        "stage_prefix": stage_prefix,
                        "completed_blocks_in_run": idx,
                        "total_pending_blocks": len(block_tasks),
                        "retained_completed_slots": len(accum_records),
                        "retained_digests_count": len(accum_digests),
                        "billing_summary": cur_bill,
                        "required_single_worker_upper_bound_usd": single_ub,
                        "downstream_rung_reserve_usd": downstream_rung_reserve_usd,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            raise SC1EGuardError(
                f"Insufficient worst-case headroom for '{rung_id}:{stage_prefix}': {cur_bill}"
            )

        n_sub = min(
            len(block_tasks) - idx,
            MAX_CONCURRENT_SHARD_WORKERS,
            max_affordable,
        )
        max_batch_used = max(max_batch_used, n_sub)
        sub_tasks = block_tasks[idx : idx + n_sub]
        entry_id, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage=f"{stage_prefix}_subbatch_{sub_idx:02d}_{n_sub}w",
            n_workers=n_sub,
            timeout_sec=t_sec,
            rate_usd_per_hr=rate_hr,
            downstream_rung_reserve_usd=downstream_rung_reserve_usd,
        )
        t_b0 = time.perf_counter()
        sub_res = list(shard_modal_fn.map(sub_tasks))
        sub_wall = time.perf_counter() - t_b0
        per_worker_floor = sub_wall / float(max(1, n_sub))
        elapsed_list = [
            max(float(r["gpu_elapsed_sec"]), per_worker_floor) for r in sub_res
        ]
        _finalize_s_stage_after_return(
            s_ledger_path, entry_id, elapsed_list, rate_usd_per_hr=rate_hr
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
    rung: str = "S1",
    mode: str = "build-manifest-and-smoke",
    freeze_commit_sha: str = "",
    commitment_sha256: str = "",
    ciphertext_file_sha256: str = "",
    confirm_astra_s_sentinel_approved: bool = False,
    confirm_astra_s_dev_remaining_approved: bool = False,
    confirm_astra_s_sealed_gen_approved: bool = False,
    confirm_astra_s_oneshot_approved: bool = False,
) -> None:
    rung_id = rung.strip().upper()
    if rung_id not in ALLOWED_RUNGS:
        raise SC1EGuardError(f"Unsupported --rung {rung!r}; expected one of {ALLOWED_RUNGS}")

    out_dir = REPO_ROOT / "milestones/06_empirical_and_open_llms"
    rl = rung_id.lower()
    c1e_ledger_path = out_dir / "zoo1_c1e_billing_ledger.json"
    s_ledger_path = out_dir / "zoo1_s_c1e_billing_ledger.json"

    man_path = out_dir / f"zoo1_s_c1e_{rl}_manifest.json"
    smoke_path = out_dir / f"zoo1_s_c1e_{rl}_preopen_smoke.json"
    sent_path = out_dir / f"zoo1_s_c1e_{rl}_sentinel_receipt.json"
    dev_train_path = out_dir / f"zoo1_s_c1e_{rl}_dev_training_receipt.json"
    dev_res_path = out_dir / f"zoo1_s_c1e_{rl}_dev_results.json"
    ab_path = out_dir / f"zoo1_s_c1e_{rl}_paradigm_ablations_dev.json"
    pre_path = out_dir / f"zoo1_s_c1e_{rl}_oneshot_preflight.json"
    sckpt_path = out_dir / f"zoo1_s_c1e_{rl}_sealed_checkpoints_receipt.json"
    conf_path = out_dir / f"zoo1_s_c1e_{rl}_sealed_confirmatory_results.json"

    rate_hr = _rung_rate_usd_per_hr(rung_id)
    is_l40s = RUNG_GPU_TIER[rung_id] == "L40S"
    dev_shard_fn = train_s_c1e_dev_block_l40s if is_l40s else train_s_c1e_dev_block_l4
    sealed_shard_fn = (
        train_s_c1e_sealed_block_l40s if is_l40s else train_s_c1e_sealed_block_l4
    )
    dev_eval_fn = evaluate_s_c1e_dev_l40s if is_l40s else evaluate_s_c1e_dev_l4
    oneshot_fn = (
        execute_private_oneshot_s_c1e_audit_l40s
        if is_l40s
        else execute_private_oneshot_s_c1e_audit_l4
    )

    if mode == "refresh-cpu-pins":
        prior_smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
        eid_cpu, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="refresh_cpu_pins_and_ruff",
            n_workers=1,
            timeout_sec=300,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        t_c0 = time.perf_counter()
        res = build_s_c1e_manifest_and_cpu_smoke.remote(rung_id)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_cpu,
            [time.perf_counter() - t_c0],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        _ = _verify_local_rung_manifest(rung_id, man_path)
        bill_now = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        smoke_full = {
            **res["smoke"],
            "cuda_l4_mini_fixture_smoke": prior_smoke["cuda_l4_mini_fixture_smoke"],
            "live_combined_billing_snapshot": bill_now,
        }
        smoke_path.write_text(
            json.dumps(smoke_full, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(smoke_full, indent=2, sort_keys=True))
        return

    if mode == "build-manifest-and-smoke":
        eid_cpu, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="build_manifest_and_cpu_smoke",
            n_workers=1,
            timeout_sec=300,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        t_c0 = time.perf_counter()
        res = build_s_c1e_manifest_and_cpu_smoke.remote(rung_id)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_cpu,
            [time.perf_counter() - t_c0],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        eid_gpu, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="cuda_l4_mini_fixture_smoke",
            n_workers=1,
            timeout_sec=300,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )
        t_g0 = time.perf_counter()
        gpu_mini = verify_s_c1e_gpu_mini_fixture_smoke.remote(rung_id)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_gpu,
            [max(float(gpu_mini["gpu_elapsed_sec"]), time.perf_counter() - t_g0)],
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )

        bill_now = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        smoke_full = {
            **res["smoke"],
            "cuda_l4_mini_fixture_smoke": gpu_mini,
            "live_combined_billing_snapshot": bill_now,
        }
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

    if mode == "run-sentinel-only":
        if not confirm_astra_s_sentinel_approved:
            raise SC1EGuardError(
                f"Refusing {rung_id} run-sentinel-only without --confirm-astra-s-sentinel-approved"
            )
        manifest = _verify_local_rung_manifest(rung_id, man_path)
        sent_blks = set(manifest["sentinel_block_ids"])
        sent_subs = [
            s
            for s in manifest["subjects"]
            if s["split"] == "dev_val" and s["cluster_block_id"] in sent_blks
        ]
        sent_tasks = _single_block_payloads(rung_id, sent_subs)
        eid, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="cold_sentinel_wave0",
            n_workers=len(sent_tasks),
            timeout_sec=SHARD_TIMEOUT_BY_RUNG_SEC[rung_id],
            rate_usd_per_hr=rate_hr,
        )
        t_s0 = time.perf_counter()
        s_res = list(dev_shard_fn.map(sent_tasks))
        s_wall = time.perf_counter() - t_s0
        per_w_floor = s_wall / float(max(1, len(sent_tasks)))
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid,
            [max(float(r["gpu_elapsed_sec"]), per_w_floor) for r in s_res],
            rate_usd_per_hr=rate_hr,
        )

        s_records = [rc for r in s_res for rc in r["records"]]
        s_digests = {k: v for r in s_res for k, v in r["digests"].items()}
        eq_pairs = _assert_paired_boundary_source_digests_equal(sent_subs, s_digests)
        s_qual = sum(1 for rc in s_records if rc["qualified"])
        s_rate = float(s_qual) / float(len(s_records))
        cold_trained = sum(int(r["fresh_unique_models_trained"]) for r in s_res)
        cold_gpu_sec = sum(float(r["gpu_elapsed_sec"]) for r in s_res)

        if not sent_path.exists() and cold_trained == 13 * len(sent_tasks):
            per_model_sec = cold_gpu_sec / float(cold_trained)
            rem_unique = (
                int(manifest["counts"]["train_cal_unique_checkpoints"])
                + int(manifest["counts"]["dev_val_unique_checkpoints"])
                + int(manifest["counts"]["sealed_test_unique_checkpoints"])
                - cold_trained
            )
            rem_train_usd = (rem_unique * per_model_sec * 1.15 / 3600.0) * rate_hr
            bill_mid = compute_effective_combined_c1e_plus_s_spend_summary(
                c1e_ledger_path, s_ledger_path, active_rung=rung_id
            )
            sent_rec = {
                "schema_version": "muat_zoo1_s_c1e_sentinel_receipt_v1",
                "rung_id": rung_id,
                "manifest_sha256_verified": manifest["manifest_sha256"],
                "sentinel_blocks": sorted(sent_blks),
                "cold_fresh_unique_models_trained": cold_trained,
                "sentinel_total_slots": len(s_records),
                "sentinel_qualified_slots": s_qual,
                "sentinel_qualification_rate": round(s_rate, 6),
                "same_sign_byte_identical_source_pairs": eq_pairs,
                "cold_gpu_elapsed_sec_sum": round(cold_gpu_sec, 4),
                "cold_sec_per_unique_model": round(per_model_sec, 4),
                "projected_remaining_rung_train_plus_eval_usd": round(
                    rem_train_usd + 0.35, 4
                ),
                "billing_after_sentinel": bill_mid,
            }
            sent_path.write_text(
                json.dumps(sent_rec, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        elif not sent_path.exists():
            raise SC1EGuardError(
                f"Expected cold sentinel ({13 * len(sent_tasks)} models), got {cold_trained}!"
            )

        if s_rate < MIN_COHORT_QUAL_RATE:
            raise SC1EGuardError(f"{rung_id} sentinel QC {s_rate:.3f} < 0.85!")
        print(sent_path.read_text(encoding="utf-8"))
        return

    if mode == "run-dev-remaining":
        if not confirm_astra_s_dev_remaining_approved:
            raise SC1EGuardError(
                f"Refusing {rung_id} run-dev-remaining without --confirm-astra-s-dev-remaining-approved"
            )
        manifest = _verify_local_rung_manifest(rung_id, man_path)
        if not sent_path.exists():
            raise SC1EGuardError(f"Missing {sent_path}; run-sentinel-only first!")

        dev_cal_subs = [
            s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
        ]
        eval_ub = _worker_batch_upper_bound_usd(
            1, EVAL_TIMEOUT_BY_RUNG_SEC[rung_id], rate_hr
        )
        eid_ins, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="inspect_dev_cache",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
            downstream_rung_reserve_usd=eval_ub,
        )
        insp = inspect_s_c1e_dev_cached_slots.remote(rung_id, dev_cal_subs)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_ins,
            [float(insp["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        all_digests = dict(insp["cached_digests"])
        all_records = list(insp["cached_records"])
        pending_subs = insp["pending_subjects"]
        fresh_trained = 0
        max_subbatch = 0

        if pending_subs:
            sub_res, max_subbatch = _run_guarded_single_block_subbatches(
                rung_id=rung_id,
                pending_subjects=pending_subs,
                shard_modal_fn=dev_shard_fn,
                c1e_ledger_path=c1e_ledger_path,
                s_ledger_path=s_ledger_path,
                stage_prefix="dev_remaining",
                downstream_rung_reserve_usd=eval_ub,
                partial_receipt_path=dev_train_path,
                prior_digests=all_digests,
                prior_records=all_records,
            )
            for r in sub_res:
                all_digests.update(r["digests"])
                all_records.extend(r["records"])
                fresh_trained += int(r["fresh_unique_models_trained"])

        expected_slots = int(manifest["counts"]["train_cal_slots"]) + int(
            manifest["counts"]["dev_val_slots"]
        )
        assert len(all_digests) == expected_slots and len(all_records) == expected_slots

        cal_recs = [rc for rc in all_records if rc["split"] == "train_cal"]
        dev_recs = [rc for rc in all_records if rc["split"] == "dev_val"]
        cal_q = sum(1 for rc in cal_recs if rc["qualified"])
        dev_q = sum(1 for rc in dev_recs if rc["qualified"])
        cal_rate = float(cal_q) / float(len(cal_recs))
        dev_rate = float(dev_q) / float(len(dev_recs))
        cal_eq = _assert_paired_boundary_source_digests_equal(
            [s for s in dev_cal_subs if s["split"] == "train_cal"], all_digests
        )
        dev_eq = _assert_paired_boundary_source_digests_equal(
            [s for s in dev_cal_subs if s["split"] == "dev_val"], all_digests
        )
        agg_sha = _sha256_bytes(
            json.dumps(all_digests, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        )
        bill_pre_eval = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        train_receipt = {
            "schema_version": "muat_zoo1_s_c1e_dev_training_receipt_v1",
            "rung_id": rung_id,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "dev_cal_checkpoints_agg_sha256": agg_sha,
            "fresh_unique_models_trained_in_run": fresh_trained,
            "reused_cached_slots_count": len(insp["cached_records"]),
            "max_concurrent_workers_dispatched": max_subbatch,
            "train_cal_qualified": cal_q,
            "train_cal_total": len(cal_recs),
            "train_cal_qualification_rate": round(cal_rate, 6),
            "dev_val_qualified": dev_q,
            "dev_val_total": len(dev_recs),
            "dev_val_qualification_rate": round(dev_rate, 6),
            "qc_by_strata": _qc_strata_summary(all_records),
            "same_sign_byte_identical_source_pairs_train_cal": cal_eq,
            "same_sign_byte_identical_source_pairs_dev_val": dev_eq,
            "billing_before_dev_eval": bill_pre_eval,
        }
        dev_train_path.write_text(
            json.dumps(train_receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if cal_rate < MIN_COHORT_QUAL_RATE or dev_rate < MIN_COHORT_QUAL_RATE:
            raise SC1EGuardError(
                f"{rung_id} QC gate failed: cal={cal_rate:.3f}, dev={dev_rate:.3f}"
            )

        eid_ev, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="dev_eval_and_ablations",
            n_workers=1,
            timeout_sec=EVAL_TIMEOUT_BY_RUNG_SEC[rung_id],
            rate_usd_per_hr=rate_hr,
        )
        ev_out = dev_eval_fn.remote(rung_id)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_ev,
            [float(ev_out["gpu_elapsed_sec"])],
            rate_usd_per_hr=rate_hr,
        )

        bill_end = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        dev_payload = {
            "schema_version": "muat_zoo1_s_c1e_dev_results_v1",
            "rung_id": rung_id,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "dev_cal_checkpoints_agg_sha256": agg_sha,
            "dev_training_qc_summary": {
                "train_cal_qualified": f"{cal_q}/{len(cal_recs)}",
                "dev_val_qualified": f"{dev_q}/{len(dev_recs)}",
            },
            "billing_after_dev_eval": bill_end,
            "dev_evaluation": ev_out["dev_evaluation"],
        }
        dev_res_path.write_text(
            json.dumps(dev_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        ab_path.write_text(
            json.dumps(ev_out["paradigm_ablations_dev"], indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                dev_payload["dev_evaluation"]["gate_evaluations"],
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "dummy-preflight":
        if not freeze_commit_sha:
            raise SC1EGuardError("dummy-preflight requires --freeze-commit-sha")
        manifest = _verify_local_rung_manifest(rung_id, man_path)
        runner_sha = _sha256_bytes(
            (REPO_ROOT / "milestones/scripts/modal_zoo1_s_c1e_runner.py").read_bytes()
        )
        mod_digests = _compute_scientific_module_digests(REPO_ROOT)
        race_ub = _worker_batch_upper_bound_usd(
            3, DUMMY_CPU_TIMEOUT_SEC, CPU_HELPER_CONTAINER_USD_PER_HR
        )

        eid_pg, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="dummy_preflight_gpu_surrogate",
            n_workers=1,
            timeout_sec=600,
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
            downstream_rung_reserve_usd=race_ub,
        )
        prep = prepare_s_c1e_dummy_preflight_gpu.remote(
            rung_id,
            freeze_commit_sha,
            runner_sha,
            manifest["manifest_sha256"],
            manifest["pool_digests"]["escrow_withheld_candidate_sha256"],
            mod_digests,
        )
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_pg,
            [float(prep["gpu_elapsed_sec"])],
            rate_usd_per_hr=FULL_L4_CONTAINER_USD_PER_HR,
        )

        eid_rc, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="dummy_preflight_cpu_race",
            n_workers=3,
            timeout_sec=DUMMY_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        ns_dummy = f"dummy_s_c1e_{rl}_{uuid.uuid4().hex[:10]}"
        w_pay = {**prep, "rung_id": rung_id, "namespace": ns_dummy}
        race_2 = list(_s_c1e_dummy_race_worker.map([w_pay, w_pay]))
        retry_1 = _s_c1e_dummy_race_worker.remote(w_pay)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_rc,
            [
                float(race_2[0]["cpu_elapsed_sec"]),
                float(race_2[1]["cpu_elapsed_sec"]),
                float(retry_1["cpu_elapsed_sec"]),
            ],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        tot_opens = sum(int(x["opens"]) for x in [*race_2, retry_1])
        tot_scores = sum(int(x["scores"]) for x in [*race_2, retry_1])
        if tot_opens != 1 or tot_scores != 1 or retry_1["status"] != "CACHED":
            raise SC1EGuardError(f"Dummy race failed: {race_2} / {retry_1}")

        bill_pf = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        pf_out = {
            "schema_version": "muat_zoo1_s_c1e_oneshot_preflight_v1",
            "rung_id": rung_id,
            "freeze_commit_sha": freeze_commit_sha,
            "runner_sha256_verified": runner_sha,
            "scientific_module_digests_verified": mod_digests,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "reserve_sha256_verified": manifest["pool_digests"][
                "escrow_withheld_candidate_sha256"
            ],
            "pre_claim_public_tamper_rejections": prep[
                "pre_claim_public_tamper_rejections"
            ],
            "surrogate_dry_run_ok": prep["surrogate_dry_run_ok"],
            "paired_control_intervals_all_4_complete_arms_verified": prep[
                "paired_control_intervals_all_4_complete_arms_verified"
            ],
            "n_arms_scored": prep["n_arms_scored"],
            "two_container_race_results": [
                {k: v for k, v in x.items() if k != "cpu_elapsed_sec"} for x in race_2
            ],
            "cached_retry_result": {
                k: v for k, v in retry_1.items() if k != "cpu_elapsed_sec"
            },
            "total_opens": tot_opens,
            "total_scores": tot_scores,
            "vault_mounts": 0,
            "billing_after_preflight": bill_pf,
        }
        pre_path.write_text(
            json.dumps(pf_out, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(pf_out, indent=2, sort_keys=True))
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_s_sealed_gen_approved:
            raise SC1EGuardError(
                f"Refusing {rung_id} generate-sealed-only without --confirm-astra-s-sealed-gen-approved"
            )
        manifest = _verify_local_rung_manifest(rung_id, man_path)
        sealed_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
        oneshot_ub = _worker_batch_upper_bound_usd(
            1, EVAL_TIMEOUT_BY_RUNG_SEC[rung_id], rate_hr
        )

        eid_si, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="inspect_sealed_cache",
            n_workers=1,
            timeout_sec=INSPECT_CPU_TIMEOUT_SEC,
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
            downstream_rung_reserve_usd=oneshot_ub,
        )
        insp = inspect_s_c1e_sealed_cached_slots.remote(rung_id, sealed_subs)
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_si,
            [float(insp["cpu_elapsed_sec"])],
            rate_usd_per_hr=CPU_HELPER_CONTAINER_USD_PER_HR,
        )

        all_digests = dict(insp["cached_digests"])
        all_records = list(insp["cached_records"])
        pending_subs = insp["pending_subjects"]
        fresh_trained = 0
        max_subbatch = 0

        if pending_subs:
            sub_res, max_subbatch = _run_guarded_single_block_subbatches(
                rung_id=rung_id,
                pending_subjects=pending_subs,
                shard_modal_fn=sealed_shard_fn,
                c1e_ledger_path=c1e_ledger_path,
                s_ledger_path=s_ledger_path,
                stage_prefix="sealed_gen",
                downstream_rung_reserve_usd=oneshot_ub,
                partial_receipt_path=sckpt_path,
                prior_digests=all_digests,
                prior_records=all_records,
            )
            for r in sub_res:
                all_digests.update(r["digests"])
                all_records.extend(r["records"])
                fresh_trained += int(r["fresh_unique_models_trained"])

        exp_slots = int(manifest["counts"]["sealed_test_slots"])
        assert len(all_digests) == exp_slots and len(all_records) == exp_slots
        eq_pairs = _assert_paired_boundary_source_digests_equal(
            sealed_subs, all_digests
        )
        agg_sha = _sha256_bytes(
            json.dumps(all_digests, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        )
        n_q = sum(1 for rc in all_records if rc["qualified"])
        bill_post = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path,
            s_ledger_path,
            active_rung=rung_id,
            downstream_rung_reserve_usd=oneshot_ub,
        )
        srec = {
            "schema_version": "muat_zoo1_s_c1e_sealed_checkpoints_receipt_v1",
            "rung_id": rung_id,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "sealed_checkpoints_json_sha256": agg_sha,
            "fresh_unique_models_trained": fresh_trained,
            "reused_cached_slots_count": len(insp["cached_records"]),
            "max_concurrent_workers_dispatched": max_subbatch,
            "total_slots": len(all_records),
            "qualified_slots": n_q,
            "qualification_rate": round(float(n_q) / float(len(all_records)), 6),
            "qc_by_strata": _qc_strata_summary(all_records),
            "same_sign_byte_identical_boundary_source_pairs": eq_pairs,
            "vault_mounts": 0,
            "escrow_opens": 0,
            "billing_after_sealed_gen": bill_post,
            "checkpoint_digests": all_digests,
        }
        sckpt_path.write_text(
            json.dumps(srec, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {k: v for k, v in srec.items() if k != "checkpoint_digests"},
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "execute-oneshot":
        if not confirm_astra_s_oneshot_approved:
            raise SC1EGuardError(
                f"Refusing {rung_id} execute-oneshot without --confirm-astra-s-oneshot-approved"
            )
        if not (freeze_commit_sha and commitment_sha256 and ciphertext_file_sha256):
            raise SC1EGuardError(
                "execute-oneshot requires --freeze-commit-sha, --commitment-sha256, --ciphertext-file-sha256"
            )
        manifest = _verify_local_rung_manifest(rung_id, man_path)
        srec_loaded = json.loads(sckpt_path.read_text(encoding="utf-8"))
        runner_sha = _sha256_bytes(
            (REPO_ROOT / "milestones/scripts/modal_zoo1_s_c1e_runner.py").read_bytes()
        )
        mod_digests = _compute_scientific_module_digests(REPO_ROOT)

        eid_1s, _ = _reserve_s_stage_before_launch(
            c1e_ledger_path,
            s_ledger_path,
            rung_id=rung_id,
            stage="execute_oneshot_confirmatory",
            n_workers=1,
            timeout_sec=EVAL_TIMEOUT_BY_RUNG_SEC[rung_id],
            rate_usd_per_hr=rate_hr,
        )
        oneshot_app_id = str(getattr(app, "app_id", "") or "").strip()
        res_1s = oneshot_fn.remote(
            rung_id,
            freeze_commit_sha,
            commitment_sha256,
            runner_sha,
            manifest["manifest_sha256"],
            manifest["pool_digests"]["escrow_withheld_candidate_sha256"],
            ciphertext_file_sha256,
            srec_loaded["sealed_checkpoints_json_sha256"],
            mod_digests,
        )
        ev_sec = float(res_1s["result"].get("evaluation_elapsed_sec", 90.0))
        _finalize_s_stage_after_return(
            s_ledger_path,
            eid_1s,
            [ev_sec],
            rate_usd_per_hr=rate_hr,
        )
        post_bill = compute_effective_combined_c1e_plus_s_spend_summary(
            c1e_ledger_path, s_ledger_path, active_rung=rung_id
        )
        cb_sha = _sha256_bytes(
            json.dumps(
                res_1s["result"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
        )
        final_receipt = {
            **res_1s["result"],
            "guard_delivery_provenance": {
                "fresh_evaluation_executed": bool(res_1s["fresh_evaluation_executed"]),
                "recovered_from_durable_claim": bool(
                    res_1s["recovered_from_durable_claim"]
                ),
                "oneshot_modal_app_id": oneshot_app_id,
                "durable_callback_result_sha256": cb_sha,
                "post_oneshot_billing_summary": post_bill,
            },
        }
        conf_path.write_text(
            json.dumps(final_receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                final_receipt["sealed_confirmatory_evaluation"]["gate_evaluations"],
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise SC1EGuardError(f"Unknown mode: {mode}")
