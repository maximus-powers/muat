"""Modal Guarded Runner for Prospective Separate-Budget `S1-R` (`~34K`, `<= $2.50`).

Executes `ZOO1_S1R_TEACHER_AND_TRANSPORT_PREREG.md` under:
- Dedicated `S1-R` stage sub-cap `<= $2.50` (`zoo1_s1r_billing_ledger.json`), AND
- Shared `C1-E + S1 + W1..W6 + S1-R + S2..S6` union-by-`app_id` hard cap `<= $18.00`,
- Hard parameter ceiling `total_unique_params <= 10,000,000` (`s1_tf_34k = 33,976p`,
  `s1_gru_35k = 35,608p`),
- Preserving archived `S1` (`zoo1_s_c1e_s1_sentinel_receipt.json`, `7e84b6c8...`,
  `7/30` slots, `5/26` unique weights, `0` editor scores, `OBS-020`) and all `6`
  original `S1..S6` escrow reserves (`8091dbe6...` .. `5fbdb67c...`) untouched.

Modes:
1. `--mode build-manifest-and-smoke` (`--cpu-only` optional for zero-GPU manifest pin):
   - Scoped `ruff check` on `zoo1_s1r_teacher_and_transport.py`, `modal_zoo1_s1r_runner.py`,
     and `modal_zoo1_s_c1e_runner.py`.
   - AST decrypt placement (`outer=0, other_top=0, cb=1`) and AST `@app.function`
     decorator-timeout == ledger-reservation equality check.
   - Builds `zoo1_s1r_manifest.json`, verifies `136 / 136` `v1` + `0 / 13,182` `v2`
     canonical-family disjointness, `F_3` pivot Gaussian elimination (`13` & `5` pivots),
     rank-10 cyclic vs. scrambled projectors, `g9` source-disagreement regression
     (`1/6` vs `1.0`), swap falsifiers, `FP64` `logsumexp` KL chain rule + `+inf`
     null-residual handling, `2x` width-clone ridge invariance, and (unless `--cpu-only`)
     L4 CUDA mini-fixture forward-vs-reversed arm-order invariance (`0.0`).
2. `--mode run-stage-a-teacher-dev --confirm-astra-s1r-stage-a-approved`:
   - Controlled One-Factor-at-a-Time Teacher-Only Factorial (`A0..A9` across `4`
     dedicated paired Stage-A subjects, `0` native-editor scores, `0` `D_eval_dev`
     or `X_qc` selection touches, `0` cohort writes), deterministic winning-recipe
     selection, and `+24`-shifted (`lcm(2,3,8)=24`) `v2` brand-new canonical-family
     confirmation, writing `zoo1_s1r_stage_a_teacher_dev_receipt.json`.
3. `--mode run-sentinel-only --confirm-astra-s1r-sentinel-approved`:
   - Requires passing `zoo1_s1r_stage_a_teacher_dev_receipt.json`; trains ONLY the `2`
     cold sentinel blocks (`26` unique cold models across `30` slots on `/s1r_checkpoints`),
     evaluates cold teacher diagnostics on both `X_qc_seqs` and untouched
     `D_eval_dev_seqs` (`0` editor scores), and enforces `>= 85%` slot & unique-weight
     qualification in BOTH `s1_tf_34k` and `s1_gru_35k` plus `<= $2.50` full-rung cost
     projection.
4. `--mode run-dev-remaining --confirm-astra-s1r-dev-remaining-approved`:
   - Fail-closed re-validation of cached sentinel receipt (`0` bypass of failed sentinel),
     reuses `30` cached sentinel slots, trains remaining `8` `train_cal + dev_val` blocks
     (`104` unique models) in bounded sub-batches (`<= 4` workers), enforces separate
     `>= 85%` `train_cal` and `dev_val` QC per architecture, and runs `20`-arm dev
     scoring + `SCALING_LAW_MEASUREMENT_CONTRACT.md` (`v1.1`) metrics.
5. `--mode dummy-preflight`:
   - Verifies `5 / 5` pre-claim public tamper rejections (`0` opens / `0` scores),
     `3` escrow group/stratum tamper rejections, extra-checkpoint-file rejection,
     `64B[32:]` AES-256-GCM surrogate `20`-arm dry run, and 2-container race `(1, 1)`.
6. `--mode generate-sealed-only --confirm-astra-s1r-sealed-gen-approved`:
   - Trains `12` `sealed_test` blocks (`180` slots / `156` unique models) on
     `/s1r_checkpoints` on `muat-zoo1-s-c1e-sealed` (`0` vault mounts, `0` opens).
7. `--mode execute-oneshot --confirm-astra-s1r-oneshot-approved`:
   - Single guarded `0 -> 1` evaluation on `/evaluator/s1r-v1.sealed.json` bound to
     untouched `S1` reserve `8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80`,
     persisting full `guard_delivery_provenance` alongside the aggregate receipt.
"""
from __future__ import annotations

import ast
import base64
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
HARD_PARAM_CEILING = 10_000_000
HARD_COMBINED_C1E_PLUS_S_CAP_USD = 18.00
HARD_S1R_SUBCAP_USD = 2.50

FULL_L4_CONTAINER_USD_PER_HR = 1.15
CPU_HELPER_CONTAINER_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0

S1R_BUILD_SMOKE_CPU_TIMEOUT_SEC = 240
S1R_MINI_SMOKE_L4_TIMEOUT_SEC = 240
S1R_STAGE_A_N_WORKERS = 3
S1R_STAGE_A_L4_TIMEOUT_SEC = 540
S1R_SHARD_L4_TIMEOUT_SEC = 780
S1R_EVAL_L4_TIMEOUT_SEC = 540
S1R_PREFLIGHT_L4_TIMEOUT_SEC = 480
S1R_DUMMY_CPU_TIMEOUT_SEC = 180
S1R_INSPECT_CPU_TIMEOUT_SEC = 180

MAX_CONCURRENT_S1R_SHARD_WORKERS = 4
EXTERNAL_C1E_VERIFIER_FLOOR_USD = 0.02
EXTERNAL_S_PRIOR_VERIFIER_FLOOR_USD = 0.02
EXTERNAL_S1R_VERIFIER_FLOOR_USD = 0.02
MIN_COHORT_QUAL_RATE = 0.85
S1R_MIN_SENTINEL_SLOTS_OUT_OF_15 = 13
S1R_MIN_SENTINEL_UNIQUE_OUT_OF_13 = 12

PINNED_S1R_ESCROW_SCHEMA = "muat-zoo1-s1r-evaluator-escrow-v1"
PINNED_KEY_BINDING = "muat-zoo1-v4-evaluator-master"
PINNED_EVALUATOR_SECRET_ENV = "MUAT_ZOO1_EVALUATOR_V4"
PINNED_S1R_RESERVE_SHA256 = (
    "8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80"
)
# Pinned pre-open structural manifest SHA-256 (verified by build-manifest-and-smoke)
PINNED_S1R_MANIFEST_SHA256 = (
    "8620077339810bd3d9f349dbc4409c5aa7d63f4a3c4a595d564085e458cecc03"
)

S1R_SCIENTIFIC_MODULES = [
    "model_zoo/dataset_generation/zoo1_c_tasks.py",
    "model_zoo/dataset_generation/zoo1_c_compilers.py",
    "model_zoo/dataset_generation/zoo1_c_evaluator.py",
    "model_zoo/dataset_generation/zoo1_c1r_replication.py",
    "model_zoo/dataset_generation/zoo1_c1e_continuous_exact.py",
    "model_zoo/dataset_generation/zoo1_s_ladder.py",
    "model_zoo/dataset_generation/zoo1_s_c1e_transport.py",
    "model_zoo/dataset_generation/zoo1_s1r_teacher_and_transport.py",
]
S1R_SCOPED_RUFF_FILES = [
    "model_zoo/dataset_generation/zoo1_s1r_teacher_and_transport.py",
    "milestones/scripts/modal_zoo1_s1r_runner.py",
    "milestones/scripts/modal_zoo1_s_c1e_runner.py",
]

# Known external review apps attributed to S1/W1..W8 prior history (never charged to S1-R $2.50 sub-cap,
# always included once by app_id in the $18.00 global union cap!).
KNOWN_PRIOR_S1_AND_WAVE8_EXTERNAL_APPS: frozenset[str] = frozenset(
    {
        "ap-6Smh09mJy1upMgXpfBB7bc",
        "ap-L9tZoPEhQ4J7MS14TTJqOC",
        "ap-xIBxMRgluVsEHRJnEJeaNJ",
        "ap-uVB1N8GPRdFWW7PC1pEWJz",
        "ap-R5VSq78O8xZ62jw1pZyzXl",
        "ap-tqNuUrmd7brmas0khCAQ1a",
        "ap-BxOv2Y4KJ1blkFZE1kTgh7",
        "ap-ZShPibgj7mfWwLFAEqH0Qd",
        "ap-eHTizcH6zdakiaRe3EzmNA",
        "ap-IO5oNLHpJFg0pLHqSKMPiP",
        "ap-hwAi99JR4q9uOJJ2ELLYNf",
        "ap-Pj30LQCg6FeAJVKiS53OPo",
        "ap-VqwhfYcQ1QFog4AddkhHKo",
        "ap-N9pvvJmNJUSTe9vSCV5vfD",
        "ap-I6hs9tMEhay4xoaN2SXi3P",
        "ap-zokrs3VaOdrV3ZNnZJT1ov",
        "ap-yoUlo1QJFj8LETpaMxgKYF",
        "ap-kVAwfnSsvGuvUAhDF3BdrJ",
        "ap-wkiL5YbRCvWID0VndeklsW",
        "ap-6HeHAZDnSMm3lMr75yag13",
        "ap-5Hpf1jNDvt5kIPW8MPVEVp",
        "ap-RcGac9BYbV8SvNPQEzzi7G",
        "ap-dx8edWmnTwgdwAglMnllcZ",
        "ap-Z7MMaZTHgMQinU02e8A4DZ",
        "ap-oJXqRs3ywNLemnWtaUwBaC",
        "ap-7JXjBtwD7bRv6qyQgiBiSZ",
        "ap-dkINC03ZSySAOPN5X1b03O",
    }
)
KNOWN_EXTERNAL_S1R_REVIEW_APPS: frozenset[str] = frozenset(
    {
        "ap-LPFKggHl7oCEa8cktFyyIO",
        "ap-7lHodJH5BxR0anVEJJvuUw",
    }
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
        str(REPO_ROOT / "milestones"),
        remote_path="/repo/milestones",
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake"],
    )
)

app = modal.App("muat-zoo1-s1r-ladder-runner", image=image)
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


class S1RGuardError(RuntimeError):
    """Raised when any `S1-R` guard, digest, QC, or billing bound fails."""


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


def _classify_global_billing_family(app_id: str, desc: str) -> str | None:
    """Classify Modal app into `'s1r'`, `'s_prior'`, or `'c1e'` (`0` double-counting!)."""
    dl = desc.lower()
    if app_id in KNOWN_EXTERNAL_S1R_REVIEW_APPS or (
        "s1r" in dl or "s1-r" in dl or "s1_r" in dl
    ):
        return "s1r"
    if app_id in KNOWN_PRIOR_S1_AND_WAVE8_EXTERNAL_APPS or (
        "s-c1e" in dl
        or "s_c1e" in dl
        or "s-ladder" in dl
        or "s_ladder" in dl
        or "s1-" in dl
        or "s1_" in dl
        or "wide-30k" in dl
        or "wide_30k" in dl
    ):
        return "s_prior"
    if "c1e" in dl or "c1-e" in dl:
        return "c1e"
    return None


def query_provider_settled_by_family() -> dict[str, Any]:
    """Fail-closed Modal provider billing query across `c1e`, `s_prior`, and `s1r`."""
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
        raise S1RGuardError(f"Modal billing CLI failed: {proc.stderr}")
    rows = json.loads(proc.stdout)
    if not isinstance(rows, list) or not rows:
        raise S1RGuardError("Malformed Modal billing JSON!")

    by_fam_app: dict[str, dict[str, float]] = {"c1e": {}, "s_prior": {}, "s1r": {}}
    desc_by_app: dict[str, str] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or "description" not in row
            or "cost" not in row
            or "object_id" not in row
        ):
            raise S1RGuardError(f"Malformed billing row: {row!r}")
        c_val = float(row["cost"])
        if not math.isfinite(c_val) or c_val < 0.0:
            raise S1RGuardError(f"Invalid cost in billing row: {row!r}")
        oid = str(row["object_id"]).strip()
        desc = str(row["description"])
        if not oid:
            raise S1RGuardError(f"Empty object_id in billing row: {row!r}")
        fam = _classify_global_billing_family(oid, desc)
        if fam is None:
            continue
        desc_by_app[oid] = desc
        by_fam_app[fam][oid] = round(by_fam_app[fam].get(oid, 0.0) + c_val, 8)

    return {
        "by_family_app_id": by_fam_app,
        "desc_by_app_id": desc_by_app,
        "settled_c1e_usd": round(sum(by_fam_app["c1e"].values()), 8),
        "settled_s_prior_usd": round(sum(by_fam_app["s_prior"].values()), 8),
        "settled_s1r_usd": round(sum(by_fam_app["s1r"].values()), 8),
    }


def _load_s1r_billing_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
            raise S1RGuardError(f"Corrupt S1-R billing ledger at {ledger_path}")
        return data
    return {
        "schema_version": "muat_zoo1_s1r_billing_ledger_v1",
        "hard_combined_c1e_plus_s_cap_usd": HARD_COMBINED_C1E_PLUS_S_CAP_USD,
        "hard_s1r_subcap_usd": HARD_S1R_SUBCAP_USD,
        "container_overhead_sec": CONTAINER_OVERHEAD_SEC,
        "entries": [],
    }


def _save_s1r_billing_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    tmp_p = ledger_path.with_suffix(".json.tmp")
    tmp_p.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_p.replace(ledger_path)


def _load_required_ledger_local_by_app(ledger_path: Path) -> dict[str, float]:
    """Load per-`app_id` local ledger obligations (retaining full failed/in-flight reservations)."""
    if not ledger_path.exists():
        raise S1RGuardError(f"Required billing ledger missing: {ledger_path}")
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise S1RGuardError(f"Corrupt billing ledger at {ledger_path}")
    per_file_app: dict[str, float] = {}
    for ent in data["entries"]:
        aid = str(ent["app_id"]).strip()
        if not aid:
            raise S1RGuardError(f"Empty app_id in {ledger_path}: {ent!r}")
        st = str(ent.get("status", "IN_FLIGHT"))
        chg = (
            float(ent["metered_upper_usd"])
            if st == "COMPLETED_LOCAL"
            else float(ent["reserved_upper_bound_usd"])
        )
        if not math.isfinite(chg) or chg < 0.0:
            raise S1RGuardError(f"Invalid ledger charge in {ledger_path}: {ent!r}")
        per_file_app[aid] = round(per_file_app.get(aid, 0.0) + chg, 8)
    return per_file_app


def _reconcile_app_costs_max_local_vs_settled(
    local_by_app: Mapping[str, float],
    settled_by_app: Mapping[str, float],
) -> float:
    """Reconcile `sum_{aid} max(local_by_app[aid], settled_by_app[aid])` across union of apps."""
    all_ids = set(local_by_app.keys()) | set(settled_by_app.keys())
    return round(
        sum(
            max(float(local_by_app.get(aid, 0.0)), float(settled_by_app.get(aid, 0.0)))
            for aid in all_ids
        ),
        8,
    )


def compute_effective_s1r_and_global_spend_summary(
    repo_root: Path,
    s1r_ledger_path: Path,
    next_stage_upper_bound_usd: float = 0.0,
) -> dict[str, Any]:
    """Reconcile union-by-`app_id` global `$18.00` spend AND dedicated `S1-R <= $2.50` spend."""
    prov = query_provider_settled_by_family()
    fam_settled = prov["by_family_app_id"]
    desc_map = prov["desc_by_app_id"]
    all_settled_by_app: dict[str, float] = {
        **fam_settled["c1e"],
        **fam_settled["s_prior"],
        **fam_settled["s1r"],
    }

    # 1. Union-by-app_id across ALL 3 required historical ledgers (`c1e`, `s_c1e`,
    #    `wide_30k_dev_exploration`) + `s1r`, failing closed if ANY required ledger is missing!
    m6_dir = repo_root / "milestones/06_empirical_and_open_llms"
    prior_ledger_paths = [
        m6_dir / "zoo1_c1e_billing_ledger.json",
        m6_dir / "zoo1_s_c1e_billing_ledger.json",
        m6_dir / "zoo1_wide_30k_dev_exploration_billing_ledger.json",
    ]
    prior_local_by_app: dict[str, float] = {}
    for lp in prior_ledger_paths:
        per_file_app = _load_required_ledger_local_by_app(lp)
        for aid, val in per_file_app.items():
            # De-duplicate if an app_id was recorded across multiple historical tracking files
            prior_local_by_app[aid] = max(prior_local_by_app.get(aid, 0.0), val)

    s1r_ledger = _load_s1r_billing_ledger(s1r_ledger_path)
    s1r_local_by_app: dict[str, float] = {}
    inflight_s1r = 0
    for ent in s1r_ledger["entries"]:
        aid = str(ent["app_id"])
        st = str(ent.get("status", "IN_FLIGHT"))
        if st == "COMPLETED_LOCAL":
            chg = float(ent["metered_upper_usd"])
        else:
            chg = float(ent["reserved_upper_bound_usd"])
            inflight_s1r += 1
        s1r_local_by_app[aid] = round(s1r_local_by_app.get(aid, 0.0) + chg, 8)

    # Dedicated S1-R effective spend
    s1r_runner_preledger = 0.0
    s1r_ext_settled = 0.0
    s1r_ext_detail: dict[str, dict[str, Any]] = {}
    for aid, sc in fam_settled["s1r"].items():
        if aid in s1r_local_by_app:
            continue
        d_str = desc_map.get(aid, "")
        if d_str == "muat-zoo1-s1r-ladder-runner":
            s1r_runner_preledger += sc
        else:
            s1r_ext_settled += sc
            s1r_ext_detail[aid] = {"cost_usd": round(sc, 8), "description": d_str}

    s1r_reconciled = sum(
        max(fam_settled["s1r"].get(aid, 0.0), lcost)
        for aid, lcost in s1r_local_by_app.items()
    )
    s1r_effective_usd = round(
        s1r_runner_preledger
        + max(EXTERNAL_S1R_VERIFIER_FLOOR_USD, s1r_ext_settled)
        + s1r_reconciled,
        6,
    )

    # Global union-by-app_id effective spend across C1-E + S1 + W1..W8 + S1-R
    union_all_app_ids = (
        set(all_settled_by_app.keys())
        | set(prior_local_by_app.keys())
        | set(s1r_local_by_app.keys())
    )
    union_prior_c1e_and_s = 0.0
    c1e_ext_unledgered = 0.0
    sprior_ext_unledgered = 0.0
    for aid in union_all_app_ids:
        if aid in s1r_local_by_app or aid in fam_settled["s1r"]:
            continue
        sc = all_settled_by_app.get(aid, 0.0)
        lc = prior_local_by_app.get(aid, 0.0)
        if aid in prior_local_by_app:
            union_prior_c1e_and_s += max(sc, lc)
        else:
            d_str = desc_map.get(aid, "")
            if aid in fam_settled["c1e"] and d_str != "muat-zoo1-c1e-continuous-runner":
                c1e_ext_unledgered += sc
            elif aid in fam_settled["s_prior"] and d_str not in (
                "muat-zoo1-s-c1e-ladder-runner",
                "muat-zoo1-wide-30k-dev-exploration",
            ):
                sprior_ext_unledgered += sc
            else:
                union_prior_c1e_and_s += sc

    combined_prior_effective_usd = round(
        union_prior_c1e_and_s
        + max(EXTERNAL_C1E_VERIFIER_FLOOR_USD, c1e_ext_unledgered)
        + max(EXTERNAL_S_PRIOR_VERIFIER_FLOOR_USD, sprior_ext_unledgered),
        6,
    )
    combined_effective_usd = round(
        combined_prior_effective_usd + s1r_effective_usd, 6
    )

    s1r_worst_case = round(s1r_effective_usd + float(next_stage_upper_bound_usd), 6)
    combined_worst_case = round(
        combined_effective_usd + float(next_stage_upper_bound_usd), 6
    )
    return {
        "active_rung": "S1R",
        "hard_combined_cap_usd": HARD_COMBINED_C1E_PLUS_S_CAP_USD,
        "hard_s1r_subcap_usd": HARD_S1R_SUBCAP_USD,
        "provider_settled_c1e_usd": round(prov["settled_c1e_usd"], 6),
        "provider_settled_s_prior_usd": round(prov["settled_s_prior_usd"], 6),
        "provider_settled_s1r_usd": round(prov["settled_s1r_usd"], 6),
        "prior_c1e_plus_s1_plus_wide30k_union_effective_usd": combined_prior_effective_usd,
        "s1r_external_verifier_settled_usd": round(s1r_ext_settled, 6),
        "s1r_external_verifier_apps": s1r_ext_detail,
        "s1r_effective_spent_usd": s1r_effective_usd,
        "combined_effective_spent_usd": combined_effective_usd,
        "inflight_s1r_entries_count": inflight_s1r,
        "next_stage_upper_bound_usd": round(float(next_stage_upper_bound_usd), 6),
        "s1r_worst_case_committed_usd": s1r_worst_case,
        "combined_worst_case_committed_usd": combined_worst_case,
        "s1r_remaining_headroom_usd": round(HARD_S1R_SUBCAP_USD - s1r_worst_case, 6),
        "combined_remaining_headroom_usd": round(
            HARD_COMBINED_C1E_PLUS_S_CAP_USD - combined_worst_case, 6
        ),
    }


def _reserve_s1r_stage_before_launch(
    repo_root: Path,
    s1r_ledger_path: Path,
    stage: str,
    n_workers: int,
    timeout_sec: int,
    rate_usd_per_hr: float,
    active_app_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    stage_ub = _worker_batch_upper_bound_usd(n_workers, timeout_sec, rate_usd_per_hr)
    pre = compute_effective_s1r_and_global_spend_summary(
        repo_root,
        s1r_ledger_path,
        next_stage_upper_bound_usd=stage_ub,
    )
    if pre["combined_worst_case_committed_usd"] > HARD_COMBINED_C1E_PLUS_S_CAP_USD:
        raise S1RGuardError(
            f"GLOBAL $18.00 BUDGET STOP before 'S1R:{stage}': "
            f"{pre['combined_worst_case_committed_usd']} > {HARD_COMBINED_C1E_PLUS_S_CAP_USD}"
        )
    if pre["s1r_worst_case_committed_usd"] > HARD_S1R_SUBCAP_USD:
        raise S1RGuardError(
            f"S1-R $2.50 SUB-CAP STOP before '{stage}': "
            f"{pre['s1r_worst_case_committed_usd']} > {HARD_S1R_SUBCAP_USD}"
        )
    app_id = str(active_app_id or getattr(app, "app_id", "") or "").strip()
    if not app_id:
        raise S1RGuardError("Active Modal app.app_id missing inside local_entrypoint!")
    entry_id = f"S1R_{stage}_{uuid.uuid4().hex[:10]}"
    ledger = _load_s1r_billing_ledger(s1r_ledger_path)
    ledger["entries"].append(
        {
            "entry_id": entry_id,
            "app_id": app_id,
            "rung_id": "S1R",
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
    _save_s1r_billing_ledger(s1r_ledger_path, ledger)
    return entry_id, pre


def _finalize_s1r_stage_after_return(
    s1r_ledger_path: Path,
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
    ledger = _load_s1r_billing_ledger(s1r_ledger_path)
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
        raise S1RGuardError(f"Missing S1-R reservation entry_id={entry_id}")
    _save_s1r_billing_ledger(s1r_ledger_path, ledger)
    return metered


def _mark_s1r_stage_failed_retaining_full_reservation(
    s1r_ledger_path: Path,
    entry_id: str,
    error_summary: str,
) -> float:
    ledger = _load_s1r_billing_ledger(s1r_ledger_path)
    retained = 0.0
    found = False
    for ent in ledger["entries"]:
        if ent.get("entry_id") == entry_id:
            res_ub = float(ent["reserved_upper_bound_usd"])
            ent["status"] = "FAILED_RETAINED_FULL_RESERVATION"
            ent["metered_upper_usd"] = res_ub
            ent["failed_unix"] = round(time.time(), 3)
            ent["error_summary"] = str(error_summary)[:240]
            retained = res_ub
            found = True
            break
    if not found:
        raise S1RGuardError(f"Missing S1-R reservation entry_id={entry_id} on failure")
    _save_s1r_billing_ledger(s1r_ledger_path, ledger)
    return retained


_EXPECTED_S1R_APP_FUNCTION_SPECS: dict[str, tuple[str | None, int]] = {
    "build_s1r_manifest_and_cpu_smoke": (None, S1R_BUILD_SMOKE_CPU_TIMEOUT_SEC),
    "verify_s1r_gpu_mini_fixture_smoke": ("L4", S1R_MINI_SMOKE_L4_TIMEOUT_SEC),
    "run_s1r_stage_a_teacher_worker_l4": ("L4", S1R_STAGE_A_L4_TIMEOUT_SEC),
    "inspect_s1r_dev_cached_slots": (None, S1R_INSPECT_CPU_TIMEOUT_SEC),
    "inspect_s1r_sealed_cached_slots": (None, S1R_INSPECT_CPU_TIMEOUT_SEC),
    "train_s1r_dev_block_l4": ("L4", S1R_SHARD_L4_TIMEOUT_SEC),
    "train_s1r_sealed_block_l4": ("L4", S1R_SHARD_L4_TIMEOUT_SEC),
    "evaluate_s1r_dev_l4": ("L4", S1R_EVAL_L4_TIMEOUT_SEC),
    "prepare_s1r_dummy_preflight_l4": ("L4", S1R_PREFLIGHT_L4_TIMEOUT_SEC),
    "_s1r_dummy_race_worker": (None, S1R_DUMMY_CPU_TIMEOUT_SEC),
    "execute_private_oneshot_s1r_audit_l4": ("L4", S1R_EVAL_L4_TIMEOUT_SEC),
}


def _verify_s1r_worker_decorator_timeouts_equal_reservations(
    script_path: Path,
) -> dict[str, Any]:
    """AST-verify every `@app.function` GPU/timeout in this runner equals its ledger reservation."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    const_ints: dict[str, int] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
        ):
            const_ints[node.targets[0].id] = int(node.value.value)

    found_specs: dict[str, tuple[str | None, int]] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
                and dec.func.attr == "function"
            ):
                gpu_val: str | None = None
                t_val: int | None = None
                for kw in dec.keywords:
                    if kw.arg == "gpu":
                        if not (
                            isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                        ):
                            raise S1RGuardError(f"Non-literal gpu on {node.name}")
                        gpu_val = str(kw.value.value)
                    elif kw.arg == "timeout":
                        if isinstance(kw.value, ast.Constant) and isinstance(
                            kw.value.value, int
                        ):
                            t_val = int(kw.value.value)
                        elif (
                            isinstance(kw.value, ast.Name)
                            and kw.value.id in const_ints
                        ):
                            t_val = const_ints[kw.value.id]
                        else:
                            raise S1RGuardError(f"Unresolvable timeout on {node.name}")
                if t_val is None:
                    raise S1RGuardError(f"@app.function {node.name} missing timeout!")
                found_specs[node.name] = (gpu_val, t_val)

    if set(found_specs.keys()) != set(_EXPECTED_S1R_APP_FUNCTION_SPECS.keys()):
        diff = sorted(
            set(found_specs.keys()) ^ set(_EXPECTED_S1R_APP_FUNCTION_SPECS.keys())
        )
        raise S1RGuardError(f"@app.function mismatch vs expected specs: {diff}")
    for fn_name, exp_pair in _EXPECTED_S1R_APP_FUNCTION_SPECS.items():
        if found_specs[fn_name] != exp_pair:
            raise S1RGuardError(
                f"Decorator mismatch on {fn_name}: {found_specs[fn_name]} != {exp_pair}"
            )
    return {
        "n_app_functions_verified": len(found_specs),
        "all_decorators_equal_reservations": True,
        "stage_a_3worker_upper_bound_usd": _worker_batch_upper_bound_usd(
            S1R_STAGE_A_N_WORKERS,
            S1R_STAGE_A_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        ),
        "sentinel_2worker_upper_bound_usd": _worker_batch_upper_bound_usd(
            2, S1R_SHARD_L4_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
        ),
        "eval_1worker_upper_bound_usd": _worker_batch_upper_bound_usd(
            1, S1R_EVAL_L4_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
        ),
    }


def _recompute_canonical_s1r_manifest_sha256_pure(
    manifest: Mapping[str, Any],
    expected_sha256: str | None = None,
) -> str:
    """Pure-stdlib canonical SHA-256 recomputation over manifest body (`0` PyTorch needed locally!)."""
    if not isinstance(manifest, Mapping) or "manifest_sha256" not in manifest:
        raise S1RGuardError("Malformed S1-R manifest dictionary (missing manifest_sha256)!")
    claimed = str(manifest["manifest_sha256"])
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed = _sha256_bytes(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii")
    )
    if recomputed != claimed:
        raise S1RGuardError(
            f"Manifest body recomputed SHA {recomputed} != claimed field {claimed}!"
        )
    if expected_sha256 is not None and recomputed != expected_sha256:
        raise S1RGuardError(
            f"Manifest body recomputed SHA {recomputed} != expected pin {expected_sha256}!"
        )
    return recomputed


def _compute_s1r_stage_a_execution_binding(
    repo_root: Path,
    manifest: Mapping[str, Any],
    runner_sha256: str,
) -> dict[str, Any]:
    """Bind recomputed manifest body, runner bytes, 8 scientific module digests, and recipes."""
    man_sha = _recompute_canonical_s1r_manifest_sha256_pure(manifest)
    mod_digests = _compute_scientific_module_digests(repo_root)
    recipes_sha = _sha256_bytes(
        json.dumps(
            manifest["candidate_stage_a_recipes"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    )
    binding_payload = {
        "manifest_sha256": man_sha,
        "runner_sha256": runner_sha256,
        "scientific_module_digests": mod_digests,
        "candidate_stage_a_recipes_sha256": recipes_sha,
    }
    binding_sha = _sha256_bytes(
        json.dumps(
            binding_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    )
    return {
        **binding_payload,
        "stage_a_execution_binding_sha256": binding_sha,
    }


def _summarize_stage_a_recipe_runs(
    subjects_list: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recompute Stage-A recipe summary from raw per-subject JS/top-1/KL/fact/nuisance metrics."""
    if not isinstance(subjects_list, list) or len(subjects_list) != 4:
        got_desc = (
            len(subjects_list) if isinstance(subjects_list, list) else type(subjects_list)
        )
        raise S1RGuardError(f"Expected 4 paired Stage-A subjects, got {got_desc}")
    h_list: list[dict[str, Any]] = []
    q_list: list[dict[str, Any]] = []
    for s in subjects_list:
        h = s.get("fresh_lineage_holdout_720_w5_complement_keys")
        q = s.get("historical_s1_xqc_540_benchmark_keys")
        if not isinstance(h, dict) or not isinstance(q, dict):
            raise S1RGuardError("Missing subject holdout_720 or historical_xqc block!")
        recomp_hq = bool(
            float(h["qc_js_divergence"]) <= 0.035
            and float(h["qc_present_fact_top1_agreement"]) >= 0.90
        )
        recomp_qq = bool(
            float(q["qc_js_divergence"]) <= 0.035
            and float(q["qc_present_fact_top1_agreement"]) >= 0.90
        )
        if bool(h.get("qualified")) != recomp_hq or bool(q.get("qualified")) != recomp_qq:
            raise S1RGuardError(
                "Subject qualified boolean does not match raw JS<=0.035 & present_top1>=0.90!"
            )
        h_list.append(h)
        q_list.append(q)

    tf_flips = [
        float(
            s["fresh_lineage_holdout_720_w5_complement_keys"][
                "nuisance_x6_plus_minus_8"
            ]["fact_3way_234_flip_rate"]
        )
        for s in subjects_list
        if s["arch_id"] == "s1_tf_34k"
    ]
    gru_flips = [
        float(
            s["fresh_lineage_holdout_720_w5_complement_keys"][
                "nuisance_x6_plus_minus_8"
            ]["fact_3way_234_flip_rate"]
        )
        for s in subjects_list
        if s["arch_id"] == "s1_gru_35k"
    ]
    if len(tf_flips) != 2 or len(gru_flips) != 2:
        raise S1RGuardError("Expected 2 s1_tf_34k and 2 s1_gru_35k Stage-A subjects!")
    return {
        "n_paired_subjects": len(subjects_list),
        "holdout_720_qualified_count": sum(1 for h in h_list if bool(h["qualified"])),
        "historical_xqc_540_qualified_count": sum(
            1 for q in q_list if bool(q["qualified"])
        ),
        "mean_holdout_720_js_divergence": round(
            sum(float(h["qc_js_divergence"]) for h in h_list) / len(h_list), 6
        ),
        "mean_holdout_720_present_top1": round(
            sum(float(h["qc_present_fact_top1_agreement"]) for h in h_list)
            / len(h_list),
            6,
        ),
        "mean_holdout_720_forward_kl_nats": round(
            sum(float(h["kl_and_group_chain"]["full_forward_kl_nats"]) for h in h_list)
            / len(h_list),
            6,
        ),
        "min_ordinary_fact_3way_234_acc": round(
            min(
                float(h["ordinary_fact_d_pres_nonsib"]["fact_3way_234_top1_accuracy"])
                for h in h_list
            ),
            6,
        ),
        "min_d_sib_source_style_acc": round(
            min(
                float(h["sibling_style_d_sib"]["source_style_top1_accuracy"])
                for h in h_list
            ),
            6,
        ),
        "tf_mean_nuisance_fact234_flip_rate": round(
            sum(tf_flips) / len(tf_flips), 6
        ),
        "gru_mean_nuisance_fact234_flip_rate": round(
            sum(gru_flips) / len(gru_flips), 6
        ),
        "max_arch_mean_nuisance_fact234_flip_rate": round(
            max(sum(tf_flips) / len(tf_flips), sum(gru_flips) / len(gru_flips)),
            6,
        ),
        "mean_train_wall_sec_per_subject": round(
            sum(float(s["training_execution"]["train_wall_sec"]) for s in subjects_list)
            / len(subjects_list),
            4,
        ),
    }


def _select_s1r_stage_a_winning_recipe_pure(
    recipe_summaries: Mapping[str, Mapping[str, Any]],
    candidate_recipes: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Pure-stdlib Stage-A deterministic winning-recipe selector (`0` local torch imports)."""

    def _passes_stage_a_gate(r_id: str) -> bool:
        rec = candidate_recipes[r_id]
        if not bool(rec["eligible_for_promotion"]):
            return False
        s = recipe_summaries[r_id]
        return bool(
            int(s["holdout_720_qualified_count"]) == 4
            and float(s["min_ordinary_fact_3way_234_acc"]) >= 0.92
            and float(s["min_d_sib_source_style_acc"]) >= 0.95
            and float(s["max_arch_mean_nuisance_fact234_flip_rate"]) <= 0.08
        )

    raw_1x_ids = [
        "A0_exact_s1_b512_3060fam_wd1e4",
        "A2_coverage_b512_6658fam_wd1e4",
        "A3_wd_b512_6658fam_wd1e2",
        "A4_context_resample_b512_6658fam_wd1e2",
        "A5a_nodecay_hygiene_b512_6658fam_wd1e2_raw",
        "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
    ]
    passing_raw_1x = [r for r in raw_1x_ids if _passes_stage_a_gate(r)]
    if passing_raw_1x:
        chosen = min(
            passing_raw_1x,
            key=lambda r: float(recipe_summaries[r]["mean_holdout_720_forward_kl_nats"]),
        )
        return {
            "stage_a_passed": True,
            "selected_recipe_id": chosen,
            "selected_tier": "TIER1_RAW_CATEGORICAL_1X_EXPOSURE",
            "promotion_scope_label": str(candidate_recipes[chosen]["promotion_scope_label"]),
            "passing_raw_1x_candidates": passing_raw_1x,
        }

    r_2x = "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
    if _passes_stage_a_gate(r_2x):
        return {
            "stage_a_passed": True,
            "selected_recipe_id": r_2x,
            "selected_tier": "TIER1B_RAW_CATEGORICAL_2X_EXPOSURE",
            "promotion_scope_label": str(candidate_recipes[r_2x]["promotion_scope_label"]),
            "passing_raw_1x_candidates": [],
        }

    r_struct = "A7_structured_cyclic_residue_b512_6658fam_wd1e2"
    r_scram = "A8_scrambled_token_groups_b512_6658fam_wd1e2"
    scram_s = recipe_summaries[r_scram]
    scram_would_pass = bool(
        int(scram_s["holdout_720_qualified_count"]) == 4
        and float(scram_s["min_ordinary_fact_3way_234_acc"]) >= 0.92
        and float(scram_s["min_d_sib_source_style_acc"]) >= 0.95
        and float(scram_s["max_arch_mean_nuisance_fact234_flip_rate"]) <= 0.08
    )
    if _passes_stage_a_gate(r_struct) and not scram_would_pass:
        return {
            "stage_a_passed": True,
            "selected_recipe_id": r_struct,
            "selected_tier": "TIER2_STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_SUBSPACE",
            "promotion_scope_label": str(
                candidate_recipes[r_struct]["promotion_scope_label"]
            ),
            "scrambled_falsifier_passed": scram_would_pass,
        }

    return {
        "stage_a_passed": False,
        "selected_recipe_id": None,
        "selected_tier": "HOLD_NO_ELIGIBLE_TEACHER_RECIPE_QUALIFIED",
        "promotion_scope_label": "NONE_STAGE_A_HELD",
        "scrambled_falsifier_passed": scram_would_pass,
    }


def _replay_and_verify_complete_stage_a_subject_rows_and_selector(
    rec: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify all `48` `v1` subject rows + `8` `v2` rows and replay the Stage-A selector."""
    cand_map = manifest["candidate_stage_a_recipes"]
    exp_specs = manifest["stage_a_paired_dev_subjects"]
    det = rec.get("detailed_recipe_runs")
    if not isinstance(det, dict) or set(det.keys()) != set(cand_map.keys()):
        raise S1RGuardError(
            "Stage-A receipt missing complete 12-recipe detailed_recipe_runs!"
        )
    recomputed_summaries: dict[str, dict[str, Any]] = {}
    n_v1_rows = 0
    for r_id, c_rec in cand_map.items():
        r_block = det.get(r_id)
        if not isinstance(r_block, dict):
            raise S1RGuardError(f"Malformed detailed_recipe_runs[{r_id!r}]!")
        subs = r_block.get("subjects")
        if not isinstance(subs, list) or len(subs) != len(exp_specs):
            raise S1RGuardError(
                f"Recipe {r_id!r} has {len(subs) if isinstance(subs, list) else 'non-list'} "
                f"subjects; expected {len(exp_specs)}!"
            )
        for s_row, sp in zip(subs, exp_specs, strict=True):
            if (
                s_row.get("stage_a_subject_id") != sp["stage_a_subject_id"]
                or s_row.get("arch_id") != sp["arch_id"]
                or s_row.get("role") != sp["role"]
                or int(s_row.get("lineage_seed", -1)) != int(sp["lineage_seed"])
            ):
                raise S1RGuardError(
                    f"Subject metadata mismatch in {r_id!r}: {s_row.get('stage_a_subject_id')}"
                )
            tr_ex = s_row.get("training_execution", {})
            if (
                not isinstance(tr_ex, dict)
                or bool(tr_ex.get("dry_run_iterator_only", True))
                or int(tr_ex.get("total_updates_executed", -1))
                != int(c_rec["total_updates"])
                or int(tr_ex.get("total_examples_executed", -1))
                != int(c_rec["total_examples"])
                or int(tr_ex.get("total_tokens_executed", -1))
                != int(c_rec["total_tokens"])
            ):
                raise S1RGuardError(
                    f"Subject training_execution mismatch in {r_id!r}/{sp['stage_a_subject_id']}!"
                )
            n_v1_rows += 1
        try:
            recomputed_summaries[r_id] = _summarize_stage_a_recipe_runs(subs)
        except (KeyError, TypeError, ValueError) as exc:
            raise S1RGuardError(
                f"Incomplete subject metrics in {r_id!r}: {exc}"
            ) from exc

    if n_v1_rows != 48:
        raise S1RGuardError(f"Expected 48 v1 Stage-A subject rows, got {n_v1_rows}!")
    if rec.get("recipe_summaries_on_holdout_720_and_historical_xqc") != recomputed_summaries:
        raise S1RGuardError(
            "Stage-A recipe_summaries_on_holdout_720_and_historical_xqc != recomputed 48-row summaries!"
        )

    expected_v2_keys = {
        "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
        "A7_structured_cyclic_residue_b512_6658fam_wd1e2",
    }
    det_v2 = rec.get("detailed_v2_within_universe_runs")
    if not isinstance(det_v2, dict) or set(det_v2.keys()) != expected_v2_keys:
        raise S1RGuardError(
            "Stage-A receipt missing complete 2-recipe detailed_v2_within_universe_runs!"
        )
    recomputed_v2_summaries: dict[str, dict[str, Any]] = {}
    n_v2_rows = 0
    for r_v2 in sorted(expected_v2_keys):
        s_list = det_v2.get(r_v2)
        if not isinstance(s_list, list) or len(s_list) != len(exp_specs):
            raise S1RGuardError(f"Malformed v2 subject list for {r_v2!r}!")
        q_v2_cnt = 0
        js_v2_vals: list[float] = []
        f3_v2_vals: list[float] = []
        for s_row, sp in zip(s_list, exp_specs, strict=True):
            if (
                s_row.get("stage_a_subject_id") != sp["stage_a_subject_id"]
                or s_row.get("arch_id") != sp["arch_id"]
                or int(s_row.get("lineage_seed_v2", -1))
                != int(sp["lineage_seed"]) + 10000
            ):
                raise S1RGuardError(f"v2 subject metadata mismatch in {r_v2!r}!")
            dv2 = s_row.get("within_v2_shifted_universe_holdout_720")
            if not isinstance(dv2, dict):
                raise S1RGuardError(f"Missing v2 holdout metrics in {r_v2!r}!")
            recomp_q = bool(
                float(dv2["qc_js_divergence"]) <= 0.035
                and float(dv2["qc_present_fact_top1_agreement"]) >= 0.90
            )
            if bool(dv2.get("qualified")) != recomp_q:
                raise S1RGuardError(f"v2 qualified boolean mismatch in {r_v2!r}!")
            if recomp_q:
                q_v2_cnt += 1
            js_v2_vals.append(float(dv2["qc_js_divergence"]))
            f3_v2_vals.append(
                float(
                    dv2["ordinary_fact_d_pres_nonsib"]["fact_3way_234_top1_accuracy"]
                )
            )
            n_v2_rows += 1
        recomputed_v2_summaries[r_v2] = {
            "replication_scope": "WITHIN_V2_SHIFTED_UNIVERSE_HELDOUT_FAMILY_REPLICATION",
            "n_v2_subjects": len(s_list),
            "v2_within_universe_qualified_count": q_v2_cnt,
            "mean_v2_js_divergence": round(sum(js_v2_vals) / len(js_v2_vals), 6),
            "min_v2_ordinary_fact_3way_234_acc": round(min(f3_v2_vals), 6),
        }
    if n_v2_rows != 8:
        raise S1RGuardError(f"Expected 8 v2 replication subject rows, got {n_v2_rows}!")
    if (
        rec.get("v2_shifted24_within_universe_replication_summaries")
        != recomputed_v2_summaries
    ):
        raise S1RGuardError(
            "Stage-A v2_shifted24_within_universe_replication_summaries != recomputed 8-row summaries!"
        )

    replayed_sel = _select_s1r_stage_a_winning_recipe_pure(
        recomputed_summaries, cand_map
    )
    if rec.get("winning_recipe_selection") != replayed_sel:
        raise S1RGuardError(
            f"Stage-A winning_recipe_selection {rec.get('winning_recipe_selection')} != "
            f"replayed 48-row selector {replayed_sel}!"
        )
    return replayed_sel


def _check_existing_stage_a_receipt_before_reserve(
    stage_a_path: Path,
    expected_binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return verified existing Stage-A PASS or fail closed on HOLD/mismatch BEFORE reserving compute!"""
    if not stage_a_path.exists():
        return None
    try:
        raw_bytes = stage_a_path.read_bytes()
        rec = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise S1RGuardError(
            f"Corrupt existing Stage-A receipt at {stage_a_path}; refusing overwrite!"
        ) from exc
    if not isinstance(rec, dict) or (
        rec.get("schema_version") != "muat_zoo1_s1r_stage_a_teacher_dev_receipt_v1"
    ):
        raise S1RGuardError(
            f"Invalid existing Stage-A receipt schema at {stage_a_path}; refusing overwrite!"
        )
    if (
        rec.get("manifest_sha256_verified") != expected_binding["manifest_sha256"]
        or rec.get("runner_sha256_verified") != expected_binding["runner_sha256"]
        or rec.get("scientific_module_digests_verified")
        != expected_binding["scientific_module_digests"]
        or rec.get("candidate_stage_a_recipes_sha256_verified")
        != expected_binding["candidate_stage_a_recipes_sha256"]
        or rec.get("stage_a_execution_binding_sha256")
        != expected_binding["stage_a_execution_binding_sha256"]
    ):
        raise S1RGuardError(
            "Existing Stage-A receipt on disk does not match current manifest/runner/module "
            "binding; refusing overwrite or new compute reservation!"
        )
    replayed_sel = _replay_and_verify_complete_stage_a_subject_rows_and_selector(
        rec, manifest
    )
    if not bool(replayed_sel.get("stage_a_passed", False)):
        raise S1RGuardError(
            f"Existing verified Stage-A receipt is on HOLD ({replayed_sel}); refusing retry, "
            "overwrite, or new compute reservation!"
        )
    return {
        "receipt": rec,
        "stage_a_receipt_sha256": _sha256_bytes(raw_bytes),
    }


def _validate_s1r_stage_a_receipt(
    stage_a_path: Path,
    manifest: dict[str, Any],
    repo_root: Path | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Fail-closed validation + 48-subject selector replay of Stage-A receipt before cohort steps."""
    man_sha = _recompute_canonical_s1r_manifest_sha256_pure(manifest)
    if not stage_a_path.exists():
        raise S1RGuardError(
            f"Missing Stage-A receipt {stage_a_path}; run-stage-a-teacher-dev first!"
        )
    raw_bytes = stage_a_path.read_bytes()
    rec_sha = _sha256_bytes(raw_bytes)
    rec = json.loads(raw_bytes.decode("utf-8"))
    if rec.get("schema_version") != "muat_zoo1_s1r_stage_a_teacher_dev_receipt_v1":
        raise S1RGuardError("Invalid Stage-A receipt schema_version!")
    if rec.get("manifest_sha256_verified") != man_sha:
        raise S1RGuardError("Stage-A receipt manifest_sha256 mismatch!")
    exp_recipes_sha = _sha256_bytes(
        json.dumps(
            manifest["candidate_stage_a_recipes"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    )
    if rec.get("candidate_stage_a_recipes_sha256_verified") != exp_recipes_sha:
        raise S1RGuardError("Stage-A receipt candidate_stage_a_recipes_sha256 mismatch!")
    if repo_root is not None:
        cur_mods = _compute_scientific_module_digests(repo_root)
        if rec.get("scientific_module_digests_verified") != cur_mods:
            raise S1RGuardError(
                "Scientific module digests changed since Stage-A receipt!"
            )
    replayed_sel = _replay_and_verify_complete_stage_a_subject_rows_and_selector(
        rec, manifest
    )
    if not bool(replayed_sel.get("stage_a_passed", False)):
        raise S1RGuardError(f"Stage-A teacher selection did NOT pass: {replayed_sel}")
    sel_id = str(replayed_sel.get("selected_recipe_id", "")).strip()
    cand_map = manifest["candidate_stage_a_recipes"]
    if sel_id not in cand_map or not bool(cand_map[sel_id]["eligible_for_promotion"]):
        raise S1RGuardError(f"Ineligible or unknown Stage-A selected_recipe_id={sel_id!r}!")
    return rec, rec_sha, cand_map[sel_id]


def _validate_s1r_sentinel_receipt_for_resume(
    manifest: dict[str, Any],
    stage_a_sha: str,
    selected_recipe_id: str,
    sent_path: Path,
) -> dict[str, Any]:
    """Fail-closed validation of `zoo1_s1r_sentinel_receipt.json` (`0` bypass of failed pilot!)."""
    man_sha = _recompute_canonical_s1r_manifest_sha256_pure(manifest)
    if not sent_path.exists():
        raise S1RGuardError(f"Missing sentinel receipt {sent_path}; run-sentinel-only first!")
    rec = json.loads(sent_path.read_text(encoding="utf-8"))
    if rec.get("schema_version") != "muat_zoo1_s1r_sentinel_receipt_v1":
        raise S1RGuardError("Invalid S1-R sentinel schema_version!")
    if rec.get("manifest_sha256_verified") != man_sha:
        raise S1RGuardError("Sentinel manifest_sha256 mismatch!")
    if rec.get("stage_a_receipt_sha256_verified") != stage_a_sha:
        raise S1RGuardError("Sentinel stage_a_receipt_sha256 mismatch!")
    if rec.get("selected_recipe_id") != selected_recipe_id:
        raise S1RGuardError("Sentinel selected_recipe_id mismatch!")

    exp_blks = sorted(str(b) for b in manifest["sentinel_block_ids"])
    if rec.get("sentinel_blocks") != exp_blks:
        raise S1RGuardError(f"Sentinel blocks {rec.get('sentinel_blocks')} != {exp_blks}")
    if int(rec.get("cold_fresh_unique_models_trained", -1)) != 26:
        raise S1RGuardError("Sentinel must have trained 26 cold unique models!")
    if int(rec.get("sentinel_total_slots", -1)) != 30:
        raise S1RGuardError("Sentinel must cover 30 scheduled slots!")
    if int(rec.get("same_sign_byte_identical_source_pairs", -1)) != 4:
        raise S1RGuardError("Sentinel must verify 4 byte-identical boundary source pairs!")

    by_arch = rec.get("per_architecture_qc", {})
    for aid in ("s1_tf_34k", "s1_gru_35k"):
        a_rec = by_arch.get(aid, {})
        n_sched = int(a_rec.get("scheduled_slots", -1))
        n_uniq = int(a_rec.get("unique_weights", -1))
        if n_sched != 15 or n_uniq != 13:
            raise S1RGuardError(
                f"Unexpected sentinel denominators on {aid}: slots={n_sched}, unique={n_uniq}"
            )
        q_s = int(a_rec.get("xqc_qualified_slots", -1))
        q_u = int(a_rec.get("xqc_qualified_unique_weights", -1))
        qd_s = int(a_rec.get("untouched_d_eval_dev_qualified_slots", -1))
        qd_u = int(a_rec.get("untouched_d_eval_dev_qualified_unique_weights", -1))
        s_rate = q_s / 15.0
        u_rate = q_u / 13.0
        ds_rate = qd_s / 15.0
        du_rate = qd_u / 13.0
        if (
            q_s < S1R_MIN_SENTINEL_SLOTS_OUT_OF_15
            or q_u < S1R_MIN_SENTINEL_UNIQUE_OUT_OF_13
            or qd_s < S1R_MIN_SENTINEL_SLOTS_OUT_OF_15
            or qd_u < S1R_MIN_SENTINEL_UNIQUE_OUT_OF_13
            or s_rate < MIN_COHORT_QUAL_RATE
            or u_rate < MIN_COHORT_QUAL_RATE
            or ds_rate < MIN_COHORT_QUAL_RATE
            or du_rate < MIN_COHORT_QUAL_RATE
        ):
            raise S1RGuardError(
                f"Cached S1-R sentinel QC FAILED on {aid}: "
                f"xqc_slots={q_s}/15 ({s_rate:.4f}), xqc_unique={q_u}/13 ({u_rate:.4f}), "
                f"dev_slots={qd_s}/15 ({ds_rate:.4f}), dev_unique={qd_u}/13 ({du_rate:.4f}) "
                f"(requires >= 13/15 slots AND >= 12/13 unique weights on BOTH banks)!"
            )

    proj_rem = float(rec.get("projected_remaining_s1r_train_plus_eval_usd", -1.0))
    bill_after = rec.get("billing_after_sentinel", {})
    if not math.isfinite(proj_rem) or proj_rem <= 0.0 or not isinstance(bill_after, dict):
        raise S1RGuardError("Invalid cost projection in S1-R sentinel receipt!")
    proj_s1r = float(bill_after["s1r_effective_spent_usd"]) + proj_rem
    proj_comb = float(bill_after["combined_effective_spent_usd"]) + proj_rem
    if (
        not bool(rec.get("sentinel_cost_screen_passed", False))
        or proj_s1r > HARD_S1R_SUBCAP_USD
        or proj_comb > HARD_COMBINED_C1E_PLUS_S_CAP_USD
    ):
        raise S1RGuardError(
            f"Cached S1-R sentinel cost screen FAILED: proj_s1r={proj_s1r:.4f}/{HARD_S1R_SUBCAP_USD}, "
            f"proj_comb={proj_comb:.4f}/{HARD_COMBINED_C1E_PLUS_S_CAP_USD}"
        )
    return rec


def _extract_validated_aes256_key(
    key_binding: Any, env_map: Mapping[str, str]
) -> bytes:
    if not isinstance(key_binding, str) or key_binding != PINNED_KEY_BINDING:
        raise S1RGuardError(f"Expected key_binding {PINNED_KEY_BINDING!r}")
    raw_hex = env_map.get(PINNED_EVALUATOR_SECRET_ENV, "").strip()
    if not raw_hex:
        raise S1RGuardError(f"Missing {PINNED_EVALUATOR_SECRET_ENV}")
    master_64 = bytes.fromhex(raw_hex)
    if len(master_64) != 64:
        raise S1RGuardError("Master secret must decode to 64 bytes")
    return master_64[32:]


def _verify_public_s1r_escrow_header(
    envelope_path: Path,
    expected_aad_str: str,
    env: Mapping[str, str] | None = None,
) -> None:
    if not envelope_path.exists():
        raise S1RGuardError(f"Missing envelope: {envelope_path}")
    env_map = os.environ if env is None else env
    obj = json.loads(envelope_path.read_text(encoding="utf-8"))
    for k in ("key_binding", "iv_hex", "aad_base64", "ciphertext_and_tag_base64"):
        if k not in obj:
            raise S1RGuardError(f"Missing envelope field {k}")
    if base64.b64decode(obj["aad_base64"]) != expected_aad_str.encode("ascii"):
        raise S1RGuardError("Envelope public AAD mismatch!")
    if len(bytes.fromhex(obj["iv_hex"])) != 12:
        raise S1RGuardError("iv_hex must be 12 bytes!")
    _ = _extract_validated_aes256_key(obj["key_binding"], env_map)


def _decrypt_and_verify_s1r_escrow(
    envelope_path: Path,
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
    _verify_public_s1r_escrow_header(envelope_path, expected_aad_str, env=env_map)
    raw_bytes = envelope_path.read_bytes()
    obj = json.loads(raw_bytes.decode("utf-8"))
    aes_key = _extract_validated_aes256_key(obj["key_binding"], env_map)
    iv = bytes.fromhex(obj["iv_hex"])
    aad = base64.b64decode(obj["aad_base64"])
    ct = base64.b64decode(obj["ciphertext_and_tag_base64"])
    try:
        pt = AESGCM(aes_key).decrypt(iv, ct, aad)
    except Exception as exc:
        raise S1RGuardError("AES-256-GCM authentication failed!") from exc

    if _sha256_bytes(pt) != expected_commitment:
        raise S1RGuardError("Plaintext SHA-256 != opening commitment!")
    opening = json.loads(pt.decode("utf-8"))
    row_indices = opening.get("s1r_audit_reserve_row_indices")
    if not isinstance(row_indices, list):
        raise S1RGuardError("Escrow missing list field 's1r_audit_reserve_row_indices'!")
    try:
        verified_meta = verify_escrow_selected_row_indices(reserve_seqs, row_indices)
    except Exception as exc:
        raise S1RGuardError(f"Escrow stratification/group check failed: {exc}") from exc

    return [int(i) for i in row_indices], {
        "envelope_sha256": _sha256_bytes(raw_bytes),
        "opening_commitment_sha256": expected_commitment,
        "aad_verified": expected_aad_str,
        "audit_row_count": 3072,
        **verified_meta,
    }


def _verify_s1r_ast_decrypt_placement(script_path: Path) -> dict[str, int]:
    """Verify `_decrypt_and_verify_s1r_escrow` appears ONLY inside `_run_private_evaluation_once`."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    impl_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_execute_private_oneshot_s1r_audit_impl"
        ):
            impl_fn = node
            break
    if impl_fn is None:
        raise S1RGuardError("Missing _execute_private_oneshot_s1r_audit_impl")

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
                and sub.func.id == "_decrypt_and_verify_s1r_escrow"
            ):
                outer_calls += 1

    other_top_calls = 0
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in (
            "_execute_private_oneshot_s1r_audit_impl",
            "_decrypt_and_verify_s1r_escrow",
            "prepare_s1r_dummy_preflight_l4",
            "_s1r_dummy_race_worker",
        ):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "_decrypt_and_verify_s1r_escrow"
                ):
                    other_top_calls += 1

    if cb_fn is None:
        raise S1RGuardError("Missing _run_private_evaluation_once")
    cb_calls = sum(
        1
        for sub in ast.walk(cb_fn)
        if isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "_decrypt_and_verify_s1r_escrow"
    )
    if outer_calls != 0 or other_top_calls != 0 or cb_calls != 1:
        raise S1RGuardError(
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
                raise S1RGuardError(f"Forbidden per-prompt field {path}.{k}")
            _assert_pure_aggregates(v, f"{path}.{k}")
    elif isinstance(payload, list):
        if len(payload) > 256:
            raise S1RGuardError(f"Oversized list ({len(payload)}) at {path}")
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
        raise S1RGuardError(f"Commitment {dkey} already claimed by another worker!")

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
                raise S1RGuardError(f"Missing boundary source digest for {sid}")
            by_cf.setdefault(str(s["same_sign_cf_pair_id"]), {})[
                str(s["amp_tier"])
            ] = digests_by_subject_id[sid]
    for cf_id, td in sorted(by_cf.items()):
        if set(td.keys()) != {"low", "high"} or td["low"] != td["high"]:
            raise S1RGuardError(f"Boundary source twin mismatch on {cf_id}: {td}")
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
        raise S1RGuardError(
            f"Checkpoint bijection failed in {ckpt_dir}: extra={extra[:5]}, missing={missing[:5]}"
        )


def _compute_scientific_module_digests(repo_root: Path) -> dict[str, str]:
    return {
        rel: _sha256_bytes((repo_root / rel).read_bytes())
        for rel in S1R_SCIENTIFIC_MODULES
    }


def _verify_s1r_pre_claim_public_pins(
    repo_root: Path,
    env_path: Path,
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_stage_a_receipt_sha256: str,
    expected_selected_recipe_id: str,
    expected_ciphertext_file_sha256: str,
    expected_module_digests: Mapping[str, str],
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, str]]:
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
    )

    if (
        not freeze_commit_sha
        or len(freeze_commit_sha) < 7
        or len(expected_commitment_sha256) != 64
        or len(expected_runner_sha256) != 64
        or len(expected_manifest_sha256) != 64
        or len(expected_reserve_sha256) != 64
        or len(expected_stage_a_receipt_sha256) != 64
        or len(expected_ciphertext_file_sha256) != 64
        or not expected_selected_recipe_id
    ):
        raise S1RGuardError("All expected SHA-256 pins, recipe_id, and freeze_commit_sha required!")

    runner_p = repo_root / "milestones/scripts/modal_zoo1_s1r_runner.py"
    act_runner = _sha256_bytes(runner_p.read_bytes())
    if act_runner != expected_runner_sha256:
        raise S1RGuardError(f"Runner self-hash {act_runner} != {expected_runner_sha256}")

    act_mods = _compute_scientific_module_digests(repo_root)
    if set(expected_module_digests.keys()) != set(S1R_SCIENTIFIC_MODULES):
        raise S1RGuardError("Module pin keyset mismatch!")
    for rel, exp_h in expected_module_digests.items():
        if act_mods[rel] != exp_h:
            raise S1RGuardError(f"Module {rel} SHA {act_mods[rel]} != {exp_h}")

    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    if manifest["manifest_sha256"] != expected_manifest_sha256:
        raise S1RGuardError(
            f"Recomputed S1-R manifest SHA {manifest['manifest_sha256']} != {expected_manifest_sha256}"
        )
    if pools["escrow_withheld_candidate_sha256"] != expected_reserve_sha256:
        raise S1RGuardError(
            f"Recomputed S1-R reserve SHA {pools['escrow_withheld_candidate_sha256']} != "
            f"{expected_reserve_sha256}"
        )

    sa_path = repo_root / "milestones/06_empirical_and_open_llms/zoo1_s1r_stage_a_teacher_dev_receipt.json"
    _, act_sa_sha, sel_rec = _validate_s1r_stage_a_receipt(
        sa_path, manifest, repo_root=repo_root
    )
    if act_sa_sha != expected_stage_a_receipt_sha256:
        raise S1RGuardError(f"Stage-A receipt SHA {act_sa_sha} != {expected_stage_a_receipt_sha256}")
    if str(sel_rec["recipe_id"]) != expected_selected_recipe_id:
        raise S1RGuardError(f"Selected recipe {sel_rec['recipe_id']} != {expected_selected_recipe_id}")

    if not env_path.exists():
        raise S1RGuardError(f"Missing escrow ciphertext file {env_path}")
    act_ct = _sha256_bytes(env_path.read_bytes())
    if act_ct != expected_ciphertext_file_sha256:
        raise S1RGuardError(f"Ciphertext SHA {act_ct} != {expected_ciphertext_file_sha256}")

    aad_str = (
        f"{PINNED_S1R_ESCROW_SCHEMA}|S1R|{freeze_commit_sha}|"
        f"{expected_reserve_sha256}|{expected_manifest_sha256}|"
        f"{expected_stage_a_receipt_sha256}|{expected_selected_recipe_id}"
    )
    _verify_public_s1r_escrow_header(env_path, aad_str, env=env)
    return manifest, pools, aad_str, act_mods


@app.function(cpu=2.0, memory=4096, timeout=S1R_BUILD_SMOKE_CPU_TIMEOUT_SEC)
def build_s1r_manifest_and_cpu_smoke() -> dict[str, Any]:
    """Run scoped Ruff, AST & timeout checks, 136/136 v1 + v2 disjointness, F_3 & contract smoke."""
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        S1R_STAGE_A_RECIPES,
        S1R_V2_PAYLOAD_SHIFT,
        S1R_V2_VOCAB_SIZE,
        _fp64_logsumexp_kl_and_group_chain,
        build_payload_cyclic_and_scrambled_projectors,
        build_s1r_manifest,
        compute_s1r_width_clone_and_dual_gram_diagnostics,
        evaluate_s1r_teacher_diagnostics,
        generate_s1r_family_pools,
        generate_s1r_v2_shifted24_new_family_pools,
        run_f3_affine_dev_pivot_positive_control,
        run_s1r_dev_paradigm_ablations,
        select_s1r_stage_a_winning_recipe,
        train_s1r_subject_with_recipe,
        verify_canonical_s1r_manifest_dict,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        draw_stratified_384_family_row_indices,
        evaluate_s_c1e_sibling_g9_command,
        s_c1e_target_probs,
        verify_escrow_selected_row_indices,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    t0 = time.perf_counter()
    ruff_proc = subprocess.run(
        ["ruff", "check", *S1R_SCOPED_RUFF_FILES],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise S1RGuardError(f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}")

    runner_p = Path("/repo/milestones/scripts/modal_zoo1_s1r_runner.py")
    ast_check = _verify_s1r_ast_decrypt_placement(runner_p)
    timeout_check = _verify_s1r_worker_decorator_timeouts_equal_reservations(runner_p)

    # Verify archived S1 receipt and reserve remain untouched
    s1_sent_p = Path(
        "/repo/milestones/06_empirical_and_open_llms/zoo1_s_c1e_s1_sentinel_receipt.json"
    )
    if not s1_sent_p.exists():
        raise S1RGuardError("Archived S1 sentinel receipt missing!")
    s1_sent_sha = _sha256_bytes(s1_sent_p.read_bytes())
    assert s1_sent_sha.startswith("7e84b6c8"), f"Unexpected archived S1 receipt SHA {s1_sent_sha}"

    pools = generate_s1r_family_pools()
    assert pools["escrow_withheld_candidate_sha256"] == PINNED_S1R_RESERVE_SHA256
    v2_pools = generate_s1r_v2_shifted24_new_family_pools()
    manifest = build_s1r_manifest(pools=pools)

    # Verify 0 lineage_seed overlap with archived S1 [9,500,000..9,799,999] or Stage-A [18,900,000..18,999,999]
    s1r_seeds = {int(s["lineage_seed"]) for s in manifest["subjects"]}
    sa_seeds = {int(s["lineage_seed"]) for s in manifest["stage_a_paired_dev_subjects"]}
    assert s1r_seeds.isdisjoint(sa_seeds)
    assert min(s1r_seeds) >= 19_500_000

    # Verify pure F_3 affine unlabeled-first pivot positive control (13 & 5 actual label queries -> 0 errors!)
    f3_ctrl = run_f3_affine_dev_pivot_positive_control(
        pools["U_train_3060_seqs"],
        {
            "X_stage_a_holdout_720": pools["X_stage_a_holdout_720_seqs"],
            "X_qc_540": pools["X_qc_seqs"],
            "v2_shifted24_holdout_720": v2_pools["X_holdout_v2_720_seqs"],
        },
    )
    assert f3_ctrl["pivots_selected_strictly_before_label_queries"] is True
    assert (
        f3_ctrl["full_12token_plus_intercept"]["actual_oracle_label_queries_executed"]
        == 13
    )
    assert (
        f3_ctrl["payload_4token_plus_intercept"]["actual_oracle_label_queries_executed"]
        == 5
    )
    for b_res in f3_ctrl["out_of_family_evaluations"].values():
        assert b_res["full13_out_of_family_errors"] == 0
        assert b_res["payload5_out_of_family_errors"] == 0

    # Verify rank-10 cyclic vs token-20-fixed scrambled projectors + frequency audit
    proj_info = build_payload_cyclic_and_scrambled_projectors(
        payload_start=8, reference_seqs=pools["U_train_6658_seqs"]
    )
    assert proj_info["subspace_rank"] == 10
    assert proj_info["token20_offset12_fixed"] is True
    assert proj_info["frequency_and_filler20_audit"]["token20_fixed_point_preserved"] is True

    # Verify ALL 12 recipes execute their FULL 2,496 / 4,992 update iterator and exact example/token counts!
    iter_stream_meta: dict[str, dict[str, Any]] = {}
    for r_id, rec in S1R_STAGE_A_RECIPES.items():
        tr_np = (
            pools["U_train_3060_seqs"]
            if rec["train_pool"] == "U_train_3060"
            else pools["U_train_6658_seqs"]
        )
        _, imeta = train_s1r_subject_with_recipe(
            arch_id="s1_tf_34k",
            train_seqs_np=tr_np,
            u_val=0.50,
            v_val=0.50,
            world_strength=0.74,
            sib_id=1,
            lineage_seed=18900012,
            recipe=rec,
            device=torch.device("cpu"),
            payload_start=8,
            base_vocab_size=C5_VOCAB_SIZE,
            dry_run_iterator_only=True,
        )
        assert imeta["total_updates_executed"] == int(rec["total_updates"])
        assert imeta["total_examples_executed"] == int(rec["total_examples"])
        assert imeta["total_tokens_executed"] == int(rec["total_tokens"])
        iter_stream_meta[r_id] = imeta

    # Verify A1 executes exact 318,240 examples (13 * (191*128 + 32)), NOT 319,488!
    assert (
        iter_stream_meta["A1_w5_bundled_b128_3060fam_wd1e4"]["total_examples_executed"]
        == 318240
    )
    # Verify A3 (no resample) and A4 (context resample) have BIT-IDENTICAL row & payload 4-tuple orders!
    m_a3 = iter_stream_meta["A3_wd_b512_6658fam_wd1e2"]
    m_a4 = iter_stream_meta["A4_context_resample_b512_6658fam_wd1e2"]
    assert m_a3["executed_row_index_order_sha256"] == m_a4["executed_row_index_order_sha256"]
    assert m_a3["executed_payload_cols4to7_sha256"] == m_a4["executed_payload_cols4to7_sha256"]
    assert (
        m_a3["executed_full_example_tokens_sha256"]
        != m_a4["executed_full_example_tokens_sha256"]
    )
    # Verify A9_ctrl and A9 share identical 15,275,520 token count & row/payload orders!
    m_a9c = iter_stream_meta["A9_ctrl_neutral_slot11_raw_b512_6658fam"]
    m_a9p = iter_stream_meta["A9_privileged_f3_slot11_ceiling_b512_6658fam"]
    assert m_a9c["total_tokens_executed"] == 15275520 == m_a9p["total_tokens_executed"]
    assert (
        m_a9c["executed_payload_cols4to7_sha256"]
        == m_a9p["executed_payload_cols4to7_sha256"]
    )

    # Real neural forward/backward/AdamW smoke across GRU bias no_decay, rank-10 projectors (v1 & v2), and A9_ctrl/A9!
    _, gru_a5a_meta = train_s1r_subject_with_recipe(
        arch_id="s1_gru_35k",
        train_seqs_np=pools["U_train_6658_seqs"],
        u_val=0.50,
        v_val=0.50,
        world_strength=0.74,
        sib_id=1,
        lineage_seed=18900022,
        recipe=S1R_STAGE_A_RECIPES["A5a_nodecay_hygiene_b512_6658fam_wd1e2_raw"],
        device=torch.device("cpu"),
        max_updates_override_for_smoke=3,
    )
    expected_gru_biases = {
        "gru.bias_ih_l0",
        "gru.bias_hh_l0",
        "gru.bias_ih_l1",
        "gru.bias_hh_l1",
    }
    assert expected_gru_biases.issubset(set(gru_a5a_meta["nodecay_param_names"]))

    a9_ctrl_params: int | None = None
    for smoke_rid in (
        "A1_w5_bundled_b128_3060fam_wd1e4",
        "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
        "A7_structured_cyclic_residue_b512_6658fam_wd1e2",
        "A8_scrambled_token_groups_b512_6658fam_wd1e2",
        "A9_ctrl_neutral_slot11_raw_b512_6658fam",
        "A9_privileged_f3_slot11_ceiling_b512_6658fam",
    ):
        s_rec = S1R_STAGE_A_RECIPES[smoke_rid]
        s_mod, s_meta = train_s1r_subject_with_recipe(
            arch_id="s1_tf_34k",
            train_seqs_np=(
                pools["U_train_3060_seqs"]
                if s_rec["train_pool"] == "U_train_3060"
                else pools["U_train_6658_seqs"]
            ),
            u_val=0.50,
            v_val=0.50,
            world_strength=0.74,
            sib_id=1,
            lineage_seed=18900012,
            recipe=s_rec,
            device=torch.device("cpu"),
            max_updates_override_for_smoke=3,
        )
        assert s_mod is not None
        _ = evaluate_s1r_teacher_diagnostics(
            s_mod,
            pools["X_stage_a_holdout_720_seqs"][:64],
            0.50,
            0.50,
            0.74,
            1,
            torch.device("cpu"),
            nuisance_orig_np=pools["nuisance_stage_a_orig_seqs"][:16],
            nuisance_shift_np=pools["nuisance_stage_a_shift_seqs"][:16],
            token_repr=str(s_rec["token_repr"]),
            base_vocab_size=C5_VOCAB_SIZE,
        )
        if smoke_rid == "A9_ctrl_neutral_slot11_raw_b512_6658fam":
            a9_ctrl_params = s_meta["unique_params"]
        elif smoke_rid == "A9_privileged_f3_slot11_ceiling_b512_6658fam":
            assert s_meta["unique_params"] == a9_ctrl_params

    # Also smoke-test v2 (+24-shifted, vocab_size=45) neural execution & evaluation on A7!
    v2_mod, _ = train_s1r_subject_with_recipe(
        arch_id="s1_tf_34k",
        train_seqs_np=v2_pools["U_train_v2_6658_seqs"],
        u_val=0.50,
        v_val=0.50,
        world_strength=0.74,
        sib_id=1,
        lineage_seed=18910012,
        recipe=S1R_STAGE_A_RECIPES["A7_structured_cyclic_residue_b512_6658fam_wd1e2"],
        device=torch.device("cpu"),
        payload_start=8 + S1R_V2_PAYLOAD_SHIFT,
        base_vocab_size=S1R_V2_VOCAB_SIZE,
        max_updates_override_for_smoke=2,
    )
    assert v2_mod is not None
    _ = evaluate_s1r_teacher_diagnostics(
        v2_mod,
        v2_pools["X_holdout_v2_720_seqs"][:64],
        0.50,
        0.50,
        0.74,
        1,
        torch.device("cpu"),
        token_repr="structured_per_token_cyclic_residue_rank10",
        base_vocab_size=S1R_V2_VOCAB_SIZE,
    )

    # Verify Stage-A selector branch behavior (both module & pure-stdlib versions!)
    fail_row = {
        "holdout_720_qualified_count": 1,
        "min_ordinary_fact_3way_234_acc": 0.60,
        "min_d_sib_source_style_acc": 0.98,
        "max_arch_mean_nuisance_fact234_flip_rate": 0.30,
        "mean_holdout_720_forward_kl_nats": 0.45,
    }
    pass_row = {
        "holdout_720_qualified_count": 4,
        "min_ordinary_fact_3way_234_acc": 0.97,
        "min_d_sib_source_style_acc": 0.99,
        "max_arch_mean_nuisance_fact234_flip_rate": 0.02,
        "mean_holdout_720_forward_kl_nats": 0.015,
    }
    base_map = {k: dict(fail_row) for k in S1R_STAGE_A_RECIPES}
    # Case 1: Both raw A5b and structured A7 pass -> MUST pick raw A5b!
    m1 = {
        **base_map,
        "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw": dict(pass_row),
        "A7_structured_cyclic_residue_b512_6658fam_wd1e2": {
            **pass_row,
            "mean_holdout_720_forward_kl_nats": 0.008,
        },
    }
    s1_sel = select_s1r_stage_a_winning_recipe(m1)
    assert s1_sel == _select_s1r_stage_a_winning_recipe_pure(m1, S1R_STAGE_A_RECIPES)
    assert s1_sel["selected_recipe_id"] == "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw"
    # Case 2: Only structured A7 passes and scrambled A8 fails -> picks A7 with feature-prior scope!
    m2 = {**base_map, "A7_structured_cyclic_residue_b512_6658fam_wd1e2": dict(pass_row)}
    s2_sel = select_s1r_stage_a_winning_recipe(m2)
    assert s2_sel == _select_s1r_stage_a_winning_recipe_pure(m2, S1R_STAGE_A_RECIPES)
    assert s2_sel["selected_recipe_id"] == "A7_structured_cyclic_residue_b512_6658fam_wd1e2"
    assert (
        s2_sel["promotion_scope_label"]
        == "STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_PRIOR_TEACHER"
    )
    # Case 3: Scrambled A8 ALSO passes -> blocks A7!
    m3 = {
        **m2,
        "A8_scrambled_token_groups_b512_6658fam_wd1e2": dict(pass_row),
    }
    s3_sel = select_s1r_stage_a_winning_recipe(m3)
    assert s3_sel == _select_s1r_stage_a_winning_recipe_pure(m3, S1R_STAGE_A_RECIPES)
    assert not s3_sel["stage_a_passed"] and s3_sel["selected_recipe_id"] is None

    # Verify manifest body recomputation rejects tampered body with preserved manifest_sha256!
    assert (
        verify_canonical_s1r_manifest_dict(manifest, manifest["manifest_sha256"])
        == _recompute_canonical_s1r_manifest_sha256_pure(
            manifest, manifest["manifest_sha256"]
        )
    )
    tampered_man = {**manifest, "rung_subcap_usd": 99.0}
    tamper_caught = 0
    for fn_chk in (
        lambda: verify_canonical_s1r_manifest_dict(
            tampered_man, manifest["manifest_sha256"]
        ),
        lambda: _recompute_canonical_s1r_manifest_sha256_pure(
            tampered_man, manifest["manifest_sha256"]
        ),
    ):
        try:
            fn_chk()
            raise RuntimeError("Tampered manifest body was not rejected!")
        except (ValueError, S1RGuardError):
            tamper_caught += 1
    assert tamper_caught == 2

    # Verify required Wide-30K historical ledger loads $1.400840 local and retains $0.70142932 excess over $0.69941068 settled!
    m6_repo = Path("/repo/milestones/06_empirical_and_open_llms")
    wide_lp = m6_repo / "zoo1_wide_30k_dev_exploration_billing_ledger.json"
    wide_local = _load_required_ledger_local_by_app(wide_lp)
    assert len(wide_local) == 5
    assert abs(sum(wide_local.values()) - 1.400840) < 1e-6
    fake_settled_wide = {
        "ap-8O6vlYafR6m3WssplZBNPV": 0.10,
        "ap-hlglcSjy2exVeLQGkV39OR": 0.12,
        "ap-NaPmRGPm3ENzHqteA7oJTO": 0.15,
        "ap-FN8ZwMYl2YLeFqw8TpbrsI": 0.15,
        "ap-dkINC03ZSySAOPN5X1b03O": 0.17941068,
    }
    rec_wide = _reconcile_app_costs_max_local_vs_settled(wide_local, fake_settled_wide)
    assert abs(rec_wide - 1.400840) < 1e-6
    missing_ledger_caught = False
    try:
        _load_required_ledger_local_by_app(m6_repo / "nonexistent_ledger.json")
    except S1RGuardError:
        missing_ledger_caught = True
    assert missing_ledger_caught

    # Verify Stage-A pre-reservation PASS recovery / HOLD fail-closed / binding-mismatch fail-closed
    # AND rejection of synthetic PASS with missing 48+8 subject rows (Astra pre-sentinel check!),
    # plus cold-sentinel 12/13 & 13/15 integer threshold enforcement (11/13 rejected!)
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        canonical_c5_family_keys_from_seqs,
    )

    repo_r = Path("/repo")
    cur_runner_sha = _sha256_bytes(runner_p.read_bytes())
    sa_bind = _compute_s1r_stage_a_execution_binding(repo_r, manifest, cur_runner_sha)
    committed_sa_p = m6_repo / "zoo1_s1r_stage_a_teacher_dev_receipt.json"
    stage_a_companion_audit: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory() as gtmp:
        gp = Path(gtmp)
        sa_f = gp / "sa.json"
        assert (
            _check_existing_stage_a_receipt_before_reserve(sa_f, sa_bind, manifest)
            is None
        )
        # 1. Row-less synthetic PASS MUST be rejected by BOTH helpers!
        sa_rowless_obj = {
            "schema_version": "muat_zoo1_s1r_stage_a_teacher_dev_receipt_v1",
            "manifest_sha256_verified": sa_bind["manifest_sha256"],
            "runner_sha256_verified": sa_bind["runner_sha256"],
            "scientific_module_digests_verified": sa_bind["scientific_module_digests"],
            "candidate_stage_a_recipes_sha256_verified": sa_bind[
                "candidate_stage_a_recipes_sha256"
            ],
            "stage_a_execution_binding_sha256": sa_bind[
                "stage_a_execution_binding_sha256"
            ],
            "winning_recipe_selection": s1_sel,
        }
        sa_f.write_text(json.dumps(sa_rowless_obj), encoding="utf-8")
        rowless_rejected = 0
        for r_fn in (
            lambda: _check_existing_stage_a_receipt_before_reserve(
                sa_f, sa_bind, manifest
            ),
            lambda: _validate_s1r_stage_a_receipt(sa_f, manifest, repo_root=repo_r),
        ):
            try:
                r_fn()
                raise RuntimeError("Row-less synthetic PASS receipt was not rejected!")
            except S1RGuardError:
                rowless_rejected += 1
        assert rowless_rejected == 2

        # 2. Verify committed immutable Stage-A receipt (48 v1 + 8 v2 rows) if present!
        assert committed_sa_p.exists(), f"Expected committed Stage-A receipt at {committed_sa_p}"
        ver_sa_rec, ver_sa_sha, ver_sel_rec = _validate_s1r_stage_a_receipt(
            committed_sa_p, manifest, repo_root=repo_r
        )
        assert (
            ver_sel_rec["recipe_id"] == "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
        )

        # Clone real 48+8-row receipt with current runner binding to test PASS recovery, HOLD rejection, and tampered-row rejection!
        sa_valid_clone = {
            **ver_sa_rec,
            "runner_sha256_verified": sa_bind["runner_sha256"],
            "stage_a_execution_binding_sha256": sa_bind[
                "stage_a_execution_binding_sha256"
            ],
        }
        sa_f.write_text(json.dumps(sa_valid_clone), encoding="utf-8")
        rec_hit = _check_existing_stage_a_receipt_before_reserve(
            sa_f, sa_bind, manifest
        )
        assert rec_hit is not None

        # Tampering with a single subject's raw JS divergence to break qualification MUST be rejected!
        sa_tampered_row = json.loads(json.dumps(sa_valid_clone))
        sa_tampered_row["detailed_recipe_runs"][
            "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
        ]["subjects"][0]["fresh_lineage_holdout_720_w5_complement_keys"][
            "qc_js_divergence"
        ] = 0.095
        sa_f.write_text(json.dumps(sa_tampered_row), encoding="utf-8")
        tampered_row_caught = False
        try:
            _validate_s1r_stage_a_receipt(sa_f, manifest, repo_root=repo_r)
        except S1RGuardError:
            tampered_row_caught = True
        assert tampered_row_caught

        # Genuine 48-row HOLD receipt (where A6 also failed raw JS) MUST fail closed before reservation!
        sa_genuine_hold = json.loads(json.dumps(sa_valid_clone))
        for subj_h in sa_genuine_hold["detailed_recipe_runs"][
            "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
        ]["subjects"]:
            h_blk = subj_h["fresh_lineage_holdout_720_w5_complement_keys"]
            h_blk["qc_js_divergence"] = 0.080
            h_blk["qualified"] = False
        sa_genuine_hold["recipe_summaries_on_holdout_720_and_historical_xqc"][
            "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
        ] = _summarize_stage_a_recipe_runs(
            sa_genuine_hold["detailed_recipe_runs"][
                "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw"
            ]["subjects"]
        )
        sa_genuine_hold["winning_recipe_selection"] = (
            _select_s1r_stage_a_winning_recipe_pure(
                sa_genuine_hold["recipe_summaries_on_holdout_720_and_historical_xqc"],
                manifest["candidate_stage_a_recipes"],
            )
        )
        assert not sa_genuine_hold["winning_recipe_selection"]["stage_a_passed"]
        sa_f.write_text(json.dumps(sa_genuine_hold), encoding="utf-8")
        hold_caught = False
        try:
            _check_existing_stage_a_receipt_before_reserve(sa_f, sa_bind, manifest)
        except S1RGuardError:
            hold_caught = True
        assert hold_caught

        # Mismatched runner SHA must raise S1RGuardError before reservation
        sa_bad_bind = {**sa_valid_clone, "runner_sha256_verified": "0" * 64}
        sa_f.write_text(json.dumps(sa_bad_bind), encoding="utf-8")
        mismatch_caught = False
        try:
            _check_existing_stage_a_receipt_before_reserve(sa_f, sa_bind, manifest)
        except S1RGuardError:
            mismatch_caught = True
        assert mismatch_caught

        # Build deterministic companion audit (48 v1 rows + 8 v2 rows + shifted-nuisance pool membership labels!)
        u3060_kset = canonical_c5_family_keys_from_seqs(pools["U_train_3060_seqs"])
        u6658_kset = canonical_c5_family_keys_from_seqs(pools["U_train_6658_seqs"])
        uv2_kset = canonical_c5_family_keys_from_seqs(v2_pools["U_train_v2_6658_seqs"])

        def _count_in_pool(
            arr_np: Any, kset: set[tuple[int, int, int, int]]
        ) -> tuple[int, int]:
            tot = int(arr_np.shape[0])
            in_cnt = sum(
                1
                for r in arr_np
                if (int(r[4]), int(r[5]) & ~1, int(r[6]), int(r[7])) in kset
            )
            return in_cnt, tot

        sa_in_3060, sa_tot = _count_in_pool(
            pools["nuisance_stage_a_shift_seqs"], u3060_kset
        )
        sa_in_6658, _ = _count_in_pool(
            pools["nuisance_stage_a_shift_seqs"], u6658_kset
        )
        xqc_in_3060, xqc_tot = _count_in_pool(
            pools["nuisance_xqc_76_shift_seqs"], u3060_kset
        )
        xqc_in_6658, _ = _count_in_pool(
            pools["nuisance_xqc_76_shift_seqs"], u6658_kset
        )
        v2_in_train, v2_tot = _count_in_pool(
            v2_pools["nuisance_v2_shift_seqs"], uv2_kset
        )
        assert sa_in_3060 == 113 and sa_tot == 249 and sa_in_6658 == 249
        assert xqc_in_3060 == 76 and xqc_tot == 76 and xqc_in_6658 == 76
        assert v2_in_train == v2_tot

        v1_48_rows: list[dict[str, Any]] = []
        for r_id, c_rec in manifest["candidate_stage_a_recipes"].items():
            t_pool = str(c_rec["train_pool"])
            is_narrow = t_pool == "U_train_3060"
            in_c = sa_in_3060 if is_narrow else sa_in_6658
            memb_lbl = (
                f"PARTIAL_{sa_in_3060}_OF_{sa_tot}_IN_NARROW_U_TRAIN_3060__"
                f"{sa_tot - sa_in_3060}_UNSEEN_IN_U6658_MINUS_U3060"
                if is_narrow
                else f"FULL_{sa_in_6658}_OF_{sa_tot}_IN_EXPANDED_U_TRAIN_6658"
            )
            for s_row in ver_sa_rec["detailed_recipe_runs"][r_id]["subjects"]:
                h_m = s_row["fresh_lineage_holdout_720_w5_complement_keys"]
                q_m = s_row["historical_s1_xqc_540_benchmark_keys"]
                tr_m = s_row["training_execution"]
                v1_48_rows.append(
                    {
                        "recipe_id": r_id,
                        "train_pool": t_pool,
                        "stage_a_subject_id": s_row["stage_a_subject_id"],
                        "arch_id": s_row["arch_id"],
                        "role": s_row["role"],
                        "u": s_row["u"],
                        "v": s_row["v"],
                        "world_strength": s_row["world_strength"],
                        "lineage_seed": s_row["lineage_seed"],
                        "total_updates_executed": tr_m["total_updates_executed"],
                        "total_examples_executed": tr_m["total_examples_executed"],
                        "total_tokens_executed": tr_m["total_tokens_executed"],
                        "train_wall_sec": tr_m["train_wall_sec"],
                        "holdout_720_qualified": h_m["qualified"],
                        "holdout_720_js_divergence": h_m["qc_js_divergence"],
                        "holdout_720_present_top1": h_m[
                            "qc_present_fact_top1_agreement"
                        ],
                        "holdout_720_forward_kl_nats": h_m["kl_and_group_chain"][
                            "full_forward_kl_nats"
                        ],
                        "holdout_720_fact_3way_234_acc": h_m[
                            "ordinary_fact_d_pres_nonsib"
                        ]["fact_3way_234_top1_accuracy"],
                        "holdout_720_d_sib_acc": h_m["sibling_style_d_sib"][
                            "source_style_top1_accuracy"
                        ],
                        "holdout_720_nuisance_x6_pm8_fact234_flip_rate": h_m[
                            "nuisance_x6_plus_minus_8"
                        ]["fact_3way_234_flip_rate"],
                        "holdout_720_nuisance_x6_pm8_mean_tv": h_m[
                            "nuisance_x6_plus_minus_8"
                        ]["mean_full_tv"],
                        "holdout_720_nuisance_orig_unseen_fact234_acc": h_m[
                            "nuisance_x6_plus_minus_8"
                        ]["orig_3way_fact234_acc"],
                        "holdout_720_nuisance_shifted_endpoint_fact234_acc": h_m[
                            "nuisance_x6_plus_minus_8"
                        ]["shifted_train_key_3way_fact234_acc"],
                        "holdout_720_nuisance_shifted_in_recipe_train_pool_pairs": in_c,
                        "holdout_720_nuisance_total_pairs": sa_tot,
                        "holdout_720_nuisance_shifted_membership_label": memb_lbl,
                        "xqc_540_qualified": q_m["qualified"],
                        "xqc_540_js_divergence": q_m["qc_js_divergence"],
                        "xqc_540_fact_3way_234_acc": q_m[
                            "ordinary_fact_d_pres_nonsib"
                        ]["fact_3way_234_top1_accuracy"],
                        "xqc_540_nuisance_shifted_in_recipe_train_pool_pairs": xqc_tot,
                        "xqc_540_nuisance_total_pairs": xqc_tot,
                    }
                )
        assert len(v1_48_rows) == 48

        v2_8_rows: list[dict[str, Any]] = []
        for r_v2 in sorted(
            ver_sa_rec["detailed_v2_within_universe_runs"].keys()
        ):
            for s_row in ver_sa_rec["detailed_v2_within_universe_runs"][r_v2]:
                dv2 = s_row["within_v2_shifted_universe_holdout_720"]
                tr_v2 = s_row["training_execution"]
                v2_8_rows.append(
                    {
                        "recipe_id": r_v2,
                        "replication_scope": s_row["replication_scope"],
                        "stage_a_subject_id": s_row["stage_a_subject_id"],
                        "arch_id": s_row["arch_id"],
                        "lineage_seed_v2": s_row["lineage_seed_v2"],
                        "total_updates_executed": tr_v2["total_updates_executed"],
                        "total_examples_executed": tr_v2["total_examples_executed"],
                        "total_tokens_executed": tr_v2["total_tokens_executed"],
                        "train_wall_sec": tr_v2["train_wall_sec"],
                        "v2_holdout_720_qualified": dv2["qualified"],
                        "v2_holdout_720_js_divergence": dv2["qc_js_divergence"],
                        "v2_holdout_720_present_top1": dv2[
                            "qc_present_fact_top1_agreement"
                        ],
                        "v2_holdout_720_forward_kl_nats": dv2["kl_and_group_chain"][
                            "full_forward_kl_nats"
                        ],
                        "v2_holdout_720_fact_3way_234_acc": dv2[
                            "ordinary_fact_d_pres_nonsib"
                        ]["fact_3way_234_top1_accuracy"],
                        "v2_holdout_720_d_sib_acc": dv2["sibling_style_d_sib"][
                            "source_style_top1_accuracy"
                        ],
                        "v2_holdout_720_nuisance_x6_pm8_fact234_flip_rate": dv2[
                            "nuisance_x6_plus_minus_8"
                        ]["fact_3way_234_flip_rate"],
                        "v2_holdout_720_nuisance_shifted_in_v2_train_pairs": v2_in_train,
                        "v2_holdout_720_nuisance_total_pairs": v2_tot,
                    }
                )
        assert len(v2_8_rows) == 8

        stage_a_companion_audit = {
            "schema_version": "muat_zoo1_s1r_stage_a_companion_audit_v1",
            "immutable_stage_a_receipt_sha256": ver_sa_sha,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "verified_v1_subject_row_count": len(v1_48_rows),
            "verified_v2_replication_row_count": len(v2_8_rows),
            "replayed_winning_recipe_selection": ver_sa_rec[
                "winning_recipe_selection"
            ],
            "nuisance_shifted_endpoint_training_membership_by_pool": {
                "holdout_720_x6_pm8_total_pairs": sa_tot,
                "narrow_U_train_3060_recipes_A0_A1": {
                    "shifted_keys_in_actual_train_pool": sa_in_3060,
                    "shifted_keys_outside_train_pool_in_U6658_minus_U3060": sa_tot
                    - sa_in_3060,
                    "in_train_fraction": round(sa_in_3060 / float(sa_tot), 6),
                    "membership_label": (
                        "PARTIAL_113_OF_249_IN_NARROW_U_TRAIN_3060__136_UNSEEN_IN_U6658_MINUS_U3060"
                    ),
                },
                "expanded_U_train_6658_recipes_A2_to_A9": {
                    "shifted_keys_in_actual_train_pool": sa_in_6658,
                    "shifted_keys_outside_train_pool": 0,
                    "in_train_fraction": 1.0,
                    "membership_label": "FULL_249_OF_249_IN_EXPANDED_U_TRAIN_6658",
                },
                "historical_xqc_540_x6_pm8_all_v1_recipes": {
                    "total_pairs": xqc_tot,
                    "in_U_train_3060": xqc_in_3060,
                    "in_U_train_6658": xqc_in_6658,
                    "in_train_fraction": 1.0,
                },
                "v2_shifted24_holdout_720_x6_pm8": {
                    "total_pairs": v2_tot,
                    "in_U_train_v2_6658": v2_in_train,
                    "in_train_fraction": 1.0,
                },
            },
            "v1_48_subject_rows": v1_48_rows,
            "v2_8_within_universe_replication_rows": v2_8_rows,
        }

        # Sentinel 12/13 & 13/15 integer check: 11/13 unique weights (84.62%) MUST fail!
        sent_f = gp / "sent.json"
        good_arch_qc = {
            "scheduled_slots": 15,
            "unique_weights": 13,
            "xqc_qualified_slots": 13,
            "xqc_qualified_unique_weights": 12,
            "untouched_d_eval_dev_qualified_slots": 13,
            "untouched_d_eval_dev_qualified_unique_weights": 12,
        }
        good_sent = {
            "schema_version": "muat_zoo1_s1r_sentinel_receipt_v1",
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "stage_a_receipt_sha256_verified": "a" * 64,
            "selected_recipe_id": "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
            "sentinel_blocks": sorted(manifest["sentinel_block_ids"]),
            "cold_fresh_unique_models_trained": 26,
            "sentinel_total_slots": 30,
            "same_sign_byte_identical_source_pairs": 4,
            "per_architecture_qc": {
                "s1_tf_34k": dict(good_arch_qc),
                "s1_gru_35k": dict(good_arch_qc),
            },
            "projected_remaining_s1r_train_plus_eval_usd": 1.20,
            "sentinel_cost_screen_passed": True,
            "billing_after_sentinel": {
                "s1r_effective_spent_usd": 0.50,
                "combined_effective_spent_usd": 6.40,
            },
        }
        sent_f.write_text(json.dumps(good_sent), encoding="utf-8")
        _ = _validate_s1r_sentinel_receipt_for_resume(
            manifest,
            "a" * 64,
            "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
            sent_f,
        )
        bad_11_of_13 = json.loads(json.dumps(good_sent))
        bad_11_of_13["per_architecture_qc"]["s1_tf_34k"][
            "untouched_d_eval_dev_qualified_unique_weights"
        ] = 11
        sent_f.write_text(json.dumps(bad_11_of_13), encoding="utf-8")
        caught_11_13 = False
        try:
            _validate_s1r_sentinel_receipt_for_resume(
                manifest,
                "a" * 64,
                "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
                sent_f,
            )
        except S1RGuardError:
            caught_11_13 = True
        assert caught_11_13

        # Smoke-test run_s1r_dev_paradigm_ablations on CPU (verifying RUNG_SPECS['S1'] binding & zero KeyError: 'S1R')
        ab_blks = {
            "S1R_train_cal_s1_tf_34k_blk00",
            "S1R_train_cal_s1_gru_35k_blk00",
            "S1R_dev_val_s1_tf_34k_blk00",
            "S1R_dev_val_s1_gru_35k_blk00",
        }
        ab_man = {
            **manifest,
            "independent_blocks": [
                b
                for b in manifest["independent_blocks"]
                if b["cluster_block_id"] in ab_blks
            ],
            "subjects": [
                s for s in manifest["subjects"] if s["cluster_block_id"] in ab_blks
            ],
        }
        ab_ck = gp / "ab_ckpts"
        ab_ck.mkdir()
        for s in ab_man["subjects"]:
            torch.manual_seed(int(s["lineage_seed"]))
            m_ab = build_s_rung_arch(s["arch_id"])
            torch.save({"state_dict": m_ab.state_dict()}, ab_ck / f"{s['subject_id']}.pt")
        ab_out = run_s1r_dev_paradigm_ablations(
            manifest=ab_man,
            ckpt_root=ab_ck,
            pools=pools,
            device="cpu",
        )
        assert ab_out["study_id"] == "S1R" and ab_out["architecture_spec_rung"] == "S1"

    # Verify g9 source-disagreement regression (100 retained of 600 -> 1/6, NOT 1.0!)
    src_a = np.zeros(700, dtype=np.int64)
    src_b = np.concatenate([np.ones(600, dtype=np.int64), np.zeros(100, dtype=np.int64)])
    ed_a = np.zeros(700, dtype=np.int64)
    ed_b = np.concatenate([np.ones(100, dtype=np.int64), np.zeros(600, dtype=np.int64)])
    g9_collapse = evaluate_s_c1e_sibling_g9_command(
        edited_pair_preds=[(ed_a, ed_b)] * 4,
        source_pair_preds=[(src_a, src_b)] * 4,
        cluster_ids=["b0", "b1", "b2", "b3"],
        seed=202701,
    )
    assert (
        abs(float(g9_collapse["paired_own_minus_swapped"]["mean"]) - (1.0 / 6.0))
        < 1e-6
    )
    assert not bool(g9_collapse["passes_prereg_g9_command"])

    # Verify escrow draw + 3 tamper rejections
    res_seqs = pools["escrow_withheld_candidate_seqs"]
    valid_draw = draw_stratified_384_family_row_indices(res_seqs, draw_seed=20279901)
    _ = verify_escrow_selected_row_indices(res_seqs, valid_draw)
    rej = 0
    for bad in (
        list(range(3072)),
        valid_draw[:-1] + [6143 if valid_draw[-1] != 6143 else 6142],
        list(range(1536)) + list(range(3072, 4608)),
    ):
        try:
            verify_escrow_selected_row_indices(res_seqs, bad)
            raise RuntimeError("Bad escrow draw passed!")
        except ValueError:
            rej += 1
    assert rej == 3

    # Verify FP64 logsumexp tail stability ([-200, 0] -> ~200 nats, NOT +inf from FP32 underflow!)
    # and explicit +inf -> null chain-rule residual!
    p_tail = np.zeros((2, 8), dtype=np.float64)
    p_tail[:, 0] = 1.0
    z_tail = torch.zeros((2, 8), dtype=torch.float32)
    z_tail[:, 0] = -200.0
    kl_tail = _fp64_logsumexp_kl_and_group_chain(p_tail, z_tail)
    assert 199.0 < kl_tail["full_forward_kl_nats"] < 205.0
    assert kl_tail["kl_chain_rule_abs_residual"] < 1e-11
    z_inf = torch.zeros((2, 8), dtype=torch.float32)
    z_inf[:, 0] = float("-inf")
    kl_inf = _fp64_logsumexp_kl_and_group_chain(p_tail, z_inf)
    assert math.isinf(kl_inf["full_forward_kl_nats"])
    assert kl_inf["kl_chain_rule_abs_residual"] is None

    # Verify 2x width-clone ridge invariance & dual 192x192 Woodbury solve on both architectures
    x_penc_cpu = torch.from_numpy(pools["P_enc_seqs"]).long()
    p_penc_tgt = s_c1e_target_probs(pools["P_enc_seqs"], 0.75, 0.75, 0.80, 0)
    clone_checks = {}
    for aid in ("s1_tf_34k", "s1_gru_35k"):
        torch.manual_seed(202744)
        m_c = build_s_rung_arch(aid)
        clone_checks[aid] = compute_s1r_width_clone_and_dual_gram_diagnostics(
            m_c, aid, x_penc_cpu, p_penc_tgt, ridge=0.35
        )

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "worker_elapsed_sec": elapsed,
        "scoped_ruff_passed": True,
        "ast_decrypt_check": ast_check,
        "decorator_timeout_check": timeout_check,
        "archived_s1_sentinel_sha256_preserved": s1_sent_sha,
        "f3_affine_dev_pivot_control": f3_ctrl,
        "projector_rank10_summary": {
            "subspace_rank": proj_info["subspace_rank"],
            "projector_frobenius_distance_struct_vs_scram": proj_info[
                "projector_frobenius_distance_struct_vs_scram"
            ],
            "x6_plus_8_projector_row_l2_diff": proj_info["x6_plus_8_projector_row_l2_diff"],
        },
        "g9_collapse_regression_retention": g9_collapse["paired_own_minus_swapped"][
            "mean"
        ],
        "fp64_logsumexp_tail_200_kl_nats": kl_tail["full_forward_kl_nats"],
        "width_clone_and_dual_gram_checks": clone_checks,
        "stage_a_companion_audit": stage_a_companion_audit,
        "manifest": manifest,
    }


@app.function(gpu="L4", cpu=4.0, memory=16384, timeout=S1R_MINI_SMOKE_L4_TIMEOUT_SEC)
def verify_s1r_gpu_mini_fixture_smoke() -> dict[str, Any]:
    """Verify forward-vs-reversed `20`-arm order invariance (`0.0`) + contract v1.1 on L4."""
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
        score_s1r_rung_on_split,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import S_C1E_REGISTERED_ARMS
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    t0 = time.perf_counter()
    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    mini_blks = {
        "S1R_dev_val_s1_tf_34k_blk00",
        "S1R_dev_val_s1_gru_35k_blk00",
    }
    mini_man = {
        **manifest,
        "independent_blocks": [
            b for b in manifest["independent_blocks"] if b["cluster_block_id"] in mini_blks
        ],
        "subjects": [
            s for s in manifest["subjects"] if s["cluster_block_id"] in mini_blks
        ],
    }
    with tempfile.TemporaryDirectory() as tmpd:
        troot = Path(tmpd)
        for s in mini_man["subjects"]:
            eff_seed = int(s["lineage_seed"])
            torch.manual_seed(eff_seed)
            torch.cuda.manual_seed_all(eff_seed)
            m = build_s_rung_arch(s["arch_id"]).to("cuda")
            torch.save({"state_dict": m.state_dict()}, troot / f"{s['subject_id']}.pt")

        ev_mini = pools["D_eval_dev_seqs"].reshape(384, 8, 12)[::4].reshape(-1, 12)
        res_fwd = score_s1r_rung_on_split(
            "dev_val",
            mini_man,
            troot,
            pools,
            ev_mini,
            device="cuda",
            direct_steps=4,
            arms_order=S_C1E_REGISTERED_ARMS,
        )
        res_rev = score_s1r_rung_on_split(
            "dev_val",
            mini_man,
            troot,
            pools,
            ev_mini,
            device="cuda",
            direct_steps=4,
            arms_order=tuple(reversed(S_C1E_REGISTERED_ARMS)),
        )
        max_diff = 0.0
        for arm in S_C1E_REGISTERED_ARMS:
            d = abs(
                float(res_fwd["arms"][arm]["corner_target_full_tv"]["mean"])
                - float(res_rev["arms"][arm]["corner_target_full_tv"]["mean"])
            )
            max_diff = max(max_diff, d)
        assert max_diff <= 1e-6, f"Arm-order drift {max_diff} > 1e-6!"
        _assert_pure_aggregates(res_fwd)

    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "n_arms_verified": len(S_C1E_REGISTERED_ARMS),
        "forward_vs_reversed_max_tv_diff": max_diff,
        "scaling_contract_rows_emitted": len(
            res_fwd["scaling_law_measurement_contract_v1_1"][
                "granular_per_block_scaling_contract_rows"
            ]
        ),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=S1R_STAGE_A_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def run_s1r_stage_a_teacher_worker_l4(
    worker_idx: int,
    recipe_ids: list[str],
    run_v2_new_family_check_for: list[str],
    expected_stage_a_binding: dict[str, Any],
) -> dict[str, Any]:
    """Execute assigned Stage-A teacher-only factorial recipes on L4 (`0` editor scores, `0` D_eval_dev!)."""
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        S1R_STAGE_A_PAIRED_SUBJECT_SPECS,
        S1R_STAGE_A_RECIPES,
        S1R_V2_PAYLOAD_SHIFT,
        S1R_V2_VOCAB_SIZE,
        build_s1r_manifest,
        evaluate_s1r_teacher_diagnostics,
        generate_s1r_family_pools,
        generate_s1r_v2_shifted24_new_family_pools,
        run_f3_affine_dev_pivot_positive_control,
        train_s1r_subject_with_recipe,
        verify_canonical_s1r_manifest_dict,
    )

    t0 = time.perf_counter()
    repo_r = Path("/repo")
    s_c1e_dev_vol.reload()
    pools = generate_s1r_family_pools()
    live_man = build_s1r_manifest(pools=pools)
    _ = verify_canonical_s1r_manifest_dict(
        live_man, str(expected_stage_a_binding["manifest_sha256"])
    )
    act_runner = _sha256_bytes(
        (repo_r / "milestones/scripts/modal_zoo1_s1r_runner.py").read_bytes()
    )
    if act_runner != expected_stage_a_binding["runner_sha256"]:
        raise S1RGuardError(
            f"Remote Stage-A runner SHA {act_runner} != {expected_stage_a_binding['runner_sha256']}"
        )
    if (
        _compute_scientific_module_digests(repo_r)
        != expected_stage_a_binding["scientific_module_digests"]
    ):
        raise S1RGuardError("Remote Stage-A scientific_module_digests mismatch!")

    cache_dir = Path("/dev_vol/s1r_stage_a_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    b_sha = str(expected_stage_a_binding["stage_a_execution_binding_sha256"])
    worker_cache_p = cache_dir / f"{b_sha}_worker{worker_idx}.json"
    if worker_cache_p.exists():
        cached_w = json.loads(worker_cache_p.read_text(encoding="utf-8"))
        if (
            isinstance(cached_w, dict)
            and cached_w.get("stage_a_execution_binding_sha256") == b_sha
            and sorted(cached_w.get("recipes_evaluated", {}).keys())
            == sorted(recipe_ids)
        ):
            return {
                **cached_w,
                "recovered_from_durable_worker_cache": True,
                "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
            }

    dev_t = torch.device("cuda")
    v2_pools = generate_s1r_v2_shifted24_new_family_pools()

    per_recipe_out: dict[str, Any] = {}
    for r_id in recipe_ids:
        rec = S1R_STAGE_A_RECIPES[r_id]
        tr_seqs = (
            pools["U_train_3060_seqs"]
            if rec["train_pool"] == "U_train_3060"
            else pools["U_train_6658_seqs"]
        )
        tok_repr = str(rec["token_repr"])
        subj_results: list[dict[str, Any]] = []
        for sp in S1R_STAGE_A_PAIRED_SUBJECT_SPECS:
            mod, tr_meta = train_s1r_subject_with_recipe(
                arch_id=str(sp["arch_id"]),
                train_seqs_np=tr_seqs,
                u_val=float(sp["u"]),
                v_val=float(sp["v"]),
                world_strength=float(sp["world_strength"]),
                sib_id=int(sp["sib_id"]),
                lineage_seed=int(sp["lineage_seed"]),
                recipe=rec,
                device=dev_t,
                payload_start=8,
                base_vocab_size=C5_VOCAB_SIZE,
            )
            assert mod is not None
            hold720_diag = evaluate_s1r_teacher_diagnostics(
                mod,
                pools["X_stage_a_holdout_720_seqs"],
                float(sp["u"]),
                float(sp["v"]),
                float(sp["world_strength"]),
                int(sp["sib_id"]),
                dev_t,
                nuisance_orig_np=pools["nuisance_stage_a_orig_seqs"],
                nuisance_shift_np=pools["nuisance_stage_a_shift_seqs"],
                token_repr=tok_repr,
                base_vocab_size=C5_VOCAB_SIZE,
            )
            # Also report historical X_qc_seqs benchmark (strictly NOT used by selector!)
            xqc_bench_diag = evaluate_s1r_teacher_diagnostics(
                mod,
                pools["X_qc_seqs"],
                float(sp["u"]),
                float(sp["v"]),
                float(sp["world_strength"]),
                int(sp["sib_id"]),
                dev_t,
                nuisance_orig_np=pools["nuisance_xqc_76_orig_seqs"],
                nuisance_shift_np=pools["nuisance_xqc_76_shift_seqs"],
                token_repr=tok_repr,
                base_vocab_size=C5_VOCAB_SIZE,
            )
            subj_results.append(
                {
                    "stage_a_subject_id": sp["stage_a_subject_id"],
                    "arch_id": sp["arch_id"],
                    "role": sp["role"],
                    "u": sp["u"],
                    "v": sp["v"],
                    "world_strength": sp["world_strength"],
                    "lineage_seed": sp["lineage_seed"],
                    "training_execution": tr_meta,
                    "fresh_lineage_holdout_720_w5_complement_keys": hold720_diag,
                    "historical_s1_xqc_540_benchmark_keys": xqc_bench_diag,
                }
            )
        per_recipe_out[r_id] = {
            "recipe": rec,
            "subjects": subj_results,
        }

    v2_out: dict[str, Any] = {}
    for r_id_v2 in run_v2_new_family_check_for:
        rec = S1R_STAGE_A_RECIPES[r_id_v2]
        tok_repr = str(rec["token_repr"])
        v2_subjs: list[dict[str, Any]] = []
        for sp in S1R_STAGE_A_PAIRED_SUBJECT_SPECS:
            mod_v2, tr_v2 = train_s1r_subject_with_recipe(
                arch_id=str(sp["arch_id"]),
                train_seqs_np=v2_pools["U_train_v2_6658_seqs"],
                u_val=float(sp["u"]),
                v_val=float(sp["v"]),
                world_strength=float(sp["world_strength"]),
                sib_id=int(sp["sib_id"]),
                lineage_seed=int(sp["lineage_seed"]) + 10000,
                recipe=rec,
                device=dev_t,
                payload_start=8 + S1R_V2_PAYLOAD_SHIFT,
                base_vocab_size=S1R_V2_VOCAB_SIZE,
            )
            assert mod_v2 is not None
            diag_v2 = evaluate_s1r_teacher_diagnostics(
                mod_v2,
                v2_pools["X_holdout_v2_720_seqs"],
                float(sp["u"]),
                float(sp["v"]),
                float(sp["world_strength"]),
                int(sp["sib_id"]),
                dev_t,
                nuisance_orig_np=v2_pools["nuisance_v2_orig_seqs"],
                nuisance_shift_np=v2_pools["nuisance_v2_shift_seqs"],
                token_repr=tok_repr,
                base_vocab_size=S1R_V2_VOCAB_SIZE,
            )
            v2_subjs.append(
                {
                    "stage_a_subject_id": sp["stage_a_subject_id"],
                    "arch_id": sp["arch_id"],
                    "lineage_seed_v2": int(sp["lineage_seed"]) + 10000,
                    "replication_scope": "WITHIN_V2_SHIFTED_UNIVERSE_HELDOUT_FAMILY_REPLICATION",
                    "training_execution": tr_v2,
                    "within_v2_shifted_universe_holdout_720": diag_v2,
                }
            )
        v2_out[r_id_v2] = v2_subjs

    f3_ctrl_out: dict[str, Any] | None = None
    if worker_idx == 0:
        f3_ctrl_out = run_f3_affine_dev_pivot_positive_control(
            pools["U_train_6658_seqs"],
            {
                "X_stage_a_holdout_720_w5_complement": pools["X_stage_a_holdout_720_seqs"],
                "X_qc_540_historical": pools["X_qc_seqs"],
                "v2_shifted24_cross_universe_holdout_720": v2_pools[
                    "X_holdout_v2_720_seqs"
                ],
            },
        )

    payload_out = {
        "worker_idx": worker_idx,
        "stage_a_execution_binding_sha256": b_sha,
        "recovered_from_durable_worker_cache": False,
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "recipes_evaluated": per_recipe_out,
        "v2_shifted24_within_universe_evaluations": v2_out,
        "f3_affine_dev_pivot_positive_control": f3_ctrl_out,
    }
    tmp_wc = cache_dir / f".{b_sha}_worker{worker_idx}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_wc.write_text(json.dumps(payload_out, sort_keys=True), encoding="utf-8")
    os.replace(tmp_wc, worker_cache_p)
    s_c1e_dev_vol.commit()
    return payload_out


def _inspect_s1r_cached_slots_impl(
    vol_root: Path,
    vol: modal.Volume,
    expected_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        expected_s1r_subject_binding,
        generate_s1r_family_pools,
    )

    t0 = time.perf_counter()
    vol.reload()
    pools = generate_s1r_family_pools()
    ckpt_dir = vol_root / "s1r_checkpoints"
    valid_by_block: dict[str, list[str]] = {}
    digests: dict[str, str] = {}
    qc_by_id: dict[str, dict[str, Any]] = {}
    skipped_corrupt = 0

    for s in expected_subjects:
        sid = str(s["subject_id"])
        fp = ckpt_dir / f"{sid}.pt"
        if not fp.exists():
            continue
        exp_bind = expected_s1r_subject_binding(
            s, pools["pool_digests"], selected_recipe, stage_a_sha
        )
        try:
            raw = fp.read_bytes()
            bl = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if (
                isinstance(bl, dict)
                and bl.get("binding_key") == exp_bind
                and bl.get("arch_id") == s["arch_id"]
                and isinstance(bl.get("qc_metrics"), dict)
            ):
                valid_by_block.setdefault(str(s["cluster_block_id"]), []).append(sid)
                digests[sid] = _sha256_bytes(raw)
                qc_by_id[sid] = bl["qc_metrics"]
        except (OSError, RuntimeError, ValueError, KeyError, EOFError):
            skipped_corrupt += 1

    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "skipped_corrupt_files": skipped_corrupt,
        "valid_by_block": valid_by_block,
        "digests": digests,
        "qc_by_id": qc_by_id,
    }


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=S1R_INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def inspect_s1r_dev_cached_slots(
    expected_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    return _inspect_s1r_cached_slots_impl(
        Path("/dev_vol"), s_c1e_dev_vol, expected_subjects, selected_recipe, stage_a_sha
    )


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=S1R_INSPECT_CPU_TIMEOUT_SEC,
    volumes={"/sealed_vol": s_c1e_sealed_vol},
)
def inspect_s1r_sealed_cached_slots(
    expected_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    return _inspect_s1r_cached_slots_impl(
        Path("/sealed_vol"),
        s_c1e_sealed_vol,
        expected_subjects,
        selected_recipe,
        stage_a_sha,
    )


def _train_s1r_block_shard_impl(
    vol_root: Path,
    vol: modal.Volume,
    block_id: str,
    block_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
    score_untouched_d_eval_dev_teacher_qc: bool = False,
) -> dict[str, Any]:
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        C5_VOCAB_SIZE,
        evaluate_s1r_teacher_diagnostics,
        expected_s1r_subject_binding,
        generate_s1r_family_pools,
        train_s1r_subject_with_recipe,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    t0 = time.perf_counter()
    dev_t = torch.device("cuda")
    vol.reload()
    ckpt_dir = vol_root / "s1r_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pools = generate_s1r_family_pools()
    tr_seqs = (
        pools["U_train_3060_seqs"]
        if selected_recipe["train_pool"] == "U_train_3060"
        else pools["U_train_6658_seqs"]
    )

    # Group slots by canonical binding_key (13 unique bindings per 15-slot block;
    # reuses verified surviving twin bytes if a partial write occurred!)
    by_bind: dict[str, list[dict[str, Any]]] = {}
    for s in block_subjects:
        bk = expected_s1r_subject_binding(
            s, pools["pool_digests"], selected_recipe, stage_a_sha
        )
        by_bind.setdefault(bk, []).append(s)
    assert len(by_bind) == 13 and len(block_subjects) == 15

    fresh_unique_trained = 0
    twin_repaired_from_surviving_bytes = 0
    cached_reused_slots = 0
    digests: dict[str, str] = {}
    qc_by_id: dict[str, dict[str, Any]] = {}
    untouched_dev_qc_by_id: dict[str, dict[str, Any]] = {}
    unique_weight_ids: list[str] = []

    for bk, group_specs in sorted(by_bind.items(), key=lambda kv: kv[1][0]["subject_id"]):
        rep_spec = group_specs[0]
        unique_weight_ids.append(str(rep_spec["subject_id"]))
        surviving_bytes: bytes | None = None
        surviving_blob: dict[str, Any] | None = None
        rejected_partial = 0
        for sp in group_specs:
            fp = ckpt_dir / f"{sp['subject_id']}.pt"
            if not fp.exists():
                continue
            try:
                raw = fp.read_bytes()
                bl = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                if (
                    isinstance(bl, dict)
                    and bl.get("binding_key") == bk
                    and bl.get("arch_id") == sp["arch_id"]
                    and isinstance(bl.get("qc_metrics"), dict)
                ):
                    m_chk = build_s_rung_arch(sp["arch_id"])
                    m_chk.load_state_dict(bl["state_dict"], strict=True)
                    surviving_bytes = raw
                    surviving_blob = bl
                    break
            except (OSError, RuntimeError, ValueError, KeyError, EOFError):
                rejected_partial += 1
        _ = rejected_partial

        if surviving_bytes is not None and surviving_blob is not None:
            for sp in group_specs:
                sid = str(sp["subject_id"])
                fp = ckpt_dir / f"{sid}.pt"
                need_write = True
                if fp.exists() and fp.read_bytes() == surviving_bytes:
                    need_write = False
                    cached_reused_slots += 1
                if need_write:
                    tmp_p = ckpt_dir / f".{sid}.{uuid.uuid4().hex[:8]}.pt.tmp"
                    tmp_p.write_bytes(surviving_bytes)
                    os.replace(tmp_p, fp)
                    twin_repaired_from_surviving_bytes += 1
                digests[sid] = _sha256_bytes(surviving_bytes)
                qc_by_id[sid] = surviving_blob["qc_metrics"]
                if score_untouched_d_eval_dev_teacher_qc:
                    if isinstance(surviving_blob.get("untouched_d_eval_dev_qc"), dict):
                        untouched_dev_qc_by_id[sid] = surviving_blob[
                            "untouched_d_eval_dev_qc"
                        ]
                    else:
                        m_ev = build_s_rung_arch(sp["arch_id"]).to(dev_t)
                        m_ev.load_state_dict(surviving_blob["state_dict"], strict=True)
                        untouched_dev_qc_by_id[sid] = evaluate_s1r_teacher_diagnostics(
                            m_ev,
                            pools["D_eval_dev_seqs"],
                            float(sp["u"]),
                            float(sp["v"]),
                            float(sp["world_strength"]),
                            int(sp["sib_id"]),
                            dev_t,
                            token_repr=str(selected_recipe["token_repr"]),
                            base_vocab_size=C5_VOCAB_SIZE,
                        )
            continue

        mod, tr_meta = train_s1r_subject_with_recipe(
            arch_id=str(rep_spec["arch_id"]),
            train_seqs_np=tr_seqs,
            u_val=float(rep_spec["u"]),
            v_val=float(rep_spec["v"]),
            world_strength=float(rep_spec["world_strength"]),
            sib_id=int(rep_spec["sib_id"]),
            lineage_seed=int(rep_spec["lineage_seed"]),
            recipe=selected_recipe,
            device=dev_t,
            payload_start=8,
            base_vocab_size=C5_VOCAB_SIZE,
        )
        assert mod is not None
        fresh_unique_trained += 1
        qc_xqc = evaluate_s1r_teacher_diagnostics(
            mod,
            pools["X_qc_seqs"],
            float(rep_spec["u"]),
            float(rep_spec["v"]),
            float(rep_spec["world_strength"]),
            int(rep_spec["sib_id"]),
            dev_t,
            nuisance_orig_np=pools["nuisance_xqc_76_orig_seqs"],
            nuisance_shift_np=pools["nuisance_xqc_76_shift_seqs"],
            token_repr=str(selected_recipe["token_repr"]),
            base_vocab_size=C5_VOCAB_SIZE,
        )
        dev_qc: dict[str, Any] | None = None
        if score_untouched_d_eval_dev_teacher_qc:
            dev_qc = evaluate_s1r_teacher_diagnostics(
                mod,
                pools["D_eval_dev_seqs"],
                float(rep_spec["u"]),
                float(rep_spec["v"]),
                float(rep_spec["world_strength"]),
                int(rep_spec["sib_id"]),
                dev_t,
                token_repr=str(selected_recipe["token_repr"]),
                base_vocab_size=C5_VOCAB_SIZE,
            )

        cpu_sd = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        buf = io.BytesIO()
        torch.save(
            {
                "rung_id": "S1R",
                "arch_id": str(rep_spec["arch_id"]),
                "binding_key": bk,
                "selected_recipe_id": str(selected_recipe["recipe_id"]),
                "stage_a_receipt_sha256": stage_a_sha,
                "training_execution": tr_meta,
                "qc_metrics": qc_xqc,
                "untouched_d_eval_dev_qc": dev_qc,
                "state_dict": cpu_sd,
            },
            buf,
        )
        raw_bytes = buf.getvalue()
        d_hex = _sha256_bytes(raw_bytes)
        for sp in group_specs:
            sid = str(sp["subject_id"])
            fp = ckpt_dir / f"{sid}.pt"
            tmp_p = ckpt_dir / f".{sid}.{uuid.uuid4().hex[:8]}.pt.tmp"
            tmp_p.write_bytes(raw_bytes)
            os.replace(tmp_p, fp)
            digests[sid] = d_hex
            qc_by_id[sid] = qc_xqc
            if dev_qc is not None:
                untouched_dev_qc_by_id[sid] = dev_qc

    vol.commit()
    eq_pairs = _assert_paired_boundary_source_digests_equal(block_subjects, digests)
    return {
        "block_id": block_id,
        "arch_id": str(block_subjects[0]["arch_id"]),
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "fresh_unique_models_trained": fresh_unique_trained,
        "twin_repaired_from_surviving_bytes": twin_repaired_from_surviving_bytes,
        "cached_reused_slots": cached_reused_slots,
        "representative_unique_weight_ids": unique_weight_ids,
        "same_sign_byte_identical_source_pairs": eq_pairs,
        "digests": digests,
        "qc_by_id": qc_by_id,
        "untouched_d_eval_dev_qc_by_id": untouched_dev_qc_by_id,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=S1R_SHARD_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def train_s1r_dev_block_l4(
    block_id: str,
    block_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
    score_untouched_d_eval_dev_teacher_qc: bool = False,
) -> dict[str, Any]:
    return _train_s1r_block_shard_impl(
        Path("/dev_vol"),
        s_c1e_dev_vol,
        block_id,
        block_subjects,
        selected_recipe,
        stage_a_sha,
        score_untouched_d_eval_dev_teacher_qc=score_untouched_d_eval_dev_teacher_qc,
    )


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=S1R_SHARD_L4_TIMEOUT_SEC,
    volumes={"/sealed_vol": s_c1e_sealed_vol},
)
def train_s1r_sealed_block_l4(
    block_id: str,
    block_subjects: list[dict[str, Any]],
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
) -> dict[str, Any]:
    return _train_s1r_block_shard_impl(
        Path("/sealed_vol"),
        s_c1e_sealed_vol,
        block_id,
        block_subjects,
        selected_recipe,
        stage_a_sha,
        score_untouched_d_eval_dev_teacher_qc=False,
    )


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=S1R_EVAL_L4_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def evaluate_s1r_dev_l4(
    selected_recipe: dict[str, Any],
    stage_a_sha: str,
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    """Evaluate all `20` parity-locked arms + contract `v1.1` + dev ablations on `dev_val`."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
        run_s1r_dev_paradigm_ablations,
        score_s1r_rung_on_split,
        verify_canonical_s1r_manifest_dict,
    )

    t0 = time.perf_counter()
    s_c1e_dev_vol.reload()
    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    _ = verify_canonical_s1r_manifest_dict(manifest, PINNED_S1R_MANIFEST_SHA256)
    manifest["training_recipe"] = {
        "epochs": int(selected_recipe["total_updates"]) // 48,
        "lr": float(selected_recipe["lr"]),
        "warmup_epochs": max(1, int(selected_recipe["warmup_updates"]) // 48),
        "batch_size": 512 if "b512" in str(selected_recipe["batch_mode"]) else 128,
        "weight_decay": float(selected_recipe["weight_decay"]),
        "grad_clip_norm": 1.0,
        "selected_recipe_id": str(selected_recipe["recipe_id"]),
        "stage_a_receipt_sha256": stage_a_sha,
    }
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")
    pub_subs = [s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")]
    _assert_exact_checkpoint_file_bijection(ckpt_dir, pub_subs)

    dev_score = score_s1r_rung_on_split(
        split_name="dev_val",
        manifest=manifest,
        ckpt_root=ckpt_dir,
        pools=pools,
        eval_seqs=pools["D_eval_dev_seqs"],
        device="cuda",
        measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
    )
    dev_ablations = run_s1r_dev_paradigm_ablations(
        manifest=manifest,
        ckpt_root=ckpt_dir,
        pools=pools,
        device="cuda",
    )
    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "dev_val_results": dev_score,
        "dev_paradigm_ablations": dev_ablations,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=S1R_PREFLIGHT_L4_TIMEOUT_SEC,
    volumes={"/dummy_vol": dummy_vol},
)
def prepare_s1r_dummy_preflight_l4(
    selected_recipe_id: str,
    stage_a_sha: str,
) -> dict[str, Any]:
    """Run `5/5` pre-claim public tamper rejections, extra-file rejection, & surrogate `20`-arm dry run."""
    import sys

    import torch
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        build_s1r_manifest,
        generate_s1r_family_pools,
        score_s1r_rung_on_split,
    )
    from model_zoo.dataset_generation.zoo1_s_c1e_transport import (
        draw_stratified_384_family_row_indices,
    )
    from model_zoo.dataset_generation.zoo1_s_ladder import build_s_rung_arch

    t0 = time.perf_counter()
    repo_r = Path("/repo")
    pools = generate_s1r_family_pools()
    manifest = build_s1r_manifest(pools=pools)
    runner_sha = _sha256_bytes((repo_r / "milestones/scripts/modal_zoo1_s1r_runner.py").read_bytes())
    mod_digests = _compute_scientific_module_digests(repo_r)

    fake_master = os.urandom(64)
    fake_env = {PINNED_EVALUATOR_SECRET_ENV: fake_master.hex()}
    draw_idx = draw_stratified_384_family_row_indices(
        pools["escrow_withheld_candidate_seqs"], draw_seed=20279955
    )
    pt_bytes = json.dumps(
        {"s1r_audit_reserve_row_indices": draw_idx},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    comm_sha = _sha256_bytes(pt_bytes)
    freeze_dummy = "6e8718b5f5755fcb583802d4d9f2e55f9537346e"
    aad_str = (
        f"{PINNED_S1R_ESCROW_SCHEMA}|S1R|{freeze_dummy}|"
        f"{pools['escrow_withheld_candidate_sha256']}|{manifest['manifest_sha256']}|"
        f"{stage_a_sha}|{selected_recipe_id}"
    )
    iv = os.urandom(12)
    ct = AESGCM(fake_master[32:]).encrypt(iv, pt_bytes, aad_str.encode("ascii"))

    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        env_p = tp / "s1r_surrogate.sealed.json"
        env_p.write_text(
            json.dumps(
                {
                    "key_binding": PINNED_KEY_BINDING,
                    "iv_hex": iv.hex(),
                    "aad_base64": base64.b64encode(aad_str.encode("ascii")).decode("ascii"),
                    "ciphertext_and_tag_base64": base64.b64encode(ct).decode("ascii"),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        ct_sha = _sha256_bytes(env_p.read_bytes())

        # Positive pin verification + roundtrip decrypt
        _ = _verify_s1r_pre_claim_public_pins(
            repo_r,
            env_p,
            freeze_dummy,
            comm_sha,
            runner_sha,
            manifest["manifest_sha256"],
            pools["escrow_withheld_candidate_sha256"],
            stage_a_sha,
            selected_recipe_id,
            ct_sha,
            mod_digests,
            env=fake_env,
        )
        dec_idx, _ = _decrypt_and_verify_s1r_escrow(
            env_p,
            pools["escrow_withheld_candidate_seqs"],
            comm_sha,
            aad_str,
            env=fake_env,
        )
        assert dec_idx == draw_idx

        # 5 / 5 pre-claim tamper rejections (0 opens / 0 scores)
        bad_sha = "0" * 64
        tamper_cases = [
            {"expected_runner_sha256": bad_sha},
            {"expected_manifest_sha256": bad_sha},
            {"expected_reserve_sha256": bad_sha},
            {"expected_ciphertext_file_sha256": bad_sha},
            {"freeze_commit_sha": "deadbeef00000000000000000000000000000000"},
        ]
        rejected = 0
        for ov in tamper_cases:
            kw = {
                "repo_root": repo_r,
                "env_path": env_p,
                "freeze_commit_sha": freeze_dummy,
                "expected_commitment_sha256": comm_sha,
                "expected_runner_sha256": runner_sha,
                "expected_manifest_sha256": manifest["manifest_sha256"],
                "expected_reserve_sha256": pools["escrow_withheld_candidate_sha256"],
                "expected_stage_a_receipt_sha256": stage_a_sha,
                "expected_selected_recipe_id": selected_recipe_id,
                "expected_ciphertext_file_sha256": ct_sha,
                "expected_module_digests": mod_digests,
                "env": fake_env,
            }
            kw.update(ov)
            try:
                _verify_s1r_pre_claim_public_pins(**kw)  # type: ignore[arg-type]
                raise RuntimeError(f"Tamper case {ov} unexpectedly passed!")
            except S1RGuardError:
                rejected += 1
        assert rejected == 5

        # Extra checkpoint file rejection check (Astra Request #16)
        ck_d = tp / "ckpts"
        ck_d.mkdir()
        seal_blks = {
            "S1R_sealed_test_s1_tf_34k_blk00",
            "S1R_sealed_test_s1_gru_35k_blk00",
        }
        mini_seal = {
            **manifest,
            "independent_blocks": [
                b
                for b in manifest["independent_blocks"]
                if b["cluster_block_id"] in seal_blks
            ],
            "subjects": [
                s for s in manifest["subjects"] if s["cluster_block_id"] in seal_blks
            ],
        }
        for s in mini_seal["subjects"]:
            torch.manual_seed(int(s["lineage_seed"]))
            m = build_s_rung_arch(s["arch_id"]).to("cuda")
            torch.save({"state_dict": m.state_dict()}, ck_d / f"{s['subject_id']}.pt")

        _assert_exact_checkpoint_file_bijection(ck_d, mini_seal["subjects"])
        rogue = ck_d / "rogue_extra.pt"
        rogue.write_bytes(b"rogue")
        extra_rejected = False
        try:
            _assert_exact_checkpoint_file_bijection(ck_d, mini_seal["subjects"])
        except S1RGuardError:
            extra_rejected = True
        assert extra_rejected
        rogue.unlink()

        surr_eval = pools["escrow_withheld_candidate_seqs"][dec_idx]
        surr_res = score_s1r_rung_on_split(
            "sealed_test",
            mini_seal,
            ck_d,
            pools,
            surr_eval,
            device="cuda",
            direct_steps=4,
        )
        _assert_pure_aggregates(surr_res)

    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "pre_claim_tamper_cases_rejected": rejected,
        "extra_checkpoint_file_rejected": extra_rejected,
        "surrogate_3072_row_20arm_dry_run_passed": True,
    }


@app.function(
    cpu=1.0,
    memory=2048,
    timeout=S1R_DUMMY_CPU_TIMEOUT_SEC,
    volumes={"/dummy_vol": dummy_vol},
)
def _s1r_dummy_race_worker(
    worker_idx: int,
    namespace: str,
    dummy_commitment: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    def _dummy_cb() -> dict[str, Any]:
        time.sleep(0.35)
        return {"dummy_score_ok": True, "winning_worker": worker_idx}

    try:
        out = _execute_durable_claim(
            Path("/dummy_vol"),
            dummy_vol,
            claim_registry_dict,
            namespace,
            dummy_commitment,
            _dummy_cb,
        )
        return {
            "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
            "status": "RETURNED",
            "fresh_evaluation_executed": out["fresh_evaluation_executed"],
            "recovered_from_durable_claim": out["recovered_from_durable_claim"],
        }
    except S1RGuardError as exc:
        return {
            "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
            "status": "CONTENDED_REJECTED_ZERO_OPEN",
            "fresh_evaluation_executed": False,
            "recovered_from_durable_claim": False,
            "reason": str(exc),
        }


def _execute_private_oneshot_s1r_audit_impl(
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_stage_a_receipt_sha256: str,
    expected_selected_recipe_id: str,
    expected_ciphertext_file_sha256: str,
    expected_sealed_checkpoints_agg_sha256: str,
    expected_module_digests: dict[str, str],
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_c_tasks import sha256_canonical_json
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        score_s1r_rung_on_split,
    )

    t0 = time.perf_counter()
    s_c1e_sealed_vol.reload()
    vault_vol.reload()
    repo_r = Path("/repo")
    env_p = Path("/vault/evaluator/s1r-v1.sealed.json")

    # 1. Verify ALL public pins BEFORE touching atomic claim or decryption!
    manifest, pools, aad_str, ver_mods = _verify_s1r_pre_claim_public_pins(
        repo_root=repo_r,
        env_path=env_p,
        freeze_commit_sha=freeze_commit_sha,
        expected_commitment_sha256=expected_commitment_sha256,
        expected_runner_sha256=expected_runner_sha256,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_reserve_sha256=expected_reserve_sha256,
        expected_stage_a_receipt_sha256=expected_stage_a_receipt_sha256,
        expected_selected_recipe_id=expected_selected_recipe_id,
        expected_ciphertext_file_sha256=expected_ciphertext_file_sha256,
        expected_module_digests=expected_module_digests,
    )

    ckpt_dir = Path("/sealed_vol/s1r_checkpoints")
    seal_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
    _assert_exact_checkpoint_file_bijection(ckpt_dir, seal_subs)
    dmap = {
        str(s["subject_id"]): _sha256_bytes((ckpt_dir / f"{s['subject_id']}.pt").read_bytes())
        for s in seal_subs
    }
    act_agg = sha256_canonical_json(dmap)
    if act_agg != expected_sealed_checkpoints_agg_sha256:
        raise S1RGuardError(
            f"Sealed 180-slot checkpoint aggregate {act_agg} != {expected_sealed_checkpoints_agg_sha256}"
        )
    eq_pairs = _assert_paired_boundary_source_digests_equal(seal_subs, dmap)

    sel_rec = manifest["candidate_stage_a_recipes"][expected_selected_recipe_id]
    manifest["training_recipe"] = {
        "epochs": int(sel_rec["total_updates"]) // 48,
        "lr": float(sel_rec["lr"]),
        "warmup_epochs": max(1, int(sel_rec["warmup_updates"]) // 48),
        "batch_size": 512 if "b512" in str(sel_rec["batch_mode"]) else 128,
        "weight_decay": float(sel_rec["weight_decay"]),
        "grad_clip_norm": 1.0,
        "selected_recipe_id": expected_selected_recipe_id,
        "stage_a_receipt_sha256": expected_stage_a_receipt_sha256,
    }

    def _run_private_evaluation_once() -> dict[str, Any]:
        t_sc = time.perf_counter()
        sel_indices, esc_meta = _decrypt_and_verify_s1r_escrow(
            envelope_path=env_p,
            reserve_seqs=pools["escrow_withheld_candidate_seqs"],
            expected_commitment=expected_commitment_sha256,
            expected_aad_str=aad_str,
        )
        audit_seqs = pools["escrow_withheld_candidate_seqs"][sel_indices]
        scored = score_s1r_rung_on_split(
            split_name="sealed_test",
            manifest=manifest,
            ckpt_root=ckpt_dir,
            pools=pools,
            eval_seqs=audit_seqs,
            device="cuda",
            measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
        )
        return {
            "schema_version": "muat_m6_02b_s1r_sealed_confirmatory_receipt_v1",
            "study_id": "M6-02B-S1-R",
            "sealed_split_looks": 1,
            "freeze_commit_sha_verified": freeze_commit_sha,
            "runner_sha256_verified": expected_runner_sha256,
            "manifest_sha256_verified": expected_manifest_sha256,
            "reserve_sha256_verified": expected_reserve_sha256,
            "stage_a_receipt_sha256_verified": expected_stage_a_receipt_sha256,
            "selected_recipe_id_verified": expected_selected_recipe_id,
            "selected_recipe_scope_label": sel_rec["promotion_scope_label"],
            "sealed_180slot_checkpoints_agg_sha256_verified": act_agg,
            "same_sign_byte_identical_source_pairs_verified": eq_pairs,
            "scientific_module_digests_verified": ver_mods,
            "escrow_verification": esc_meta,
            "evaluation_wall_sec": round(time.perf_counter() - t_sc, 4),
            "confirmatory_results": scored,
        }

    claim_out = _execute_durable_claim(
        vol_root=Path("/sealed_vol"),
        vol=s_c1e_sealed_vol,
        claim_dict=claim_registry_dict,
        namespace="m6_02b_s1r_confirmatory_v1",
        commitment_sha256=expected_commitment_sha256,
        run_once_fn=_run_private_evaluation_once,
    )
    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "fresh_evaluation_executed": claim_out["fresh_evaluation_executed"],
        "recovered_from_durable_claim": claim_out["recovered_from_durable_claim"],
        "result": claim_out["result"],
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=S1R_EVAL_L4_TIMEOUT_SEC,
    volumes={"/sealed_vol": s_c1e_sealed_vol, "/vault": vault_vol},
    secrets=[modal.Secret.from_name("muat-zoo1-v4-evaluator-master")],
)
def execute_private_oneshot_s1r_audit_l4(
    freeze_commit_sha: str,
    expected_commitment_sha256: str,
    expected_runner_sha256: str,
    expected_manifest_sha256: str,
    expected_reserve_sha256: str,
    expected_stage_a_receipt_sha256: str,
    expected_selected_recipe_id: str,
    expected_ciphertext_file_sha256: str,
    expected_sealed_checkpoints_agg_sha256: str,
    expected_module_digests: dict[str, str],
    measured_offline_teacher_gpu_ms_per_ckpt: float | None = None,
) -> dict[str, Any]:
    return _execute_private_oneshot_s1r_audit_impl(
        freeze_commit_sha=freeze_commit_sha,
        expected_commitment_sha256=expected_commitment_sha256,
        expected_runner_sha256=expected_runner_sha256,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_reserve_sha256=expected_reserve_sha256,
        expected_stage_a_receipt_sha256=expected_stage_a_receipt_sha256,
        expected_selected_recipe_id=expected_selected_recipe_id,
        expected_ciphertext_file_sha256=expected_ciphertext_file_sha256,
        expected_sealed_checkpoints_agg_sha256=expected_sealed_checkpoints_agg_sha256,
        expected_module_digests=expected_module_digests,
        measured_offline_teacher_gpu_ms_per_ckpt=measured_offline_teacher_gpu_ms_per_ckpt,
    )


@app.local_entrypoint()
def main(
    mode: str = "build-manifest-and-smoke",
    cpu_only: bool = False,
    confirm_astra_s1r_stage_a_approved: bool = False,
    confirm_astra_s1r_sentinel_approved: bool = False,
    confirm_astra_s1r_dev_remaining_approved: bool = False,
    confirm_astra_s1r_sealed_gen_approved: bool = False,
    confirm_astra_s1r_oneshot_approved: bool = False,
    freeze_commit_sha: str = "",
    expected_commitment_sha256: str = "",
    expected_ciphertext_file_sha256: str = "",
    expected_sealed_checkpoints_agg_sha256: str = "",
) -> None:
    m6_dir = REPO_ROOT / "milestones/06_empirical_and_open_llms"
    manifest_p = m6_dir / "zoo1_s1r_manifest.json"
    ledger_p = m6_dir / "zoo1_s1r_billing_ledger.json"
    stage_a_p = m6_dir / "zoo1_s1r_stage_a_teacher_dev_receipt.json"
    sentinel_p = m6_dir / "zoo1_s1r_sentinel_receipt.json"
    dev_res_p = m6_dir / "zoo1_s1r_dev_results.json"
    preflight_p = m6_dir / "zoo1_s1r_preflight_receipt.json"
    sealed_gen_p = m6_dir / "zoo1_s1r_sealed_generation_receipt.json"
    oneshot_p = m6_dir / "zoo1_s1r_sealed_confirmatory_results.json"

    runner_p = REPO_ROOT / "milestones/scripts/modal_zoo1_s1r_runner.py"
    runner_sha = _sha256_bytes(runner_p.read_bytes())
    _ = _verify_s1r_ast_decrypt_placement(runner_p)
    _ = _verify_s1r_worker_decorator_timeouts_equal_reservations(runner_p)

    if mode == "build-manifest-and-smoke":
        eid_cpu, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "build_manifest_cpu_smoke",
            1,
            S1R_BUILD_SMOKE_CPU_TIMEOUT_SEC,
            CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        try:
            cpu_out = build_s1r_manifest_and_cpu_smoke.remote()
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_cpu,
                [float(cpu_out["worker_elapsed_sec"])],
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(
                ledger_p, eid_cpu, str(exc)
            )
            raise

        manifest = cpu_out["manifest"]
        if (
            PINNED_S1R_MANIFEST_SHA256 != "UNPINNED_INITIAL_BUILD"
            and manifest["manifest_sha256"] != PINNED_S1R_MANIFEST_SHA256
        ):
            raise S1RGuardError(
                f"Manifest SHA {manifest['manifest_sha256']} != PINNED_S1R_MANIFEST_SHA256 "
                f"{PINNED_S1R_MANIFEST_SHA256}"
            )
        manifest_p.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if cpu_out.get("stage_a_companion_audit") is not None:
            comp_p = m6_dir / "zoo1_s1r_stage_a_companion_audit.json"
            comp_p.write_text(
                json.dumps(
                    cpu_out["stage_a_companion_audit"], indent=2, sort_keys=True
                )
                + "\n",
                encoding="utf-8",
            )

        gpu_smoke_out: dict[str, Any] | None = None
        if not cpu_only:
            eid_gpu, _ = _reserve_s1r_stage_before_launch(
                REPO_ROOT,
                ledger_p,
                "mini_fixture_gpu_smoke",
                1,
                S1R_MINI_SMOKE_L4_TIMEOUT_SEC,
                FULL_L4_CONTAINER_USD_PER_HR,
            )
            try:
                gpu_smoke_out = verify_s1r_gpu_mini_fixture_smoke.remote()
                _finalize_s1r_stage_after_return(
                    ledger_p,
                    eid_gpu,
                    [float(gpu_smoke_out["worker_elapsed_sec"])],
                    FULL_L4_CONTAINER_USD_PER_HR,
                )
            except Exception as exc:
                _mark_s1r_stage_failed_retaining_full_reservation(
                    ledger_p, eid_gpu, str(exc)
                )
                raise

        bill = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "cpu_only": cpu_only,
                    "runner_sha256": runner_sha,
                    "manifest_sha256": manifest["manifest_sha256"],
                    "reserve_sha256": PINNED_S1R_RESERVE_SHA256,
                    "cpu_smoke_elapsed_sec": cpu_out["worker_elapsed_sec"],
                    "gpu_mini_smoke": gpu_smoke_out,
                    "billing": bill,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if not manifest_p.exists():
        raise S1RGuardError(f"Missing {manifest_p}; run build-manifest-and-smoke first!")
    if PINNED_S1R_MANIFEST_SHA256 == "UNPINNED_INITIAL_BUILD" or len(PINNED_S1R_MANIFEST_SHA256) != 64:
        raise S1RGuardError("PINNED_S1R_MANIFEST_SHA256 must be a 64-hex pin before execution!")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    # Recompute canonical SHA-256 over the manifest BODY (`0` trust in stored manifest_sha256 field!)
    _ = _recompute_canonical_s1r_manifest_sha256_pure(manifest, PINNED_S1R_MANIFEST_SHA256)

    if mode == "run-stage-a-teacher-dev":
        if not confirm_astra_s1r_stage_a_approved:
            raise S1RGuardError(
                "Stage-A requires --confirm-astra-s1r-stage-a-approved!"
            )
        sa_binding = _compute_s1r_stage_a_execution_binding(
            REPO_ROOT, manifest, runner_sha
        )
        # Return verified existing PASS or fail closed on HOLD/mismatch BEFORE reserving compute!
        existing_sa = _check_existing_stage_a_receipt_before_reserve(
            stage_a_p, sa_binding, manifest
        )
        if existing_sa is not None:
            bill_now = compute_effective_s1r_and_global_spend_summary(
                REPO_ROOT, ledger_p
            )
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "recovered_existing_stage_a_receipt": True,
                        "zero_new_compute_reserved": True,
                        "stage_a_receipt_sha256": existing_sa["stage_a_receipt_sha256"],
                        "winning_recipe_selection": existing_sa["receipt"][
                            "winning_recipe_selection"
                        ],
                        "billing": bill_now,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return

        cand_recipes = manifest["candidate_stage_a_recipes"]
        all_r_ids = list(cand_recipes.keys())
        # Split 12 recipes + 2 v2 replications (15 1x-equivalents) evenly 5 / 5 / 5 across 3 L4 workers!
        w0_ids = [
            "A0_exact_s1_b512_3060fam_wd1e4",
            "A1_w5_bundled_b128_3060fam_wd1e4",
            "A2_coverage_b512_6658fam_wd1e4",
            "A6_grok_2x_exposure_b512_6658fam_wd1e2_raw",
        ]
        w1_ids = [
            "A3_wd_b512_6658fam_wd1e2",
            "A4_context_resample_b512_6658fam_wd1e2",
            "A5a_nodecay_hygiene_b512_6658fam_wd1e2_raw",
            "A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw",
        ]
        w2_ids = [
            "A7_structured_cyclic_residue_b512_6658fam_wd1e2",
            "A8_scrambled_token_groups_b512_6658fam_wd1e2",
            "A9_ctrl_neutral_slot11_raw_b512_6658fam",
            "A9_privileged_f3_slot11_ceiling_b512_6658fam",
        ]
        if sorted(w0_ids + w1_ids + w2_ids) != sorted(all_r_ids):
            raise S1RGuardError("Stage-A worker recipe partition mismatch vs manifest!")

        eid_sa, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "stage_a_teacher_factorial_3xL4",
            S1R_STAGE_A_N_WORKERS,
            S1R_STAGE_A_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        )
        try:
            outs = list(
                run_s1r_stage_a_teacher_worker_l4.starmap(
                    [
                        (0, w0_ids, [], sa_binding),
                        (
                            1,
                            w1_ids,
                            ["A5b_pos_init_std0p5_b512_6658fam_wd1e2_raw"],
                            sa_binding,
                        ),
                        (
                            2,
                            w2_ids,
                            ["A7_structured_cyclic_residue_b512_6658fam_wd1e2"],
                            sa_binding,
                        ),
                    ]
                )
            )
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_sa,
                [float(o["worker_elapsed_sec"]) for o in outs],
                FULL_L4_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(ledger_p, eid_sa, str(exc))
            raise

        merged_recipes: dict[str, Any] = {}
        merged_v2: dict[str, Any] = {}
        f3_ctrl: dict[str, Any] | None = None
        for o in outs:
            merged_recipes.update(o["recipes_evaluated"])
            merged_v2.update(o["v2_shifted24_within_universe_evaluations"])
            if o.get("f3_affine_dev_pivot_positive_control") is not None:
                f3_ctrl = o["f3_affine_dev_pivot_positive_control"]
        if f3_ctrl is None:
            raise S1RGuardError("Missing f3_affine_dev_pivot_positive_control from worker 0!")

        summaries = {
            r_id: _summarize_stage_a_recipe_runs(merged_recipes[r_id]["subjects"])
            for r_id in all_r_ids
        }
        v2_summaries = {
            r_id: {
                "replication_scope": "WITHIN_V2_SHIFTED_UNIVERSE_HELDOUT_FAMILY_REPLICATION",
                "n_v2_subjects": len(s_list),
                "v2_within_universe_qualified_count": sum(
                    1
                    for s in s_list
                    if s["within_v2_shifted_universe_holdout_720"]["qualified"]
                ),
                "mean_v2_js_divergence": round(
                    sum(
                        float(
                            s["within_v2_shifted_universe_holdout_720"][
                                "qc_js_divergence"
                            ]
                        )
                        for s in s_list
                    )
                    / len(s_list),
                    6,
                ),
                "min_v2_ordinary_fact_3way_234_acc": round(
                    min(
                        float(
                            s["within_v2_shifted_universe_holdout_720"][
                                "ordinary_fact_d_pres_nonsib"
                            ]["fact_3way_234_top1_accuracy"]
                        )
                        for s in s_list
                    ),
                    6,
                ),
            }
            for r_id, s_list in merged_v2.items()
        }
        selection = _select_s1r_stage_a_winning_recipe_pure(summaries, cand_recipes)
        bill = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        receipt = {
            "schema_version": "muat_zoo1_s1r_stage_a_teacher_dev_receipt_v1",
            "rung_id": "S1R",
            "runner_sha256_verified": runner_sha,
            "manifest_sha256_verified": sa_binding["manifest_sha256"],
            "scientific_module_digests_verified": sa_binding[
                "scientific_module_digests"
            ],
            "candidate_stage_a_recipes_sha256_verified": sa_binding[
                "candidate_stage_a_recipes_sha256"
            ],
            "stage_a_execution_binding_sha256": sa_binding[
                "stage_a_execution_binding_sha256"
            ],
            "modal_app_id": str(getattr(app, "app_id", "")),
            "zero_native_editor_scores_executed": True,
            "zero_d_eval_dev_rows_touched": True,
            "zero_escrow_vault_mounts": True,
            "f3_affine_dev_pivot_positive_control": f3_ctrl,
            "recipe_summaries_on_holdout_720_and_historical_xqc": summaries,
            "v2_shifted24_within_universe_replication_summaries": v2_summaries,
            "winning_recipe_selection": selection,
            "detailed_recipe_runs": merged_recipes,
            "detailed_v2_within_universe_runs": merged_v2,
            "billing_after_stage_a": bill,
        }
        tmp_sa = stage_a_p.with_suffix(".json.tmp")
        tmp_sa.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp_sa.replace(stage_a_p)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "recovered_existing_stage_a_receipt": False,
                    "stage_a_receipt_sha256": _sha256_bytes(stage_a_p.read_bytes()),
                    "winning_recipe_selection": selection,
                    "v2_shifted24_within_universe_replication_summaries": v2_summaries,
                    "billing_after_stage_a": bill,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    _, stage_a_sha, selected_recipe = _validate_s1r_stage_a_receipt(
        stage_a_p, manifest, repo_root=REPO_ROOT
    )
    sel_rec_id = str(selected_recipe["recipe_id"])

    if mode == "run-sentinel-only":
        if not confirm_astra_s1r_sentinel_approved:
            raise S1RGuardError(
                "Sentinel requires --confirm-astra-s1r-sentinel-approved!"
            )
        # Return verified existing PASS or fail closed on HOLD/mismatch BEFORE reserving compute!
        if sentinel_p.exists():
            existing_sent = _validate_s1r_sentinel_receipt_for_resume(
                manifest, stage_a_sha, sel_rec_id, sentinel_p
            )
            if existing_sent.get("runner_sha256_verified") != runner_sha:
                raise S1RGuardError(
                    "Existing sentinel receipt runner_sha256 mismatch; refusing overwrite!"
                )
            print(
                json.dumps(
                    {
                        **existing_sent,
                        "recovered_existing_sentinel_receipt": True,
                        "zero_new_compute_reserved": True,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return

        sent_blks = sorted(str(b) for b in manifest["sentinel_block_ids"])
        args_sent = [
            (
                blk_id,
                [s for s in manifest["subjects"] if s["cluster_block_id"] == blk_id],
                selected_recipe,
                stage_a_sha,
                True,
            )
            for blk_id in sent_blks
        ]
        eid_s, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "cold_sentinel_2blocks_l4",
            len(args_sent),
            S1R_SHARD_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        )
        try:
            s_outs = list(train_s1r_dev_block_l4.starmap(args_sent))
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_s,
                [float(o["worker_elapsed_sec"]) for o in s_outs],
                FULL_L4_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(ledger_p, eid_s, str(exc))
            raise

        total_fresh = sum(int(o["fresh_unique_models_trained"]) for o in s_outs)
        sum_sec = sum(float(o["worker_elapsed_sec"]) for o in s_outs)
        eq_pairs = sum(int(o["same_sign_byte_identical_source_pairs"]) for o in s_outs)
        per_arch_qc: dict[str, Any] = {}
        total_q_slots = 0
        total_slots = 0
        all_arch_qc_ok = True

        for o in s_outs:
            aid = str(o["arch_id"])
            blk_subs = [
                s
                for s in manifest["subjects"]
                if s["cluster_block_id"] == o["block_id"]
            ]
            uniq_ids = set(o["representative_unique_weight_ids"])
            assert len(blk_subs) == 15 and len(uniq_ids) == 13
            q_s = sum(1 for s in blk_subs if o["qc_by_id"][s["subject_id"]]["qualified"])
            q_u = sum(1 for uid in uniq_ids if o["qc_by_id"][uid]["qualified"])
            q_dev_s = sum(
                1
                for s in blk_subs
                if o["untouched_d_eval_dev_qc_by_id"][s["subject_id"]]["qualified"]
            )
            q_dev_u = sum(
                1
                for uid in uniq_ids
                if o["untouched_d_eval_dev_qc_by_id"][uid]["qualified"]
            )
            by_role = {}
            for r_nm in ("block_axes_cal", "block_oneshot_05_05", "block_source"):
                r_subs = [s for s in blk_subs if s["role"] == r_nm]
                by_role[r_nm] = {
                    "scheduled_slots": len(r_subs),
                    "xqc_qualified_slots": sum(
                        1
                        for s in r_subs
                        if o["qc_by_id"][s["subject_id"]]["qualified"]
                    ),
                    "xqc_js_le_0p035_slots": sum(
                        1
                        for s in r_subs
                        if float(o["qc_by_id"][s["subject_id"]]["qc_js_divergence"])
                        <= 0.035
                    ),
                    "untouched_d_eval_dev_qualified_slots": sum(
                        1
                        for s in r_subs
                        if o["untouched_d_eval_dev_qc_by_id"][s["subject_id"]][
                            "qualified"
                        ]
                    ),
                }
            s_rate = q_s / 15.0
            u_rate = q_u / 13.0
            ds_rate = q_dev_s / 15.0
            du_rate = q_dev_u / 13.0
            if (
                q_s < S1R_MIN_SENTINEL_SLOTS_OUT_OF_15
                or q_u < S1R_MIN_SENTINEL_UNIQUE_OUT_OF_13
                or q_dev_s < S1R_MIN_SENTINEL_SLOTS_OUT_OF_15
                or q_dev_u < S1R_MIN_SENTINEL_UNIQUE_OUT_OF_13
                or s_rate < MIN_COHORT_QUAL_RATE
                or u_rate < MIN_COHORT_QUAL_RATE
                or ds_rate < MIN_COHORT_QUAL_RATE
                or du_rate < MIN_COHORT_QUAL_RATE
            ):
                all_arch_qc_ok = False
            per_arch_qc[aid] = {
                "block_id": o["block_id"],
                "scheduled_slots": 15,
                "unique_weights": 13,
                "min_required_slots_out_of_15": S1R_MIN_SENTINEL_SLOTS_OUT_OF_15,
                "min_required_unique_weights_out_of_13": S1R_MIN_SENTINEL_UNIQUE_OUT_OF_13,
                "xqc_qualified_slots": q_s,
                "xqc_slot_qualification_rate": round(s_rate, 6),
                "xqc_qualified_unique_weights": q_u,
                "xqc_unique_weight_qualification_rate": round(u_rate, 6),
                "untouched_d_eval_dev_qualified_slots": q_dev_s,
                "untouched_d_eval_dev_slot_qualification_rate": round(ds_rate, 6),
                "untouched_d_eval_dev_qualified_unique_weights": q_dev_u,
                "untouched_d_eval_dev_unique_weight_qualification_rate": round(du_rate, 6),
                "by_role": by_role,
            }
            total_q_slots += q_s
            total_slots += len(blk_subs)

        cold_sec_per_model = sum_sec / max(1, total_fresh)
        # Remaining work: 20 blocks (8 dev/cal + 12 sealed = 260 unique models) + 20 shard
        # container overheads + dev_eval (~180s) + preflight (~160s) + oneshot (~180s) + inspect (~40s)
        rem_l4_sec = (
            260.0 * cold_sec_per_model
            + 20.0 * CONTAINER_OVERHEAD_SEC
            + 3.0 * (180.0 + CONTAINER_OVERHEAD_SEC)
        )
        proj_rem_usd = round(
            (rem_l4_sec / 3600.0) * FULL_L4_CONTAINER_USD_PER_HR + 0.04, 6
        )
        bill_after = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        cost_ok = bool(
            total_fresh == 26
            and (float(bill_after["s1r_effective_spent_usd"]) + proj_rem_usd)
            <= HARD_S1R_SUBCAP_USD
            and (float(bill_after["combined_effective_spent_usd"]) + proj_rem_usd)
            <= HARD_COMBINED_C1E_PLUS_S_CAP_USD
        )

        sent_rec = {
            "schema_version": "muat_zoo1_s1r_sentinel_receipt_v1",
            "rung_id": "S1R",
            "runner_sha256_verified": runner_sha,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "stage_a_receipt_sha256_verified": stage_a_sha,
            "selected_recipe_id": sel_rec_id,
            "modal_app_id": str(getattr(app, "app_id", "")),
            "sentinel_blocks": sent_blks,
            "cold_fresh_unique_models_trained": total_fresh,
            "sentinel_total_slots": total_slots,
            "sentinel_qualified_slots": total_q_slots,
            "sentinel_qualification_rate": round(
                total_q_slots / float(max(1, total_slots)), 6
            ),
            "same_sign_byte_identical_source_pairs": eq_pairs,
            "per_architecture_qc": per_arch_qc,
            "all_architectures_pass_85pct_qc": all_arch_qc_ok,
            "summed_gpu_elapsed_sec": round(sum_sec, 4),
            "cold_sec_per_unique_model": round(cold_sec_per_model, 6),
            "projected_remaining_s1r_train_plus_eval_usd": proj_rem_usd,
            "sentinel_cost_screen_passed": cost_ok,
            "billing_after_sentinel": bill_after,
        }
        sentinel_p.write_text(
            json.dumps(sent_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if total_fresh != 26 or not all_arch_qc_ok or not cost_ok:
            raise S1RGuardError(
                f"S1-R SENTINEL HOLD: fresh={total_fresh}/26, qc_ok={all_arch_qc_ok}, "
                f"cost_ok={cost_ok}, proj_rem=${proj_rem_usd}"
            )
        print(json.dumps(sent_rec, indent=2, sort_keys=True))
        return

    if mode == "run-dev-remaining":
        if not confirm_astra_s1r_dev_remaining_approved:
            raise S1RGuardError(
                "run-dev-remaining requires --confirm-astra-s1r-dev-remaining-approved!"
            )
        sent_rec = _validate_s1r_sentinel_receipt_for_resume(
            manifest, stage_a_sha, sel_rec_id, sentinel_p
        )
        pub_subs = [
            s for s in manifest["subjects"] if s["split"] in ("train_cal", "dev_val")
        ]
        eid_i, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "inspect_dev_cache",
            1,
            S1R_INSPECT_CPU_TIMEOUT_SEC,
            CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        try:
            insp = inspect_s1r_dev_cached_slots.remote(
                pub_subs, selected_recipe, stage_a_sha
            )
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_i,
                [float(insp["worker_elapsed_sec"])],
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(ledger_p, eid_i, str(exc))
            raise

        pub_blks = sorted(
            b["cluster_block_id"]
            for b in manifest["independent_blocks"]
            if b["split"] in ("train_cal", "dev_val")
        )
        rem_blks = [
            b for b in pub_blks if len(insp["valid_by_block"].get(b, [])) < 15
        ]
        qc_map: dict[str, dict[str, Any]] = dict(insp["qc_by_id"])
        dig_map: dict[str, str] = dict(insp["digests"])

        eval_reserve = _worker_batch_upper_bound_usd(
            1, S1R_EVAL_L4_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
        )
        cursor_b = 0
        while cursor_b < len(rem_blks):
            rem_cnt = len(rem_blks) - cursor_b
            max_k = min(MAX_CONCURRENT_S1R_SHARD_WORKERS, rem_cnt)
            chosen_k = 0
            for cand_k in range(max_k, 0, -1):
                chk_b = compute_effective_s1r_and_global_spend_summary(
                    REPO_ROOT,
                    ledger_p,
                    next_stage_upper_bound_usd=_worker_batch_upper_bound_usd(
                        cand_k, S1R_SHARD_L4_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
                    )
                    + eval_reserve,
                )
                if (
                    chk_b["s1r_worst_case_committed_usd"] <= HARD_S1R_SUBCAP_USD
                    and chk_b["combined_worst_case_committed_usd"]
                    <= HARD_COMBINED_C1E_PLUS_S_CAP_USD
                ):
                    chosen_k = cand_k
                    break
            if chosen_k <= 0:
                raise S1RGuardError(
                    "Insufficient S1-R ($2.50) or global ($18.00) headroom for "
                    "dev_remaining shard + dev_eval reservation!"
                )
            batch_blks = rem_blks[cursor_b : cursor_b + chosen_k]
            b_args = [
                (
                    b_id,
                    [s for s in pub_subs if s["cluster_block_id"] == b_id],
                    selected_recipe,
                    stage_a_sha,
                    False,
                )
                for b_id in batch_blks
            ]
            eid_b, _ = _reserve_s1r_stage_before_launch(
                REPO_ROOT,
                ledger_p,
                f"dev_remaining_batch_{cursor_b}",
                len(b_args),
                S1R_SHARD_L4_TIMEOUT_SEC,
                FULL_L4_CONTAINER_USD_PER_HR,
            )
            try:
                b_outs = list(train_s1r_dev_block_l4.starmap(b_args))
                _finalize_s1r_stage_after_return(
                    ledger_p,
                    eid_b,
                    [float(o["worker_elapsed_sec"]) for o in b_outs],
                    FULL_L4_CONTAINER_USD_PER_HR,
                )
            except Exception as exc:
                _mark_s1r_stage_failed_retaining_full_reservation(
                    ledger_p, eid_b, str(exc)
                )
                raise
            for o in b_outs:
                qc_map.update(o["qc_by_id"])
                dig_map.update(o["digests"])
            cursor_b += chosen_k

        _ = _assert_paired_boundary_source_digests_equal(pub_subs, dig_map)
        qc_summary: dict[str, Any] = {}
        for sp_nm in ("train_cal", "dev_val"):
            for aid in ("s1_tf_34k", "s1_gru_35k"):
                sub_l = [
                    s
                    for s in pub_subs
                    if s["split"] == sp_nm and s["arch_id"] == aid
                ]
                uniq_l = [
                    s
                    for s in sub_l
                    if not str(s["subject_id"]).endswith("_src_high_s0")
                    and not str(s["subject_id"]).endswith("_src_high_s1")
                ]
                q_c = sum(
                    1 for s in sub_l if qc_map[str(s["subject_id"])]["qualified"]
                )
                q_u = sum(
                    1 for s in uniq_l if qc_map[str(s["subject_id"])]["qualified"]
                )
                min_s_req = math.ceil(MIN_COHORT_QUAL_RATE * len(sub_l))
                min_u_req = math.ceil(MIN_COHORT_QUAL_RATE * len(uniq_l))
                rate = q_c / float(len(sub_l))
                u_rate = q_u / float(len(uniq_l))
                qc_summary[f"{sp_nm}::{aid}"] = {
                    "qualified_slots": q_c,
                    "total_slots": len(sub_l),
                    "min_required_slots": min_s_req,
                    "qualification_rate": round(rate, 6),
                    "qualified_unique_weights": q_u,
                    "total_unique_weights": len(uniq_l),
                    "min_required_unique_weights": min_u_req,
                    "unique_weight_qualification_rate": round(u_rate, 6),
                }
                if q_c < min_s_req or q_u < min_u_req:
                    raise S1RGuardError(
                        f"Cohort QC FAILED on {sp_nm}::{aid}: slots={q_c}/{len(sub_l)} "
                        f"(need >={min_s_req}), unique={q_u}/{len(uniq_l)} (need >={min_u_req})"
                    )

        offline_ms = round(float(sent_rec["cold_sec_per_unique_model"]) * 1000.0, 3)
        eid_ev, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "dev_val_20arm_evaluation",
            1,
            S1R_EVAL_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        )
        try:
            ev_out = evaluate_s1r_dev_l4.remote(
                selected_recipe,
                stage_a_sha,
                measured_offline_teacher_gpu_ms_per_ckpt=offline_ms,
            )
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_ev,
                [float(ev_out["worker_elapsed_sec"])],
                FULL_L4_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(
                ledger_p, eid_ev, str(exc)
            )
            raise

        bill_dev = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        dev_payload = {
            "schema_version": "muat_zoo1_s1r_dev_results_v1",
            "rung_id": "S1R",
            "runner_sha256_verified": runner_sha,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "stage_a_receipt_sha256_verified": stage_a_sha,
            "selected_recipe_id": sel_rec_id,
            "qc_summary": qc_summary,
            "dev_val_results": ev_out["dev_val_results"],
            "dev_paradigm_ablations": ev_out["dev_paradigm_ablations"],
            "billing_after_dev": bill_dev,
        }
        dev_res_p.write_text(
            json.dumps(dev_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "mode": mode,
                    "qc_summary": qc_summary,
                    "dev_gate_evaluations": ev_out["dev_val_results"]["gate_evaluations"],
                    "billing_after_dev": bill_dev,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "dummy-preflight":
        eid_pf, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "dummy_preflight_l4",
            1,
            S1R_PREFLIGHT_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        )
        try:
            pf_out = prepare_s1r_dummy_preflight_l4.remote(sel_rec_id, stage_a_sha)
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_pf,
                [float(pf_out["worker_elapsed_sec"])],
                FULL_L4_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(
                ledger_p, eid_pf, str(exc)
            )
            raise

        ns = f"s1r_dummy_race_{uuid.uuid4().hex[:10]}"
        d_comm = _sha256_bytes(ns.encode("ascii"))
        eid_rc, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "dummy_race_3cpu",
            3,
            S1R_DUMMY_CPU_TIMEOUT_SEC,
            CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        try:
            race_two = list(
                _s1r_dummy_race_worker.starmap([(0, ns, d_comm), (1, ns, d_comm)])
            )
            retry_one = _s1r_dummy_race_worker.remote(2, ns, d_comm)
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_rc,
                [
                    float(race_two[0]["worker_elapsed_sec"]),
                    float(race_two[1]["worker_elapsed_sec"]),
                    float(retry_one["worker_elapsed_sec"]),
                ],
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(
                ledger_p, eid_rc, str(exc)
            )
            raise

        fresh_cnt = sum(1 for r in race_two if r["fresh_evaluation_executed"])
        if fresh_cnt != 1 or retry_one["fresh_evaluation_executed"] or not retry_one[
            "recovered_from_durable_claim"
        ]:
            raise S1RGuardError(f"Dummy race failed: race={race_two}, retry={retry_one}")

        pf_rec = {
            "schema_version": "muat_zoo1_s1r_preflight_receipt_v1",
            "runner_sha256_verified": runner_sha,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "stage_a_receipt_sha256_verified": stage_a_sha,
            "selected_recipe_id": sel_rec_id,
            "scientific_module_digests": _compute_scientific_module_digests(REPO_ROOT),
            "preflight_checks": pf_out,
            "two_worker_race_fresh_opens": fresh_cnt,
            "cached_retry_fresh_opens": 0,
            "billing_after_preflight": compute_effective_s1r_and_global_spend_summary(
                REPO_ROOT, ledger_p
            ),
        }
        preflight_p.write_text(
            json.dumps(pf_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(pf_rec, indent=2, sort_keys=True))
        return

    if mode == "generate-sealed-only":
        if not confirm_astra_s1r_sealed_gen_approved:
            raise S1RGuardError(
                "generate-sealed-only requires --confirm-astra-s1r-sealed-gen-approved!"
            )

        seal_subs = [s for s in manifest["subjects"] if s["split"] == "sealed_test"]
        eid_si, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "inspect_sealed_cache",
            1,
            S1R_INSPECT_CPU_TIMEOUT_SEC,
            CPU_HELPER_CONTAINER_USD_PER_HR,
        )
        try:
            sinsp = inspect_s1r_sealed_cached_slots.remote(
                seal_subs, selected_recipe, stage_a_sha
            )
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_si,
                [float(sinsp["worker_elapsed_sec"])],
                CPU_HELPER_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(
                ledger_p, eid_si, str(exc)
            )
            raise

        seal_blks = sorted(
            b["cluster_block_id"]
            for b in manifest["independent_blocks"]
            if b["split"] == "sealed_test"
        )
        rem_sblks = [
            b for b in seal_blks if len(sinsp["valid_by_block"].get(b, [])) < 15
        ]
        s_qc: dict[str, dict[str, Any]] = dict(sinsp["qc_by_id"])
        s_dig: dict[str, str] = dict(sinsp["digests"])
        fresh_trained = 0

        # Reserve headroom for the final 1-worker one-shot evaluation and dynamically size sub-batches!
        oneshot_reserve = _worker_batch_upper_bound_usd(
            1, S1R_EVAL_L4_TIMEOUT_SEC, FULL_L4_CONTAINER_USD_PER_HR
        )
        cursor_s = 0
        while cursor_s < len(rem_sblks):
            rem_scnt = len(rem_sblks) - cursor_s
            max_sk = min(MAX_CONCURRENT_S1R_SHARD_WORKERS, rem_scnt)
            chosen_sk = 0
            for cand_sk in range(max_sk, 0, -1):
                pre_chk = compute_effective_s1r_and_global_spend_summary(
                    REPO_ROOT,
                    ledger_p,
                    next_stage_upper_bound_usd=_worker_batch_upper_bound_usd(
                        cand_sk,
                        S1R_SHARD_L4_TIMEOUT_SEC,
                        FULL_L4_CONTAINER_USD_PER_HR,
                    )
                    + oneshot_reserve,
                )
                if (
                    pre_chk["s1r_worst_case_committed_usd"] <= HARD_S1R_SUBCAP_USD
                    and pre_chk["combined_worst_case_committed_usd"]
                    <= HARD_COMBINED_C1E_PLUS_S_CAP_USD
                ):
                    chosen_sk = cand_sk
                    break
            if chosen_sk <= 0:
                raise S1RGuardError(
                    "S1-R $2.50 or global $18.00 cap exceeded after reserving oneshot!"
                )
            batch_blks = rem_sblks[cursor_s : cursor_s + chosen_sk]
            b_args = [
                (
                    b_id,
                    [s for s in seal_subs if s["cluster_block_id"] == b_id],
                    selected_recipe,
                    stage_a_sha,
                )
                for b_id in batch_blks
            ]
            eid_sb, _ = _reserve_s1r_stage_before_launch(
                REPO_ROOT,
                ledger_p,
                f"sealed_gen_batch_{cursor_s}",
                len(b_args),
                S1R_SHARD_L4_TIMEOUT_SEC,
                FULL_L4_CONTAINER_USD_PER_HR,
            )
            try:
                sb_outs = list(train_s1r_sealed_block_l4.starmap(b_args))
                _finalize_s1r_stage_after_return(
                    ledger_p,
                    eid_sb,
                    [float(o["worker_elapsed_sec"]) for o in sb_outs],
                    FULL_L4_CONTAINER_USD_PER_HR,
                )
            except Exception as exc:
                _mark_s1r_stage_failed_retaining_full_reservation(
                    ledger_p, eid_sb, str(exc)
                )
                raise
            for o in sb_outs:
                fresh_trained += int(o["fresh_unique_models_trained"])
                s_qc.update(o["qc_by_id"])
                s_dig.update(o["digests"])
            cursor_s += chosen_sk

        eq_pairs = _assert_paired_boundary_source_digests_equal(seal_subs, s_dig)
        agg_sha = _sha256_bytes(
            json.dumps(s_dig, sort_keys=True, separators=(",", ":")).encode("ascii")
        )
        seal_qc_strata = {}
        for aid in ("s1_tf_34k", "s1_gru_35k"):
            for r_nm in ("block_axes_cal", "block_oneshot_05_05", "block_source"):
                sub_l = [
                    s for s in seal_subs if s["arch_id"] == aid and s["role"] == r_nm
                ]
                q_c = sum(1 for s in sub_l if s_qc[str(s["subject_id"])]["qualified"])
                seal_qc_strata[f"{aid}::{r_nm}"] = {
                    "qualified_slots": q_c,
                    "total_slots": len(sub_l),
                }

        gen_rec = {
            "schema_version": "muat_zoo1_s1r_sealed_generation_receipt_v1",
            "rung_id": "S1R",
            "runner_sha256_verified": runner_sha,
            "manifest_sha256_verified": manifest["manifest_sha256"],
            "stage_a_receipt_sha256_verified": stage_a_sha,
            "selected_recipe_id": sel_rec_id,
            "sealed_total_slots": len(seal_subs),
            "fresh_unique_models_trained_this_run": fresh_trained,
            "same_sign_byte_identical_source_pairs_verified": eq_pairs,
            "sealed_180slot_checkpoints_agg_sha256": agg_sha,
            "qc_by_arch_and_role_intent_to_test_retained": seal_qc_strata,
            "escrow_looks_executed": 0,
            "billing_after_sealed_generation": compute_effective_s1r_and_global_spend_summary(
                REPO_ROOT, ledger_p
            ),
        }
        sealed_gen_p.write_text(
            json.dumps(gen_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(gen_rec, indent=2, sort_keys=True))
        return

    if mode == "execute-oneshot":
        if not confirm_astra_s1r_oneshot_approved:
            raise S1RGuardError(
                "execute-oneshot requires --confirm-astra-s1r-oneshot-approved!"
            )
        sent_rec = _validate_s1r_sentinel_receipt_for_resume(
            manifest, stage_a_sha, sel_rec_id, sentinel_p
        )
        offline_ms = round(float(sent_rec["cold_sec_per_unique_model"]) * 1000.0, 3)
        mod_digests = _compute_scientific_module_digests(REPO_ROOT)

        eid_1s, _ = _reserve_s1r_stage_before_launch(
            REPO_ROOT,
            ledger_p,
            "oneshot_confirmatory_audit_l4",
            1,
            S1R_EVAL_L4_TIMEOUT_SEC,
            FULL_L4_CONTAINER_USD_PER_HR,
        )
        try:
            res_1s = execute_private_oneshot_s1r_audit_l4.remote(
                freeze_commit_sha=freeze_commit_sha,
                expected_commitment_sha256=expected_commitment_sha256,
                expected_runner_sha256=runner_sha,
                expected_manifest_sha256=PINNED_S1R_MANIFEST_SHA256,
                expected_reserve_sha256=PINNED_S1R_RESERVE_SHA256,
                expected_stage_a_receipt_sha256=stage_a_sha,
                expected_selected_recipe_id=sel_rec_id,
                expected_ciphertext_file_sha256=expected_ciphertext_file_sha256,
                expected_sealed_checkpoints_agg_sha256=expected_sealed_checkpoints_agg_sha256,
                expected_module_digests=mod_digests,
                measured_offline_teacher_gpu_ms_per_ckpt=offline_ms,
            )
            _finalize_s1r_stage_after_return(
                ledger_p,
                eid_1s,
                [float(res_1s["worker_elapsed_sec"])],
                FULL_L4_CONTAINER_USD_PER_HR,
            )
        except Exception as exc:
            _mark_s1r_stage_failed_retaining_full_reservation(
                ledger_p, eid_1s, str(exc)
            )
            raise

        post_bill = compute_effective_s1r_and_global_spend_summary(REPO_ROOT, ledger_p)
        final_receipt = {
            **res_1s["result"],
            "guard_delivery_provenance": {
                "fresh_evaluation_executed": res_1s["fresh_evaluation_executed"],
                "recovered_from_durable_claim": res_1s["recovered_from_durable_claim"],
                "first_evaluation_modal_app_id": str(getattr(app, "app_id", "")),
                "worker_elapsed_sec": res_1s["worker_elapsed_sec"],
                "billing_post_oneshot": post_bill,
            },
        }
        oneshot_p.write_text(
            json.dumps(final_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "mode": mode,
                    "oneshot_receipt_sha256": _sha256_bytes(oneshot_p.read_bytes()),
                    "fresh_evaluation_executed": res_1s["fresh_evaluation_executed"],
                    "recovered_from_durable_claim": res_1s["recovered_from_durable_claim"],
                    "gate_evaluations": final_receipt["confirmatory_results"][
                        "gate_evaluations"
                    ],
                    "billing_post_oneshot": post_bill,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise S1RGuardError(f"Unknown mode: {mode!r}")
