"""Zoo-1 Phase 1: Guarded L4 Dispatcher for `dev_val` (116) & `sealed_test` (162).

Executes Astra's `REMAINING 278 SLOTS APPROVED FOR STAGED GENERATION` decision at
`c79854a0d0dc543db680ea7bad46b4e701e3e31e` under pinned private evaluator escrow
commitment `4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc`:

1. Single-attempt workers (`run_single_attempt_shard_worker`): workers NEVER run
   internal retry loops before architecture-level primary QC is checked.
2. Live provider app-scoped billing + outstanding usage + worst-case in-flight
   reservation guard (`<= $3.00` hard generation sub-cap) checked BEFORE every
   primary or backup stage dispatch.
3. Strict stage ordering & physical volume air-gap:
   - Stage A1: `116` `dev_val` primaries -> check `>= 85.0%` per-arch primary QC
     (both `dev_val` and cumulative `train_cal + dev_val`) BEFORE releasing any
     `dev_val` backups (Stage A2) or persisting to `muat-zoo1-dev`.
   - Gate A->B: require `116/116` `dev_val` qualified AND full worst-case sealed
     (primaries + max 15% retries) budget reservation `<= $3.00` BEFORE releasing
     Stage B1 (`162` `sealed_test` primaries on `muat-zoo1-sealed-audit` ONLY).
   - Stage B1 -> check `>= 85.0%` per-arch primary QC (both `sealed_test` and
     all `502` slots) BEFORE releasing any `sealed_test` backups (Stage B2).
   - Air-gap return firewall: sealed coordinator mounts ONLY
     `muat-zoo1-sealed-audit` and returns ONLY aggregate per-arch QC counts,
     failed-slot IDs for backup dispatch, `sealed_checkpoints_aggregate_sha256`,
     and worker timings (zero probe responses, zero per-subject accuracies, zero
     `P_audit_sealed` reads).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

APPROVED_MANIFEST_COMMIT_SHA = "c79854a0d0dc543db680ea7bad46b4e701e3e31e"
APPROVED_MANIFEST_SHA256 = (
    "25ee314f3bf2a05eb9b4ca59baa9008211fb9047e2f406a98a434d4acb7a0681"
)
APPROVED_ESCROW_RESERVE_SHA256 = (
    "3aedcd90ce2b4040c6dca0a16b13913367d321cea0a160cd8c8a31f65e672b34"
)
ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256 = (
    "4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc"
)

HARD_GENERATION_SUBCAP_USD = 3.00
CONSERVATIVE_WORKER_USD_PER_HR = 1.25
CPU_COORD_USD_PER_HR = 0.25

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "matplotlib>=3.9.0",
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

app = modal.App("muat-zoo1-phase1-dev-and-sealed-gen", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=True)
sealed_vol = modal.Volume.from_name("muat-zoo1-sealed-audit", create_if_missing=True)


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=900,
    max_containers=8,
)
def run_single_attempt_shard_worker(shard_payload: dict[str, Any]) -> dict[str, Any]:
    """Execute EXACTLY ONE attempt (`attempt_index`) per slot (0 internal retries)."""
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    import torch

    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_arch,
        generate_dev_and_reserved_row_pools,
        train_and_qualify_subject,
    )

    device = "cuda"
    assert torch.cuda.is_available(), "Expected L4 CUDA GPU"
    _ = torch.zeros((16, 16), device=device) @ torch.zeros((16, 16), device=device)
    torch.cuda.synchronize()

    pools = generate_dev_and_reserved_row_pools(master_seed=20261210)
    assert (
        pools["escrow_candidate_reserve_sha256"] == APPROVED_ESCROW_RESERVE_SHA256
    )
    u_post_escrow = pools["u_train_post_escrow_by_prefix"]
    b_qc = pools["B_qc"]

    attempt_k = int(shard_payload["attempt_index"])
    emit_probes = bool(shard_payload["emit_dev_probes"])
    x_penc = torch.from_numpy(pools["P_enc"]).long().to(device)
    x_palign = torch.from_numpy(pools["P_align"]).long().to(device)

    tmp_dir = Path("/tmp/single_attempt_shard")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shard_id = int(shard_payload["shard_id"])
    subjects: list[dict[str, Any]] = shard_payload["subjects"]
    items_out: list[dict[str, Any]] = []

    for subj in subjects:
        sid = subj["subject_id"]
        sp_name = subj["split"]
        assert sp_name in ("dev_val", "sealed_test")
        ckpt_file = tmp_dir / f"{sid}_k{attempt_k}.pt"
        base_seed = int(subj["lineage_seed"])
        s_override = None if attempt_k == 0 else (base_seed + 100000 * attempt_k)

        res = train_and_qualify_subject(
            subj=subj,
            u_train_by_prefix=u_post_escrow,
            b_qc_seqs=b_qc,
            save_path=ckpt_file,
            device=device,
            batch_size=128,
            seed_override=s_override,
            attempt_index=attempt_k,
        )
        raw_bytes = ckpt_file.read_bytes() if res["qualified"] else b""

        item_payload: dict[str, Any] = {
            "rel_path": f"checkpoints/{subj['manifest']}/{sp_name}/{sid}.pt",
            "ckpt_bytes": raw_bytes,
            "meta": res,
        }
        if emit_probes and res["qualified"]:
            m_eval = build_arch(subj["arch_id"], init_seed=0).to(device)
            m_eval.load_state_dict(
                torch.load(ckpt_file, map_location=device, weights_only=True),
                strict=True,
            )
            m_eval.eval()
            with torch.no_grad():
                item_payload["penc_logits"] = (
                    m_eval(x_penc).detach().cpu().numpy()
                )
                item_payload["palign_logits"] = (
                    m_eval(x_palign).detach().cpu().numpy()
                )

        ckpt_file.unlink(missing_ok=True)
        items_out.append(item_payload)

    worker_sec = round(time.perf_counter() - t0, 3)
    return {
        "shard_id": shard_id,
        "attempt_index": attempt_k,
        "num_subjects": len(subjects),
        "worker_elapsed_sec": worker_sec,
        "items": items_out,
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=900,
)
def run_lint_and_manifest_guard() -> dict[str, Any]:
    """Verify Ruff lint and exact pinned manifest/escrow hashes before GPU work."""
    import sys

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        generate_dev_and_reserved_row_pools,
    )

    zoo1_targets = [
        "model_zoo/dataset_generation/zoo1_phase1.py",
        "milestones/scripts/modal_zoo1_sentinel_and_manifest.py",
        "milestones/scripts/modal_zoo1_train_cal_gen.py",
        "milestones/scripts/modal_zoo1_dev_and_sealed_gen.py",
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
                "error": proc.stdout + "\n" + proc.stderr,
            }

    manifest = build_and_verify_zoo1_manifest()
    m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    m_sha = hashlib.sha256(m_bytes).hexdigest()
    if m_sha != APPROVED_MANIFEST_SHA256:
        return {
            "ok": False,
            "stage": "manifest_hash_mismatch",
            "error": f"{m_sha} != {APPROVED_MANIFEST_SHA256}",
        }
    pools = generate_dev_and_reserved_row_pools(master_seed=20261210)
    if pools["escrow_candidate_reserve_sha256"] != APPROVED_ESCROW_RESERVE_SHA256:
        return {
            "ok": False,
            "stage": "escrow_hash_mismatch",
            "error": "Escrow reserve hash mismatch",
        }
    return {"ok": True, "manifest": manifest}


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=900,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def run_dev_stage_attempt(
    subjects: list[dict[str, Any]],
    attempt_index: int,
    num_shards: int,
) -> dict[str, Any]:
    """Run one single-attempt `dev_val` batch and stage ckpts to `muat-zoo1-dev`."""
    t0 = time.perf_counter()
    import numpy as np

    eff_shards = min(num_shards, max(1, len(subjects)))
    shards = [
        {
            "shard_id": sh_i,
            "attempt_index": attempt_index,
            "emit_dev_probes": True,
            "subjects": subjects[sh_i::eff_shards],
        }
        for sh_i in range(eff_shards)
    ]
    shard_outputs = list(run_single_attempt_shard_worker.map(shards))

    dev_root = Path("/vol/zoo1_dev")
    staging_probe_dir = dev_root / "_staging_dev_probes"
    staging_probe_dir.mkdir(parents=True, exist_ok=True)

    gpu_sec = 0.0
    passed_metas: list[dict[str, Any]] = []
    failed_subjects: list[dict[str, Any]] = []
    attempt_entries: list[dict[str, Any]] = []
    subj_by_id = {s["subject_id"]: s for s in subjects}

    for sh_out in shard_outputs:
        gpu_sec += float(sh_out["worker_elapsed_sec"])
        for item in sh_out["items"]:
            meta = item["meta"]
            sid = meta["subject_id"]
            attempt_entries.append(
                {
                    "subject_id": sid,
                    "arch_id": meta["arch_id"],
                    "attempt_index": attempt_index,
                    "trained_seed": meta["trained_seed"],
                    "qualified": bool(meta["qualified"]),
                    "train_wall_sec": meta["train_wall_sec"],
                }
            )
            if meta["qualified"]:
                dst = dev_root / item["rel_path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(item["ckpt_bytes"])
                assert (
                    hashlib.sha256(dst.read_bytes()).hexdigest()
                    == meta["checkpoint_sha256"]
                )
                np.savez(
                    staging_probe_dir / f"{sid}.npz",
                    penc_logits=item["penc_logits"],
                    palign_logits=item["palign_logits"],
                )
                passed_metas.append(meta)
            else:
                failed_subjects.append(subj_by_id[sid])

    dev_vol.commit()
    coord_sec = round(time.perf_counter() - t0, 3)
    return {
        "attempt_index": attempt_index,
        "passed_metas": passed_metas,
        "failed_subjects": failed_subjects,
        "attempt_entries": attempt_entries,
        "sum_l4_worker_elapsed_sec": round(gpu_sec, 3),
        "coord_elapsed_sec": coord_sec,
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def finalize_dev_val_probe_cache(
    all_dev_metas: list[dict[str, Any]],
    all_dev_attempts: list[dict[str, Any]],
    qual_by_arch: dict[str, Any],
) -> dict[str, Any]:
    """Assemble `dev_val_probe_cache_v1.npz` and `dev_val_ledger_v1.json` on dev vol."""
    import shutil

    import numpy as np

    dev_root = Path("/vol/zoo1_dev")
    staging_probe_dir = dev_root / "_staging_dev_probes"
    assert len(all_dev_metas) == 116

    sorted_metas = sorted(all_dev_metas, key=lambda r: r["subject_id"])
    ordered_ids = [r["subject_id"] for r in sorted_metas]
    ordered_opaque = [r["opaque_id"] for r in sorted_metas]
    penc_list: list[np.ndarray] = []
    palign_list: list[np.ndarray] = []

    for sid in ordered_ids:
        p_npz = np.load(staging_probe_dir / f"{sid}.npz")
        penc_list.append(p_npz["penc_logits"])
        palign_list.append(p_npz["palign_logits"])

    np.savez_compressed(
        dev_root / "dev_val_probe_cache_v1.npz",
        subject_ids=np.array(ordered_ids),
        opaque_ids=np.array(ordered_opaque),
        penc_logits=np.stack(penc_list, axis=0),
        palign_logits=np.stack(palign_list, axis=0),
    )
    shutil.rmtree(staging_probe_dir, ignore_errors=True)

    (dev_root / "dev_val_ledger_v1.json").write_text(
        json.dumps(
            {
                "astra_escrow_commitment_sha256": (
                    ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256
                ),
                "qualification_by_arch": qual_by_arch,
                "records": sorted_metas,
                "attempts_log": all_dev_attempts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    dev_vol.commit()
    return {"ok": True}


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=900,
    volumes={"/vol/zoo1_sealed": sealed_vol},
)
def run_sealed_stage_attempt_isolated(
    subjects: list[dict[str, Any]],
    attempt_index: int,
    num_shards: int,
) -> dict[str, Any]:
    """Run one single-attempt `sealed_test` batch on `muat-zoo1-sealed-audit` only.

    AIR-GAP FIREWALL: Returns ONLY aggregate pass counts by architecture,
    failed subject dicts (manifest metadata only) for conditional retry,
    checkpoint SHA-256 map, and worker timings.
    """
    t0 = time.perf_counter()
    eff_shards = min(num_shards, max(1, len(subjects)))
    shards = [
        {
            "shard_id": sh_i,
            "attempt_index": attempt_index,
            "emit_dev_probes": False,
            "subjects": subjects[sh_i::eff_shards],
        }
        for sh_i in range(eff_shards)
    ]
    shard_outputs = list(run_single_attempt_shard_worker.map(shards))

    sealed_root = Path("/vol/zoo1_sealed")
    stage_log_dir = sealed_root / "_sealed_stage_logs"
    stage_log_dir.mkdir(parents=True, exist_ok=True)

    gpu_sec = 0.0
    passed_by_arch = {"tiny_mlp": 0, "tiny_gru": 0, "tiny_transformer": 0}
    failed_subjects: list[dict[str, Any]] = []
    sha_by_id: dict[str, str] = {}
    internal_metas: list[dict[str, Any]] = []
    subj_by_id = {s["subject_id"]: s for s in subjects}

    for sh_out in shard_outputs:
        gpu_sec += float(sh_out["worker_elapsed_sec"])
        for item in sh_out["items"]:
            meta = item["meta"]
            sid = meta["subject_id"]
            internal_metas.append(meta)
            if meta["qualified"]:
                dst = sealed_root / item["rel_path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(item["ckpt_bytes"])
                v_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
                assert v_sha == meta["checkpoint_sha256"]
                sha_by_id[sid] = v_sha
                passed_by_arch[meta["arch_id"]] += 1
            else:
                failed_subjects.append(subj_by_id[sid])

    (stage_log_dir / f"attempt_{attempt_index}.json").write_text(
        json.dumps(internal_metas, indent=2) + "\n",
        encoding="utf-8",
    )
    sealed_vol.commit()
    coord_sec = round(time.perf_counter() - t0, 3)
    return {
        "attempt_index": attempt_index,
        "passed_by_arch": passed_by_arch,
        "failed_subjects": failed_subjects,
        "sha_by_id": sha_by_id,
        "sum_l4_worker_elapsed_sec": round(gpu_sec, 3),
        "coord_elapsed_sec": coord_sec,
    }


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=300,
    volumes={"/vol/zoo1_sealed": sealed_vol},
)
def finalize_sealed_ledger_isolated(
    qual_by_arch: dict[str, Any],
    aggregate_sha256: str,
) -> dict[str, Any]:
    """Consolidate sealed stage logs strictly inside `muat-zoo1-sealed-audit`."""
    sealed_root = Path("/vol/zoo1_sealed")
    stage_log_dir = sealed_root / "_sealed_stage_logs"
    stage_logs: dict[str, Any] = {}
    if stage_log_dir.exists():
        for p_f in sorted(stage_log_dir.glob("attempt_*.json")):
            stage_logs[p_f.stem] = json.loads(p_f.read_text(encoding="utf-8"))

    (sealed_root / "sealed_test_ledger_v1.json").write_text(
        json.dumps(
            {
                "astra_escrow_commitment_sha256": (
                    ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256
                ),
                "qualification_by_arch": qual_by_arch,
                "sealed_checkpoints_aggregate_sha256": aggregate_sha256,
                "stage_logs": stage_logs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    sealed_vol.commit()
    return {"ok": True}


def query_provider_zoo1_spend_usd() -> float:
    """Read Modal provider app-scoped billing across all `*zoo1*` apps."""
    proc = subprocess.run(
        [
            "modal",
            "billing",
            "report",
            "--for",
            "today",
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
        if "zoo1" in desc:
            total += float(row.get("cost", "0.0"))
    return round(total, 6)


def estimate_stage_reservation_usd(
    n_subjects: int, n_shards: int, include_15pct_retry_buffer: bool
) -> float:
    """Conservative upper-bound USD reservation for in-flight workers + retries."""
    eff_n = int(n_subjects * 1.15 + 1) if include_15pct_retry_buffer else n_subjects
    eff_shards = min(n_shards, max(1, n_subjects))
    # 9.0s/subject + 35s/shard startup/teardown at conservative $1.25/hr + $0.03 coord
    max_gpu_sec = eff_n * 9.0 + eff_shards * 35.0
    return round(
        (max_gpu_sec / 3600.0) * CONSERVATIVE_WORKER_USD_PER_HR + 0.03, 4
    )


@app.local_entrypoint()
def main() -> None:
    baseline_provider_usd = query_provider_zoo1_spend_usd()
    outstanding_this_run_usd = 0.0
    budget_audit_log: list[dict[str, Any]] = []

    def check_and_reserve_budget(
        stage_name: str,
        n_subjects: int,
        n_shards: int,
        include_retry_buffer: bool,
    ) -> float:
        live_provider_usd = query_provider_zoo1_spend_usd()
        effective_spent = max(
            live_provider_usd,
            round(baseline_provider_usd + outstanding_this_run_usd, 6),
        )
        reserve_usd = estimate_stage_reservation_usd(
            n_subjects, n_shards, include_retry_buffer
        )
        projected_ceiling = round(effective_spent + reserve_usd, 6)
        entry = {
            "stage": stage_name,
            "n_subjects": n_subjects,
            "live_provider_zoo1_usd": live_provider_usd,
            "effective_committed_usd": effective_spent,
            "in_flight_reservation_usd": reserve_usd,
            "projected_ceiling_usd": projected_ceiling,
            "hard_subcap_usd": HARD_GENERATION_SUBCAP_USD,
            "approved": projected_ceiling <= HARD_GENERATION_SUBCAP_USD,
        }
        budget_audit_log.append(entry)
        print(f"[BUDGET GUARD] {json.dumps(entry)}")
        if not entry["approved"]:
            print(
                f"ABORTING BEFORE {stage_name}: ceiling {projected_ceiling} "
                f"> ${HARD_GENERATION_SUBCAP_USD:.2f} sub-cap!"
            )
            raise SystemExit(2)
        return effective_spent

    def meter_stage_cost(gpu_sec: float, coord_sec: float) -> float:
        return round(
            (gpu_sec / 3600.0) * CONSERVATIVE_WORKER_USD_PER_HR
            + (coord_sec / 3600.0) * CPU_COORD_USD_PER_HR,
            6,
        )

    # 0. Pre-flight Ruff lint & manifest/escrow hash check
    guard = run_lint_and_manifest_guard.remote()
    if not guard.get("ok"):
        print(f"PRE-FLIGHT GUARD FAILED: {guard}")
        raise SystemExit(1)
    manifest = guard["manifest"]

    out_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    cal_report = json.loads(
        (out_dir / "zoo1_train_cal_report.json").read_text(encoding="utf-8")
    )
    cal_qual = cal_report["train_cal_generation"]["qualification_by_arch"]

    all_m13_m2 = manifest["subjects_M13"] + manifest["subjects_M2"]
    dev_subjects = [s for s in all_m13_m2 if s["split"] == "dev_val"]
    sealed_subjects = [s for s in all_m13_m2 if s["split"] == "sealed_test"]
    assert len(dev_subjects) == 116 and len(sealed_subjects) == 162

    # ------------------------------------------------------------------
    # STAGE A1: `dev_val` Primary Seeds ONLY (`116` slots, `attempt_index=0`)
    # ------------------------------------------------------------------
    check_and_reserve_budget(
        "dev_val_primary_116", 116, 8, include_retry_buffer=True
    )
    dev_a0 = run_dev_stage_attempt.remote(dev_subjects, 0, 8)
    outstanding_this_run_usd += meter_stage_cost(
        dev_a0["sum_l4_worker_elapsed_sec"], dev_a0["coord_elapsed_sec"]
    )

    dev_passed_metas: list[dict[str, Any]] = []
    for m in dev_a0["passed_metas"]:
        dev_passed_metas.append({**m, "first_attempt_qualified": True})
    dev_attempts_all: list[dict[str, Any]] = list(dev_a0["attempt_entries"])
    dev_failed = list(dev_a0["failed_subjects"])
    dev_gpu_sec = float(dev_a0["sum_l4_worker_elapsed_sec"])
    dev_coord_sec = float(dev_a0["coord_elapsed_sec"])

    # GATE A1: Check >=85.0% per-architecture primary qualification BEFORE any
    #          backup seeds OR releasing `sealed_test`!
    dev_slots_by_arch = {
        a: sum(1 for s in dev_subjects if s["arch_id"] == a)
        for a in ("tiny_mlp", "tiny_gru", "tiny_transformer")
    }
    dev_first_by_arch = {
        a: sum(1 for m in dev_passed_metas if m["arch_id"] == a)
        for a in ("tiny_mlp", "tiny_gru", "tiny_transformer")
    }
    for a_id in ("tiny_mlp", "tiny_gru", "tiny_transformer"):
        dev_rate = dev_first_by_arch[a_id] / dev_slots_by_arch[a_id]
        cum_first = cal_qual[a_id]["first_attempt_qualified"] + dev_first_by_arch[a_id]
        cum_slots = cal_qual[a_id]["slots"] + dev_slots_by_arch[a_id]
        cum_rate = cum_first / cum_slots
        if dev_rate < 0.85 or cum_rate < 0.85:
            print(
                f"[FEASIBILITY-LIMITED] {a_id} failed >=85% primary gate on "
                f"dev_val ({dev_rate:.4f}) or cumulative ({cum_rate:.4f})! "
                "Stopping before backups and before sealed_test."
            )
            raise SystemExit(2)

    # STAGE A2: Conditional `dev_val` backups (ONLY after >=85% gate passed!)
    for k_try in (1, 2):
        if not dev_failed:
            break
        check_and_reserve_budget(
            f"dev_val_backup_k{k_try}",
            len(dev_failed),
            min(4, len(dev_failed)),
            include_retry_buffer=False,
        )
        dev_bk = run_dev_stage_attempt.remote(
            dev_failed, k_try, min(4, len(dev_failed))
        )
        outstanding_this_run_usd += meter_stage_cost(
            dev_bk["sum_l4_worker_elapsed_sec"], dev_bk["coord_elapsed_sec"]
        )
        dev_gpu_sec += float(dev_bk["sum_l4_worker_elapsed_sec"])
        dev_coord_sec += float(dev_bk["coord_elapsed_sec"])
        dev_attempts_all.extend(dev_bk["attempt_entries"])
        for m in dev_bk["passed_metas"]:
            dev_passed_metas.append({**m, "first_attempt_qualified": False})
        dev_failed = list(dev_bk["failed_subjects"])

    if dev_failed or len(dev_passed_metas) != 116:
        print(
            f"[FEASIBILITY-LIMITED] {len(dev_failed)} dev_val slots unresolved "
            "after k=2 backups! Stopping before sealed_test."
        )
        raise SystemExit(2)

    dev_qual_by_arch = {
        a: {
            "slots": dev_slots_by_arch[a],
            "first_attempt_qualified": dev_first_by_arch[a],
            "first_attempt_rate": round(
                dev_first_by_arch[a] / dev_slots_by_arch[a], 5
            ),
            "final_qualified": sum(
                1 for m in dev_passed_metas if m["arch_id"] == a
            ),
            "backup_retries_used": sum(
                int(m["attempt_index"])
                for m in dev_passed_metas
                if m["arch_id"] == a
            ),
        }
        for a in ("tiny_mlp", "tiny_gru", "tiny_transformer")
    }
    finalize_dev_val_probe_cache.remote(
        dev_passed_metas, dev_attempts_all, dev_qual_by_arch
    )

    # ------------------------------------------------------------------
    # STAGE B1: Air-Gapped `sealed_test` Primary Seeds ONLY (`162` slots)
    #           Released ONLY after `116/116` `dev_val` passed & full sealed
    #           budget reservation (incl. retry buffer) clears `<= $3.00`!
    # ------------------------------------------------------------------
    check_and_reserve_budget(
        "sealed_test_primary_162_plus_retry_reserve",
        162,
        8,
        include_retry_buffer=True,
    )
    sl_b0 = run_sealed_stage_attempt_isolated.remote(sealed_subjects, 0, 8)
    outstanding_this_run_usd += meter_stage_cost(
        sl_b0["sum_l4_worker_elapsed_sec"], sl_b0["coord_elapsed_sec"]
    )

    sl_slots_by_arch = {
        a: sum(1 for s in sealed_subjects if s["arch_id"] == a)
        for a in ("tiny_mlp", "tiny_gru", "tiny_transformer")
    }
    sl_first_by_arch = dict(sl_b0["passed_by_arch"])
    sl_final_by_arch = dict(sl_b0["passed_by_arch"])
    sl_retries_by_arch = {"tiny_mlp": 0, "tiny_gru": 0, "tiny_transformer": 0}
    sl_sha_by_id = dict(sl_b0["sha_by_id"])
    sl_failed = list(sl_b0["failed_subjects"])
    sl_gpu_sec = float(sl_b0["sum_l4_worker_elapsed_sec"])
    sl_coord_sec = float(sl_b0["coord_elapsed_sec"])

    # GATE B1: Check >=85.0% per-architecture primary qualification on `sealed_test`
    #          AND across all 502 slots BEFORE releasing ANY sealed backup seeds!
    for a_id in ("tiny_mlp", "tiny_gru", "tiny_transformer"):
        sl_rate = sl_first_by_arch[a_id] / sl_slots_by_arch[a_id]
        tot_first = (
            cal_qual[a_id]["first_attempt_qualified"]
            + dev_first_by_arch[a_id]
            + sl_first_by_arch[a_id]
        )
        tot_slots = (
            cal_qual[a_id]["slots"]
            + dev_slots_by_arch[a_id]
            + sl_slots_by_arch[a_id]
        )
        tot_rate = tot_first / tot_slots
        if sl_rate < 0.85 or tot_rate < 0.85:
            print(
                f"[FEASIBILITY-LIMITED] {a_id} failed >=85% primary gate on "
                f"sealed_test ({sl_rate:.4f}) or 502-total ({tot_rate:.4f})! "
                "Stopping before sealed backups."
            )
            raise SystemExit(2)

    # STAGE B2: Conditional `sealed_test` backups (ONLY after >=85% gate passed!)
    for k_try in (1, 2):
        if not sl_failed:
            break
        for f_s in sl_failed:
            sl_retries_by_arch[f_s["arch_id"]] += 1
        check_and_reserve_budget(
            f"sealed_test_backup_k{k_try}",
            len(sl_failed),
            min(4, len(sl_failed)),
            include_retry_buffer=False,
        )
        sl_bk = run_sealed_stage_attempt_isolated.remote(
            sl_failed, k_try, min(4, len(sl_failed))
        )
        outstanding_this_run_usd += meter_stage_cost(
            sl_bk["sum_l4_worker_elapsed_sec"], sl_bk["coord_elapsed_sec"]
        )
        sl_gpu_sec += float(sl_bk["sum_l4_worker_elapsed_sec"])
        sl_coord_sec += float(sl_bk["coord_elapsed_sec"])
        for a_k, cnt_p in sl_bk["passed_by_arch"].items():
            sl_final_by_arch[a_k] += int(cnt_p)
        sl_sha_by_id.update(sl_bk["sha_by_id"])
        sl_failed = list(sl_bk["failed_subjects"])

    if sl_failed or len(sl_sha_by_id) != 162:
        print(
            f"[FEASIBILITY-LIMITED] {len(sl_failed)} sealed_test slots "
            "unresolved after k=2 backups!"
        )
        raise SystemExit(2)

    sl_qual_by_arch = {
        a: {
            "slots": sl_slots_by_arch[a],
            "first_attempt_qualified": sl_first_by_arch[a],
            "first_attempt_rate": round(
                sl_first_by_arch[a] / sl_slots_by_arch[a], 5
            ),
            "final_qualified": sl_final_by_arch[a],
            "backup_retries_used": sl_retries_by_arch[a],
        }
        for a in ("tiny_mlp", "tiny_gru", "tiny_transformer")
    }
    sealed_agg_sha256 = hashlib.sha256(
        (json.dumps(sl_sha_by_id, sort_keys=True) + "\n").encode("utf-8")
    ).hexdigest()
    finalize_sealed_ledger_isolated.remote(sl_qual_by_arch, sealed_agg_sha256)

    final_provider_usd = query_provider_zoo1_spend_usd()
    effective_final_usd = round(
        max(final_provider_usd, baseline_provider_usd + outstanding_this_run_usd),
        4,
    )

    combined_by_arch: dict[str, Any] = {}
    for a_id in ("tiny_mlp", "tiny_gru", "tiny_transformer"):
        c_a = cal_qual[a_id]
        d_a = dev_qual_by_arch[a_id]
        s_a = sl_qual_by_arch[a_id]
        tot_s = c_a["slots"] + d_a["slots"] + s_a["slots"]
        tot_f = (
            c_a["first_attempt_qualified"]
            + d_a["first_attempt_qualified"]
            + s_a["first_attempt_qualified"]
        )
        combined_by_arch[a_id] = {
            "total_slots": tot_s,
            "first_attempt_qualified": tot_f,
            "first_attempt_rate": round(tot_f / tot_s, 5),
            "final_qualified": (
                c_a["final_qualified"]
                + d_a["final_qualified"]
                + s_a["final_qualified"]
            ),
            "total_backup_retries": (
                c_a["backup_retries_used"]
                + d_a["backup_retries_used"]
                + s_a["backup_retries_used"]
            ),
        }

    full_report = {
        "ok": effective_final_usd <= HARD_GENERATION_SUBCAP_USD,
        "approved_manifest_commit_sha": APPROVED_MANIFEST_COMMIT_SHA,
        "approved_manifest_sha256": APPROVED_MANIFEST_SHA256,
        "escrow_candidate_reserve_sha256": APPROVED_ESCROW_RESERVE_SHA256,
        "astra_private_escrow_commitment_sha256": (
            ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256
        ),
        "total_subjects_generated": 502,
        "combined_502_qualification_by_arch": combined_by_arch,
        "dev_val_116_wave": {
            "slots": 116,
            "qualification_by_arch": dev_qual_by_arch,
            "sum_l4_worker_elapsed_sec": round(dev_gpu_sec, 3),
            "coord_elapsed_sec": round(dev_coord_sec, 3),
        },
        "sealed_test_162_wave_airgapped": {
            "slots": 162,
            "qualification_by_arch": sl_qual_by_arch,
            "sealed_checkpoints_aggregate_sha256": sealed_agg_sha256,
            "sum_l4_worker_elapsed_sec": round(sl_gpu_sec, 3),
            "coord_elapsed_sec": round(sl_coord_sec, 3),
        },
        "budget_guard_audit_log": budget_audit_log,
        "metered_cost": {
            "provider_zoo1_billed_before_278_wave_usd": baseline_provider_usd,
            "this_278_wave_conservative_outstanding_usd": round(
                outstanding_this_run_usd, 4
            ),
            "provider_zoo1_billed_at_exit_usd": final_provider_usd,
            "effective_total_502_generation_usd": effective_final_usd,
            "hard_generation_subcap_usd": HARD_GENERATION_SUBCAP_USD,
            "within_subcap": effective_final_usd <= HARD_GENERATION_SUBCAP_USD,
            "remaining_m6_phase1_reserve_usd": round(
                12.00 - effective_final_usd, 4
            ),
        },
    }
    (out_dir / "zoo1_full_generation_report.json").write_text(
        json.dumps(full_report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(full_report, indent=2))
    if not full_report["ok"]:
        raise SystemExit(2)
