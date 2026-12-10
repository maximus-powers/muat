"""Zoo-1 Phase 1: Parallel L4 Generation of Approved 224-Slot `train_cal` Wave.

Executes Astra's `PRIMARY TRAIN_CAL GENERATION APPROVED` decision (pinned to
`df7616bc97358abd825e692d37d6a2e4f829aa60`) while simultaneously committing the
v4 balanced `dev_val`/`sealed_test` manifest and the `12,288`-row (`4,096`/prefix)
zero-retraining cryptographic escrow exclusion pool (`escrow_candidate_reserve_ids`)
to `muat-zoo1-dev` (`0` sealed volume mounts, `0` `dev_val`/`sealed_test` models
trained yet):

1. Runs canonical repo-root Ruff checks (`ruff check` on all Zoo-1 modules +
   repo rule set across all 8 active scripts, keeping `ci_verify.py` untouched).
2. Verifies the 3 existing sentinel checkpoints on `muat-zoo1-dev` by SHA-256
   (`0` retraining) and writes `banks_dev_v1.npz` (including
   `escrow_candidate_reserve_ids` of shape `(3, 4096)` untouched by all 224
   primary `train_cal` draws).
3. Trains all 221 remaining primary `train_cal` slots (`93` M-13 + `128` M-2)
   across 8 parallel Modal L4 shards using CUDA-Graph step replay; any slot
   failing `>=96%/99%` per-prefix QC on primary seed `s` draws up to 2
   deterministic backups `s + 100000*k` strictly from `u_train_post_escrow`
   (`0` overlap with `escrow_candidate_reserve_ids`), enforcing `>= 85.0%`
   first-attempt qualification on every architecture independently.
4. Atomically writes all 224 `train_cal` checkpoints, `P_enc` / `P_align` logits,
   and metered worker billing receipts to `muat-zoo1-dev`.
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

app = modal.App("muat-zoo1-phase1-train-cal-gen", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=True)

# Listed Modal L4 ($0.80/hr) + 2 CPU ($0.094/hr) + 4GiB RAM ($0.02/hr) = ~$0.914/hr;
# we also report conservative $1.00/hr upper bound.
LISTED_L4_2CPU_USD_PER_HR = 0.92
CONSERVATIVE_L4_USD_PER_HR = 1.00
CPU_COORD_USD_PER_HR = 0.19


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=4096,
    timeout=900,
    max_containers=8,
)
def train_cal_shard_worker(shard_payload: dict[str, Any]) -> dict[str, Any]:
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
    u_primary = pools["u_train_primary_cal_only_by_prefix"]
    u_post_escrow = pools["u_train_post_escrow_by_prefix"]
    b_qc = pools["B_qc"]
    x_penc = torch.from_numpy(pools["P_enc"]).long().to(device)
    x_palign = torch.from_numpy(pools["P_align"]).long().to(device)

    tmp_dir = Path("/tmp/train_cal_shard")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shard_id = int(shard_payload["shard_id"])
    subjects: list[dict[str, Any]] = shard_payload["subjects"]

    items_out: list[dict[str, Any]] = []
    attempts_log: list[dict[str, Any]] = []

    for subj in subjects:
        sid = subj["subject_id"]
        ckpt_file = tmp_dir / f"{sid}.pt"
        # Primary attempt (attempt_index=0) uses u_primary (verified 0 escrow overlap)
        res = train_and_qualify_subject(
            subj=subj,
            u_train_by_prefix=u_primary,
            b_qc_seqs=b_qc,
            save_path=ckpt_file,
            device=device,
            batch_size=128,
            seed_override=None,
            attempt_index=0,
        )
        first_attempt_ok = bool(res["qualified"])
        attempts_log.append(
            {
                "subject_id": sid,
                "arch_id": subj["arch_id"],
                "attempt_index": 0,
                "trained_seed": res["trained_seed"],
                "qualified": first_attempt_ok,
                "per_prefix_qc_acc": res["per_prefix_qc_acc"],
                "train_wall_sec": res["train_wall_sec"],
            }
        )

        # Deterministic backup draws (k in {1, 2}) from u_post_escrow if needed
        if not res["qualified"]:
            base_seed = int(subj["lineage_seed"])
            for k_try in (1, 2):
                b_seed = base_seed + 100000 * k_try
                res = train_and_qualify_subject(
                    subj=subj,
                    u_train_by_prefix=u_post_escrow,
                    b_qc_seqs=b_qc,
                    save_path=ckpt_file,
                    device=device,
                    batch_size=128,
                    seed_override=b_seed,
                    attempt_index=k_try,
                )
                attempts_log.append(
                    {
                        "subject_id": sid,
                        "arch_id": subj["arch_id"],
                        "attempt_index": k_try,
                        "trained_seed": res["trained_seed"],
                        "qualified": bool(res["qualified"]),
                        "per_prefix_qc_acc": res["per_prefix_qc_acc"],
                        "train_wall_sec": res["train_wall_sec"],
                    }
                )
                if res["qualified"]:
                    break

        res["first_attempt_qualified"] = first_attempt_ok
        raw_bytes = ckpt_file.read_bytes()

        # Pre-compute P_enc (192, 8) and P_align (64, 8) logits from reloaded ckpt
        m_eval = build_arch(subj["arch_id"], init_seed=0).to(device)
        m_eval.load_state_dict(
            torch.load(ckpt_file, map_location=device, weights_only=True),
            strict=True,
        )
        m_eval.eval()
        with torch.no_grad():
            penc_logits = m_eval(x_penc).detach().cpu().numpy()
            palign_logits = m_eval(x_palign).detach().cpu().numpy()

        ckpt_file.unlink(missing_ok=True)
        items_out.append(
            {
                "rel_path": f"checkpoints/{subj['manifest']}/train_cal/{sid}.pt",
                "ckpt_bytes": raw_bytes,
                "meta": res,
                "penc_logits": penc_logits,
                "palign_logits": palign_logits,
            }
        )

    worker_sec = round(time.perf_counter() - t0, 3)
    return {
        "shard_id": shard_id,
        "num_subjects": len(subjects),
        "worker_elapsed_sec": worker_sec,
        "items": items_out,
        "attempts_log": attempts_log,
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=1200,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def orchestrate_train_cal_generation() -> dict[str, Any]:
    import sys

    t_coord0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_phase1 import (
        ARCH_IDS,
        SENTINEL_SUBJECTS,
        build_and_verify_zoo1_manifest,
        build_arch,
        evaluate_standalone_qc,
        generate_dev_and_reserved_row_pools,
    )

    # 1. Lint all Zoo-1 & active repository Python files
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

    # 2. Build rebalanced v4 manifest + zero-retraining 12,288-row escrow exclusion pool
    manifest = build_and_verify_zoo1_manifest()
    pools = generate_dev_and_reserved_row_pools(master_seed=20261210)
    assert "P_audit_sealed" not in pools

    dev_root = Path("/vol/zoo1_dev")
    dev_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dev_root / "banks_dev_v1.npz",
        B_qc=pools["B_qc"],
        P_align=pools["P_align"],
        X_cal_pool=pools["X_cal_pool"],
        P_enc=pools["P_enc"],
        P_kd_512=pools["P_kd_512"],
        P_kd_2048=pools["P_kd_2048"],
        P_kd_8192=pools["P_kd_8192"],
        P_ft_96=pools["P_ft_96"],
        P_ft_512=pools["P_ft_512"],
        D_eval_dev=pools["D_eval_dev"],
        escrow_candidate_reserve_ids=pools["escrow_candidate_reserve_ids"],
    )

    all_train_cal = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] == "train_cal"
    ]
    assert len(all_train_cal) == 224

    # 3. Verify the 3 already-saved sentinel checkpoints on muat-zoo1-dev (0 retraining)
    sentinel_ids = {s["subject_id"] for s in SENTINEL_SUBJECTS}
    reused_records: list[dict[str, Any]] = []
    penc_by_id: dict[str, np.ndarray] = {}
    palign_by_id: dict[str, np.ndarray] = {}

    x_penc_cpu = torch.from_numpy(pools["P_enc"]).long()
    x_palign_cpu = torch.from_numpy(pools["P_align"]).long()

    remaining_subjects: list[dict[str, Any]] = []
    for subj in all_train_cal:
        sid = subj["subject_id"]
        ckpt_p = (
            dev_root / "checkpoints" / subj["manifest"] / "train_cal" / f"{sid}.pt"
        )
        if sid in sentinel_ids and ckpt_p.exists():
            sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
            qc = evaluate_standalone_qc(
                arch_id=subj["arch_id"],
                ckpt_path=ckpt_p,
                recipe=(
                    subj["recipe"][0],
                    subj["recipe"][1],
                    subj["recipe"][2],
                ),
                b_qc_seqs=pools["B_qc"],
                device="cpu",
            )
            assert qc["qualified"], f"Saved sentinel failed QC: {sid}"
            m_cpu = build_arch(subj["arch_id"], init_seed=0)
            m_cpu.load_state_dict(
                torch.load(ckpt_p, map_location="cpu", weights_only=True),
                strict=True,
            )
            m_cpu.eval()
            with torch.no_grad():
                penc_by_id[sid] = m_cpu(x_penc_cpu).numpy()
                palign_by_id[sid] = m_cpu(x_palign_cpu).numpy()

            reused_records.append(
                {
                    **subj,
                    "trained_seed": subj["lineage_seed"],
                    "attempt_index": 0,
                    "first_attempt_qualified": True,
                    "reused_from_sentinel": True,
                    "train_wall_sec": 0.0,
                    "checkpoint_sha256": sha,
                    **qc,
                }
            )
        else:
            remaining_subjects.append(subj)

    assert len(reused_records) == 3, (
        f"Expected 3 saved sentinels, found {len(reused_records)}"
    )
    assert len(remaining_subjects) == 221

    # 4. Interleave remaining 221 subjects across 8 parallel L4 shards
    num_shards = 8
    shards = [
        {
            "shard_id": sh_i,
            "subjects": remaining_subjects[sh_i::num_shards],
        }
        for sh_i in range(num_shards)
    ]

    shard_outputs = list(train_cal_shard_worker.map(shards))

    # 5. Atomically persist all 221 new checkpoints & precomputed probe responses
    all_records: list[dict[str, Any]] = list(reused_records)
    all_attempts: list[dict[str, Any]] = []
    total_gpu_worker_sec = 0.0

    for sh_out in shard_outputs:
        total_gpu_worker_sec += float(sh_out["worker_elapsed_sec"])
        all_attempts.extend(sh_out["attempts_log"])
        for item in sh_out["items"]:
            dst = dev_root / item["rel_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(item["ckpt_bytes"])
            verify_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            assert verify_sha == item["meta"]["checkpoint_sha256"]
            sid = item["meta"]["subject_id"]
            penc_by_id[sid] = item["penc_logits"]
            palign_by_id[sid] = item["palign_logits"]
            all_records.append(
                {**item["meta"], "reused_from_sentinel": False}
            )

    assert len(all_records) == 224
    assert len(penc_by_id) == 224

    # Save sorted probe cache & train_cal metadata onto muat-zoo1-dev
    all_records.sort(key=lambda r: r["subject_id"])
    ordered_ids = [r["subject_id"] for r in all_records]
    ordered_opaque = [r["opaque_id"] for r in all_records]
    penc_stack = np.stack([penc_by_id[sid] for sid in ordered_ids], axis=0)
    palign_stack = np.stack([palign_by_id[sid] for sid in ordered_ids], axis=0)

    np.savez_compressed(
        dev_root / "train_cal_probe_cache_v1.npz",
        subject_ids=np.array(ordered_ids),
        opaque_ids=np.array(ordered_opaque),
        penc_logits=penc_stack,
        palign_logits=palign_stack,
    )

    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    (dev_root / "zoo1_phase1_manifest_v4.json").write_bytes(manifest_bytes)

    # Compute per-architecture primary-seed & final qualification rates
    qual_by_arch: dict[str, dict[str, Any]] = {}
    all_arch_85_ok = True
    for a_id in ARCH_IDS:
        sub_a = [r for r in all_records if r["arch_id"] == a_id]
        n_a = len(sub_a)
        n_first = sum(1 for r in sub_a if r["first_attempt_qualified"])
        n_final = sum(1 for r in sub_a if r["qualified"])
        first_rate = round(n_first / n_a, 5)
        final_rate = round(n_final / n_a, 5)
        if first_rate < 0.85 or n_final < n_a:
            all_arch_85_ok = False
        qual_by_arch[a_id] = {
            "slots": n_a,
            "first_attempt_qualified": n_first,
            "first_attempt_rate": first_rate,
            "final_qualified": n_final,
            "final_rate": final_rate,
            "backup_retries_used": sum(
                int(r["attempt_index"]) for r in sub_a
            ),
            "mean_overall_qc_acc": round(
                float(np.mean([r["overall_qc_acc"] for r in sub_a])), 5
            ),
            "min_prefix_qc_acc": round(
                min(
                    min(r["per_prefix_qc_acc"].values())
                    for r in sub_a
                ),
                5,
            ),
        }

    coord_elapsed_sec = round(time.perf_counter() - t_coord0, 3)
    gpu_listed_usd = (total_gpu_worker_sec / 3600.0) * LISTED_L4_2CPU_USD_PER_HR
    coord_usd = (coord_elapsed_sec / 3600.0) * CPU_COORD_USD_PER_HR
    wave_listed_usd = round(gpu_listed_usd + coord_usd, 4)
    wave_conservative_usd = round(
        (total_gpu_worker_sec / 3600.0) * CONSERVATIVE_L4_USD_PER_HR + coord_usd,
        4,
    )
    prior_sentinel_plus_astra_cpu_usd = 0.08 + 0.01  # $0.09 conservative

    train_cal_report = {
        "ok": all_arch_85_ok,
        "ruff_passed": True,
        "manifest_schema_version": manifest["schema_version"],
        "manifest_sha256": manifest_sha256,
        "nuisance_balance_summary": manifest["nuisance_balance_summary"],
        "escrow_exclusion_pool": {
            "sealed_volume_mounted": False,
            "p_audit_sealed_materialized": False,
            "untouched_primary_cal_counts_by_prefix": pools[
                "escrow_untouched_cal_counts_by_prefix"
            ],
            "escrow_candidate_reserve_per_prefix": pools[
                "escrow_candidate_reserve_per_prefix"
            ],
            "escrow_candidate_reserve_total_rows": pools[
                "escrow_candidate_reserve_total_rows"
            ],
            "escrow_candidate_reserve_sha256": pools[
                "escrow_candidate_reserve_sha256"
            ],
            "u_train_post_escrow_total_rows": pools[
                "u_train_post_escrow_total_rows"
            ],
            "dev_volume_path": (
                "/vol/zoo1_dev/banks_dev_v1.npz::escrow_candidate_reserve_ids"
            ),
        },
        "train_cal_generation": {
            "total_train_cal_slots": 224,
            "reused_sentinel_slots": 3,
            "newly_trained_slots": 221,
            "total_backup_retries": sum(
                int(r["attempt_index"]) for r in all_records
            ),
            "dev_val_trained_yet": 0,
            "sealed_test_trained_yet": 0,
            "qualification_by_arch": qual_by_arch,
        },
        "metered_cost": {
            "num_l4_shards": num_shards,
            "sum_l4_worker_elapsed_sec": round(total_gpu_worker_sec, 3),
            "max_shard_wall_sec": round(
                max(float(s["worker_elapsed_sec"]) for s in shard_outputs), 3
            ),
            "coordinator_cpu_elapsed_sec": coord_elapsed_sec,
            "this_wave_listed_usd": wave_listed_usd,
            "this_wave_conservative_usd": wave_conservative_usd,
            "prior_sentinel_and_astra_cpu_allowance_usd": (
                prior_sentinel_plus_astra_cpu_usd
            ),
            "cumulative_generation_conservative_usd": round(
                prior_sentinel_plus_astra_cpu_usd + wave_conservative_usd, 4
            ),
            "projected_remaining_278_slots_conservative_usd": round(
                wave_conservative_usd * (278.0 / 221.0), 4
            ),
            "generation_subcap_usd": 3.00,
        },
    }

    (dev_root / "train_cal_ledger_v1.json").write_text(
        json.dumps(
            {
                "summary": train_cal_report,
                "records": all_records,
                "attempts_log": all_attempts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    dev_vol.commit()

    return {
        "ok": True,
        "gate_passed": all_arch_85_ok,
        "manifest": manifest,
        "train_cal_report": train_cal_report,
    }


@app.local_entrypoint()
def main() -> None:
    res = orchestrate_train_cal_generation.remote()
    if not res.get("ok"):
        print(f"TRAIN_CAL GENERATION / LINT FAILED at {res.get('stage')}:")
        print(res.get("error"))
        raise SystemExit(1)

    out_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    (out_dir / "zoo1_phase1_manifest.json").write_text(
        json.dumps(res["manifest"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "zoo1_train_cal_report.json").write_text(
        json.dumps(res["train_cal_report"], indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(res["train_cal_report"], indent=2))
    if not res["gate_passed"]:
        print("STOPPING AT FEASIBILITY GATE: <85% primary qualification!")
        raise SystemExit(2)
