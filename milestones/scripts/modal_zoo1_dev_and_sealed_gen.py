"""Zoo-1 Phase 1: Air-Gapped L4 Generation of `dev_val` (116) & `sealed_test` (162).

Strictly held until Astra approves the v4 balanced nuisance manifest and commits the
private `3,072`-row (`1,024`/prefix) `P_audit_sealed` escrow inside the `12,288`-row
(`4,096`/prefix) exclusion pool `escrow_candidate_reserve_ids`:

1. All `278` subjects (`116` `dev_val` + `162` `sealed_test`) draw training rows
   strictly from `u_train_post_escrow_by_prefix` (`742,848` rows), which has `0`
   overlap with `escrow_candidate_reserve_ids` and `0` overlap with all dev banks.
2. Physical Volume Air-Gap:
   - `orchestrate_dev_val_generation` mounts ONLY `muat-zoo1-dev`, saving the `116`
     `dev_val` checkpoints and `dev_val_probe_cache_v1.npz`.
   - `orchestrate_sealed_test_generation_isolated` mounts ONLY
     `muat-zoo1-sealed-audit`, saving the `162` `sealed_test` checkpoints inside
     the sealed volume and returning ONLY aggregate per-architecture QC pass counts,
     `checkpoint_sha256` digests, and metered GPU seconds (zero sealed predictions,
     zero probe logits, and zero `P_audit_sealed` reads).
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

app = modal.App("muat-zoo1-phase1-dev-and-sealed-gen", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=True)
sealed_vol = modal.Volume.from_name("muat-zoo1-sealed-audit", create_if_missing=True)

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
def post_escrow_shard_worker(shard_payload: dict[str, Any]) -> dict[str, Any]:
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
    u_post_escrow = pools["u_train_post_escrow_by_prefix"]
    b_qc = pools["B_qc"]
    emit_probes = bool(shard_payload["emit_dev_probes"])
    x_penc = torch.from_numpy(pools["P_enc"]).long().to(device)
    x_palign = torch.from_numpy(pools["P_align"]).long().to(device)

    tmp_dir = Path("/tmp/post_escrow_shard")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shard_id = int(shard_payload["shard_id"])
    subjects: list[dict[str, Any]] = shard_payload["subjects"]

    items_out: list[dict[str, Any]] = []
    attempts_log: list[dict[str, Any]] = []

    for subj in subjects:
        sid = subj["subject_id"]
        sp_name = subj["split"]
        assert sp_name in ("dev_val", "sealed_test")
        ckpt_file = tmp_dir / f"{sid}.pt"

        # Primary and any backup attempts ALL draw from u_post_escrow!
        res = train_and_qualify_subject(
            subj=subj,
            u_train_by_prefix=u_post_escrow,
            b_qc_seqs=b_qc,
            save_path=ckpt_file,
            device=device,
            batch_size=128,
            seed_override=None,
            attempt_index=0,
        )
        first_ok = bool(res["qualified"])
        attempts_log.append(
            {
                "subject_id": sid,
                "split": sp_name,
                "arch_id": subj["arch_id"],
                "attempt_index": 0,
                "trained_seed": res["trained_seed"],
                "qualified": first_ok,
                "train_wall_sec": res["train_wall_sec"],
            }
        )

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
                        "split": sp_name,
                        "arch_id": subj["arch_id"],
                        "attempt_index": k_try,
                        "trained_seed": res["trained_seed"],
                        "qualified": bool(res["qualified"]),
                        "train_wall_sec": res["train_wall_sec"],
                    }
                )
                if res["qualified"]:
                    break

        res["first_attempt_qualified"] = first_ok
        raw_bytes = ckpt_file.read_bytes()

        item_payload: dict[str, Any] = {
            "rel_path": f"checkpoints/{subj['manifest']}/{sp_name}/{sid}.pt",
            "ckpt_bytes": raw_bytes,
            "meta": res,
        }
        if emit_probes:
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
def orchestrate_dev_val_generation() -> dict[str, Any]:
    """Generate 116 `dev_val` checkpoints onto `muat-zoo1-dev` ONLY."""
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np

    from model_zoo.dataset_generation.zoo1_phase1 import (
        ARCH_IDS,
        build_and_verify_zoo1_manifest,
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
    dev_subjects = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] == "dev_val"
    ]
    assert len(dev_subjects) == 116

    num_shards = 8
    shards = [
        {
            "shard_id": sh_i,
            "emit_dev_probes": True,
            "subjects": dev_subjects[sh_i::num_shards],
        }
        for sh_i in range(num_shards)
    ]
    shard_outputs = list(post_escrow_shard_worker.map(shards))

    dev_root = Path("/vol/zoo1_dev")
    all_records: list[dict[str, Any]] = []
    all_attempts: list[dict[str, Any]] = []
    penc_by_id: dict[str, np.ndarray] = {}
    palign_by_id: dict[str, np.ndarray] = {}
    gpu_sec = 0.0

    for sh_out in shard_outputs:
        gpu_sec += float(sh_out["worker_elapsed_sec"])
        all_attempts.extend(sh_out["attempts_log"])
        for item in sh_out["items"]:
            dst = dev_root / item["rel_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(item["ckpt_bytes"])
            assert (
                hashlib.sha256(dst.read_bytes()).hexdigest()
                == item["meta"]["checkpoint_sha256"]
            )
            sid = item["meta"]["subject_id"]
            penc_by_id[sid] = item["penc_logits"]
            palign_by_id[sid] = item["palign_logits"]
            all_records.append(item["meta"])

    assert len(all_records) == 116
    all_records.sort(key=lambda r: r["subject_id"])
    ordered_ids = [r["subject_id"] for r in all_records]
    ordered_opaque = [r["opaque_id"] for r in all_records]
    np.savez_compressed(
        dev_root / "dev_val_probe_cache_v1.npz",
        subject_ids=np.array(ordered_ids),
        opaque_ids=np.array(ordered_opaque),
        penc_logits=np.stack([penc_by_id[sid] for sid in ordered_ids], axis=0),
        palign_logits=np.stack(
            [palign_by_id[sid] for sid in ordered_ids], axis=0
        ),
    )

    qual_by_arch: dict[str, Any] = {}
    for a_id in ARCH_IDS:
        sub_a = [r for r in all_records if r["arch_id"] == a_id]
        qual_by_arch[a_id] = {
            "slots": len(sub_a),
            "first_attempt_qualified": sum(
                1 for r in sub_a if r["first_attempt_qualified"]
            ),
            "final_qualified": sum(1 for r in sub_a if r["qualified"]),
            "backup_retries_used": sum(int(r["attempt_index"]) for r in sub_a),
        }

    (dev_root / "dev_val_ledger_v1.json").write_text(
        json.dumps(
            {
                "qualification_by_arch": qual_by_arch,
                "records": all_records,
                "attempts_log": all_attempts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    dev_vol.commit()

    coord_sec = round(time.perf_counter() - t0, 3)
    return {
        "ok": True,
        "split": "dev_val",
        "slots": 116,
        "qualification_by_arch": qual_by_arch,
        "sum_l4_worker_elapsed_sec": round(gpu_sec, 3),
        "coord_elapsed_sec": coord_sec,
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=1200,
    volumes={"/vol/zoo1_sealed": sealed_vol},
)
def orchestrate_sealed_test_generation_isolated() -> dict[str, Any]:
    """Generate 162 `sealed_test` checkpoints onto `muat-zoo1-sealed-audit` ONLY.

    AIR-GAP CONTRACT: Returns ONLY aggregate per-architecture QC counts,
    checkpoint SHA-256 digests, and worker timings — ZERO probe responses,
    ZERO per-subject accuracy details, and ZERO `P_audit_sealed` access.
    """
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    from model_zoo.dataset_generation.zoo1_phase1 import (
        ARCH_IDS,
        build_and_verify_zoo1_manifest,
    )

    manifest = build_and_verify_zoo1_manifest()
    sealed_subjects = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] == "sealed_test"
    ]
    assert len(sealed_subjects) == 162

    num_shards = 8
    shards = [
        {
            "shard_id": sh_i,
            "emit_dev_probes": False,
            "subjects": sealed_subjects[sh_i::num_shards],
        }
        for sh_i in range(num_shards)
    ]
    shard_outputs = list(post_escrow_shard_worker.map(shards))

    sealed_root = Path("/vol/zoo1_sealed")
    all_records: list[dict[str, Any]] = []
    all_attempts: list[dict[str, Any]] = []
    sha_by_id: dict[str, str] = {}
    gpu_sec = 0.0

    for sh_out in shard_outputs:
        gpu_sec += float(sh_out["worker_elapsed_sec"])
        all_attempts.extend(sh_out["attempts_log"])
        for item in sh_out["items"]:
            dst = sealed_root / item["rel_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(item["ckpt_bytes"])
            v_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            assert v_sha == item["meta"]["checkpoint_sha256"]
            sha_by_id[item["meta"]["subject_id"]] = v_sha
            all_records.append(item["meta"])

    assert len(all_records) == 162
    qual_by_arch: dict[str, Any] = {}
    for a_id in ARCH_IDS:
        sub_a = [r for r in all_records if r["arch_id"] == a_id]
        qual_by_arch[a_id] = {
            "slots": len(sub_a),
            "first_attempt_qualified": sum(
                1 for r in sub_a if r["first_attempt_qualified"]
            ),
            "final_qualified": sum(1 for r in sub_a if r["qualified"]),
            "backup_retries_used": sum(int(r["attempt_index"]) for r in sub_a),
        }

    (sealed_root / "sealed_test_ledger_v1.json").write_text(
        json.dumps(
            {
                "qualification_by_arch": qual_by_arch,
                "records": all_records,
                "attempts_log": all_attempts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    sealed_vol.commit()

    sealed_sha_digest = hashlib.sha256(
        (json.dumps(sha_by_id, sort_keys=True) + "\n").encode("utf-8")
    ).hexdigest()

    coord_sec = round(time.perf_counter() - t0, 3)
    return {
        "ok": True,
        "split": "sealed_test",
        "slots": 162,
        "qualification_by_arch": qual_by_arch,
        "sealed_checkpoints_aggregate_sha256": sealed_sha_digest,
        "sum_l4_worker_elapsed_sec": round(gpu_sec, 3),
        "coord_elapsed_sec": coord_sec,
    }


@app.local_entrypoint()
def main() -> None:
    dev_res = orchestrate_dev_val_generation.remote()
    if not dev_res.get("ok"):
        print(f"DEV_VAL GENERATION FAILED: {dev_res}")
        raise SystemExit(1)

    sealed_res = orchestrate_sealed_test_generation_isolated.remote()
    if not sealed_res.get("ok"):
        print(f"SEALED_TEST GENERATION FAILED: {sealed_res}")
        raise SystemExit(1)

    out_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    cal_report = json.loads(
        (out_dir / "zoo1_train_cal_report.json").read_text(encoding="utf-8")
    )

    total_gpu_sec = float(dev_res["sum_l4_worker_elapsed_sec"]) + float(
        sealed_res["sum_l4_worker_elapsed_sec"]
    )
    total_coord_sec = float(dev_res["coord_elapsed_sec"]) + float(
        sealed_res["coord_elapsed_sec"]
    )
    wave_listed_usd = round(
        (total_gpu_sec / 3600.0) * LISTED_L4_2CPU_USD_PER_HR
        + (total_coord_sec / 3600.0) * CPU_COORD_USD_PER_HR,
        4,
    )
    wave_cons_usd = round(
        (total_gpu_sec / 3600.0) * CONSERVATIVE_L4_USD_PER_HR
        + (total_coord_sec / 3600.0) * CPU_COORD_USD_PER_HR,
        4,
    )
    prev_cons_usd = float(
        cal_report["metered_cost"]["cumulative_generation_conservative_usd"]
    )
    cum_cons_usd = round(prev_cons_usd + wave_cons_usd, 4)

    # Audit combined 502-model >=85% primary qualification per architecture
    combined_by_arch: dict[str, Any] = {}
    all_pass = cum_cons_usd <= 3.00
    for a_id in ("tiny_mlp", "tiny_gru", "tiny_transformer"):
        c_a = cal_report["train_cal_generation"]["qualification_by_arch"][a_id]
        d_a = dev_res["qualification_by_arch"][a_id]
        s_a = sealed_res["qualification_by_arch"][a_id]
        tot_slots = c_a["slots"] + d_a["slots"] + s_a["slots"]
        tot_first = (
            c_a["first_attempt_qualified"]
            + d_a["first_attempt_qualified"]
            + s_a["first_attempt_qualified"]
        )
        tot_final = (
            c_a["final_qualified"]
            + d_a["final_qualified"]
            + s_a["final_qualified"]
        )
        first_rate = round(tot_first / tot_slots, 5)
        if first_rate < 0.85 or tot_final != tot_slots:
            all_pass = False
        combined_by_arch[a_id] = {
            "total_slots": tot_slots,
            "first_attempt_qualified": tot_first,
            "first_attempt_rate": first_rate,
            "final_qualified": tot_final,
            "total_backup_retries": (
                c_a["backup_retries_used"]
                + d_a["backup_retries_used"]
                + s_a["backup_retries_used"]
            ),
        }

    full_gen_report = {
        "ok": all_pass,
        "total_subjects_generated": 502,
        "combined_qualification_by_arch": combined_by_arch,
        "dev_val_wave": dev_res,
        "sealed_test_wave_airgapped": sealed_res,
        "metered_cost": {
            "this_278_slot_wave_listed_usd": wave_listed_usd,
            "this_278_slot_wave_conservative_usd": wave_cons_usd,
            "prior_224_train_cal_and_sentinel_conservative_usd": prev_cons_usd,
            "total_502_generation_conservative_usd": cum_cons_usd,
            "generation_subcap_usd": 3.00,
            "within_subcap": cum_cons_usd <= 3.00,
            "remaining_m6_phase1_reserve_usd": round(12.00 - cum_cons_usd, 4),
        },
    }
    (out_dir / "zoo1_full_generation_report.json").write_text(
        json.dumps(full_gen_report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(full_gen_report, indent=2))
    if not all_pass:
        raise SystemExit(2)
