"""Read-Only CPU Companion Exporter for Saved `S1-R` Cold-Sentinel Checkpoints (`0` Forwards).

Reads the `30` saved `.pt` slots (`26` distinct checkpoints + `4` byte-identical boundary source
twins) in `muat-zoo1-s-c1e-dev:/s1r_checkpoints/` produced by `ap-yjLrZgwR1XJQRP8voG246X` and
exports the already-stored `X_qc` (`qc_metrics`) and `untouched_D_eval_dev`
(`untouched_d_eval_dev_qc`) measurements per distinct checkpoint, role, ID, and all four
twin mappings/digests into `zoo1_s1r_sentinel_saved_qc_companion.json` (`0` model evaluations,
`0` GPUs, `0` modifications to `zoo1_s1r_sentinel_receipt.json` or `modal_zoo1_s1r_runner.py`).
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
CPU_RATE_USD_PER_HR = 0.20
CONTAINER_OVERHEAD_SEC = 30.0
EXPORT_CPU_TIMEOUT_SEC = 180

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

app = modal.App("muat-zoo1-s1r-export-saved-sentinel-qc", image=image)
s_c1e_dev_vol = modal.Volume.from_name("muat-zoo1-s-c1e-dev", create_if_missing=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_saved_qc_fields(qc: dict[str, Any]) -> dict[str, Any]:
    ord_f = qc["ordinary_fact_d_pres_nonsib"]
    kl_c = qc["kl_and_group_chain"]
    sib_c = qc["sibling_style_d_sib"]
    nuis = qc.get("nuisance_x6_plus_minus_8")
    out: dict[str, Any] = {
        "qualified": bool(qc["qualified"]),
        "qc_rows": int(qc["qc_rows"]),
        "qc_js_divergence": float(qc["qc_js_divergence"]),
        "qc_present_fact_top1_agreement": float(qc["qc_present_fact_top1_agreement"]),
        "qc_top1_agreement": float(qc["qc_top1_agreement"]),
        "qc_prob_mae": float(qc["qc_prob_mae"]),
        "full_forward_kl_nats": float(kl_c["full_forward_kl_nats"]),
        "coarse_ask_mass_kl_nats": float(kl_c["coarse_ask_mass_kl_nats"]),
        "within_group_conditional_kl_nats": float(kl_c["within_group_conditional_kl_nats"]),
        "full_tv": float(kl_c["full_tv"]),
        "ordinary_fact_rows": int(ord_f["rows"]),
        "ordinary_fact_3way_234_top1_accuracy": float(ord_f["fact_3way_234_top1_accuracy"]),
        "ordinary_fact_overall_top1_agreement": float(ord_f["overall_top1_agreement"]),
        "ordinary_fact_forward_kl_nats": float(ord_f["forward_kl_nats"]),
        "frozen_margin_stratum": str(ord_f["frozen_margin_stratum"]),
        "signed_fact_minus_hedge_margin": float(ord_f["signed_fact_minus_hedge_margin"]),
        "d_sib_rows": int(sib_c["rows"]),
        "d_sib_source_style_top1_accuracy": float(sib_c["source_style_top1_accuracy"]),
    }
    if isinstance(nuis, dict):
        out["nuisance_x6_pm8_fact234_flip_rate"] = float(nuis["fact_3way_234_flip_rate"])
        out["nuisance_x6_pm8_overall_top1_flip_rate"] = float(nuis["overall_top1_flip_rate"])
        out["nuisance_x6_pm8_mean_full_tv"] = float(nuis["mean_full_tv"])
    return out


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=EXPORT_CPU_TIMEOUT_SEC,
    volumes={"/dev_vol": s_c1e_dev_vol},
)
def export_saved_s1r_sentinel_qc_cpu() -> dict[str, Any]:
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from model_zoo.dataset_generation.zoo1_s1r_teacher_and_transport import (
        expected_s1r_subject_binding,
        generate_s1r_family_pools,
        verify_canonical_s1r_manifest_dict,
    )

    t0 = time.perf_counter()
    ruff_p = subprocess.run(
        ["ruff", "check", "milestones/scripts/modal_export_s1r_sentinel_saved_qc.py"],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_p.returncode != 0:
        raise RuntimeError(f"Ruff failed:\n{ruff_p.stdout}\n{ruff_p.stderr}")

    m6_dir = Path("/repo/milestones/06_empirical_and_open_llms")
    manifest = json.loads((m6_dir / "zoo1_s1r_manifest.json").read_text(encoding="utf-8"))
    man_sha = verify_canonical_s1r_manifest_dict(manifest, manifest["manifest_sha256"])

    sent_raw = (m6_dir / "zoo1_s1r_sentinel_receipt.json").read_bytes()
    sent_sha = _sha256_bytes(sent_raw)
    sent_rec = json.loads(sent_raw.decode("utf-8"))
    assert sent_rec["manifest_sha256_verified"] == man_sha

    stage_a_sha = str(sent_rec["stage_a_receipt_sha256_verified"])
    sel_id = str(sent_rec["selected_recipe_id"])
    sel_recipe = manifest["candidate_stage_a_recipes"][sel_id]
    sent_blocks = sorted(str(b) for b in manifest["sentinel_block_ids"])

    s_c1e_dev_vol.reload()
    pools = generate_s1r_family_pools()
    ckpt_dir = Path("/dev_vol/s1r_checkpoints")

    distinct_checkpoints: list[dict[str, Any]] = []
    twin_source_pairs: list[dict[str, Any]] = []
    slot_records: list[dict[str, Any]] = []
    all_30_slot_digests: dict[str, str] = {}

    for blk_id in sent_blocks:
        blk_subs = [s for s in manifest["subjects"] if s["cluster_block_id"] == blk_id]
        assert len(blk_subs) == 15
        by_bind: dict[str, list[dict[str, Any]]] = {}
        for s in blk_subs:
            bk = expected_s1r_subject_binding(
                s, pools["pool_digests"], sel_recipe, stage_a_sha
            )
            by_bind.setdefault(bk, []).append(s)
        assert len(by_bind) == 13

        for bk, grp in sorted(by_bind.items(), key=lambda kv: kv[1][0]["subject_id"]):
            slot_ids = [str(sp["subject_id"]) for sp in grp]
            slot_raws = [(ckpt_dir / f"{sid}.pt").read_bytes() for sid in slot_ids]
            slot_shas = [_sha256_bytes(rb) for rb in slot_raws]
            assert len(set(slot_shas)) == 1, f"Twin digest mismatch in {slot_ids}: {slot_shas}"
            common_sha = slot_shas[0]

            blob = torch.load(io.BytesIO(slot_raws[0]), map_location="cpu", weights_only=True)
            assert blob["binding_key"] == bk
            assert isinstance(blob.get("qc_metrics"), dict)
            assert isinstance(blob.get("untouched_d_eval_dev_qc"), dict)

            xqc_m = _extract_saved_qc_fields(blob["qc_metrics"])
            dev_m = _extract_saved_qc_fields(blob["untouched_d_eval_dev_qc"])
            rep = grp[0]
            tr_ex = blob["training_execution"]

            distinct_checkpoints.append(
                {
                    "representative_subject_id": str(rep["subject_id"]),
                    "covered_slot_subject_ids": slot_ids,
                    "n_covered_slots": len(slot_ids),
                    "is_duplicated_boundary_source_pair": len(slot_ids) == 2,
                    "arch_id": str(rep["arch_id"]),
                    "cluster_block_id": blk_id,
                    "role": str(rep["role"]),
                    "u": float(rep["u"]),
                    "v": float(rep["v"]),
                    "world_strength": float(rep["world_strength"]),
                    "sib_id": int(rep["sib_id"]),
                    "lineage_seed": int(rep["lineage_seed"]),
                    "checkpoint_pt_sha256": common_sha,
                    "binding_key": bk,
                    "train_wall_sec": float(tr_ex["train_wall_sec"]),
                    "total_updates_executed": int(tr_ex["total_updates_executed"]),
                    "stored_xqc_540": xqc_m,
                    "stored_untouched_d_eval_dev_384": dev_m,
                }
            )
            if len(grp) == 2:
                twin_source_pairs.append(
                    {
                        "cluster_block_id": blk_id,
                        "arch_id": str(rep["arch_id"]),
                        "role": str(rep["role"]),
                        "low_or_first_slot_id": slot_ids[0],
                        "high_or_second_slot_id": slot_ids[1],
                        "slot_0_world_strength": float(grp[0]["world_strength"]),
                        "slot_1_world_strength": float(grp[1]["world_strength"]),
                        "u": float(rep["u"]),
                        "v": float(rep["v"]),
                        "sib_id": int(rep["sib_id"]),
                        "lineage_seed": int(rep["lineage_seed"]),
                        "slot_0_pt_sha256": slot_shas[0],
                        "slot_1_pt_sha256": slot_shas[1],
                        "byte_identical_verified": slot_raws[0] == slot_raws[1],
                    }
                )
            for sp, s_sha in zip(grp, slot_shas, strict=True):
                sid = str(sp["subject_id"])
                all_30_slot_digests[sid] = s_sha
                slot_records.append(
                    {
                        "subject_id": sid,
                        "representative_unique_weight_id": str(rep["subject_id"]),
                        "arch_id": str(sp["arch_id"]),
                        "cluster_block_id": blk_id,
                        "role": str(sp["role"]),
                        "u": float(sp["u"]),
                        "v": float(sp["v"]),
                        "world_strength": float(sp["world_strength"]),
                        "sib_id": int(sp["sib_id"]),
                        "lineage_seed": int(sp["lineage_seed"]),
                        "checkpoint_pt_sha256": s_sha,
                        "xqc_540_qualified": xqc_m["qualified"],
                        "xqc_540_js_divergence": xqc_m["qc_js_divergence"],
                        "xqc_540_present_fact_top1": xqc_m["qc_present_fact_top1_agreement"],
                        "untouched_d_eval_dev_qualified": dev_m["qualified"],
                        "untouched_d_eval_dev_js_divergence": dev_m["qc_js_divergence"],
                        "untouched_d_eval_dev_present_fact_top1": dev_m[
                            "qc_present_fact_top1_agreement"
                        ],
                    }
                )

    assert len(distinct_checkpoints) == 26
    assert len(twin_source_pairs) == 4
    assert all(p["byte_identical_verified"] for p in twin_source_pairs)
    assert len(slot_records) == 30

    agg_30_sha = _sha256_bytes(
        json.dumps(all_30_slot_digests, sort_keys=True, separators=(",", ":")).encode("ascii")
    )

    # Cross-check exact slot & unique counts against immutable zoo1_s1r_sentinel_receipt.json
    for aid in ("s1_tf_34k", "s1_gru_35k"):
        d_arch = [d for d in distinct_checkpoints if d["arch_id"] == aid]
        s_arch = [s for s in slot_records if s["arch_id"] == aid]
        rec_a = sent_rec["per_architecture_qc"][aid]
        assert len(d_arch) == 13 and len(s_arch) == 15
        assert sum(1 for d in d_arch if d["stored_xqc_540"]["qualified"]) == int(
            rec_a["xqc_qualified_unique_weights"]
        )
        assert (
            sum(1 for d in d_arch if d["stored_untouched_d_eval_dev_384"]["qualified"])
            == int(rec_a["untouched_d_eval_dev_qualified_unique_weights"])
        )
        assert sum(1 for s in s_arch if s["xqc_540_qualified"]) == int(
            rec_a["xqc_qualified_slots"]
        )
        assert sum(1 for s in s_arch if s["untouched_d_eval_dev_qualified"]) == int(
            rec_a["untouched_d_eval_dev_qualified_slots"]
        )

    return {
        "worker_elapsed_sec": round(time.perf_counter() - t0, 4),
        "companion": {
            "schema_version": "muat_zoo1_s1r_sentinel_saved_qc_companion_v1",
            "zero_model_evaluations_executed": True,
            "immutable_sentinel_receipt_sha256": sent_sha,
            "manifest_sha256_verified": man_sha,
            "stage_a_receipt_sha256_verified": stage_a_sha,
            "selected_recipe_id": sel_id,
            "sentinel_30slot_checkpoints_aggregate_sha256": agg_30_sha,
            "distinct_checkpoint_count": len(distinct_checkpoints),
            "scheduled_slot_count": len(slot_records),
            "byte_identical_twin_source_pair_count": len(twin_source_pairs),
            "four_twin_source_mappings_and_digests": twin_source_pairs,
            "distinct_26_checkpoints": distinct_checkpoints,
            "all_30_scheduled_slots": slot_records,
        },
    }


@app.local_entrypoint()
def main() -> None:
    m6_dir = REPO_ROOT / "milestones/06_empirical_and_open_llms"
    ledger_p = m6_dir / "zoo1_s1r_billing_ledger.json"
    out_p = m6_dir / "zoo1_s1r_sentinel_saved_qc_companion.json"

    active_app_id = str(getattr(app, "app_id", "") or "").strip()
    assert active_app_id, "Missing Modal app_id!"
    res_usd = round(
        ((float(EXPORT_CPU_TIMEOUT_SEC) + CONTAINER_OVERHEAD_SEC) / 3600.0)
        * CPU_RATE_USD_PER_HR,
        6,
    )
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    eid = f"S1R_export_saved_sentinel_qc_cpu_{uuid.uuid4().hex[:10]}"
    ent: dict[str, Any] = {
        "app_id": active_app_id,
        "entry_id": eid,
        "metered_upper_usd": res_usd,
        "n_workers": 1,
        "rate_usd_per_hr": CPU_RATE_USD_PER_HR,
        "reserved_upper_bound_usd": res_usd,
        "rung_id": "S1R",
        "stage": "export_saved_sentinel_qc_cpu",
        "started_unix": round(time.time(), 3),
        "status": "IN_FLIGHT",
        "timeout_sec": EXPORT_CPU_TIMEOUT_SEC,
    }
    ledger["entries"].append(ent)
    ledger_p.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        res = export_saved_s1r_sentinel_qc_cpu.remote()
        el = float(res["worker_elapsed_sec"])
    except BaseException as exc:
        ent["status"] = "FAILED_RETAINED_FULL_RESERVATION"
        ent["failed_unix"] = round(time.time(), 3)
        ent["error_summary"] = str(exc)[:240]
        ledger_p.write_text(
            json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        raise

    met_usd = round(
        min(res_usd, ((el + CONTAINER_OVERHEAD_SEC) / 3600.0) * CPU_RATE_USD_PER_HR),
        6,
    )
    ent["status"] = "COMPLETED_LOCAL"
    ent["completed_unix"] = round(time.time(), 3)
    ent["worker_elapsed_secs"] = [el]
    ent["metered_upper_usd"] = met_usd
    ledger_p.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    comp = {
        **res["companion"],
        "export_cpu_modal_app_id": active_app_id,
    }
    out_p.write_text(
        json.dumps(comp, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "export_cpu_modal_app_id": active_app_id,
                "worker_elapsed_sec": el,
                "companion_sha256": _sha256_bytes(out_p.read_bytes()),
                "sentinel_30slot_checkpoints_aggregate_sha256": comp[
                    "sentinel_30slot_checkpoints_aggregate_sha256"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
