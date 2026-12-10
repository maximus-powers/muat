"""Zoo-1 Phase 1: 3-Model Sentinel Pilot & Deterministic 502-Subject Manifest Audit.

Executes Astra's `SENTINEL APPROVED` gate (`a8fea1c27bfe2d3c7d4b88cfcf8ad28867ca9558`)
strictly on the development Modal Volume `muat-zoo1-dev` (`0` sealed volume mounts,
`0` `P_audit_sealed` materialization):

1. Runs repo-root `ruff check` (`cwd=/repo`) across all active Python modules.
2. Deterministically enumerates and verifies the 502-subject manifest (`M-13 = 240`,
   `M-2 = 262`), balanced `Exp #1` episodes with disjoint-background Hamming-1
   contrast donor pairs, donor-disjoint `Exp #2B` tuples, and `Exp #3` translations
   + disjoint twin pairs.
3. Audits exact nominal pairwise recipe disagreement on development banks ONLY
   (`P_enc`, `P_ft_96`, `D_eval_dev`) and verifies the 3-query discrete separator.
4. Trains the 3 pre-declared `train_cal` sentinel models (`TinyMLP`, `TinyGRU`,
   `TinyTransformer` on `(A3, B1, C2)`), verifies standalone `state_dict` reload
   (`strict=True`), independent per-prefix `>= 96.0%` QC on `B_qc`, `< 1e-6` exact
   automorphism relabeling invariance, and `<= $3.00` projected 502-model cost.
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

app = modal.App("muat-zoo1-phase1-sentinel-and-manifest", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=True)

# Conservative all-in Modal L4 + 4-CPU + 8GB RAM rate ($1.00/hr)
ALL_IN_L4_USD_PER_HOUR = 1.00


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=8192,
    timeout=300,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def run_sentinel_and_manifest() -> dict[str, Any]:
    import sys

    t_start = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_phase1 import (
        DEV_WITHHELD_TRIPLES,
        SEALED_ZEROSHOT_TRIPLES,
        SENTINEL_SUBJECTS,
        TRAIN_CAL_TRIPLES,
        TinyMLP,
        TinyTransformer,
        build_and_verify_zoo1_manifest,
        build_arch,
        compute_bank_pair_distance_summary,
        evaluate_nominal_recipe,
        generate_dev_and_reserved_row_pools,
        permute_tiny_mlp_automorphism,
        permute_tiny_transformer_automorphism,
        train_and_qualify_subject,
    )

    # 1. Canonical repo-root Ruff lint (strictly checks new Zoo-1 modules with
    #    full default Ruff rules AND all 7 targets with canonical repo rule set,
    #    keeping frozen ci_verify.py byte-identical to checker_source_sha256)
    new_zoo1_targets = [
        "model_zoo/dataset_generation/zoo1_phase1.py",
        "milestones/scripts/modal_zoo1_sentinel_and_manifest.py",
    ]
    all_lint_targets = [
        "model_zoo/dataset_generation/zoo_factory.py",
        "dashboard/modal_app.py",
        "milestones/scripts/ci_verify.py",
        "milestones/scripts/modal_zoo0_sprint0.py",
        "milestones/scripts/modal_m4_benchmarks_and_figures.py",
        *new_zoo1_targets,
    ]
    for cmd in (
        ["ruff", "check", *new_zoo1_targets],
        [
            "ruff",
            "check",
            "--select",
            "E,F,I,W,UP,B,FURB,PLW",
            *all_lint_targets,
        ],
    ):
        ruff_proc = subprocess.run(
            cmd,
            cwd="/repo",
            capture_output=True,
            text=True,
            check=False,
        )
        if ruff_proc.returncode != 0:
            return {
                "ok": False,
                "stage": "ruff_check",
                "error": ruff_proc.stdout + "\n" + ruff_proc.stderr,
            }

    # 2. Build & verify deterministic 502-subject manifest + episode combinatorics
    manifest = build_and_verify_zoo1_manifest()

    # Double-check contrast donor background disjointness across ALL Exp #1 episodes
    subj_recipe_by_id = {
        s["subject_id"]: tuple(s["recipe"])
        for s in manifest["subjects_M13"]
    }
    for sp_k, by_arch in manifest["exp1_episodes"].items():
        for eps_list in by_arch.values():
            for ep in eps_list:
                r_src = tuple(ep["source_recipe"])
                r_tgt = tuple(ep["target_recipe"])
                r_dm = subj_recipe_by_id[ep["donor_minus_id"]]
                r_dp = subj_recipe_by_id[ep["donor_plus_id"]]
                assert r_dm not in (r_src, r_tgt), f"Overlap in {sp_k}: {ep}"
                assert r_dp not in (r_src, r_tgt), f"Overlap in {sp_k}: {ep}"
                diffs = [i for i in range(3) if r_dm[i] != r_dp[i]]
                assert len(diffs) == 1
                ax_map = {"A": 0, "B": 1, "C": 2}
                ax_i = ax_map[ep["edit_axis"]]
                assert diffs[0] == ax_i
                assert r_dm[ax_i] == ep["old_variant"]
                assert r_dp[ax_i] == ep["new_variant"]

    # 3. Generate dev sequence banks (reserving 3,072 sealed row IDs only!)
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
    )

    all_m13_triples = list(
        TRAIN_CAL_TRIPLES + DEV_WITHHELD_TRIPLES + SEALED_ZEROSHOT_TRIPLES
    )
    all_m2_recipes = sorted(
        {tuple(s["recipe"]) for s in manifest["subjects_M2"]}
    )

    dev_bank_distances = {
        "M13_12_triples": {
            b_name: compute_bank_pair_distance_summary(
                all_m13_triples, pools[b_name]
            )
            for b_name in ("P_enc", "P_ft_96", "D_eval_dev")
        },
        "M2_18_recipes": {
            b_name: compute_bank_pair_distance_summary(
                all_m2_recipes, pools[b_name]
            )
            for b_name in ("P_enc", "P_ft_96", "D_eval_dev")
        },
    }
    for fam_dict in dev_bank_distances.values():
        for b_name, summary in fam_dict.items():
            assert summary["min_pairwise_disagreement_rows"] > 0, (
                f"Zero disagreement pair found on {b_name}: {summary}"
            )

    # Verify 3-query nominal rule separator (Astra's sanity check)
    three_probes = np.array(
        [
            [8, 2, 3, 0, 0, 0, 0],
            [9, 5, 1, 0, 0, 0, 0],
            [10, 0, 2, 5, 0, 0, 1],
        ],
        dtype=np.int64,
    )
    sep_sigs = {
        str(r): evaluate_nominal_recipe(r, three_probes).tolist()
        for r in sorted(set(all_m13_triples + all_m2_recipes))
    }
    assert len({tuple(v) for v in sep_sigs.values()}) == len(sep_sigs)

    # 4. Train & qualify the 3 pre-declared train_cal sentinel subjects on L4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Expected L4 CUDA device on Modal"

    # Warm up CUDA context once so per-model timings measure true training time
    _ = torch.zeros((16, 16), device=device) @ torch.zeros((16, 16), device=device)
    torch.cuda.synchronize()

    sentinel_results: list[dict[str, Any]] = []
    for sent in SENTINEL_SUBJECTS:
        ckpt_path = (
            dev_root
            / "checkpoints"
            / "M13"
            / "train_cal"
            / f"{sent['subject_id']}.pt"
        )
        res = train_and_qualify_subject(
            subj=sent,
            u_train_by_prefix=pools["u_train_by_prefix"],
            b_qc_seqs=pools["B_qc"],
            save_path=ckpt_path,
            device=device,
            batch_size=128,
        )
        sentinel_results.append(res)

    # 5. Verify exact forward-preserving automorphisms on trained sentinels
    #    (float64 logit diff < 1e-12, float32 softmax prob diff < 1e-6,
    #     float32 relative logit diff < 1e-5)
    x_check = torch.from_numpy(
        np.concatenate([pools["P_align"], pools["P_enc"]], axis=0)
    ).long()

    def audit_automorphism(
        orig_m: torch.nn.Module, perm_m: torch.nn.Module
    ) -> dict[str, float]:
        orig_m.eval()
        perm_m.eval()
        with torch.no_grad():
            l1_f32 = orig_m(x_check)
            l2_f32 = perm_m(x_check)
            f32_abs_logit = float((l1_f32 - l2_f32).abs().max().item())
            f32_rel_logit = f32_abs_logit / max(
                1.0, float(l1_f32.abs().max().item())
            )
            p1_f32 = torch.softmax(l1_f32, dim=-1)
            p2_f32 = torch.softmax(l2_f32, dim=-1)
            f32_prob_diff = float((p1_f32 - p2_f32).abs().max().item())

            orig_64 = copy_to_double(orig_m)
            perm_64 = copy_to_double(perm_m)
            f64_abs_logit = float(
                (orig_64(x_check) - perm_64(x_check)).abs().max().item()
            )
        assert f64_abs_logit < 1e-12, f"f64 diff {f64_abs_logit} >= 1e-12"
        assert f32_prob_diff < 1e-6, f"f32 prob diff {f32_prob_diff} >= 1e-6"
        assert f32_rel_logit < 1e-5, f"f32 rel logit {f32_rel_logit} >= 1e-5"
        return {
            "f64_max_abs_logit_diff": f64_abs_logit,
            "f32_max_abs_prob_diff": f32_prob_diff,
            "f32_max_rel_logit_diff": f32_rel_logit,
            "f32_max_abs_logit_diff": f32_abs_logit,
        }

    def copy_to_double(m: torch.nn.Module) -> torch.nn.Module:
        import copy

        m64 = copy.deepcopy(m).double()
        m64.eval()
        return m64

    mlp_ckpt = (
        dev_root
        / "checkpoints"
        / "M13"
        / "train_cal"
        / f"{SENTINEL_SUBJECTS[0]['subject_id']}.pt"
    )
    mlp_orig = build_arch("tiny_mlp", 0)
    mlp_orig.load_state_dict(
        torch.load(mlp_ckpt, map_location="cpu", weights_only=True), strict=True
    )
    assert isinstance(mlp_orig, TinyMLP)
    g_perm = torch.Generator().manual_seed(777)
    p1 = torch.randperm(128, generator=g_perm)
    p2 = torch.randperm(96, generator=g_perm)
    mlp_perm = permute_tiny_mlp_automorphism(mlp_orig, p1, p2)
    mlp_auto_stats = audit_automorphism(mlp_orig, mlp_perm)

    tf_ckpt = (
        dev_root
        / "checkpoints"
        / "M13"
        / "train_cal"
        / f"{SENTINEL_SUBJECTS[2]['subject_id']}.pt"
    )
    tf_orig = build_arch("tiny_transformer", 0)
    tf_orig.load_state_dict(
        torch.load(tf_ckpt, map_location="cpu", weights_only=True), strict=True
    )
    assert isinstance(tf_orig, TinyTransformer)
    pf0 = torch.randperm(96, generator=g_perm)
    pf1 = torch.randperm(96, generator=g_perm)
    tf_perm = permute_tiny_transformer_automorphism(
        tf_orig, (True, True), (pf0, pf1)
    )
    tf_auto_stats = audit_automorphism(tf_orig, tf_perm)

    dev_vol.commit()

    # 6. Compute metered cost & 502-model projection (weighted by architecture counts!)
    # Architecture counts across all 502 models:
    # M-13 (240): 80 TinyMLP, 80 TinyGRU, 80 TinyTransformer
    # M-2 (262): 131 TinyMLP, 0 TinyGRU, 131 TinyTransformer
    # Total: 211 TinyMLP + 80 TinyGRU + 211 TinyTransformer = 502
    sec_by_arch = {r["arch_id"]: float(r["train_wall_sec"]) for r in sentinel_results}
    projected_gpu_train_sec = (
        211 * sec_by_arch["tiny_mlp"]
        + 80 * sec_by_arch["tiny_gru"]
        + 211 * sec_by_arch["tiny_transformer"]
    )
    # Add 25% container startup / volume commit overhead across 8 parallel workers
    projected_total_worker_sec = projected_gpu_train_sec * 1.25
    projected_502_usd = round(
        (projected_total_worker_sec / 3600.0) * ALL_IN_L4_USD_PER_HOUR, 4
    )

    container_elapsed_sec = round(time.perf_counter() - t_start, 3)
    prior_container_attempts_usd = 0.07
    this_sentinel_usd = round(
        max(0.01, (container_elapsed_sec / 3600.0) * ALL_IN_L4_USD_PER_HOUR), 4
    )
    sentinel_metered_usd = round(
        prior_container_attempts_usd + this_sentinel_usd, 4
    )
    total_projected_gen_with_sentinel_usd = round(
        sentinel_metered_usd + projected_502_usd, 4
    )

    qualified_count = sum(1 for r in sentinel_results if r["qualified"])
    all_pass = (qualified_count == 3) and (
        total_projected_gen_with_sentinel_usd <= 3.00
    )

    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    sentinel_report = {
        "ok": all_pass,
        "ruff_passed": True,
        "gpu_device_name": torch.cuda.get_device_name(0),
        "zero_sealed_access": {
            "sealed_volume_mounted": False,
            "p_audit_sealed_materialized": False,
            "escrow_candidate_reserve_sha256": pools[
                "escrow_candidate_reserve_sha256"
            ],
            "reserved_total_rows": pools["reserved_total_rows"],
            "u_train_post_escrow_total_rows": pools[
                "u_train_post_escrow_total_rows"
            ],
        },
        "manifest_sha256": manifest_sha256,
        "manifest_counts": manifest["counts"],
        "episode_summary": {
            "exp1_dev_per_arch": len(manifest["exp1_episodes"]["dev_val"]["tiny_mlp"]),
            "exp1_sealed_per_arch": len(
                manifest["exp1_episodes"]["sealed_test"]["tiny_mlp"]
            ),
            "exp2b_dev_tuples_per_arch": len(
                manifest["exp2b_disjoint_tuples"]["dev_val"]["tiny_mlp"]
            ),
            "exp2b_sealed_tuples_per_arch": len(
                manifest["exp2b_disjoint_tuples"]["sealed_test"]["tiny_mlp"]
            ),
            "exp3_translation_counts": manifest["exp3_translation_counts"],
        },
        "dev_bank_nominal_pair_distances": dev_bank_distances,
        "three_probe_nominal_separator_unique_recipes": len(sep_sigs),
        "relabeling_automorphism_invariance": {
            "tiny_mlp": mlp_auto_stats,
            "tiny_transformer": tf_auto_stats,
            "tolerances": {
                "f64_max_abs_logit_diff": 1e-12,
                "f32_max_abs_prob_diff": 1e-6,
                "f32_max_rel_logit_diff": 1e-5,
            },
        },
        "sentinel_attempts": 3,
        "sentinel_qualified": qualified_count,
        "sentinel_subjects": sentinel_results,
        "cost_projection": {
            "all_in_l4_rate_usd_per_hr": ALL_IN_L4_USD_PER_HOUR,
            "sentinel_container_elapsed_sec": container_elapsed_sec,
            "prior_container_attempts_usd": prior_container_attempts_usd,
            "this_sentinel_run_usd": this_sentinel_usd,
            "sentinel_cumulative_metered_usd": sentinel_metered_usd,
            "arch_counts_502": {
                "tiny_mlp": 211,
                "tiny_gru": 80,
                "tiny_transformer": 211,
            },
            "per_arch_train_sec": sec_by_arch,
            "projected_502_train_sec": round(projected_gpu_train_sec, 2),
            "projected_502_with_25pct_overhead_sec": round(
                projected_total_worker_sec, 2
            ),
            "projected_502_all_in_usd": projected_502_usd,
            "projected_total_generation_incl_sentinel_usd": (
                total_projected_gen_with_sentinel_usd
            ),
            "generation_subcap_usd": 3.00,
            "within_subcap": total_projected_gen_with_sentinel_usd <= 3.00,
        },
    }

    return {
        "ok": True,
        "sentinel_passed": all_pass,
        "manifest": manifest,
        "sentinel_report": sentinel_report,
    }


@app.local_entrypoint()
def main() -> None:
    res = run_sentinel_and_manifest.remote()
    if not res.get("ok"):
        print(f"SENTINEL / LINT FAILED at {res.get('stage')}:")
        print(res.get("error"))
        raise SystemExit(1)

    out_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    manifest_path = out_dir / "zoo1_phase1_manifest.json"
    report_path = out_dir / "zoo1_sentinel_report.json"

    manifest_path.write_text(
        json.dumps(res["manifest"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps(res["sentinel_report"], indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(res["sentinel_report"], indent=2))
    if not res["sentinel_passed"]:
        print("STOPPING AT FEASIBILITY GATE: sentinel did not pass 3/3 or <=$3.00!")
        raise SystemExit(2)
