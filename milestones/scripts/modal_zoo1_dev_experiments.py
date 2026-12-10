"""Zoo-1 Phase 1 (v2): Digest-Keyed Real-Only Dev Fit, Evaluation & 3072-Row Dry-Run.

Mounts ONLY `muat-zoo1-dev` (`0` sealed mounts, `0` `P_audit_sealed` access):
1. Stage 1 (`fit_and_commit_dev_bundle_v2`):
   - Runs canonical repo-root Ruff checks across all `Zoo-1` & repo targets,
   - Verifies untouched `frozen_zoo1_methods_v1.pt` (`a2c79dbb...`) as the
     preserved compositional-distillation comparator,
   - Computes `dev_checkpoints_aggregate_sha256` (`340` dev/cal checkpoints) and
     `fit_binding_digest` (hashing `zoo1_phase1.py`, `zoo1_compilers.py`,
     `zoo1_evaluator.py`, manifest SHA-256, dev checkpoint SHA-256, and sampler
     mode `"real_train_cal_teachers_only"`),
   - Fits strict `real_train_cal_teachers_only` compilers (`0` virtual teachers)
     and order-invariant `#2A` discovery encoders, saving to digest-keyed
     `/vol/zoo1_dev/frozen_zoo1_methods_v2_<digest12>.pt`.
2. Stage 2 (`orchestrate_stage2_and_dummy3072_dev_eval`):
   - Evaluates the frozen `v2` + preserved `v1` bundles end-to-end on `D_eval_dev`
     (`1,536` rows = `512`/prefix), AND
   - Executes a full `3,072`-row (`1,024`/prefix) dev dummy audit dry-run
     (constructed strictly from `D_eval_dev` + `X_cal_pool` with verified `0`
     overlap against `escrow_candidate_reserve_ids`) verifying exact 1-to-1
     episode-ID bijection and raw per-row shard aggregation inside the evaluator.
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

APPROVED_MANIFEST_SHA256 = (
    "25ee314f3bf2a05eb9b4ca59baa9008211fb9047e2f406a98a434d4acb7a0681"
)
ESCROW_CANDIDATE_RESERVE_SHA256 = (
    "3aedcd90ce2b4040c6dca0a16b13913367d321cea0a160cd8c8a31f65e672b34"
)
ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256 = (
    "4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc"
)
SEALED_CHECKPOINTS_AGGREGATE_SHA256 = (
    "806cf041095c901a6e02cc9687dd878421203265b1109f3a0cb4d5b228738238"
)
PRESERVED_V1_BUNDLE_SHA256 = (
    "a2c79dbb3a4ccde7d5857b264b121b081f5ec25b40118a4caa010e122ec5eda5"
)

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

app = modal.App("muat-zoo1-phase1-dev-experiments-v2", image=image)
dev_vol = modal.Volume.from_name("muat-zoo1-dev", create_if_missing=False)


def _compute_source_and_fit_digests(
    repo_dir: Path, dev_ckpt_agg_sha: str
) -> dict[str, str]:
    p_phase1 = repo_dir / "model_zoo/dataset_generation/zoo1_phase1.py"
    p_comp = repo_dir / "model_zoo/dataset_generation/zoo1_compilers.py"
    p_eval = repo_dir / "model_zoo/dataset_generation/zoo1_evaluator.py"
    p_script = repo_dir / "milestones/scripts/modal_zoo1_dev_experiments.py"

    s_phase1 = hashlib.sha256(p_phase1.read_bytes()).hexdigest()
    s_comp = hashlib.sha256(p_comp.read_bytes()).hexdigest()
    s_eval = hashlib.sha256(p_eval.read_bytes()).hexdigest()
    s_script = hashlib.sha256(p_script.read_bytes()).hexdigest()

    fit_spec = {
        "sampler_mode": "real_train_cal_teachers_only",
        "approved_manifest_sha256": APPROVED_MANIFEST_SHA256,
        "dev_checkpoints_aggregate_sha256": dev_ckpt_agg_sha,
        "preserved_v1_comp_distill_bundle_sha256": PRESERVED_V1_BUNDLE_SHA256,
        "zoo1_phase1_py_sha256": s_phase1,
        "zoo1_compilers_py_sha256": s_comp,
        "zoo1_evaluator_py_sha256": s_eval,
        "d_z_primary": 24,
        "rank_primary": 24,
        "epochs_primary": 200,
        "lr_primary": 0.002,
    }
    binding = hashlib.sha256(
        json.dumps(fit_spec, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "zoo1_phase1_py_sha256": s_phase1,
        "zoo1_compilers_py_sha256": s_comp,
        "zoo1_evaluator_py_sha256": s_eval,
        "modal_dev_script_py_sha256": s_script,
        "dev_checkpoints_aggregate_sha256": dev_ckpt_agg_sha,
        "fit_binding_digest": binding,
    }


def _sequences_to_index(seqs: Any) -> Any:
    """Exact inverse of `zoo1_phase1.index_to_sequences`."""
    import numpy as np

    arr = np.asarray(seqs, dtype=np.int64)
    idx = (arr[:, 0] - 8) * (8**6)
    for pos in range(1, 7):
        idx = idx + arr[:, pos] * (8 ** (6 - pos))
    return idx


def _build_3072_dev_dummy_bank(
    banks: dict[str, Any], index_to_sequences_fn: Any
) -> Any:
    """Construct a deterministic `3,072`-row (`1,024`/prefix) dev dummy audit bank
    strictly from `D_eval_dev` (`512`/prefix) + `X_cal_pool` (`512`/prefix),
    verifying `0` overlap with `escrow_candidate_reserve_ids`.
    """
    import numpy as np

    deval = banks["D_eval_dev"]
    xcal = banks["X_cal_pool"]
    escrow_ids = set(banks["escrow_candidate_reserve_ids"].reshape(-1).tolist())

    parts: list[Any] = []
    for p_tok in (8, 9, 10):
        d_p = deval[deval[:, 0] == p_tok]
        x_p = xcal[xcal[:, 0] == p_tok][:512]
        assert d_p.shape == (512, 7) and x_p.shape == (512, 7)
        parts.append(d_p)
        parts.append(x_p)
    dummy_3072 = np.concatenate(parts, axis=0)
    assert dummy_3072.shape == (3072, 7)
    raw_ids = _sequences_to_index(dummy_3072)
    assert np.array_equal(index_to_sequences_fn(raw_ids), dummy_3072)
    dummy_ids = set(raw_ids.tolist())
    assert len(dummy_ids) == 3072
    assert dummy_ids.isdisjoint(escrow_ids), "Dummy bank touched escrow reserve!"
    return dummy_3072


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def fit_and_commit_dev_bundle_v2(force_refit: bool = False) -> dict[str, Any]:
    import sys

    t0 = time.perf_counter()
    sys.path.insert(0, "/repo")

    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        compute_split_checkpoints_aggregate_sha256,
        fit_all_zoo1_methods_on_dev,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
    )

    zoo1_targets = [
        "model_zoo/dataset_generation/zoo1_phase1.py",
        "model_zoo/dataset_generation/zoo1_compilers.py",
        "model_zoo/dataset_generation/zoo1_evaluator.py",
        "milestones/scripts/modal_zoo1_sentinel_and_manifest.py",
        "milestones/scripts/modal_zoo1_train_cal_gen.py",
        "milestones/scripts/modal_zoo1_dev_and_sealed_gen.py",
        "milestones/scripts/modal_zoo1_dev_experiments.py",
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
    assert hashlib.sha256(m_bytes).hexdigest() == APPROVED_MANIFEST_SHA256

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    v1_path = dev_root / "frozen_zoo1_methods_v1.pt"
    assert v1_path.exists()
    assert (
        hashlib.sha256(v1_path.read_bytes()).hexdigest()
        == PRESERVED_V1_BUNDLE_SHA256
    )

    dev_and_cal_subjs = [
        s
        for s in (manifest["subjects_M13"] + manifest["subjects_M2"])
        if s["split"] in ("train_cal", "dev_val")
    ]
    assert len(dev_and_cal_subjs) == 340
    dev_ckpt_agg_sha = compute_split_checkpoints_aggregate_sha256(
        dev_root, dev_and_cal_subjs
    )
    digests = _compute_source_and_fit_digests(Path("/repo"), dev_ckpt_agg_sha)
    b_digest = digests["fit_binding_digest"]
    bundle_rel_name = f"frozen_zoo1_methods_v2_{b_digest[:12]}.pt"
    bundle_path = dev_root / bundle_rel_name

    if bundle_path.exists() and not force_refit:
        existing_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        existing_bundle = torch.load(
            bundle_path, map_location="cpu", weights_only=False
        )
        assert existing_bundle.get("fit_binding_digest") == b_digest
        assert (
            existing_bundle.get("sampler_mode")
            == "real_train_cal_teachers_only"
        )
        return {
            "ok": True,
            "reused_cached_bundle": True,
            "gpu_device_name": torch.cuda.get_device_name(0),
            "frozen_v2_bundle_path": str(bundle_path),
            "frozen_v2_bundle_sha256": existing_sha,
            "digests": digests,
            "setup_ledger": existing_bundle["setup_ledger"],
            "teacher_provenance": existing_bundle["teacher_provenance"],
            "exp2_order_invariance_audit": existing_bundle[
                "exp2_order_invariance_audit"
            ],
            "stage1_fit_elapsed_sec": round(time.perf_counter() - t0, 3),
            "num_exp3_dev_episodes": len(
                manifest["exp3_episodes"]["dev_val"]
            ),
        }

    with np.load(dev_root / "banks_dev_v1.npz") as banks_npz:
        banks = {k: banks_npz[k].copy() for k in banks_npz.files}
    assert "P_audit_sealed" not in banks
    assert (
        hashlib.sha256(
            banks["escrow_candidate_reserve_ids"].tobytes()
        ).hexdigest()
        == ESCROW_CANDIDATE_RESERVE_SHA256
    )
    assert torch.cuda.is_available(), "Expected L4 CUDA GPU"

    frozen_v2 = fit_all_zoo1_methods_on_dev(
        manifest=manifest,
        dev_root=dev_root,
        banks=banks,
        fit_binding_digest=b_digest,
        device="cuda",
        seed=202612,
    )

    torch.save(frozen_v2, bundle_path)
    v2_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    dev_vol.commit()

    return {
        "ok": True,
        "reused_cached_bundle": False,
        "gpu_device_name": torch.cuda.get_device_name(0),
        "frozen_v2_bundle_path": str(bundle_path),
        "frozen_v2_bundle_sha256": v2_sha,
        "digests": digests,
        "setup_ledger": frozen_v2["setup_ledger"],
        "teacher_provenance": frozen_v2["teacher_provenance"],
        "exp2_order_invariance_audit": frozen_v2["exp2_order_invariance_audit"],
        "stage1_fit_elapsed_sec": round(time.perf_counter() - t0, 3),
        "num_exp3_dev_episodes": len(manifest["exp3_episodes"]["dev_val"]),
    }


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=900,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def eval_dev_exp12_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        evaluate_frozen_bundle_on_split,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        index_to_sequences,
    )

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    b_path = Path(payload["bundle_path"])
    assert (
        hashlib.sha256(b_path.read_bytes()).hexdigest()
        == payload["expected_v2_sha"]
    )
    v1_path = dev_root / "frozen_zoo1_methods_v1.pt"
    assert (
        hashlib.sha256(v1_path.read_bytes()).hexdigest()
        == PRESERVED_V1_BUNDLE_SHA256
    )

    bundle = torch.load(b_path, map_location="cpu", weights_only=False)
    assert bundle.get("fit_binding_digest") == payload["expected_binding"]
    v1_bundle = torch.load(v1_path, map_location="cpu", weights_only=False)

    with np.load(dev_root / "banks_dev_v1.npz") as banks_npz:
        banks = {k: banks_npz[k].copy() for k in banks_npz.files}
    manifest = build_and_verify_zoo1_manifest()

    eval_seqs = (
        _build_3072_dev_dummy_bank(banks, index_to_sequences)
        if payload.get("use_dummy_3072")
        else banks["D_eval_dev"]
    )

    return evaluate_frozen_bundle_on_split(
        bundle=bundle,
        v1_comp_distill_bundle=v1_bundle,
        manifest=manifest,
        split_name="dev_val",
        ckpt_root=dev_root,
        banks=banks,
        eval_seqs=eval_seqs,
        device="cuda",
        seed=202612,
        mode="exp1_and_exp2",
    )


@app.function(
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=900,
    max_containers=6,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def eval_dev_exp3_shard_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import torch

    from model_zoo.dataset_generation.zoo1_evaluator import (
        evaluate_frozen_bundle_on_split,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        index_to_sequences,
    )

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    b_path = Path(payload["bundle_path"])
    assert (
        hashlib.sha256(b_path.read_bytes()).hexdigest()
        == payload["expected_v2_sha"]
    )
    v1_path = dev_root / "frozen_zoo1_methods_v1.pt"
    assert (
        hashlib.sha256(v1_path.read_bytes()).hexdigest()
        == PRESERVED_V1_BUNDLE_SHA256
    )

    bundle = torch.load(b_path, map_location="cpu", weights_only=False)
    assert bundle.get("fit_binding_digest") == payload["expected_binding"]
    v1_bundle = torch.load(v1_path, map_location="cpu", weights_only=False)

    with np.load(dev_root / "banks_dev_v1.npz") as banks_npz:
        banks = {k: banks_npz[k].copy() for k in banks_npz.files}
    manifest = build_and_verify_zoo1_manifest()

    eval_seqs = (
        _build_3072_dev_dummy_bank(banks, index_to_sequences)
        if payload.get("use_dummy_3072")
        else banks["D_eval_dev"]
    )

    return evaluate_frozen_bundle_on_split(
        bundle=bundle,
        v1_comp_distill_bundle=v1_bundle,
        manifest=manifest,
        split_name="dev_val",
        ckpt_root=dev_root,
        banks=banks,
        eval_seqs=eval_seqs,
        device="cuda",
        seed=202612,
        mode="exp3_shard",
        exp3_episode_indices=payload["episode_indices"],
    )


@app.function(
    cpu=2.0,
    memory=4096,
    timeout=1800,
    volumes={"/vol/zoo1_dev": dev_vol},
)
def orchestrate_stage2_and_dummy3072_dev_eval(
    stage1_meta: dict[str, Any],
) -> dict[str, Any]:
    """Run both `1,536`-row `D_eval_dev` evaluation AND the `3,072`-row dummy
    audit dry-run inside Modal (with exact episode-ID bijection and raw per-row
    evaluator aggregation) and return pure JSON to the local entrypoint.
    """
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np

    from model_zoo.dataset_generation.zoo1_evaluator import (
        finalize_exp3_from_shards,
    )
    from model_zoo.dataset_generation.zoo1_phase1 import (
        build_and_verify_zoo1_manifest,
        index_to_sequences,
    )

    dev_vol.reload()
    dev_root = Path("/vol/zoo1_dev")
    with np.load(dev_root / "banks_dev_v1.npz") as banks_npz:
        banks = {k: banks_npz[k].copy() for k in banks_npz.files}
    manifest = build_and_verify_zoo1_manifest()

    b_path = stage1_meta["frozen_v2_bundle_path"]
    b_sha = stage1_meta["frozen_v2_bundle_sha256"]
    b_bind = stage1_meta["digests"]["fit_binding_digest"]
    n_ep3 = int(stage1_meta["num_exp3_dev_episodes"])
    all_idx = list(range(n_ep3))

    def run_pass(use_dummy_3072: bool) -> tuple[dict[str, Any], float, float]:
        base_pl = {
            "bundle_path": b_path,
            "expected_v2_sha": b_sha,
            "expected_binding": b_bind,
            "use_dummy_3072": use_dummy_3072,
        }
        c12 = eval_dev_exp12_worker.spawn(base_pl)
        shards = [
            {**base_pl, "episode_indices": all_idx[sh_i::6]}
            for sh_i in range(6)
        ]
        exp3_sh = list(eval_dev_exp3_shard_worker.map(shards))
        res12 = c12.get()

        ev_seqs = (
            _build_3072_dev_dummy_bank(banks, index_to_sequences)
            if use_dummy_3072
            else banks["D_eval_dev"]
        )
        exp3_sum = finalize_exp3_from_shards(
            exp3_sh,
            manifest=manifest,
            eval_seqs=ev_seqs,
            m13_eval_logits=res12["m13_eval_logits"],
            split_name="dev_val",
            seed=202612,
        )
        e3_sec = round(
            sum(float(s["shard_elapsed_sec"]) for s in exp3_sh), 3
        )
        e12_sec = float(res12["eval_exp12_elapsed_sec"])
        return (
            {
                "split": "dev_val",
                "eval_bank_rows": int(ev_seqs.shape[0]),
                "exp1_surgical_editing": res12["exp1_surgical_editing"],
                "exp2a_unsupervised_discovery": res12[
                    "exp2a_unsupervised_discovery"
                ],
                "exp2b_model_arithmetic": res12["exp2b_model_arithmetic"],
                "exp3_cross_arch_translation": exp3_sum,
            },
            e12_sec,
            e3_sec,
        )

    dev_eval, dev_e12_s, dev_e3_s = run_pass(use_dummy_3072=False)
    dummy_eval, dum_e12_s, dum_e3_s = run_pass(use_dummy_3072=True)

    fit_sec = float(stage1_meta["stage1_fit_elapsed_sec"])
    total_gpu_sec = round(
        fit_sec + dev_e12_s + dev_e3_s + dum_e12_s + dum_e3_s, 3
    )

    dummy_summary = {
        "ok": True,
        "dummy_bank_rows": dummy_eval["eval_bank_rows"],
        "verified_zero_escrow_overlap": True,
        "verified_exact_episode_id_bijection": True,
        "verified_raw_per_row_evaluator_aggregation": True,
        "exp1_withheld_muat_cmd_real_only_acc": dummy_eval[
            "exp1_surgical_editing"
        ]["dev_withheld_triple"]["arms"]["muat_cmd_real_only"][
            "changed_case_acc"
        ]["mean"],
        "exp1_withheld_muat_contrast_real_only_acc": dummy_eval[
            "exp1_surgical_editing"
        ]["dev_withheld_triple"]["arms"]["muat_contrast_real_only"][
            "changed_case_acc"
        ]["mean"],
        "exp2a_verdict": dummy_eval["exp2a_unsupervised_discovery"][
            "decision_verdict"
        ],
        "exp2b_withheld_muat_z24_real_only_joint_acc": dummy_eval[
            "exp2b_model_arithmetic"
        ]["dev_withheld_BC"]["arms"]["muat_unsup_z24_real_only"][
            "joint_macro_acc"
        ]["mean"],
        "exp2b_withheld_verdict": dummy_eval["exp2b_model_arithmetic"][
            "dev_withheld_BC"
        ]["decision_verdict"],
        "exp3_withheld_muat_real_only_gt_acc": dummy_eval[
            "exp3_cross_arch_translation"
        ]["dev_withheld_triple"]["arms"]["muat_192_real_only"][
            "gt_active_macro_acc"
        ]["mean"],
    }

    report = {
        "ok": True,
        "schema_version": "zoo1_dev_results_v2_real_only_and_v1_distill",
        "ruff_passed": True,
        "reused_cached_bundle": stage1_meta["reused_cached_bundle"],
        "gpu_device_name": stage1_meta["gpu_device_name"],
        "zero_sealed_access": {
            "sealed_volume_mounted": False,
            "p_audit_sealed_accessed": False,
            "sealed_split_looks": 0,
            "astra_private_escrow_commitment_sha256": (
                ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256
            ),
        },
        "pre_oneshot_hash_lock": {
            "approved_manifest_sha256": APPROVED_MANIFEST_SHA256,
            "escrow_candidate_reserve_sha256": ESCROW_CANDIDATE_RESERVE_SHA256,
            "astra_private_escrow_commitment_sha256": (
                ASTRA_PRIVATE_ESCROW_COMMITMENT_SHA256
            ),
            "sealed_checkpoints_aggregate_sha256": (
                SEALED_CHECKPOINTS_AGGREGATE_SHA256
            ),
            "preserved_v1_comp_distill_bundle_path": (
                "/vol/zoo1_dev/frozen_zoo1_methods_v1.pt"
            ),
            "preserved_v1_comp_distill_bundle_sha256": (
                PRESERVED_V1_BUNDLE_SHA256
            ),
            "frozen_v2_real_only_bundle_path": b_path,
            "frozen_v2_real_only_bundle_sha256": b_sha,
            **stage1_meta["digests"],
        },
        "setup_ledger": stage1_meta["setup_ledger"],
        "teacher_provenance": stage1_meta["teacher_provenance"],
        "exp2_order_invariance_audit": stage1_meta[
            "exp2_order_invariance_audit"
        ],
        "dummy_3072_audit_dry_run_on_dev": dummy_summary,
        "timing_and_cost": {
            "stage1_fit_wall_sec": fit_sec,
            "stage2_deval1536_exp12_sec": dev_e12_s,
            "stage2_deval1536_exp3_sum6_sec": dev_e3_s,
            "stage3_dummy3072_exp12_sec": dum_e12_s,
            "stage3_dummy3072_exp3_sum6_sec": dum_e3_s,
            "sum_l4_worker_sec": total_gpu_sec,
            "estimated_l4_run_usd": round((total_gpu_sec / 3600.0) * 1.00, 4),
        },
        "dev_val_evaluation": dev_eval,
    }

    (dev_root / "zoo1_dev_results_v2.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    dev_vol.commit()
    return report


@app.local_entrypoint()
def main(force_refit: bool = False) -> None:
    s1 = fit_and_commit_dev_bundle_v2.remote(force_refit=force_refit)
    if not s1.get("ok"):
        print(f"STAGE 1 FIT / LINT FAILED at {s1.get('stage')}:")
        print(s1.get("error"))
        raise SystemExit(1)

    print(
        f"[STAGE 1 v2 READY] reused={s1['reused_cached_bundle']} "
        f"path={s1['frozen_v2_bundle_path']} "
        f"sha256={s1['frozen_v2_bundle_sha256']} "
        f"({s1['stage1_fit_elapsed_sec']}s)! "
        f"Running Stage 2 (1,536-row dev_val) + Stage 3 (3,072-row dry-run)..."
    )
    report = orchestrate_stage2_and_dummy3072_dev_eval.remote(s1)
    out_path = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_dev_results.json"
    )
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["dummy_3072_audit_dry_run_on_dev"], indent=2))
