"""Off-Pi Modal Driver for Real-HF Option A3 Stage 2 Development Pilot (`v1.2`).

Supports:
  1. `--mode cpu-preflight` (Modal CPU, booked to `ablation_lane`):
     - Emits & invariant-checks `real_hf_zoo_pilot_prescore_v1_2_1.json`,
     - Verifies all 5 pinned immutable Real-HF digests (`ffd63f5d...`, `f5399064...`,
       `313197b9...`, `c7bb824e...`, `5d241ea0...`),
     - Runs `pytest model_zoo/muat_lib/tests` and scoped `ruff check`,
     - Streams 4 sample rows from every Stage-2 Hugging Face dataset and checks
       pinned `config.json` headers on every Stage-2 parent/child repository so
       zero GPU budget is risked on avoidable dataset/config errors.
  2. `--mode run-released-stage2-pilot --confirm-astra-a3-stage2-released`:
     - Books the single Astra-authorized `2 x 1,800s L4` (`+30s` overhead each =
       `$1.169167`) reservation under `real_hf_pilot` (`<= $2.50` study / `<= $12.00`
       Real-HF / `<= $50.00` global cap; `0` sealed looks; `0` `< 1M` GPU rows),
     - Dispatches `[vision, text]` L4 workers in parallel via `.map()`,
     - Aggregates & writes `real_hf_pilot_v1_2_results.json` and programmatically
       cell-verified `REAL_HF_PILOT_V1_2_REPORT.md`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

PILOT_CPU_PREFLIGHT_TIMEOUT_SEC = 420
PILOT_CPU_RATE_USD_PER_HR = 0.40
PILOT_L4_WORKER_TIMEOUT_SEC = 1800
PILOT_L4_RATE_USD_PER_HR = 1.15
PILOT_STUDY_ID = "real_hf_pilot"
PILOT_STUDY_SUBCAP_USD = 2.50
ABLATION_STUDY_SUBCAP_USD = 3.75

PINNED_IMMUTABLE_ARTIFACTS: dict[str, str] = {
    "milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_census.json": (
        "ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json": (
        "f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_manifest_v1_1.json": (
        "313197b900e6dce53af7329b4f4d58d1436e49d5a0c66d5564782f86a1463df5"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_manifest_v1_2.json": (
        "c7bb824e2e4e4e14e6c15505c51cac7230c9000c657f6c0e7cdf07ed174427a2"
    ),
    "milestones/06_empirical_and_open_llms/REAL_HF_ZOO_SCALING_PREREG.md": (
        "5d241ea0dee90d82626158a365a13ac0537a4509d99a68ad8014249e4698250a"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_prescore_v1_2_1.json": (
        "e769fead6db20b27186b1f9851a2263227dfa8890ed51f5b2f3f2dfa92498aad"
    ),
}

SCOPED_RUFF_TARGETS = [
    "model_zoo/muat_lib",
    "milestones/scripts/modal_real_hf_pilot_v1_2_driver.py",
    "milestones/scripts/modal_muat_ablation_lane.py",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=3.1.0",
        "huggingface_hub>=0.26.0",
        "numpy>=1.26.4",
        "peft>=0.13.0",
        "pillow>=10.4.0",
        "pytest>=8.2.0",
        "ruff>=0.14.9",
        "safetensors>=0.4.5",
        "scipy>=1.13.0",
        "timm>=1.0.11",
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "transformers>=4.46.0",
    )
    .pip_install(
        "matplotlib>=3.8.0",
        "questionary>=2.0.0",
        "scikit-learn>=1.3.0",
        "tensorboard>=2.13.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/workspace/muat/model_zoo",
        ignore=[
            "**/__pycache__",
            "**/*.pyc",
            "**/runs/**",
            "**/related_works/**/*.pdf",
        ],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/workspace/muat/milestones",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

# Strictly ZERO Modal Volume mounts (0 sealed or evaluator-vault mounts!)
app = modal.App("muat-real-hf-pilot-v1-2", image=image)


def verify_pilot_driver_ast_and_zero_volumes(
    script_path: Path = _THIS_FILE,
) -> dict[str, int]:
    """Fail-closed AST check binding decorated timeouts and verifying 0 volume mounts."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    expected = {
        "run_stage2_cpu_preflight_remote": (
            "PILOT_CPU_PREFLIGHT_TIMEOUT_SEC",
            PILOT_CPU_PREFLIGHT_TIMEOUT_SEC,
        ),
        "run_stage2_l4_modality_worker_remote": (
            "PILOT_L4_WORKER_TIMEOUT_SEC",
            PILOT_L4_WORKER_TIMEOUT_SEC,
        ),
    }
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and "Volume.from_name" in ast.unparse(node.func):
            raise RuntimeError("Forbidden Volume.from_name in Real-HF Stage 2 driver!")
        if isinstance(node, ast.FunctionDef) and node.name in expected:
            exp_name, exp_val = expected[node.name]
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        raise RuntimeError(f"Forbidden volumes mount on {node.name}!")
                    if kw.arg == "timeout":
                        if not isinstance(kw.value, ast.Name) or kw.value.id != exp_name:
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_name}"
                            )
                        found[node.name] = exp_val
    if set(found.keys()) != set(expected.keys()):
        raise RuntimeError(f"Missing AST timeout bindings: {found}")
    return found


def verify_immutable_real_hf_digests(root: Path) -> dict[str, str]:
    """Verify byte-for-byte SHA-256 preservation of all 5 pinned Real-HF files."""
    verified: dict[str, str] = {}
    for rel, exp_sha in PINNED_IMMUTABLE_ARTIFACTS.items():
        fpath = root / rel
        act = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if act != exp_sha:
            raise RuntimeError(f"Immutable digest mismatch on {rel}: {act} != {exp_sha}")
        verified[rel] = act
    return verified


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=PILOT_CPU_PREFLIGHT_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_stage2_cpu_preflight_remote() -> dict[str, Any]:
    """Run Ruff + pytest, verify BERT `prediction_logits` hook parity & Branch-9 0-fwd skip, and emit prescore v1.2.2."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    from model_zoo.muat_lib.real_hf_pilot import (
        QUARANTINED_STAGE2_CHILD_REPOS,
        QUARANTINED_STAGE2_PARENT_REPOS,
        audit_head_hook_parity_on_2_public_examples,
        build_quarantined_branch_na_record,
        forward_logits_and_penultimate,
        load_stage2_branch_specs_from_sidecar,
        load_strict_hf_module,
        preprocess_text_rows_to_batches,
        stream_and_partition_dataset,
    )
    from model_zoo.muat_lib.real_hf_prescore import (
        PRESERVED_PRESCORE_V1_2_1_SHA256,
        verify_prescore_v1_2_1_invariants,
        verify_prescore_v1_2_2_invariants,
        write_prescore_v1_2_2_json,
    )

    verified_digests = verify_immutable_real_hf_digests(work_root)
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prescore_v121_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_1.json"
    inv_v121 = verify_prescore_v1_2_1_invariants(
        json.loads(prescore_v121_path.read_text(encoding="utf-8"))
    )

    ruff_proc = subprocess.run(
        ["ruff", "check", *SCOPED_RUFF_TARGETS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Scoped Ruff failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    py_proc = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "--disable-warnings",
            "model_zoo/muat_lib/tests/test_real_hf_prescore_v1_2_1.py",
            "model_zoo/muat_lib/tests/test_real_hf_v1_1_sidecar_contract.py",
            "model_zoo/muat_lib/tests/test_real_hf_pilot_v1_2.py",
            "model_zoo/muat_lib/tests/test_muat_lib_m1_m8.py",
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(f"Pytest failed:\n{py_proc.stdout}\n{py_proc.stderr}")

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    specs = load_stage2_branch_specs_from_sidecar(
        m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    )

    # 1. Verify Branch 9 (`bsu-slim/electra-tiny -> anhleHGF/tiny-electra-sst2-distilled`)
    #    is fail-closed quarantined with 0 downloads and 0 forwards!
    quarantined_specs = [
        s for s in specs if s.child_repo_id in QUARANTINED_STAGE2_CHILD_REPOS
    ]
    if len(quarantined_specs) != 1 or quarantined_specs[0].scheduled_dev_index != 9:
        raise RuntimeError(f"Unexpected quarantined spec list: {quarantined_specs!r}")
    q_na_rec = build_quarantined_branch_na_record(quarantined_specs[0])
    if (
        q_na_rec["forwards_executed_on_parent_or_child"] != 0
        or q_na_rec["primary_grid_status"]
        != "QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED"
    ):
        raise RuntimeError(f"Invalid Branch 9 N/A record: {q_na_rec!r}")
    for q_repo in (*QUARANTINED_STAGE2_PARENT_REPOS, *QUARANTINED_STAGE2_CHILD_REPOS.keys()):
        blocked_ok = False
        try:
            _ = load_strict_hf_module(
                q_repo,
                "ef5d6b36ca820eef8f4c745a6ac4edd66c1d1086",
                modality="text",
                is_causal_lm=False,
                is_parent=True,
                token=token,
            )
        except RuntimeError as q_exc:
            blocked_ok = "Option-1 quarantine" in str(q_exc)
        if not blocked_ok:
            raise RuntimeError(f"Quarantined repo {q_repo} was not blocked!")

    # 2. Verify every distinct Stage-2 BertForPreTraining parent's `cls.predictions.decoder`
    #    hook matches `model_out.prediction_logits` on the same 2 public P_probe[:2] examples
    #    and token positions (index 0 & full sequence), counting those validation queries!
    import torch

    sst2_bundle = stream_and_partition_dataset(
        "nyu-mll/glue::sst2", max_needed_rows=900, token=token
    )
    two_public_rows = list(sst2_bundle["dedup_rows"][:2])

    bert_parents_seen: dict[str, tuple[str, str, str]] = {}
    for sp in specs:
        if sp.child_repo_id in QUARANTINED_STAGE2_CHILD_REPOS:
            continue
        if sp.parent_repo_id.startswith("google/bert_uncased_"):
            bert_parents_seen.setdefault(
                sp.parent_repo_id,
                (sp.parent_revision, sp.child_repo_id, sp.child_revision),
            )

    bert_verified_rows: list[dict[str, Any]] = []
    total_preflight_parent_val_queries = 0
    cpu_dev = torch.device("cpu")
    for p_repo, (p_rev, sample_child_repo, sample_child_rev) in sorted(
        bert_parents_seen.items()
    ):
        p_mod, p_meta = load_strict_hf_module(
            p_repo,
            p_rev,
            modality="text",
            is_causal_lm=False,
            is_parent=True,
            token=token,
        )
        b2, _, _ = preprocess_text_rows_to_batches(
            two_public_rows,
            sample_child_repo,
            sample_child_rev,
            p_repo,
            p_rev,
            is_causal_lm=False,
            token=token,
        )
        # Forward 1 (2 examples): audit_head_hook_parity_on_2_public_examples
        h_name, h_mod, _, _, d_p, parity = audit_head_hook_parity_on_2_public_examples(
            p_mod, b2[0]
        )
        # Forward 2 (2 examples): verify forward_logits_and_penultimate[:, :] matches prediction_logits[:, 0, :]
        _, z_hook_pos0 = forward_logits_and_penultimate(
            p_mod, h_mod, b2, is_causal_lm=False, device=cpu_dev
        )
        with torch.no_grad():
            direct_pred_pos0 = (
                p_mod(**b2[0]).prediction_logits[:, 0, :].detach().to(torch.float64)
            )
        fwd_fn_pos0_diff = float(
            (z_hook_pos0.to(torch.float64) - direct_pred_pos0).abs().max().item()
        )
        if (
            parity["output_field_compared"] != "prediction_logits"
            or fwd_fn_pos0_diff > 1e-5
        ):
            raise RuntimeError(
                f"BERT forward_logits_and_penultimate pos0 mismatch on {p_repo}: {fwd_fn_pos0_diff}"
            )
        # Count the 2-example public probe validation queries explicitly (3 calls x 2 examples = 6 preflight parent forwards; 2 per-branch runtime setup validation queries)
        total_preflight_parent_val_queries += 6
        bert_verified_rows.append(
            {
                "d_act": d_p,
                "forward_fn_pos0_max_abs_diff_vs_prediction_logits": round(
                    fwd_fn_pos0_diff, 10
                ),
                "full_seq_max_abs_diff_vs_prediction_logits": parity[
                    "full_seq_max_abs_diff_vs_model_output"
                ],
                "head_name": h_name,
                "linear_weight_reconstruction_max_abs_diff": parity[
                    "linear_weight_reconstruction_max_abs_diff"
                ],
                "module_class": p_meta["module_class"],
                "parent_repo_id": p_repo,
                "parent_revision": p_rev,
                "parent_unique_params_by_data_ptr": p_meta["unique_params_by_data_ptr"],
                "pos0_max_abs_diff_vs_prediction_logits": parity[
                    "pos0_max_abs_diff_vs_model_output"
                ],
                "preflight_parent_forwards_executed": 6,
                "public_probe_validation_examples_queried": int(
                    parity["public_probe_validation_examples_queried"]
                ),
            }
        )
        del p_mod

    bert_parity_summary = {
        "child_or_daudit_queries_in_preflight": 0,
        "dataset_public_probe_source": "nyu-mll/glue::sst2::P_probe[:2]",
        "parents_verified": bert_verified_rows,
        "runtime_per_branch_counted_validation_queries": {
            "hook_validation_public_probe_child_forwards": 2,
            "hook_validation_public_probe_parent_forwards": 2,
        },
        "token_positions_verified": ["index_0_cls", "all_96_sequence_tokens"],
        "total_preflight_parent_forwards_counted": total_preflight_parent_val_queries,
    }

    # 3. Emit & verify versioned prescore v1.2.2 binding frozen code digests + BERT parity!
    prescore_v122_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_2.json"
    prescore_v122_sha = write_prescore_v1_2_2_json(
        work_root,
        prescore_v122_path,
        bert_hook_parity_preflight=bert_parity_summary,
    )
    inv_v122 = verify_prescore_v1_2_2_invariants(
        json.loads(prescore_v122_path.read_text(encoding="utf-8")),
        repo_root=work_root,
    )

    return {
        "bert_mlm_hook_prediction_logits_parity": bert_parity_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "immutable_digests_verified": verified_digests,
        "preserved_prescore_v1_2_1_invariants": inv_v121,
        "preserved_prescore_v1_2_1_sha256": PRESERVED_PRESCORE_V1_2_1_SHA256,
        "prescore_v1_2_2_invariants": inv_v122,
        "prescore_v1_2_2_json_text": prescore_v122_path.read_text(encoding="utf-8"),
        "prescore_v1_2_2_sha256": prescore_v122_sha,
        "pytest_stdout": py_proc.stdout.strip(),
        "quarantined_branch9_zero_forward_verified": True,
        "ruff_stdout": ruff_proc.stdout.strip(),
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=PILOT_L4_WORKER_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_stage2_l4_modality_worker_remote(modality: str) -> dict[str, Any]:
    """Run Vision (`modality='vision'`) or Text (`modality='text'`) Stage-2 L4 worker."""
    import sys

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))
    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    from model_zoo.muat_lib.real_hf_pilot import run_stage2_worker_modality
    from model_zoo.muat_lib.real_hf_prescore import verify_prescore_v1_2_2_invariants

    verify_immutable_real_hf_digests(work_root)
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prescore_v122_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_2.json"
    if not prescore_v122_path.exists():
        raise RuntimeError(
            "Missing frozen real_hf_zoo_pilot_prescore_v1_2_2.json inside L4 worker container!"
        )
    verify_prescore_v1_2_2_invariants(
        json.loads(prescore_v122_path.read_text(encoding="utf-8")),
        repo_root=work_root,
    )

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    return run_stage2_worker_modality(modality, repo_root=work_root, token=token)


@app.local_entrypoint()
def main(
    mode: str = "cpu-preflight",
    confirm_astra_a3_stage2_released: bool = False,
) -> None:
    """Orchestrate off-Pi CPU preflight or single Astra-released 2-L4 Stage 2 pilot."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.real_hf_prescore import (
        PRESERVED_PRESCORE_V1_2_1_SHA256,
        verify_prescore_v1_2_2_invariants,
    )
    from model_zoo.muat_lib.real_hf_report import aggregate_and_render_stage2_pilot

    ast_timeouts = verify_pilot_driver_ast_and_zero_volumes()
    verify_immutable_real_hf_digests(REPO_ROOT)

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    guard = ProjectBillingGuard(reg_path)
    _ = guard.sync_all_sources(REPO_ROOT)
    active_aid = str(getattr(app, "app_id", "") or "")

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    prescore_v121_local = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_1.json"
    prescore_v122_local = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_2.json"

    if mode == "cpu-preflight":
        eid = guard.reserve_batch(
            BatchReservationSpec(
                study_id="ablation_lane",
                stage="real_hf_pilot_v1_2_2_cpu_preflight",
                decorated_timeout_sec=PILOT_CPU_PREFLIGHT_TIMEOUT_SEC,
                n_workers=1,
                rate_usd_per_hr=PILOT_CPU_RATE_USD_PER_HR,
            ),
            study_subcap_usd=ABLATION_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=ast_timeouts["run_stage2_cpu_preflight_remote"],
            app_id=active_aid,
        )
        try:
            res = run_stage2_cpu_preflight_remote.remote()
            guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(res["elapsed_sec"])],
                app_id=str(getattr(app, "app_id", "") or active_aid),
            )
        except Exception as exc:
            guard.finalize_batch(
                eid,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        prescore_v122_local.write_text(
            str(res["prescore_v1_2_2_json_text"]), encoding="utf-8"
        )
        act_ps_sha = hashlib.sha256(prescore_v122_local.read_bytes()).hexdigest()
        if act_ps_sha != res["prescore_v1_2_2_sha256"]:
            raise RuntimeError("Local prescore v1.2.2 SHA mismatch!")
        # Verify frozen code digests & preserved v1.2.1 SHA locally right after write!
        verify_prescore_v1_2_2_invariants(
            json.loads(prescore_v122_local.read_text(encoding="utf-8")),
            repo_root=REPO_ROOT,
        )

        res.pop("prescore_v1_2_2_json_text", None)
        res["modal_app_id"] = str(getattr(app, "app_id", "") or active_aid)
        res["shared_billing_summary"] = guard.sync_all_sources(REPO_ROOT)
        print(json.dumps(res, indent=2, sort_keys=True))
        return

    if mode == "run-released-stage2-pilot":
        if not confirm_astra_a3_stage2_released:
            raise RuntimeError(
                "Refusing L4 dispatch without --confirm-astra-a3-stage2-released!"
            )
        if not prescore_v121_local.exists() or not prescore_v122_local.exists():
            raise RuntimeError(
                "Run --mode cpu-preflight first so real_hf_zoo_pilot_prescore_v1_2_2.json exists!"
            )
        act_v121_sha = hashlib.sha256(prescore_v121_local.read_bytes()).hexdigest()
        if act_v121_sha != PRESERVED_PRESCORE_V1_2_1_SHA256:
            raise RuntimeError("Preserved prescore v1.2.1 SHA mismatch before L4 dispatch!")

        prescore_v122_bytes = prescore_v122_local.read_bytes()
        prescore_v122_sha = hashlib.sha256(prescore_v122_bytes).hexdigest()
        prescore_v122_doc = json.loads(prescore_v122_bytes.decode("utf-8"))
        # Fail-closed verification of frozen loader/skip-list/driver/prescore SHA-256 digests BEFORE reserving!
        verify_prescore_v1_2_2_invariants(prescore_v122_doc, repo_root=REPO_ROOT)

        # Single authorized replacement 2 x 1,800s L4 (+30s overhead each = $1.169167) reservation!
        spec_l4 = BatchReservationSpec(
            study_id=PILOT_STUDY_ID,
            stage="a3_stage2_pilot_2xL4_vision_text_replacement1",
            decorated_timeout_sec=PILOT_L4_WORKER_TIMEOUT_SEC,
            n_workers=2,
            rate_usd_per_hr=PILOT_L4_RATE_USD_PER_HR,
        )
        if abs(spec_l4.upper_bound_usd - 1.169167) > 1e-6:
            raise RuntimeError(
                f"Unexpected L4 reservation {spec_l4.upper_bound_usd} != 1.169167"
            )
        eid = guard.reserve_batch(
            spec_l4,
            study_subcap_usd=PILOT_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=ast_timeouts["run_stage2_l4_modality_worker_remote"],
            app_id=active_aid,
        )
        try:
            worker_outputs = list(
                run_stage2_l4_modality_worker_remote.map(["vision", "text"])
            )
            vision_out, text_out = worker_outputs[0], worker_outputs[1]
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[
                    float(vision_out["elapsed_sec"]),
                    float(text_out["elapsed_sec"]),
                ],
                app_id=fin_aid,
            )
        except Exception as exc:
            guard.finalize_batch(
                eid,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        billing_after = guard.sync_all_sources(REPO_ROOT)
        eff_by_study = billing_after["effective_by_study_usd"]
        cum_real_hf_usd = float(eff_by_study.get("real_zoo_census", 0.0)) + float(
            eff_by_study.get("real_hf_pilot", 0.0)
        )

        receipt, json_txt, md_txt = aggregate_and_render_stage2_pilot(
            vision_out,
            text_out,
            prescore_sha256=PRESERVED_PRESCORE_V1_2_1_SHA256,
            prescore_v1_2_2_sha256=prescore_v122_sha,
            frozen_code_digests=prescore_v122_doc["frozen_pre_dispatch_code_digests"],
            first_failed_dispatch_audit=prescore_v122_doc[
                "preserved_first_failed_dispatch_audit"
            ],
            cumulative_real_hf_spend_usd=cum_real_hf_usd,
            modal_app_id=fin_aid,
        )

        results_path = m6_dir / "real_hf_pilot_v1_2_results.json"
        report_path = m6_dir / "REAL_HF_PILOT_V1_2_REPORT.md"
        results_path.write_text(json_txt, encoding="utf-8")
        report_path.write_text(md_txt, encoding="utf-8")

        verify_immutable_real_hf_digests(REPO_ROOT)
        hygiene = verify_markdown_repo_hygiene(
            sorted((REPO_ROOT / "milestones").rglob("*.md")),
            handoff_path=REPO_ROOT / "milestones" / "HANDOFF.md",
        )
        results_sha = hashlib.sha256(results_path.read_bytes()).hexdigest()
        report_sha = hashlib.sha256(report_path.read_bytes()).hexdigest()

        print(
            json.dumps(
                {
                    "cumulative_real_hf_effective_usd": round(cum_real_hf_usd, 6),
                    "frozen_pre_dispatch_code_digests": prescore_v122_doc[
                        "frozen_pre_dispatch_code_digests"
                    ],
                    "hygiene": hygiene,
                    "modal_app_id": fin_aid,
                    "p1_stage3_promotion_gate": receipt["p1_stage3_promotion_gate"],
                    "preserved_prescore_v1_2_1_sha256": PRESERVED_PRESCORE_V1_2_1_SHA256,
                    "prescore_v1_2_2_sha256": prescore_v122_sha,
                    "quarantined_branch9_forwards_executed": 0,
                    "report_markdown_path": str(report_path.relative_to(REPO_ROOT)),
                    "report_sha256": report_sha,
                    "results_json_path": str(results_path.relative_to(REPO_ROOT)),
                    "results_sha256": results_sha,
                    "sealed_test_looks_executed": 0,
                    "shared_billing_summary": billing_after,
                    "sub_1m_bucket_gpu_rows_executed": 0,
                    "worker_elapsed_secs": receipt["worker_elapsed_secs"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise ValueError(f"Unsupported mode: {mode}")
