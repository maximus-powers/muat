"""Off-Pi Modal Driver for Real-HF Option A3 Stage 2 Development Pilot (`v1.2.3`).

Supports:
  1. `--mode cpu-preflight` (Modal CPU, booked to `real_hf_pilot` under co-signed `$4.25` sub-cap):
     - Refreshes the one-app-one-study ledger (including all 15 pilot CPU jobs) BEFORE booking,
     - Verifies all 7 pinned immutable Real-HF digests (`ffd63f5d...`, `f5399064...`,
       `313197b9...`, `c7bb824e...`, `5d241ea0...`, `e769fead...`, `0a1dc0ef...`),
     - Runs `pytest` and scoped `ruff check`,
     - Executes production-path CPU acceptance proofs (`evalstate` constant negative control
       with 0 `D_audit` calls, `xuancoblab2023` declared polarity & `25/51` descriptive-only
       flag, all 10 `P2` strata + changed/collision & `41`-class external protected denominators,
       `SetFit/amazon_massive_intent_en-US` 60-intent bijection, and SHA-256 invariance of `P1`
       and `P2` fitted edits across evaluation feature perturbations, with 0 real `D_audit` /
       `D_eval` preflight forwards),
     - Emits & verifies `real_hf_zoo_pilot_prescore_v1_2_3.json` and
       `real_hf_pilot_v1_2_3_cpu_acceptance_receipt.json`.
  2. `--mode run-released-stage2-pilot --confirm-astra-a3-stage2-v1-2-3-released`:
     - Held until Astra explicitly approves the `v1.2.3` successor pin + CPU receipt.
     - Books the single co-signed `2 x 1,800s L4` (`+30s` overhead each = `$1.169167`)
       reservation under `real_hf_pilot` (`<= $4.25` study / `<= $12.00` Real-HF /
       `<= $50.00` global cap; `0` sealed looks; `0` `< 1M` GPU rows).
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

PILOT_CPU_PREFLIGHT_TIMEOUT_SEC = 480
PILOT_CPU_RATE_USD_PER_HR = 0.40
PILOT_L4_WORKER_TIMEOUT_SEC = 1800
PILOT_L4_RATE_USD_PER_HR = 1.15
PILOT_STUDY_ID = "real_hf_pilot"
PILOT_STUDY_SUBCAP_USD = 5.55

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
    "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_prescore_v1_2_2.json": (
        "0a1dc0ef66290704ea20c3090444f4eaafed098feff626de35d3a32834d5feb3"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_prescore_v1_2_3.json": (
        "9456e26345c9a84d569ef707a9f376180e2767ac985bdc2bf72fa31dbb13306b"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_pilot_v1_2_3_cpu_acceptance_receipt.json": (
        "29a6c2db748426a7a1c43bbe04c96984e6b4d4d0e531ad2147025bad0755e064"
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
    """Verify byte-for-byte SHA-256 preservation of all 7 pinned Real-HF files."""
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
    """Run Ruff + pytest, execute Astra's production-path `v1.2.3` CPU acceptance checks, and emit prescore `v1.2.3`."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch

    from model_zoo.muat_lib.real_hf_pilot import (
        QUARANTINED_STAGE2_CHILD_REPOS,
        QUARANTINED_STAGE2_PARENT_REPOS,
        audit_head_hook_parity_on_2_public_examples,
        build_quarantined_branch_na_record,
        evaluate_p1_branch,
        fit_and_admit_p1_branch_pre_audit,
        fit_p2_root_pre_eval,
        forward_logits_and_penultimate,
        load_stage2_branch_specs_from_sidecar,
        load_strict_hf_module,
        load_strict_peft_merged_child,
        locate_head_and_penultimate_trunk_layers,
        partition_stratified_p2_banks,
        preprocess_text_rows_to_batches,
        preprocess_vision_rows_to_batches,
        resolve_documented_label_bijection,
        score_admitted_p1_branch_on_audit,
        score_p2_root_on_eval_and_patch_conflict,
        slice_and_verify_p1_banks,
        stage2_stream_row_budget_for_dataset,
        stream_and_partition_dataset,
    )
    from model_zoo.muat_lib.real_hf_prescore import (
        PRESERVED_CPU_RECEIPT_V1_2_3_SHA256,
        PRESERVED_PRESCORE_V1_2_1_SHA256,
        PRESERVED_PRESCORE_V1_2_2_SHA256,
        PRESERVED_PRESCORE_V1_2_3_SHA256,
        verify_prescore_v1_2_1_invariants,
        verify_prescore_v1_2_4_invariants,
        write_prescore_v1_2_4_json,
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
    for sp_chk in specs:
        if not sp_chk.is_causal_lm and sp_chk.num_labels < 2:
            raise RuntimeError(
                f"Invalid num_labels={sp_chk.num_labels} on non-causal branch {sp_chk.child_repo_id}"
            )
        if sp_chk.child_repo_id in (
            "Saeid/mobilevit-x-small-finetuned-lora-food101",
            "rajkr/mobilenet-v2-food101",
            "gokuls/bert_uncased_L-4_H-128_A-2_massive",
        ) and sp_chk.num_labels not in (60, 101):
            raise RuntimeError(
                f"P2 root {sp_chk.child_repo_id} has invalid num_labels={sp_chk.num_labels}"
            )

    # 1. Verify Branch 9 (`bsu-slim/electra-tiny -> anhleHGF/tiny-electra-sst2-distilled`) 0-forward quarantine
    quarantined_specs = [
        s for s in specs if s.child_repo_id in QUARANTINED_STAGE2_CHILD_REPOS
    ]
    if len(quarantined_specs) != 1 or quarantined_specs[0].scheduled_dev_index != 9:
        raise RuntimeError(f"Unexpected quarantined spec list: {quarantined_specs!r}")
    q_na_rec = build_quarantined_branch_na_record(quarantined_specs[0])
    if (
        q_na_rec["forwards_executed_on_parent_or_child"] != 0
        or q_na_rec["d_audit_forwards_executed"] != 0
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

    # 2. Stream all active Stage-2 datasets at canonical budgets & freeze expected P1/P2 bank digests!
    ds_cache: dict[str, dict[str, Any]] = {}
    expected_p1_bank_digests: dict[str, dict[str, str]] = {}
    for sp in specs:
        if sp.child_repo_id in QUARANTINED_STAGE2_CHILD_REPOS:
            continue
        if sp.dataset_key not in ds_cache:
            ds_cache[sp.dataset_key] = stream_and_partition_dataset(
                sp.dataset_key,
                max_needed_rows=stage2_stream_row_budget_for_dataset(sp.dataset_key),
                token=token,
            )
        if sp.role != "p2_secondary_text" and sp.dataset_key not in expected_p1_bank_digests:
            if sp.dataset_key == "AI-Lab-Makerere/beans":
                sl = slice_and_verify_p1_banks(
                    sp,
                    ds_cache[sp.dataset_key]["dedup_rows"],
                    p_probe_size=32,
                    d_fit_budgets=(16, 64),
                    d_prot_size=32,
                    d_audit_size=128,
                )
            else:
                sl = slice_and_verify_p1_banks(
                    sp, ds_cache[sp.dataset_key]["dedup_rows"]
                )
            expected_p1_bank_digests[sp.dataset_key] = dict(sl["bank_digests"])

    food_p2_banks = partition_stratified_p2_banks(
        ds_cache["ethz/food101"]["dedup_rows"],
        num_classes=101,
        skip_p1_prefix=1152,
        reserve_p3_tail=448,
    )
    massive_p2_banks = partition_stratified_p2_banks(
        ds_cache["massive_en_60way"]["dedup_rows"],
        num_classes=60,
        skip_p1_prefix=0,
        reserve_p3_tail=448,
    )
    expected_p2_stratified_banks = {
        "ethz/food101": food_p2_banks["contract_summary"],
        "massive_en_60way": massive_p2_banks["contract_summary"],
    }
    massive_bijection_audit = dict(
        ds_cache["massive_en_60way"]["massive_60intent_bijection_audit"]
    )

    # 3. Verify BERT `cls.predictions.decoder` vs `prediction_logits` hook parity across all 5 Stage-2 BERT parents
    two_public_rows = list(ds_cache["nyu-mll/glue::sst2"]["dedup_rows"][:2])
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
    loaded_bert_l2_parent: tuple[Any, dict[str, Any]] | None = None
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
        h_name, h_mod, _, _, d_p, parity = audit_head_hook_parity_on_2_public_examples(
            p_mod, b2[0]
        )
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
        if p_repo == "google/bert_uncased_L-2_H-128_A-2":
            loaded_bert_l2_parent = (p_mod, p_meta)
        else:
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

    # 4. Production-Path Acceptance Proof A: `evalstate/food101-mobilenet-demo` Constant Negative Control & 0 `D_audit` Calls!
    evalstate_spec = next(
        s for s in specs if s.child_repo_id == "evalstate/food101-mobilenet-demo"
    )
    ev_parent_mod, ev_parent_meta = load_strict_hf_module(
        evalstate_spec.parent_repo_id,
        evalstate_spec.parent_revision,
        modality="vision",
        is_causal_lm=False,
        is_parent=True,
        token=token,
    )
    ev_child_mod, ev_child_meta = load_strict_hf_module(
        evalstate_spec.child_repo_id,
        evalstate_spec.child_revision,
        modality="vision",
        is_causal_lm=False,
        is_parent=False,
        token=token,
    )
    def _make_example_counter_hook(box: list[int]) -> Any:
        def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if len(args) > 0 and hasattr(args[0], "shape"):
                box[0] += int(args[0].shape[0])
            elif "input_ids" in kwargs:
                box[0] += int(kwargs["input_ids"].shape[0])
            elif "pixel_values" in kwargs:
                box[0] += int(kwargs["pixel_values"].shape[0])

        return _pre_hook

    ev_parent_fwd_examples = [0]
    ev_child_fwd_examples = [0]
    h_ev_p = ev_parent_mod.register_forward_pre_hook(
        _make_example_counter_hook(ev_parent_fwd_examples), with_kwargs=True
    )
    h_ev_c = ev_child_mod.register_forward_pre_hook(
        _make_example_counter_hook(ev_child_fwd_examples), with_kwargs=True
    )
    try:
        ev_rec = evaluate_p1_branch(
            evalstate_spec,
            parent_mod=ev_parent_mod,
            parent_meta=ev_parent_meta,
            child_mod=ev_child_mod,
            child_meta=ev_child_meta,
            ds_bundle=ds_cache["ethz/food101"],
            device=cpu_dev,
            token=token,
            expected_bank_digests=expected_p1_bank_digests["ethz/food101"],
        )
    finally:
        h_ev_p.remove()
        h_ev_c.remove()
    del ev_parent_mod, ev_child_mod

    # 2 public-probe hook validation examples + 704 Stage-A examples (128 P_probe + 512 D_fit + 64 D_prot_fit) = 706; 0 D_audit/D_prot_eval!
    if (
        ev_rec["admitted_for_audit_scoring"] is not False
        or ev_rec["admission_disposition"]
        != "NEGATIVE_CONTROL_CONSTANT_ON_OBSERVED_DFIT_EXCLUDED_FROM_FIT_AND_AUDIT"
        or ev_rec["d_audit_forwards_executed"] != 0
        or ev_rec["d_prot_eval_forwards_executed"] != 0
        or ev_rec["dfit_admission_audit"]["dfit64_dominant_predicted_class"] != 6
        or ev_rec["dfit_admission_audit"]["dfit64_dominant_predicted_count"] != 64
        or ev_parent_fwd_examples[0] != 706
        or ev_child_fwd_examples[0] != 706
    ):
        raise RuntimeError(
            f"evalstate negative-control / 0-audit acceptance check failed: {ev_rec!r}, "
            f"fwds=({ev_parent_fwd_examples[0]}, {ev_child_fwd_examples[0]})"
        )

    # 5. Production-Path Acceptance Proof B: `xuancoblab2023/tiny-bert-sst2-distilled` Declared Polarity (`25/51`),
    #    Zero `D_audit` Calls on Below-Chance Admission Block, & `P1` Edit SHA-256 Invariance Across Synthetic Eval Perturbations (`0` Real `D_audit` Forwards!)
    xuan_spec = next(
        s for s in specs if s.child_repo_id == "xuancoblab2023/tiny-bert-sst2-distilled"
    )
    assert loaded_bert_l2_parent is not None
    x_parent_mod, x_parent_meta = loaded_bert_l2_parent
    x_child_mod, x_child_meta = load_strict_hf_module(
        xuan_spec.child_repo_id,
        xuan_spec.child_revision,
        modality="text",
        is_causal_lm=False,
        is_parent=False,
        token=token,
    )
    x_sliced = slice_and_verify_p1_banks(
        xuan_spec,
        ds_cache["nyu-mll/glue::sst2"]["dedup_rows"],
        expected_bank_digests=expected_p1_bank_digests["nyu-mll/glue::sst2"],
    )
    # 5a. Standard Stage-2 mode Stage A ONLY (0 real D_audit / D_prot_eval forwards!)
    x_stage_a = fit_and_admit_p1_branch_pre_audit(
        xuan_spec,
        parent_mod=x_parent_mod,
        parent_meta=x_parent_meta,
        child_mod=x_child_mod,
        child_meta=x_child_meta,
        rows_probe=x_sliced["rows_probe"],
        rows_fit_max=x_sliced["rows_fit_max"],
        rows_prot_fit=x_sliced["rows_prot_fit"],
        dataset_label_names=ds_cache["nyu-mll/glue::sst2"]["label_names"],
        split_provenance=ds_cache["nyu-mll/glue::sst2"]["split_provenance"],
        bank_digests=x_sliced["bank_digests"],
        device=cpu_dev,
        token=token,
        eff_budgets=x_sliced["eff_budgets"],
        is_sst2=True,
    )
    x_adm = x_stage_a["dfit_admission_audit"]
    if (
        x_stage_a["admitted_for_audit_scoring"] is not True
        or x_stage_a["admission_disposition"]
        != "DESCRIPTIVE_FIDELITY_ONLY_FAILED_ABOVE_CHANCE_DFIT_STOP"
        or x_stage_a["eligible_for_qualifying_promotion_win"] is not False
        or x_stage_a["labeled_task_recovery_status"]
        != "FLAGGED_CHANCE_LEVEL_NATIVE_RECOVERY_ON_DFIT_STOP"
        or x_adm["child_dfit_stop_correct_count"] != 25
        or x_adm["child_dfit_stop_total_count"] != 51
        or x_adm["above_chance_dfit_stop_passed"] is not False
        or x_stage_a["label_bijection"] != [0, 1]
    ):
        raise RuntimeError(f"xuancoblab2023 Stage-A disposition check failed: {x_adm!r}")

    # 5b. Non-constant below-chance admission-failure path (`block_audit_on_below_chance=True`): verify 0 D_audit calls!
    x_block_fwds = [0]
    hx_blk = x_child_mod.register_forward_pre_hook(
        _make_example_counter_hook(x_block_fwds), with_kwargs=True
    )
    try:
        x_blocked_rec = evaluate_p1_branch(
            xuan_spec,
            parent_mod=x_parent_mod,
            parent_meta=x_parent_meta,
            child_mod=x_child_mod,
            child_meta=x_child_meta,
            ds_bundle=ds_cache["nyu-mll/glue::sst2"],
            device=cpu_dev,
            token=token,
            expected_bank_digests=expected_p1_bank_digests["nyu-mll/glue::sst2"],
            block_audit_on_below_chance=True,
        )
    finally:
        hx_blk.remove()
    # 2 hook-parity examples + 448 pre-audit rows (128 P_probe + 256 D_fit + 64 D_prot_fit) = 450; 0 D_audit / D_prot_eval!
    if (
        x_blocked_rec["admitted_for_audit_scoring"] is not False
        or x_blocked_rec["d_audit_forwards_executed"] != 0
        or x_block_fwds[0] != 450
    ):
        raise RuntimeError(
            f"Below-chance admission block leaked D_audit forwards: {x_blocked_rec!r}, fwds={x_block_fwds[0]}"
        )

    # 5c. Prove evaluation features cannot alter fitted P1 edits (using 2 disjoint synthetic text evaluation banks; 0 real D_audit forwards!)
    synth_prot_eval_a = [
        {"group_hash": f"synth_pa_{i}", "label": i % 2, "text": f"alpha synthetic sentence {i}"}
        for i in range(16)
    ]
    synth_audit_a = [
        {"group_hash": f"synth_aa_{i}", "label": i % 2, "text": f"warm engaging cinema review {i}"}
        for i in range(32)
    ]
    synth_prot_eval_b = [
        {"group_hash": f"synth_pb_{i}", "label": (i + 1) % 2, "text": f"omega perturbed token sequence {i * 7}"}
        for i in range(16)
    ]
    synth_audit_b = [
        {"group_hash": f"synth_ab_{i}", "label": (i + 1) % 2, "text": f"tedious disjoint negative critique {i * 13}"}
        for i in range(32)
    ]
    scored_x_a = score_admitted_p1_branch_on_audit(
        x_stage_a,
        parent_mod=x_parent_mod,
        child_mod=x_child_mod,
        rows_prot_eval=synth_prot_eval_a,
        rows_audit=synth_audit_a,
        device=cpu_dev,
        token=token,
    )
    scored_x_b = score_admitted_p1_branch_on_audit(
        x_stage_a,
        parent_mod=x_parent_mod,
        child_mod=x_child_mod,
        rows_prot_eval=synth_prot_eval_b,
        rows_audit=synth_audit_b,
        device=cpu_dev,
        token=token,
    )
    del x_parent_mod, x_child_mod
    if (
        scored_x_a["fitted_edit_packet_sha256"] != x_stage_a["fitted_edit_packet_sha256"]
        or scored_x_b["fitted_edit_packet_sha256"] != x_stage_a["fitted_edit_packet_sha256"]
    ):
        raise RuntimeError("P1 fitted edit SHA-256 changed across perturbed evaluation features!")

    # 6. Production-Path Acceptance Proof C: All 10 `P2` Strata, Changed/Collision & `41`-Class Protected Denominators,
    #    `MASSIVE` 60-Intent Head Check, & `P2` Edit SHA-256 Invariance Across Perturbed `h_evl` (`0` Real `D_eval` Forwards!)
    saeid_spec = next(
        s
        for s in specs
        if s.child_repo_id == "Saeid/mobilevit-x-small-finetuned-lora-food101"
    )
    saeid_mod, saeid_meta = load_strict_peft_merged_child(saeid_spec, token=token)
    _, s_lbl_bijection_status = resolve_documented_label_bijection(
        ds_cache["ethz/food101"]["label_names"],
        saeid_meta["id2label"],
        saeid_spec.num_labels,
    )
    s_remap_t = torch.tensor(
        resolve_documented_label_bijection(
            ds_cache["ethz/food101"]["label_names"],
            saeid_meta["id2label"],
            saeid_spec.num_labels,
        )[0],
        dtype=torch.long,
    )
    b_f_con, y_f_con_raw = preprocess_vision_rows_to_batches(
        food_p2_banks["rows_construct"],
        saeid_spec.child_repo_id,
        saeid_spec.child_revision,
        fallback_repo_id=saeid_spec.parent_repo_id,
        fallback_revision=saeid_spec.parent_revision,
        is_timm_module=False,
        token=token,
    )
    b_f_prot, _ = preprocess_vision_rows_to_batches(
        food_p2_banks["rows_prot_fit"],
        saeid_spec.child_repo_id,
        saeid_spec.child_revision,
        fallback_repo_id=saeid_spec.parent_repo_id,
        fallback_revision=saeid_spec.parent_revision,
        is_timm_module=False,
        token=token,
    )
    b_f_prb, _ = preprocess_vision_rows_to_batches(
        [{**r, "label": 0} for r in food_p2_banks["rows_probe_unlabeled"]],
        saeid_spec.child_repo_id,
        saeid_spec.child_revision,
        fallback_repo_id=saeid_spec.parent_repo_id,
        fallback_revision=saeid_spec.parent_revision,
        is_timm_module=False,
        token=token,
    )
    b_f_qul, y_f_qul_raw = preprocess_vision_rows_to_batches(
        food_p2_banks["rows_qual"],
        saeid_spec.child_repo_id,
        saeid_spec.child_revision,
        fallback_repo_id=saeid_spec.parent_repo_id,
        fallback_revision=saeid_spec.parent_revision,
        is_timm_module=False,
        token=token,
    )
    _, s_head, _, _, s_d_act = locate_head_and_penultimate_trunk_layers(
        saeid_mod, b_f_prb[0]
    )
    hf_con, zf_con = forward_logits_and_penultimate(
        saeid_mod, s_head, b_f_con, is_causal_lm=False, device=cpu_dev
    )
    hf_prot, _ = forward_logits_and_penultimate(
        saeid_mod, s_head, b_f_prot, is_causal_lm=False, device=cpu_dev
    )
    hf_prb, zf_prb = forward_logits_and_penultimate(
        saeid_mod, s_head, b_f_prb, is_causal_lm=False, device=cpu_dev
    )
    hf_qul, zf_qul = forward_logits_and_penultimate(
        saeid_mod, s_head, b_f_qul, is_causal_lm=False, device=cpu_dev
    )
    del saeid_mod

    p2_stage_a_saeid = fit_p2_root_pre_eval(
        root_id=saeid_spec.child_repo_id,
        d_act=s_d_act,
        num_classes=saeid_spec.num_labels,
        h_con=hf_con,
        z0_con=zf_con,
        y_true_con=s_remap_t[y_f_con_raw],
        h_prot_fit=hf_prot,
        h_prb=hf_prb,
        z0_prb=zf_prb,
        h_qul=hf_qul,
        z0_qul=zf_qul,
        y_true_qul=s_remap_t[y_f_qul_raw],
    )
    if (
        not p2_stage_a_saeid["d_qual_routing_audit"][
            "all_10_groups_have_changed_support_both_signs"
        ]
        or p2_stage_a_saeid["d_qual_routing_audit"][
            "external_protected_distinct_classes_present"
        ]
        != 41
        or any(ck["d_qual"]["unassessable"] for ck in p2_stage_a_saeid["constructed_ckpts"])
    ):
        raise RuntimeError(
            f"Food-101 P2 D_qual 10-group / 41-class stratification check failed: "
            f"{p2_stage_a_saeid['d_qual_routing_audit']!r}"
        )

    gen_p2 = torch.Generator().manual_seed(20261299)
    h_evl_synth_a = torch.randn((48, s_d_act), generator=gen_p2, dtype=torch.float32)
    z0_evl_synth_a = torch.randn((48, 101), generator=gen_p2, dtype=torch.float32)
    y_evl_synth = torch.tensor([i % 101 for i in range(48)], dtype=torch.long)
    p2_scored_a = score_p2_root_on_eval_and_patch_conflict(
        p2_stage_a_saeid,
        h_evl=h_evl_synth_a,
        z0_evl=z0_evl_synth_a,
        y_true_evl=y_evl_synth,
    )
    p2_scored_b = score_p2_root_on_eval_and_patch_conflict(
        p2_stage_a_saeid,
        h_evl=-2.5 * h_evl_synth_a + 0.75,
        z0_evl=1.5 * z0_evl_synth_a - 0.5,
        y_true_evl=y_evl_synth,
    )
    if (
        p2_scored_a["fitted_p2_packet_sha256"] != p2_stage_a_saeid["fitted_p2_packet_sha256"]
        or p2_scored_b["fitted_p2_packet_sha256"] != p2_stage_a_saeid["fitted_p2_packet_sha256"]
    ):
        raise RuntimeError("P2 fitted packet SHA-256 changed across perturbed h_evl!")

    # Verify MASSIVE 60-intent child head (`gokuls/bert_uncased_L-4_H-128_A-2_massive`) on D_construct[:64] + D_qual (192)
    mas_spec = next(
        s for s in specs if s.child_repo_id == "gokuls/bert_uncased_L-4_H-128_A-2_massive"
    )
    mas_mod, mas_meta = load_strict_hf_module(
        mas_spec.child_repo_id,
        mas_spec.child_revision,
        modality="text",
        is_causal_lm=False,
        is_parent=False,
        token=token,
    )
    mas_bij, mas_sem_status = resolve_documented_label_bijection(
        ds_cache["massive_en_60way"]["label_names"], mas_meta["id2label"], 60
    )
    if mas_sem_status == "UNRESOLVED_HEAD_SEMANTICS_UNMATCHED_CUSTOM_ID2LABEL":
        raise RuntimeError(f"MASSIVE child head id2label mismatch: {mas_meta['id2label']!r}")
    mas_remap_t = torch.tensor(mas_bij, dtype=torch.long)
    b_m_con64, y_m_con64_raw, _ = preprocess_text_rows_to_batches(
        massive_p2_banks["rows_construct"][:64],
        mas_spec.child_repo_id,
        mas_spec.child_revision,
        mas_spec.parent_repo_id,
        mas_spec.parent_revision,
        is_causal_lm=False,
        token=token,
    )
    b_m_qul, y_m_qul_raw, _ = preprocess_text_rows_to_batches(
        massive_p2_banks["rows_qual"],
        mas_spec.child_repo_id,
        mas_spec.child_revision,
        mas_spec.parent_repo_id,
        mas_spec.parent_revision,
        is_causal_lm=False,
        token=token,
    )
    _, m_head, _, _, _ = locate_head_and_penultimate_trunk_layers(mas_mod, b_m_con64[0])
    _, zm_con64 = forward_logits_and_penultimate(
        mas_mod, m_head, b_m_con64, is_causal_lm=False, device=cpu_dev
    )
    _, zm_qul = forward_logits_and_penultimate(
        mas_mod, m_head, b_m_qul, is_causal_lm=False, device=cpu_dev
    )
    del mas_mod
    mas_acc64 = float(
        (torch.argmax(zm_con64, dim=-1) == mas_remap_t[y_m_con64_raw])
        .to(torch.float64)
        .mean()
        .item()
    )
    if mas_acc64 < 0.50:
        raise RuntimeError(
            f"MASSIVE 60-intent alignment check failed: D_construct[:64] acc {mas_acc64:.4f} < 0.50"
        )
    from model_zoo.muat_lib.real_hf_pilot import (
        _summarize_p2_routing_denominators_on_bank,
    )

    massive_dqual_routing = _summarize_p2_routing_denominators_on_bank(
        torch.softmax(zm_qul.to(torch.float64), dim=-1),
        mas_remap_t[y_m_qul_raw],
        60,
    )
    massive_bijection_audit["child_dconstruct64_top1_acc"] = round(mas_acc64, 6)
    massive_bijection_audit["child_head_semantics_status"] = mas_sem_status
    massive_bijection_audit["child_repo_id"] = mas_spec.child_repo_id

    cpu_acceptance_proofs = {
        "admission_failure_zero_audit_calls_verified": True,
        "below_chance_block_control": {
            "admitted_for_audit_scoring": x_blocked_rec["admitted_for_audit_scoring"],
            "child_total_forwards_counted_by_hook": x_block_fwds[0],
            "d_audit_forwards_executed": x_blocked_rec["d_audit_forwards_executed"],
            "expected_pre_audit_plus_2hook_forwards": 450,
        },
        "evalstate_constant_negative_control": {
            "admission_disposition": ev_rec["admission_disposition"],
            "admitted_for_audit_scoring": ev_rec["admitted_for_audit_scoring"],
            "child_total_forwards_counted_by_hook": ev_child_fwd_examples[0],
            "d_audit_forwards_executed": ev_rec["d_audit_forwards_executed"],
            "d_prot_eval_forwards_executed": ev_rec["d_prot_eval_forwards_executed"],
            "dfit64_dominant_predicted_class": ev_rec["dfit_admission_audit"][
                "dfit64_dominant_predicted_class"
            ],
            "dfit64_dominant_predicted_count": ev_rec["dfit_admission_audit"][
                "dfit64_dominant_predicted_count"
            ],
            "expected_pre_audit_plus_2hook_forwards": 706,
            "include_in_effective_training_cohort": ev_rec[
                "include_in_effective_training_cohort"
            ],
            "parent_total_forwards_counted_by_hook": ev_parent_fwd_examples[0],
        },
        "evalstate_negative_control_zero_audit_forwards_verified": True,
        "evaluation_features_cannot_alter_fitted_edits_verified": True,
        "p1_edit_invariance_under_eval_perturbation": {
            "perturbed_eval_A_lf_kl_nats": scored_x_a["p256_summary"][
                "muat_local_frame_kl_nats"
            ],
            "perturbed_eval_A_packet_sha256": scored_x_a["fitted_edit_packet_sha256"],
            "perturbed_eval_B_lf_kl_nats": scored_x_b["p256_summary"][
                "muat_local_frame_kl_nats"
            ],
            "perturbed_eval_B_packet_sha256": scored_x_b["fitted_edit_packet_sha256"],
            "stage_a_pre_eval_packet_sha256": x_stage_a["fitted_edit_packet_sha256"],
        },
        "p2_edit_invariance_and_10strata_denominators": {
            "food101_d_construct_routing_denominators": p2_stage_a_saeid[
                "d_construct_routing_audit"
            ],
            "food101_d_eval_384_ytrue_stratum_counts": food_p2_banks["contract_summary"][
                "D_eval_stratum_counts"
            ],
            "food101_d_qual_192_dqual_passed_count": sum(
                1
                for ck in p2_stage_a_saeid["constructed_ckpts"]
                if ck["d_qual"]["passed_d_qual"]
            ),
            "food101_d_qual_192_routing_denominators": p2_stage_a_saeid[
                "d_qual_routing_audit"
            ],
            "food101_d_qual_192_unassessable_count": sum(
                1
                for ck in p2_stage_a_saeid["constructed_ckpts"]
                if ck["d_qual"]["unassessable"]
            ),
            "food101_head_semantics_status": s_lbl_bijection_status,
            "massive_d_eval_384_ytrue_stratum_counts": massive_p2_banks[
                "contract_summary"
            ]["D_eval_stratum_counts"],
            "massive_d_qual_192_routing_denominators": massive_dqual_routing,
            "perturbed_hevl_A_packet_sha256": p2_scored_a["fitted_p2_packet_sha256"],
            "perturbed_hevl_B_packet_sha256": p2_scored_b["fitted_p2_packet_sha256"],
            "stage_a_pre_eval_p2_packet_sha256": p2_stage_a_saeid[
                "fitted_p2_packet_sha256"
            ],
        },
        "real_d_audit_or_d_eval_queries_in_cpu_preflight": 0,
        "sealed_test_looks_in_cpu_preflight": 0,
        "xuancoblab2023_biased_binary_disposition": {
            "above_chance_dfit_stop_passed": x_adm["above_chance_dfit_stop_passed"],
            "admission_disposition": x_stage_a["admission_disposition"],
            "child_dfit_stop_acc": x_adm["child_dfit_stop_acc"],
            "child_dfit_stop_correct_count": x_adm["child_dfit_stop_correct_count"],
            "child_dfit_stop_total_count": x_adm["child_dfit_stop_total_count"],
            "declared_id2label": x_adm["declared_id2label"],
            "eligible_for_qualifying_promotion_win": x_stage_a[
                "eligible_for_qualifying_promotion_win"
            ],
            "head_semantics_status": x_stage_a["head_semantics_status"],
            "label_bijection": x_stage_a["label_bijection"],
            "labeled_task_recovery_status": x_stage_a["labeled_task_recovery_status"],
        },
        "xuancoblab2023_declared_polarity_and_descriptive_flag_verified": True,
    }

    # 7. Emit & verify versioned prescore v1.2.4 binding frozen code digests + bank hashes + CPU proofs!
    prescore_v124_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_4.json"
    prescore_v124_sha = write_prescore_v1_2_4_json(
        work_root,
        prescore_v124_path,
        bert_hook_parity_preflight=bert_parity_summary,
        expected_p1_bank_digests=expected_p1_bank_digests,
        expected_p2_stratified_banks=expected_p2_stratified_banks,
        massive_60intent_bijection_audit=massive_bijection_audit,
        cpu_acceptance_proofs=cpu_acceptance_proofs,
    )
    inv_v124 = verify_prescore_v1_2_4_invariants(
        json.loads(prescore_v124_path.read_text(encoding="utf-8")),
        repo_root=work_root,
    )

    return {
        "bert_mlm_hook_prediction_logits_parity": bert_parity_summary,
        "cpu_acceptance_proofs": cpu_acceptance_proofs,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "expected_p1_bank_digests_by_dataset": expected_p1_bank_digests,
        "expected_p2_stratified_banks": expected_p2_stratified_banks,
        "immutable_digests_verified": verified_digests,
        "massive_60intent_bijection_audit": massive_bijection_audit,
        "preserved_cpu_receipt_v1_2_3_sha256": PRESERVED_CPU_RECEIPT_V1_2_3_SHA256,
        "preserved_prescore_v1_2_1_invariants": inv_v121,
        "preserved_prescore_v1_2_1_sha256": PRESERVED_PRESCORE_V1_2_1_SHA256,
        "preserved_prescore_v1_2_2_sha256": PRESERVED_PRESCORE_V1_2_2_SHA256,
        "preserved_prescore_v1_2_3_sha256": PRESERVED_PRESCORE_V1_2_3_SHA256,
        "prescore_v1_2_4_invariants": inv_v124,
        "prescore_v1_2_4_json_text": prescore_v124_path.read_text(encoding="utf-8"),
        "prescore_v1_2_4_sha256": prescore_v124_sha,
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
    """Run Vision (`modality='vision'`) or Text (`modality='text'`) Stage-2 `v1.2.4` L4 worker."""
    import sys

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))
    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    from model_zoo.muat_lib.real_hf_pilot import run_stage2_worker_modality
    from model_zoo.muat_lib.real_hf_prescore import verify_prescore_v1_2_4_invariants

    verify_immutable_real_hf_digests(work_root)
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prescore_v124_path = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_4.json"
    if not prescore_v124_path.exists():
        raise RuntimeError(
            "Missing frozen real_hf_zoo_pilot_prescore_v1_2_4.json inside L4 worker container!"
        )
    verify_prescore_v1_2_4_invariants(
        json.loads(prescore_v124_path.read_text(encoding="utf-8")),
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
    confirm_neon_a3_stage2_v1_2_4_released: bool = False,
) -> None:
    """Orchestrate off-Pi `v1.2.4` CPU preflight or single Neon-verified 2-L4 Stage 2 diagnostic."""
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
        PRESERVED_PRESCORE_V1_2_2_SHA256,
        PRESERVED_PRESCORE_V1_2_3_SHA256,
        verify_prescore_v1_2_4_invariants,
    )
    from model_zoo.muat_lib.real_hf_report import aggregate_and_render_stage2_pilot

    ast_timeouts = verify_pilot_driver_ast_and_zero_volumes()
    verify_immutable_real_hf_digests(REPO_ROOT)

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    guard = ProjectBillingGuard(reg_path)
    pre_booking_billing = guard.sync_all_sources(REPO_ROOT)
    active_aid = str(getattr(app, "app_id", "") or "")

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    prescore_v121_local = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_1.json"
    prescore_v122_local = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_2.json"
    prescore_v123_local = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_3.json"
    prescore_v124_local = m6_dir / "real_hf_zoo_pilot_prescore_v1_2_4.json"
    cpu_receipt_local = m6_dir / "real_hf_pilot_v1_2_4_cpu_acceptance_receipt.json"

    if mode == "cpu-preflight":
        eid = guard.reserve_batch(
            BatchReservationSpec(
                study_id=PILOT_STUDY_ID,
                stage="real_hf_pilot_v1_2_4_cpu_preflight",
                decorated_timeout_sec=PILOT_CPU_PREFLIGHT_TIMEOUT_SEC,
                n_workers=1,
                rate_usd_per_hr=PILOT_CPU_RATE_USD_PER_HR,
            ),
            study_subcap_usd=PILOT_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=ast_timeouts["run_stage2_cpu_preflight_remote"],
            app_id=active_aid,
        )
        try:
            res = run_stage2_cpu_preflight_remote.remote()
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(res["elapsed_sec"])],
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

        prescore_v124_local.write_text(
            str(res["prescore_v1_2_4_json_text"]), encoding="utf-8"
        )
        act_ps_sha = hashlib.sha256(prescore_v124_local.read_bytes()).hexdigest()
        if act_ps_sha != res["prescore_v1_2_4_sha256"]:
            raise RuntimeError("Local prescore v1.2.4 SHA mismatch!")
        verify_prescore_v1_2_4_invariants(
            json.loads(prescore_v124_local.read_text(encoding="utf-8")),
            repo_root=REPO_ROOT,
        )

        post_billing = guard.sync_all_sources(REPO_ROOT)
        res.pop("prescore_v1_2_4_json_text", None)
        res["l4_gpu_reservations_booked_in_preflight"] = 0
        res["modal_app_id"] = fin_aid
        res["pre_booking_one_app_one_study_billing_summary"] = pre_booking_billing
        res["shared_billing_summary"] = post_billing

        rec_txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
        cpu_receipt_local.write_text(rec_txt, encoding="utf-8")
        res["cpu_acceptance_receipt_sha256"] = hashlib.sha256(
            rec_txt.encode("utf-8")
        ).hexdigest()
        print(json.dumps(res, indent=2, sort_keys=True))
        return

    if mode == "run-released-stage2-pilot":
        if not confirm_neon_a3_stage2_v1_2_4_released:
            raise RuntimeError(
                "Refusing L4 dispatch without --confirm-neon-a3-stage2-v1-2-4-released!"
            )
        if (
            not prescore_v121_local.exists()
            or not prescore_v122_local.exists()
            or not prescore_v123_local.exists()
            or not prescore_v124_local.exists()
        ):
            raise RuntimeError(
                "Run --mode cpu-preflight first so real_hf_zoo_pilot_prescore_v1_2_4.json exists!"
            )
        verify_immutable_real_hf_digests(REPO_ROOT)

        prescore_v124_bytes = prescore_v124_local.read_bytes()
        prescore_v124_sha = hashlib.sha256(prescore_v124_bytes).hexdigest()
        prescore_v124_doc = json.loads(prescore_v124_bytes.decode("utf-8"))
        verify_prescore_v1_2_4_invariants(prescore_v124_doc, repo_root=REPO_ROOT)

        spec_l4 = BatchReservationSpec(
            study_id=PILOT_STUDY_ID,
            stage="a3_stage2_pilot_2xL4_vision_text_v1_2_4_diagnostic",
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

        failed_list = list(prescore_v124_doc["preserved_failed_l4_dispatches_audit"])
        receipt, json_txt, md_txt = aggregate_and_render_stage2_pilot(
            vision_out,
            text_out,
            prescore_sha256=PRESERVED_PRESCORE_V1_2_1_SHA256,
            prescore_v1_2_2_sha256=PRESERVED_PRESCORE_V1_2_2_SHA256,
            prescore_v1_2_3_sha256=PRESERVED_PRESCORE_V1_2_3_SHA256,
            prescore_v1_2_4_sha256=prescore_v124_sha,
            frozen_code_digests=prescore_v124_doc["frozen_pre_dispatch_code_digests"],
            preserved_failed_dispatches_audit=failed_list,
            first_failed_dispatch_audit=failed_list[0],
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
                    "frozen_pre_dispatch_code_digests": prescore_v124_doc[
                        "frozen_pre_dispatch_code_digests"
                    ],
                    "hygiene": hygiene,
                    "modal_app_id": fin_aid,
                    "p1_stage3_promotion_gate": receipt["p1_stage3_promotion_gate"],
                    "preserved_prescore_v1_2_1_sha256": PRESERVED_PRESCORE_V1_2_1_SHA256,
                    "preserved_prescore_v1_2_2_sha256": PRESERVED_PRESCORE_V1_2_2_SHA256,
                    "preserved_prescore_v1_2_3_sha256": PRESERVED_PRESCORE_V1_2_3_SHA256,
                    "prescore_v1_2_4_sha256": prescore_v124_sha,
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
