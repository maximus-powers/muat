"""Off-Pi Modal Driver for Lane-B Multi-Scale `B = 1..10` Complexity Sweep (`<= 34K`, `1M-5M`, `5M-10M`).

Enforces strict `agents.zeno` off-Pi compute isolation, zero Modal Volume mounts, and
pre-GPU falsifier discipline:
  1. `--mode cpu-preflight` (Modal CPU ONLY, `cpu=4.0`, `timeout=420`, `rate=$0.40/hr`,
     worst-case reservation `$0.050000 < $0.10`, ZERO GPU dispatches):
     - Runs `ruff check` on all new Lane-B files,
     - Runs `pytest` on `model_zoo/muat_lib/tests/test_multiscale_b10_sweep.py`,
     - Runs `verify_markdown_repo_hygiene` (`0` `file:///` links) on
       `MULTISCALE_B10_COMPLEXITY_PREREG.md`,
     - Verifies Scale-1 `Scale1ControlledTransformer101` (`33,917 <= 34,000` unique
       params including `101`-class head; `s1_gru_35k` `35,608 > 34,000` excluded)
       end-to-end through base training (`> 95%` 101-class accuracy), Phase A, and
       Phase B across all `50` combinations (`B in {1, 2, 4, 6, 8, 10}`), proving
       `fitted_packet_sha256` invariance under perturbed `D_eval_dev`, `UNASSESSABLE`
       missing-group rejection, `0%` unedited identity changed-case agreement, and
       all 4 Principle-7 readouts,
     - Verifies `strict=True` loading, `unique_params_by_data_ptr`, hook parity, and
       documented label bijections (including `SetFit/amazon_massive_intent_en-US`
       `60`-intent bijection + `D_construct[:64]` alignment check) on all `5` pinned
       `5M-10M` Real-HF roots and `3` `1M-5M` alignment roots with `0` `D_eval_dev`
       and `0` `sealed_test` queries,
     - Emits `multiscale_b10_complexity_manifest_v1.json` and
       `multiscale_b10_cpu_falsifier_receipt_v1.json`.
  2. `--mode run-lane-b-gpu-sweep --confirm-neon-lane-b-spec-approved`:
     - Hard-locked (`default=False`) until an independent fresh-context
       `gemini-4-neon` verifier audits the frozen spec and CPU falsifier receipt.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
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

LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC = 420
LANE_B_CPU_RATE_USD_PER_HR = 0.40
LANE_B_L4_WORKER_TIMEOUT_SEC = 1800
LANE_B_L4_RATE_USD_PER_HR = 1.15
LANE_B_STUDY_ID = "lane_b_b10_multiscale"
LANE_B_STUDY_SUBCAP_USD = 2.50

PINNED_UPSTREAM_IMMUTABLE_ARTIFACTS: dict[str, str] = {
    "milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_census.json": (
        "ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json": (
        "f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f"
    ),
    "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_prescore_v1_2_3.json": (
        "9456e26345c9a84d569ef707a9f376180e2767ac985bdc2bf72fa31dbb13306b"
    ),
}

LANE_B_OWNED_CODE_RELPATHS: tuple[str, ...] = (
    "model_zoo/muat_lib/multiscale_b10_sweep.py",
    "model_zoo/muat_lib/tests/test_multiscale_b10_sweep.py",
    "milestones/scripts/modal_lane_b_multiscale_b10.py",
)

PREREG_MD_RELPATH = (
    "milestones/06_empirical_and_open_llms/MULTISCALE_B10_COMPLEXITY_PREREG.md"
)
MANIFEST_V1_RELPATH = (
    "milestones/06_empirical_and_open_llms/multiscale_b10_complexity_manifest_v1.json"
)
CPU_RECEIPT_V1_RELPATH = (
    "milestones/06_empirical_and_open_llms/multiscale_b10_cpu_falsifier_receipt_v1.json"
)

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
        ignore=["**/__pycache__", "**/*.pyc", "**/.lake/**"],
    )
)

# Strictly ZERO Modal Volume mounts (0 sealed or evaluator-vault mounts!)
app = modal.App("muat-lane-b-multiscale-b10", image=image)


def verify_lane_b_driver_ast_and_zero_volumes(
    script_path: Path = _THIS_FILE,
) -> dict[str, int]:
    """Fail-closed AST audit verifying decorated timeouts and zero Modal Volume mounts."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    expected = {
        "run_lane_b_cpu_preflight_remote": (
            "LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC",
            LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
        ),
        "run_lane_b_neon_approved_l4_worker_remote": (
            "LANE_B_L4_WORKER_TIMEOUT_SEC",
            LANE_B_L4_WORKER_TIMEOUT_SEC,
        ),
    }
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_txt = ast.unparse(node.func)
            if fn_txt.endswith("Volume.from_name") or fn_txt == "Volume":
                raise RuntimeError("Forbidden Modal Volume usage in Lane-B driver!")
        if isinstance(node, ast.FunctionDef) and node.name in expected:
            exp_name, exp_val = expected[node.name]
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        raise RuntimeError(f"Forbidden volumes mount on {node.name}!")
                    if (
                        node.name == "run_lane_b_cpu_preflight_remote"
                        and kw.arg == "gpu"
                    ):
                        raise RuntimeError(
                            "CPU preflight worker must NEVER attach a GPU!"
                        )
                    if kw.arg == "timeout":
                        if (
                            not isinstance(kw.value, ast.Name)
                            or kw.value.id != exp_name
                        ):
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_name}"
                            )
                        found[node.name] = exp_val
    if set(found.keys()) != set(expected.keys()):
        raise RuntimeError(f"Missing AST timeout bindings: {found}")
    return found


def verify_upstream_immutable_digests(root: Path) -> dict[str, str]:
    """Verify byte-for-byte SHA-256 preservation of bound Real-HF census/sidecar/prescore files."""
    out: dict[str, str] = {}
    for rel, exp_sha in PINNED_UPSTREAM_IMMUTABLE_ARTIFACTS.items():
        fpath = root / rel
        act = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if act != exp_sha:
            raise RuntimeError(f"Immutable digest mismatch on {rel}: {act} != {exp_sha}")
        out[rel] = act
    return out


def compute_lane_b_code_digests(root: Path) -> dict[str, str]:
    """Compute SHA-256 digests of the 3 owned Lane-B Python files."""
    return {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in LANE_B_OWNED_CODE_RELPATHS
    }


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_b_cpu_preflight_remote() -> dict[str, Any]:
    """Execute Ruff, pytest, Markdown hygiene, Scale-1 end-to-end CPU micro-run, & Scale-2/3 `strict=True` verification."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import datasets
    import torch

    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.multiscale_b10_sweep import (
        audit_scale1_architecture_and_exclusions,
        build_multiscale_b10_manifest_v1,
        build_scale1_patch_conflict_sequences,
        fit_multiscale_b10_phase_a,
        generate_scale1_synthetic_101class_dataset,
        load_lane_b_subject_specs_from_sidecar,
        score_multiscale_b10_phase_b,
        train_scale1_controlled_anchor_w0,
        verify_pre_forward_p2_bank_isolation,
        verify_real_hf_subject_on_cpu_zero_eval,
    )
    from model_zoo.muat_lib.real_hf_pilot import (
        audit_head_hook_parity_on_2_public_examples,
        partition_stratified_p2_banks,
        stream_and_partition_dataset,
    )

    upstream_digests = verify_upstream_immutable_digests(work_root)
    code_digests = compute_lane_b_code_digests(work_root)
    prereg_path = work_root / PREREG_MD_RELPATH
    if not prereg_path.exists():
        raise FileNotFoundError(f"Missing preregistration Markdown: {prereg_path}")
    hygiene_audit = verify_markdown_repo_hygiene([prereg_path])
    prereg_sha256 = hashlib.sha256(prereg_path.read_bytes()).hexdigest()

    # 1. Run scoped Ruff lint check across all new Lane-B Python files
    ruff_proc = subprocess.run(
        ["ruff", "check", *LANE_B_OWNED_CODE_RELPATHS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Ruff check failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    # 2. Run pytest on Lane-B unit tests & <1s deterministic falsifiers
    py_proc = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "--disable-warnings",
            "model_zoo/muat_lib/tests/test_multiscale_b10_sweep.py",
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(f"Pytest failed:\n{py_proc.stdout}\n{py_proc.stderr}")

    # 3. Scale 1 (`<= 34,000` Transformer anchor): storage audit, synthetic 101-class base training,
    #    and full Phase-A + Phase-B end-to-end execution across all 50 `B in {1, 2, 4, 6, 8, 10}` combinations!
    scale1_arch_audit = audit_scale1_architecture_and_exclusions()
    scale1_ds = generate_scale1_synthetic_101class_dataset(
        base_train_per_class=108,
        p2_pool_per_class=36,
    )
    s1_p2_banks = scale1_ds["p2_banks"]
    s1_bank_isolation = verify_pre_forward_p2_bank_isolation(
        s1_p2_banks,
        num_classes=101,
        expected_bank_digests=s1_p2_banks["contract_summary"]["bank_digests"],
    )

    w0_anchor, w0_train_audit = train_scale1_controlled_anchor_w0(
        scale1_ds["base_train_rows"],
        val_check_rows=s1_p2_banks["rows_qual"],
        epochs=68,
        batch_size=384,
        lr=5.5e-3,
        min_required_acc=0.95,
    )

    x_prb_2 = torch.tensor(
        [list(r["input_ids"]) for r in s1_p2_banks["rows_probe_unlabeled"][:2]],
        dtype=torch.long,
    )
    s1_head_name, _s1_head_mod, _, _, s1_d_act, s1_hook_parity = (
        audit_head_hook_parity_on_2_public_examples(w0_anchor, x_prb_2)
    )

    def _forward_scale1_bank(
        rows: list[dict[str, Any]], *, labeled: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not labeled and any("label" in r for r in rows):
            raise RuntimeError("Scale-1 unlabeled bank contains ground-truth label!")
        x_t = torch.tensor(
            [list(r["input_ids"]) for r in rows], dtype=torch.long
        )
        with torch.no_grad():
            h_t = w0_anchor.forward_penultimate(x_t).detach().to(torch.float32)
            z_t = w0_anchor.head(h_t).detach().to(torch.float32)
        y_t = (
            torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
            if labeled
            else None
        )
        return h_t, z_t, y_t

    h_con, z0_con, y_con = _forward_scale1_bank(
        s1_p2_banks["rows_construct"], labeled=True
    )
    h_prot, _, _ = _forward_scale1_bank(s1_p2_banks["rows_prot_fit"], labeled=True)
    h_prb, z0_prb, _ = _forward_scale1_bank(
        s1_p2_banks["rows_probe_unlabeled"], labeled=False
    )
    h_qul, z0_qul, y_qul = _forward_scale1_bank(s1_p2_banks["rows_qual"], labeled=True)
    assert y_con is not None and y_qul is not None

    s1_phase_a = fit_multiscale_b10_phase_a(
        subject_id="scale1_tf_34k_101way",
        scale_rung="Scale_1_LE_34K_Controlled_Anchor",
        d_act=s1_d_act,
        num_classes=101,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=y_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul,
        z0_qul=z0_qul,
        y_true_qul=y_qul,
    )
    s1_pre_eval_sha = str(s1_phase_a["fitted_packet_sha256"])

    h_evl, z0_evl, y_evl = _forward_scale1_bank(s1_p2_banks["rows_eval"], labeled=True)
    assert y_evl is not None
    x_conf, conf_pair_meta = build_scale1_patch_conflict_sequences(
        s1_p2_banks["rows_patch_parents"]
    )
    with torch.no_grad():
        h_conf = w0_anchor.forward_penultimate(x_conf).detach().to(torch.float32)
        z0_conf = w0_anchor.head(h_conf).detach().to(torch.float32)

    s1_phase_b_real = score_multiscale_b10_phase_b(
        s1_phase_a,
        h_evl=h_evl,
        z0_evl=z0_evl,
        y_true_evl=y_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )

    # Falsifier A: Perturb `D_eval_dev` features two distinct ways and assert `fitted_packet_sha256` invariance!
    gen_p = torch.Generator().manual_seed(20261299)
    h_evl_pert_1 = h_evl + 0.75 * torch.randn(
        h_evl.shape, generator=gen_p, dtype=torch.float32
    )
    with torch.no_grad():
        z0_evl_pert_1 = w0_anchor.head(h_evl_pert_1).detach().to(torch.float32)
    s1_phase_b_pert_1 = score_multiscale_b10_phase_b(
        s1_phase_a,
        h_evl=h_evl_pert_1,
        z0_evl=z0_evl_pert_1,
        y_true_evl=y_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )

    h_evl_pert_2 = torch.flip(h_evl, dims=[0]) * -0.50
    with torch.no_grad():
        z0_evl_pert_2 = w0_anchor.head(h_evl_pert_2).detach().to(torch.float32)
    s1_phase_b_pert_2 = score_multiscale_b10_phase_b(
        s1_phase_a,
        h_evl=h_evl_pert_2,
        z0_evl=z0_evl_pert_2,
        y_true_evl=y_evl,
        h_conf=h_conf,
        z0_conf=z0_conf,
    )
    if not (
        s1_pre_eval_sha
        == s1_phase_b_real["fitted_packet_sha256"]
        == s1_phase_b_pert_1["fitted_packet_sha256"]
        == s1_phase_b_pert_2["fitted_packet_sha256"]
    ):
        raise RuntimeError("Scale-1 Phase-A fitted_packet_sha256 mutated under D_eval_dev perturbation!")

    # Falsifier B: Ablate active group `g = 4` from `D_qual` and verify `UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP`
    keep_no_g4 = [i for i, yv in enumerate(y_qul.tolist()) if not (24 <= int(yv) < 30)]
    s1_phase_a_missing_g4 = fit_multiscale_b10_phase_a(
        subject_id="scale1_tf_34k_missing_g4_falsifier",
        scale_rung="Scale_1_LE_34K_Controlled_Anchor",
        d_act=s1_d_act,
        num_classes=101,
        h_con=h_con,
        z0_con=z0_con,
        y_true_con=y_con,
        h_prot_fit=h_prot,
        h_prb=h_prb,
        z0_prb=z0_prb,
        h_qul=h_qul[keep_no_g4],
        z0_qul=z0_qul[keep_no_g4],
        y_true_qul=y_qul[keep_no_g4],
    )
    req_g4 = [
        c for c in s1_phase_a_missing_g4["constructed_ckpts"] if 4 in c["active_groups"]
    ]
    non_g4 = [
        c
        for c in s1_phase_a_missing_g4["constructed_ckpts"]
        if 4 not in c["active_groups"]
    ]
    if not req_g4 or not all(
        c["d_qual"]["d_qual_status"] == "UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP"
        and c["d_qual"]["unassessable"] is True
        and c["d_qual"]["passed_d_qual"] is False
        for c in req_g4
    ):
        raise RuntimeError("UNASSESSABLE missing-group rejection falsifier failed!")

    # 4. Scale 2 (`1M-5M`) & Scale 3 (`5M-10M`) Real-HF strict=True CPU verification (`0` D_eval_dev / `0` sealed_test queries!)
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    sidecar_path = m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    prescore_v123_doc = json.loads(
        (m6_dir / "real_hf_zoo_pilot_prescore_v1_2_3.json").read_text(encoding="utf-8")
    )
    bound_real_hf_p2_banks = dict(prescore_v123_doc["expected_p2_stratified_banks"])

    subject_specs, sidecar_5m_10m_audit = load_lane_b_subject_specs_from_sidecar(
        sidecar_path
    )

    # Stream SetFit/amazon_massive_intent_en-US (5,007 text rows) & verify exact 60-intent bijection + P2 bank SHA-256 parity
    massive_bundle = stream_and_partition_dataset(
        "massive_en_60way", max_needed_rows=5100, token=token
    )
    massive_p2_banks = partition_stratified_p2_banks(
        massive_bundle["dedup_rows"],
        num_classes=60,
        skip_p1_prefix=0,
        reserve_p3_tail=448,
        expected_p2_bank_contract=bound_real_hf_p2_banks["massive_en_60way"],
    )
    verify_pre_forward_p2_bank_isolation(
        massive_p2_banks,
        num_classes=60,
        expected_bank_digests=bound_real_hf_p2_banks["massive_en_60way"][
            "bank_digests"
        ],
    )
    massive_bijection_audit = dict(massive_bundle["massive_60intent_bijection_audit"])

    # Fetch authoritative 101 Food-101 class names from dataset metadata (`0` validation examples opened!)
    ds_food_meta = datasets.load_dataset(
        "ethz/food101", split="train", streaming=True, token=token
    )
    food101_label_names = [str(x) for x in ds_food_meta.features["label"].names]
    if len(food101_label_names) != 101:
        raise RuntimeError(
            f"Expected 101 ethz/food101 label names, got {len(food101_label_names)}"
        )

    real_hf_cpu_verifications: list[dict[str, Any]] = []
    for sp in subject_specs:
        if sp.scale_rung == "Scale_1_LE_34K_Controlled_Anchor":
            continue
        v_rec = verify_real_hf_subject_on_cpu_zero_eval(
            sp,
            food101_label_names=food101_label_names,
            massive_bundle=massive_bundle,
            massive_p2_banks=massive_p2_banks,
            token=token,
        )
        real_hf_cpu_verifications.append(v_rec)

    manifest_v1 = build_multiscale_b10_manifest_v1(
        prereg_markdown_sha256=prereg_sha256,
        code_digests=code_digests,
        scale1_arch_audit=scale1_arch_audit,
        scale1_bank_contract=s1_p2_banks["contract_summary"],
        scale1_base_train_sha256=scale1_ds["base_train_sha256"],
        real_hf_bank_contracts=bound_real_hf_p2_banks,
        massive_60intent_bijection_audit=massive_bijection_audit,
        subject_specs=subject_specs,
        sidecar_5m_10m_audit=sidecar_5m_10m_audit,
    )
    manifest_txt = json.dumps(manifest_v1, indent=2, sort_keys=True) + "\n"
    manifest_sha256 = hashlib.sha256(manifest_txt.encode("utf-8")).hexdigest()

    return {
        "cpu_falsifier_proofs": {
            "d_eval_perturbation_packet_sha256_invariance": {
                "invariant_verified": True,
                "perturbed_1_dz16_scaled_b04_tv": s1_phase_b_pert_1["by_B_rows"][2][
                    "dz_curve_scaled_P32xB_tv"
                ]["dz_16"],
                "perturbed_1_packet_sha256": s1_phase_b_pert_1["fitted_packet_sha256"],
                "perturbed_2_dz16_scaled_b04_tv": s1_phase_b_pert_2["by_B_rows"][2][
                    "dz_curve_scaled_P32xB_tv"
                ]["dz_16"],
                "perturbed_2_packet_sha256": s1_phase_b_pert_2["fitted_packet_sha256"],
                "pre_eval_phase_a_packet_sha256": s1_pre_eval_sha,
                "real_eval_dz16_scaled_b04_tv": s1_phase_b_real["by_B_rows"][2][
                    "dz_curve_scaled_P32xB_tv"
                ]["dz_16"],
                "real_eval_packet_sha256": s1_phase_b_real["fitted_packet_sha256"],
            },
            "missing_active_group_unassessable_rejection": {
                "ablated_group_id": 4,
                "combinations_not_requiring_g4_assessed": len(non_g4),
                "combinations_requiring_g4_marked_unassessable": len(req_g4),
                "unassessable_never_passed_verified": True,
            },
            "real_hf_d_eval_dev_queries_in_cpu_preflight": sum(
                int(r["d_eval_dev_queries_executed"]) for r in real_hf_cpu_verifications
            ),
            "sealed_test_looks_in_cpu_preflight": 0,
            "unedited_identity_changed_case_agreement": s1_phase_a[
                "identity_changed_agree"
            ],
            "unedited_identity_zero_agreement_verified": (
                s1_phase_a["identity_changed_agree"] == 0.0
            ),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "frozen_lane_b_code_digests": code_digests,
        "gpu_dispatches_executed": 0,
        "manifest_v1_json_text": manifest_txt,
        "manifest_v1_sha256": manifest_sha256,
        "markdown_hygiene": hygiene_audit,
        "massive_60intent_bijection_audit": massive_bijection_audit,
        "prereg_markdown_sha256": prereg_sha256,
        "pytest_stdout": py_proc.stdout.strip(),
        "real_hf_scale2_and_scale3_strict_cpu_verifications": real_hf_cpu_verifications,
        "ruff_stdout": ruff_proc.stdout.strip() or "All checks passed!",
        "scale1_controlled_34k_end_to_end_cpu_micro_run": {
            "anchor_base_training_audit": w0_train_audit,
            "architecture_and_exclusion_audit": {
                "anchor_component_totals": scale1_arch_audit["anchor_component_totals"],
                "anchor_hyperparameters": scale1_arch_audit["anchor_hyperparameters"],
                "anchor_unique_params_by_data_ptr": scale1_arch_audit[
                    "anchor_unique_params_by_data_ptr"
                ],
                "excluded_s1_comparison_cells": scale1_arch_audit[
                    "excluded_s1_comparison_cells"
                ],
                "strictly_within_34k_ceiling": scale1_arch_audit[
                    "strictly_within_34k_ceiling"
                ],
            },
            "bank_isolation_audit": s1_bank_isolation,
            "by_B_rows": s1_phase_b_real["by_B_rows"],
            "d_construct_routing_denominators": s1_phase_a[
                "d_construct_routing_audit"
            ],
            "d_eval_routing_denominators": s1_phase_b_real["d_eval_routing_audit"],
            "d_qual_all_50_passed": all(
                c["d_qual"]["passed_d_qual"] for c in s1_phase_a["constructed_ckpts"]
            ),
            "d_qual_passed_count": sum(
                1
                for c in s1_phase_a["constructed_ckpts"]
                if c["d_qual"]["passed_d_qual"]
            ),
            "d_qual_routing_denominators": s1_phase_a["d_qual_routing_audit"],
            "d_qual_strict_80_92_passed_count": sum(
                1
                for c in s1_phase_a["constructed_ckpts"]
                if c["d_qual"]["passed_strict_prereg_80_92_d_qual"]
            ),
            "fitted_packet_sha256": s1_pre_eval_sha,
            "head_hook_parity_2ex": s1_hook_parity,
            "hooked_head_name": s1_head_name,
            "patch_conflict_50_50": s1_phase_b_real["patch_conflict_50_50"],
            "patch_conflict_pairs_evaluated": len(conf_pair_meta),
            "principle7_behavioral_knn_purity": s1_phase_b_real[
                "principle7_behavioral_knn_purity"
            ],
            "principle7_parent_centered_principal_angles_deg": s1_phase_b_real[
                "principle7_parent_centered_principal_angles_deg"
            ],
            "principle7_spectral_variance": s1_phase_b_real[
                "principle7_spectral_variance"
            ],
        },
        "schema_version": "muat_lane_b_multiscale_b10_cpu_falsifier_receipt_v1",
        "upstream_immutable_digests_verified": upstream_digests,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=LANE_B_L4_WORKER_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_b_neon_approved_l4_worker_remote(subject_id: str) -> dict[str, Any]:
    """Placeholder L4 worker gated behind `--confirm-neon-lane-b-spec-approved` (NEVER dispatched in Wave 1)."""
    raise RuntimeError(
        f"GPU execution for {subject_id} is locked until fresh-context gemini-4-neon spec & CPU receipt sign-off!"
    )


@app.local_entrypoint()
def main(
    mode: str = "cpu-preflight",
    confirm_neon_lane_b_spec_approved: bool = False,
) -> None:
    """Orchestrate off-Pi Lane-B CPU preflight (`< $0.10`, `0` GPU runs) under single-writer billing discipline."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH,
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    ast_timeouts = verify_lane_b_driver_ast_and_zero_volumes()
    verify_upstream_immutable_digests(REPO_ROOT)
    prereg_local = REPO_ROOT / PREREG_MD_RELPATH
    manifest_local = REPO_ROOT / MANIFEST_V1_RELPATH
    receipt_local = REPO_ROOT / CPU_RECEIPT_V1_RELPATH
    verify_markdown_repo_hygiene([prereg_local])

    if mode == "run-lane-b-gpu-sweep":
        if not confirm_neon_lane_b_spec_approved:
            raise RuntimeError(
                "Refusing Lane-B GPU dispatch without --confirm-neon-lane-b-spec-approved "
                "(requires fresh-context gemini-4-neon audit of frozen spec & CPU receipt)!"
            )
        raise RuntimeError(
            "Wave-1 is strictly CPU preflight & falsifiers only (ZERO GPU runs authorized)!"
        )

    if mode != "cpu-preflight":
        raise ValueError(f"Unsupported mode: {mode!r}")

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    # Enforce single-writer discipline: never mutate the tracked repo billing registry directly!
    repo_billing_rel = (REPO_ROOT / "milestones" / "shared_project_billing_registry.json").resolve()
    if reg_path in (
        repo_billing_rel,
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.resolve(),
    ):
        raise RuntimeError(
            "Lane-B worker must NOT write to milestones/shared_project_billing_registry.json! "
            "Pass MUAT_AUTHORITATIVE_BILLING_REGISTRY=/tmp/lane_b_local_billing.json."
        )
    if (
        not reg_path.exists()
        and CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.exists()
    ):
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH, reg_path)

    guard = ProjectBillingGuard(reg_path)
    pre_billing = guard.sync_all_sources(REPO_ROOT)
    active_aid = str(getattr(app, "app_id", "") or "")

    cpu_spec = BatchReservationSpec(
        study_id=LANE_B_STUDY_ID,
        stage="lane_b_multiscale_b10_cpu_preflight",
        decorated_timeout_sec=LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
        n_workers=1,
        rate_usd_per_hr=LANE_B_CPU_RATE_USD_PER_HR,
    )
    if cpu_spec.upper_bound_usd > 0.10:
        raise RuntimeError(
            f"CPU preflight upper-bound reservation ${cpu_spec.upper_bound_usd:.6f} > $0.10 cap!"
        )

    eid = guard.reserve_batch(
        cpu_spec,
        study_subcap_usd=LANE_B_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=ast_timeouts["run_lane_b_cpu_preflight_remote"],
        app_id=active_aid,
    )
    try:
        res = run_lane_b_cpu_preflight_remote.remote()
        fin_aid = str(getattr(app, "app_id", "") or active_aid)
        fin_entry = guard.finalize_batch(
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

    manifest_txt = str(res.pop("manifest_v1_json_text"))
    manifest_local.write_text(manifest_txt, encoding="utf-8")
    act_manifest_sha = hashlib.sha256(manifest_local.read_bytes()).hexdigest()
    if act_manifest_sha != res["manifest_v1_sha256"]:
        raise RuntimeError("Local manifest_v1 SHA-256 mismatch!")

    post_reg = guard.load_registry()
    lane_b_entries = [
        dict(ent)
        for ent in post_reg.get("entries", [])
        if ent.get("study_id") == LANE_B_STUDY_ID
    ]

    res["local_shadow_billing_entry"] = {
        "all_lane_b_entries_including_failed_attempts": lane_b_entries,
        "container_overhead_sec": cpu_spec.container_overhead_sec,
        "decorated_timeout_sec": LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
        "elapsed_sec": float(res["elapsed_sec"]),
        "metered_upper_usd": fin_entry.get("metered_upper_usd"),
        "modal_app_id": fin_aid,
        "n_workers": 1,
        "pre_dispatch_project_effective_usd": pre_billing[
            "all_time_total_project_effective_usd"
        ],
        "rate_usd_per_hr": LANE_B_CPU_RATE_USD_PER_HR,
        "reserved_upper_bound_usd": cpu_spec.upper_bound_usd,
        "study_id": LANE_B_STUDY_ID,
        "study_subcap_usd": LANE_B_STUDY_SUBCAP_USD,
    }
    res["modal_app_id"] = fin_aid

    receipt_txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    receipt_local.write_text(receipt_txt, encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt_local.read_bytes()).hexdigest()

    verify_markdown_repo_hygiene([prereg_local])

    print(
        json.dumps(
            {
                "cpu_falsifier_receipt_v1_sha256": receipt_sha,
                "decorated_timeout_sec": LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
                "elapsed_sec": res["elapsed_sec"],
                "gpu_dispatches_executed": 0,
                "manifest_v1_sha256": act_manifest_sha,
                "metered_upper_usd": fin_entry.get("metered_upper_usd"),
                "modal_app_id": fin_aid,
                "n_workers": 1,
                "prereg_markdown_sha256": res["prereg_markdown_sha256"],
                "rate_usd_per_hr": LANE_B_CPU_RATE_USD_PER_HR,
                "reserved_upper_bound_usd": cpu_spec.upper_bound_usd,
            },
            indent=2,
            sort_keys=True,
        )
    )
