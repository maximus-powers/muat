"""Off-Pi Modal Driver for Lane-B `v1.1` Multi-Scale `B = 1..10` Complexity Sweep (`<= 34K`, `1M-5M`, `5M-10M`).

Enforces strict `agents.zeno` off-Pi compute isolation, zero Modal Volume mounts, byte-for-byte
preservation of `v1.0` frozen artifacts, and pre-GPU falsifier discipline:
  1. `--mode cpu-preflight` (Modal CPU ONLY, `cpu=4.0`, `timeout=720`, `rate=$0.40/hr`,
     worst-case reservation `$0.083333 < $0.10`, ZERO GPU dispatches):
     - Verifies byte-for-byte preservation of `v1.0` frozen artifacts and bound upstream files,
     - Runs `ruff check` on all 3 owned Lane-B Python files,
     - Runs `pytest` on `model_zoo/muat_lib/tests/test_multiscale_b10_sweep.py` (including 4-field
       in-place Phase-A tamper tests raising `ValueError`, FP64 `1e-8` k-NN tie tests, `d_sub=8`
       zero-nullspace control, and programmatic `harness.report_gen` round-trip verification),
     - Runs `verify_markdown_repo_hygiene` (`0` `file:///` links) on
       `MULTISCALE_B10_COMPLEXITY_PREREG.md`,
     - Executes a mandatory TWO-RUN FROM-SCRATCH deterministic replay proof on Scale-1
       `Scale1ControlledTransformer101` (`33,917 <= 34,000` unique params, `0` floating-point
       buffers) on dedicated disjoint `D_anchor_val` (`202` rows, `2/class`) + `D_construct[:192]`,
       failing closed unless `anchor_acc_run1 == anchor_acc_run2 >= 0.985`,
       `w0_state_sha256_run1 == w0_state_sha256_run2`, AND `packet_sha_run1 == packet_sha_run2`,
     - Verifies `strict=True` loading, `unique_params_by_data_ptr`, `P_probe[:2]` hook parity, and
       non-eval `D_construct[:64]` top-1 alignment across ALL `8` Real-HF Vision (`Food-101`) &
       Text (`MASSIVE`) roots (`0` `D_eval_dev` and `0` `sealed_test` queries), plus Phase-A-only
       `D_construct -> D_qual` qualification proofs across `B = 1, 2, 4, 6, 8, 10` on Real-HF
       `Food-101` and `MASSIVE`,
     - Emits `multiscale_b10_complexity_manifest_v1_1.json` and
       `multiscale_b10_cpu_falsifier_receipt_v1_1.json`.
  2. `--mode run-approved-multiscale-sweep --confirm-neon-lane-b-spec-v1-1-approved`:
     - Hard-locked (`default=False`) until independent fresh-context `gemini-4-neon` sign-off on
       `v1.1`. Dispatches `2` parallel L4 GPU workers (`vision` + `text_and_scale1`,
       `timeout=900s`, worst-case reservation `(900+30)*2*1.15/3600 = $0.594167 << $2.25`
       remaining inside `$2.50` sub-cap), executes all `9` roots (`Scale-1 <= 34K` + `3` `1M-5M` +
       `5` non-sealed `5M-10M`), verifies `v1.1` manifest & code digests, and programmatically
       renders & cell-verifies `MULTISCALE_B10_COMPLEXITY_REPORT.md` +
       `multiscale_b10_results_v1_1.json` via `harness.report_gen`.
"""
from __future__ import annotations

import ast
import gc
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

LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC = 720
LANE_B_CPU_RATE_USD_PER_HR = 0.40
LANE_B_L4_WORKER_TIMEOUT_SEC = 900
LANE_B_L4_WORKER_COUNT = 2
LANE_B_L4_WORKER_SHARDS: tuple[str, ...] = ("vision", "text_and_scale1")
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

PRESERVED_V1_FROZEN_ARTIFACTS: dict[str, str] = {
    "milestones/06_empirical_and_open_llms/multiscale_b10_complexity_manifest_v1.json": (
        "391fdda77968805af7c2a3bd668ed745249a239e81c083c961ec81832fd27828"
    ),
    "milestones/06_empirical_and_open_llms/multiscale_b10_cpu_falsifier_receipt_v1.json": (
        "b61815120668540332a710ba619529328a7442efd9461356b0fa4e1364d7faf8"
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
MANIFEST_V1_1_RELPATH = (
    "milestones/06_empirical_and_open_llms/multiscale_b10_complexity_manifest_v1_1.json"
)
CPU_RECEIPT_V1_1_RELPATH = (
    "milestones/06_empirical_and_open_llms/multiscale_b10_cpu_falsifier_receipt_v1_1.json"
)
RESULTS_V1_1_RELPATH = (
    "milestones/06_empirical_and_open_llms/multiscale_b10_results_v1_1.json"
)
REPORT_MD_RELPATH = (
    "milestones/06_empirical_and_open_llms/MULTISCALE_B10_COMPLEXITY_REPORT.md"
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
    """Fail-closed AST audit verifying decorated timeouts, L4 GPU binding, and zero Modal Volume mounts."""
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
    found_l4_gpu = False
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
                    if (
                        node.name == "run_lane_b_neon_approved_l4_worker_remote"
                        and kw.arg == "gpu"
                    ):
                        if (
                            not isinstance(kw.value, ast.Constant)
                            or kw.value.value != "L4"
                        ):
                            raise RuntimeError("Approved GPU worker must bind gpu='L4'!")
                        found_l4_gpu = True
                    if kw.arg == "timeout":
                        if (
                            not isinstance(kw.value, ast.Name)
                            or kw.value.id != exp_name
                        ):
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_name}"
                            )
                        found[node.name] = exp_val
    if set(found.keys()) != set(expected.keys()) or not found_l4_gpu:
        raise RuntimeError(
            f"Missing AST timeout or L4 GPU bindings: timeouts={found}, l4={found_l4_gpu}"
        )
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


def verify_preserved_v1_frozen_digests(root: Path) -> dict[str, str]:
    """Verify byte-for-byte SHA-256 preservation of `v1.0` frozen manifest and CPU receipt."""
    out: dict[str, str] = {}
    for rel, exp_sha in PRESERVED_V1_FROZEN_ARTIFACTS.items():
        fpath = root / rel
        act = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if act != exp_sha:
            raise RuntimeError(
                f"Frozen v1 artifact mutated on {rel}: {act} != {exp_sha}"
            )
        out[rel] = act
    return out


def compute_lane_b_code_digests(root: Path) -> dict[str, str]:
    """Compute SHA-256 digests of the 3 owned Lane-B Python files."""
    return {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in LANE_B_OWNED_CODE_RELPATHS
    }


def verify_frozen_manifest_v1_1_binding(root: Path) -> tuple[dict[str, Any], str]:
    """Fail-closed check that `manifest_v1_1.json` exists and matches current code & prereg digests."""
    m_path = root / MANIFEST_V1_1_RELPATH
    if not m_path.exists():
        raise FileNotFoundError(f"Missing frozen v1.1 manifest: {m_path}")
    raw_bytes = m_path.read_bytes()
    m_sha = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    act_code = compute_lane_b_code_digests(root)
    exp_code = dict(doc["frozen_lane_b_code_digests"])
    if act_code != exp_code:
        raise RuntimeError(
            f"Lane-B v1.1 code digest mismatch vs frozen manifest: {act_code} != {exp_code}"
        )
    act_prereg = hashlib.sha256((root / PREREG_MD_RELPATH).read_bytes()).hexdigest()
    if act_prereg != str(doc["frozen_prereg_markdown_sha256"]):
        raise RuntimeError(
            f"Prereg Markdown SHA-256 mismatch vs frozen v1.1 manifest: "
            f"{act_prereg} != {doc['frozen_prereg_markdown_sha256']}"
        )
    return doc, m_sha


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_b_cpu_preflight_remote() -> dict[str, Any]:
    """Execute Ruff, pytest, Markdown hygiene, two-run bit-identical Scale-1 replay, & Scale-2/3 `strict=True` + zero-eval `D_qual` proof."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch

    from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.multiscale_b10_sweep import (
        SCALE1_ANCHOR_VAL_PER_CLASS,
        SCALE1_MIN_REQUIRED_ANCHOR_ACC,
        audit_scale1_architecture_and_exclusions,
        build_multiscale_b10_manifest_v1_1,
        build_scale1_patch_conflict_sequences,
        fit_multiscale_b10_phase_a,
        generate_scale1_synthetic_101class_dataset,
        load_lane_b_subject_specs_from_sidecar,
        score_multiscale_b10_phase_b,
        train_scale1_controlled_anchor_w0,
        verify_pre_forward_p2_bank_isolation,
        verify_real_hf_phase_a_dqual_constructor_zero_eval,
        verify_real_hf_subject_on_cpu_zero_eval,
    )
    from model_zoo.muat_lib.real_hf_pilot import (
        audit_head_hook_parity_on_2_public_examples,
        partition_stratified_p2_banks,
        stage2_stream_row_budget_for_dataset,
        stream_and_partition_dataset,
    )

    ast_timeouts = verify_lane_b_driver_ast_and_zero_volumes(
        work_root / "milestones/scripts/modal_lane_b_multiscale_b10.py"
    )
    upstream_digests = verify_upstream_immutable_digests(work_root)
    preserved_v1_digests = verify_preserved_v1_frozen_digests(work_root)
    code_digests = compute_lane_b_code_digests(work_root)
    prereg_path = work_root / PREREG_MD_RELPATH
    if not prereg_path.exists():
        raise FileNotFoundError(f"Missing preregistration Markdown: {prereg_path}")
    hygiene_audit = verify_markdown_repo_hygiene([prereg_path])
    prereg_sha256 = hashlib.sha256(prereg_path.read_bytes()).hexdigest()

    # 1. Run scoped Ruff lint check across all 3 owned Lane-B Python files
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

    # 3. Scale 1 (`<= 34,000` Transformer anchor): storage & 0-buffer audit + MANDATORY TWO-RUN FROM-SCRATCH
    #    deterministic replay proof (`anchor_acc_run1 == anchor_acc_run2 >= 0.985` AND `packet_sha_run1 == packet_sha_run2`)!
    scale1_arch_audit = audit_scale1_architecture_and_exclusions()

    def _execute_scale1_anchor_and_phase_a_from_scratch() -> tuple[
        dict[str, Any], Any, dict[str, Any], dict[str, Any], dict[str, Any]
    ]:
        ds_run = generate_scale1_synthetic_101class_dataset(
            base_train_per_class=144,
            anchor_val_per_class=SCALE1_ANCHOR_VAL_PER_CLASS,
            p2_pool_per_class=36,
        )
        banks_run = ds_run["p2_banks"]
        iso_run = verify_pre_forward_p2_bank_isolation(
            banks_run,
            num_classes=101,
            expected_bank_digests=banks_run["contract_summary"]["bank_digests"],
            anchor_val_rows=ds_run["anchor_val_rows"],
            base_train_rows=ds_run["base_train_rows"],
        )
        w0_mod, w0_aud = train_scale1_controlled_anchor_w0(
            ds_run["base_train_rows"],
            val_check_rows=ds_run["anchor_val_rows"],
            secondary_construct_check_rows=banks_run["rows_construct"][:192],
            min_required_acc=SCALE1_MIN_REQUIRED_ANCHOR_ACC,
        )

        def _fwd_bank(
            rows_b: list[dict[str, Any]], *, labeled: bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            if not labeled and any("label" in r for r in rows_b):
                raise RuntimeError("Scale-1 unlabeled bank contains ground-truth label!")
            x_t = torch.tensor(
                [list(r["input_ids"]) for r in rows_b], dtype=torch.long
            )
            with torch.no_grad():
                h_t = w0_mod.forward_penultimate(x_t).detach().to(torch.float32)
                z_t = w0_mod.head(h_t).detach().to(torch.float32)
            y_t = (
                torch.tensor([int(r["label"]) for r in rows_b], dtype=torch.long)
                if labeled
                else None
            )
            return h_t, z_t, y_t

        h_c, z0_c, y_c = _fwd_bank(banks_run["rows_construct"], labeled=True)
        h_pt, _, _ = _fwd_bank(banks_run["rows_prot_fit"], labeled=True)
        h_pb, z0_pb, _ = _fwd_bank(banks_run["rows_probe_unlabeled"], labeled=False)
        h_ql, z0_ql, y_ql = _fwd_bank(banks_run["rows_qual"], labeled=True)
        assert y_c is not None and y_ql is not None

        pa_out = fit_multiscale_b10_phase_a(
            subject_id="scale1_tf_34k_101way",
            scale_rung="Scale_1_LE_34K_Controlled_Anchor",
            d_act=int(w0_mod.d_model),
            num_classes=101,
            h_con=h_c,
            z0_con=z0_c,
            y_true_con=y_c,
            h_prot_fit=h_pt,
            h_prb=h_pb,
            z0_prb=z0_pb,
            h_qul=h_ql,
            z0_qul=z0_ql,
            y_true_qul=y_ql,
            w0_head_weight=w0_mod.head.weight.detach(),
            w0_head_bias=w0_mod.head.bias.detach(),
        )
        tensors_cache = {
            "h_con": h_c,
            "h_prb": h_pb,
            "h_prot": h_pt,
            "h_qul": h_ql,
            "iso": iso_run,
            "y_con": y_c,
            "y_qul": y_ql,
            "z0_con": z0_c,
            "z0_prb": z0_pb,
            "z0_qul": z0_ql,
        }
        return ds_run, w0_mod, w0_aud, pa_out, tensors_cache

    scale1_ds, w0_anchor, w0_train_audit_1, s1_phase_a, s1_cache = (
        _execute_scale1_anchor_and_phase_a_from_scratch()
    )
    _scale1_ds_2, w0_anchor_2, w0_train_audit_2, s1_phase_a_2, _ = (
        _execute_scale1_anchor_and_phase_a_from_scratch()
    )

    acc_run1 = float(w0_train_audit_1["heldout_101class_acc"])
    acc_run2 = float(w0_train_audit_2["heldout_101class_acc"])
    con192_acc_run1 = float(w0_train_audit_1["d_construct_192_acc"])
    con192_acc_run2 = float(w0_train_audit_2["d_construct_192_acc"])
    w0_sha_run1 = str(w0_train_audit_1["w0_state_sha256"])
    w0_sha_run2 = str(w0_train_audit_2["w0_state_sha256"])
    packet_sha_run1 = str(s1_phase_a["fitted_packet_sha256"])
    packet_sha_run2 = str(s1_phase_a_2["fitted_packet_sha256"])

    max_w0_param_diff = max(
        float((p1.detach() - p2.detach()).abs().max().item())
        for (_, p1), (_, p2) in zip(
            w0_anchor.named_parameters(), w0_anchor_2.named_parameters(), strict=True
        )
    )
    del w0_anchor_2, s1_phase_a_2

    if not (acc_run1 == acc_run2 and acc_run1 >= SCALE1_MIN_REQUIRED_ANCHOR_ACC):
        raise RuntimeError(
            f"Two-run Scale-1 anchor replay accuracy check failed: "
            f"run1={acc_run1}, run2={acc_run2}, min={SCALE1_MIN_REQUIRED_ANCHOR_ACC}"
        )
    if not (
        con192_acc_run1 == con192_acc_run2
        and con192_acc_run1 >= SCALE1_MIN_REQUIRED_ANCHOR_ACC
    ):
        raise RuntimeError(
            f"Two-run Scale-1 D_construct[:192] replay check failed: "
            f"run1={con192_acc_run1}, run2={con192_acc_run2}"
        )
    if w0_sha_run1 != w0_sha_run2 or max_w0_param_diff != 0.0:
        raise RuntimeError(
            f"Two-run Scale-1 anchor weight state mismatch: "
            f"{w0_sha_run1} vs {w0_sha_run2} (max_diff={max_w0_param_diff})"
        )
    if packet_sha_run1 != packet_sha_run2:
        raise RuntimeError(
            f"Two-run Scale-1 Phase-A fitted_packet_sha256 mismatch: "
            f"{packet_sha_run1} != {packet_sha_run2}"
        )

    s1_p2_banks = scale1_ds["p2_banks"]
    s1_bank_isolation = s1_cache["iso"]
    s1_pre_eval_sha = packet_sha_run1

    x_prb_2 = torch.tensor(
        [list(r["input_ids"]) for r in s1_p2_banks["rows_probe_unlabeled"][:2]],
        dtype=torch.long,
    )
    s1_head_name, _s1_head_mod, _, _, s1_d_act, s1_hook_parity = (
        audit_head_hook_parity_on_2_public_examples(w0_anchor, x_prb_2)
    )

    x_evl = torch.tensor(
        [list(r["input_ids"]) for r in s1_p2_banks["rows_eval"]], dtype=torch.long
    )
    y_evl = torch.tensor(
        [int(r["label"]) for r in s1_p2_banks["rows_eval"]], dtype=torch.long
    )
    with torch.no_grad():
        h_evl = w0_anchor.forward_penultimate(x_evl).detach().to(torch.float32)
        z0_evl = w0_anchor.head(h_evl).detach().to(torch.float32)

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
    for b_row in s1_phase_b_real["by_B_rows"]:
        if int(b_row["d_qual_pass_count"]) == 0:
            raise RuntimeError(
                f"Scale-1 D_qual collapsed to 0 at B={b_row['B']}!"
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
        raise RuntimeError(
            "Scale-1 Phase-A fitted_packet_sha256 mutated under D_eval_dev perturbation!"
        )

    # Falsifier B: Ablate active group `g = 4` from `D_qual` and verify `UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP`
    h_qul = s1_cache["h_qul"]
    z0_qul = s1_cache["z0_qul"]
    y_qul = s1_cache["y_qul"]
    keep_no_g4 = [i for i, yv in enumerate(y_qul.tolist()) if not (24 <= int(yv) < 30)]
    s1_phase_a_missing_g4 = fit_multiscale_b10_phase_a(
        subject_id="scale1_tf_34k_missing_g4_falsifier",
        scale_rung="Scale_1_LE_34K_Controlled_Anchor",
        d_act=s1_d_act,
        num_classes=101,
        h_con=s1_cache["h_con"],
        z0_con=s1_cache["z0_con"],
        y_true_con=s1_cache["y_con"],
        h_prot_fit=s1_cache["h_prot"],
        h_prb=s1_cache["h_prb"],
        z0_prb=s1_cache["z0_prb"],
        h_qul=h_qul[keep_no_g4],
        z0_qul=z0_qul[keep_no_g4],
        y_true_qul=y_qul[keep_no_g4],
        w0_head_weight=w0_anchor.head.weight.detach(),
        w0_head_bias=w0_anchor.head.bias.detach(),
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

    # 4. Scale 2 (`1M-5M`) & Scale 3 (`5M-10M`) Real-HF strict=True + non-eval `D_construct[:64]` alignment
    #    on ALL Vision & Text roots + Phase-A `D_construct -> D_qual` constructor proof (`0` D_eval_dev / `0` sealed_test queries!)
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

    massive_bundle = stream_and_partition_dataset(
        "massive_en_60way",
        max_needed_rows=stage2_stream_row_budget_for_dataset("massive_en_60way"),
        token=token,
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

    food101_bundle = stream_and_partition_dataset(
        "ethz/food101",
        max_needed_rows=stage2_stream_row_budget_for_dataset("ethz/food101"),
        token=token,
    )
    food101_label_names = [str(x) for x in food101_bundle["label_names"]]
    if len(food101_label_names) != 101:
        raise RuntimeError(
            f"Expected 101 ethz/food101 label names, got {len(food101_label_names)}"
        )
    food101_p2_banks = partition_stratified_p2_banks(
        food101_bundle["dedup_rows"],
        num_classes=101,
        skip_p1_prefix=1152,
        reserve_p3_tail=448,
        expected_p2_bank_contract=bound_real_hf_p2_banks["ethz/food101"],
    )
    verify_pre_forward_p2_bank_isolation(
        food101_p2_banks,
        num_classes=101,
        expected_bank_digests=bound_real_hf_p2_banks["ethz/food101"]["bank_digests"],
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
            food101_p2_banks=food101_p2_banks,
            token=token,
        )
        real_hf_cpu_verifications.append(v_rec)
        gc.collect()

    # Representative Real-HF Phase-A-only (`0` D_eval_dev queries!) `D_construct -> D_qual` proofs
    # selected strictly from non-eval `D_construct[:64]` alignment (`0` D_qual / `0` D_eval_dev selection!)
    spec_by_repo = {sp.root_repo_id: sp for sp in subject_specs}
    best_food_repo = max(
        (r for r in real_hf_cpu_verifications if r["dataset_key"] == "ethz/food101"),
        key=lambda r: (
            float(r["d_construct64_top1_alignment_acc"] or 0.0),
            int(r["d_construct64_unique_predicted_classes"] or 0),
        ),
    )["root_repo_id"]
    best_massive_repo = max(
        (
            r
            for r in real_hf_cpu_verifications
            if r["dataset_key"] == "massive_en_60way"
        ),
        key=lambda r: (
            float(r["d_construct64_top1_alignment_acc"] or 0.0),
            int(r["d_construct64_unique_predicted_classes"] or 0),
        ),
    )["root_repo_id"]
    food101_phase_a_proof = verify_real_hf_phase_a_dqual_constructor_zero_eval(
        spec_by_repo[best_food_repo],
        label_names=food101_label_names,
        p2_banks=food101_p2_banks,
        token=token,
    )
    gc.collect()
    massive_phase_a_proof = verify_real_hf_phase_a_dqual_constructor_zero_eval(
        spec_by_repo[best_massive_repo],
        label_names=massive_bundle["label_names"],
        p2_banks=massive_p2_banks,
        token=token,
    )
    gc.collect()

    l4_spec = BatchReservationSpec(
        study_id=LANE_B_STUDY_ID,
        stage="lane_b_multiscale_b10_l4_2worker_sweep_v1_1",
        decorated_timeout_sec=ast_timeouts[
            "run_lane_b_neon_approved_l4_worker_remote"
        ],
        n_workers=LANE_B_L4_WORKER_COUNT,
        rate_usd_per_hr=LANE_B_L4_RATE_USD_PER_HR,
    )

    manifest_v1_1 = build_multiscale_b10_manifest_v1_1(
        prereg_markdown_sha256=prereg_sha256,
        code_digests=code_digests,
        scale1_arch_audit=scale1_arch_audit,
        scale1_bank_contract=s1_p2_banks["contract_summary"],
        scale1_base_train_sha256=scale1_ds["base_train_sha256"],
        scale1_anchor_val_sha256=scale1_ds["anchor_val_sha256"],
        real_hf_bank_contracts=bound_real_hf_p2_banks,
        massive_60intent_bijection_audit=massive_bijection_audit,
        subject_specs=subject_specs,
        sidecar_5m_10m_audit=sidecar_5m_10m_audit,
        cpu_preflight_timeout_sec=LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
        l4_worker_timeout_sec=LANE_B_L4_WORKER_TIMEOUT_SEC,
        l4_worker_count=LANE_B_L4_WORKER_COUNT,
    )
    manifest_txt = json.dumps(manifest_v1_1, indent=2, sort_keys=True) + "\n"
    manifest_sha256 = hashlib.sha256(manifest_txt.encode()).hexdigest()

    return {
        "ast_verified_gpu_worker_envelope": {
            "ast_worker_timeout_sec": ast_timeouts[
                "run_lane_b_neon_approved_l4_worker_remote"
            ],
            "n_workers": LANE_B_L4_WORKER_COUNT,
            "rate_usd_per_hr": LANE_B_L4_RATE_USD_PER_HR,
            "release_flag_required": "--confirm-neon-lane-b-spec-v1-1-approved",
            "reserved_upper_bound_usd": l4_spec.upper_bound_usd,
            "worker_shards": list(LANE_B_L4_WORKER_SHARDS),
            "zero_volume_mounts_verified": True,
        },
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
            "real_hf_d_eval_dev_queries_in_cpu_preflight": (
                sum(
                    int(r["d_eval_dev_queries_executed"])
                    for r in real_hf_cpu_verifications
                )
                + int(food101_phase_a_proof["d_eval_dev_queries_executed"])
                + int(massive_phase_a_proof["d_eval_dev_queries_executed"])
            ),
            "real_hf_phase_a_zero_eval_d_qual_constructor_proofs": {
                "food101_101way_highest_dconstruct64_root": food101_phase_a_proof,
                "massive_60way_highest_dconstruct64_root": massive_phase_a_proof,
            },
            "sealed_test_looks_in_cpu_preflight": 0,
            "two_run_deterministic_scale1_replay_proof": {
                "anchor_acc_ge_0p985_verified": (
                    acc_run1 >= SCALE1_MIN_REQUIRED_ANCHOR_ACC
                ),
                "anchor_val_acc_run1": acc_run1,
                "anchor_val_acc_run2": acc_run2,
                "bit_identical_replay_verified": True,
                "d_construct_192_acc_run1": con192_acc_run1,
                "d_construct_192_acc_run2": con192_acc_run2,
                "max_abs_w0_param_diff": max_w0_param_diff,
                "packet_sha256_run1": packet_sha_run1,
                "packet_sha256_run2": packet_sha_run2,
                "w0_state_sha256_run1": w0_sha_run1,
                "w0_state_sha256_run2": w0_sha_run2,
            },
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
        "manifest_v1_1_json_text": manifest_txt,
        "manifest_v1_1_sha256": manifest_sha256,
        "markdown_hygiene": hygiene_audit,
        "massive_60intent_bijection_audit": massive_bijection_audit,
        "prereg_markdown_sha256": prereg_sha256,
        "preserved_v1_frozen_digests_verified": preserved_v1_digests,
        "pytest_stdout": py_proc.stdout.strip(),
        "real_hf_scale2_and_scale3_strict_cpu_verifications": real_hf_cpu_verifications,
        "ruff_stdout": ruff_proc.stdout.strip() or "All checks passed!",
        "scale1_controlled_34k_end_to_end_cpu_micro_run": {
            "anchor_base_training_audit": w0_train_audit_1,
            "architecture_and_exclusion_audit": {
                "anchor_component_totals": scale1_arch_audit["anchor_component_totals"],
                "anchor_floating_point_buffers_count": scale1_arch_audit[
                    "anchor_floating_point_buffers_count"
                ],
                "anchor_hyperparameters": scale1_arch_audit["anchor_hyperparameters"],
                "anchor_total_buffers_count": scale1_arch_audit[
                    "anchor_total_buffers_count"
                ],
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
            "d_qual_gate_thresholds": s1_phase_b_real["d_qual_gate_thresholds"],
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
        "schema_version": "muat_lane_b_multiscale_b10_cpu_falsifier_receipt_v1_1",
        "upstream_immutable_digests_verified": upstream_digests,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=LANE_B_L4_WORKER_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_lane_b_neon_approved_l4_worker_remote(worker_shard: str) -> dict[str, Any]:
    """Execute one bounded L4 worker shard (`vision` or `text_and_scale1`) after Neon `v1.1` sign-off."""
    import sys

    t0 = time.perf_counter()
    if worker_shard not in LANE_B_L4_WORKER_SHARDS:
        raise ValueError(
            f"Invalid worker_shard={worker_shard!r}; expected one of {LANE_B_L4_WORKER_SHARDS}"
        )

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch

    from model_zoo.muat_lib.multiscale_b10_sweep import (
        load_lane_b_subject_specs_from_sidecar,
        run_scale1_controlled_subject_multiscale_b10,
        run_single_real_hf_subject_multiscale_b10,
    )
    from model_zoo.muat_lib.real_hf_pilot import (
        partition_stratified_p2_banks,
        stage2_stream_row_budget_for_dataset,
        stream_and_partition_dataset,
    )

    verify_lane_b_driver_ast_and_zero_volumes(
        work_root / "milestones/scripts/modal_lane_b_multiscale_b10.py"
    )
    verify_upstream_immutable_digests(work_root)
    verify_preserved_v1_frozen_digests(work_root)
    _manifest_doc, manifest_sha = verify_frozen_manifest_v1_1_binding(work_root)

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prescore_v123_doc = json.loads(
        (m6_dir / "real_hf_zoo_pilot_prescore_v1_2_3.json").read_text(encoding="utf-8")
    )
    bound_p2_contracts = dict(prescore_v123_doc["expected_p2_stratified_banks"])
    specs, _ = load_lane_b_subject_specs_from_sidecar(
        m6_dir / "real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subject_records: list[dict[str, Any]] = []
    if worker_shard == "vision":
        food_bundle = stream_and_partition_dataset(
            "ethz/food101",
            max_needed_rows=stage2_stream_row_budget_for_dataset("ethz/food101"),
            token=token,
        )
        food_banks = partition_stratified_p2_banks(
            food_bundle["dedup_rows"],
            num_classes=101,
            skip_p1_prefix=1152,
            reserve_p3_tail=448,
            expected_p2_bank_contract=bound_p2_contracts["ethz/food101"],
        )
        vis_specs = [sp for sp in specs if sp.modality == "vision"]
        for sp in vis_specs:
            rec = run_single_real_hf_subject_multiscale_b10(
                sp,
                ds_bundle=food_bundle,
                p2_banks=food_banks,
                expected_bank_digests=bound_p2_contracts["ethz/food101"][
                    "bank_digests"
                ],
                device=device,
                token=token,
            )
            subject_records.append(rec)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        s1_spec = next(
            sp
            for sp in specs
            if sp.scale_rung == "Scale_1_LE_34K_Controlled_Anchor"
        )
        subject_records.append(run_scale1_controlled_subject_multiscale_b10(s1_spec))
        gc.collect()

        mas_bundle = stream_and_partition_dataset(
            "massive_en_60way",
            max_needed_rows=stage2_stream_row_budget_for_dataset("massive_en_60way"),
            token=token,
        )
        mas_banks = partition_stratified_p2_banks(
            mas_bundle["dedup_rows"],
            num_classes=60,
            skip_p1_prefix=0,
            reserve_p3_tail=448,
            expected_p2_bank_contract=bound_p2_contracts["massive_en_60way"],
        )
        txt_specs = [sp for sp in specs if sp.modality == "text"]
        for sp in txt_specs:
            rec = run_single_real_hf_subject_multiscale_b10(
                sp,
                ds_bundle=mas_bundle,
                p2_banks=mas_banks,
                expected_bank_digests=bound_p2_contracts["massive_en_60way"][
                    "bank_digests"
                ],
                device=device,
                token=token,
            )
            subject_records.append(rec)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "manifest_v1_1_sha256_verified": manifest_sha,
        "sealed_test_looks": 0,
        "subject_records": subject_records,
        "worker_shard": worker_shard,
    }


def _init_shadow_billing_guard() -> tuple[Any, dict[str, Any]]:
    """Initialize shadow single-writer billing guard (refusing direct repo registry writes)."""
    from model_zoo.muat_lib.harness.billing_guard import (
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    repo_billing_rel = (
        REPO_ROOT / "milestones" / "shared_project_billing_registry.json"
    ).resolve()
    if reg_path in (
        repo_billing_rel,
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.resolve(),
    ):
        raise RuntimeError(
            "Lane-B worker must NOT write to milestones/shared_project_billing_registry.json! "
            "Pass MUAT_AUTHORITATIVE_BILLING_REGISTRY=/tmp/lane_b_v1_1_reg.json."
        )
    if (
        not reg_path.exists()
        and CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.exists()
    ):
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH, reg_path)

    guard = ProjectBillingGuard(reg_path)
    pre_billing = guard.sync_all_sources(REPO_ROOT)
    return guard, pre_billing


def _aggregate_and_render_results_pure_stdlib(
    worker_outputs: list[dict[str, Any]],
    *,
    manifest_doc: dict[str, Any],
    manifest_sha: str,
    fin_aid: str,
    shadow_gpu: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Pure-stdlib + `harness.report_gen` aggregator & cell-verified Markdown renderer (`0` numpy/torch on Pi!)."""
    from model_zoo.muat_lib.harness.report_gen import (
        JsonBoundColumn,
        render_json_bound_markdown_table,
        verify_markdown_table_against_json,
    )

    by_sid: dict[str, dict[str, Any]] = {}
    worker_summaries: list[dict[str, Any]] = []
    for wp in worker_outputs:
        worker_summaries.append(
            {
                "elapsed_sec": float(wp["elapsed_sec"]),
                "sealed_test_looks": int(wp["sealed_test_looks"]),
                "subjects_completed": [
                    str(s["subject_id"]) for s in wp["subject_records"]
                ],
                "worker_shard": str(wp["worker_shard"]),
            }
        )
        for s_rec in wp["subject_records"]:
            sid = str(s_rec["subject_id"])
            if sid in by_sid:
                raise ValueError(f"Duplicate subject_id across workers: {sid}")
            by_sid[sid] = dict(s_rec)

    ordered_ids = [
        str(sp["subject_id"]) for sp in manifest_doc["subjects_9_across_3_scales"]
    ]
    if set(by_sid.keys()) != set(ordered_ids):
        raise ValueError(
            f"Subject coverage mismatch: got {sorted(by_sid.keys())} vs expected {sorted(ordered_ids)}"
        )

    ordered_subjects = [by_sid[sid] for sid in ordered_ids]
    flat_rows: list[dict[str, Any]] = []
    for s_rec in ordered_subjects:
        for b_row in s_rec["by_B_rows"]:
            flat_rows.append(
                {
                    **b_row,
                    "dataset_key": s_rec["dataset_key"],
                    "unique_params_by_data_ptr": s_rec["unique_params_by_data_ptr"],
                }
            )

    def _mean_b10_dz16(records: list[dict[str, Any]]) -> float:
        vals = [
            float(r["by_B_map"]["B_10"]["dz_curve_scaled_P32xB_tv"]["dz_16"])
            for r in records
        ]
        return round(sum(vals) / float(max(1, len(vals))), 6)

    food_s2 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "ethz/food101"
        and r["scale_rung"] == "Scale_2_1M_to_5M_Real_HF"
    ]
    food_s3 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "ethz/food101"
        and r["scale_rung"] == "Scale_3_5M_to_10M_Real_HF"
    ]
    mas_s2 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "massive_en_60way"
        and r["scale_rung"] == "Scale_2_1M_to_5M_Real_HF"
    ]
    mas_s3 = [
        r
        for r in ordered_subjects
        if r["dataset_key"] == "massive_en_60way"
        and r["scale_rung"] == "Scale_3_5M_to_10M_Real_HF"
    ]
    s1_only = [
        r
        for r in ordered_subjects
        if r["scale_rung"] == "Scale_1_LE_34K_Controlled_Anchor"
    ]

    results_doc: dict[str, Any] = {
        "comparison_summaries": {
            "cross_domain_scale1_34k_b10_dz16_scaled_tv": _mean_b10_dz16(s1_only),
            "within_food101_1m5m_mean_b10_dz16_scaled_tv": _mean_b10_dz16(food_s2),
            "within_food101_5m10m_mean_b10_dz16_scaled_tv": _mean_b10_dz16(food_s3),
            "within_massive_gokuls_1m5m_b10_dz16_scaled_tv": _mean_b10_dz16(mas_s2),
            "within_massive_gokuls_5m10m_mean_b10_dz16_scaled_tv": _mean_b10_dz16(
                mas_s3
            ),
        },
        "d_qual_gate_thresholds": dict(manifest_doc["d_qual_gate_thresholds"]),
        "dz_32_basis_rank_status": "CLAMPED_AT_MAX_B1_BASIS_RANK_20",
        "flat_subject_by_B_rows_54": flat_rows,
        "local_shadow_billing_entry": shadow_gpu,
        "manifest_v1_1_sha256": manifest_sha,
        "max_b1_basis_rank": 20,
        "modal_app_id": fin_aid,
        "prereg_markdown_sha256": str(manifest_doc["frozen_prereg_markdown_sha256"]),
        "preserved_v1_frozen_artifacts": dict(
            manifest_doc["preserved_v1_frozen_artifacts"]
        ),
        "schema_version": "muat_lane_b_multiscale_b10_results_v1_1",
        "sealed_test_looks": sum(int(w["sealed_test_looks"]) for w in worker_summaries),
        "subject_records_9": ordered_subjects,
        "worker_summaries": worker_summaries,
    }
    results_txt = json.dumps(results_doc, indent=2, sort_keys=True) + "\n"
    results_sha = hashlib.sha256(results_txt.encode()).hexdigest()

    b10_rows_9 = [dict(r["by_B_map"]["B_10"]) for r in ordered_subjects]
    t1_cols = (
        JsonBoundColumn("Subject ID", "subject_id"),
        JsonBoundColumn("Scale Rung", "scale_rung"),
        JsonBoundColumn("Dataset", "dataset_key"),
        JsonBoundColumn("Unique Params", "unique_params_by_data_ptr", fmt="{:d}"),
        JsonBoundColumn("d_act", "d_act", fmt="{:d}"),
        JsonBoundColumn("D_qual Pass / 50", "d_qual_passed_total_of_50", fmt="{:d}"),
        JsonBoundColumn(
            "Unsigned Angle Distinct (deg)",
            "principle7_parent_centered_principal_angles_deg.distinct_group_unsigned_principal_angle_mean_deg",
            fmt="{:.2f}",
        ),
        JsonBoundColumn(
            "Signed Cos Opp-Sign",
            "principle7_parent_centered_principal_angles_deg.same_group_opposite_sign_signed_cosine_mean",
            fmt="{:.4f}",
        ),
        JsonBoundColumn(
            "kNN Jaccard (k=1)",
            "principle7_behavioral_knn_purity.overall_by_k.k_1.group_subset_jaccard_purity",
            fmt="{:.4f}",
        ),
        JsonBoundColumn(
            "Conflict MUAT Adv TV",
            "patch_conflict_50_50.muat_advantage_over_additive_tv",
            fmt="{:.4f}",
        ),
    )
    t1_md = render_json_bound_markdown_table(ordered_subjects, t1_cols)
    verify_markdown_table_against_json(t1_md, ordered_subjects, t1_cols)

    t2_cols = (
        JsonBoundColumn("Subject ID", "subject_id"),
        JsonBoundColumn("B=10 Qual / 6", "d_qual_pass_count", fmt="{:d}"),
        JsonBoundColumn(
            "dz=4 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_4", fmt="{:.4f}"
        ),
        JsonBoundColumn(
            "dz=10 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_10", fmt="{:.4f}"
        ),
        JsonBoundColumn(
            "dz=16 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_16", fmt="{:.4f}"
        ),
        JsonBoundColumn(
            "dz=20 Scaled TV", "dz_curve_scaled_P32xB_tv.dz_20", fmt="{:.4f}"
        ),
        JsonBoundColumn("d_sub=8 Control TV", "fixed_root_dsub_8_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=12 TV", "fixed_root_dsub_12_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=16 TV", "fixed_root_dsub_16_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=24 TV", "fixed_root_dsub_24_tv", fmt="{:.4f}"),
        JsonBoundColumn("d_sub=32 TV", "fixed_root_dsub_32_tv", fmt="{:.4f}"),
    )
    t2_md = render_json_bound_markdown_table(b10_rows_9, t2_cols)
    verify_markdown_table_against_json(t2_md, b10_rows_9, t2_cols)

    report_md = "\n".join(
        [
            "# Lane-B Multi-Scale `B = 1..10` Behavioral Complexity Report (`v1.1`)",
            "",
            f"- **Results JSON (`v1.1`):** [multiscale_b10_results_v1_1.json](multiscale_b10_results_v1_1.json) · **SHA-256:** `{results_sha}`",
            f"- **Bound Frozen Manifest (`v1.1`):** [multiscale_b10_complexity_manifest_v1_1.json](multiscale_b10_complexity_manifest_v1_1.json) · **SHA-256:** `{manifest_sha}`",
            f"- **Modal App ID:** `{fin_aid}` · **Sealed Test Looks:** `{results_doc['sealed_test_looks']}`",
            "- **Basis Rank Note:** `max_b1_basis_rank = 20` (`dz_32` status: `CLAMPED_AT_MAX_B1_BASIS_RANK_20`)",
            "",
            "## 1. Nine-Root Multi-Scale Summary (`<= 34K` -> `1M-5M` -> `5M-10M`)",
            "",
            t1_md,
            "",
            "## 2. `B = 10` Latent Dimension & Fixed-Root `d_sub in (8, 12, 16, 24, 32)` Nullspace Ladder",
            "",
            t2_md,
            "",
        ]
    )
    return results_doc, report_md


@app.local_entrypoint()
def main(
    mode: str = "cpu-preflight",
    confirm_neon_lane_b_spec_v1_1_approved: bool = False,
) -> None:
    """Orchestrate off-Pi Lane-B `v1.1` CPU preflight or Neon-approved bounded 2-worker L4 sweep."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    # Strictly pure-stdlib local imports on agents.zeno Pi VM (ZERO numpy/torch imports locally!)
    from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    ast_timeouts = verify_lane_b_driver_ast_and_zero_volumes()
    verify_upstream_immutable_digests(REPO_ROOT)
    verify_preserved_v1_frozen_digests(REPO_ROOT)

    prereg_local = REPO_ROOT / PREREG_MD_RELPATH
    manifest_v1_1_local = REPO_ROOT / MANIFEST_V1_1_RELPATH
    receipt_v1_1_local = REPO_ROOT / CPU_RECEIPT_V1_1_RELPATH
    results_v1_1_local = REPO_ROOT / RESULTS_V1_1_RELPATH
    report_local = REPO_ROOT / REPORT_MD_RELPATH
    verify_markdown_repo_hygiene([prereg_local])

    if mode in ("run-approved-multiscale-sweep", "run-lane-b-gpu-sweep"):
        if not confirm_neon_lane_b_spec_v1_1_approved:
            raise RuntimeError(
                "Refusing Lane-B GPU dispatch without --confirm-neon-lane-b-spec-v1-1-approved "
                "(requires fresh-context gemini-4-neon audit of frozen v1.1 spec & CPU receipt)!"
            )
        manifest_doc, manifest_sha = verify_frozen_manifest_v1_1_binding(REPO_ROOT)
        if not receipt_v1_1_local.exists():
            raise FileNotFoundError(
                f"Missing v1.1 CPU falsifier receipt before GPU dispatch: {receipt_v1_1_local}"
            )

        guard, pre_billing = _init_shadow_billing_guard()
        active_aid = str(getattr(app, "app_id", "") or "")
        l4_spec = BatchReservationSpec(
            study_id=LANE_B_STUDY_ID,
            stage="lane_b_multiscale_b10_l4_2worker_sweep_v1_1",
            decorated_timeout_sec=LANE_B_L4_WORKER_TIMEOUT_SEC,
            n_workers=LANE_B_L4_WORKER_COUNT,
            rate_usd_per_hr=LANE_B_L4_RATE_USD_PER_HR,
        )
        eid = guard.reserve_batch(
            l4_spec,
            study_subcap_usd=LANE_B_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=ast_timeouts[
                "run_lane_b_neon_approved_l4_worker_remote"
            ],
            app_id=active_aid,
        )
        try:
            worker_outputs = list(
                run_lane_b_neon_approved_l4_worker_remote.map(
                    list(LANE_B_L4_WORKER_SHARDS)
                )
            )
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(w["elapsed_sec"]) for w in worker_outputs],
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

        post_reg = guard.load_registry()
        lane_b_entries = [
            dict(ent)
            for ent in post_reg.get("entries", [])
            if ent.get("study_id") == LANE_B_STUDY_ID
        ]
        shadow_gpu = {
            "all_lane_b_entries_including_failed_attempts": lane_b_entries,
            "container_overhead_sec": l4_spec.container_overhead_sec,
            "decorated_timeout_sec": LANE_B_L4_WORKER_TIMEOUT_SEC,
            "metered_upper_usd": fin_entry.get("metered_upper_usd"),
            "modal_app_id": fin_aid,
            "n_workers": LANE_B_L4_WORKER_COUNT,
            "pre_dispatch_project_effective_usd": pre_billing[
                "all_time_total_project_effective_usd"
            ],
            "rate_usd_per_hr": LANE_B_L4_RATE_USD_PER_HR,
            "reserved_upper_bound_usd": l4_spec.upper_bound_usd,
            "study_id": LANE_B_STUDY_ID,
            "study_subcap_usd": LANE_B_STUDY_SUBCAP_USD,
            "worker_elapsed_secs": [float(w["elapsed_sec"]) for w in worker_outputs],
        }
        results_doc, report_md = _aggregate_and_render_results_pure_stdlib(
            worker_outputs,
            manifest_doc=manifest_doc,
            manifest_sha=manifest_sha,
            fin_aid=fin_aid,
            shadow_gpu=shadow_gpu,
        )
        results_txt = json.dumps(results_doc, indent=2, sort_keys=True) + "\n"
        results_v1_1_local.write_text(results_txt, encoding="utf-8")
        results_sha = hashlib.sha256(results_v1_1_local.read_bytes()).hexdigest()

        report_local.write_text(report_md, encoding="utf-8")
        report_sha = hashlib.sha256(report_local.read_bytes()).hexdigest()
        verify_markdown_repo_hygiene([prereg_local, report_local])

        print(
            json.dumps(
                {
                    "decorated_timeout_sec": LANE_B_L4_WORKER_TIMEOUT_SEC,
                    "manifest_v1_1_sha256": manifest_sha,
                    "metered_upper_usd": fin_entry.get("metered_upper_usd"),
                    "modal_app_id": fin_aid,
                    "n_workers": LANE_B_L4_WORKER_COUNT,
                    "rate_usd_per_hr": LANE_B_L4_RATE_USD_PER_HR,
                    "report_markdown_sha256": report_sha,
                    "reserved_upper_bound_usd": l4_spec.upper_bound_usd,
                    "results_v1_1_sha256": results_sha,
                    "worker_elapsed_secs": [
                        float(w["elapsed_sec"]) for w in worker_outputs
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode != "cpu-preflight":
        raise ValueError(f"Unsupported mode: {mode!r}")

    guard, pre_billing = _init_shadow_billing_guard()
    active_aid = str(getattr(app, "app_id", "") or "")

    cpu_spec = BatchReservationSpec(
        study_id=LANE_B_STUDY_ID,
        stage="lane_b_multiscale_b10_cpu_preflight_v1_1",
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

    manifest_txt = str(res.pop("manifest_v1_1_json_text"))
    manifest_v1_1_local.write_text(manifest_txt, encoding="utf-8")
    act_manifest_sha = hashlib.sha256(manifest_v1_1_local.read_bytes()).hexdigest()
    if act_manifest_sha != res["manifest_v1_1_sha256"]:
        raise RuntimeError("Local manifest_v1_1 SHA-256 mismatch!")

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
    receipt_v1_1_local.write_text(receipt_txt, encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt_v1_1_local.read_bytes()).hexdigest()

    verify_preserved_v1_frozen_digests(REPO_ROOT)
    verify_markdown_repo_hygiene([prereg_local])

    print(
        json.dumps(
            {
                "ast_verified_l4_gpu_reserved_upper_bound_usd": res[
                    "ast_verified_gpu_worker_envelope"
                ]["reserved_upper_bound_usd"],
                "cpu_falsifier_receipt_v1_1_sha256": receipt_sha,
                "decorated_timeout_sec": LANE_B_CPU_PREFLIGHT_TIMEOUT_SEC,
                "elapsed_sec": res["elapsed_sec"],
                "gpu_dispatches_executed": 0,
                "manifest_v1_1_sha256": act_manifest_sha,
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
