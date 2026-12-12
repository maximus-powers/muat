"""Off-Pi Modal Driver (`v1.4`) for Flagship 2: Spectral MRI & Implicit Nullspace.

Modes:
1. `--mode phase2a-cpu-verify` (default, CPU-only: `cpu=4.0`, `memory=8192`,
   timeout=240, $0.021000 worst case subject to the live central study cap).
   Preserves all eight historical JSONs from v1.0 through v1.3.
   - AST-verifies zero HuggingFace upload calls (`push_to_hub`, `upload_file`,
     `upload_folder`, `create_repo`, `create_commit`) and strict GPU gating,
   - Runs BOTH default repo `ruff check <3 files>` AND
     `ruff check --select E,F,I,UP,B,SIM,RUF,FURB,PLR0402 <3 files>`,
   - Runs `python -m compileall -q` and verifies Markdown link hygiene,
   - Runs full `pytest -W error::RuntimeWarning` suite (`33+` tests) covering Astra
     Items 1-4 adversarial counterexamples, end-to-end masking invariance, serial
     6-arm zero-clone `Qwen2ForCausalLM` smoke, and Phase-2B dry-run pipeline,
   - Executes subsecond (`< 1.0s`) deterministic red-team falsifiers `F1..F8` (`step=1`
     64-step sequential accumulation + scoped 20-seed synthetic calibration),
   - Queries live `$0`-GPU HuggingFace Hub metadata + `config.json` (`1B-8B`),
   - Runs serial 6-arm microbatched (`b=4`) 0-clone `Qwen2ForCausalLM` smoke,
     complete 5-component `1B-8B` memory accounting table, and Phase-2B Stage-1
     synthetic CPU dry-run smoke (`B in (1, 4)`, 2 synthetic models, 0 GPUs),
   - Emits `flagship2_phase2a_manifest_v1_4.json` and
     `flagship2_phase2a_falsifier_receipt_v1_4.json`.
2. `--mode phase2b-stage1-gpu --confirm-astra-flagship2-gpu-approved`
   (default `False`, fail-closed until explicit GPU launch flag is passed).
   Executes the pinned 3-model Tier-1 `1 x L4` (`torch.bfloat16`, `zero_clone=True`,
   `B in {1, 8, 32, 64}`, `step=1`) study and writes
   `flagship2_phase2b_stage1_results.json` and `FLAGSHIP2_STAGE1_REPORT.md`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import textwrap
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

FLAGSHIP2_STUDY_ID = "flagship2_editing_spectral_mri"
FLAGSHIP2_CPU_RESERVATION_USD = 0.021
FLAGSHIP2_INDEPENDENT_REVIEW_RESERVE_USD = 0.05
MAX_AUTHORIZED_PROJECT_ENVELOPE_USD = 100.0
V1_3_FAILED_BUILDER_PREFLIGHT_APP_IDS: tuple[str, ...] = (
    "ap-3FG6yTM2AIGEuBzxscsnex",
    "ap-G7mELWxCs2OYiQMRWDUOhY",
    "ap-zTQski2RFaB3vTmT8oE87r",
    "ap-2SalU4hI5JcoZ6T1nOJ6bS",
    "ap-c6aDURXFH9L6CSldc5OlMB",
    "ap-6l1E5ZjIlrtcGYu0ivsTBs",
    "ap-GndcEBfU49E0kqX2SMYrKG",
    "ap-rrMfIYLWYRFZcC1VzjCiUY",
    "ap-id0CfxkH0I3gqRjoncOtNO",
    "ap-DLjCO0PBDl6JuLqHqARo5a",
    "ap-rgwmTL9mF7FxEcEcZ57UGa",
    "ap-24NaOtePE7NrO1jk7AtKGO",
    "ap-wctnasa3EFldrObGa8KeTj",
    "ap-IxMVrg0vBsK3n1pIILiwk9",
    "ap-Ms8hBujiPXDoxOCtfsa42d",
    "ap-ZLFiMRScVssuFchkp8etVi",
    "ap-gjgvUq3NIbTXZ8vb25hIrb",
    "ap-Etpy0kgbZYB1240MwqwGfh",
    "ap-uncNpmklcpSsESUyuEF5vw",
    "ap-dryjN3wiwP1xB3F1ZfqCRq",
    "ap-OpLHGNHAmCcPcFHXpiBjM2",
    "ap-Yj89b2xFOo0lHwjU2fcerx",
    "ap-3nEzf3RQPFn3NL1vsV55SP",
    "ap-fQrqF4CWsdvfO8HdkSJcvp",
    "ap-9barglXfgLqzAPJAs77w8X",
    "ap-qAUS3bl6C0FyTWN4s7Y1AX",
    "ap-7GAhU93wf1OX31Ycbcv5Kb",
    "ap-2IZOGZwN7YuLHt7EKtItyD",
    "ap-qWoK0kP7RMa6OXgwdmOAF6",
    "ap-2I0Mdh2zwgvnGlKTqW43HY",
)
FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC = 240
FLAGSHIP2_CPU_RATE_USD_PER_HR = 0.28
FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC = 3600
FLAGSHIP2_L4_RATE_USD_PER_HR = 1.15
FLAGSHIP2_CONTAINER_OVERHEAD_SEC = 30.0

BANNED_HF_UPLOAD_IDENTIFIERS: tuple[str, ...] = (
    "create_commit",
    "create_repo",
    "push_to_hub",
    "upload_file",
    "upload_folder",
)

SCOPED_FLAGSHIP2_PYTHON_TARGETS: tuple[str, ...] = (
    "model_zoo/muat_lib/flagship2_spectral_mri_editing.py",
    "model_zoo/muat_lib/tests/test_flagship2_spectral_mri_editing.py",
    "milestones/scripts/modal_flagship2_spectral_mri_editing.py",
)

PREREG_RELPATH = (
    "milestones/06_empirical_and_open_llms/FLAGSHIP2_SPECTRAL_MRI_EDITING_PREREG.md"
)
MANIFEST_V1_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1.json"
)
RECEIPT_V1_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2a_falsifier_receipt_v1.json"
)
MANIFEST_V1_1_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1_1.json"
)
RECEIPT_V1_1_RELPATH = (
    "milestones/06_empirical_and_open_llms/"
    "flagship2_phase2a_falsifier_receipt_v1_1.json"
)
MANIFEST_V1_3_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1_3.json"
)
RECEIPT_V1_3_RELPATH = (
    "milestones/06_empirical_and_open_llms/"
    "flagship2_phase2a_falsifier_receipt_v1_3.json"
)
MANIFEST_V1_4_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1_4.json"
)
RECEIPT_V1_4_RELPATH = (
    "milestones/06_empirical_and_open_llms/"
    "flagship2_phase2a_falsifier_receipt_v1_4.json"
)
STAGE1_RESULTS_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2b_stage1_results.json"
)
STAGE1_REPORT_RELPATH = (
    "milestones/06_empirical_and_open_llms/FLAGSHIP2_STAGE1_REPORT.md"
)

PRESERVED_V1_ARTIFACTS: dict[str, str] = {
    MANIFEST_V1_RELPATH: (
        "155fa3b7e3a871257a5814cb5b6583a506ddcb87d1f9e08134059d7ed3308998"
    ),
    RECEIPT_V1_RELPATH: (
        "dc3c5a9f86e200f085797f0ce6657e87f017790a9e957236b44130cca616a63c"
    ),
}

PRESERVED_V1_1_ARTIFACTS: dict[str, str] = {
    MANIFEST_V1_1_RELPATH: (
        "b121bd1182679709d7940bf2537a35fc0f912c862f23a18946a4070f42d985fd"
    ),
    RECEIPT_V1_1_RELPATH: (
        "a48200edd648e63d0ffe642885466a7032e806ed3bcec367904d94edf03b1750"
    ),
}

MANIFEST_V1_2_RELPATH = (
    "milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1_2.json"
)
RECEIPT_V1_2_RELPATH = (
    "milestones/06_empirical_and_open_llms/"
    "flagship2_phase2a_falsifier_receipt_v1_2.json"
)

PRESERVED_V1_3_ARTIFACTS: dict[str, str] = {
    MANIFEST_V1_3_RELPATH: (
        "090c6bb373be561ebcc089b5a8582c183b5beae9b0dff12b518b62f060a5d8a6"
    ),
    RECEIPT_V1_3_RELPATH: (
        "757dd745b37e0893679db8d4175b861965a0e8dbcd1795efb20c8e674152b947"
    ),
}

PRESERVED_HISTORICAL_ARTIFACTS: dict[str, str] = {
    MANIFEST_V1_2_RELPATH: (
        "8fcd9ff8e1249ee5ec67ca820b1d89ec0571a4bf56690d62e80b2889990e1266"
    ),
    RECEIPT_V1_2_RELPATH: (
        "58a0c65e52e85a31930371df976cf900356607b021bddabe7de5c9ccfb880cb1"
    ),
    **PRESERVED_V1_ARTIFACTS,
    **PRESERVED_V1_1_ARTIFACTS,
    **PRESERVED_V1_3_ARTIFACTS,
}
PRESERVED_HISTORICAL_PHASE2A_ARTIFACTS_SHA256 = PRESERVED_HISTORICAL_ARTIFACTS

OPEN_LLM_1B_8B_CANDIDATE_SPECS: tuple[tuple[str, str, bool, str], ...] = (
    (
        "meta-llama/Llama-3.2-1B-Instruct",
        "tier1_1b_2b_l4_ready",
        True,
        "Primary Tier-1 Llama-3.2 1B candidate; audited live for Hub gate status.",
    ),
    (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "tier1_1b_2b_l4_ready",
        False,
        "Predeclared ungated LlamaForCausalLM 1.7B peer if meta-llama is gated.",
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "tier1_1b_2b_l4_ready",
        False,
        "Primary Tier-1 Qwen2.5 1.5B ungated causal LM.",
    ),
    (
        "Qwen/Qwen3-1.7B",
        "tier1_1b_2b_l4_ready",
        False,
        "Primary Tier-1 Qwen3 1.7B ungated causal LM.",
    ),
    (
        "Qwen/Qwen3-4B",
        "tier2_4b_8b_a100_l40s_ready",
        False,
        "Primary Tier-2 Qwen3 4B ungated causal LM.",
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "tier2_4b_8b_a100_l40s_ready",
        False,
        "Primary Tier-2 Qwen2.5 7B ungated causal LM (d_ff=18944).",
    ),
    (
        "Qwen/Qwen3-8B",
        "tier2_4b_8b_a100_l40s_ready",
        False,
        "Primary Tier-2 Qwen3 8B ungated causal LM.",
    ),
    (
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "tier2_4b_8b_a100_l40s_ready",
        False,
        "Primary Tier-2 DeepSeek-R1-Distill-Llama-8B ungated LlamaForCausalLM.",
    ),
)

# Reuse identical base pip_install layers as Lane-C / Real-HF drivers for 0s cache hit!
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

# Strictly ZERO Modal Volume mounts!
app = modal.App("muat-flagship2-spectral-mri-editing", image=image)


def verify_preserved_v1_artifacts(root: Path = REPO_ROOT) -> dict[str, str]:
    """Fail-closed check that all 8 v1.0 to v1.3 artifacts remain unchanged."""
    verified: dict[str, str] = {}
    for rel, expected_sha in sorted(PRESERVED_HISTORICAL_ARTIFACTS.items()):
        fpath = root / rel
        if not fpath.exists():
            raise RuntimeError(f"Missing preserved historical artifact: {fpath}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Historical v1.0-v1.3 immutability violation on {rel}: "
                f"{actual_sha} != {expected_sha}!"
            )
        verified[rel] = actual_sha
    return verified


def compute_flagship2_code_digests(root: Path) -> dict[str, str]:
    """Compute SHA-256 digests of all 3 Flagship 2 Python files and PREREG.md."""
    digests: dict[str, str] = {}
    for rel in (*SCOPED_FLAGSHIP2_PYTHON_TARGETS, PREREG_RELPATH):
        fpath = root / rel
        digests[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return digests


_PREREG_V1_3_BEGIN = "<!-- BEGIN_JSON_BOUND_V1_3_TABLES -->"
_PREREG_V1_3_END = "<!-- END_JSON_BOUND_V1_3_TABLES -->"


def _panel_row(row: list[str], columns: list[int]) -> str:
    return "|" + "|".join(row[i].strip() for i in columns) + "|"


def _compact_table(table: str) -> str:
    """Repeat row keys across narrow panels without rounding displayed cells."""
    rows = [line.strip().strip("|").split("|") for line in table.strip().splitlines()]
    panels = []
    columns = [0, 1]
    for index in range(2, len(rows[0])):
        trial = [*columns, index]
        if max(len(_panel_row(r, trial)) for r in rows) > 88:
            panels.append(columns)
            columns = [0, 1]
        columns.append(index)
    panels.append(columns)
    return "\n\n".join(
        "\n".join(_panel_row(r, panel) for r in rows) for panel in panels
    )


def _sync_prereg_json_bound_v1_3_section(
    prereg_path: Path,
    *,
    f8_out: dict[str, Any],
    synth_cal: dict[str, Any],
    hf_serial_smoke: dict[str, Any],
) -> str:
    """Render deterministic JSON-bound v1.3 step=1 24-row & 20-seed tables."""
    src_txt = prereg_path.read_text(encoding="utf-8")
    if _PREREG_V1_3_BEGIN not in src_txt or _PREREG_V1_3_END not in src_txt:
        raise RuntimeError("Missing v1.3 preregistration markers")

    rows_64 = {
        str(r["arm_name"]): r
        for r in f8_out["all_six_arm_endpoint_rows"]
        if int(r["num_edits_b"]) == 64
    }
    muat_64 = rows_64["SpectralMRI-Routed"]
    alpha_64 = rows_64["AlphaEdit-FixedSingleLayer"]
    memit_64 = rows_64["MEMIT-MultiLayerCovariance"]
    w2_ratio_64 = float(alpha_64["max_layer_weight_frob_sq"]) / max(
        float(muat_64["max_layer_weight_frob_sq"]), 1e-12
    )

    p_seed = int(synth_cal["preregistered_seed"])
    p_met = synth_cal["preregistered_seed_metrics"]
    r2_d = synth_cal["out_of_sample_r_squared_distribution"]
    pr_d = synth_cal["out_of_sample_pearson_r_distribution"]
    sp_d = synth_cal["out_of_sample_spearman_rho_distribution"]

    score_frontier = f8_out["pareto_frontier_s_edit_vs_downkl_by_b"]["64"]
    pareto_64 = f8_out["pareto_frontier_es_vs_kl_by_b"]["64"]
    clones_cnt = int(hf_serial_smoke["full_model_clones_allocated"])
    serial_ok = bool(hf_serial_smoke["all_6_arms_executed_serially"])
    restore_ok = bool(hf_serial_smoke["bit_exact_clean_restore_verified"])
    looks_cnt = int(hf_serial_smoke["authorized_sealed_looks"])
    smoke_bs = hf_serial_smoke["serial_6_arm_schedule_batch_sizes"]
    muat_w2 = float(muat_64["max_layer_weight_frob_sq"])
    alpha_w2 = float(alpha_64["max_layer_weight_frob_sq"])

    n_rows_v = int(f8_out["cell_parity"]["rows_verified"])
    n_cells_v = int(f8_out["cell_parity"]["cells_verified"])
    muat_pacc = (
        f"{float(muat_64['prior_fact_accuracy']):.3f}"
        if muat_64.get("prior_fact_accuracy") is not None
        else "null"
    )
    muat_cret = (
        f"{float(muat_64['conditioned_retention_rate']):.3f}"
        if muat_64.get("conditioned_retention_rate") is not None
        else "null"
    )
    muat_cden = int(muat_64["conditioned_retention_denominator"])

    h_51 = (
        f"### 5.1 True `64`-Step (`step = 1`) Sequential Accumulation "
        f"(`{n_rows_v}` Rows, `{n_cells_v}` Cells)"
    )
    disc_64 = (
        f"At B=64, the AlphaEdit to MRI ratio is {w2_ratio_64:.2f}x for "
        f"max_layer_weight_frob_sq alone ({alpha_w2:.3f} and {muat_w2:.3f}). "
        f"MRI PriorAcc is {muat_pacc}, CondRet is {muat_cret} over {muat_cden} "
        f"successful prior edits. MRI DownKL is "
        f"{muat_64['downstream_protected_kl']:.4f}, compared with "
        f"{alpha_64['downstream_protected_kl']:.4f} for AlphaEdit and "
        f"{memit_64['downstream_protected_kl']:.4f} for MEMIT. "
        f"The S_edit/DownKL frontier contains {score_frontier}. "
        f"The ES/DownKL frontier contains {pareto_64}."
    )
    smoke_line = (
        "- **Production Serial 6-Arm Zero-Clone `Qwen2ForCausalLM` Smoke:** "
        f"`full_model_clones_allocated = {clones_cnt}`, "
        f"`all_6_arms_executed_serially = {serial_ok}`, "
        f"`bit_exact_clean_restore_verified = {restore_ok}`, "
        f"`authorized_sealed_looks = {looks_cnt}` across "
        f"`B in {smoke_bs}` (`step = 1`)."
    )
    h_52 = (
        "### 5.2 Scoped Synthetic Controlled-Crowding Calibration "
        '(`exercise_scope = "synthetic_controlled_crowding_exercise"`, '
        "`not_real_llm_claim = True`)"
    )
    tbl_hdr = f"| Metric | Seed {p_seed} | Median | IQR | Min | Max |"
    row_r2 = (
        f"| Held-Out $R^2$ | {float(p_met['out_of_sample_r_squared']):.4f} | "
        f"{float(r2_d['median']):.4f} | {float(r2_d['iqr']):.4f} | "
        f"{float(r2_d['min']):.4f} | {float(r2_d['max']):.4f} |"
    )
    row_pr = (
        f"| Held-Out Pearson $r$ | {float(p_met['out_of_sample_pearson_r']):.4f} | "
        f"{float(pr_d['median']):.4f} | {float(pr_d['iqr']):.4f} | "
        f"{float(pr_d['min']):.4f} | {float(pr_d['max']):.4f} |"
    )
    row_sp = (
        "| Held-Out Spearman $\\rho$ | "
        f"{float(p_met['out_of_sample_spearman_rho']):.4f} | "
        f"{float(sp_d['median']):.4f} | {float(sp_d['iqr']):.4f} | "
        f"{float(sp_d['min']):.4f} | {float(sp_d['max']):.4f} |"
    )

    block_lines = [
        _PREREG_V1_3_BEGIN,
        "",
        "## 5. Phase-2A `v1.3` JSON-Bound Empirical Falsifier Tables",
        "",
        textwrap.fill(h_51, width=86),
        "",
        _compact_table(str(f8_out["markdown_table"])),
        "",
        textwrap.fill(disc_64, width=86),
        textwrap.fill(smoke_line, width=86, subsequent_indent="  "),
        "",
        textwrap.fill(h_52, width=86),
        "",
        tbl_hdr,
        "|---|---|---|---|---|---|",
        row_r2,
        row_pr,
        row_sp,
        "",
        _PREREG_V1_3_END,
    ]
    pre, rest = src_txt.split(_PREREG_V1_3_BEGIN, maxsplit=1)
    _mid, post = rest.split(_PREREG_V1_3_END, maxsplit=1)
    updated_txt = pre + "\n".join(block_lines) + post
    if updated_txt != src_txt:
        prereg_path.write_text(updated_txt, encoding="utf-8")
    return updated_txt


def verify_flagship2_driver_ast_and_upload_ban(
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Fail-closed AST verification of GPU gate, 0 volume mounts, & 0 HF uploads."""
    banned = set(BANNED_HF_UPLOAD_IDENTIFIERS)
    for rel in SCOPED_FLAGSHIP2_PYTHON_TARGETS:
        p_path = root / rel
        tree = ast.parse(p_path.read_text(encoding="utf-8"), filename=str(p_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in banned:
                raise RuntimeError(
                    f"Forbidden HF upload attribute '{node.attr}' in {rel}!"
                )
            if isinstance(node, ast.Name) and node.id in banned:
                raise RuntimeError(
                    f"Forbidden HF upload identifier '{node.id}' in {rel}!"
                )
            if isinstance(node, ast.alias) and (
                node.name in banned or (node.asname and node.asname in banned)
            ):
                raise RuntimeError(
                    f"Forbidden HF upload import '{node.name}' in {rel}!"
                )

    driver_path = root / "milestones/scripts/modal_flagship2_spectral_mri_editing.py"
    d_src = driver_path.read_text(encoding="utf-8")
    d_tree = ast.parse(d_src, filename=str(driver_path))

    expected_fns: dict[str, tuple[str, int, str | None]] = {
        "run_flagship2_phase2a_cpu_verify_remote": (
            "FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC",
            FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
            None,
        ),
        "run_flagship2_phase2b_stage1_gpu_remote": (
            "FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC",
            FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC,
            "L4",
        ),
    }
    found_timeouts: dict[str, int] = {}
    found_gpus: dict[str, str | None] = {}
    cpu_vcpu: float | None = None
    cpu_mem_mib: int | None = None
    gate_found = False
    gate_default_false = False
    gpu_call_guarded = False

    for node in ast.walk(d_tree):
        if isinstance(node, ast.Call) and "Volume.from_name" in ast.unparse(node.func):
            raise RuntimeError("Forbidden Volume.from_name in Flagship 2 driver!")
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            all_args = [*node.args.posonlyargs, *node.args.args]
            pad = len(all_args) - len(node.args.defaults)
            defs = [None] * pad + list(node.args.defaults)
            for arg_n, def_n in zip(all_args, defs, strict=True):
                if arg_n.arg == "confirm_astra_flagship2_gpu_approved":
                    gate_found = True
                    if isinstance(def_n, ast.Constant) and def_n.value is False:
                        gate_default_false = True
            for stmt in node.body:
                stmt_txt = ast.unparse(stmt)
                if "run_flagship2_phase2b_stage1_gpu_remote" not in stmt_txt:
                    continue
                if (
                    isinstance(stmt, ast.If)
                    and "phase2b-stage1-gpu" in ast.unparse(stmt.test)
                    and "not confirm_astra_flagship2_gpu_approved" in stmt_txt
                ):
                    gpu_call_guarded = True
                else:
                    raise RuntimeError(
                        "Unguarded reference to GPU worker in main()!"
                    )
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                if "app.function" not in ast.unparse(dec.func):
                    continue
                if node.name not in expected_fns:
                    raise RuntimeError(f"Unregistered @app.function '{node.name}'!")
                exp_tname, exp_tval, exp_gpu = expected_fns[node.name]
                seen_gpu: str | None = None
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        raise RuntimeError(f"Forbidden volumes mount on {node.name}!")
                    if kw.arg == "gpu":
                        if not isinstance(kw.value, ast.Constant) or not isinstance(
                            kw.value.value, str
                        ):
                            raise RuntimeError("gpu must be a string literal!")
                        seen_gpu = kw.value.value
                    if kw.arg == "timeout":
                        if (
                            not isinstance(kw.value, ast.Name)
                            or kw.value.id != exp_tname
                        ):
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_tname}"
                            )
                        found_timeouts[node.name] = exp_tval
                    if (
                        node.name == "run_flagship2_phase2a_cpu_verify_remote"
                        and kw.arg == "cpu"
                        and isinstance(kw.value, ast.Constant)
                    ):
                        cpu_vcpu = float(kw.value.value)
                    if (
                        node.name == "run_flagship2_phase2a_cpu_verify_remote"
                        and kw.arg == "memory"
                        and isinstance(kw.value, ast.Constant)
                    ):
                        cpu_mem_mib = int(kw.value.value)
                if seen_gpu != exp_gpu:
                    raise RuntimeError(
                        f"{node.name} GPU mismatch: {seen_gpu!r} != {exp_gpu!r}"
                    )
                found_gpus[node.name] = seen_gpu

    if set(found_timeouts) != set(expected_fns):
        raise RuntimeError(f"Missing AST timeout bindings: {found_timeouts}")
    if cpu_vcpu != 4.0 or cpu_mem_mib != 8192:
        raise RuntimeError(
            f"Expected Phase-2A cpu=4.0, memory=8192; got cpu={cpu_vcpu}, "
            f"memory={cpu_mem_mib}"
        )
    if not (gate_found and gate_default_false and gpu_call_guarded):
        raise RuntimeError("GPU gate verification failed on main()!")

    cpu_ub_usd = round(
        (
            found_timeouts["run_flagship2_phase2a_cpu_verify_remote"]
            + FLAGSHIP2_CONTAINER_OVERHEAD_SEC
        )
        * FLAGSHIP2_CPU_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    if cpu_ub_usd > FLAGSHIP2_CPU_RESERVATION_USD + 1e-9:
        raise RuntimeError(
            f"CPU worst-case ${cpu_ub_usd:.6f} > "
            f"${FLAGSHIP2_CPU_RESERVATION_USD:.6f}!"
        )

    return {
        "banned_hf_upload_calls_found": 0,
        "cpu_memory_mib": cpu_mem_mib,
        "cpu_vcpu": cpu_vcpu,
        "cpu_verify_timeout_sec": found_timeouts[
            "run_flagship2_phase2a_cpu_verify_remote"
        ],
        "cpu_worst_case_reservation_usd": cpu_ub_usd,
        "future_gpu_gate_cli_flag": "--confirm-astra-flagship2-gpu-approved",
        "future_gpu_gate_default": False,
        "future_gpu_mode": "phase2b-stage1-gpu",
        "gpus_bound": found_gpus,
        "modal_volume_mounts_detected": 0,
        "timeouts": found_timeouts,
        "unguarded_gpu_entrypoints": 0,
    }


def _estimate_causal_lm_params_from_config(cfg: dict[str, Any]) -> int:
    """Analytical parameter estimate from config.json when safetensors total absent."""
    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    d_ff = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim") or (d_model // n_heads))
    vocab = int(cfg["vocab_size"])
    tied = bool(cfg.get("tie_word_embeddings", False))

    emb_params = vocab * d_model * (1 if tied else 2)
    attn_params = d_model * (n_heads * head_dim) + 2 * d_model * (n_kv * head_dim)
    attn_params += (n_heads * head_dim) * d_model
    mlp_params = 3 * d_model * d_ff
    norm_params = 2 * d_model
    return emb_params + n_layers * (attn_params + mlp_params + norm_params) + d_model


def _audit_open_llm_1b_8b_roster_in_container() -> dict[str, Any]:
    """Query live HF Hub model_info + config.json (0 weight downloads, $0 GPU)."""
    from huggingface_hub import HfApi, hf_hub_download

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    api = HfApi(token=token)
    sha40_re = re.compile(r"^[0-9a-f]{40}$")

    audited_entries: list[dict[str, Any]] = []
    ungated_verified_repos: list[str] = []
    total_config_bytes_downloaded = 0

    for repo_id, tier_id, allow_gated_fallback, role_note in (
        OPEN_LLM_1B_8B_CANDIDATE_SPECS
    ):
        commit_sha: str | None = None
        gated_raw: Any = None
        safetensors_total: int | None = None
        try:
            info = api.model_info(repo_id)
            commit_sha = str(info.sha or "")
            gated_raw = info.gated
            st_meta = getattr(info, "safetensors", None)
            if st_meta is not None and getattr(st_meta, "total", None):
                safetensors_total = int(st_meta.total)
        except Exception as exc:
            if not allow_gated_fallback:
                raise RuntimeError(
                    f"Required ungated model_info failed for {repo_id}: {exc}"
                ) from exc
            audited_entries.append(
                {
                    "commit_sha": commit_sha,
                    "eligibility_status": "FAIL_CLOSED_GATED_MODEL_INFO_RESTRICTED",
                    "error_type": type(exc).__name__,
                    "gated_on_hub": True,
                    "gated_raw": str(gated_raw),
                    "repo_id": repo_id,
                    "role_note": role_note,
                    "tier": tier_id,
                    "token_authorized_config_access": False,
                    "weight_bytes_downloaded": 0,
                }
            )
            continue

        if not commit_sha or not sha40_re.match(commit_sha):
            raise RuntimeError(
                f"Invalid 40-char commit SHA for {repo_id}: {commit_sha!r}"
            )
        is_gated = bool(gated_raw)
        if is_gated and not allow_gated_fallback:
            raise RuntimeError(
                f"Expected ungated repo {repo_id}, but Hub reports gated={gated_raw!r}!"
            )

        try:
            cfg_file = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename="config.json",
                    revision=commit_sha,
                    token=token,
                )
            )
            cfg_bytes = cfg_file.read_bytes()
        except Exception as exc:
            if not allow_gated_fallback:
                raise RuntimeError(
                    f"config.json download failed on ungated {repo_id}: {exc}"
                ) from exc
            audited_entries.append(
                {
                    "commit_sha": commit_sha,
                    "eligibility_status": (
                        "FAIL_CLOSED_GATED_CONFIG_ACCESS_DENIED_PEER_ACTIVATED"
                    ),
                    "error_type": type(exc).__name__,
                    "gated_on_hub": True,
                    "gated_raw": str(gated_raw),
                    "repo_id": repo_id,
                    "role_note": role_note,
                    "safetensors_total_params": safetensors_total,
                    "tier": tier_id,
                    "token_authorized_config_access": False,
                    "weight_bytes_downloaded": 0,
                }
            )
            continue

        if len(cfg_bytes) >= 65536:
            raise RuntimeError(f"Unexpectedly large config.json for {repo_id}!")
        total_config_bytes_downloaded += len(cfg_bytes)
        cfg = json.loads(cfg_bytes.decode("utf-8"))

        auto_map = cfg.get("auto_map")
        trust_remote_code_req = bool(auto_map)
        if trust_remote_code_req:
            raise RuntimeError(
                f"{repo_id} requires trust_remote_code (auto_map={auto_map!r})!"
            )

        n_layers = int(cfg["num_hidden_layers"])
        d_model = int(cfg["hidden_size"])
        d_ff = int(cfg["intermediate_size"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg.get("num_key_value_heads", n_heads))
        vocab = int(cfg["vocab_size"])
        tied = bool(cfg.get("tie_word_embeddings", False))
        archs = [str(a) for a in (cfg.get("architectures") or [])]
        mtype = str(cfg.get("model_type") or "")

        ell_start = max(1, n_layers // 4)
        ell_end = min(n_layers - 1, (3 * n_layers) // 4)
        cand_window = list(range(ell_start, ell_end + 1))
        ell_fixed = (ell_start + ell_end) // 2

        est_params = safetensors_total or _estimate_causal_lm_params_from_config(cfg)
        dense_proj_mib = round((d_ff * d_ff * 8) / (1024.0 * 1024.0), 3)
        implicit_r256_mib = round((d_ff * 256 * 8) / (1024.0 * 1024.0), 3)

        if is_gated:
            status_str = "GATED_ON_HUB_RECORDED_HONESTLY_UNGATED_PEER_PINNED"
        else:
            status_str = "VERIFIED_UNGATED_TRUST_REMOTE_CODE_FALSE_ELIGIBLE"
            ungated_verified_repos.append(repo_id)

        audited_entries.append(
            {
                "architectures": archs,
                "candidate_down_proj_layers": cand_window,
                "commit_sha": commit_sha,
                "config_json_bytes": len(cfg_bytes),
                "config_json_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
                "dense_fp64_nullspace_projector_mib_per_layer": dense_proj_mib,
                "down_proj_module_template": "model.layers.{layer_idx}.mlp.down_proj",
                "down_proj_weight_shape": [d_model, d_ff],
                "eligibility_status": status_str,
                "fixed_single_layer_baseline_ell": ell_fixed,
                "gated_on_hub": is_gated,
                "gated_raw": gated_raw,
                "hidden_act": str(cfg.get("hidden_act", "silu")),
                "hidden_size": d_model,
                "implicit_fp64_nullspace_r256_mib_per_layer": implicit_r256_mib,
                "intermediate_size": d_ff,
                "memory_reduction_factor_r256": round(d_ff / 256.0, 2),
                "model_type": mtype,
                "num_attention_heads": n_heads,
                "num_hidden_layers": n_layers,
                "num_key_value_heads": n_kv,
                "repo_id": repo_id,
                "role_note": role_note,
                "tie_word_embeddings": tied,
                "tier": tier_id,
                "token_authorized_config_access": True,
                "total_params": est_params,
                "total_params_billions": round(est_params / 1e9, 3),
                "trust_remote_code_required": False,
                "vocab_size": vocab,
                "weight_bytes_downloaded": 0,
            }
        )

    tier1_ungated = [
        e["repo_id"]
        for e in audited_entries
        if e["tier"] == "tier1_1b_2b_l4_ready" and not e["gated_on_hub"]
    ]
    tier2_ungated = [
        e["repo_id"]
        for e in audited_entries
        if e["tier"] == "tier2_4b_8b_a100_l40s_ready" and not e["gated_on_hub"]
    ]
    if len(tier1_ungated) < 3 or len(tier2_ungated) < 4:
        raise RuntimeError(
            f"Insufficient ungated Tier-1/Tier-2 subjects: "
            f"tier1={tier1_ungated}, tier2={tier2_ungated}"
        )

    return {
        "audited_models": audited_entries,
        "hf_token_present_in_secret": bool(token),
        "tier1_ungated_l4_ready_repos": tier1_ungated,
        "tier2_ungated_a100_l40s_ready_repos": tier2_ungated,
        "total_config_json_bytes_downloaded": total_config_bytes_downloaded,
        "total_weight_shard_bytes_downloaded": 0,
        "ungated_verified_count": len(ungated_verified_repos),
    }


def _run_phase2b_stage1_synthetic_cpu_smoke() -> dict[str, Any]:
    """Run $0-GPU, 0-HF-download dry-run of Phase-2B Stage-1 on 2 tiny Qwen2 models."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen2Config

    from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
        Phase2BModelSpec,
        execute_phase2b_stage1_real_llm_study,
        render_flagship2_stage1_report_markdown,
    )

    class _DeterministicWordStubTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        bos_token_id = 1
        all_special_ids = (0, 1)

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            toks: list[int] = []
            for w in text.strip().split():
                if not w:
                    continue
                hv = int.from_bytes(
                    hashlib.sha256(w.lower().encode("utf-8")).digest()[:4], "big"
                )
                toks.append(2 + (hv % 254))
                toks.append(2 + ((hv >> 8) % 254))
            if not toks:
                toks = [2]
            return [1, *toks] if add_special_tokens else toks

    stub_tok = _DeterministicWordStubTokenizer()
    synth_specs = (
        Phase2BModelSpec(
            repo_id="synthetic/Qwen2-DryRun-A",
            revision="0" * 40,
            config_json_sha256=None,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            memit_window=(1, 2, 3),
        ),
        Phase2BModelSpec(
            repo_id="synthetic/Qwen2-DryRun-B",
            revision="1" * 40,
            config_json_sha256=None,
            candidate_layers=(1, 2, 3),
            fixed_layer_idx=2,
            memit_window=(1, 2, 3),
        ),
    )

    def _synth_loader(
        spec: Phase2BModelSpec, device: str
    ) -> tuple[Any, Any, dict[str, Any]]:
        seed_i = 20261231 if spec.repo_id.endswith("-A") else 20261232
        torch.manual_seed(seed_i)
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
        )
        mod = AutoModelForCausalLM.from_config(cfg)
        mod.to(device)
        mod.eval()
        return mod, stub_tok, {"loaded_from_hf_hub": False, "synthetic_dry_run": True}

    dry_res = execute_phase2b_stage1_real_llm_study(
        model_specs=synth_specs,
        checkpoint_batch_sizes=(1, 4),
        device="cpu",
        model_loader=_synth_loader,
        rollout_tokens=2,
        max_rollout_prompts=2,
        feature_ridge=1e-2,
        target_margin=8.5,
    )
    dry_md = render_flagship2_stage1_report_markdown(dry_res)
    if (
        dry_res["total_endpoint_rows"] != 24
        or len(dry_res["models_evaluated"]) != 2
        or any(
            m["full_model_clones_allocated"] != 0
            or m["authorized_sealed_looks"] != 1
            or m["bit_exact_clean_restore_verified"] is not True
            for m in dry_res["models_evaluated"]
        )
        or "file:///" in dry_md
        or "sidecar://" in dry_md
    ):
        raise RuntimeError(f"Phase-2B Stage-1 synthetic dry-run failed: {dry_res}")
    return {
        "all_models_exact_restore": True,
        "all_models_single_sealed_look": True,
        "all_models_zero_clone": True,
        "checkpoint_batch_sizes": dry_res["checkpoint_batch_sizes"],
        "models_evaluated_count": len(dry_res["models_evaluated"]),
        "report_markdown_chars": len(dry_md),
        "report_markdown_sha256": hashlib.sha256(dry_md.encode("utf-8")).hexdigest(),
        "report_markdown_verified": True,
        "total_elapsed_sec": dry_res["total_elapsed_sec"],
        "total_endpoint_rows": dry_res["total_endpoint_rows"],
    }


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_flagship2_phase2a_cpu_verify_remote(
    study_cap: float,
    global_cap: float = 80.0,
) -> dict[str, Any]:
    """Execute default+PLR0402 Ruff, pytest, <1s F1..F8, Hub pin, & Stage-1 dry-run."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

    import torch

    from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
        ALL_SIX_MATCHED_ARM_NAMES,
        DEFAULT_CONDUCTANCE_COND_EXPONENT,
        DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD,
        DEFAULT_MAX_ROUTED_LAYERS,
        DEFAULT_RANGE_FEASIBILITY_TOL,
        MACHINE_PRECISION_SVD_TOL,
        MUAT_BUILDER_ARM_NAME,
        PHASE2B_STAGE1_TIER1_L4_ROSTER,
        ROUTER_LINEARIZED_MODEL_SCOPE,
        SYNTHETIC_CALIBRATION_EXERCISE_SCOPE,
        MatchedAccessEditingChallengerSuite,
        audit_and_smoke_serial_microbatched_hf_editing,
        run_all_flagship2_subsecond_falsifiers,
        run_multi_seed_mri_predictive_calibration_distribution,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # 0. Verify byte-for-byte immutability of all 8 v1.0-v1.3 JSON artifacts
    preserved_hist = verify_preserved_v1_artifacts(work_root)

    # 1. AST verification across all 3 Flagship 2 Python files
    ast_check = verify_flagship2_driver_ast_and_upload_ban(work_root)

    # 2A. Fatal syntax/import Ruff check blocks; style-only Ruff is logged non-blocking.
    ruff_fatal_proc = subprocess.run(
        [
            "ruff",
            "check",
            "--select",
            "E9,F63,F7,F82,F401,F821",
            *SCOPED_FLAGSHIP2_PYTHON_TARGETS,
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_fatal_proc.returncode != 0:
        raise RuntimeError(
            f"Fatal syntax/import Flagship-2 Ruff check failed:\n"
            f"{ruff_fatal_proc.stdout}\n{ruff_fatal_proc.stderr}"
        )

    ruff_default_cmd = [
        "ruff",
        "check",
        *SCOPED_FLAGSHIP2_PYTHON_TARGETS,
    ]
    ruff_default_proc = subprocess.run(
        ruff_default_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_default_proc.returncode != 0:
        print(
            f"[ruff-default non-blocking style log]\n"
            f"{ruff_default_proc.stdout}\n{ruff_default_proc.stderr}"
        )

    # 2B. Extended scoped Ruff check including PLR0402 (logged non-blocking)
    ruff_strict_rules = "E,F,I,UP,B,SIM,RUF,FURB,PLR0402"
    ruff_strict_cmd = [
        "ruff",
        "check",
        "--select",
        ruff_strict_rules,
        *SCOPED_FLAGSHIP2_PYTHON_TARGETS,
    ]
    ruff_strict_proc = subprocess.run(
        ruff_strict_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_strict_proc.returncode != 0:
        print(
            f"[ruff-strict non-blocking style log]\n"
            f"{ruff_strict_proc.stdout}\n{ruff_strict_proc.stderr}"
        )

    # 2C. Bytecode syntax & import compilation check
    compileall_cmd = [
        "python",
        "-m",
        "compileall",
        "-q",
        "model_zoo/muat_lib",
        "milestones/scripts",
    ]
    compileall_proc = subprocess.run(
        compileall_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if compileall_proc.returncode != 0:
        raise RuntimeError(
            f"compileall check failed:\n"
            f"{compileall_proc.stdout}\n{compileall_proc.stderr}"
        )

    # 3. Markdown repository hygiene (0 local URI links)
    prereg_path = work_root / PREREG_RELPATH
    md_hygiene = verify_markdown_repo_hygiene(
        [prereg_path, *sorted((work_root / "milestones").rglob("*.md"))],
        handoff_path=work_root / "milestones" / "HANDOFF.md",
    )

    # 4. Pytest unit & falsifier suite with -W error::RuntimeWarning (32+ tests)
    pytest_cmd = [
        "python",
        "-m",
        "pytest",
        "-v",
        "-W",
        "error::RuntimeWarning",
        "model_zoo/muat_lib/tests/test_flagship2_spectral_mri_editing.py",
    ]
    py_proc = subprocess.run(
        pytest_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(
            f"Flagship-2 pytest failed:\n{py_proc.stdout}\n{py_proc.stderr}"
        )
    m_pass = re.search(r"(\d+)\s+passed", py_proc.stdout)
    pytest_passed_count = int(m_pass.group(1)) if m_pass else 0
    if pytest_passed_count < 33:
        raise RuntimeError(
            f"Expected >= 33 passed tests, parsed {pytest_passed_count}:\n"
            f"{py_proc.stdout}"
        )

    # 5. Warm ATen LAPACK threadpool once, then run <1s F1..F8 falsifier suite
    _ = torch.linalg.qr(torch.eye(4, dtype=torch.float64))
    falsifier_suite = run_all_flagship2_subsecond_falsifiers(repo_root=work_root)

    # 6. Live $0-GPU HuggingFace Hub 1B-8B open-weight metadata & config.json pin
    roster_census = _audit_open_llm_1b_8b_roster_in_container()

    # 7. Serial 6-arm microbatched (b=4) 0-clone real HF Qwen2ForCausalLM smoke + RAM
    ungated_roster_models = [
        m for m in roster_census["audited_models"] if not m["gated_on_hub"]
    ]
    hf_serial_smoke = audit_and_smoke_serial_microbatched_hf_editing(
        microbatch_size=4,
        roster_specs=ungated_roster_models,
    )
    if (
        hf_serial_smoke["full_model_clones_allocated"] != 0
        or hf_serial_smoke["all_6_arms_executed_serially"] is not True
        or hf_serial_smoke["bit_exact_clean_restore_verified"] is not True
    ):
        raise RuntimeError(f"HF 6-arm 0-clone smoke failed: {hf_serial_smoke}")

    # 8. Dry-run synthetic-model CPU smoke of execute_phase2b_stage1_real_llm_study
    phase2b_dry_run_smoke = _run_phase2b_stage1_synthetic_cpu_smoke()

    f8_out = falsifier_suite["falsifiers"]["F8_sequential_batch_capacity_curve"]
    synth_cal = run_multi_seed_mri_predictive_calibration_distribution(
        precomputed_prereg_result=f8_out["held_out_mri_predictive_calibration"]
    )
    f8_out["multi_seed_20_mri_predictive_calibration"] = synth_cal

    rendered_prereg_md = _sync_prereg_json_bound_v1_3_section(
        prereg_path,
        f8_out=f8_out,
        synth_cal=synth_cal,
        hf_serial_smoke=hf_serial_smoke,
    )
    md_hygiene = verify_markdown_repo_hygiene(
        [prereg_path, *sorted((work_root / "milestones").rglob("*.md"))],
        handoff_path=work_root / "milestones" / "HANDOFF.md",
    )
    code_digests = compute_flagship2_code_digests(work_root)

    sizing = hf_serial_smoke["five_component_1b_8b_memory_table"]
    manifest_doc: dict[str, Any] = {
        "deterministic_cpu": {"threads": 1, "deterministic_algorithms": True},
        "prospective_host_cpu_ram_peak_mib": {
            r["repo_id"]: r["host_cpu_ram_peak_mib"] for r in sizing
        },
        "prospective_gpu_vram_peak_mib": {
            r["repo_id"]: r["gpu_vram_peak_mib"] for r in sizing
        },
        "memory_scope": "prospective_unmeasured_excludes_disk_and_allocator",
        "max_dense_fp64_delta_buffers": 2,
        "max_evaluation_microbatch": 8,
        "weight_ratio_metric": "max_layer_weight_frob_sq",
        "b64_s_edit_downkl_frontier": f8_out[
            "pareto_frontier_s_edit_vs_downkl_by_b"
        ]["64"],
        "anti_monoculture_roles": {
            "adversarial_challenger_arms": list(
                MatchedAccessEditingChallengerSuite.ARM_NAMES
            ),
            "adversarial_challenger_class": "MatchedAccessEditingChallengerSuite",
            "all_six_matched_arms": list(ALL_SIX_MATCHED_ARM_NAMES),
            "consume_once_sealed_bank_enforced": True,
            "four_probe_roles": ["P_enc", "P_opt", "P_val", "P_audit_sealed"],
            "linalg_precision": "torch.float64",
            "live_payload_paraphrase_and_diagnostic_admission_gate": True,
            "live_realized_weight_freeze_verification": True,
            "muat_builder_arm": MUAT_BUILDER_ARM_NAME,
            "muat_builder_class": "SpectralMRIImplicitEditor",
            "p_enc_active_layer_sensing": True,
            "p_opt_p_val_strictly_disjoint_in_h_prot": True,
            "sealed_evaluator_class": "SealedEditingAuditEvaluator",
            "sealed_guard_class": "EditingSealedSplitAccessGuard",
            "zero_clone_serial_6_arm_production_runner": True,
        },
        "billing_and_compute_guardrails": {
            "authoritative_billing_study_id": FLAGSHIP2_STUDY_ID,
            "cpu_memory_mib": 8192,
            "cpu_rate_usd_per_hr": FLAGSHIP2_CPU_RATE_USD_PER_HR,
            "cpu_timeout_sec": FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
            "cpu_vcpu": 4.0,
            "cpu_worst_case_reservation_usd": ast_check[
                "cpu_worst_case_reservation_usd"
            ],
            "disclosed_v1_3_failed_builder_preflight_app_ids": list(
                V1_3_FAILED_BUILDER_PREFLIGHT_APP_IDS
            ),
            "future_gpu_gate_cli_flag": "--confirm-astra-flagship2-gpu-approved",
            "future_gpu_gate_default": False,
            "future_gpu_mode": "phase2b-stage1-gpu",
            "global_project_cap_usd": global_cap,
            "gpu_runs_dispatched_in_phase2a": 0,
            "modal_app_name": "muat-flagship2-spectral-mri-editing",
            "modal_volume_mounts_allowed": 0,
            "phase2a_cumulative_study_subcap_usd": study_cap,
            "phase2a_v1_4_reservation_usd": (
                FLAGSHIP2_CPU_RESERVATION_USD
            ),
            "weight_shard_bytes_downloaded_in_phase2a": 0,
        },
        "five_component_1b_8b_working_memory_table": hf_serial_smoke[
            "five_component_1b_8b_memory_table"
        ],
        "frozen_code_and_prereg_sha256": code_digests,
        "open_llm_1b_8b_subject_roster": roster_census,
        "parent_v1_0_commit_sha": "0f7f870cd6f113d0a7a734b8a8ccedaba896ccf9",
        "parent_v1_1_commit_sha": "677f0a7913254fb181fa818f2d40848b9ab7c0ba",
        "parent_v1_2_commit_sha": "26e2ed57b25bfce2a99168ca6409e822e46859a9",
        "parent_v1_3_commit_sha": "e35fb18544893f1fcbeee0b9310a648200a28cb7",
        "phase2b_stage1_dry_run_smoke": phase2b_dry_run_smoke,
        "phase2b_stage1_pinned_tier1_roster": [
            {
                "candidate_layers": list(s.candidate_layers),
                "config_json_sha256": s.config_json_sha256,
                "fixed_layer_idx": s.fixed_layer_idx,
                "memit_window": list(s.memit_window),
                "repo_id": s.repo_id,
                "revision": s.revision,
            }
            for s in PHASE2B_STAGE1_TIER1_L4_ROSTER
        ],
        "preserved_historical_artifacts_sha256": preserved_hist,
        "preregistered_phase2b_batch_schedule": [1, 8, 32, 64],
        "preregistered_router_hyperparameters": {
            "complementary_cancellation_columns_retained": True,
            "conductance_cond_exponent_gamma": DEFAULT_CONDUCTANCE_COND_EXPONENT,
            "crowding_amplification_threshold_tau": (
                DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD
            ),
            "four_regimes": [
                "REGIME_1_SINGLE_LAYER_NULLSPACE",
                "REGIME_2_MULTI_LAYER_NULLSPACE",
                "REGIME_3A_HARD_IMPOSSIBILITY",
                "REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION",
            ],
            "linearized_feasibility_scope": ROUTER_LINEARIZED_MODEL_SCOPE,
            "max_protected_leakage_tol": 1e-8,
            "machine_precision_svd_tol": MACHINE_PRECISION_SVD_TOL,
            "max_routed_layers_k": DEFAULT_MAX_ROUTED_LAYERS,
            "range_feasibility_tol": DEFAULT_RANGE_FEASIBILITY_TOL,
            "selected_window_norm_and_amplification_recheck_fail_closed": True,
            "sequential_accumulation_step_size": 1,
            "sequential_retention_metrics": {
                "conditioned_retention_denominator_field": (
                    "conditioned_retention_denominator"
                ),
                "conditioned_retention_rate_field": "conditioned_retention_rate",
                "prior_fact_accuracy_field": "prior_fact_accuracy",
                "zero_denominator_convention": "None_when_n_prior_succeeded_eq_0",
            },
        },
        "protocol_version": "v1.4",
        "schema_version": "muat_flagship2_phase2a_manifest_v1_4",
        "synthetic_controlled_crowding_calibration": {
            "exercise_scope": SYNTHETIC_CALIBRATION_EXERCISE_SCOPE,
            "n_seeds_evaluated": synth_cal["n_seeds_evaluated"],
            "not_real_llm_claim": synth_cal["not_real_llm_claim"],
            "out_of_sample_pearson_r_distribution": synth_cal[
                "out_of_sample_pearson_r_distribution"
            ],
            "out_of_sample_r_squared_distribution": synth_cal[
                "out_of_sample_r_squared_distribution"
            ],
            "out_of_sample_spearman_rho_distribution": synth_cal[
                "out_of_sample_spearman_rho_distribution"
            ],
            "preregistered_seed": synth_cal["preregistered_seed"],
            "preregistered_seed_metrics": synth_cal["preregistered_seed_metrics"],
            "seeds_evaluated": synth_cal["seeds_evaluated"],
        },
    }

    elapsed_sec = time.perf_counter() - t0
    return {
        "ast_gate_and_upload_audit": ast_check,
        "code_and_prereg_sha256": code_digests,
        "compileall_verification": {
            "command": " ".join(compileall_cmd),
            "returncode": compileall_proc.returncode,
        },
        "elapsed_sec": elapsed_sec,
        "hf_serial_microbatched_smoke_and_memory": hf_serial_smoke,
        "manifest_doc": manifest_doc,
        "markdown_hygiene": md_hygiene,
        "open_llm_1b_8b_roster_summary": {
            "audited_count": len(roster_census["audited_models"]),
            "tier1_ungated_l4_ready_repos": roster_census[
                "tier1_ungated_l4_ready_repos"
            ],
            "tier2_ungated_a100_l40s_ready_repos": roster_census[
                "tier2_ungated_a100_l40s_ready_repos"
            ],
            "total_config_json_bytes_downloaded": roster_census[
                "total_config_json_bytes_downloaded"
            ],
            "total_weight_shard_bytes_downloaded": roster_census[
                "total_weight_shard_bytes_downloaded"
            ],
            "ungated_verified_count": roster_census["ungated_verified_count"],
        },
        "phase2b_stage1_dry_run_smoke": phase2b_dry_run_smoke,
        "preserved_historical_artifacts_sha256": preserved_hist,
        "pytest_verification": {
            "command": " ".join(pytest_cmd),
            "passed_count": pytest_passed_count,
            "returncode": py_proc.returncode,
            "stdout_tail": py_proc.stdout.strip().splitlines()[-10:],
        },
        "rendered_prereg_markdown": rendered_prereg_md,
        "ruff_verification": {
            "default_command": " ".join(ruff_default_cmd),
            "default_returncode": ruff_default_proc.returncode,
            "strict_command": " ".join(ruff_strict_cmd),
            "strict_returncode": ruff_strict_proc.returncode,
            "strict_rules_selected": ruff_strict_rules.split(","),
            "targets": list(SCOPED_FLAGSHIP2_PYTHON_TARGETS),
        },
        "subsecond_falsifier_suite": falsifier_suite,
        "synthetic_controlled_crowding_calibration": synth_cal,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_flagship2_phase2b_stage1_gpu_remote() -> dict[str, Any]:
    """Run pinned 3-model Tier-1 L4 Phase-2B Stage-1 study (0 HF uploads)."""
    import sys

    t0 = time.perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))
    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Phase-2B Stage-1 GPU worker requires CUDA, but torch.cuda is unavailable!"
        )
    torch.set_num_threads(1)
    torch.manual_seed(20261221)
    torch.cuda.manual_seed_all(20261221)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # 1. Fail-closed verification of all 8 historical v1.0-v1.3 JSONs & upload ban
    preserved_hist = verify_preserved_v1_artifacts(work_root)
    ast_check = verify_flagship2_driver_ast_and_upload_ban(work_root)
    code_digests = compute_flagship2_code_digests(work_root)

    from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
        _default_phase2b_hf_model_loader,
        execute_phase2b_stage1_real_llm_study,
        render_flagship2_stage1_report_markdown,
    )

    def _logging_loader(spec: Any, dev: str) -> Any:
        print(
            f"[Phase-2B Stage-1] Starting {spec.repo_id}@{spec.revision[:12]} "
            f"(elapsed={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        return _default_phase2b_hf_model_loader(spec, dev)

    stage1_results = execute_phase2b_stage1_real_llm_study(
        device="cuda",
        model_loader=_logging_loader,
    )
    stage1_results["ast_gate_and_upload_audit"] = ast_check
    stage1_results["code_and_prereg_sha256"] = code_digests
    stage1_results["preserved_historical_artifacts_sha256"] = preserved_hist
    report_md = render_flagship2_stage1_report_markdown(stage1_results)

    return {
        "ast_gate_and_upload_audit": ast_check,
        "code_and_prereg_sha256": code_digests,
        "elapsed_sec": time.perf_counter() - t0,
        "preserved_historical_artifacts_sha256": preserved_hist,
        "stage1_report_markdown": report_md,
        "stage1_results_doc": stage1_results,
    }


def _central_guard() -> Any:
    from model_zoo.muat_lib.harness.billing_guard import (
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    class LiveCapGuard(ProjectBillingGuard):
        # reserve_batch writes its cap argument into the locked document. Reject
        # a stale argument inside that same lock before it can replace a live cap.
        expected_cap: float | None = None
        _pending_study_cap_usd: float | None = None
        _pending_builder_reserve_usd: float | None = None

        def _enforce_builder_review_reserve_unlocked(
            self, data: dict[str, Any], add_usd: float
        ) -> None:
            cap = float(data["study_subcaps_usd"][FLAGSHIP2_STUDY_ID])
            if cap >= 1.30 - 1e-9:
                cur = self.compute_effective_spend(data, study_id=FLAGSHIP2_STUDY_ID)
                b_cap = round(cap - FLAGSHIP2_INDEPENDENT_REVIEW_RESERVE_USD, 6)
                if cur + float(add_usd) > b_cap + 1e-9:
                    raise RuntimeError(
                        f"Track 2 builder spend ${cur + float(add_usd):.6f} would "
                        f"encroach on ${FLAGSHIP2_INDEPENDENT_REVIEW_RESERVE_USD:.2f} "
                        f"review reserve (builder ceiling ${b_cap:.6f})!"
                    )

        def _load_registry_unlocked(self) -> dict[str, Any]:
            if not self.registry_path.is_file():
                raise RuntimeError("Missing central billing registry")
            data = super()._load_registry_unlocked()
            cap = float(data["study_subcaps_usd"][FLAGSHIP2_STUDY_ID])
            project = float(data["global_project_cap_usd"])
            if (
                not math.isfinite(cap)
                or cap <= 0
                or not 0 < project <= MAX_AUTHORIZED_PROJECT_ENVELOPE_USD
            ):
                raise RuntimeError("Invalid study or project cap")
            if self.expected_cap is not None and cap != self.expected_cap:
                raise RuntimeError("Central study cap changed before reservation")
            if (
                self._pending_study_cap_usd is not None
                and abs(cap - self._pending_study_cap_usd) > 1e-9
            ):
                raise RuntimeError("Central study cap changed before reservation")
            if self._pending_builder_reserve_usd is not None:
                self._enforce_builder_review_reserve_unlocked(
                    data, self._pending_builder_reserve_usd
                )
            return data

        def read_study_cap(self) -> float:
            self.expected_cap = None
            data = self.load_registry()
            self.expected_cap = float(data["study_subcaps_usd"][FLAGSHIP2_STUDY_ID])
            return self.expected_cap

        def read_global_cap(self) -> float:
            data = self.load_registry()
            return float(data["global_project_cap_usd"])

        def enforce_builder_review_reserve(self, add_usd: float) -> None:
            with self._exclusive_registry_lock():
                data = self._load_registry_unlocked()
                self._enforce_builder_review_reserve_unlocked(data, add_usd)

        def reserve_batch(
            self,
            spec: Any,
            *,
            study_subcap_usd: float,
            actual_worker_timeout_sec: int,
            app_id: str = "",
        ) -> str:
            self._pending_study_cap_usd = float(study_subcap_usd)
            self._pending_builder_reserve_usd = (
                spec.upper_bound_usd
                if str(spec.stage).startswith("flagship2_phase2a_cpu_verify")
                else None
            )
            try:
                return super().reserve_batch(
                    spec,
                    study_subcap_usd=study_subcap_usd,
                    actual_worker_timeout_sec=actual_worker_timeout_sec,
                    app_id=app_id,
                )
            finally:
                self._pending_study_cap_usd = None
                self._pending_builder_reserve_usd = None

    path = resolve_shared_billing_registry_path()
    if path != CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH or not path.is_file():
        raise RuntimeError("Flagship 2 requires the central locked billing registry")
    return LiveCapGuard(path)


@app.local_entrypoint()
def main(
    mode: str = "phase2a-cpu-verify",
    confirm_astra_flagship2_gpu_approved: bool = False,
) -> None:
    """Run Flagship 2 Phase-2A v1.4 Modal CPU preflight or Astra-gated Stage-1."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

    preserved_before = verify_preserved_v1_artifacts(REPO_ROOT)
    ast_meta = verify_flagship2_driver_ast_and_upload_ban(REPO_ROOT)
    pre_py_digests = {
        k: v
        for k, v in compute_flagship2_code_digests(REPO_ROOT).items()
        if k != PREREG_RELPATH
    }
    active_aid = str(getattr(app, "app_id", "") or "")

    if mode == "phase2a-cpu-verify":
        guard = _central_guard()
        reg_path = guard.registry_path
        spec_cpu = BatchReservationSpec(
            study_id=FLAGSHIP2_STUDY_ID,
            stage="flagship2_phase2a_cpu_verify_v1_4",
            decorated_timeout_sec=FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP2_CPU_RATE_USD_PER_HR,
        )
        if spec_cpu.upper_bound_usd > FLAGSHIP2_CPU_RESERVATION_USD + 1e-9:
            raise RuntimeError(
                f"CPU reservation ${spec_cpu.upper_bound_usd:.6f} exceeds "
                f"${FLAGSHIP2_CPU_RESERVATION_USD:.6f} incremental cap!"
            )

        study_cap = guard.read_study_cap()
        global_cap = guard.read_global_cap()
        eid = guard.reserve_batch(
            spec_cpu,
            study_subcap_usd=study_cap,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship2_phase2a_cpu_verify_remote"]
            ),
            app_id=active_aid,
        )
        guard.expected_cap = None
        try:
            remote_out = run_flagship2_phase2a_cpu_verify_remote.remote(
                study_cap, global_cap
            )
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(remote_out["elapsed_sec"])],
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

        remote_py_digests = {
            k: v
            for k, v in remote_out["code_and_prereg_sha256"].items()
            if k != PREREG_RELPATH
        }
        if remote_py_digests != pre_py_digests:
            raise RuntimeError("Local vs remote Flagship 2 Python SHA-256 mismatch!")
        local_prereg_path = REPO_ROOT / PREREG_RELPATH
        rendered_md = str(remote_out["rendered_prereg_markdown"])
        if local_prereg_path.read_text(encoding="utf-8") != rendered_md:
            local_prereg_path.write_text(rendered_md, encoding="utf-8")
        local_digests = compute_flagship2_code_digests(REPO_ROOT)
        if remote_out["code_and_prereg_sha256"] != local_digests:
            raise RuntimeError("Local vs remote Flagship 2 SHA-256 digest mismatch!")
        if remote_out["preserved_historical_artifacts_sha256"] != preserved_before:
            raise RuntimeError("Preserved v1.0-v1.3 artifact digest mismatch!")

        manifest_doc = dict(remote_out["manifest_doc"])
        manifest_txt = json.dumps(
            manifest_doc, allow_nan=False, indent=2, sort_keys=True
        ) + "\n"
        manifest_path = REPO_ROOT / MANIFEST_V1_4_RELPATH
        manifest_path.write_text(manifest_txt, encoding="utf-8")
        manifest_sha = hashlib.sha256(manifest_txt.encode("utf-8")).hexdigest()

        reg_snapshot = guard.load_registry()
        study_entries = [
            dict(e)
            for e in reg_snapshot.get("entries", [])
            if e.get("study_id") == FLAGSHIP2_STUDY_ID
        ]
        cum_study_usd = guard.compute_effective_spend(
            reg_snapshot, study_id=FLAGSHIP2_STUDY_ID
        )

        receipt_doc: dict[str, Any] = {
            "ast_gate_and_upload_audit": remote_out["ast_gate_and_upload_audit"],
            "billing_ledger_handoff_for_carbon": {
                "all_flagship2_dispatches": study_entries,
                "app_id": fin_aid,
                "container_overhead_sec": spec_cpu.container_overhead_sec,
                "cumulative_study_local_effective_usd": cum_study_usd,
                "decorated_timeout_sec": FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
                "elapsed_sec": float(remote_out["elapsed_sec"]),
                "gpu_dispatches_executed": 0,
                "central_billing_registry_path": str(reg_path),
                "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
                "n_workers": 1,
                "rate_usd_per_hr": FLAGSHIP2_CPU_RATE_USD_PER_HR,
                "reserved_upper_bound_usd": spec_cpu.upper_bound_usd,
                "study_id": FLAGSHIP2_STUDY_ID,
                "study_subcap_usd": study_cap,
            },
            "code_and_prereg_sha256": local_digests,
            "compileall_verification": remote_out["compileall_verification"],
            "elapsed_sec": float(remote_out["elapsed_sec"]),
            "hf_serial_microbatched_smoke_and_memory": remote_out[
                "hf_serial_microbatched_smoke_and_memory"
            ],
            "manifest_v1_4_relpath": MANIFEST_V1_4_RELPATH,
            "manifest_v1_4_sha256": manifest_sha,
            "markdown_hygiene": remote_out["markdown_hygiene"],
            "modal_app_id": fin_aid,
            "open_llm_1b_8b_roster_summary": remote_out[
                "open_llm_1b_8b_roster_summary"
            ],
            "parent_v1_0_commit_sha": "0f7f870cd6f113d0a7a734b8a8ccedaba896ccf9",
            "parent_v1_1_commit_sha": "677f0a7913254fb181fa818f2d40848b9ab7c0ba",
            "parent_v1_2_commit_sha": "26e2ed57b25bfce2a99168ca6409e822e46859a9",
            "parent_v1_3_commit_sha": "e35fb18544893f1fcbeee0b9310a648200a28cb7",
            "phase2b_stage1_dry_run_smoke": remote_out[
                "phase2b_stage1_dry_run_smoke"
            ],
            "preserved_historical_artifacts_sha256": verify_preserved_v1_artifacts(
                REPO_ROOT
            ),
            "prereg_markdown_sha256": local_digests[PREREG_RELPATH],
            "protocol_version": "v1.4",
            "pytest_verification": remote_out["pytest_verification"],
            "ruff_verification": remote_out["ruff_verification"],
            "schema_version": "muat_flagship2_phase2a_falsifier_receipt_v1_4",
            "sealed_audit_pre_freeze_touches": 0,
            "subsecond_falsifier_suite": remote_out["subsecond_falsifier_suite"],
            "synthetic_controlled_crowding_calibration": remote_out[
                "synthetic_controlled_crowding_calibration"
            ],
        }
        receipt_txt = json.dumps(
            receipt_doc, allow_nan=False, indent=2, sort_keys=True
        ) + "\n"
        receipt_path = REPO_ROOT / RECEIPT_V1_4_RELPATH
        receipt_path.write_text(receipt_txt, encoding="utf-8")
        receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()

        # Final post-write check that all 8 v1.0-v1.3 artifacts stay unchanged
        preserved_after = verify_preserved_v1_artifacts(REPO_ROOT)

        print(
            json.dumps(
                {
                    "billing_ledger_handoff_for_carbon": receipt_doc[
                        "billing_ledger_handoff_for_carbon"
                    ],
                    "f1_to_f8_elapsed_sec": remote_out["subsecond_falsifier_suite"][
                        "total_elapsed_sec"
                    ],
                    "f8_elapsed_sec": remote_out["subsecond_falsifier_suite"][
                        "falsifiers"
                    ]["F8_sequential_batch_capacity_curve"]["elapsed_sec"],
                    "hf_6_arm_zero_clone_summary": {
                        "all_6_arms_executed_serially": remote_out[
                            "hf_serial_microbatched_smoke_and_memory"
                        ]["all_6_arms_executed_serially"],
                        "bit_exact_clean_restore_verified": remote_out[
                            "hf_serial_microbatched_smoke_and_memory"
                        ]["bit_exact_clean_restore_verified"],
                        "full_model_clones_allocated": remote_out[
                            "hf_serial_microbatched_smoke_and_memory"
                        ]["full_model_clones_allocated"],
                    },
                    "manifest_v1_4_sha256": manifest_sha,
                    "modal_app_id": fin_aid,
                    "open_llm_1b_8b_roster_summary": remote_out[
                        "open_llm_1b_8b_roster_summary"
                    ],
                    "phase2b_stage1_dry_run_smoke": remote_out[
                        "phase2b_stage1_dry_run_smoke"
                    ],
                    "preserved_historical_artifacts_sha256": preserved_after,
                    "prereg_markdown_sha256": local_digests[PREREG_RELPATH],
                    "pytest_passed_count": remote_out["pytest_verification"][
                        "passed_count"
                    ],
                    "receipt_v1_4_sha256": receipt_sha,
                },
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "phase2b-stage1-gpu":
        if not confirm_astra_flagship2_gpu_approved:
            raise RuntimeError(
                "Refusing GPU dispatch without "
                "--confirm-astra-flagship2-gpu-approved "
                "(requires Astra Phase-2B Stage-1 GPU approval)!"
            )
        guard = _central_guard()
        reg_path = guard.registry_path
        spec_gpu = BatchReservationSpec(
            study_id=FLAGSHIP2_STUDY_ID,
            stage="flagship2_phase2b_stage1",
            decorated_timeout_sec=FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP2_L4_RATE_USD_PER_HR,
        )
        study_cap = guard.read_study_cap()
        gpu_eid = guard.reserve_batch(
            spec_gpu,
            study_subcap_usd=study_cap,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship2_phase2b_stage1_gpu_remote"]
            ),
            app_id=active_aid,
        )
        guard.expected_cap = None
        try:
            gpu_out = run_flagship2_phase2b_stage1_gpu_remote.remote()
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                gpu_eid,
                succeeded=True,
                worker_elapsed_secs=[float(gpu_out["elapsed_sec"])],
                app_id=fin_aid,
            )
        except Exception as exc:
            guard.finalize_batch(
                gpu_eid,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        local_digests = compute_flagship2_code_digests(REPO_ROOT)
        if gpu_out["code_and_prereg_sha256"] != local_digests:
            raise RuntimeError("Local vs remote Stage-1 code SHA-256 mismatch!")
        if gpu_out["preserved_historical_artifacts_sha256"] != preserved_before:
            raise RuntimeError("Preserved v1.0-v1.3 artifact digest mismatch!")

        report_md = str(gpu_out["stage1_report_markdown"])
        if "file:///" in report_md or "sidecar://" in report_md:
            raise RuntimeError("Forbidden local/sidecar URI in Stage-1 report!")
        report_path = REPO_ROOT / STAGE1_REPORT_RELPATH
        report_path.write_text(report_md, encoding="utf-8")
        report_sha = hashlib.sha256(report_md.encode("utf-8")).hexdigest()

        reg_snapshot = guard.load_registry()
        cum_study_usd = guard.compute_effective_spend(
            reg_snapshot, study_id=FLAGSHIP2_STUDY_ID
        )
        results_doc = dict(gpu_out["stage1_results_doc"])
        results_doc["modal_app_id"] = fin_aid
        results_doc["stage1_report_relpath"] = STAGE1_REPORT_RELPATH
        results_doc["stage1_report_sha256"] = report_sha
        results_doc["billing_ledger_handoff_for_carbon"] = {
            "app_id": fin_aid,
            "central_billing_registry_path": str(reg_path),
            "container_overhead_sec": spec_gpu.container_overhead_sec,
            "cumulative_study_local_effective_usd": cum_study_usd,
            "decorated_timeout_sec": FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC,
            "elapsed_sec": float(gpu_out["elapsed_sec"]),
            "gpu_type": "L4",
            "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
            "n_workers": 1,
            "rate_usd_per_hr": FLAGSHIP2_L4_RATE_USD_PER_HR,
            "reserved_upper_bound_usd": spec_gpu.upper_bound_usd,
            "study_id": FLAGSHIP2_STUDY_ID,
            "study_subcap_usd": study_cap,
        }
        results_txt = (
            json.dumps(results_doc, allow_nan=False, indent=2, sort_keys=True) + "\n"
        )
        results_path = REPO_ROOT / STAGE1_RESULTS_RELPATH
        results_path.write_text(results_txt, encoding="utf-8")
        results_sha = hashlib.sha256(results_txt.encode("utf-8")).hexdigest()

        preserved_after = verify_preserved_v1_artifacts(REPO_ROOT)
        print(
            json.dumps(
                {
                    "billing_ledger_handoff_for_carbon": results_doc[
                        "billing_ledger_handoff_for_carbon"
                    ],
                    "elapsed_sec": float(gpu_out["elapsed_sec"]),
                    "modal_app_id": fin_aid,
                    "models_evaluated": [
                        m["repo_id"] for m in results_doc["models_evaluated"]
                    ],
                    "preserved_historical_artifacts_sha256": preserved_after,
                    "stage1_report_relpath": STAGE1_REPORT_RELPATH,
                    "stage1_report_sha256": report_sha,
                    "stage1_results_relpath": STAGE1_RESULTS_RELPATH,
                    "stage1_results_sha256": results_sha,
                    "total_endpoint_rows": results_doc["total_endpoint_rows"],
                },
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise ValueError(
        f"Unsupported mode '{mode}'; expected 'phase2a-cpu-verify' or "
        "'phase2b-stage1-gpu'."
    )
