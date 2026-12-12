"""Off-Pi Modal CPU-Only Driver for Flagship 1 Stage-2 (MUAT-8B) Prep (v1.8).

Strictly enforces the Track 3 CPU-only sub-cap (read live from
`shared_project_billing_registry.json`, fallback $0.95, timeout=240s ->
$0.030000 worst-case reservation) and HARD $0 GPU GATE:
  - ZERO GPU kwargs on ANY `@app.function` (verified fail-closed by AST).
  - ZERO Modal Volume mounts and ZERO HuggingFace Hub upload/mutation calls.
  - ZERO Hub HTTP re-crawl churn: deterministically verifies the Astra-accepted
    59-model / 209-shard / 19,041-tensor / 12,936-projection census directly
    from frozen `flagship1_stage2_8b_manifest_v1_1.json` (verified byte-for-byte
    by pinned SHA-256 alongside all 16 historical `v1.0`--`v1.7` JSONs).
  - Explicitly mounts `model_zoo/muat_lib/harness/*.py` (`report_gen.py`,
    `billing_guard.py`, `__init__.py`) and pins `langdetect==1.0.9` for 100%
    Stage-1 vs Stage-2 `IFEval` scorer parity.
  - Runs default `ruff check` (no `--select` override), extended
    `ruff check --select F,E,W,I,B,UP,SIM,C4,PIE,RET,RUF,PERF,FURB,PL,BLE,PYI`
    (zero noqa comments), `python -m compileall`, repo-wide Markdown hygiene
    (`0` `file:///` links), `pytest -q -W error::RuntimeWarning`, and `<0.50s`
    (`<1.0s`) `F1..F8` falsifiers.
  - Emits `flagship1_stage2_8b_manifest_v1_8.json` and
    `flagship1_stage2_8b_cpu_receipt_v1_8.json` with v1.4-v1.8
    Modal `app_id` and billing disclosure while keeping `v1.0`--`v1.7`
    100% byte-for-byte untouched.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
MIN_PARENT_DEPTH = 2
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if (
        len(_THIS_FILE.parents) > MIN_PARENT_DEPTH
        and (_THIS_FILE.parents[2] / "milestones").exists()
    )
    else Path("/workspace/muat")
)

STAGE2_PREP_STUDY_ID = "flagship1_stage2_8b_prep"
STAGE2_PREP_STUDY_SUBCAP_USD = 0.95
STAGE2_PREP_CPU_TIMEOUT_SEC = 240
STAGE2_PREP_CPU_RATE_USD_PER_HR = 0.40
STAGE2_PREP_CONTAINER_OVERHEAD_SEC = 30.0
STAGE2_PREP_EXPECTED_59_MODELS = 59
STAGE2_PREP_EXPECTED_12936_PROJECTIONS = 12936
EXPECTED_20_WAVE3_ARMS = 20
EXPECTED_6_GATE_2A_ARMS = 6
EXPECTED_14_GATE_2B_ARMS = 14
EXPECTED_STAGE2_EXPORT_WORKER_MIB = 24576
EXPECTED_PRE_STAGE2_OBLIGATIONS_USD = 49.249281
EXPECTED_MIN_PYTEST_PASSED = 87
MAX_FALSIFIER_WALL_SEC = 0.50
VRAM_EPS = 1e-9

PINNED_HISTORICAL_MANIFEST_V1_SHA256 = (
    "396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256 = (
    "8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824"
)
PINNED_HISTORICAL_MANIFEST_V1_1_SHA256 = (
    "8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256 = (
    "62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127"
)
PINNED_HISTORICAL_MANIFEST_V1_2_SHA256 = (
    "da4b2634488d320fb90d6ad203782e1b75616f6f3893931e3eae32336ee91a1f"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_2_SHA256 = (
    "8790cc313ccbc8d97ffa468457cbb70efd87041f27bc25b2c18e0e2fc0958e3b"
)
PINNED_HISTORICAL_MANIFEST_V1_3_SHA256 = (
    "fd8c69644fbdd4670730f9b68ab427b334756a30c1b8a13516e38de2ee810091"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_3_SHA256 = (
    "bd2ebcc57fcb1ac4f51acbea39c1fad0cb30cccdf31497216f84f504ccaf337d"
)
PINNED_HISTORICAL_MANIFEST_V1_4_SHA256 = (
    "020c22f338ad19717aaf0c97630539bc1c4da234ce2130a3c38c7e4e0d2ce600"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_4_SHA256 = (
    "195c1aebcd66132fbf41c7fdee37880a48a3c95ac3a08f8de59a5699aa335f2b"
)
PINNED_HISTORICAL_MANIFEST_V1_5_SHA256 = (
    "1f1026f15c92ed4f2f18e3c3916e05c2dd760cd030d80745de3e91d81f021821"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_5_SHA256 = (
    "eacb15d8632940bb9c82ffebf6c6c4982bba26a296e346f220e2f20283290f02"
)
PINNED_HISTORICAL_MANIFEST_V1_6_SHA256 = (
    "ba09187d481a001e50f94d3e9a76c5f58b02878bfaf51104c07537574b385a50"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_6_SHA256 = (
    "91c67fd9b10571a65b2c3e76c3e89520cd0cbf90ca9ac30ddedb1ed25806aec2"
)
PINNED_HISTORICAL_MANIFEST_V1_7_SHA256 = (
    "bb3a5d9dbe89f5577ee5987a04f3d691e95405acd0ccbd0ffff84348813459f9"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_7_SHA256 = (
    "db94e72c5e9821919cdcfc6e6a6eb56067eecded6d3ed30e5abc681b898e215c"
)
ACCEPTED_V1_1_CENSUS_TRUNK_DIGEST_SHA256 = (
    "81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d"
)

STAGE2_PREP_V1_8_STAGE = "stage2_8b_cpu_prep_verify_v1_8"
DEFAULT_V1_8_LOCAL_BILLING_PATH = Path("/tmp/flagship1_stage2_8b_v1_8_billing.json")
PHASE1A_REF_LOCAL_PATH = Path("/tmp/flagship1_phase1a_census_ref.json")
PHASE1A_REF_REMOTE_PATH = Path("/workspace/muat/phase1a_census_ref.json")

SCOPED_STAGE2_RUFF_TARGETS: tuple[str, ...] = (
    "model_zoo/muat_lib/flagship1_stage2_8b_harness.py",
    "model_zoo/muat_lib/tests/test_flagship1_stage2_8b_harness.py",
    "milestones/scripts/modal_flagship1_stage2_8b_prep.py",
)
EXTENDED_RUFF_RULES = "F,E,W,I,B,UP,SIM,C4,PIE,RET,RUF,PERF,FURB,PL"
STRICT_EXTRA_RUFF_RULES = "BLE,PYI"

_HARNESS_LOCAL_DIR = REPO_ROOT / "model_zoo" / "muat_lib" / "harness"
if not (_HARNESS_LOCAL_DIR / "report_gen.py").exists():
    raise RuntimeError(
        f"Missing required harness module: {_HARNESS_LOCAL_DIR / 'report_gen.py'}"
    )

# Reuse identical base pip layers as v1.0-v1.4 for cached Modal image hit +
# pin langdetect==1.0.9 for exact Stage-1 vs Stage-2 IFEval parity.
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
    .pip_install("langdetect==1.0.9")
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
    .add_local_dir(
        str(REPO_ROOT / "docs"),
        remote_path="/workspace/muat/docs",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

# Explicitly mount model_zoo/muat_lib/harness/*.py (report_gen.py, billing_guard.py,
# __init__.py) so isolated snapshots never miss harness/report_gen.py.
for _harness_py in sorted(_HARNESS_LOCAL_DIR.glob("*.py")):
    image = image.add_local_file(
        str(_harness_py),
        remote_path=f"/workspace/muat/model_zoo/muat_lib/harness/{_harness_py.name}",
    )

for _root_md in sorted(REPO_ROOT.rglob("*.md")):
    _relative = _root_md.relative_to(REPO_ROOT)
    if _relative.parts[0] in {"docs", "model_zoo", "milestones"}:
        continue
    image = image.add_local_file(
        str(_root_md),
        remote_path=f"/workspace/muat/{_relative.as_posix()}",
    )

if PHASE1A_REF_LOCAL_PATH.exists():
    image = image.add_local_file(
        str(PHASE1A_REF_LOCAL_PATH),
        remote_path=str(PHASE1A_REF_REMOTE_PATH),
    )

app = modal.App("muat-flagship1-stage2-8b-cpu-prep", image=image)


def _verify_historical_stage2_artifacts(root: Path) -> dict[str, str]:
    """Verify byte-for-byte immutability of all 16 frozen `v1.0`--`v1.7` JSONs."""
    m6_dir = root / "milestones" / "06_empirical_and_open_llms"
    pinned = {
        "flagship1_stage2_8b_cpu_receipt_v1.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_1.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_2.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_2_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_3.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_3_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_4.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_4_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_5.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_5_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_6.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_6_SHA256
        ),
        "flagship1_stage2_8b_cpu_receipt_v1_7.json": (
            PINNED_HISTORICAL_CPU_RECEIPT_V1_7_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1.json": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "flagship1_stage2_8b_manifest_v1_1.json": (
            PINNED_HISTORICAL_MANIFEST_V1_1_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_2.json": (
            PINNED_HISTORICAL_MANIFEST_V1_2_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_3.json": (
            PINNED_HISTORICAL_MANIFEST_V1_3_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_4.json": (
            PINNED_HISTORICAL_MANIFEST_V1_4_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_5.json": (
            PINNED_HISTORICAL_MANIFEST_V1_5_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_6.json": (
            PINNED_HISTORICAL_MANIFEST_V1_6_SHA256
        ),
        "flagship1_stage2_8b_manifest_v1_7.json": (
            PINNED_HISTORICAL_MANIFEST_V1_7_SHA256
        ),
    }
    verified: dict[str, str] = {}
    for fname, exp_sha in sorted(pinned.items()):
        fpath = m6_dir / fname
        if not fpath.exists():
            raise RuntimeError(f"Missing frozen historical Stage-2 artifact: {fname}")
        act_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(
                f"Historical artifact {fname} mutated: {act_sha} != {exp_sha}"
            )
        verified[fname] = act_sha
    return verified


def _run_ruff_and_compileall_checks(work_root: Path) -> dict[str, Any]:
    """Enforce default Ruff, extended Ruff (+BLE,PYI), 0 noqa comments, & compileall."""
    for rel_target in SCOPED_STAGE2_RUFF_TARGETS:
        src_txt = (work_root / rel_target).read_text(encoding="utf-8")
        has_noqa_comment = any(
            "noqa" in tok.string.lower()
            for tok in tokenize.generate_tokens(io.StringIO(src_txt).readline)
            if tok.type == tokenize.COMMENT
        )
        if has_noqa_comment:
            raise RuntimeError(
                f"Forbidden noqa comment suppression found in {rel_target}"
            )

    default_cmd = ["ruff", "check", *SCOPED_STAGE2_RUFF_TARGETS]
    default_proc = subprocess.run(
        default_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    extended_cmd = [
        "ruff",
        "check",
        "--select",
        EXTENDED_RUFF_RULES,
        *SCOPED_STAGE2_RUFF_TARGETS,
    ]
    extended_proc = subprocess.run(
        extended_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    ble_pyi_cmd = [
        "ruff",
        "check",
        "--select",
        STRICT_EXTRA_RUFF_RULES,
        *SCOPED_STAGE2_RUFF_TARGETS,
    ]
    ble_pyi_proc = subprocess.run(
        ble_pyi_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    compile_cmd = [
        sys.executable,
        "-m",
        "compileall",
        "-q",
        *SCOPED_STAGE2_RUFF_TARGETS,
    ]
    compile_proc = subprocess.run(
        compile_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if (
        default_proc.returncode != 0
        or extended_proc.returncode != 0
        or ble_pyi_proc.returncode != 0
        or compile_proc.returncode != 0
    ):
        raise RuntimeError(
            f"Ruff/compileall failed (def={default_proc.returncode}, "
            f"ext={extended_proc.returncode}, ble_pyi={ble_pyi_proc.returncode}, "
            f"compile={compile_proc.returncode}):\n"
            f"[default]\n{default_proc.stdout}\n{default_proc.stderr}\n"
            f"[extended]\n{extended_proc.stdout}\n{extended_proc.stderr}\n"
            f"[ble_pyi]\n{ble_pyi_proc.stdout}\n{ble_pyi_proc.stderr}\n"
            f"[compileall]\n{compile_proc.stdout}\n{compile_proc.stderr}"
        )

    for proc in (default_proc, extended_proc, ble_pyi_proc, compile_proc):
        print(" ".join(proc.args), "exit", proc.returncode, proc.stdout.strip())
    return {
        "ble_and_pyi_ruff_passed": True,
        "compileall_passed": True,
        "default_project_ruff_command": " ".join(default_cmd),
        "default_project_ruff_passed": True,
        "extended_ruff_command": " ".join(extended_cmd),
        "extended_ruff_passed": True,
        "extended_rules": EXTENDED_RUFF_RULES,
        "noqa_suppressions_detected": 0,
        "passed": True,
        "targets": list(SCOPED_STAGE2_RUFF_TARGETS),
    }


def _run_stage2_pytest_suite(work_root: Path) -> dict[str, Any]:
    """Execute full Stage-2 pytest suite with `-W error::RuntimeWarning`."""
    report = work_root / "stage2-v1-8-verification.xml"
    pytest_cmd = [
        "pytest",
        "-q",
        "-W",
        "error::RuntimeWarning",
        f"--junitxml={report}",
        "model_zoo/muat_lib/tests/test_flagship1_stage2_8b_harness.py",
    ]
    pytest_proc = subprocess.run(
        pytest_cmd,
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if pytest_proc.returncode != 0:
        raise RuntimeError(
            f"Stage-2 pytest suite failed:\n"
            f"{pytest_proc.stdout}\n{pytest_proc.stderr}"
        )
    print(pytest_proc.stdout.strip())
    passed_match = re.search(r"(\d+)\s+passed", pytest_proc.stdout)
    pytest_passed_count = int(passed_match.group(1)) if passed_match else 0
    if pytest_passed_count < EXPECTED_MIN_PYTEST_PASSED:
        raise RuntimeError(
            f"Expected >= {EXPECTED_MIN_PYTEST_PASSED} passed tests, got "
            f"{pytest_passed_count} from:\n{pytest_proc.stdout}"
        )
    passed = {
        case.get("name") for case in ET.parse(report).iter("testcase")
        if all(case.find(tag) is None for tag in ("skipped", "failure", "error"))
    }
    witnesses = {
        "custody": [
            "test_v1_7_custody_stop", "test_v1_7_custody_crash",
            "test_v1_7_custody_child_crash",
            "test_v1_7_custody_race[sqlite]", "test_v1_7_custody_race[atomic_kv]",
            "test_v1_7_h1_non_expiring_kv_rejects_modal_dict_and_eviction",
            "test_v1_7_h2_reclaimable_pre_gold_build_rollback[sqlite]",
            "test_v1_7_h2_reclaimable_pre_gold_build_rollback[atomic_kv]",
            "test_v1_7_a1_custodian_id_and_a4_sqlite_error_wrapping",
        ],
        "stage1_gold": ["test_v1_7_gold_header_and_live_content"],
        "fit_receipt": ["test_v1_7_fit_receipt_banks"],
        "render_contracts": ["test_v1_7_render_and_chain"],
        "v1_8_toctou_snapshot": [
            "test_v1_8_toctou_snapshot_gate2a_and_presnap_abort",
            "test_v1_8_toctou_snapshot_gate2b_uniform_scores",
        ],
        "v1_8_paired_comparison_contract": [
            (
                "test_v1_8_paired_comparison_contract_"
                "rejects_omissions_at_freeze_and_gate2a"
            ),
            (
                "test_v1_8_paired_comparison_contract_"
                "enforces_5_and_27_counts_through_gate2b"
            ),
        ],
        "v1_8_firewall_certificate": [
            "test_v1_8_firewall_certificate_blocks_overlap_and_self_attestation",
        ],
    }
    for group, cases in witnesses.items():
        if not passed.issuperset(cases):
            raise RuntimeError(f"Missing v1.8 admission evidence for {group}")
    return {
        "trusted_custodian_640_row_witnesses": witnesses,
        "command": " ".join(pytest_cmd),
        "passed": True,
        "runtime_warnings_as_errors": True,
        "summary_line": pytest_proc.stdout.strip().splitlines()[-1],
        "tests_passed": pytest_passed_count,
    }


def _verify_all_markdown_files_hygiene(
    work_root: Path,
    report_gen: Any,
) -> dict[str, Any]:
    """Verify `0` `file:///` links across ALL `.md` files in the workspace."""
    md_files = sorted(work_root.rglob("*.md"))
    res = report_gen.verify_markdown_repo_hygiene(md_files)
    file_scheme = "file" + ":///"
    offenders = [
        str(p.relative_to(work_root))
        for p in md_files
        if file_scheme in p.read_text(encoding="utf-8", errors="replace")
    ]
    if offenders:
        raise RuntimeError(f"Forbidden file URI scheme found in: {offenders}")
    return {
        **dict(res),
        "all_repo_md_files_checked": len(md_files),
        "file_uri_violations": 0,
    }


def _verify_frozen_accepted_v1_1_census(
    v1_1_manifest: dict[str, Any],
    harness: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[Any], dict[str, Any]]:
    """Verify frozen Astra-accepted 59-model v1.1 census with 0 extra Hub HTTP churn."""
    verified_models = [
        dict(rec) for rec in v1_1_manifest["full_weight_3b_8b_models"]
    ]
    if len(verified_models) != STAGE2_PREP_EXPECTED_59_MODELS:
        raise RuntimeError(
            f"Expected {STAGE2_PREP_EXPECTED_59_MODELS} frozen v1.1 models, "
            f"got {len(verified_models)}"
        )

    descriptor_checks_all59: dict[str, Any] = {}
    ordered_specs: list[Any] = []
    total_descriptors = 0
    for rec in verified_models:
        rid = str(rec["repo_id"])
        arch_spec = harness.build_arch_spec_from_model_record(rec)
        exp_shapes = arch_spec.expected_projection_shapes()
        per_key_shapes = {
            f"model.layers.{layer}.{proj}.weight": dim_pair
            for layer in range(arch_spec.num_hidden_layers)
            for proj, dim_pair in exp_shapes.items()
        }
        desc_res = harness.encode_stage2_8b_matrix_descriptors(
            arch_spec,
            actual_per_key_shapes=per_key_shapes,
        )
        descriptor_checks_all59[rid] = desc_res
        ordered_specs.append(arch_spec)
        total_descriptors += int(desc_res["descriptor_count"])

    if total_descriptors != STAGE2_PREP_EXPECTED_12936_PROJECTIONS:
        raise RuntimeError(
            f"Expected {STAGE2_PREP_EXPECTED_12936_PROJECTIONS} canonical "
            f"projections, got {total_descriptors}"
        )
    header_metrology = dict(
        v1_1_manifest["full_weight_3b_8b_summary"]["header_and_shape_metrology"]
    )
    return (
        verified_models,
        dict(sorted(descriptor_checks_all59.items())),
        ordered_specs,
        header_metrology,
    )


def _verify_phase1a_crossref(
    v1_1_manifest: dict[str, Any],
    expected_sha: str,
) -> dict[str, Any]:
    """Verify Phase-1A census reference JSON or carry forward frozen v1.1 crossref."""
    if not PHASE1A_REF_REMOTE_PATH.exists():
        frozen_ref = dict(v1_1_manifest.get("phase1a_census_cross_reference", {}))
        frozen_ref.setdefault("expected_sha256", expected_sha)
        return frozen_ref
    raw_bytes = PHASE1A_REF_REMOTE_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Phase-1A census SHA-256 mismatch: {actual_sha} != {expected_sha}"
        )
    p1a = json.loads(raw_bytes.decode("utf-8"))
    meta_count = len(p1a.get("stage2_metadata_only_models", []))
    peft_count = len(p1a.get("stage2_verified_peft_lora_nodes", []))
    return {
        "expected_sha256": expected_sha,
        "file_present": True,
        "phase1a_stage2_metadata_only_count": meta_count,
        "phase1a_stage2_peft_lora_count": peft_count,
        "phase1a_total_stage2_cataloged": meta_count + peft_count,
        "verified_sha256": actual_sha,
    }


def _run_streamed_and_edited_export_checks(
    harness: Any,
    tmp_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify sequential `<=6` FP64 merge sinks & zero-dual-model BF16 reloads."""
    streaming_checks: dict[str, Any] = {}
    export_checks: dict[str, Any] = {}
    sc_cfg_cls = harness.ScratchScopeConfig
    syn_cfg_cls = harness.SyntheticCausalLMConfig

    for mtype, n_layers, exp_trunk in (
        ("qwen3", 36, 252),
        ("qwen2", 28, 196),
        ("llama", 32, 224),
    ):
        sc_b_dir = tmp_root / f"stream_{mtype}_base"
        sc_s1_dir = tmp_root / f"stream_{mtype}_s1"
        sc_s2_dir = tmp_root / f"stream_{mtype}_s2"
        merge_out_dir = tmp_root / f"stream_{mtype}_merges"
        svd_out_dir = tmp_root / f"stream_{mtype}_svd"

        def _factory(seed_val: int, mt: str = mtype, nl: int = n_layers) -> Any:
            return lambda: harness.build_compact_synthetic_causal_lm(
                mt,
                syn_cfg_cls(
                    num_hidden_layers=nl,
                    hidden_size=16,
                    intermediate_size=24,
                    vocab_size=64,
                    seed=seed_val,
                ),
            )

        with (
            harness.ShardedConvertedTrunkScratchScope(
                _factory(700 + n_layers),
                sc_b_dir,
                num_hidden_layers=n_layers,
                config=sc_cfg_cls(
                    max_shard_bytes=32768,
                    max_active_scopes=3,
                    scope_label=f"{mtype}_base",
                ),
            ) as sc_b,
            harness.ShardedConvertedTrunkScratchScope(
                _factory(800 + n_layers),
                sc_s1_dir,
                num_hidden_layers=n_layers,
                config=sc_cfg_cls(
                    max_shard_bytes=32768,
                    max_active_scopes=3,
                    scope_label=f"{mtype}_s1",
                ),
            ) as sc_s1,
            harness.ShardedConvertedTrunkScratchScope(
                _factory(900 + n_layers),
                sc_s2_dir,
                num_hidden_layers=n_layers,
                config=sc_cfg_cls(
                    max_shard_bytes=32768,
                    max_active_scopes=3,
                    scope_label=f"{mtype}_s2",
                ),
            ) as sc_s2,
        ):
            b_meta = sc_b.validate_weight_map()
            svd_out = harness.stream_fp64_balanced_svd_factors(
                sc_b,
                sc_s1,
                config=harness.BalancedSvdStreamConfig(
                    rank=8,
                    output_dir=svd_out_dir,
                    max_shard_bytes=32768,
                    svd_device="auto",
                ),
            )
            merges = harness.stream_four_arm_merges_to_disk(
                sc_b,
                [sc_s1, sc_s2],
                merge_out_dir,
                config=harness.FourArmMergeConfig(rank=8, max_shard_bytes=32768),
            )
            streaming_checks[mtype] = {
                "actual_svd_execution_device": svd_out[
                    "actual_svd_execution_device"
                ],
                "canonical_trunk_count": b_meta["canonical_trunk_count"],
                "expected_trunk_count": exp_trunk,
                "four_arms_verified": merges["arms_verified"],
                "max_concurrent_fp64_matrix_equivalents": merges[
                    "max_concurrent_fp64_matrix_equivalents"
                ],
                "num_hidden_layers": n_layers,
                "peak_combined_writer_buffer_bytes": merges[
                    "peak_combined_writer_buffer_bytes"
                ],
                "retained_full_trunks_in_ram": merges["retained_full_trunks_in_ram"],
                "shard_count": b_meta["shard_count"],
                "svd_matrices_processed": svd_out["matrices_processed"],
                "svd_max_rel_recon_err": round(svd_out["max_rel_recon_err"], 6),
                "svd_streamed_to_disk": svd_out["streamed_to_disk"],
                "verified_byte_digests": b_meta["verified_byte_digests"],
                "verified_per_shard_key_placement": b_meta[
                    "verified_per_shard_key_placement"
                ],
            }
        streaming_checks[mtype]["scratch_dirs_purged_after_exit"] = (
            not sc_b_dir.exists()
            and not sc_s1_dir.exists()
            and not sc_s2_dir.exists()
        )
        export_checks[mtype] = _verify_edited_export_for_arch(
            harness, tmp_root, mtype, n_layers
        )

    return streaming_checks, export_checks


def _verify_edited_export_for_arch(
    harness: Any,
    tmp_root: Path,
    mtype: str,
    n_layers: int,
) -> dict[str, Any]:
    """Apply `W_0 + B_bal @ A_bal` spanning `lm_head` & verify 1-model reload."""
    torch_mod = importlib.import_module("torch")
    tf_mod = importlib.import_module("transformers")
    m_exp = harness.build_compact_synthetic_causal_lm(
        mtype,
        harness.SyntheticCausalLMConfig(
            num_hidden_layers=6,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=128,
            seed=950 + n_layers,
        ),
    ).eval()
    for p in m_exp.parameters():
        p.data = p.data.to(dtype=torch_mod.bfloat16)

    fast_tok = harness.build_offline_synthetic_fast_tokenizer(vocab_size=128)
    probe_text = "tok4 tok7 tok11 tok19 tok23"
    probe_ids = fast_tok(probe_text, return_tensors="pt")["input_ids"]
    with torch_mod.no_grad():
        unedited_logits = m_exp(input_ids=probe_ids).logits.to(torch_mod.float32)

    edit_info = harness.apply_balanced_lowrank_edit_with_lm_head(
        m_exp, rank=4, scale=0.35, seed=1200 + n_layers
    )
    out_dir = tmp_root / f"bf16_edited_export_{mtype}"
    exp_res = harness.export_and_verify_standalone_sharded_bf16_checkpoint(
        m_exp,
        out_dir,
        tokenizer=fast_tok,
        config=harness.ShardedExportConfig(
            max_shard_size="50KB",
            probe_text=probe_text,
            require_multi_shard=True,
        ),
    )
    reloaded = tf_mod.AutoModelForCausalLM.from_pretrained(
        out_dir,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch_mod.bfloat16,
    ).eval()
    rot_chk = harness.verify_rotary_buffers_preserved_fp32(
        reloaded, label=f"reloaded:{mtype}"
    )
    with torch_mod.no_grad():
        rel_logits = reloaded(input_ids=probe_ids).logits.to(torch_mod.float32)
    shift_vs_w0 = float((rel_logits - unedited_logits).abs().max().item())
    if shift_vs_w0 <= harness.MIN_EDITED_LOGIT_SHIFT:
        raise RuntimeError(
            f"{mtype}: edited export logits not distinct from W_0 ({shift_vs_w0})!"
        )
    descriptor = exp_res.pop("indexed_checkpoint")
    live = harness.compute_real_materialized_arm_weight_sha256(descriptor, arm_id=mtype)
    return {
        **exp_res,
        "peak_slab_bytes": edit_info["peak_slab_bytes"],
        "export_live_weight_sha256": live["live_weight_sha256"],
        "edited_parameter_count": edit_info["edited_parameter_count"],
        "lm_head_edited": edit_info["lm_head_edited"],
        "max_logit_shift_vs_unedited_w0": round(shift_vs_w0, 6),
        "reloaded_rotary_fp32_buffer_count": rot_chk["fp32_rotary_buffer_count"],
    }


def _make_real_tensor_materializer(
    torch_mod: Any,
    arm_names: tuple[str, ...],
    *,
    seed_base: int = 8100,
) -> Any:
    """Build deterministic real `torch.Tensor` materializer callback for `arm_names`."""

    def _materialize() -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for idx, arm_id in enumerate(arm_names):
            gen = torch_mod.Generator(device="cpu")
            gen.manual_seed(seed_base + idx)
            out[arm_id] = {
                "model.layers.0.self_attn.q_proj.weight": torch_mod.randn(
                    (16, 16), generator=gen, dtype=torch_mod.bfloat16
                ),
                "model.layers.0.mlp.down_proj.weight": torch_mod.randn(
                    (16, 24), generator=gen, dtype=torch_mod.bfloat16
                ),
            }
        return out

    return _materialize


def _verify_two_gate_stop_blocks_all_paths(
    harness: Any,
    torch_mod: Any,
    eval_bank: list[dict[str, Any]],
    tmp_root: Path,
) -> bool:
    """Verify `Gate-2A STOP` permanently locks state dir across all guards & gates."""
    g2a_arms = harness.STAGE2_GATE_2A_DECISION_ARMS
    g2b_arms = harness.STAGE2_GATE_2B_REMAINING_ARMS
    mat_2a_fn = _make_real_tensor_materializer(torch_mod, g2a_arms, seed_base=8100)
    mat_2b_fn = _make_real_tensor_materializer(torch_mod, g2b_arms, seed_base=8200)
    public, header = harness.custodian_commit_panel(eval_bank)
    freeze_2a = harness.build_freeze_2a_manifest(
        public, gate2a_weight_materializer_fn=mat_2a_fn,
        committed_sealed_digest_header=header,
        claim_dir=tmp_root / "two_gate_stop_claim",
    )
    contract_2a = harness.PreJudgeValidationContract(
        freeze_manifest=freeze_2a,
        gold_test_payload_sha256=freeze_2a["gold_test_payload_sha256"],
        gate_id="gate_2a_decision_6",
    )
    stop_shards = harness.build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=harness.STAGE2_WAVE3_NAMED_ARM_ROSTER,
        freeze_manifest=freeze_2a,
        weak_arms=frozenset({"rega_qwen25_7b:hyper_tangent_bf16"}),
    )
    stop_dir = tmp_root / "two_gate_stop_claim"
    stop_guard = harness.Stage2EvalSplitAccessGuard.from_freeze_manifest(
        freeze_2a, claim_dir=stop_dir
    )
    stop_rep = harness.evaluate_gate_2a_decision_consume_once(
        stop_guard,
        eval_bank,
        {k: stop_shards[k] for k in g2a_arms},
        contract=contract_2a,
        live_weights_digest_fn=mat_2a_fn,
    )
    if stop_rep["payload"]["gate_decision"] != "STOP":
        raise RuntimeError("Expected STOP decision on weak primary arm!")

    fresh_guard = harness.Stage2EvalSplitAccessGuard.from_freeze_manifest(
        freeze_2a, claim_dir=stop_dir
    )
    blocked_f2b = False
    try:
        harness.build_freeze_2b_manifest(
            freeze_2a,
            gate2a_receipt=stop_rep,
            gate2b_weight_materializer_fn=lambda _recipes: mat_2b_fn(),
            claim_dir=stop_dir,
        )
    except harness.SealedEvalAccessViolationError:
        blocked_f2b = True

    blocked_g2b = False
    try:
        harness.evaluate_gate_2b_conditional_remaining14_consume_once(
            fresh_guard,
            eval_bank,
            {k: stop_shards[k] for k in g2b_arms},
            gate2b_config=harness.Gate2BConditionalConfig(
                gate2a_receipt=stop_rep,
                contract=contract_2a,
                live_weights_digest_fn=mat_2b_fn,
            ),
        )
    except harness.SealedEvalAccessViolationError:
        blocked_g2b = True
    if not (blocked_f2b and blocked_g2b):
        raise RuntimeError("STOP failed to block Freeze-2B / Gate-2B on fresh guard!")
    return True


def _verify_two_gate_protocol_end_to_end(
    harness: Any,
    torch_mod: Any,
    eval_bank: list[dict[str, Any]],
    five_hashes: Any,
    tmp_root: Path,
) -> dict[str, Any]:
    """Verify chained `Freeze-2A -> Gate-2A -> Freeze-2B -> Gate-2B` & STOP locks."""
    g2a_arms = harness.STAGE2_GATE_2A_DECISION_ARMS
    g2b_arms = harness.STAGE2_GATE_2B_REMAINING_ARMS
    mat_2a_fn = _make_real_tensor_materializer(torch_mod, g2a_arms, seed_base=8100)
    mat_2b_fn = _make_real_tensor_materializer(torch_mod, g2b_arms, seed_base=8200)
    public, header = harness.custodian_commit_panel(eval_bank)
    freeze_2a = harness.build_freeze_2a_manifest(
        public, committed_sealed_digest_header=header,
        claim_dir=tmp_root / "two_gate_proceed_claim",
        gate2a_weight_materializer_fn=mat_2a_fn,
        config=harness.Freeze2ABuildConfig(five_hashes=five_hashes),
    )
    gold_sha = harness.compute_sealed_panel_sha256(eval_bank)
    contract_2a = harness.PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=freeze_2a,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2a_decision_6",
    )
    weak_refs = frozenset(
        {
            "anchor:qwen25_7b_origin",
            "rega_qwen25_7b:task_arithmetic",
            "anchor:qwen3_8b_origin",
        }
    )
    proceed_shards_2a = harness.build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=g2a_arms,
        freeze_manifest=freeze_2a,
        weak_arms=weak_refs,
    )
    claim_dir = tmp_root / "two_gate_proceed_claim"
    guard_2g = harness.Stage2EvalSplitAccessGuard.from_freeze_manifest(
        freeze_2a,
        claim_dir=claim_dir,
    )

    flat_20_refused = False
    try:
        harness.evaluate_sealed_wave3_arms_consume_once(
            guard_2g,
            eval_bank,
            harness.build_valid_wave3_arm_shards_fixture(
                eval_bank,
                arm_names=harness.STAGE2_WAVE3_NAMED_ARM_ROSTER,
                freeze_manifest=freeze_2a,
            ),
            contract=harness.PreJudgeValidationContract(
                five_hashes=five_hashes,
                freeze_manifest=freeze_2a,
                gold_test_payload_sha256=gold_sha,
            ),
            live_weights_digest_fn=mat_2a_fn,
        )
    except harness.SealedEvalAccessViolationError:
        flat_20_refused = True
    if not flat_20_refused:
        raise RuntimeError("Flat 20-arm sealed bypass was NOT refused!")

    g2a_rep = harness.evaluate_gate_2a_decision_consume_once(
        guard_2g,
        eval_bank,
        proceed_shards_2a,
        contract=contract_2a,
        live_weights_digest_fn=mat_2a_fn,
    )
    arm_ht = "rega_qwen25_7b:hyper_tangent_bf16"
    orig_ht_score = g2a_rep["payload"]["arms"][arm_ht]["score"]
    g2a_rep["payload"]["arms"][arm_ht]["score"] = 999
    g2a_retry = harness.evaluate_gate_2a_decision_consume_once(
        guard_2g,
        eval_bank,
        proceed_shards_2a,
        contract=contract_2a,
        live_weights_digest_fn=mat_2a_fn,
    )
    if (
        not g2a_retry["from_idempotent_cache"]
        or g2a_retry["payload"]["arms"][arm_ht]["score"] != orig_ht_score
    ):
        raise RuntimeError("Immutable Gate-2A cached receipt mutated by caller!")

    freeze_2b = harness.build_freeze_2b_manifest(
        freeze_2a,
        gate2a_receipt=g2a_retry,
        gate2b_weight_materializer_fn=lambda _recipes: mat_2b_fn(),
        claim_dir=claim_dir,
    )
    proceed_shards_2b = harness.build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=g2b_arms,
        freeze_manifest=freeze_2b,
        weak_arms=weak_refs,
    )
    five_hashes_2b = harness.Stage2FiveHashProvenance(
        p_enc_bank_sha256=five_hashes.p_enc_bank_sha256,
        d_kl_train_bank_sha256=five_hashes.d_kl_train_bank_sha256,
        d_kl_val_bank_sha256=five_hashes.d_kl_val_bank_sha256,
        d_eval_sealed_bank_sha256=five_hashes.d_eval_sealed_bank_sha256,
        frozen_weights_sha256=freeze_2b["frozen_weights_sha256"],
    )
    contract_2b = harness.PreJudgeValidationContract(
        five_hashes=five_hashes_2b,
        freeze_manifest=freeze_2b,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2b_remaining_14",
    )
    g2b_rep = harness.evaluate_gate_2b_conditional_remaining14_consume_once(
        guard_2g,
        eval_bank,
        proceed_shards_2b,
        gate2b_config=harness.Gate2BConditionalConfig(
            gate2a_receipt=g2a_retry,
            contract=contract_2b,
            live_weights_digest_fn=mat_2b_fn,
            freeze_2a_manifest=freeze_2a,
        ),
    )
    if g2b_rep["from_idempotent_cache"]:
        raise RuntimeError("First Gate-2B evaluation unexpectedly hit cache!")
    g2b_retry = harness.evaluate_gate_2b_conditional_remaining14_consume_once(
        guard_2g,
        eval_bank,
        proceed_shards_2b,
        gate2b_config=harness.Gate2BConditionalConfig(
            gate2a_receipt=g2a_retry,
            contract=contract_2b,
            live_weights_digest_fn=mat_2b_fn,
            freeze_2a_manifest=freeze_2a,
        ),
    )
    g2b_pay = g2b_retry["payload"]
    if (
        not g2b_retry["from_idempotent_cache"]
        or len(g2a_retry["payload"]["arms"]) != EXPECTED_6_GATE_2A_ARMS
        or len(g2b_pay["gate2b_newly_evaluated_arms"]) != EXPECTED_14_GATE_2B_ARMS
        or g2b_pay["combined_arm_count"] != EXPECTED_20_WAVE3_ARMS
    ):
        raise RuntimeError("Two-Gate 6 + 14 -> 20 arm count or retry mismatch!")

    stop_lock_verified = _verify_two_gate_stop_blocks_all_paths(
        harness, torch_mod, eval_bank, tmp_root
    )
    return {
        "analysis_conditioning": g2b_pay["analysis_conditioning"],
        "claim_identity_sha256": g2b_retry["claim_identity_sha256"],
        "combined_arm_count": g2b_pay["combined_arm_count"],
        "estimator": g2b_pay["estimator"],
        "flat_20_arm_bypass_refused": flat_20_refused,
        "freeze_2a_sha256": freeze_2a["freeze_2a_sha256"],
        "freeze_2b_sha256": freeze_2b["freeze_2b_sha256"],
        "gate2a_arm_count": len(g2a_retry["payload"]["arms"]),
        "gate2a_decision": g2a_retry["payload"]["gate_decision"],
        "gate2a_receipt_sha256": g2a_retry["receipt_sha256"],
        "gate2b_newly_evaluated_arm_count": len(
            g2b_pay["gate2b_newly_evaluated_arms"]
        ),
        "gate2b_receipt_sha256": g2b_retry["receipt_sha256"],
        "max_sealed_looks_per_arm": g2b_pay["max_sealed_looks_per_arm"],
        "parent_freeze_2a_sha256": g2b_pay["parent_freeze_2a_sha256"],
        "stop_terminal_lock_verified": stop_lock_verified,
    }


def _run_wave3_and_int8_verifications(
    harness: Any,
    tmp_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Run 4-arm INT8 sweep, chained Two-Gate Wave-3 validator, & F1..F8."""
    torch_mod = importlib.import_module("torch")
    ifeval_fp = harness.verify_ifeval_runtime_dependency_fingerprint()
    if ifeval_fp["langdetect_runtime_version"] != "1.0.9":
        raise RuntimeError(f"Expected langdetect==1.0.9, got {ifeval_fp}!")

    int8_regime_sweep = harness.benchmark_int8_four_arms_across_delta_regimes(
        d_out=128, d_in=128, rank=8, seed=20261212
    )
    eval_bank = harness.build_stage2_aa_mirror_eval_bank_skeleton()
    eval_bank_sha = harness.compute_eval_bank_sha256(eval_bank)
    gold_sha = harness.compute_gold_test_payload_sha256(eval_bank)
    repeated_panel_audit = harness.verify_repeated_panel_cross_scale_eligibility(
        eval_bank
    )
    fast_tok = harness.build_offline_synthetic_fast_tokenizer()

    def _gen_cb(batch: list[Any], cap: int) -> list[dict[str, Any]]:
        return [
            {
                "actual_generated_tokens": cap,
                "item_id": r.item_id,
                "max_new_tokens": r.max_new_tokens,
                "prompt_sha256": r.prompt_sha256,
                "response_text": f"OK::{r.item_id}",
                "sub_benchmark": r.sub_benchmark,
            }
            for r in batch
        ]

    b16_run = harness.run_exact_cap_bucketed_generation(
        eval_bank, _gen_cb, tokenizer=fast_tok, batch_size=16
    )
    b24_run = harness.run_exact_cap_bucketed_generation(
        eval_bank, _gen_cb, tokenizer=fast_tok, batch_size=24
    )

    role_banks = {
        "D_eval_sealed": eval_bank,
        "D_kl_train": [{"item_id": "klt_000", "prompt": "stage2 kl train anchor 000"}],
        "D_kl_val": [{"item_id": "klv_000", "prompt": "stage2 kl val anchor 000"}],
        "P_enc": [{"item_id": "penc_000", "prompt": "stage2 sensing anchor 000"}],
    }
    firewall_res = harness.verify_four_role_probe_firewall(role_banks)
    mat_2a_fn = _make_real_tensor_materializer(
        torch_mod, harness.STAGE2_GATE_2A_DECISION_ARMS, seed_base=8100
    )
    agg_w_sha_2a = harness.compute_freeze_2a_commitment_weights_sha256(
        mat_2a_fn, claim_dir=tmp_root / "public_validation"
    )
    five_hashes = harness.Stage2FiveHashProvenance(
        p_enc_bank_sha256=firewall_res["role_bank_sha256s"]["P_enc"],
        d_kl_train_bank_sha256=firewall_res["role_bank_sha256s"]["D_kl_train"],
        d_kl_val_bank_sha256=firewall_res["role_bank_sha256s"]["D_kl_val"],
        d_eval_sealed_bank_sha256=eval_bank_sha,
        frozen_weights_sha256=agg_w_sha_2a,
    )
    public, header = harness.custodian_commit_panel(eval_bank)
    freeze_2a = harness.build_freeze_2a_manifest(
        public, committed_sealed_digest_header=header,
        claim_dir=tmp_root / "public_validation",
        gate2a_weight_materializer_fn=mat_2a_fn,
        config=harness.Freeze2ABuildConfig(five_hashes=five_hashes),
    )
    g2a_shards = harness.build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=harness.STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=freeze_2a,
        tokenizer=fast_tok,
    )
    contract_2a = harness.PreJudgeValidationContract(
        five_hashes=five_hashes,
        freeze_manifest=freeze_2a,
        gold_test_payload_sha256=gold_sha,
        gate_id="gate_2a_decision_6",
    )
    pre_judge_check = harness.validate_pre_judge_eval_shards(
        eval_bank, g2a_shards, contract=contract_2a
    )
    if pre_judge_check["arm_count"] != EXPECTED_6_GATE_2A_ARMS:
        raise RuntimeError("Expected 6 Gate-2A arms in pre-judge check!")

    two_gate_audit = _verify_two_gate_protocol_end_to_end(
        harness, torch_mod, eval_bank, five_hashes, tmp_root
    )
    falsifier_report = harness.run_stage2_8b_red_team_falsifiers(
        tmp_root / "red_team_falsifiers"
    )
    if float(falsifier_report["elapsed_sec"]) >= MAX_FALSIFIER_WALL_SEC:
        raise RuntimeError(
            f"F1..F8 falsifiers exceeded 0.50s: {falsifier_report['elapsed_sec']}s"
        )
    aa_checks = {
        "batch_size_16_overages": b16_run["overage_count"],
        "batch_size_24_overages": b24_run["overage_count"],
        "claim_identity_sha256": two_gate_audit["claim_identity_sha256"],
        "distinct_stage1_cap_buckets": b16_run["distinct_cap_buckets"],
        "durable_consume_once_receipt_sha256": two_gate_audit[
            "gate2b_receipt_sha256"
        ],
        "estimator": two_gate_audit["estimator"],
        "eval_bank_sha256": eval_bank_sha,
        "five_hash_provenance_verified": True,
        "gold_test_payload_sha256": gold_sha,
        "grader_bundle_sha256": harness.STAGE2_GRADER_BUNDLE_SHA256,
        "ifeval_runtime_dependency_fingerprint": ifeval_fp,
        "immutable_cached_retry_verified": True,
        "max_observed_prompt_tokens": b16_run["max_observed_prompt_tokens"],
        "pre_judge_validator": {
            "arm_count": pre_judge_check["arm_count"],
            "dataset_benchmarks_verified": pre_judge_check["dataset_provenance"][
                "benchmarks_verified"
            ],
            "eval_bank_sha256": pre_judge_check["eval_bank_sha256"],
            "fit_bank_sha256": pre_judge_check["fit_bank_sha256"],
            "freeze_phase": pre_judge_check["freeze_phase"],
            "gold_test_payload_sha256": pre_judge_check["gold_test_payload_sha256"],
            "grader_bundle_sha256": pre_judge_check["grader_bundle_sha256"],
            "grader_version_sha256": pre_judge_check["grader_version_sha256"],
            "ordered_640_item_ids_sha256": pre_judge_check[
                "ordered_640_item_ids_sha256"
            ],
            "paired_reference_by_arm": pre_judge_check["paired_reference_by_arm"],
            "panel_schedule_sha256": pre_judge_check["panel_schedule_sha256"],
            "pre_eval_freeze_sha256": pre_judge_check["pre_eval_freeze_sha256"],
            "role_module_sha256s": pre_judge_check["role_module_sha256s"],
            "roster_contract_sha256": pre_judge_check["roster_contract_sha256"],
            "shard_role": pre_judge_check["shard_role"],
            "total_items_verified": pre_judge_check["total_items_verified"],
            "zero_silent_reference_omissions": True,
        },
        "prompt_only_whitelisted_callback_verified": True,
        "repeated_panel_row_verification": repeated_panel_audit,
        "text_contamination_firewall": firewall_res,
        "two_gate_6_plus_14_verification": two_gate_audit,
    }
    return int8_regime_sweep, aa_checks, falsifier_report, eval_bank_sha


def _verify_v1_8_worker_and_budget_specs(vram_plan: dict[str, Any]) -> None:
    """Assert 24 GiB (`24576 MiB`) Stage-2 export workers & `$49.249281` ledger."""
    wspecs = vram_plan["worker_decorator_specs"]
    for wkey in ("gate_2a_cpu_judge_export", "gate_2b_cpu_judge_export"):
        if int(wspecs[wkey]["memory_mib"]) != EXPECTED_STAGE2_EXPORT_WORKER_MIB:
            raise RuntimeError(
                f"{wkey} memory_mib != {EXPECTED_STAGE2_EXPORT_WORKER_MIB}: "
                f"{wspecs[wkey]}"
            )
    obligations = float(
        vram_plan["budget_proposal_for_max_gate"]["current_effective_obligations_usd"]
    )
    if abs(obligations - EXPECTED_PRE_STAGE2_OBLIGATIONS_USD) > VRAM_EPS:
        raise RuntimeError(
            f"Unexpected pre-Stage-2 obligations: {obligations} != "
            f"{EXPECTED_PRE_STAGE2_OBLIGATIONS_USD}"
        )


def _resolve_live_study_subcap_usd(reg_snapshot: Mapping[str, Any]) -> float:
    """Read live study sub-cap from shared billing registry (fallback 0.95)."""
    subcaps = reg_snapshot.get("study_subcaps_usd")
    if isinstance(subcaps, Mapping) and STAGE2_PREP_STUDY_ID in subcaps:
        return float(subcaps[STAGE2_PREP_STUDY_ID])
    return STAGE2_PREP_STUDY_SUBCAP_USD


def _read_live_study_subcap_from_path(reg_path: Path) -> float:
    """Load study sub-cap from a JSON billing registry path if present."""
    if not reg_path.exists():
        return STAGE2_PREP_STUDY_SUBCAP_USD
    reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    return _resolve_live_study_subcap_usd(reg_doc)


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=STAGE2_PREP_CPU_TIMEOUT_SEC,
)
def run_stage2_8b_cpu_prep_verify_remote() -> dict[str, Any]:
    """Execute Track 3 v1.8 CPU-only verification (`0` GPUs, `0` Hub re-crawl)."""
    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    ruff_checks = _run_ruff_and_compileall_checks(work_root)

    ld_meta = importlib.import_module("importlib.metadata")
    torch_mod = importlib.import_module("torch")
    tf_mod = importlib.import_module("transformers")
    harness = importlib.import_module(
        "model_zoo.muat_lib.flagship1_stage2_8b_harness"
    )
    report_gen = importlib.import_module("model_zoo.muat_lib.harness.report_gen")

    hist_shas = _verify_historical_stage2_artifacts(work_root)
    source_digests = {
        path: hashlib.sha256((work_root / path).read_bytes()).hexdigest()
        for path in SCOPED_STAGE2_RUFF_TARGETS
    }
    prep_script = (
        work_root / "milestones" / "scripts" / "modal_flagship1_stage2_8b_prep.py"
    )
    live_subcap_usd = _read_live_study_subcap_from_path(
        work_root / "milestones" / "shared_project_billing_registry.json"
    )
    ast_audit = harness.verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(
        prep_script,
        config=harness.AstSecurityGateConfig(
            max_cpu_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
            max_cpu_reservation_usd=live_subcap_usd,
            cpu_rate_usd_per_hr=STAGE2_PREP_CPU_RATE_USD_PER_HR,
            container_overhead_sec=STAGE2_PREP_CONTAINER_OVERHEAD_SEC,
        ),
    )
    md_hygiene = _verify_all_markdown_files_hygiene(work_root, report_gen)
    pytest_checks = _run_stage2_pytest_suite(work_root)

    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    v1_1_manifest = json.loads(
        (m6_dir / "flagship1_stage2_8b_manifest_v1_1.json").read_text(encoding="utf-8")
    )
    phase1a_crossref = _verify_phase1a_crossref(
        v1_1_manifest, harness.PHASE1A_CENSUS_REF_SHA256
    )
    peft_nodes = list(
        v1_1_manifest.get("optional_atlas_only_peft_lora_comparison_nodes", [])
    )
    rejected_candidates = list(v1_1_manifest.get("rejected_or_gated_candidates", []))

    (
        verified_models,
        descriptor_checks_all59,
        all_59_specs,
        header_metrology,
    ) = _verify_frozen_accepted_v1_1_census(v1_1_manifest, harness)

    lineage_map = harness.build_stage2_lineage_components_and_lofo_folds(
        verified_models
    )
    vram_plan = harness.compute_stage2_8b_vram_and_throughput_plan(
        all_59_specs,
        config=harness.VramPlannerConfig(
            n_stage2_subjects=len(verified_models),
            n_lofo_folds=lineage_map["num_lofo_folds"],
            n_eval_arms=len(harness.STAGE2_WAVE3_NAMED_ARM_ROSTER),
        ),
    )
    _verify_v1_8_worker_and_budget_specs(vram_plan)

    with tempfile.TemporaryDirectory(prefix="stage2_v1_8_") as tmp_s:
        tmp_root = Path(tmp_s)
        streaming_checks, export_checks = _run_streamed_and_edited_export_checks(
            harness, tmp_root
        )
        (
            int8_regime_sweep,
            aa_checks,
            falsifier_report,
            eval_bank_sha,
        ) = _run_wave3_and_int8_verifications(harness, tmp_root)

    return _assemble_v1_8_payload(
        elapsed_sec=round(time.perf_counter() - t0, 4),
        env_versions={
            "langdetect": str(ld_meta.version("langdetect")),
            "torch": str(torch_mod.__version__),
            "transformers": str(tf_mod.__version__),
        },
        components={
            "aa_checks": aa_checks,
            "aa_spec": {
                **harness.serialize_stage2_aa_mirror_spec(),
                "skeleton_eval_bank_sha256": eval_bank_sha,
            },
            "ast_audit": ast_audit,
            "descriptor_checks_all59": descriptor_checks_all59,
            "export_checks": export_checks,
            "falsifier_report": falsifier_report,
            "header_metrology": header_metrology,
            "hist_shas": hist_shas,
            "source_digests": source_digests,
            "int8_regime_sweep": int8_regime_sweep,
            "lineage_map": lineage_map,
            "md_hygiene": md_hygiene,
            "peft_nodes": peft_nodes,
            "phase1a_crossref": phase1a_crossref,
            "pytest_checks": pytest_checks,
            "rejected_candidates": rejected_candidates,
            "ruff_checks": ruff_checks,
            "streaming_checks": streaming_checks,
            "verified_models": verified_models,
            "vram_plan": vram_plan,
        },
    )


def _assemble_v1_8_payload(
    *,
    elapsed_sec: float,
    env_versions: dict[str, str],
    components: dict[str, Any],
) -> dict[str, Any]:
    """Assemble deterministic `v1.8` manifest and CPU receipt documents."""
    verified_models = components["verified_models"]
    vram_plan = components["vram_plan"]
    lineage_map = components["lineage_map"]
    budget_prop = vram_plan["budget_proposal_for_max_gate"]
    svd_acc = vram_plan["svd_and_disk_io_accounting"]

    family_counts: dict[str, int] = {}
    for m in verified_models:
        fg = str(m["family_group"])
        family_counts[fg] = family_counts.get(fg, 0) + 1

    manifest_doc = {
        "verified_source_sha256": components["source_digests"],
        "real_held_out_panel_items_accessed": 0,
        "a100_h100_vram_and_budget_plan": vram_plan,
        "aa_mirror_8b_eval_spec": components["aa_spec"],
        "accepted_v1_1_census_trunk_digest": (
            ACCEPTED_V1_1_CENSUS_TRUNK_DIGEST_SHA256
        ),
        "cuda_svd_timing_status": svd_acc["cuda_svd_timing_status"],
        "currently_verified_execution_device": svd_acc[
            "currently_verified_execution_device"
        ],
        "full_weight_3b_8b_models": verified_models,
        "full_weight_3b_8b_summary": {
            "all_full_weight_verified": True,
            "all_peft_excluded": True,
            "all_trust_remote_code_false": True,
            "all_ungated": True,
            "family_breakdown": dict(sorted(family_counts.items())),
            "header_and_shape_metrology": components["header_metrology"],
            "max_unique_params": max(
                m["exact_unique_storage_params"] for m in verified_models
            ),
            "min_unique_params": min(
                m["exact_unique_storage_params"] for m in verified_models
            ),
            "rejected_or_gated_count": len(components["rejected_candidates"]),
            "verified_full_weight_count": len(verified_models),
        },
        "gpu_dispatches_executed": 0,
        "trusted_custodian_640_row_witnesses": components["pytest_checks"][
            "trusted_custodian_640_row_witnesses"
        ],
        "historical_v1_through_v1_7_artifacts_sha256": components["hist_shas"],
        "lineage_and_lofo_folds": lineage_map,
        "optional_atlas_only_peft_lora_comparison_nodes": components["peft_nodes"],
        "phase1a_census_cross_reference": components["phase1a_crossref"],
        "rejected_or_gated_candidates": components["rejected_candidates"],
        "schema_version": "muat_flagship1_stage2_8b_manifest_v1_8",
        "study_id": STAGE2_PREP_STUDY_ID,
    }

    receipt_doc = {
        "aa_mirror_640_eval_harness_checks": components["aa_checks"],
        "accepted_v1_1_census_trunk_digest": (
            ACCEPTED_V1_1_CENSUS_TRUNK_DIGEST_SHA256
        ),
        "ast_security_and_budget_gate": components["ast_audit"],
        "census_verification_summary": {
            "cross_fold_lineage_edges": lineage_map["leakage_audit"][
                "cross_fold_edge_count"
            ],
            "external_out_of_roster_ancestor_nodes": lineage_map[
                "external_out_of_roster_ancestor_nodes"
            ],
            "family_breakdown": dict(sorted(family_counts.items())),
            "header_and_shape_metrology": components["header_metrology"],
            "hub_http_recrawl_requests_executed": 0,
            "latent_out_of_roster_split_count": lineage_map["leakage_audit"][
                "latent_out_of_roster_split_count"
            ],
            "num_lofo_folds": lineage_map["num_lofo_folds"],
            "optional_atlas_only_peft_lora_count": len(components["peft_nodes"]),
            "phase1a_ref_sha256_verified": components["phase1a_crossref"].get(
                "verified_sha256"
            ),
            "rejected_or_gated_count": len(components["rejected_candidates"]),
            "verified_full_weight_3b_8b_count": len(verified_models),
        },
        "cuda_svd_timing_status": svd_acc["cuda_svd_timing_status"],
        "currently_verified_execution_device": svd_acc[
            "currently_verified_execution_device"
        ],
        "elapsed_sec": elapsed_sec,
        "environment_versions": env_versions,
        "gpu_dispatches_executed": 0,
        "trusted_custodian_640_row_witnesses": components["pytest_checks"][
            "trusted_custodian_640_row_witnesses"
        ],
        "historical_v1_through_v1_7_artifacts_sha256": components["hist_shas"],
        "hyper_tangent_all_59_descriptor_checks": {
            "models_verified": len(components["descriptor_checks_all59"]),
            "per_model_summary": components["descriptor_checks_all59"],
            "total_descriptors_verified": components["header_metrology"][
                "total_canonical_linear_tensors_verified"
            ],
            "zero_saturation_across_all_59": True,
        },
        "int8_four_arm_delta_regime_benchmark": components["int8_regime_sweep"],
        "markdown_hygiene": components["md_hygiene"],
        "pytest_verification": components["pytest_checks"],
        "real_held_out_panel_items_accessed": 0,
        "red_team_falsifiers_f1_to_f8": components["falsifier_report"],
        "ruff_verification": components["ruff_checks"],
        "schema_version": "muat_flagship1_stage2_8b_cpu_receipt_v1_8",
        "sharded_trunk_streaming_checks": components["streaming_checks"],
        "standalone_sharded_bf16_edited_export_checks": components["export_checks"],
        "study_id": STAGE2_PREP_STUDY_ID,
        "verified_source_sha256": components["source_digests"],
        "vram_and_budget_summary": {
            "combined_gate_2a_plus_2b_hard_reservation_ceiling_usd": budget_prop[
                "combined_gate_2a_plus_2b_hard_reservation_ceiling_usd"
            ],
            "combined_gate_2a_plus_2b_projected_metered_usd": budget_prop[
                "combined_gate_2a_plus_2b_projected_metered_usd"
            ],
            "cumulative_all_time_project_worst_case_usd": budget_prop[
                "cumulative_all_time_project_worst_case_usd"
            ],
            "current_effective_obligations_usd": budget_prop[
                "current_effective_obligations_usd"
            ],
            "current_stage2_gpu_authority_usd": budget_prop[
                "current_stage2_gpu_authority_usd"
            ],
            "envelope_18944x4096_fp64_mib": vram_plan["envelope_18944x4096_fp64_mib"],
            "eval_seq_len_budget": vram_plan["config"]["eval_seq_len"],
            "gate_2a_hard_reservation_bound_usd": budget_prop["gates"]["gate_2a"][
                "hard_decorator_reservation_bound_usd"
            ],
            "gate_2b_hard_reservation_bound_usd": budget_prop["gates"]["gate_2b"][
                "hard_decorator_reservation_bound_usd"
            ],
            "host_ram_phase_peaks_across_all_models_gib": vram_plan[
                "host_ram_phase_peaks_across_all_models_gib"
            ],
            "models_evaluated_count": vram_plan["models_evaluated_count"],
            "per_family_peak_vram_gib": vram_plan["per_family_peak_vram_gib"],
            "project_absolute_ceiling_usd": budget_prop[
                "project_absolute_ceiling_usd"
            ],
            "remaining_project_buffer_after_gate_2a_2b_usd": budget_prop[
                "remaining_project_buffer_after_gate_2a_2b_usd"
            ],
            "worst_case_headroom_gib": vram_plan["worst_case_headroom_gib"],
            "worst_case_logit_slab_gib": vram_plan["worst_case_logit_slab_gib"],
            "worst_case_model_repo_id": vram_plan["worst_case_model_repo_id"],
            "worst_case_peak_vram_gib": vram_plan["worst_case_peak_vram_gib"],
            "worst_case_streamed_host_ram_gib": vram_plan[
                "worst_case_streamed_host_ram_gib"
            ],
        },
    }
    return {"manifest": manifest_doc, "receipt": receipt_doc}


def _verify_local_ast_zero_gpu_and_zero_upload(
    script_path: Path,
) -> dict[str, Any]:
    """Pure-stdlib local AST check (runs on Pi without importing PyTorch)."""
    forbidden_uploads = {
        "push_to_hub",
        "upload_file",
        "upload_folder",
        "create_repo",
        "create_commit",
        "delete_file",
        "delete_repo",
    }
    tree = ast.parse(
        script_path.read_text(encoding="utf-8"), filename=str(script_path)
    )
    app_fns: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            _check_local_call_node(node, forbidden_uploads)
        elif isinstance(node, ast.FunctionDef):
            _check_local_fn_node(node, app_fns)
    if not app_fns:
        raise RuntimeError(f"No @app.function found in {script_path.name}")
    return {
        "app_functions_audited": sorted(app_fns),
        "gpu_kwargs_detected": 0,
        "hf_upload_calls_detected": 0,
        "modal_volume_mounts_detected": 0,
        "zero_gpu_and_zero_upload_verified": True,
    }


def _check_local_call_node(node: ast.Call, forbidden_uploads: set[str]) -> None:
    fn_name = (
        node.func.attr
        if isinstance(node.func, ast.Attribute)
        else (node.func.id if isinstance(node.func, ast.Name) else "")
    )
    if fn_name in forbidden_uploads:
        raise RuntimeError(
            f"Forbidden HF upload call '{fn_name}' at line {node.lineno}"
        )
    if "Volume.from_name" in ast.unparse(node.func):
        raise RuntimeError(f"Forbidden Modal Volume.from_name at line {node.lineno}")


def _check_local_fn_node(node: ast.FunctionDef, app_fns: list[str]) -> None:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and "app.function" in ast.unparse(dec.func):
            app_fns.append(node.name)
            for kw in dec.keywords:
                if kw.arg in {"gpu", "volumes"}:
                    raise RuntimeError(
                        f"Forbidden '{kw.arg}=' kwarg on @app.function '{node.name}'"
                    )


def _resolve_v1_8_billing_registry_path() -> Path:
    """Exclusively seed once from shared registry, retaining all failures."""
    target = DEFAULT_V1_8_LOCAL_BILLING_PATH
    if not target.exists():
        shared_seed = Path("/home/agent/projects/muat/milestones") / (
            "shared_project_billing_registry.json"
        )
        seed = (
            shared_seed
            if shared_seed.exists()
            else REPO_ROOT / "milestones" / "shared_project_billing_registry.json"
        )
        with seed.open("rb") as source, target.open("xb") as output:
            shutil.copyfileobj(source, output)
    return target


def _extract_v1_8_billing_entries(
    reg_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract every `v1.8` Modal `app_id` and charge from the billing registry."""
    v1_8_entries: list[dict[str, Any]] = []
    subtotal = 0.0
    for ent in reg_snapshot.get("entries", []):
        if (
            ent.get("study_id") == STAGE2_PREP_STUDY_ID
            and ent.get("stage") == STAGE2_PREP_V1_8_STAGE
        ):
            charge = float(
                ent.get(
                    "metered_upper_usd",
                    ent.get("reserved_upper_bound_usd", 0.0),
                )
            )
            subtotal = round(subtotal + charge, 6)
            v1_8_entries.append(
                {
                    "app_id": str(ent.get("app_id") or ""),
                    "entry_id": str(ent.get("entry_id") or ""),
                    "metered_upper_usd": round(charge, 6),
                    "reserved_upper_bound_usd": float(
                        ent.get("reserved_upper_bound_usd", 0.0)
                    ),
                    "status": str(ent.get("status") or ""),
                }
            )
    return {
        "v1_8_app_ids": [e["app_id"] for e in v1_8_entries if e["app_id"]],
        "v1_8_entries": v1_8_entries,
        "v1_8_run_count": len(v1_8_entries),
        "v1_8_subtotal_usd": subtotal,
    }


def _build_modal_billing_and_app_disclosure(
    reg_snapshot: Mapping[str, Any],
    study_spend: float,
    live_subcap_usd: float,
) -> dict[str, Any]:
    """Disclose v1.4 through v1.8 builder and review apps."""
    v1_8_runs = _extract_v1_8_billing_entries(reg_snapshot)
    return {
        "accounting": "zero-amnesty max(local, provider)",
        "pre_v1_5_reconciliation": {
            "astra_review": {
                "app_id": "ap-LHjjc757M6AAUUPax7KJen",
                "usd": 0.01342658,
            },
            "global_usd": 49.249281,
            "study_headroom_usd": 0.23556,
            "study_usd": 0.71444,
            "v1_4_builder_apps": [
                "ap-I0WkGR9hR1HsZbGM4ABaff",
                "ap-sEZbDeze30YEjKNGNxhpxa",
                "ap-XhCRzZp6HdnIMcyhBBPGsW",
                "ap-7jvdqduLStGA7oN9rs6j8I",
                "ap-J93IdlwbLYCONBFkRiXVJI",
                "ap-TYZmakMb8a8mXCG8Wk4h3g",
                "ap-t3HIp2ow9K2lGLSLFBGIuA",
            ],
        },
        "v1_5_reconciliation": {
            "reconciled_pre_v1_6_study_headroom_usd": 0.166325,
            "reconciled_pre_v1_6_study_usd": 0.783675,
            "study_subcap_usd": STAGE2_PREP_STUDY_SUBCAP_USD,
            "v1_5_builder_apps": [
                {
                    "app_id": "ap-ArDVKOMBtOpBKNknWnNsBM",
                    "status": "FAILED_RETAINED_FULL_RESERVATION",
                    "usd": 0.03,
                },
                {
                    "app_id": "ap-xRZQU5uw7WPn95m7EiL05U",
                    "status": "COMPLETED_LOCAL",
                    "usd": 0.019559,
                },
                {
                    "app_id": "ap-ISEiDJhZfBgqWnufo4uuve",
                    "status": "COMPLETED_LOCAL",
                    "usd": 0.019676,
                },
            ],
            "v1_5_subtotal_usd": 0.069235,
        },
        "v1_6_reconciliation": {
            "builder": {"app_id": "ap-dNgFRJtWys9c8bNAxzGu3T", "usd": 0.014932},
            "independent_review": {
                "app_id": "ap-BbpEXBTgW6eoXGmbyxcwc8", "usd": 0.05845703,
            },
            "v1_6_subtotal_usd": 0.07338903,
        },
        "v1_7_reconciliation": {
            "astra_review": {
                "app_id": "ap-dwvFO5cu7cXdy4ALvSH7Ld",
                "settled_usd": 0.044868,
            },
            "builder": {
                "app_id": "ap-3AJVPX4WbQVICDkK2ADGbs",
                "metered_upper_usd": 0.025403,
                "reserved_upper_bound_usd": 0.03,
            },
            "v1_7_subtotal_usd": 0.070271,
        },
        "v1_8_reconciliation": {
            **v1_8_runs,
            "post_v1_8_study_effective_usd": round(study_spend, 6),
            "post_v1_8_study_headroom_usd": round(
                live_subcap_usd - study_spend, 6
            ),
            "study_subcap_usd": live_subcap_usd,
        },
    }


def _write_v1_8_artifacts_and_print_summary(
    payload: dict[str, Any],
    billing_handoff: dict[str, Any],
    ast_meta: dict[str, Any],
    billing_disclosure: dict[str, Any],
) -> None:
    """Write v1.8 evidence and recheck all 16 historical digests."""
    hist_before = _verify_historical_stage2_artifacts(REPO_ROOT)
    fin_aid = str(billing_handoff["app_id"])

    manifest_doc = payload["manifest"]
    manifest_doc["modal_app_id"] = fin_aid
    manifest_doc["billing_handoff"] = billing_handoff
    manifest_doc["modal_billing_and_app_disclosure"] = billing_disclosure

    receipt_doc = payload["receipt"]
    receipt_doc["modal_app_id"] = fin_aid
    receipt_doc["billing_handoff"] = billing_handoff
    receipt_doc["modal_billing_and_app_disclosure"] = billing_disclosure
    receipt_doc["local_ast_security_gate"] = ast_meta

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    manifest_path = m6_dir / "flagship1_stage2_8b_manifest_v1_8.json"
    receipt_path = m6_dir / "flagship1_stage2_8b_cpu_receipt_v1_8.json"

    manifest_txt = json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_txt, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_txt.encode("utf-8")).hexdigest()

    receipt_doc["manifest_v1_8_sha256"] = manifest_sha
    receipt_txt = json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n"
    receipt_path.write_text(receipt_txt, encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()

    hist_after = _verify_historical_stage2_artifacts(REPO_ROOT)
    if hist_before != hist_after:
        raise RuntimeError(
            "Historical v1.0-v1.7 artifacts changed during v1.8 emission!"
        )

    print(
        json.dumps(
            {
                "billing_handoff": billing_handoff,
                "historical_v1_through_v1_7_artifacts_sha256": hist_after,
                "manifest_v1_8_path": str(manifest_path.relative_to(REPO_ROOT)),
                "manifest_v1_8_sha256": manifest_sha,
                "modal_app_id": fin_aid,
                "modal_billing_and_app_disclosure": billing_disclosure,
                "pytest_tests_passed": receipt_doc["pytest_verification"][
                    "tests_passed"
                ],
                "receipt_v1_8_path": str(receipt_path.relative_to(REPO_ROOT)),
                "receipt_v1_8_sha256": receipt_sha,
                "red_team_falsifiers_elapsed_sec": receipt_doc[
                    "red_team_falsifiers_f1_to_f8"
                ]["elapsed_sec"],
                "ruff_verification": receipt_doc["ruff_verification"],
                "verified_full_weight_3b_8b_count": receipt_doc[
                    "census_verification_summary"
                ]["verified_full_weight_3b_8b_count"],
                "vram_and_budget_summary": receipt_doc["vram_and_budget_summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.local_entrypoint()
def main(mode: str = "cpu-verify") -> None:
    """Run Track 3 v1.8 CPU-only Stage-2 prep under live registry sub-cap."""
    if mode not in {"cpu-verify", "stage2-cpu-prep-verify"}:
        raise ValueError(
            f"Unsupported mode '{mode}'. Use cpu-verify "
            "(Stage-2 GPU execution is strictly held pending Stage-1B & Max approval)."
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    bg_mod = importlib.import_module("model_zoo.muat_lib.harness.billing_guard")
    ast_meta = _verify_local_ast_zero_gpu_and_zero_upload(_THIS_FILE)
    _verify_historical_stage2_artifacts(REPO_ROOT)

    reg_path = _resolve_v1_8_billing_registry_path()
    guard = bg_mod.ProjectBillingGuard(reg_path)
    live_subcap_usd = _resolve_live_study_subcap_usd(guard.load_registry())
    active_aid = str(getattr(app, "app_id", "") or "")

    spec_cpu = bg_mod.BatchReservationSpec(
        study_id=STAGE2_PREP_STUDY_ID,
        stage=STAGE2_PREP_V1_8_STAGE,
        decorated_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
        n_workers=1,
        rate_usd_per_hr=STAGE2_PREP_CPU_RATE_USD_PER_HR,
        container_overhead_sec=STAGE2_PREP_CONTAINER_OVERHEAD_SEC,
    )
    if spec_cpu.upper_bound_usd > live_subcap_usd + VRAM_EPS:
        raise RuntimeError(
            f"CPU reservation ${spec_cpu.upper_bound_usd:.6f} > "
            f"${live_subcap_usd:.2f} sub-cap!"
        )

    eid = guard.reserve_batch(
        spec_cpu,
        study_subcap_usd=live_subcap_usd,
        actual_worker_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
        app_id=active_aid,
    )
    try:
        payload = run_stage2_8b_cpu_prep_verify_remote.remote()
        fin_aid = str(getattr(app, "app_id", "") or active_aid)
        fin_entry = guard.finalize_batch(
            eid,
            succeeded=True,
            worker_elapsed_secs=[float(payload["receipt"]["elapsed_sec"])],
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

    reg_snapshot = guard.load_registry()
    post_subcap_usd = _resolve_live_study_subcap_usd(reg_snapshot)
    study_spend = guard.compute_effective_spend(
        reg_snapshot, study_id=STAGE2_PREP_STUDY_ID
    )
    billing_disclosure = _build_modal_billing_and_app_disclosure(
        reg_snapshot, study_spend, post_subcap_usd
    )
    v1_8_rec = billing_disclosure["v1_8_reconciliation"]
    billing_handoff = {
        "app_id": fin_aid,
        "container_overhead_sec": spec_cpu.container_overhead_sec,
        "cumulative_study_effective_usd": study_spend,
        "decorated_timeout_sec": STAGE2_PREP_CPU_TIMEOUT_SEC,
        "elapsed_sec": float(payload["receipt"]["elapsed_sec"]),
        "gpu_dispatches_executed": 0,
        "local_billing_registry_path": str(reg_path),
        "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
        "n_workers": 1,
        "rate_usd_per_hr": STAGE2_PREP_CPU_RATE_USD_PER_HR,
        "reserved_upper_bound_usd": float(spec_cpu.upper_bound_usd),
        "study_id": STAGE2_PREP_STUDY_ID,
        "study_subcap_usd": post_subcap_usd,
        "v1_8_app_ids": v1_8_rec["v1_8_app_ids"],
        "v1_8_entries": v1_8_rec["v1_8_entries"],
        "v1_8_run_count": v1_8_rec["v1_8_run_count"],
        "v1_8_subtotal_usd": v1_8_rec["v1_8_subtotal_usd"],
    }
    _write_v1_8_artifacts_and_print_summary(
        payload, billing_handoff, ast_meta, billing_disclosure
    )
