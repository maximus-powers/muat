"""Off-Pi Modal Driver (`v1.1`) for Flagship 2: Spectral MRI & Implicit Nullspace.

Modes:
1. `--mode phase2a-cpu-verify` (default, CPU-only: `cpu=4.0`, `memory=8192`,
   `timeout=360`, `$0.28/hr` -> `$0.030333 <= $0.15` incremental worst-case
   reservation inside `$0.55` cumulative study sub-cap, ZERO GPUs, ZERO multi-GB
   weight downloads, ZERO Modal Volume mounts, ZERO pre-freeze `P_audit_sealed` reads):
   - Verifies byte-for-byte SHA-256 preservation of historical `v1.0` JSON artifacts
     (`155fa3b7...` and `dc3c5a9f...`),
   - AST-verifies zero HuggingFace upload calls (`push_to_hub`, `upload_file`,
     `upload_folder`, `create_repo`, `create_commit`) and strict GPU gating,
   - Runs BOTH default repo `ruff check <3 files>` AND
     `ruff check --select E,F,I,UP,B,SIM,RUF,FURB,PLR0402 <3 files>`,
   - Verifies repo Markdown hygiene (`0` `file:///` links),
   - Runs full `pytest` suite (`24+` tests) on `test_flagship2_spectral_mri_editing.py`,
   - Executes subsecond (`< 1.0s`) deterministic red-team falsifiers `F1..F8`,
   - Queries live `$0`-GPU HuggingFace Hub metadata + `config.json` (`1B-8B`),
   - Runs serial/microbatched (`b=4`) 0-clone `Qwen2ForCausalLM` validator & complete
     5-component `1B-8B` memory accounting table,
   - Emits `flagship2_phase2a_manifest_v1_1.json` and
     `flagship2_phase2a_falsifier_receipt_v1_1.json`.
2. `--mode phase2b-stage1-gpu --confirm-astra-flagship2-gpu-approved`
   (default `False`, fail-closed until independent `gpt-6.3-astra` sign-off).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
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

FLAGSHIP2_STUDY_ID = "flagship2_editing_spectral_mri"
FLAGSHIP2_PHASE2A_SUBCAP_USD = 0.55
FLAGSHIP2_PHASE2A_INCREMENTAL_BUDGET_USD = 0.15
FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC = 360
FLAGSHIP2_CPU_RATE_USD_PER_HR = 0.28
FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC = 1800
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

PRESERVED_V1_ARTIFACTS: dict[str, str] = {
    MANIFEST_V1_RELPATH: (
        "155fa3b7e3a871257a5814cb5b6583a506ddcb87d1f9e08134059d7ed3308998"
    ),
    RECEIPT_V1_RELPATH: (
        "dc3c5a9f86e200f085797f0ce6657e87f017790a9e957236b44130cca616a63c"
    ),
}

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
    """Fail-closed check that historical v1.0 artifacts remain 100% unchanged."""
    verified: dict[str, str] = {}
    for rel, expected_sha in sorted(PRESERVED_V1_ARTIFACTS.items()):
        fpath = root / rel
        if not fpath.exists():
            raise RuntimeError(f"Missing preserved v1.0 artifact: {fpath}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Historical v1.0 immutability violation on {rel}: "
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
    if cpu_ub_usd > FLAGSHIP2_PHASE2A_INCREMENTAL_BUDGET_USD + 1e-9:
        raise RuntimeError(
            f"CPU worst-case ${cpu_ub_usd:.6f} > "
            f"${FLAGSHIP2_PHASE2A_INCREMENTAL_BUDGET_USD:.2f}!"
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


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_flagship2_phase2a_cpu_verify_remote() -> dict[str, Any]:
    """Execute default+PLR0402 Ruff, pytest, <1s F1..F8, Hub pin, & HF 0-clone smoke."""
    import sys

    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch

    from model_zoo.muat_lib.flagship2_spectral_mri_editing import (
        ALL_SIX_MATCHED_ARM_NAMES,
        DEFAULT_CONDUCTANCE_COND_EXPONENT,
        DEFAULT_CROWDING_AMPLIFICATION_THRESHOLD,
        DEFAULT_MAX_ROUTED_LAYERS,
        DEFAULT_RANGE_FEASIBILITY_TOL,
        MUAT_BUILDER_ARM_NAME,
        ROUTER_LINEARIZED_MODEL_SCOPE,
        MatchedAccessEditingChallengerSuite,
        audit_and_smoke_serial_microbatched_hf_editing,
        run_all_flagship2_subsecond_falsifiers,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    # 0. Verify byte-for-byte immutability of historical v1.0 JSON artifacts
    preserved_v1 = verify_preserved_v1_artifacts(work_root)

    # 1. AST verification across all 3 Flagship 2 Python files
    ast_check = verify_flagship2_driver_ast_and_upload_ban(work_root)
    code_digests = compute_flagship2_code_digests(work_root)

    # 2A. Default repo Ruff check (no --select override!)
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
        raise RuntimeError(
            f"Default repo Flagship-2 Ruff check failed:\n"
            f"{ruff_default_proc.stdout}\n{ruff_default_proc.stderr}"
        )

    # 2B. Strict scoped Ruff check including PLR0402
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
        raise RuntimeError(
            f"Strict Flagship-2 Ruff check ({ruff_strict_rules}) failed:\n"
            f"{ruff_strict_proc.stdout}\n{ruff_strict_proc.stderr}"
        )

    # 3. Markdown repository hygiene (0 file:/// links)
    prereg_path = work_root / PREREG_RELPATH
    md_hygiene = verify_markdown_repo_hygiene(
        [prereg_path, *sorted((work_root / "milestones").rglob("*.md"))],
        handoff_path=work_root / "milestones" / "HANDOFF.md",
    )

    # 4. Pytest unit & falsifier suite (24+ tests covering all Astra counterexamples)
    pytest_cmd = [
        "python",
        "-m",
        "pytest",
        "-v",
        "--disable-warnings",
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
    if pytest_passed_count < 24:
        raise RuntimeError(
            f"Expected >= 24 passed tests, parsed {pytest_passed_count}:\n"
            f"{py_proc.stdout}"
        )

    # 5. Warm ATen LAPACK threadpool once, then run <1s F1..F8 falsifier suite
    _ = torch.linalg.qr(torch.eye(4, dtype=torch.float64))
    falsifier_suite = run_all_flagship2_subsecond_falsifiers(repo_root=work_root)

    # 6. Live $0-GPU HuggingFace Hub 1B-8B open-weight metadata & config.json pin
    roster_census = _audit_open_llm_1b_8b_roster_in_container()

    # 7. Serial/microbatched (b=4) 0-clone real HF Qwen2ForCausalLM smoke + 1B-8B RAM
    ungated_roster_models = [
        m for m in roster_census["audited_models"] if not m["gated_on_hub"]
    ]
    hf_serial_smoke = audit_and_smoke_serial_microbatched_hf_editing(
        microbatch_size=4,
        roster_specs=ungated_roster_models,
    )

    manifest_doc: dict[str, Any] = {
        "anti_monoculture_roles": {
            "adversarial_challenger_arms": list(
                MatchedAccessEditingChallengerSuite.ARM_NAMES
            ),
            "adversarial_challenger_class": "MatchedAccessEditingChallengerSuite",
            "all_six_matched_arms": list(ALL_SIX_MATCHED_ARM_NAMES),
            "consume_once_sealed_bank_enforced": True,
            "four_probe_roles": ["P_enc", "P_opt", "P_val", "P_audit_sealed"],
            "linalg_precision": "torch.float64",
            "live_realized_weight_freeze_verification": True,
            "muat_builder_arm": MUAT_BUILDER_ARM_NAME,
            "muat_builder_class": "SpectralMRIImplicitEditor",
            "p_enc_active_layer_sensing": True,
            "p_opt_p_val_strictly_disjoint_in_h_prot": True,
            "sealed_evaluator_class": "SealedEditingAuditEvaluator",
            "sealed_guard_class": "EditingSealedSplitAccessGuard",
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
            "future_gpu_gate_cli_flag": "--confirm-astra-flagship2-gpu-approved",
            "future_gpu_gate_default": False,
            "future_gpu_mode": "phase2b-stage1-gpu",
            "global_project_cap_usd": 50.0,
            "gpu_runs_dispatched_in_phase2a": 0,
            "modal_app_name": "muat-flagship2-spectral-mri-editing",
            "modal_volume_mounts_allowed": 0,
            "phase2a_cumulative_study_subcap_usd": FLAGSHIP2_PHASE2A_SUBCAP_USD,
            "phase2a_v1_1_incremental_budget_usd": (
                FLAGSHIP2_PHASE2A_INCREMENTAL_BUDGET_USD
            ),
            "weight_shard_bytes_downloaded_in_phase2a": 0,
        },
        "five_component_1b_8b_working_memory_table": hf_serial_smoke[
            "five_component_1b_8b_memory_table"
        ],
        "frozen_code_and_prereg_sha256": code_digests,
        "open_llm_1b_8b_subject_roster": roster_census,
        "parent_v1_0_commit_sha": "0f7f870cd6f113d0a7a734b8a8ccedaba896ccf9",
        "preserved_v1_0_artifacts_sha256": preserved_v1,
        "preregistered_phase2b_batch_schedule": [1, 8, 32, 128, 256],
        "preregistered_router_hyperparameters": {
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
            "max_routed_layers_k": DEFAULT_MAX_ROUTED_LAYERS,
            "range_feasibility_tol": DEFAULT_RANGE_FEASIBILITY_TOL,
        },
        "protocol_version": "v1.1",
        "schema_version": "muat_flagship2_phase2a_manifest_v1_1",
    }

    elapsed_sec = time.perf_counter() - t0
    return {
        "ast_gate_and_upload_audit": ast_check,
        "code_and_prereg_sha256": code_digests,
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
        "preserved_v1_0_artifacts_sha256": preserved_v1,
        "pytest_verification": {
            "command": " ".join(pytest_cmd),
            "passed_count": pytest_passed_count,
            "returncode": py_proc.returncode,
            "stdout_tail": py_proc.stdout.strip().splitlines()[-10:],
        },
        "ruff_verification": {
            "default_command": " ".join(ruff_default_cmd),
            "default_returncode": ruff_default_proc.returncode,
            "strict_command": " ".join(ruff_strict_cmd),
            "strict_returncode": ruff_strict_proc.returncode,
            "strict_rules_selected": ruff_strict_rules.split(","),
            "targets": list(SCOPED_FLAGSHIP2_PYTHON_TARGETS),
        },
        "subsecond_falsifier_suite": falsifier_suite,
    }


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_flagship2_phase2b_stage1_gpu_remote() -> dict[str, Any]:
    """Astra-gated Phase-2B Stage-1 L4 worker placeholder (never called in Phase 2A)."""
    raise RuntimeError(
        "Phase-2B Stage-1 GPU execution requires Astra Stage-1 sign-off and "
        "approved Phase-2B GPU sub-cap allocation!"
    )


@app.local_entrypoint()
def main(
    mode: str = "phase2a-cpu-verify",
    confirm_astra_flagship2_gpu_approved: bool = False,
) -> None:
    """Run Flagship 2 Phase-2A v1.1 Modal CPU preflight or Astra-gated Stage-1."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    preserved_before = verify_preserved_v1_artifacts(REPO_ROOT)
    ast_meta = verify_flagship2_driver_ast_and_upload_ban(REPO_ROOT)
    local_digests = compute_flagship2_code_digests(REPO_ROOT)

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    guard = ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")

    if mode == "phase2a-cpu-verify":
        spec_cpu = BatchReservationSpec(
            study_id=FLAGSHIP2_STUDY_ID,
            stage="flagship2_phase2a_cpu_verify_v1_1",
            decorated_timeout_sec=FLAGSHIP2_CPU_VERIFY_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP2_CPU_RATE_USD_PER_HR,
        )
        if spec_cpu.upper_bound_usd > FLAGSHIP2_PHASE2A_INCREMENTAL_BUDGET_USD + 1e-9:
            raise RuntimeError(
                f"CPU reservation ${spec_cpu.upper_bound_usd:.6f} exceeds "
                f"${FLAGSHIP2_PHASE2A_INCREMENTAL_BUDGET_USD:.2f} incremental cap!"
            )

        eid = guard.reserve_batch(
            spec_cpu,
            study_subcap_usd=FLAGSHIP2_PHASE2A_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship2_phase2a_cpu_verify_remote"]
            ),
            app_id=active_aid,
        )
        try:
            remote_out = run_flagship2_phase2a_cpu_verify_remote.remote()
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

        if remote_out["code_and_prereg_sha256"] != local_digests:
            raise RuntimeError("Local vs remote Flagship 2 SHA-256 digest mismatch!")
        if remote_out["preserved_v1_0_artifacts_sha256"] != preserved_before:
            raise RuntimeError("Preserved v1.0 artifact digest mismatch!")

        manifest_doc = dict(remote_out["manifest_doc"])
        manifest_txt = json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n"
        manifest_path = REPO_ROOT / MANIFEST_V1_1_RELPATH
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
                "local_isolated_billing_registry_path": str(reg_path),
                "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
                "n_workers": 1,
                "rate_usd_per_hr": FLAGSHIP2_CPU_RATE_USD_PER_HR,
                "reserved_upper_bound_usd": spec_cpu.upper_bound_usd,
                "study_id": FLAGSHIP2_STUDY_ID,
                "study_subcap_usd": FLAGSHIP2_PHASE2A_SUBCAP_USD,
            },
            "code_and_prereg_sha256": local_digests,
            "elapsed_sec": float(remote_out["elapsed_sec"]),
            "hf_serial_microbatched_smoke_and_memory": remote_out[
                "hf_serial_microbatched_smoke_and_memory"
            ],
            "manifest_v1_1_relpath": MANIFEST_V1_1_RELPATH,
            "manifest_v1_1_sha256": manifest_sha,
            "markdown_hygiene": remote_out["markdown_hygiene"],
            "modal_app_id": fin_aid,
            "open_llm_1b_8b_roster_summary": remote_out[
                "open_llm_1b_8b_roster_summary"
            ],
            "parent_v1_0_commit_sha": "0f7f870cd6f113d0a7a734b8a8ccedaba896ccf9",
            "preserved_v1_0_artifacts_sha256": verify_preserved_v1_artifacts(REPO_ROOT),
            "prereg_markdown_sha256": local_digests[PREREG_RELPATH],
            "protocol_version": "v1.1",
            "pytest_verification": remote_out["pytest_verification"],
            "ruff_verification": remote_out["ruff_verification"],
            "schema_version": "muat_flagship2_phase2a_falsifier_receipt_v1_1",
            "sealed_audit_pre_freeze_touches": 0,
            "subsecond_falsifier_suite": remote_out["subsecond_falsifier_suite"],
        }
        receipt_txt = json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n"
        receipt_path = REPO_ROOT / RECEIPT_V1_1_RELPATH
        receipt_path.write_text(receipt_txt, encoding="utf-8")
        receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()

        # Final post-write check that v1.0 historical artifacts remain 100% unchanged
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
                    "manifest_v1_1_sha256": manifest_sha,
                    "modal_app_id": fin_aid,
                    "open_llm_1b_8b_roster_summary": remote_out[
                        "open_llm_1b_8b_roster_summary"
                    ],
                    "preserved_v1_0_artifacts_sha256": preserved_after,
                    "prereg_markdown_sha256": local_digests[PREREG_RELPATH],
                    "pytest_passed_count": remote_out["pytest_verification"][
                        "passed_count"
                    ],
                    "receipt_v1_1_sha256": receipt_sha,
                },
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
                "(requires independent gpt-6.3-astra Phase-2A v1.1 audit & sign-off)!"
            )
        _ = run_flagship2_phase2b_stage1_gpu_remote.remote()
        return

    raise ValueError(
        f"Unsupported mode '{mode}'; expected 'phase2a-cpu-verify' or "
        "'phase2b-stage1-gpu'."
    )
