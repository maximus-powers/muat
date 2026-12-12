"""Off-Pi Modal CPU-Only Driver for Flagship 1 Stage-2 (MUAT-8B) Prep.

Strictly enforces the Track 3 <= $0.25 CPU-only sub-cap and HARD $0 GPU GATE:
  - ZERO `gpu=` kwargs on ANY `@app.function` (verified fail-closed by AST).
  - ZERO Modal Volume mounts and ZERO HuggingFace Hub upload/mutation calls.
  - ZERO multi-GB weight downloads: inspects real 3B-8B HF checkpoints solely
    via `HfApi.model_info(...)` + lightweight JSON files (`config.json`,
    `model.safetensors.index.json`, `tokenizer_config.json`) + `meta`-device
    instantiation.
  - Runs compact synthetic multi-shard Qwen3 (36L), Qwen2 (28L), & Llama (32L)
    streaming/SVD/4-arm/INT8/export tests, <1s Red-Team Falsifiers (F1..F8),
    full pytest suite, scoped Ruff (`E,F,I,UP,B,SIM,RUF,FURB`), & Markdown
    0-`file:///` hygiene verification inside `--mode stage2-cpu-prep-verify`.
"""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

STAGE2_PREP_STUDY_ID = "flagship1_stage2_8b_prep"
STAGE2_PREP_STUDY_SUBCAP_USD = 0.25
STAGE2_PREP_CPU_TIMEOUT_SEC = 360
STAGE2_PREP_CPU_RATE_USD_PER_HR = 0.40
STAGE2_PREP_CONTAINER_OVERHEAD_SEC = 30.0
STAGE2_PREP_TARGET_FULL_WEIGHT_COUNT = 52
STAGE2_PREP_MIN_FULL_WEIGHT_COUNT = 45

PHASE1A_REF_LOCAL_PATH = Path("/tmp/flagship1_phase1a_census_ref.json")
PHASE1A_REF_REMOTE_PATH = Path("/workspace/muat/phase1a_census_ref.json")

SCOPED_STAGE2_RUFF_TARGETS: tuple[str, ...] = (
    "model_zoo/muat_lib/flagship1_stage2_8b_harness.py",
    "model_zoo/muat_lib/tests/test_flagship1_stage2_8b_harness.py",
    "milestones/scripts/modal_flagship1_stage2_8b_prep.py",
)

EXCLUDED_REPO_NAME_RE = re.compile(
    r"(gguf|awq|gptq|exl2|mlx|bnb|int4|int8|fp8|nf4|4bit|8bit|"
    r"lora|qlora|peft|adapter|quant|dummy|tiny-random|unittest|test-model|"
    r"reward|rm-|embed|rerank|classifier|vision|vl-|audio|omni)",
    re.IGNORECASE,
)

EXCLUDED_TAG_RE = re.compile(
    r"^(gguf|awq|gptq|exl2|mlx|bnb|bitsandbytes|quantized|peft|lora|adapter)$",
    re.IGNORECASE,
)

# Reuse identical base pip layers as Lane-C for cached Modal image hit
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

if PHASE1A_REF_LOCAL_PATH.exists():
    image = image.add_local_file(
        str(PHASE1A_REF_LOCAL_PATH),
        remote_path=str(PHASE1A_REF_REMOTE_PATH),
    )

app = modal.App("muat-flagship1-stage2-8b-cpu-prep", image=image)


def _fetch_single_safetensors_header_keys(
    repo_id: str,
    sha: str,
    token: str | None,
) -> tuple[set[str], int]:
    """Read ONLY the small JSON header of `model.safetensors` via HTTP Range."""
    url = f"https://huggingface.co/{repo_id}/resolve/{sha}/model.safetensors"
    headers = {"Range": "bytes=0-262143"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read()
    if len(raw) < 16:
        raise ValueError("Truncated safetensors header response.")
    header_len = int(struct.unpack("<Q", raw[:8])[0])
    if 8 + header_len > len(raw):
        req2 = urllib.request.Request(
            url,
            headers={
                **headers,
                "Range": f"bytes=0-{8 + header_len - 1}",
            },
        )
        with urllib.request.urlopen(req2, timeout=20) as resp2:
            raw = resp2.read()
    header_doc = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    keys = {k for k in header_doc if k != "__metadata__"}
    return keys, len(raw)


def _extract_base_model_ancestors(info: Any) -> list[str]:
    """Extract base_model ancestors from HF tags and card_data metadata."""
    ancestors: set[str] = set()
    for tag in getattr(info, "tags", None) or []:
        t = str(tag)
        if t.startswith("base_model:"):
            parts = t.split(":")
            cand = parts[-1].strip()
            if "/" in cand:
                ancestors.add(cand)
    card_data = getattr(info, "card_data", None)
    if card_data is not None:
        raw_bm = getattr(card_data, "base_model", None)
        if isinstance(raw_bm, str) and "/" in raw_bm:
            ancestors.add(raw_bm.strip())
        elif isinstance(raw_bm, list):
            for item in raw_bm:
                s_item = str(item).strip()
                if "/" in s_item:
                    ancestors.add(s_item)
    return sorted(ancestors)


def _extract_license(info: Any) -> str:
    """Extract normalized license identifier from HF model_info."""
    for tag in getattr(info, "tags", None) or []:
        t = str(tag)
        if t.startswith("license:"):
            return t.split(":", 1)[1].strip()
    card_data = getattr(info, "card_data", None)
    if card_data is not None:
        lic = getattr(card_data, "license", None)
        if isinstance(lic, str) and lic.strip():
            return lic.strip()
    return "unknown"


def _audit_single_stage2_candidate(
    api: Any,
    token: str | None,
    cand: dict[str, str],
    work_tmp: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Metadata-only live HF audit of one 3B-8B full-weight candidate (0 GB weights)."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForCausalLM

    from model_zoo.muat_lib.flagship1_stage2_8b_harness import (
        STAGE2_MAX_UNIQUE_PARAMS,
        STAGE2_MIN_UNIQUE_PARAMS,
        SUPPORTED_STAGE2_MODEL_TYPES,
        expected_canonical_trunk_keys,
        infer_stage2_family_group,
    )

    repo_id = cand["repo_id"]
    try:
        info = api.model_info(repo_id, files_metadata=False)
    except Exception as exc:
        return None, {
            "repo_id": repo_id,
            "reason": "hub_lookup_failed",
            "detail": str(exc)[:200],
        }

    if bool(getattr(info, "gated", False)):
        return None, {
            "repo_id": repo_id,
            "reason": "gated_checkpoint",
            "gated": True,
            "sha": str(getattr(info, "sha", "") or ""),
        }

    sha = str(getattr(info, "sha", "") or "").strip()
    if len(sha) != 40:
        return None, {
            "repo_id": repo_id,
            "reason": "invalid_sha",
            "sha": sha,
        }

    tags = [str(t) for t in (getattr(info, "tags", None) or [])]
    if any(EXCLUDED_TAG_RE.match(t) for t in tags):
        return None, {
            "repo_id": repo_id,
            "reason": "excluded_quant_or_peft_tag",
            "sha": sha,
        }

    siblings = [str(s.rfilename) for s in (getattr(info, "siblings", None) or [])]
    sibling_set = set(siblings)
    if "adapter_config.json" in sibling_set and (
        "model.safetensors.index.json" not in sibling_set
        and "model.safetensors" not in sibling_set
    ):
        return None, {
            "repo_id": repo_id,
            "reason": "peft_adapter_not_full_weight",
            "sha": sha,
        }

    if "config.json" not in sibling_set:
        return None, {
            "repo_id": repo_id,
            "reason": "missing_config_json",
            "sha": sha,
        }

    has_sharded_idx = "model.safetensors.index.json" in sibling_set
    has_single_st = "model.safetensors" in sibling_set
    if not (has_sharded_idx or has_single_st):
        return None, {
            "repo_id": repo_id,
            "reason": "no_safetensors_weights",
            "sha": sha,
        }

    repo_cache = work_tmp / hashlib.sha256(repo_id.encode("utf-8")).hexdigest()[:16]
    repo_cache.mkdir(parents=True, exist_ok=True)
    try:
        cfg_file = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="config.json",
                revision=sha,
                token=token,
                local_dir=str(repo_cache),
            )
        )
        cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, {
            "repo_id": repo_id,
            "reason": "config_download_failed",
            "detail": str(exc)[:200],
            "sha": sha,
        }

    if "auto_map" in cfg_raw:
        return None, {
            "repo_id": repo_id,
            "reason": "requires_trust_remote_code",
            "sha": sha,
        }
    if "quantization_config" in cfg_raw:
        return None, {
            "repo_id": repo_id,
            "reason": "quantized_checkpoint_excluded",
            "sha": sha,
        }

    model_type = str(cfg_raw.get("model_type") or "").strip().lower()
    if model_type not in SUPPORTED_STAGE2_MODEL_TYPES:
        return None, {
            "repo_id": repo_id,
            "reason": f"unsupported_model_type:{model_type}",
            "sha": sha,
        }

    architectures = [str(a) for a in (cfg_raw.get("architectures") or [])]
    if not any(a.endswith("ForCausalLM") for a in architectures):
        return None, {
            "repo_id": repo_id,
            "reason": f"non_causal_lm_architecture:{architectures}",
            "sha": sha,
        }

    # Optional lightweight tokenizer_config.json inspection
    tokenizer_class = None
    has_chat_template = False
    if "tokenizer_config.json" in sibling_set:
        try:
            tok_file = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename="tokenizer_config.json",
                    revision=sha,
                    token=token,
                    local_dir=str(repo_cache),
                )
            )
            tok_raw = json.loads(tok_file.read_text(encoding="utf-8"))
            tokenizer_class = tok_raw.get("tokenizer_class")
            has_chat_template = bool(tok_raw.get("chat_template"))
        except Exception:
            tokenizer_class = None

    # Meta-device instantiation (0 weight bytes downloaded, exact param count!)
    try:
        hf_cfg = AutoConfig.from_pretrained(
            str(cfg_file.parent), trust_remote_code=False
        )
        with torch.device("meta"):
            meta_model = AutoModelForCausalLM.from_config(hf_cfg)
            if hasattr(meta_model, "tie_weights"):
                meta_model.tie_weights()
    except Exception as exc:
        return None, {
            "repo_id": repo_id,
            "reason": "meta_instantiation_failed",
            "detail": str(exc)[:200],
            "sha": sha,
        }

    seen_param_ids: set[int] = set()
    unique_params = 0
    for _, param in meta_model.named_parameters():
        pid = id(param)
        if pid not in seen_param_ids:
            seen_param_ids.add(pid)
            unique_params += param.numel()

    tie_emb = bool(getattr(hf_cfg, "tie_word_embeddings", False))
    vocab_size = int(getattr(hf_cfg, "vocab_size", 0))
    hidden_size = int(getattr(hf_cfg, "hidden_size", 0))
    intermediate_size = int(getattr(hf_cfg, "intermediate_size", 0))
    num_hidden_layers = int(getattr(hf_cfg, "num_hidden_layers", 0))
    num_attention_heads = int(getattr(hf_cfg, "num_attention_heads", 0))
    num_key_value_heads = int(
        getattr(hf_cfg, "num_key_value_heads", num_attention_heads)
    )

    if tie_emb:
        in_emb = meta_model.get_input_embeddings()
        out_emb = meta_model.get_output_embeddings()
        if (
            in_emb is not None
            and out_emb is not None
            and id(in_emb.weight) != id(out_emb.weight)
        ):
            unique_params -= vocab_size * hidden_size

    if not (STAGE2_MIN_UNIQUE_PARAMS <= unique_params <= STAGE2_MAX_UNIQUE_PARAMS):
        return None, {
            "repo_id": repo_id,
            "reason": "outside_3b_8b_param_window",
            "exact_unique_storage_params": unique_params,
            "sha": sha,
        }

    # Verify safetensors key coverage without downloading weight payloads
    expected_trunk = set(expected_canonical_trunk_keys(num_hidden_layers))
    shard_count = 1
    weight_format = "safetensors_single"
    index_total_size_bytes: int | None = None
    header_bytes_fetched = 0

    if has_sharded_idx:
        weight_format = "safetensors_sharded"
        try:
            idx_file = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename="model.safetensors.index.json",
                    revision=sha,
                    token=token,
                    local_dir=str(repo_cache),
                )
            )
            idx_raw = json.loads(idx_file.read_text(encoding="utf-8"))
            wmap = idx_raw.get("weight_map", {})
            st_keys = set(wmap.keys())
            shard_count = len(set(wmap.values()))
            tsize = idx_raw.get("metadata", {}).get("total_size")
            index_total_size_bytes = int(tsize) if tsize is not None else None
            header_bytes_fetched = idx_file.stat().st_size
        except Exception as exc:
            return None, {
                "repo_id": repo_id,
                "reason": "index_json_download_failed",
                "detail": str(exc)[:200],
                "sha": sha,
            }
    else:
        try:
            st_keys, header_bytes_fetched = _fetch_single_safetensors_header_keys(
                repo_id, sha, token
            )
        except Exception as exc:
            return None, {
                "repo_id": repo_id,
                "reason": "single_safetensors_header_failed",
                "detail": str(exc)[:200],
                "sha": sha,
            }

    missing_trunk = sorted(expected_trunk - st_keys)
    if missing_trunk:
        return None, {
            "repo_id": repo_id,
            "reason": "incomplete_canonical_trunk_keys",
            "missing_count": len(missing_trunk),
            "first_missing": missing_trunk[0],
            "sha": sha,
        }

    qk_norm_keys = sorted(
        k
        for k in st_keys
        if k.endswith(".self_attn.q_norm.weight")
        or k.endswith(".self_attn.k_norm.weight")
    )
    has_native_qk_norm = len(qk_norm_keys) > 0

    fam = infer_stage2_family_group(
        repo_id,
        model_type,
        explicit_family=cand.get("family_group") or None,
    )
    return (
        {
            "architectures": architectures,
            "base_model_ancestors": _extract_base_model_ancestors(info),
            "exact_unique_storage_params": unique_params,
            "family_group": fam,
            "gated": False,
            "has_chat_template": has_chat_template,
            "has_native_qk_norm": has_native_qk_norm,
            "hidden_size": hidden_size,
            "index_total_size_bytes": index_total_size_bytes,
            "intermediate_size": intermediate_size,
            "is_full_weight_subject": True,
            "license": _extract_license(info),
            "lineage_root": cand.get("lineage_root") or "",
            "metadata_bytes_fetched": header_bytes_fetched,
            "model_type": model_type,
            "native_qk_norm_weight_count": len(qk_norm_keys),
            "num_attention_heads": num_attention_heads,
            "num_hidden_layers": num_hidden_layers,
            "num_key_value_heads": num_key_value_heads,
            "peft_adapter": False,
            "repo_id": repo_id,
            "role_tag": cand.get("role_tag", "stage2_hub_discovered"),
            "sha": sha,
            "shard_count": shard_count,
            "tie_word_embeddings": tie_emb,
            "tokenizer_class": tokenizer_class,
            "trunk_linear_projection_count": len(expected_trunk),
            "trust_remote_code": False,
            "vocab_size": vocab_size,
            "weight_format": weight_format,
        },
        None,
    )


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=STAGE2_PREP_CPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_stage2_8b_cpu_prep_verify_remote() -> dict[str, Any]:
    """Execute full Track 3 CPU-only census, harness tests, falsifiers, & linting."""
    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    import torch
    import transformers
    from huggingface_hub import HfApi

    from model_zoo.muat_lib.flagship1_stage2_8b_harness import (
        CURATED_STAGE2_3B_8B_CANDIDATES,
        FLAGSHIP_8B_ARCH_SPECS,
        PHASE1A_CENSUS_REF_SHA256,
        ShardedConvertedTrunkScratchScope,
        build_compact_synthetic_causal_lm,
        build_stage2_aa_mirror_eval_bank_skeleton,
        build_stage2_lineage_components_and_lofo_folds,
        compare_int8_unmerged_adapter_vs_fixed_scale_merged,
        compute_eval_bank_sha256,
        compute_stage2_8b_vram_and_throughput_plan,
        encode_stage2_8b_matrix_descriptors,
        export_and_verify_standalone_sharded_bf16_checkpoint,
        run_exact_cap_bucketed_generation,
        run_stage2_8b_red_team_falsifiers,
        serialize_stage2_aa_mirror_spec,
        stream_four_arm_merges,
        stream_fp64_balanced_svd_factors,
        validate_pre_judge_eval_shards,
        verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    # 1. Hard AST zero-GPU & zero-HF-upload security gate
    prep_script = (
        work_root / "milestones" / "scripts" / "modal_flagship1_stage2_8b_prep.py"
    )
    ast_audit = verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(
        prep_script,
        max_cpu_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
        max_cpu_reservation_usd=STAGE2_PREP_STUDY_SUBCAP_USD,
        cpu_rate_usd_per_hr=STAGE2_PREP_CPU_RATE_USD_PER_HR,
        container_overhead_sec=STAGE2_PREP_CONTAINER_OVERHEAD_SEC,
    )

    # 2. Scoped Ruff check (`E, F, I, UP, B, SIM, RUF, FURB`)
    ruff_proc = subprocess.run(
        [
            "ruff",
            "check",
            "--select",
            "E,F,I,UP,B,SIM,RUF,FURB",
            *SCOPED_STAGE2_RUFF_TARGETS,
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Scoped Ruff check failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    # 3. Full pytest suite for Stage-2 harness
    pytest_proc = subprocess.run(
        [
            "pytest",
            "-q",
            "model_zoo/muat_lib/tests/test_flagship1_stage2_8b_harness.py",
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if pytest_proc.returncode != 0:
        raise RuntimeError(
            f"Stage-2 pytest suite failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}"
        )
    passed_match = re.search(r"(\d+)\s+passed", pytest_proc.stdout)
    pytest_passed_count = int(passed_match.group(1)) if passed_match else 0
    if pytest_passed_count <= 0:
        raise RuntimeError(
            f"Could not parse pytest passed count from:\n{pytest_proc.stdout}"
        )

    # 4. Markdown 0-file:/// hygiene check across existing PREREG if present
    prereg_path = (
        work_root
        / "milestones"
        / "06_empirical_and_open_llms"
        / "FLAGSHIP1_STAGE2_MUAT8B_PREREG.md"
    )
    md_paths = [prereg_path] if prereg_path.exists() else []
    md_hygiene = (
        verify_markdown_repo_hygiene(md_paths)
        if md_paths
        else {"checked_files": 0, "file_uri_violations": 0}
    )

    # 5. Cross-reference Phase-1A census reference JSON
    phase1a_crossref: dict[str, Any] = {
        "expected_sha256": PHASE1A_CENSUS_REF_SHA256,
        "file_present": PHASE1A_REF_REMOTE_PATH.exists(),
    }
    phase1a_stage2_metadata_repos: list[str] = []
    phase1a_stage2_peft_lora_nodes: list[dict[str, Any]] = []
    if PHASE1A_REF_REMOTE_PATH.exists():
        raw_bytes = PHASE1A_REF_REMOTE_PATH.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != PHASE1A_CENSUS_REF_SHA256:
            raise RuntimeError(
                f"Phase-1A census SHA-256 mismatch: "
                f"{actual_sha} != {PHASE1A_CENSUS_REF_SHA256}"
            )
        p1a = json.loads(raw_bytes.decode("utf-8"))
        phase1a_stage2_metadata_repos = [
            str(m["repo_id"]) for m in p1a.get("stage2_metadata_only_models", [])
        ]
        phase1a_stage2_peft_lora_nodes = [
            {
                "adapter_repo_id": str(n["adapter_repo_id"]),
                "base_repo_id": str(n["base_repo_id"]),
                "base_sha": str(n["base_sha"]),
                "lora_alpha": int(n["lora_alpha"]),
                "peft_adapter": True,
                "r": int(n["r"]),
                "role": "optional_atlas_only_adapter_comparison_node",
                "sha": str(n["sha"]),
                "target_modules": list(n.get("target_modules", [])),
            }
            for n in p1a.get("stage2_verified_peft_lora_nodes", [])
        ]
        phase1a_crossref.update(
            {
                "verified_sha256": actual_sha,
                "phase1a_stage2_metadata_only_count": len(
                    phase1a_stage2_metadata_repos
                ),
                "phase1a_stage2_peft_lora_count": len(phase1a_stage2_peft_lora_nodes),
                "phase1a_total_stage2_cataloged": (
                    len(phase1a_stage2_metadata_repos)
                    + len(phase1a_stage2_peft_lora_nodes)
                ),
            }
        )

    # 6. Live $0-GPU Hugging Face Hub 3B-8B full-weight checkpoint census
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    api = HfApi(token=token)
    verified_models: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, Any]] = []
    seen_repo_ids: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="stage2_census_") as tmp_s:
        tmp_root = Path(tmp_s)
        curated_list = list(CURATED_STAGE2_3B_8B_CANDIDATES)
        for c in curated_list:
            seen_repo_ids.add(c["repo_id"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(_audit_single_stage2_candidate, api, token, c, tmp_root)
                for c in curated_list
            ]
            for fut in concurrent.futures.as_completed(futs):
                ok_rec, rej_rec = fut.result()
                if ok_rec is not None:
                    verified_models.append(ok_rec)
                elif rej_rec is not None:
                    rejected_candidates.append(rej_rec)

        # Backfill via HfApi().list_models if verified count < target
        if len(verified_models) < STAGE2_PREP_TARGET_FULL_WEIGHT_COUNT:
            search_specs = (
                ("Qwen2.5-7B", "qwen2_5", "Qwen/Qwen2.5-7B"),
                ("Qwen3-8B", "qwen3", "Qwen/Qwen3-8B-Base"),
                ("Qwen3-4B", "qwen3", "Qwen/Qwen3-4B-Base"),
                ("Llama-3.1-8B", "llama3_8b", "NousResearch/Meta-Llama-3.1-8B"),
                ("Mistral-7B", "mistral", "mistralai/Mistral-7B-v0.1"),
                ("OLMo-2-1124-7B", "olmo2", "allenai/OLMo-2-1124-7B"),
            )
            extra_cands: list[dict[str, str]] = []
            for query, fam, root in search_specs:
                try:
                    hits = api.list_models(
                        search=query,
                        filter="safetensors",
                        sort="downloads",
                        limit=25,
                    )
                    for hit in hits:
                        rid = str(hit.id)
                        if rid in seen_repo_ids:
                            continue
                        if EXCLUDED_REPO_NAME_RE.search(rid):
                            continue
                        seen_repo_ids.add(rid)
                        extra_cands.append(
                            {
                                "repo_id": rid,
                                "family_group": fam,
                                "lineage_root": root,
                                "role_tag": f"stage2_hub_backfill_{fam}",
                            }
                        )
                except Exception:
                    continue

            if extra_cands:
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    futs = [
                        pool.submit(
                            _audit_single_stage2_candidate, api, token, c, tmp_root
                        )
                        for c in extra_cands
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        ok_rec, rej_rec = fut.result()
                        if ok_rec is not None:
                            verified_models.append(ok_rec)
                        elif rej_rec is not None:
                            rejected_candidates.append(rej_rec)

        verified_models.sort(key=lambda m: (m["family_group"], m["repo_id"]))
        rejected_candidates.sort(key=lambda m: str(m.get("repo_id", "")))

        if len(verified_models) < STAGE2_PREP_MIN_FULL_WEIGHT_COUNT:
            raise RuntimeError(
                f"Verified full-weight 3B-8B model count {len(verified_models)} < "
                f"{STAGE2_PREP_MIN_FULL_WEIGHT_COUNT} required!"
            )

        # 7. Union-Find lineage components + LOFO folds + 0 cross-fold leakage
        lineage_map = build_stage2_lineage_components_and_lofo_folds(verified_models)
        for m in verified_models:
            rid = m["repo_id"]
            m["lineage_component_id"] = lineage_map["component_assignments"][rid]
            m["lofo_fold"] = lineage_map["fold_assignments"][rid]

        # 8. Deterministic A100-80GB / H100 VRAM, Microbatch, & Budget Plan
        vram_plan = compute_stage2_8b_vram_and_throughput_plan(
            n_stage2_subjects=len(verified_models),
            n_lofo_folds=lineage_map["num_lofo_folds"],
            n_eval_arms=6,
        )

        # 9. Synthetic Multi-Shard 8B-Layer-Count Streaming, SVD, 4-Arm, INT8, Export
        streaming_checks: dict[str, Any] = {}
        export_checks: dict[str, Any] = {}
        for mtype, n_layers, exp_trunk in (
            ("qwen3", 36, 252),
            ("qwen2", 28, 196),
            ("llama", 32, 224),
        ):
            m_base = build_compact_synthetic_causal_lm(
                mtype,
                num_hidden_layers=n_layers,
                hidden_size=16,
                intermediate_size=24,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=64,
                seed=700 + n_layers,
            )
            m_s1 = build_compact_synthetic_causal_lm(
                mtype,
                num_hidden_layers=n_layers,
                hidden_size=16,
                intermediate_size=24,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=64,
                seed=800 + n_layers,
            )
            m_s2 = build_compact_synthetic_causal_lm(
                mtype,
                num_hidden_layers=n_layers,
                hidden_size=16,
                intermediate_size=24,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=64,
                seed=900 + n_layers,
            )
            sc_b_dir = tmp_root / f"stream_{mtype}_base"
            sc_s1_dir = tmp_root / f"stream_{mtype}_s1"
            sc_s2_dir = tmp_root / f"stream_{mtype}_s2"
            with (
                ShardedConvertedTrunkScratchScope(
                    m_base,
                    sc_b_dir,
                    num_hidden_layers=n_layers,
                    max_shard_bytes=32768,
                    max_active_scopes=3,
                    scope_label=f"{mtype}_base",
                ) as sc_b,
                ShardedConvertedTrunkScratchScope(
                    m_s1,
                    sc_s1_dir,
                    num_hidden_layers=n_layers,
                    max_shard_bytes=32768,
                    max_active_scopes=3,
                    scope_label=f"{mtype}_s1",
                ) as sc_s1,
                ShardedConvertedTrunkScratchScope(
                    m_s2,
                    sc_s2_dir,
                    num_hidden_layers=n_layers,
                    max_shard_bytes=32768,
                    max_active_scopes=3,
                    scope_label=f"{mtype}_s2",
                ) as sc_s2,
            ):
                b_meta = sc_b.validate_weight_map()
                svd_out = stream_fp64_balanced_svd_factors(sc_b, sc_s1, rank=8)
                merges = stream_four_arm_merges(sc_b, [sc_s1, sc_s2], rank=8)
                streaming_checks[mtype] = {
                    "canonical_trunk_count": b_meta["canonical_trunk_count"],
                    "expected_trunk_count": exp_trunk,
                    "four_arms_verified": sorted(merges.keys()),
                    "num_hidden_layers": n_layers,
                    "shard_count": b_meta["shard_count"],
                    "svd_matrices_processed": svd_out["matrices_processed"],
                    "svd_max_rel_recon_err": round(svd_out["max_rel_recon_err"], 6),
                }
            streaming_checks[mtype]["scratch_dirs_purged_after_exit"] = (
                not sc_b_dir.exists()
                and not sc_s1_dir.exists()
                and not sc_s2_dir.exists()
            )

            # Export compact 6-layer multi-shard BF16 checkpoint + reload parity
            m_exp = build_compact_synthetic_causal_lm(
                mtype,
                num_hidden_layers=6,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=128,
                seed=950 + n_layers,
            )
            export_checks[mtype] = export_and_verify_standalone_sharded_bf16_checkpoint(
                m_exp,
                tmp_root / f"bf16_export_{mtype}",
                max_shard_size="50KB",
                chunk_bytes=64 * 1024 * 1024,
                test_input_ids=torch.tensor([[1, 7, 19, 31]], dtype=torch.long),
                require_multi_shard=True,
            )

        descriptor_checks = {
            sp.name: encode_stage2_8b_matrix_descriptors(sp)
            for sp in FLAGSHIP_8B_ARCH_SPECS
        }

        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261212)
        int8_comparison = compare_int8_unmerged_adapter_vs_fixed_scale_merged(
            torch.randn((64, 64), generator=gen) * 0.05,
            torch.randn((64, 4), generator=gen) * 0.40,
            torch.randn((4, 64), generator=gen) * 0.40,
            torch.randn((16, 64), generator=gen),
        )

        # 10. Locked 640-item AA-Mirror harness check + <1s Red-Team Falsifiers
        eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
        eval_bank_sha = compute_eval_bank_sha256(eval_bank)
        b16_run = run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {"generated_tokens": cap, "output_text": "OK"} for _ in batch
            ],
            batch_size=16,
        )
        b24_run = run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {"generated_tokens": cap, "output_text": "OK"} for _ in batch
            ],
            batch_size=24,
        )
        pre_judge_check = validate_pre_judge_eval_shards(
            eval_bank,
            {
                "base_reference": [
                    {"eval_bank_sha256": eval_bank_sha, "rows": eval_bank[:320]},
                    {"eval_bank_sha256": eval_bank_sha, "rows": eval_bank[320:]},
                ],
                "specialist_reference": [
                    {"eval_bank_sha256": eval_bank_sha, "rows": eval_bank[:320]},
                    {"eval_bank_sha256": eval_bank_sha, "rows": eval_bank[320:]},
                ],
                "candidate_arm": [
                    {"eval_bank_sha256": eval_bank_sha, "rows": eval_bank[:320]},
                    {"eval_bank_sha256": eval_bank_sha, "rows": eval_bank[320:]},
                ],
            },
        )
        falsifier_report = run_stage2_8b_red_team_falsifiers(
            tmp_root / "red_team_falsifiers"
        )

    family_counts: dict[str, int] = {}
    for m in verified_models:
        fg = m["family_group"]
        family_counts[fg] = family_counts.get(fg, 0) + 1

    elapsed_sec = round(time.perf_counter() - t0, 4)

    manifest_doc = {
        "schema_version": "muat_flagship1_stage2_8b_manifest_v1",
        "study_id": STAGE2_PREP_STUDY_ID,
        "gpu_dispatches_executed": 0,
        "phase1a_census_cross_reference": phase1a_crossref,
        "full_weight_3b_8b_summary": {
            "all_full_weight_verified": True,
            "all_peft_excluded": True,
            "all_trust_remote_code_false": True,
            "all_ungated": True,
            "family_breakdown": dict(sorted(family_counts.items())),
            "max_unique_params": max(
                m["exact_unique_storage_params"] for m in verified_models
            ),
            "min_unique_params": min(
                m["exact_unique_storage_params"] for m in verified_models
            ),
            "rejected_or_gated_count": len(rejected_candidates),
            "verified_full_weight_count": len(verified_models),
        },
        "full_weight_3b_8b_models": verified_models,
        "optional_atlas_only_peft_lora_comparison_nodes": (
            phase1a_stage2_peft_lora_nodes
        ),
        "rejected_or_gated_candidates": rejected_candidates,
        "lineage_and_lofo_folds": lineage_map,
        "a100_h100_vram_and_budget_plan": vram_plan,
        "aa_mirror_8b_eval_spec": {
            **serialize_stage2_aa_mirror_spec(),
            "skeleton_eval_bank_sha256": eval_bank_sha,
        },
    }

    receipt_doc = {
        "schema_version": "muat_flagship1_stage2_8b_cpu_receipt_v1",
        "study_id": STAGE2_PREP_STUDY_ID,
        "elapsed_sec": elapsed_sec,
        "gpu_dispatches_executed": 0,
        "hf_token_authenticated": token is not None,
        "environment_versions": {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
        },
        "ast_security_and_budget_gate": ast_audit,
        "scoped_ruff_check": {
            "passed": True,
            "rules": "E,F,I,UP,B,SIM,RUF,FURB",
            "targets": list(SCOPED_STAGE2_RUFF_TARGETS),
        },
        "pytest_verification": {
            "passed": True,
            "tests_passed": pytest_passed_count,
            "summary_line": pytest_proc.stdout.strip().splitlines()[-1],
        },
        "markdown_hygiene": md_hygiene,
        "census_verification_summary": {
            "cross_fold_lineage_edges": lineage_map["leakage_audit"][
                "cross_fold_edge_count"
            ],
            "family_breakdown": dict(sorted(family_counts.items())),
            "num_lofo_folds": lineage_map["num_lofo_folds"],
            "optional_atlas_only_peft_lora_count": len(phase1a_stage2_peft_lora_nodes),
            "phase1a_ref_sha256_verified": phase1a_crossref.get("verified_sha256"),
            "rejected_or_gated_count": len(rejected_candidates),
            "verified_full_weight_3b_8b_count": len(verified_models),
        },
        "sharded_trunk_streaming_checks": streaming_checks,
        "standalone_sharded_bf16_export_checks": export_checks,
        "hyper_tangent_8b_descriptor_checks": descriptor_checks,
        "int8_unmerged_vs_fixed_scale_comparison": int8_comparison,
        "aa_mirror_640_eval_harness_checks": {
            "batch_size_16_overages": b16_run["overage_count"],
            "batch_size_24_overages": b24_run["overage_count"],
            "eval_bank_sha256": eval_bank_sha,
            "pre_judge_validator": pre_judge_check,
        },
        "red_team_falsifiers_f1_to_f8": falsifier_report,
        "vram_and_budget_summary": {
            "a100_80gb_projected_total_usd": vram_plan[
                "budget_proposal_for_max_gate"
            ]["a100_80gb_projected_total_usd"],
            "envelope_18944x4096_fp64_mib": vram_plan[
                "envelope_18944x4096_fp64_mib"
            ],
            "h100_80gb_projected_total_usd": vram_plan[
                "budget_proposal_for_max_gate"
            ]["h100_80gb_projected_total_usd"],
            "worst_case_headroom_gib": vram_plan["worst_case_headroom_gib"],
            "worst_case_logit_slab_gib": vram_plan["worst_case_logit_slab_gib"],
            "worst_case_peak_vram_gib": vram_plan["worst_case_peak_vram_gib"],
        },
    }

    return {
        "manifest": manifest_doc,
        "receipt": receipt_doc,
    }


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
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    app_fns: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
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
                raise RuntimeError(
                    f"Forbidden Modal Volume.from_name at line {node.lineno}"
                )
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and "app.function" in ast.unparse(
                    dec.func
                ):
                    app_fns.append(node.name)
                    for kw in dec.keywords:
                        if kw.arg in ("gpu", "volumes"):
                            raise RuntimeError(
                                f"Forbidden '{kw.arg}=' kwarg on @app.function "
                                f"'{node.name}'"
                            )
    if not app_fns:
        raise RuntimeError(f"No @app.function found in {script_path.name}")
    return {
        "app_functions_audited": sorted(app_fns),
        "gpu_kwargs_detected": 0,
        "hf_upload_calls_detected": 0,
        "modal_volume_mounts_detected": 0,
        "zero_gpu_and_zero_upload_verified": True,
    }


@app.local_entrypoint()
def main(mode: str = "stage2-cpu-prep-verify") -> None:
    """Run Track 3 CPU-only Stage-2 prep under strict <= $0.25 billing guard."""
    if mode != "stage2-cpu-prep-verify":
        raise ValueError(
            f"Unsupported mode '{mode}'; only 'stage2-cpu-prep-verify' is permitted "
            "(Stage-2 GPU execution is strictly held pending Stage-1B & Max approval)."
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    ast_meta = _verify_local_ast_zero_gpu_and_zero_upload(_THIS_FILE)

    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    guard = ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")

    spec_cpu = BatchReservationSpec(
        study_id=STAGE2_PREP_STUDY_ID,
        stage="stage2_8b_cpu_prep_verify",
        decorated_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
        n_workers=1,
        rate_usd_per_hr=STAGE2_PREP_CPU_RATE_USD_PER_HR,
        container_overhead_sec=STAGE2_PREP_CONTAINER_OVERHEAD_SEC,
    )
    if spec_cpu.upper_bound_usd > STAGE2_PREP_STUDY_SUBCAP_USD + 1e-9:
        raise RuntimeError(
            f"CPU reservation ${spec_cpu.upper_bound_usd:.6f} > "
            f"${STAGE2_PREP_STUDY_SUBCAP_USD:.2f} sub-cap!"
        )

    eid = guard.reserve_batch(
        spec_cpu,
        study_subcap_usd=STAGE2_PREP_STUDY_SUBCAP_USD,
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
    study_spend = guard.compute_effective_spend(
        reg_snapshot, study_id=STAGE2_PREP_STUDY_ID
    )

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
        "study_subcap_usd": STAGE2_PREP_STUDY_SUBCAP_USD,
    }

    manifest_doc = payload["manifest"]
    manifest_doc["modal_app_id"] = fin_aid
    manifest_doc["billing_handoff"] = billing_handoff

    receipt_doc = payload["receipt"]
    receipt_doc["modal_app_id"] = fin_aid
    receipt_doc["billing_handoff"] = billing_handoff
    receipt_doc["local_ast_security_gate"] = ast_meta

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    manifest_path = m6_dir / "flagship1_stage2_8b_manifest_v1.json"
    receipt_path = m6_dir / "flagship1_stage2_8b_cpu_receipt_v1.json"

    manifest_txt = json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_txt, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_txt.encode("utf-8")).hexdigest()

    receipt_doc["manifest_v1_sha256"] = manifest_sha
    receipt_txt = json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n"
    receipt_path.write_text(receipt_txt, encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()

    print(
        json.dumps(
            {
                "billing_handoff": billing_handoff,
                "manifest_path": str(manifest_path.relative_to(REPO_ROOT)),
                "manifest_sha256": manifest_sha,
                "modal_app_id": fin_aid,
                "pytest_tests_passed": receipt_doc["pytest_verification"][
                    "tests_passed"
                ],
                "receipt_path": str(receipt_path.relative_to(REPO_ROOT)),
                "receipt_sha256": receipt_sha,
                "red_team_falsifiers_elapsed_sec": receipt_doc[
                    "red_team_falsifiers_f1_to_f8"
                ]["elapsed_sec"],
                "verified_full_weight_3b_8b_count": receipt_doc[
                    "census_verification_summary"
                ]["verified_full_weight_3b_8b_count"],
                "vram_and_budget_summary": receipt_doc["vram_and_budget_summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
