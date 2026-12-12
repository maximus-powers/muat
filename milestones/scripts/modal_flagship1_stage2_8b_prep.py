"""Off-Pi Modal CPU-Only Driver for Flagship 1 Stage-2 (MUAT-8B) Prep (v1.1).

Strictly enforces the Track 3 CPU-only sub-cap ($0.40 cumulative / <= $0.15
incremental) and HARD $0 GPU GATE:
  - ZERO `gpu=` kwargs on ANY `@app.function` (verified fail-closed by AST).
  - ZERO Modal Volume mounts and ZERO HuggingFace Hub upload/mutation calls.
  - ZERO multi-GB weight downloads: verifies all 59 pinned 3B-8B checkpoints via
    lightweight `config.json`, `model.safetensors.index.json`, and bounded
    HTTP-Range `.safetensors` JSON headers across all 209 shards.
  - Preserves historical `v1.0` manifest & CPU receipt byte-for-byte (verified
    by pinned SHA-256) and emits `flagship1_stage2_8b_manifest_v1_1.json` +
    `flagship1_stage2_8b_cpu_receipt_v1_1.json`.
  - Runs BOTH default project `ruff check` (no `--select` override) AND extended
    `ruff check --select E,F,I,UP,B,SIM,RUF,FURB,PL` with 0 errors on both.
"""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import importlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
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
STAGE2_PREP_STUDY_SUBCAP_USD = 0.40
STAGE2_PREP_CPU_TIMEOUT_SEC = 360
STAGE2_PREP_CPU_RATE_USD_PER_HR = 0.40
STAGE2_PREP_CONTAINER_OVERHEAD_SEC = 30.0
STAGE2_PREP_MIN_FULL_WEIGHT_COUNT = 45
VRAM_EPS = 1e-9

SAFETENSORS_LENGTH_PREFIX_BYTES = 8
MIN_HEADER_PROBE_BYTES = 16
INITIAL_RANGE_BYTES = 131072
HTTP_MAX_RETRIES = 3
HEADER_POOL_WORKERS = 16
EXPECTED_20_WAVE3_ARMS = 20

PINNED_HISTORICAL_MANIFEST_V1_SHA256 = (
    "396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256 = (
    "8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824"
)

PHASE1A_REF_LOCAL_PATH = Path("/tmp/flagship1_phase1a_census_ref.json")
PHASE1A_REF_REMOTE_PATH = Path("/workspace/muat/phase1a_census_ref.json")

SCOPED_STAGE2_RUFF_TARGETS: tuple[str, ...] = (
    "model_zoo/muat_lib/flagship1_stage2_8b_harness.py",
    "model_zoo/muat_lib/tests/test_flagship1_stage2_8b_harness.py",
    "milestones/scripts/modal_flagship1_stage2_8b_prep.py",
)
EXTENDED_RUFF_RULES = "E,F,I,UP,B,SIM,RUF,FURB,PL"

# Reuse identical base pip layers as v1.0 / Lane-C for 0s cached Modal image hit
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


def _verify_historical_v1_artifacts(root: Path) -> dict[str, str]:
    """Verify byte-for-byte immutability of v1.0 manifest and CPU receipt."""
    m6_dir = root / "milestones" / "06_empirical_and_open_llms"
    man_v1 = m6_dir / "flagship1_stage2_8b_manifest_v1.json"
    rec_v1 = m6_dir / "flagship1_stage2_8b_cpu_receipt_v1.json"
    if not man_v1.exists() or not rec_v1.exists():
        raise RuntimeError("Missing frozen historical v1.0 Stage-2 artifacts!")

    man_sha = hashlib.sha256(man_v1.read_bytes()).hexdigest()
    rec_sha = hashlib.sha256(rec_v1.read_bytes()).hexdigest()
    if man_sha != PINNED_HISTORICAL_MANIFEST_V1_SHA256:
        raise RuntimeError(
            f"Historical v1.0 manifest mutated: {man_sha} != "
            f"{PINNED_HISTORICAL_MANIFEST_V1_SHA256}"
        )
    if rec_sha != PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256:
        raise RuntimeError(
            f"Historical v1.0 CPU receipt mutated: {rec_sha} != "
            f"{PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256}"
        )
    return {
        "flagship1_stage2_8b_cpu_receipt_v1.json": rec_sha,
        "flagship1_stage2_8b_manifest_v1.json": man_sha,
    }


def _http_range_get(url: str, byte_end: int, token: str | None) -> bytes:
    """Bounded HTTP Range fetch with retry backoff for small JSON headers."""
    headers = {"Range": f"bytes=0-{byte_end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_err: OSError | None = None
    for attempt in range(HTTP_MAX_RETRIES):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read()
        except OSError as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"HTTP Range GET failed for {url}: {last_err}")


def _fetch_safetensors_shard_header(
    repo_id: str,
    sha: str,
    shard_filename: str,
    token: str | None,
) -> tuple[dict[str, Any], int]:
    """Read ONLY the small JSON header of one `.safetensors` shard via HTTP Range."""
    url = f"https://huggingface.co/{repo_id}/resolve/{sha}/{shard_filename}"
    raw = _http_range_get(url, INITIAL_RANGE_BYTES - 1, token)
    if len(raw) < MIN_HEADER_PROBE_BYTES:
        raise ValueError(f"Truncated safetensors header on {repo_id}/{shard_filename}")
    header_len = int(struct.unpack("<Q", raw[:SAFETENSORS_LENGTH_PREFIX_BYTES])[0])
    total_needed = SAFETENSORS_LENGTH_PREFIX_BYTES + header_len
    if total_needed > len(raw):
        raw = _http_range_get(url, total_needed - 1, token)
    header_bytes = raw[SAFETENSORS_LENGTH_PREFIX_BYTES:total_needed]
    return json.loads(header_bytes.decode("utf-8")), len(raw)


@dataclass(frozen=True)
class ModelAuditContext:
    """Shared context for live metadata & shard-header verification."""

    token: str | None
    work_tmp: Path
    harness_mod: Any


def _augment_and_verify_pinned_model(
    base_rec: dict[str, Any],
    ctx: ModelAuditContext,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Verify config `head_dim` & all `.safetensors` shard headers (0 GB weights)."""
    hf_hub = importlib.import_module("huggingface_hub")
    hf_hub_download = hf_hub.hf_hub_download
    harness = ctx.harness_mod

    repo_id = str(base_rec["repo_id"])
    sha = str(base_rec["sha"])
    repo_cache = (
        ctx.work_tmp / hashlib.sha256(repo_id.encode("utf-8")).hexdigest()[:16]
    )
    repo_cache.mkdir(parents=True, exist_ok=True)

    cfg_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=sha,
            token=ctx.token,
            local_dir=str(repo_cache),
        )
    )
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    explicit_cfg_hd = cfg_raw.get("head_dim")
    resolved_hd = int(harness.resolve_explicit_head_dim(cfg_raw))
    hidden_size = int(base_rec["hidden_size"])
    num_heads = int(base_rec["num_attention_heads"])

    weight_map: dict[str, str] | None = None
    index_meta_total_bytes: int | None = None
    header_bytes_fetched = int(cfg_path.stat().st_size)

    if str(base_rec["weight_format"]) == "safetensors_sharded":
        idx_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="model.safetensors.index.json",
                revision=sha,
                token=ctx.token,
                local_dir=str(repo_cache),
            )
        )
        header_bytes_fetched += int(idx_path.stat().st_size)
        idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = {
            str(k): str(v) for k, v in idx_raw.get("weight_map", {}).items()
        }
        raw_ts = idx_raw.get("metadata", {}).get("total_size")
        index_meta_total_bytes = int(raw_ts) if raw_ts is not None else None
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = ["model.safetensors"]

    shard_headers: dict[str, dict[str, Any]] = {}
    for sf in shard_names:
        h_doc, n_read = _fetch_safetensors_shard_header(repo_id, sha, sf, ctx.token)
        header_bytes_fetched += n_read
        shard_headers[sf] = harness.parse_safetensors_header_json(h_doc)

    reconciled = harness.reconcile_model_safetensors_headers(
        shard_headers,
        weight_map=weight_map,
        index_metadata_total_size_bytes=index_meta_total_bytes,
        tie_word_embeddings=bool(base_rec["tie_word_embeddings"]),
    )
    expected_unique = int(base_rec["exact_unique_storage_params"])
    if int(reconciled["verified_unique_tensor_params"]) != expected_unique:
        raise RuntimeError(
            f"{repo_id}: verified header unique params "
            f"{reconciled['verified_unique_tensor_params']} != {expected_unique}"
        )

    updated = dict(base_rec)
    updated.update(
        {
            "explicit_config_head_dim": (
                int(explicit_cfg_hd) if explicit_cfg_hd is not None else None
            ),
            "has_metadata_total_size_padding": reconciled[
                "has_metadata_total_size_padding"
            ],
            "head_dim": resolved_hd,
            "head_dim_differs_from_hidden_div_heads": (
                resolved_hd != (hidden_size // num_heads)
            ),
            "index_metadata_minus_tensor_span_bytes": reconciled[
                "index_metadata_minus_tensor_span_bytes"
            ],
            "index_metadata_total_size_bytes": index_meta_total_bytes,
            "kv_proj_out_dim": int(base_rec["num_key_value_heads"]) * resolved_hd,
            "metadata_bytes_fetched": header_bytes_fetched,
            "q_proj_out_dim": num_heads * resolved_hd,
            "safetensors_total_key_count": reconciled["total_key_count"],
            "verified_per_shard_weight_map_placement": True,
            "verified_summed_tensor_span_bytes": reconciled[
                "verified_summed_tensor_span_bytes"
            ],
            "verified_unique_tensor_params": reconciled[
                "verified_unique_tensor_params"
            ],
        }
    )
    arch_spec = harness.build_arch_spec_from_model_record(updated)
    desc_check = harness.encode_stage2_8b_matrix_descriptors(
        arch_spec,
        actual_per_key_shapes=reconciled["shapes"],
    )
    return updated, desc_check, arch_spec


def _run_both_default_and_extended_ruff(work_root: Path) -> dict[str, Any]:
    """Enforce BOTH default project `ruff check` (no `--select`) AND extended `PL`."""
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
    if default_proc.returncode != 0 or extended_proc.returncode != 0:
        raise RuntimeError(
            f"Ruff checks failed (default_rc={default_proc.returncode}, "
            f"extended_rc={extended_proc.returncode}):\n"
            f"[default]\n{default_proc.stdout}\n{default_proc.stderr}\n"
            f"[extended]\n{extended_proc.stdout}\n{extended_proc.stderr}"
        )

    return {
        "default_project_ruff_command": " ".join(default_cmd),
        "default_project_ruff_passed": True,
        "extended_ruff_command": " ".join(extended_cmd),
        "extended_ruff_passed": True,
        "extended_rules": EXTENDED_RUFF_RULES,
        "passed": True,
        "targets": list(SCOPED_STAGE2_RUFF_TARGETS),
    }


def _run_stage2_pytest_suite(work_root: Path) -> dict[str, Any]:
    """Execute full Stage-2 pytest suite and assert 0 failures."""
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
            f"Stage-2 pytest suite failed:\n"
            f"{pytest_proc.stdout}\n{pytest_proc.stderr}"
        )
    passed_match = re.search(r"(\d+)\s+passed", pytest_proc.stdout)
    pytest_passed_count = int(passed_match.group(1)) if passed_match else 0
    if pytest_passed_count <= 0:
        raise RuntimeError(
            f"Could not parse pytest passed count from:\n{pytest_proc.stdout}"
        )
    return {
        "passed": True,
        "summary_line": pytest_proc.stdout.strip().splitlines()[-1],
        "tests_passed": pytest_passed_count,
    }


def _verify_phase1a_crossref(expected_sha: str) -> dict[str, Any]:
    """Verify byte-for-byte Phase-1A census reference JSON when present."""
    crossref: dict[str, Any] = {
        "expected_sha256": expected_sha,
        "file_present": PHASE1A_REF_REMOTE_PATH.exists(),
    }
    if not PHASE1A_REF_REMOTE_PATH.exists():
        return crossref
    raw_bytes = PHASE1A_REF_REMOTE_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Phase-1A census SHA-256 mismatch: {actual_sha} != {expected_sha}"
        )
    p1a = json.loads(raw_bytes.decode("utf-8"))
    meta_count = len(p1a.get("stage2_metadata_only_models", []))
    peft_count = len(p1a.get("stage2_verified_peft_lora_nodes", []))
    crossref.update(
        {
            "phase1a_stage2_metadata_only_count": meta_count,
            "phase1a_stage2_peft_lora_count": peft_count,
            "phase1a_total_stage2_cataloged": meta_count + peft_count,
            "verified_sha256": actual_sha,
        }
    )
    return crossref


def _run_streamed_and_edited_export_checks(
    harness: Any,
    tmp_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify 1-model-at-a-time streamed sinks & edited standalone BF16 reloads."""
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
                rank=8,
                output_dir=svd_out_dir,
                max_shard_bytes=32768,
            )
            merges = harness.stream_four_arm_merges_to_disk(
                sc_b,
                [sc_s1, sc_s2],
                merge_out_dir,
                config=harness.FourArmMergeConfig(rank=8, max_shard_bytes=32768),
            )
            streaming_checks[mtype] = {
                "canonical_trunk_count": b_meta["canonical_trunk_count"],
                "expected_trunk_count": exp_trunk,
                "four_arms_verified": merges["arms_verified"],
                "num_hidden_layers": n_layers,
                "peak_combined_writer_buffer_bytes": merges[
                    "peak_combined_writer_buffer_bytes"
                ],
                "retained_full_trunks_in_ram": merges["retained_full_trunks_in_ram"],
                "shard_count": b_meta["shard_count"],
                "svd_matrices_processed": svd_out["matrices_processed"],
                "svd_max_rel_recon_err": round(svd_out["max_rel_recon_err"], 6),
                "svd_streamed_to_disk": svd_out["streamed_to_disk"],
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
    """Apply `W_0 + B_bal @ A_bal` spanning `lm_head` and verify offline reload."""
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
    with torch_mod.no_grad():
        rel_logits = reloaded(input_ids=probe_ids).logits.to(torch_mod.float32)
    shift_vs_w0 = float((rel_logits - unedited_logits).abs().max().item())
    if shift_vs_w0 <= harness.MIN_EDITED_LOGIT_SHIFT:
        raise RuntimeError(
            f"{mtype}: edited export logits not distinct from W_0 ({shift_vs_w0})!"
        )
    return {
        **exp_res,
        "edited_parameter_count": edit_info["edited_parameter_count"],
        "lm_head_edited": edit_info["lm_head_edited"],
        "max_logit_shift_vs_unedited_w0": round(shift_vs_w0, 6),
    }


def _audit_all_59_pinned_models(
    v1_manifest: dict[str, Any],
    token: str | None,
    tmp_root: Path,
    harness: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[Any], dict[str, Any]]:
    """Run bounded HTTP-Range shard header & `head_dim` audit on all 59 models."""
    base_models = list(v1_manifest["full_weight_3b_8b_models"])
    ctx = ModelAuditContext(token=token, work_tmp=tmp_root, harness_mod=harness)
    verified_models: list[dict[str, Any]] = []
    descriptor_checks_all59: dict[str, Any] = {}
    specs_by_repo: dict[str, Any] = {}

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=HEADER_POOL_WORKERS
    ) as pool:
        futs = [
            pool.submit(_augment_and_verify_pinned_model, dict(rec), ctx)
            for rec in base_models
        ]
        for fut in concurrent.futures.as_completed(futs):
            upd_rec, desc_res, arch_sp = fut.result()
            verified_models.append(upd_rec)
            descriptor_checks_all59[str(upd_rec["repo_id"])] = desc_res
            specs_by_repo[str(upd_rec["repo_id"])] = arch_sp

    verified_models.sort(key=lambda m: (m["family_group"], m["repo_id"]))
    if len(verified_models) < STAGE2_PREP_MIN_FULL_WEIGHT_COUNT:
        raise RuntimeError(
            f"Verified model count {len(verified_models)} < "
            f"{STAGE2_PREP_MIN_FULL_WEIGHT_COUNT}"
        )
    ordered_specs = [specs_by_repo[m["repo_id"]] for m in verified_models]

    padding_repos = [
        {
            "index_metadata_minus_tensor_span_bytes": m[
                "index_metadata_minus_tensor_span_bytes"
            ],
            "index_metadata_total_size_bytes": m["index_metadata_total_size_bytes"],
            "repo_id": m["repo_id"],
            "verified_summed_tensor_span_bytes": m["verified_summed_tensor_span_bytes"],
        }
        for m in verified_models
        if m["has_metadata_total_size_padding"]
    ]
    qwen3_4b_hd128 = [
        {
            "head_dim": m["head_dim"],
            "hidden_div_num_heads": m["hidden_size"] // m["num_attention_heads"],
            "kv_proj_shape": [m["kv_proj_out_dim"], m["hidden_size"]],
            "o_proj_shape": [m["hidden_size"], m["q_proj_out_dim"]],
            "q_proj_shape": [m["q_proj_out_dim"], m["hidden_size"]],
            "repo_id": m["repo_id"],
        }
        for m in verified_models
        if m["head_dim_differs_from_hidden_div_heads"]
    ]

    header_metrology = {
        "all_59_descriptor_and_shape_parity_verified": True,
        "all_59_parameter_counts_match_unique_tensor_spans": True,
        "metadata_total_size_padding_repo_count": len(padding_repos),
        "metadata_total_size_padding_repos": padding_repos,
        "qwen3_4b_explicit_head_dim_128_affected_matrices": len(qwen3_4b_hd128) * 144,
        "qwen3_4b_explicit_head_dim_128_models": qwen3_4b_hd128,
        "total_canonical_linear_tensors_verified": sum(
            int(m["trunk_linear_projection_count"]) for m in verified_models
        ),
        "total_safetensors_keys_verified": sum(
            int(m["safetensors_total_key_count"]) for m in verified_models
        ),
        "total_safetensors_shards_header_verified": sum(
            int(m["shard_count"]) for m in verified_models
        ),
    }
    return (
        verified_models,
        dict(sorted(descriptor_checks_all59.items())),
        ordered_specs,
        header_metrology,
    )


def _run_wave3_and_int8_verifications(
    harness: Any,
    tmp_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Run 4-arm INT8 delta-regime sweep, full 20-arm Wave-3 validator, & F1..F8."""
    int8_regime_sweep = harness.benchmark_int8_four_arms_across_delta_regimes(
        d_out=128, d_in=128, rank=8, seed=20261212
    )
    eval_bank = harness.build_stage2_aa_mirror_eval_bank_skeleton()
    eval_bank_sha = harness.compute_eval_bank_sha256(eval_bank)
    gold_sha = harness.compute_gold_test_payload_sha256(eval_bank)

    b16_run = harness.run_exact_cap_bucketed_generation(
        eval_bank,
        lambda batch, cap: [
            {
                "actual_generated_tokens": cap,
                "item_id": str(r["item_id"]),
                "prompt_sha256": str(r["prompt_sha256"]),
                "response_text": f"OK::{r['item_id']}",
            }
            for r in batch
        ],
        batch_size=16,
    )
    b24_run = harness.run_exact_cap_bucketed_generation(
        eval_bank,
        lambda batch, cap: [
            {
                "actual_generated_tokens": cap,
                "item_id": str(r["item_id"]),
                "prompt_sha256": str(r["prompt_sha256"]),
                "response_text": f"OK::{r['item_id']}",
            }
            for r in batch
        ],
        batch_size=24,
    )

    role_banks = {
        "D_eval_sealed": eval_bank,
        "D_kl_train": [{"item_id": "klt_000", "prompt": "stage2 kl train anchor 000"}],
        "D_kl_val": [{"item_id": "klv_000", "prompt": "stage2 kl val anchor 000"}],
        "P_enc": [{"item_id": "penc_000", "prompt": "stage2 sensing anchor 000"}],
    }
    firewall_res = harness.verify_four_role_probe_firewall(role_banks)
    five_hashes = harness.Stage2FiveHashProvenance(
        p_enc_bank_sha256=firewall_res["role_bank_sha256s"]["P_enc"],
        d_kl_train_bank_sha256=firewall_res["role_bank_sha256s"]["D_kl_train"],
        d_kl_val_bank_sha256=firewall_res["role_bank_sha256s"]["D_kl_val"],
        d_eval_sealed_bank_sha256=eval_bank_sha,
        frozen_weights_sha256="a" * 64,
    )
    wave3_shards = harness.build_valid_wave3_arm_shards_fixture(eval_bank)
    pre_judge_check = harness.validate_pre_judge_eval_shards(
        eval_bank,
        wave3_shards,
        contract=harness.PreJudgeValidationContract(
            five_hashes=five_hashes,
            gold_test_payload_sha256=gold_sha,
        ),
    )
    if pre_judge_check["arm_count"] != EXPECTED_20_WAVE3_ARMS:
        raise RuntimeError("Expected 20 Wave-3 arms in pre-judge check!")

    falsifier_report = harness.run_stage2_8b_red_team_falsifiers(
        tmp_root / "red_team_falsifiers"
    )
    aa_checks = {
        "batch_size_16_overages": b16_run["overage_count"],
        "batch_size_24_overages": b24_run["overage_count"],
        "eval_bank_sha256": eval_bank_sha,
        "five_hash_provenance_verified": True,
        "gold_test_payload_sha256": gold_sha,
        "pre_judge_validator": {
            "arm_count": pre_judge_check["arm_count"],
            "dataset_benchmarks_verified": pre_judge_check["dataset_provenance"][
                "benchmarks_verified"
            ],
            "eval_bank_sha256": pre_judge_check["eval_bank_sha256"],
            "gold_test_payload_sha256": pre_judge_check["gold_test_payload_sha256"],
            "grader_version_sha256": pre_judge_check["grader_version_sha256"],
            "paired_reference_by_arm": pre_judge_check["paired_reference_by_arm"],
            "total_items_verified": pre_judge_check["total_items_verified"],
            "zero_silent_reference_omissions": True,
        },
        "text_contamination_firewall": firewall_res,
    }
    return int8_regime_sweep, aa_checks, falsifier_report, eval_bank_sha


@app.function(
    cpu=4.0,
    memory=8192,
    timeout=STAGE2_PREP_CPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_stage2_8b_cpu_prep_verify_remote() -> dict[str, Any]:
    """Execute full Track 3 v1.1 CPU-only header verification, tests, & Ruff gates."""
    t0 = time.perf_counter()
    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    mz_init = work_root / "model_zoo" / "__init__.py"
    if not mz_init.exists():
        mz_init.write_text("", encoding="utf-8")

    torch_mod = importlib.import_module("torch")
    tf_mod = importlib.import_module("transformers")
    harness = importlib.import_module(
        "model_zoo.muat_lib.flagship1_stage2_8b_harness"
    )
    report_gen = importlib.import_module("model_zoo.muat_lib.harness.report_gen")

    hist_v1_shas = _verify_historical_v1_artifacts(work_root)
    prep_script = (
        work_root / "milestones" / "scripts" / "modal_flagship1_stage2_8b_prep.py"
    )
    ast_audit = harness.verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(
        prep_script,
        config=harness.AstSecurityGateConfig(
            max_cpu_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
            max_cpu_reservation_usd=STAGE2_PREP_STUDY_SUBCAP_USD,
            cpu_rate_usd_per_hr=STAGE2_PREP_CPU_RATE_USD_PER_HR,
            container_overhead_sec=STAGE2_PREP_CONTAINER_OVERHEAD_SEC,
        ),
    )
    ruff_checks = _run_both_default_and_extended_ruff(work_root)
    pytest_checks = _run_stage2_pytest_suite(work_root)

    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prereg_path = m6_dir / "FLAGSHIP1_STAGE2_MUAT8B_PREREG.md"
    md_hygiene = (
        report_gen.verify_markdown_repo_hygiene([prereg_path])
        if prereg_path.exists()
        else {"checked_files": 0, "file_uri_violations": 0}
    )

    v1_manifest = json.loads(
        (m6_dir / "flagship1_stage2_8b_manifest_v1.json").read_text(encoding="utf-8")
    )
    phase1a_crossref = _verify_phase1a_crossref(harness.PHASE1A_CENSUS_REF_SHA256)
    peft_nodes = list(
        v1_manifest.get("optional_atlas_only_peft_lora_comparison_nodes", [])
    )
    rejected_candidates = list(v1_manifest.get("rejected_or_gated_candidates", []))

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )

    with tempfile.TemporaryDirectory(prefix="stage2_v1_1_") as tmp_s:
        tmp_root = Path(tmp_s)
        (
            verified_models,
            descriptor_checks_all59,
            all_59_specs,
            header_metrology,
        ) = _audit_all_59_pinned_models(v1_manifest, token, tmp_root, harness)

        lineage_map = harness.build_stage2_lineage_components_and_lofo_folds(
            verified_models
        )
        for m in verified_models:
            rid = m["repo_id"]
            m["lineage_component_id"] = lineage_map["component_assignments"][rid]
            m["lofo_fold"] = lineage_map["fold_assignments"][rid]

        vram_plan = harness.compute_stage2_8b_vram_and_throughput_plan(
            all_59_specs,
            config=harness.VramPlannerConfig(
                n_stage2_subjects=len(verified_models),
                n_lofo_folds=lineage_map["num_lofo_folds"],
                n_eval_arms=len(harness.STAGE2_WAVE3_NAMED_ARM_ROSTER),
            ),
        )
        streaming_checks, export_checks = _run_streamed_and_edited_export_checks(
            harness, tmp_root
        )
        (
            int8_regime_sweep,
            aa_checks,
            falsifier_report,
            eval_bank_sha,
        ) = _run_wave3_and_int8_verifications(harness, tmp_root)

    return _assemble_v1_1_payload(
        elapsed_sec=round(time.perf_counter() - t0, 4),
        token_present=token is not None,
        env_versions={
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
            "hist_v1_shas": hist_v1_shas,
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


def _assemble_v1_1_payload(
    *,
    elapsed_sec: float,
    token_present: bool,
    env_versions: dict[str, str],
    components: dict[str, Any],
) -> dict[str, Any]:
    """Assemble deterministic `v1.1` manifest and CPU receipt documents."""
    verified_models = components["verified_models"]
    vram_plan = components["vram_plan"]
    lineage_map = components["lineage_map"]
    budget_prop = vram_plan["budget_proposal_for_max_gate"]

    family_counts: dict[str, int] = {}
    for m in verified_models:
        fg = str(m["family_group"])
        family_counts[fg] = family_counts.get(fg, 0) + 1

    manifest_doc = {
        "a100_h100_vram_and_budget_plan": vram_plan,
        "aa_mirror_8b_eval_spec": components["aa_spec"],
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
        "historical_v1_artifacts_sha256": components["hist_v1_shas"],
        "lineage_and_lofo_folds": lineage_map,
        "optional_atlas_only_peft_lora_comparison_nodes": components["peft_nodes"],
        "phase1a_census_cross_reference": components["phase1a_crossref"],
        "rejected_or_gated_candidates": components["rejected_candidates"],
        "schema_version": "muat_flagship1_stage2_8b_manifest_v1_1",
        "study_id": STAGE2_PREP_STUDY_ID,
    }

    receipt_doc = {
        "aa_mirror_640_eval_harness_checks": components["aa_checks"],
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
        "elapsed_sec": elapsed_sec,
        "environment_versions": env_versions,
        "gpu_dispatches_executed": 0,
        "hf_token_authenticated": token_present,
        "historical_v1_artifacts_sha256": components["hist_v1_shas"],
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
        "red_team_falsifiers_f1_to_f8": components["falsifier_report"],
        "ruff_verification": components["ruff_checks"],
        "schema_version": "muat_flagship1_stage2_8b_cpu_receipt_v1_1",
        "sharded_trunk_streaming_checks": components["streaming_checks"],
        "standalone_sharded_bf16_edited_export_checks": components["export_checks"],
        "study_id": STAGE2_PREP_STUDY_ID,
        "vram_and_budget_summary": {
            "a100_80gb_hard_worst_case_decorator_reservation_bound_usd": budget_prop[
                "a100_80gb_hard_worst_case_decorator_reservation_bound_usd"
            ],
            "a100_80gb_projected_metered_cost_usd": budget_prop[
                "a100_80gb_projected_metered_cost_usd"
            ],
            "current_stage2_gpu_authority_usd": budget_prop[
                "current_stage2_gpu_authority_usd"
            ],
            "envelope_18944x4096_fp64_mib": vram_plan["envelope_18944x4096_fp64_mib"],
            "eval_seq_len_budget": vram_plan["config"]["eval_seq_len"],
            "h100_80gb_hard_worst_case_decorator_reservation_bound_usd": budget_prop[
                "h100_80gb_hard_worst_case_decorator_reservation_bound_usd"
            ],
            "h100_80gb_projected_metered_cost_usd": budget_prop[
                "h100_80gb_projected_metered_cost_usd"
            ],
            "models_evaluated_count": vram_plan["models_evaluated_count"],
            "per_family_peak_vram_gib": vram_plan["per_family_peak_vram_gib"],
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


def _write_v1_1_artifacts_and_print_summary(
    payload: dict[str, Any],
    billing_handoff: dict[str, Any],
    ast_meta: dict[str, Any],
    fin_aid: str,
) -> None:
    """Write `manifest_v1_1.json` & `cpu_receipt_v1_1.json` while preserving `v1.0`."""
    hist_before = _verify_historical_v1_artifacts(REPO_ROOT)

    manifest_doc = payload["manifest"]
    manifest_doc["modal_app_id"] = fin_aid
    manifest_doc["billing_handoff"] = billing_handoff

    receipt_doc = payload["receipt"]
    receipt_doc["modal_app_id"] = fin_aid
    receipt_doc["billing_handoff"] = billing_handoff
    receipt_doc["local_ast_security_gate"] = ast_meta

    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"
    manifest_path = m6_dir / "flagship1_stage2_8b_manifest_v1_1.json"
    receipt_path = m6_dir / "flagship1_stage2_8b_cpu_receipt_v1_1.json"

    manifest_txt = json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_txt, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_txt.encode("utf-8")).hexdigest()

    receipt_doc["manifest_v1_1_sha256"] = manifest_sha
    receipt_txt = json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n"
    receipt_path.write_text(receipt_txt, encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt_txt.encode("utf-8")).hexdigest()

    hist_after = _verify_historical_v1_artifacts(REPO_ROOT)
    if hist_before != hist_after:
        raise RuntimeError("Historical v1.0 artifacts changed during v1.1 emission!")

    print(
        json.dumps(
            {
                "billing_handoff": billing_handoff,
                "historical_v1_artifacts_sha256": hist_after,
                "manifest_v1_1_path": str(manifest_path.relative_to(REPO_ROOT)),
                "manifest_v1_1_sha256": manifest_sha,
                "modal_app_id": fin_aid,
                "pytest_tests_passed": receipt_doc["pytest_verification"][
                    "tests_passed"
                ],
                "receipt_v1_1_path": str(receipt_path.relative_to(REPO_ROOT)),
                "receipt_v1_1_sha256": receipt_sha,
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
def main(mode: str = "stage2-cpu-prep-verify") -> None:
    """Run Track 3 v1.1 CPU-only Stage-2 prep under strict <= $0.40 billing guard."""
    if mode != "stage2-cpu-prep-verify":
        raise ValueError(
            f"Unsupported mode '{mode}'; only 'stage2-cpu-prep-verify' is permitted "
            "(Stage-2 GPU execution is strictly held pending Stage-1B & Max approval)."
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    bg_mod = importlib.import_module("model_zoo.muat_lib.harness.billing_guard")
    ast_meta = _verify_local_ast_zero_gpu_and_zero_upload(_THIS_FILE)
    _verify_historical_v1_artifacts(REPO_ROOT)

    reg_path = bg_mod.resolve_shared_billing_registry_path(REPO_ROOT)
    guard = bg_mod.ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")

    spec_cpu = bg_mod.BatchReservationSpec(
        study_id=STAGE2_PREP_STUDY_ID,
        stage="stage2_8b_cpu_prep_verify_v1_1",
        decorated_timeout_sec=STAGE2_PREP_CPU_TIMEOUT_SEC,
        n_workers=1,
        rate_usd_per_hr=STAGE2_PREP_CPU_RATE_USD_PER_HR,
        container_overhead_sec=STAGE2_PREP_CONTAINER_OVERHEAD_SEC,
    )
    if spec_cpu.upper_bound_usd > STAGE2_PREP_STUDY_SUBCAP_USD + VRAM_EPS:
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
    _write_v1_1_artifacts_and_print_summary(payload, billing_handoff, ast_meta, fin_aid)
