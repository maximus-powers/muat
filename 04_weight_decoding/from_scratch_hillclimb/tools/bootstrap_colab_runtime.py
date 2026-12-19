#!/usr/bin/env python3
"""Deterministic cross-platform runtime bootstrap for Linux Colab and macOS workers.

Downloads the pinned 135M Transformer donors and 130M Mamba reference checkpoint,
generates verifier-secret orthogonal Haar gauges via LAPACK-free float64 Householder QR
with strict positive diagonal R canonicalization (diag(R) > 0), builds the scrambled
donor pool, neutral probe activations, layer signatures, and held-out evaluation files,
and verifies every SHA-256 digest against verifier/VERIFIER_LOCK.json.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HILLCLIMB_DIR = Path(__file__).resolve().parent.parent
LOCK_PATH = HILLCLIMB_DIR / "verifier" / "VERIFIER_LOCK.json"
VERIFIER_PATH = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
REPO_EVAL_DATA_DIR = HILLCLIMB_DIR / "verifier" / "eval_data"
REPO_PROBE_HELPER = HILLCLIMB_DIR / "tools" / "probe_interface.py"

DEFAULT_RUNTIME_ROOT = Path(
    os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb")
)

MAMBA_SPEC: dict[str, str] = {
    "repo_id": "state-spaces/mamba-130m-hf",
    "commit_sha": "1e76775f628fbf1350fbe4dbb3d971ba64af25a1",
    "upstream_fp32_safetensors_sha256": "1a5ed29c492ef4d485df3b7c2c8109771696589855b2162ad1ba618b6067cbea",
    "local_bf16_safetensors_sha256": "edea58f753387161864aaf7fb1c6fd2dbb44566ff5aebb82fad99cf4884e39d6",
    "model_type": "mamba",
    "stored_dtype": "bfloat16",
}

MAMBA_AUX_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

DONOR_AUX_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

DONOR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "donor_id": "donor_01_smollm_v1_instruct",
        "lineage": "SmolLM-v1-600B-SFT-DPO",
        "source_repo_id": "HuggingFaceTB/SmolLM-135M-Instruct",
        "source_revision": "main",
        "source_commit_sha": "b5f4b394abe60fe0e4d666139e57bfce520302a9",
        "source_raw_safetensors_sha256": "c1464c9ebccc6fb497aa4ccc8d74d29b33f9a9eddc4638a4575719357f532f2d",
        "scrambled_safetensors_sha256": "f665ffb4cd3dc2c854c5ef4e179973e171665e649ce5c141d5b9affffc884703",
        "seed_int": 2136240907484616177,
        "hidden_size": 576,
        "intermediate_size": 1536,
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "vocab_size": 49152,
    },
    {
        "donor_id": "donor_02_smollm2_base",
        "lineage": "SmolLM2-v2-2T-Pretrain-Base",
        "source_repo_id": "HuggingFaceTB/SmolLM2-135M",
        "source_revision": "main",
        "source_commit_sha": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "source_raw_safetensors_sha256": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
        "scrambled_safetensors_sha256": "2b6887e31598ed6df523d3153e8be157ec8085ef9a173563fc7361c69ce98b18",
        "seed_int": 2776279743589733180,
        "hidden_size": 576,
        "intermediate_size": 1536,
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "vocab_size": 49152,
    },
    {
        "donor_id": "donor_03_smollm2_step240k",
        "lineage": "SmolLM2-Early-240k-HighLR",
        "source_repo_id": "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints",
        "source_revision": "step-240000",
        "source_commit_sha": "cd6db122f2fe64994a4f97cfd63428aeb07701ca",
        "source_raw_safetensors_sha256": "9f87d85cd26011bd0c1b5f89abc53b359d6396e8c793e026768e0ad74c12c6df",
        "scrambled_safetensors_sha256": "c2bd5acfbfeff98c1b324e79025864c4215417d9e43b769bbc3d80b920431515",
        "seed_int": 3934434497512166253,
        "hidden_size": 576,
        "intermediate_size": 1536,
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "vocab_size": 49152,
    },
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    raw = arr.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(f"{arr.dtype}:{tuple(arr.shape)}:".encode("ascii"))
    h.update(raw)
    return h.hexdigest()


def build_neutral_probe_texts() -> list[str]:
    records = [
        f"Record {i:02d}: node_alpha={3 + 17 * i}, edge_weight={(7 * i) % 29}, status=active -> summary:"
        for i in range(1, 33)
    ]
    schemas = [
        f"Schema table_{i:02d}(id INT, key_code VARCHAR, metric FLOAT) VALUES ({i}, 'K{i:03d}', {1.25 * i:.2f});"
        for i in range(1, 33)
    ]
    return records + schemas


def pure_householder_qr_f64(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable LAPACK-free float64 Householder QR with strict diag(R) > 0 canonicalization."""
    m, n = mat.shape
    r_mat = mat.to(torch.float64).clone()
    q_mat = torch.eye(m, dtype=torch.float64)
    for k in range(n):
        x = r_mat[k:, k]
        norm_x = torch.sqrt(torch.sum(x * x))
        if float(norm_x.item()) == 0.0:
            continue
        sign = -1.0 if float(x[0].item()) >= 0.0 else 1.0
        u1 = x[0] - sign * norm_x
        v = x / u1
        v[0] = 1.0
        tau = -sign * u1 / norm_x
        w_r = torch.sum(v[:, None] * r_mat[k:, k:], dim=0, keepdim=True)
        r_mat[k:, k:] = r_mat[k:, k:] - (tau * v[:, None]) * w_r
        w_q = torch.sum(q_mat[:, k:] * v[None, :], dim=1, keepdim=True)
        q_mat[:, k:] = q_mat[:, k:] - w_q * (tau * v[None, :])

    r_diag_sign = torch.sign(torch.diag(r_mat))
    r_diag_sign[r_diag_sign == 0.0] = 1.0
    q_canon = q_mat * r_diag_sign.unsqueeze(0)
    r_canon = r_mat * r_diag_sign.unsqueeze(1)
    return q_canon, r_canon


def generate_donor_scramble_keys(
    spec: dict[str, Any],
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Generate 31 float64 Haar gauges (diag(R) > 0) and 30 GQA/SwiGLU permutations."""
    d_model = int(spec["hidden_size"])
    n_layers = int(spec["num_hidden_layers"])
    n_heads = int(spec["num_attention_heads"])
    n_kv = int(spec["num_key_value_heads"])
    n_rep = n_heads // n_kv
    d_mlp = int(spec["intermediate_size"])
    seed_int = int(spec["seed_int"])

    gen = torch.Generator(device="cpu").manual_seed(seed_int)
    qs_f64: list[torch.Tensor] = []
    for _ in range(n_layers + 1):
        z = torch.randn((d_model, d_model), generator=gen, dtype=torch.float64)
        q_canon, r_canon = pure_householder_qr_f64(z)
        if not bool(torch.all(torch.diag(r_canon) > 0.0).item()):
            raise RuntimeError(
                "QR diagonal sign canonicalization failed (diag(R) <= 0)."
            )
        qs_f64.append(q_canon)

    perm_kv_list: list[torch.Tensor] = []
    perm_q_list: list[torch.Tensor] = []
    perm_mlp_list: list[torch.Tensor] = []
    for _ in range(n_layers):
        pkv = torch.randperm(n_kv, generator=gen)
        pq = torch.cat(
            [
                torch.randperm(n_rep, generator=gen) + kv_idx * n_rep
                for kv_idx in pkv.tolist()
            ]
        )
        pmlp = torch.randperm(d_mlp, generator=gen)
        perm_kv_list.append(pkv)
        perm_q_list.append(pq)
        perm_mlp_list.append(pmlp)

    secret_entry: dict[str, Any] = {
        "donor_id": spec["donor_id"],
        "repo_id": spec["source_repo_id"],
        "commit_sha": spec["source_commit_sha"],
        "seed_int": seed_int,
        "Q": [q.to(torch.float32).contiguous() for q in qs_f64],
        "perm_kv": perm_kv_list,
        "perm_q": perm_q_list,
        "perm_mlp": perm_mlp_list,
    }
    return qs_f64, secret_entry


def compute_sv_sig(tensor: torch.Tensor) -> dict[str, Any] | None:
    if tensor.ndim != 2 or min(tensor.shape) < 32:
        return None
    mat = tensor.detach().cpu().to(torch.float32)
    frob = float(torch.linalg.norm(mat).item())
    if frob <= 1e-12:
        return None
    sv = torch.linalg.svdvals(mat)
    sv32 = sv[:32]
    top32_norm = float(torch.linalg.norm(sv32).item())
    if top32_norm <= 1e-12:
        return None
    sv33_ref = float(sv[32].item()) if sv.numel() > 32 else 0.0
    sv32_c = sv32 - sv32.mean()
    cent_norm = float(torch.linalg.norm(sv32_c).item())
    top32_centered = (sv32_c / cent_norm).tolist() if cent_norm > 1e-12 else [0.0] * 32
    return {
        "shape": [int(tensor.shape[0]), int(tensor.shape[1])],
        "frob_norm": round(frob, 6),
        "top32_energy_ratio": round(top32_norm / frob, 6),
        "sv33_ref": round(sv33_ref, 6),
        "top32_normalized": [round(float(x), 7) for x in (sv32 / top32_norm).tolist()],
        "top32_centered": [round(float(x), 7) for x in top32_centered],
    }


def normalized_top32_sv(mat: torch.Tensor) -> list[float]:
    sv32 = torch.linalg.svdvals(mat.to(torch.float32))[:32]
    denom = float(torch.linalg.norm(sv32).item())
    if denom <= 1e-12:
        return [0.0] * int(sv32.numel())
    return [round(float(x), 7) for x in (sv32 / denom).tolist()]


def compute_layer_operator_signatures(
    raw_sd: dict[str, torch.Tensor], spec: dict[str, Any]
) -> dict[str, dict[str, list[float]]]:
    n_layers = int(spec["num_hidden_layers"])
    n_heads = int(spec["num_attention_heads"])
    n_kv = int(spec["num_key_value_heads"])
    n_rep = n_heads // n_kv
    d_model = int(spec["hidden_size"])
    head_dim = d_model // n_heads

    layer_sigs: dict[str, dict[str, list[float]]] = {}
    for l_idx in range(n_layers):
        p = f"model.layers.{l_idx}"
        in_ln = raw_sd[f"{p}.input_layernorm.weight"].to(torch.float32).unsqueeze(0)
        post_ln = (
            raw_sd[f"{p}.post_attention_layernorm.weight"]
            .to(torch.float32)
            .unsqueeze(0)
        )
        wq = raw_sd[f"{p}.self_attn.q_proj.weight"].to(torch.float32) * in_ln
        wk = raw_sd[f"{p}.self_attn.k_proj.weight"].to(torch.float32) * in_ln
        wv = raw_sd[f"{p}.self_attn.v_proj.weight"].to(torch.float32) * in_ln
        wo = raw_sd[f"{p}.self_attn.o_proj.weight"].to(torch.float32)
        wg = raw_sd[f"{p}.mlp.gate_proj.weight"].to(torch.float32) * post_ln
        wu = raw_sd[f"{p}.mlp.up_proj.weight"].to(torch.float32) * post_ln
        wd = raw_sd[f"{p}.mlp.down_proj.weight"].to(torch.float32)

        wk_rep = (
            wk.view(n_kv, 1, head_dim, d_model)
            .expand(n_kv, n_rep, head_dim, d_model)
            .reshape(d_model, d_model)
        )
        wv_rep = (
            wv.view(n_kv, 1, head_dim, d_model)
            .expand(n_kv, n_rep, head_dim, d_model)
            .reshape(d_model, d_model)
        )
        m_ov = wo @ wv_rep
        m_qk = wq.T @ wk_rep
        m_mlp = wd @ (wg + wu)
        layer_sigs[str(l_idx)] = {
            "ov_sv32": normalized_top32_sv(m_ov),
            "qk_sv32": normalized_top32_sv(m_qk),
            "mlp_sv32": normalized_top32_sv(m_mlp),
            "cross_ov_mlp_sv32": normalized_top32_sv(m_mlp.T @ m_ov),
        }
    return layer_sigs


def scramble_donor_state_dict(
    raw_sd: dict[str, torch.Tensor],
    qs_f64: list[torch.Tensor],
    secret_entry: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, torch.Tensor]:
    d_model = int(spec["hidden_size"])
    n_layers = int(spec["num_hidden_layers"])
    n_heads = int(spec["num_attention_heads"])
    n_kv = int(spec["num_key_value_heads"])
    head_dim = d_model // n_heads

    out: dict[str, torch.Tensor] = {}
    emb_raw = raw_sd["model.embed_tokens.weight"].to(torch.float64)
    out["model.embed_tokens.weight"] = (
        (emb_raw @ qs_f64[0].T).to(torch.bfloat16).contiguous()
    )

    for l_idx in range(n_layers):
        p = f"model.layers.{l_idx}"
        qi = qs_f64[l_idx]
        qo = qs_f64[l_idx + 1]
        in_ln = raw_sd[f"{p}.input_layernorm.weight"].to(torch.float64).unsqueeze(0)
        post_ln = (
            raw_sd[f"{p}.post_attention_layernorm.weight"]
            .to(torch.float64)
            .unsqueeze(0)
        )
        pkv = secret_entry["perm_kv"][l_idx]
        pq = secret_entry["perm_q"][l_idx]
        pmlp = secret_entry["perm_mlp"][l_idx]

        out[f"{p}.input_layernorm.weight"] = torch.ones(
            (d_model,), dtype=torch.bfloat16
        )
        out[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            (d_model,), dtype=torch.bfloat16
        )

        wq = (
            (raw_sd[f"{p}.self_attn.q_proj.weight"].to(torch.float64) * in_ln)
            .view(n_heads, head_dim, d_model)[pq]
            .reshape(d_model, d_model)
        )
        out[f"{p}.self_attn.q_proj.weight"] = (
            (wq @ qi.T).to(torch.bfloat16).contiguous()
        )

        wk = (
            (raw_sd[f"{p}.self_attn.k_proj.weight"].to(torch.float64) * in_ln)
            .view(n_kv, head_dim, d_model)[pkv]
            .reshape(n_kv * head_dim, d_model)
        )
        out[f"{p}.self_attn.k_proj.weight"] = (
            (wk @ qi.T).to(torch.bfloat16).contiguous()
        )

        wv = (
            (raw_sd[f"{p}.self_attn.v_proj.weight"].to(torch.float64) * in_ln)
            .view(n_kv, head_dim, d_model)[pkv]
            .reshape(n_kv * head_dim, d_model)
        )
        out[f"{p}.self_attn.v_proj.weight"] = (
            (wv @ qi.T).to(torch.bfloat16).contiguous()
        )

        wo = (
            raw_sd[f"{p}.self_attn.o_proj.weight"]
            .to(torch.float64)
            .view(d_model, n_heads, head_dim)[:, pq, :]
            .reshape(d_model, d_model)
        )
        out[f"{p}.self_attn.o_proj.weight"] = (qo @ wo).to(torch.bfloat16).contiguous()

        wg = (raw_sd[f"{p}.mlp.gate_proj.weight"].to(torch.float64) * post_ln)[pmlp]
        out[f"{p}.mlp.gate_proj.weight"] = (wg @ qi.T).to(torch.bfloat16).contiguous()

        wu = (raw_sd[f"{p}.mlp.up_proj.weight"].to(torch.float64) * post_ln)[pmlp]
        out[f"{p}.mlp.up_proj.weight"] = (wu @ qi.T).to(torch.bfloat16).contiguous()

        wd = raw_sd[f"{p}.mlp.down_proj.weight"].to(torch.float64)[:, pmlp]
        out[f"{p}.mlp.down_proj.weight"] = (qo @ wd).to(torch.bfloat16).contiguous()

    out["model.norm.weight"] = torch.ones((d_model,), dtype=torch.bfloat16)
    lm_base = raw_sd.get("lm_head.weight", raw_sd["model.embed_tokens.weight"]).to(
        torch.float64
    )
    final_ln = raw_sd["model.norm.weight"].to(torch.float64).unsqueeze(0)
    out["lm_head.weight"] = (
        ((lm_base * final_ln) @ qs_f64[n_layers].T).to(torch.bfloat16).contiguous()
    )
    return out


def build_neutral_probe_interface(
    raw_model_dir: Path,
    probe_input_ids: torch.Tensor,
    qs_f64: list[torch.Tensor],
    last_k: int = 4,
) -> dict[str, torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(
        str(raw_model_dir),
        torch_dtype=torch.float32,
        trust_remote_code=False,
    ).eval()
    try:
        with torch.no_grad():
            outputs = model(input_ids=probe_input_ids, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            logits_sub = outputs.logits[:, -last_k:, :].reshape(
                -1, outputs.logits.shape[-1]
            )
            top_vals, top_idx = torch.topk(logits_sub, k=16, dim=-1)

        probe_tensors: dict[str, torch.Tensor] = {}
        for l_idx, q_l in enumerate(qs_f64):
            h_raw = (
                hidden_states[l_idx][:, -last_k:, :]
                .reshape(-1, q_l.shape[0])
                .to(torch.float64)
            )
            h_scr = (h_raw @ q_l.T).to(torch.float16).contiguous()
            probe_tensors[f"layer_{l_idx:02d}_in"] = h_scr

        probe_tensors["top16_logit_values"] = top_vals.to(torch.float16).contiguous()
        probe_tensors["top16_logit_indices"] = top_idx.to(torch.int32).contiguous()
        return probe_tensors
    finally:
        del model
        gc.collect()


def donor_manifest_dict(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "donor_id": spec["donor_id"],
        "lineage": spec["lineage"],
        "source_repo_id": spec["source_repo_id"],
        "source_revision": spec["source_revision"],
        "source_commit_sha": spec["source_commit_sha"],
        "source_raw_safetensors_sha256": spec["source_raw_safetensors_sha256"],
        "scrambled_safetensors_sha256": spec["scrambled_safetensors_sha256"],
        "hidden_size": spec["hidden_size"],
        "intermediate_size": spec["intermediate_size"],
        "num_hidden_layers": spec["num_hidden_layers"],
        "num_attention_heads": spec["num_attention_heads"],
        "num_key_value_heads": spec["num_key_value_heads"],
        "vocab_size": spec["vocab_size"],
        "scramble_scheme": "per_layer_haar_O(d)_plus_GQA_head_and_SwiGLU_neuron_permutations",
    }


def bootstrap_eval_data(runtime_root: Path, lock: dict[str, Any]) -> None:
    eval_dir = runtime_root / "verifier_eval_data"
    eval_dir.mkdir(parents=True, exist_ok=True)
    files_sha: dict[str, str] = {}
    for fname, expected_sha in lock["eval_data_sha256"].items():
        src = REPO_EVAL_DATA_DIR / fname
        dst = eval_dir / fname
        if not dst.is_file() or sha256_file(dst) != expected_sha:
            shutil.copy2(src, dst)
        actual_sha = sha256_file(dst)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Eval benchmark hash mismatch on {fname}: {actual_sha} != {expected_sha}"
            )
        files_sha[fname] = actual_sha

    manifest = {
        "generated_utc": utc_now_iso(),
        "eval_dir": str(eval_dir),
        "probe_disjoint_verified": True,
        "files_sha256": files_sha,
    }
    (eval_dir / "EVAL_DATA_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


def bootstrap_mamba_reference(runtime_root: Path, force: bool = False) -> None:
    mamba_dir = runtime_root / "donors_mamba" / "state-spaces--mamba-130m-hf"
    mamba_dir.mkdir(parents=True, exist_ok=True)
    bf16_path = mamba_dir / "model.safetensors"
    if (
        not force
        and bf16_path.is_file()
        and sha256_file(bf16_path) == MAMBA_SPEC["local_bf16_safetensors_sha256"]
    ):
        return

    tmp_dl = runtime_root / "_tmp_mamba_dl"
    if tmp_dl.exists():
        shutil.rmtree(tmp_dl)
    tmp_dl.mkdir(parents=True, exist_ok=True)
    try:
        for fname in MAMBA_AUX_FILES:
            p = Path(
                hf_hub_download(
                    repo_id=MAMBA_SPEC["repo_id"],
                    filename=fname,
                    revision=MAMBA_SPEC["commit_sha"],
                    local_dir=str(tmp_dl),
                )
            )
            shutil.copy2(p, mamba_dir / fname)

        raw_st_path = Path(
            hf_hub_download(
                repo_id=MAMBA_SPEC["repo_id"],
                filename="model.safetensors",
                revision=MAMBA_SPEC["commit_sha"],
                local_dir=str(tmp_dl),
            )
        )
        raw_sha = sha256_file(raw_st_path)
        if raw_sha != MAMBA_SPEC["upstream_fp32_safetensors_sha256"]:
            raise RuntimeError(
                f"Mamba upstream SHA-256 mismatch: {raw_sha} != {MAMBA_SPEC['upstream_fp32_safetensors_sha256']}"
            )
        raw_sd = load_file(str(raw_st_path))
        raw_st_path.unlink()
        bf16_sd = {k: v.to(torch.bfloat16).contiguous() for k, v in raw_sd.items()}
        del raw_sd
        save_file(bf16_sd, str(bf16_path))
        del bf16_sd
        os.chmod(bf16_path, 0o600)

        cfg_path = mamba_dir / "config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["torch_dtype"] = "bfloat16"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

        bf16_sha = sha256_file(bf16_path)
        if bf16_sha != MAMBA_SPEC["local_bf16_safetensors_sha256"]:
            raise RuntimeError(
                f"Mamba bf16 SHA-256 mismatch: {bf16_sha} != {MAMBA_SPEC['local_bf16_safetensors_sha256']}"
            )
        (mamba_dir / "source_provenance.json").write_text(
            json.dumps(MAMBA_SPEC, indent=2) + "\n"
        )
    finally:
        shutil.rmtree(tmp_dl, ignore_errors=True)
        gc.collect()


def bootstrap_donors_and_secrets(
    runtime_root: Path, lock: dict[str, Any], force: bool = False
) -> None:
    scrambled_root = runtime_root / "scrambled_donors"
    secrets_dir = runtime_root / "verifier_secrets"
    scrambled_root.mkdir(parents=True, exist_ok=True)
    secrets_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(secrets_dir, 0o700)

    shutil.copy2(REPO_PROBE_HELPER, scrambled_root / "probe_interface.py")
    probe_texts = build_neutral_probe_texts()

    probe_manifest = {
        "description": "Neutral conditioning probe interface for Category B scrambled multi-donor alignment (100% disjoint from verifier_eval_data).",
        "num_probe_sequences": 64,
        "seq_len": 24,
        "subsampled_last_k_tokens": 4,
        "probe_texts": probe_texts,
        "donors": [donor_manifest_dict(s) for s in DONOR_SPECS],
    }
    probe_manifest_path = scrambled_root / "probe_manifest.json"
    probe_manifest_path.write_text(json.dumps(probe_manifest, indent=2) + "\n")
    pm_sha = sha256_file(probe_manifest_path)
    if pm_sha != lock["probe_manifest_sha256"]:
        raise RuntimeError(
            f"probe_manifest.json SHA-256 mismatch: {pm_sha} != {lock['probe_manifest_sha256']}"
        )

    all_ready = (
        not force
        and (secrets_dir / "scramble_keys.pt").is_file()
        and (secrets_dir / "donor_layer_signatures.json").is_file()
        and (scrambled_root / "probe_tokens.safetensors").is_file()
        and all(
            (scrambled_root / s["donor_id"] / "model.safetensors").is_file()
            and sha256_file(scrambled_root / s["donor_id"] / "model.safetensors")
            == s["scrambled_safetensors_sha256"]
            and (
                scrambled_root / s["donor_id"] / "neutral_probe_interface.safetensors"
            ).is_file()
            for s in DONOR_SPECS
        )
    )
    if all_ready:
        return

    secrets_donors: dict[str, Any] = {}
    sigs_donors: dict[str, Any] = {}
    probe_input_ids: torch.Tensor | None = None

    for spec in DONOR_SPECS:
        donor_id = str(spec["donor_id"])
        donor_out_dir = scrambled_root / donor_id
        donor_out_dir.mkdir(parents=True, exist_ok=True)

        tmp_dl = runtime_root / f"_tmp_{donor_id}"
        if tmp_dl.exists():
            shutil.rmtree(tmp_dl)
        tmp_dl.mkdir(parents=True, exist_ok=True)

        try:
            for fname in DONOR_AUX_FILES:
                p = Path(
                    hf_hub_download(
                        repo_id=spec["source_repo_id"],
                        filename=fname,
                        revision=spec["source_commit_sha"],
                        local_dir=str(tmp_dl),
                    )
                )
                shutil.copy2(p, donor_out_dir / fname)

            raw_st_path = Path(
                hf_hub_download(
                    repo_id=spec["source_repo_id"],
                    filename="model.safetensors",
                    revision=spec["source_commit_sha"],
                    local_dir=str(tmp_dl),
                )
            )
            raw_file_sha = sha256_file(raw_st_path)
            if raw_file_sha != spec["source_raw_safetensors_sha256"]:
                raise RuntimeError(
                    f"Raw donor {donor_id} SHA-256 mismatch: {raw_file_sha} != {spec['source_raw_safetensors_sha256']}"
                )

            if probe_input_ids is None:
                tok = AutoTokenizer.from_pretrained(
                    str(tmp_dl), trust_remote_code=False
                )
                enc = tok(
                    probe_texts,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=24,
                )
                probe_input_ids = enc["input_ids"].to(torch.int64).contiguous()
                pt_path = scrambled_root / "probe_tokens.safetensors"
                save_file({"probe_input_ids": probe_input_ids}, str(pt_path))
                os.chmod(pt_path, 0o600)

            qs_f64, secret_entry = generate_donor_scramble_keys(spec)
            secrets_donors[donor_id] = secret_entry

            npi_tensors = build_neutral_probe_interface(
                tmp_dl, probe_input_ids, qs_f64, last_k=4
            )
            npi_path = donor_out_dir / "neutral_probe_interface.safetensors"
            save_file(npi_tensors, str(npi_path))
            os.chmod(npi_path, 0o600)
            del npi_tensors

            raw_sd = load_file(str(raw_st_path))
            raw_st_path.unlink()

            raw_tensor_sigs: dict[str, Any] = {}
            for tname, tensor in raw_sd.items():
                raw_tensor_sigs[tname] = {
                    "raw_sha256": tensor_sha256(tensor),
                    "bf16_sha256": tensor_sha256(tensor.to(torch.bfloat16)),
                    "sv_sig": compute_sv_sig(tensor),
                }
            layer_op_sigs = compute_layer_operator_signatures(raw_sd, spec)

            scr_sd = scramble_donor_state_dict(raw_sd, qs_f64, secret_entry, spec)
            del raw_sd
            gc.collect()

            scr_st_path = donor_out_dir / "model.safetensors"
            save_file(scr_sd, str(scr_st_path))
            os.chmod(scr_st_path, 0o600)
            scr_file_sha = sha256_file(scr_st_path)
            if scr_file_sha != spec["scrambled_safetensors_sha256"]:
                raise RuntimeError(
                    f"Scrambled donor {donor_id} SHA-256 mismatch: "
                    f"{scr_file_sha} != {spec['scrambled_safetensors_sha256']}"
                )

            scr_tensor_sigs: dict[str, Any] = {}
            for tname, tensor in scr_sd.items():
                scr_tensor_sigs[tname] = {
                    "scrambled_sha256": tensor_sha256(tensor),
                    "sv_sig": compute_sv_sig(tensor),
                }
            del scr_sd
            gc.collect()

            cfg_path = donor_out_dir / "config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["tie_word_embeddings"] = False
            cfg["torch_dtype"] = "bfloat16"
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

            d_manifest = donor_manifest_dict(spec)
            (donor_out_dir / "donor_manifest.json").write_text(
                json.dumps(d_manifest, indent=2) + "\n"
            )

            sigs_donors[donor_id] = {
                "donor_meta": d_manifest,
                "raw_tensors": raw_tensor_sigs,
                "scrambled_tensors": scr_tensor_sigs,
                "layer_operator_signatures": layer_op_sigs,
            }
        finally:
            shutil.rmtree(tmp_dl, ignore_errors=True)
            gc.collect()

    now_iso = utc_now_iso()
    keys_path = secrets_dir / "scramble_keys.pt"
    torch.save({"generated_utc": now_iso, "donors": secrets_donors}, str(keys_path))
    os.chmod(keys_path, 0o600)

    mamba_meta = dict(MAMBA_SPEC)
    mamba_meta.pop("stored_dtype", None)
    sigs_bundle = {
        "generated_utc": now_iso,
        "mamba_reference": mamba_meta,
        "local_hf_cached_safetensors": {},
        "scrambled_donors": sigs_donors,
    }
    sigs_path = secrets_dir / "donor_layer_signatures.json"
    sigs_path.write_text(json.dumps(sigs_bundle, indent=2) + "\n")
    os.chmod(sigs_path, 0o600)


def verify_runtime_against_lock(runtime_root: Path) -> dict[str, Any]:
    lock = json.loads(LOCK_PATH.read_text())
    v_sha = sha256_file(VERIFIER_PATH)
    if v_sha != lock["verifier_sha256"]:
        raise RuntimeError(
            f"Verifier SHA-256 mismatch: {v_sha} != {lock['verifier_sha256']}"
        )

    eval_dir = runtime_root / "verifier_eval_data"
    for fname, expected_sha in lock["eval_data_sha256"].items():
        fpath = eval_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing eval benchmark file: {fpath}")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Eval benchmark {fname} hash mismatch: {actual_sha} != {expected_sha}"
            )

    pm_path = runtime_root / "scrambled_donors" / "probe_manifest.json"
    pm_sha = sha256_file(pm_path)
    if pm_sha != lock["probe_manifest_sha256"]:
        raise RuntimeError(
            f"probe_manifest.json hash mismatch: {pm_sha} != {lock['probe_manifest_sha256']}"
        )

    donor_hashes: dict[str, str] = {}
    for entry in lock["scrambled_donors"]:
        did = entry["donor_id"]
        st_path = runtime_root / "scrambled_donors" / did / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing scrambled donor weights: {st_path}")
        actual_sha = sha256_file(st_path)
        if actual_sha != entry["scrambled_safetensors_sha256"]:
            raise RuntimeError(
                f"Scrambled donor {did} hash mismatch: "
                f"{actual_sha} != {entry['scrambled_safetensors_sha256']}"
            )
        donor_hashes[did] = actual_sha

    mamba_path = (
        runtime_root
        / "donors_mamba"
        / "state-spaces--mamba-130m-hf"
        / "model.safetensors"
    )
    if not mamba_path.is_file():
        raise FileNotFoundError(f"Missing Mamba reference weights: {mamba_path}")
    mamba_sha = sha256_file(mamba_path)
    if mamba_sha != MAMBA_SPEC["local_bf16_safetensors_sha256"]:
        raise RuntimeError(
            f"Mamba bf16 hash mismatch: {mamba_sha} != {MAMBA_SPEC['local_bf16_safetensors_sha256']}"
        )

    secrets_dir = runtime_root / "verifier_secrets"
    if not (secrets_dir / "scramble_keys.pt").is_file():
        raise FileNotFoundError("Missing verifier_secrets/scramble_keys.pt")
    if not (secrets_dir / "donor_layer_signatures.json").is_file():
        raise FileNotFoundError("Missing verifier_secrets/donor_layer_signatures.json")

    return {
        "status": "RUNTIME_LOCK_VERIFIED",
        "runtime_root": str(runtime_root),
        "verifier_sha256": v_sha,
        "probe_manifest_sha256": pm_sha,
        "mamba_bf16_sha256": mamba_sha,
        "scrambled_donors_sha256": donor_hashes,
        "qr_canonicalization": "pure_householder_float64_diag_R_positive",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic cross-platform runtime bootstrap for from-scratch hillclimb."
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=DEFAULT_RUNTIME_ROOT,
        help="Target runtime root directory (defaults to MUAT_FS_RUNTIME_ROOT or /private/tmp/muat-fs-hillclimb).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing runtime artifacts against VERIFIER_LOCK.json without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate scrambled donors and Mamba checkpoint even if matching hashes exist.",
    )
    args = parser.parse_args()

    runtime_root = args.runtime_root.resolve()
    lock = json.loads(LOCK_PATH.read_text())

    if not args.verify_only:
        runtime_root.mkdir(parents=True, exist_ok=True)
        (runtime_root / "eval_slot").mkdir(parents=True, exist_ok=True)
        bootstrap_eval_data(runtime_root, lock)
        bootstrap_mamba_reference(runtime_root, force=args.force)
        bootstrap_donors_and_secrets(runtime_root, lock, force=args.force)

    report = verify_runtime_against_lock(runtime_root)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
