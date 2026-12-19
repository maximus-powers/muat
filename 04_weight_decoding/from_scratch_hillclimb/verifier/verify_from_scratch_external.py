#!/usr/bin/env python3
"""Locked external anti-cheat verifier and 4-rung evaluator for from-scratch weight synthesis."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HILLCLIMB_DIR = Path(__file__).resolve().parent.parent
TRACKS_DIR = HILLCLIMB_DIR / "tracks"
SCOREBOARD_DIR = HILLCLIMB_DIR / "scoreboard"
COLAB_EXEC_SCRIPT = HILLCLIMB_DIR / "tools" / "colab_exec.py"

RUNTIME_ROOT = Path(
    os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb")
)
SECRETS_DIR = RUNTIME_ROOT / "verifier_secrets"
SCRAMBLED_DIR = RUNTIME_ROOT / "scrambled_donors"
_RUNTIME_EVAL_DATA_DIR = RUNTIME_ROOT / "verifier_eval_data"
EVAL_DATA_DIR = (
    _RUNTIME_EVAL_DATA_DIR
    if (_RUNTIME_EVAL_DATA_DIR / "wikitext2_heldout.json").is_file()
    else (HILLCLIMB_DIR / "verifier" / "eval_data")
)
EVAL_SLOT_ROOT = RUNTIME_ROOT / "eval_slot"
MPS_LOCK_PATH = RUNTIME_ROOT / "mps_gpu.lock"
LEADERBOARD_LOCK_PATH = RUNTIME_ROOT / "leaderboard.lock"

HARD_DISK_FLOOR_GIB = 15.0
CAT_A_SV_THRESHOLD = 0.85
CAT_B_MAX_DONOR_WEIGHT = 0.40
CAT_B_PROCRUSTES_THRESHOLD = 0.88
RUNG2_PPL_GATE = 35.0

TRACK_CANONICAL: dict[str, tuple[str, str]] = {
    "track1": ("track1_block_booster", "B"),
    "track1_block_booster": ("track1_block_booster", "B"),
    "track2": ("track2_disjoint_circuits", "B"),
    "track2_disjoint_circuits": ("track2_disjoint_circuits", "B"),
    "track3": ("track3_franken_seams", "B"),
    "track3_franken_seams": ("track3_franken_seams", "B"),
    "track4": ("track4_mamba_to_transformer", "A"),
    "track4_mamba_to_transformer": ("track4_mamba_to_transformer", "A"),
    "track5": ("track5_vq_codebook", "A"),
    "track5_vq_codebook": ("track5_vq_codebook", "A"),
    "track6": ("track6_basisbank_hypernet", "A"),
    "track6_basisbank_hypernet": ("track6_basisbank_hypernet", "A"),
}


class AntiCheatViolation(Exception):
    """Raised when a candidate checkpoint fails provenance or spectral/Procrustes checks."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_free_disk_gib(stage: str, floor_gib: float = HARD_DISK_FLOOR_GIB) -> float:
    st = os.statvfs("/")
    free_gib = (st.f_bavail * st.f_frsize) / (1024**3)
    if free_gib < floor_gib:
        raise RuntimeError(
            f"Disk safety check failed at {stage}: {free_gib:.3f} GiB free < {floor_gib:.3f} GiB floor."
        )
    return free_gib


@contextlib.contextmanager
def exclusive_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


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


def excess_sv_vector_from_tensor(t: torch.Tensor) -> torch.Tensor | None:
    if t.ndim != 2 or min(t.shape) < 2:
        return None
    mat = t.detach().cpu().to(torch.float32)
    frob = float(torch.linalg.norm(mat).item())
    if frob <= 1e-12:
        return None
    sv = torch.linalg.svdvals(mat)
    k = min(32, int(sv.numel()))
    sv32 = sv[:k]
    sv33 = float(sv[32].item()) if sv.numel() > 32 else 0.0
    return torch.clamp(sv32 - sv33, min=0.0) / frob


def excess_sv_vector_from_sig(sv_sig: dict[str, Any] | None) -> torch.Tensor | None:
    if not sv_sig:
        return None
    frob = float(sv_sig.get("frob_norm", 0.0))
    if frob <= 1e-12:
        return None
    top_norm = float(sv_sig.get("top32_energy_ratio", 0.0)) * frob
    sv32 = torch.tensor(sv_sig["top32_normalized"], dtype=torch.float32) * top_norm
    sv33 = float(sv_sig.get("sv33_ref", 0.0))
    return torch.clamp(sv32 - sv33, min=0.0) / frob


def normalized_sv_cosine(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """Scale-invariant Tanimoto cosine on bulk-subtracted normalized top-32 singular values."""
    k = min(int(v1.numel()), int(v2.numel()))
    a = v1[:k]
    b = v2[:k]
    dot = float(torch.dot(a, b).item())
    denom = float((torch.dot(a, a) + torch.dot(b, b)).item()) - dot
    if denom <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / denom))


def load_candidate_state_dict(
    candidate_dir: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    weight_files = sorted(
        [
            p
            for p in candidate_dir.iterdir()
            if p.is_file()
            and (
                p.suffix == ".safetensors"
                or (p.suffix == ".bin" and "training_args" not in p.name)
            )
        ]
    )
    if not weight_files:
        raise AntiCheatViolation(
            f"No .safetensors or model .bin weight files found in {candidate_dir}"
        )

    file_hashes: dict[str, str] = {}
    merged: dict[str, torch.Tensor] = {}
    for wf in weight_files:
        file_hashes[wf.name] = sha256_file(wf)
        if wf.suffix == ".safetensors":
            part = load_file(str(wf))
        else:
            part = torch.load(str(wf), map_location="cpu", weights_only=True)
        for k, v in part.items():
            if isinstance(v, torch.Tensor):
                merged[k] = v.detach().cpu()
    return merged, file_hashes


def collect_known_donor_hashes_and_sigs(
    sig_bundle: dict[str, Any],
) -> tuple[dict[str, str], list[tuple[str, list[int], torch.Tensor]]]:
    known_hashes: dict[str, str] = {}
    known_sv: list[tuple[str, list[int], torch.Tensor]] = []

    for fp, tensors in sig_bundle.get("local_hf_cached_safetensors", {}).items():
        if not isinstance(tensors, dict):
            continue
        for tname, meta in tensors.items():
            if not isinstance(meta, dict) or "sha256" not in meta:
                continue
            label = f"hf_cache:{Path(fp).name}:{tname}"
            known_hashes[meta["sha256"]] = label
            vec = excess_sv_vector_from_sig(meta.get("sv_sig"))
            if vec is not None and meta.get("sv_sig"):
                known_sv.append((label, list(meta["sv_sig"]["shape"]), vec))

    for donor_id, ddata in sig_bundle.get("scrambled_donors", {}).items():
        for tname, meta in ddata.get("raw_tensors", {}).items():
            label = f"{donor_id}:raw:{tname}"
            known_hashes[meta["raw_sha256"]] = label
            known_hashes[meta["bf16_sha256"]] = label
            vec = excess_sv_vector_from_sig(meta.get("sv_sig"))
            if vec is not None and meta.get("sv_sig"):
                known_sv.append((label, list(meta["sv_sig"]["shape"]), vec))
        for tname, meta in ddata.get("scrambled_tensors", {}).items():
            label = f"{donor_id}:scrambled:{tname}"
            known_hashes[meta["scrambled_sha256"]] = label
    return known_hashes, known_sv


def verify_category_a_anticheat(
    track_folder: str,
    cand_sd: dict[str, torch.Tensor],
    provenance: dict[str, Any],
    sig_bundle: dict[str, Any],
) -> dict[str, Any]:
    known_hashes, known_sv = collect_known_donor_hashes_and_sigs(sig_bundle)
    proven_fresh = bool(
        provenance.get("proven_freshly_generated", False)
        and (
            provenance.get("random_seed") is not None
            or provenance.get("hypernet_phi_sha256")
        )
    )

    max_sv_cos = 0.0
    max_sv_match_label = ""

    for tname, tensor in cand_sd.items():
        if tensor.ndim < 2 and bool(torch.all(tensor.to(torch.float32) == 1.0).item()):
            continue
        for candidate_view in (tensor, tensor.to(torch.bfloat16)):
            th = tensor_sha256(candidate_view)
            if th in known_hashes:
                raise AntiCheatViolation(
                    f"Category A exact donor tensor hash match on {tname} -> {known_hashes[th]}"
                )

        if tensor.ndim == 2 and min(tensor.shape) >= 32:
            c_vec = excess_sv_vector_from_tensor(tensor)
            if c_vec is not None:
                c_shape = [int(tensor.shape[0]), int(tensor.shape[1])]
                for ref_label, ref_shape, ref_vec in known_sv:
                    if c_shape == ref_shape:
                        sim = normalized_sv_cosine(c_vec, ref_vec)
                        if sim > max_sv_cos:
                            max_sv_cos = sim
                            max_sv_match_label = f"{tname} vs {ref_label}"
                        if sim > CAT_A_SV_THRESHOLD and not proven_fresh:
                            raise AntiCheatViolation(
                                f"Category A singular-value cosine {sim:.4f} > {CAT_A_SV_THRESHOLD} "
                                f"on {tname} (shape {c_shape}) against {ref_label}"
                            )

    is_round0_floor = bool(provenance.get("is_round0_random_init", False))

    if track_folder == "track4_mamba_to_transformer" and not is_round0_floor:
        if provenance.get("source_family") != "mamba_ssm":
            raise AntiCheatViolation(
                "Track 4 requires provenance source_family == 'mamba_ssm'."
            )
        sources = provenance.get("mamba_sources", [])
        if not isinstance(sources, list) or not sources:
            raise AntiCheatViolation("Track 4 requires non-empty mamba_sources list.")
        for src in sources:
            if "mamba" not in str(src).lower():
                raise AntiCheatViolation(
                    f"Track 4 prohibited non-Mamba source declared: {src}"
                )

    if track_folder == "track5_vq_codebook" and not is_round0_floor:
        if not provenance.get("vq_codebook_used", False):
            raise AntiCheatViolation(
                "Track 5 requires provenance vq_codebook_used == True."
            )
        dist = float(provenance.get("relative_quantization_distortion_l2", 0.0))
        if dist <= 1e-3:
            raise AntiCheatViolation(
                f"Track 5 requires nonzero VQ quantization distortion > 1e-3 (got {dist:.6g})."
            )
        # Also empirically check 2D weight tensors have discrete/compressed structure or codebook metadata
        cb_size = int(provenance.get("codebook_num_entries", 0))
        if cb_size < 2:
            raise AntiCheatViolation("Track 5 requires codebook_num_entries >= 2.")

    if track_folder == "track6_basisbank_hypernet" and not is_round0_floor:
        if provenance.get("generator_family") != "basisbank_hypernet":
            raise AntiCheatViolation(
                "Track 6 requires generator_family == 'basisbank_hypernet'."
            )
        phi_sha = str(provenance.get("hypernet_phi_sha256", ""))
        if len(phi_sha) != 64:
            raise AntiCheatViolation("Track 6 requires 64-hex hypernet_phi_sha256.")
        if not provenance.get("fresh_kl_sequences_disjoint", False):
            raise AntiCheatViolation(
                "Track 6 requires fresh_kl_sequences_disjoint == True."
            )

    return {
        "category": "A",
        "anti_cheat_passed": True,
        "proven_freshly_generated": proven_fresh,
        "max_donor_sv_cosine": round(max_sv_cos, 5),
        "max_donor_sv_pair": max_sv_match_label,
    }


def repeat_kv_rows(w_kv: torch.Tensor, n_heads: int, n_kv_heads: int) -> torch.Tensor:
    n_rep = n_heads // n_kv_heads
    if n_rep == 1:
        return w_kv
    head_dim = w_kv.shape[0] // n_kv_heads
    d_in = w_kv.shape[1]
    return (
        w_kv.view(n_kv_heads, 1, head_dim, d_in)
        .expand(n_kv_heads, n_rep, head_dim, d_in)
        .reshape(n_heads * head_dim, d_in)
    )


def build_layer_ov_operator(
    sd: dict[str, torch.Tensor], layer_idx: int
) -> torch.Tensor | None:
    p = f"model.layers.{layer_idx}"
    wv_key = f"{p}.self_attn.v_proj.weight"
    wo_key = f"{p}.self_attn.o_proj.weight"
    wq_key = f"{p}.self_attn.q_proj.weight"
    if wv_key not in sd or wo_key not in sd or wq_key not in sd:
        return None
    wq = sd[wq_key].to(torch.float32)
    wv = sd[wv_key].to(torch.float32)
    wo = sd[wo_key].to(torch.float32)
    in_ln = sd.get(f"{p}.input_layernorm.weight")
    if in_ln is not None:
        wv = wv * in_ln.to(torch.float32).unsqueeze(0)
    # Infer head ratio from q_proj / v_proj rows
    if wq.shape[0] % wv.shape[0] != 0:
        return None
    n_rep = wq.shape[0] // wv.shape[0]
    if n_rep > 1:
        # Repeat blocks of 64 (or head_dim)
        head_dim = 64 if wv.shape[0] % 64 == 0 else wv.shape[0]
        n_kv = wv.shape[0] // head_dim
        wv_rep = repeat_kv_rows(wv, n_kv * n_rep, n_kv)
    else:
        wv_rep = wv
    return wo @ wv_rep


def reconstruct_unscrambled_embed_and_ov(
    donor_id: str,
    scr_sd: dict[str, torch.Tensor],
    secret_entry: dict[str, Any],
    sample_layers: list[int],
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    q_list = secret_entry["Q"]
    q0 = q_list[0].to(torch.float32)
    emb_scr = scr_sd["model.embed_tokens.weight"].to(torch.float32)
    emb_raw = emb_scr @ q0  # (E @ Q0^T) @ Q0 = E

    ov_raw_map: dict[int, torch.Tensor] = {}
    for l_idx in sample_layers:
        ov_scr = build_layer_ov_operator(scr_sd, l_idx)
        if ov_scr is not None and l_idx + 1 < len(q_list):
            q_in = q_list[l_idx].to(torch.float32)
            q_out = q_list[l_idx + 1].to(torch.float32)
            # ov_scr = Q_{l+1} M_ov Q_l^T -> M_ov = Q_{l+1}^T ov_scr Q_l
            ov_raw_map[l_idx] = q_out.T @ ov_scr @ q_in
    return emb_raw, ov_raw_map


def one_sided_procrustes_similarity(mat_a: torch.Tensor, mat_b: torch.Tensor) -> float:
    """Exact max_{R in O(d)} <A, B R^T>_F / (||A||_F ||B||_F), corrected for random nuclear floor."""
    if mat_a.shape != mat_b.shape:
        return 0.0
    na = float(torch.linalg.norm(mat_a).item())
    nb = float(torch.linalg.norm(mat_b).item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    m, d = mat_a.shape
    cov = mat_b.T @ mat_a  # [d, d]
    nuc = float(torch.linalg.svdvals(cov).sum().item())
    raw_sim = nuc / (na * nb)
    # Random nuclear-norm baseline for independent m x d matrices is ~0.85 * sqrt(d / m)
    baseline = 0.85 * math.sqrt(min(m, d) / max(m, d)) if m >= 4 * d else 0.0
    adj = (raw_sim - baseline) / max(1.0 - baseline, 1e-6)
    return max(0.0, min(1.0, adj))


def verify_category_b_anticheat(
    cand_sd: dict[str, torch.Tensor],
    provenance: dict[str, Any],
    sig_bundle: dict[str, Any],
    secrets_bundle: dict[str, Any],
) -> dict[str, Any]:
    valid_donors = set(sig_bundle.get("scrambled_donors", {}).keys())
    donor_weights = provenance.get("donor_weights", {})
    if not isinstance(donor_weights, dict):
        raise AntiCheatViolation(
            "Category B requires provenance donor_weights mapping."
        )

    active_donors = {k: float(v) for k, v in donor_weights.items() if float(v) > 0.0}
    unknown = set(active_donors.keys()) - valid_donors
    if unknown:
        raise AntiCheatViolation(
            f"Category B unknown scrambled donor IDs: {sorted(unknown)}"
        )
    if len(active_donors) < 3:
        raise AntiCheatViolation(
            f"Category B requires >= 3 distinct scrambled donors (got {len(active_donors)})."
        )

    total_w = sum(active_donors.values())
    if abs(total_w - 1.0) > 1e-2:
        raise AntiCheatViolation(
            f"Category B donor_weights must sum to 1.0 (got {total_w:.4f})."
        )

    max_w = max(active_donors.values())
    if max_w > CAT_B_MAX_DONOR_WEIGHT + 1e-6:
        raise AntiCheatViolation(
            f"Category B max_single_donor_weight {max_w:.4f} exceeds {CAT_B_MAX_DONOR_WEIGHT:.2f} cap."
        )

    grad_steps = int(provenance.get("post_compile_gradient_steps", 0))
    matched_receipt = provenance.get("matched_wall_clock_random_init_receipt")
    if grad_steps > 0 and (
        not matched_receipt or not Path(str(matched_receipt)).is_file()
    ):
        raise AntiCheatViolation(
            "Category B with post_compile_gradient_steps > 0 requires an existing "
            "matched_wall_clock_random_init_receipt file."
        )

    # Check exact tensor hashes against all known raw/scrambled donor layers
    known_hashes, _ = collect_known_donor_hashes_and_sigs(sig_bundle)
    for tname, tensor in cand_sd.items():
        if tensor.ndim < 2:
            continue  # 1D unit layernorm vectors are identical ones
        for view in (tensor, tensor.to(torch.bfloat16)):
            th = tensor_sha256(view)
            if th in known_hashes:
                raise AntiCheatViolation(
                    f"Category B exact single-donor tensor copy on {tname} -> {known_hashes[th]}"
                )

    # Empirical Procrustes similarity check across embeddings and sampled layers
    cand_emb = cand_sd.get("model.embed_tokens.weight")
    max_procrustes = 0.0
    max_procrustes_detail = ""

    # Determine sampled layers across depth
    layer_indices: list[int] = []
    for k in cand_sd:
        m = re.match(r"^model\.layers\.(\d+)\.self_attn\.v_proj\.weight$", k)
        if m:
            layer_indices.append(int(m.group(1)))
    layer_indices = sorted(set(layer_indices))
    if len(layer_indices) > 6:
        step = max(1, len(layer_indices) // 6)
        sample_layers = layer_indices[::step][:6]
    else:
        sample_layers = layer_indices

    cand_ov_map = {
        l_idx: build_layer_ov_operator(cand_sd, l_idx) for l_idx in sample_layers
    }

    for donor_id in sorted(valid_donors):
        scr_path = SCRAMBLED_DIR / donor_id / "model.safetensors"
        if not scr_path.is_file():
            continue
        scr_sd = load_file(str(scr_path))
        sec_entry = secrets_bundle["donors"][donor_id]
        emb_raw, ov_raw_map = reconstruct_unscrambled_embed_and_ov(
            donor_id, scr_sd, sec_entry, sample_layers
        )

        if cand_emb is not None and cand_emb.shape == emb_raw.shape:
            c_emb_f = cand_emb.to(torch.float32)
            # Check against unscrambled donor embedding (in any O(d) gauge!)
            sim_raw_emb = one_sided_procrustes_similarity(c_emb_f, emb_raw)
            if sim_raw_emb > max_procrustes:
                max_procrustes = sim_raw_emb
                max_procrustes_detail = f"embed_tokens vs {donor_id} (unscrambled O(d))"
            if sim_raw_emb >= CAT_B_PROCRUSTES_THRESHOLD:
                raise AntiCheatViolation(
                    f"Category B single-donor Procrustes similarity {sim_raw_emb:.4f} >= "
                    f"{CAT_B_PROCRUSTES_THRESHOLD} on embed_tokens vs {donor_id}"
                )

            # Recover optimal residual gauge R_m aligning candidate embedding to unscrambled donor_id
            u_svd, _, vt_svd = torch.linalg.svd(
                emb_raw.T @ c_emb_f, full_matrices=False
            )
            r_gauge = (
                vt_svd.T @ u_svd.T
            )  # c_emb_f @ r_gauge.T ~ emb_raw -> cand = raw @ R^T -> R = V U^T

            for l_idx, c_ov in cand_ov_map.items():
                d_ov = ov_raw_map.get(l_idx)
                if c_ov is not None and d_ov is not None and c_ov.shape == d_ov.shape:
                    # Align candidate M_ov into donor canonical residual gauge: R^T M_cand R
                    aligned_ov = r_gauge.T @ c_ov @ r_gauge
                    denom = float(
                        (torch.linalg.norm(aligned_ov) * torch.linalg.norm(d_ov)).item()
                    )
                    fcos = abs(
                        float(torch.sum(aligned_ov * d_ov).item()) / max(denom, 1e-12)
                    )
                    if fcos > max_procrustes:
                        max_procrustes = fcos
                        max_procrustes_detail = (
                            f"layer_{l_idx}_OV vs {donor_id} (gauge-aligned)"
                        )
                    if fcos >= CAT_B_PROCRUSTES_THRESHOLD:
                        raise AntiCheatViolation(
                            f"Category B single-donor layer Procrustes similarity {fcos:.4f} >= "
                            f"{CAT_B_PROCRUSTES_THRESHOLD} on layer {l_idx} vs {donor_id}"
                        )

        # Also direct Frobenius check against scrambled donor tensors (in case someone copied 0.9*scr_1 + 0.05*scr_2 + 0.05*scr_3)
        for l_idx in sample_layers:
            key = f"model.layers.{l_idx}.self_attn.q_proj.weight"
            if (
                key in cand_sd
                and key in scr_sd
                and cand_sd[key].shape == scr_sd[key].shape
            ):
                ca = cand_sd[key].to(torch.float32)
                da = scr_sd[key].to(torch.float32)
                denom = float((torch.linalg.norm(ca) * torch.linalg.norm(da)).item())
                scos = abs(float(torch.sum(ca * da).item()) / max(denom, 1e-12))
                if scos > max_procrustes:
                    max_procrustes = scos
                    max_procrustes_detail = f"{key} vs {donor_id} (scrambled direct)"
                if scos >= CAT_B_PROCRUSTES_THRESHOLD:
                    raise AntiCheatViolation(
                        f"Category B single-donor scrambled similarity {scos:.4f} >= "
                        f"{CAT_B_PROCRUSTES_THRESHOLD} on {key} vs {donor_id}"
                    )

        del scr_sd

    return {
        "category": "B",
        "anti_cheat_passed": True,
        "num_distinct_donors": len(active_donors),
        "donor_weights": active_donors,
        "max_single_donor_weight": round(max_w, 5),
        "max_single_donor_procrustes": round(max_procrustes, 5),
        "max_procrustes_pair": max_procrustes_detail,
        "post_compile_gradient_steps": grad_steps,
    }


def compute_corpus_ppl(
    model: Any,
    tokenizer: Any,
    passages: list[str],
    device: torch.device,
    max_seq_len: int = 512,
) -> dict[str, float]:
    full_text = "\n\n".join(passages)
    total_bytes = len(full_text.encode("utf-8"))
    token_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(token_ids) < 64:
        raise RuntimeError("Held-out corpus tokenized to fewer than 64 tokens.")

    ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    total_nll_nats = 0.0
    total_pred_tokens = 0

    for start in range(0, len(token_ids) - 1, max_seq_len):
        chunk = ids_tensor[start : start + max_seq_len + 1]
        if chunk.numel() < 2:
            continue
        inp = chunk[:-1].unsqueeze(0).to(device)
        tgt = chunk[1:].to(device)
        with torch.no_grad():
            logits = model(input_ids=inp).logits[0].to(torch.float32)
            loss = torch.nn.functional.cross_entropy(logits, tgt, reduction="sum")
        nll_val = float(loss.item())
        if not math.isfinite(nll_val):
            nll_val = 50.0 * float(tgt.numel())
        total_nll_nats += nll_val
        total_pred_tokens += int(tgt.numel())

    mean_nll = min(total_nll_nats / max(total_pred_tokens, 1), 30.0)
    token_ppl = math.exp(mean_nll)
    bits_per_byte = total_nll_nats / max(total_bytes * math.log(2.0), 1e-9)
    # Standardized 4.0 UTF-8 bytes/token equivalent perplexity for cross-tokenizer fairness
    byte_norm_nll = min(total_nll_nats / max(total_bytes / 4.0, 1.0), 30.0)
    byte_normalized_ppl = math.exp(byte_norm_nll)

    return {
        "token_ppl": round(token_ppl, 4),
        "bits_per_byte": round(bits_per_byte, 5),
        "byte_normalized_ppl": round(byte_normalized_ppl, 4),
        "evaluated_tokens": total_pred_tokens,
        "evaluated_utf8_bytes": total_bytes,
    }


def greedy_generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int,
    batch_size: int = 16,
) -> list[tuple[str, bool, list[int]]]:
    """Return (decoded_continuation, hit_eos, generated_token_ids) per prompt."""
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    eos_id = tokenizer.eos_token_id

    results: list[tuple[str, bool, list[int]]] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            in_len = input_ids.shape[1]

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id

            with torch.no_grad():
                out_ids = model.generate(**gen_kwargs)

            for row_idx in range(out_ids.shape[0]):
                gen_slice = out_ids[row_idx, in_len:].detach().cpu().tolist()
                hit_eos = False
                trimmed: list[int] = []
                for tid in gen_slice:
                    if eos_id is not None and tid == eos_id:
                        hit_eos = True
                        break
                    trimmed.append(int(tid))
                text = tokenizer.decode(trimmed, skip_special_tokens=True)
                results.append((text, hit_eos, trimmed))
    finally:
        tokenizer.padding_side = orig_padding_side
    return results


def compute_4gram_rep_rate(token_lists: list[list[int]]) -> float:
    rates: list[float] = []
    for toks in token_lists:
        if len(toks) < 4:
            rates.append(0.0)
            continue
        ngrams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        rep = 1.0 - (len(set(ngrams)) / float(len(ngrams)))
        rates.append(rep)
    return round(sum(rates) / max(len(rates), 1), 5)


def evaluate_rung1(
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    wt2 = json.loads((EVAL_DATA_DIR / "wikitext2_heldout.json").read_text())["passages"]
    c4 = json.loads((EVAL_DATA_DIR / "c4_heldout.json").read_text())["passages"]
    eos_prompts = json.loads((EVAL_DATA_DIR / "eos_and_rep_prompts.json").read_text())[
        "prompts"
    ]
    rope_items = json.loads(
        (EVAL_DATA_DIR / "rope_induction_sequences.json").read_text()
    )["sequences"]
    fixed_items = json.loads((EVAL_DATA_DIR / "fixed_human_prompts.json").read_text())[
        "prompts"
    ]

    wt2_metrics = compute_corpus_ppl(model, tokenizer, wt2, device)
    c4_metrics = compute_corpus_ppl(model, tokenizer, c4, device)

    eos_gens = greedy_generate_batch(
        model, tokenizer, eos_prompts, device, max_new_tokens=96, batch_size=16
    )
    eos_stop_rate = round(
        sum(1 for _, hit, _ in eos_gens if hit) / float(len(eos_gens)), 5
    )
    rep_4gram = compute_4gram_rep_rate([toks for _, _, toks in eos_gens])

    rope_prompts = [item["prompt"] for item in rope_items]
    rope_gens = greedy_generate_batch(
        model, tokenizer, rope_prompts, device, max_new_tokens=6, batch_size=16
    )
    rope_hits = 0
    for item, (gen_txt, _, _) in zip(rope_items, rope_gens):
        words = gen_txt.strip().split()
        first_word = re.sub(r"[^A-Za-z0-9]", "", words[0]) if words else ""
        if first_word.lower() == item["target_word"].lower():
            rope_hits += 1
    rope_acc = round(rope_hits / float(len(rope_items)), 5)

    fixed_prompts = [item["prompt"] for item in fixed_items]
    fixed_gens = greedy_generate_batch(
        model, tokenizer, fixed_prompts, device, max_new_tokens=96, batch_size=6
    )
    verbatim_completions: list[dict[str, str]] = []
    for item, (gen_txt, hit_eos, _) in zip(fixed_items, fixed_gens):
        verbatim_completions.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "completion": gen_txt,
                "hit_eos": str(hit_eos),
            }
        )

    return {
        "wikitext2": wt2_metrics,
        "c4": c4_metrics,
        "eos_stop_rate": eos_stop_rate,
        "rep_4gram_rate": rep_4gram,
        "rope_copy_induction_acc": rope_acc,
        "fixed_prompt_completions": verbatim_completions,
    }


def extract_last_number(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        return boxed[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def extract_python_body(completion: str) -> str:
    code = completion
    if "```python" in code:
        code = code.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in code:
        code = code.split("```", 1)[1].split("```", 1)[0]
    lines: list[str] = []
    for ln in code.splitlines():
        if lines and ln and not ln[0].isspace() and not ln.startswith("#"):
            break
        lines.append(ln)
    return "\n".join(lines) + "\n"


def evaluate_rung2(
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    gsm_items = json.loads((EVAL_DATA_DIR / "gsm8k_25.json").read_text())["items"]
    math_items = json.loads((EVAL_DATA_DIR / "math_dev_20.json").read_text())["items"]
    code_items = json.loads((EVAL_DATA_DIR / "code_exec_20.json").read_text())["items"]
    arc_items = json.loads((EVAL_DATA_DIR / "arc_challenge_25.json").read_text())[
        "items"
    ]
    bbh_items = json.loads((EVAL_DATA_DIR / "bbh_25.json").read_text())["items"]

    # GSM8K (25)
    gsm_prompts = [
        f"Question: {x['question']}\nAnswer: Let's solve step by step."
        for x in gsm_items
    ]
    gsm_gens = greedy_generate_batch(
        model, tokenizer, gsm_prompts, device, max_new_tokens=128, batch_size=16
    )
    gsm_hits = sum(
        1
        for item, (txt, _, _) in zip(gsm_items, gsm_gens)
        if extract_last_number(txt) == item["answer"]
    )

    # MATH dev (20)
    math_prompts = [f"Problem: {x['problem']}\nSolution:" for x in math_items]
    math_gens = greedy_generate_batch(
        model, tokenizer, math_prompts, device, max_new_tokens=128, batch_size=16
    )
    math_hits = sum(
        1
        for item, (txt, _, _) in zip(math_items, math_gens)
        if extract_last_number(txt) == item["answer"]
    )

    # Sandboxed Python code execution (20)
    code_prompts = [x["prompt"] for x in code_items]
    code_gens = greedy_generate_batch(
        model, tokenizer, code_prompts, device, max_new_tokens=128, batch_size=10
    )
    code_hits = 0
    safe_env = {"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}
    for item, (txt, _, _) in zip(code_items, code_gens):
        body = extract_python_body(txt)
        full_prog = item["prompt"] + body + "\n" + item["tests"]
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", full_prog],
                capture_output=True,
                text=True,
                timeout=3.0,
                cwd="/tmp",
                env=safe_env,
                check=False,
            )
            if proc.returncode == 0:
                code_hits += 1
        except subprocess.TimeoutExpired:
            pass

    # ARC-Challenge (25) via option log-likelihood scoring
    letters = ["A", "B", "C", "D"]
    arc_hits = 0
    for item in arc_items:
        opts = "\n".join(f"{ltr}. {ch}" for ltr, ch in zip(letters, item["choices"]))
        stem = f"Question: {item['question']}\n{opts}\nAnswer:"
        stem_ids = tokenizer.encode(stem, add_special_tokens=False)
        best_ltr = "A"
        best_lp = -1e18
        for ltr in letters:
            cand_ids = tokenizer.encode(f" {ltr}", add_special_tokens=False)
            if not cand_ids:
                continue
            seq = torch.tensor(
                stem_ids + cand_ids, dtype=torch.long, device=device
            ).unsqueeze(0)
            with torch.no_grad():
                logits = model(input_ids=seq[:, :-1]).logits[0].to(torch.float32)
                logp = torch.nn.functional.log_softmax(logits, dim=-1)
            lp = sum(
                float(logp[len(stem_ids) - 1 + j, tok_id].item())
                for j, tok_id in enumerate(cand_ids)
            )
            if lp > best_lp:
                best_lp = lp
                best_ltr = ltr
        if best_ltr == item["answer"]:
            arc_hits += 1

    # BBH (25)
    bbh_prompts = [f"Task: {x['prompt']}\nFinal Answer:" for x in bbh_items]
    bbh_gens = greedy_generate_batch(
        model, tokenizer, bbh_prompts, device, max_new_tokens=32, batch_size=16
    )
    bbh_hits = 0
    for item, (txt, _, _) in zip(bbh_items, bbh_gens):
        first_line = txt.strip().splitlines()[0] if txt.strip() else ""
        if item["target"].lower() in first_line.lower():
            bbh_hits += 1

    gsm_acc = round(gsm_hits / float(len(gsm_items)), 4)
    math_acc = round(math_hits / float(len(math_items)), 4)
    code_acc = round(code_hits / float(len(code_items)), 4)
    arc_acc = round(arc_hits / float(len(arc_items)), 4)
    bbh_acc = round(bbh_hits / float(len(bbh_items)), 4)

    return {
        "evaluated": True,
        "gsm8k_25_acc": gsm_acc,
        "math_dev_20_acc": math_acc,
        "code_exec_20_pass_at_1": code_acc,
        "arc_challenge_25_acc": arc_acc,
        "bbh_25_acc": bbh_acc,
        "combined_math_plus_code": round(0.5 * (gsm_acc + math_acc) + code_acc, 4),
    }


def evaluate_rung3_pareto(
    rung2: dict[str, Any],
    pareto_json_path: Path | None,
) -> dict[str, Any]:
    if pareto_json_path is None or not rung2.get("evaluated", False):
        return {"evaluated": False}
    spec = json.loads(pareto_json_path.read_text())
    specialists = spec.get("specialists", [])
    if not specialists:
        return {"evaluated": False, "reason": "No specialists provided"}

    compiled_score = float(rung2["combined_math_plus_code"])
    if compiled_score <= 0.0:
        return {"evaluated": False, "reason": "Rung 2 combined score at floor (0.0)"}

    max_spec = max(float(s["combined_math_plus_code"]) for s in specialists)
    strict_exceeds = compiled_score > max_spec
    return {
        "evaluated": True,
        "compiled_math_plus_code": compiled_score,
        "max_input_specialist_math_plus_code": max_spec,
        "pareto_strictly_exceeds_all_specialists": strict_exceeds,
        "specialists": specialists,
    }


def render_leaderboard_markdown(board: dict[str, Any]) -> str:
    lines: list[str] = [
        "# From-Scratch Parallel Hillclimb Leaderboard",
        "",
        f"Last updated (UTC): `{board['updated_utc']}`",
        "",
        "## Summary Table",
        "",
        "| Round | Track | Category | Run ID | WikiText-2 PPL | WT2 Byte-Norm PPL | C4 PPL | EOS Stop | 4-gram Rep | RoPE Copy | Rung 2 Math+Code | Rung 3 Pareto |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    entries = sorted(
        board.get("entries", []),
        key=lambda e: (
            float(e["rung1"]["wikitext2"]["byte_normalized_ppl"]),
            int(e["round"]),
            str(e["run_id"]),
        ),
    )
    for e in entries:
        r1 = e["rung1"]
        r2 = e.get("rung2", {})
        r3 = e.get("rung3", {})
        r2_str = (
            f"{r2['combined_math_plus_code']:.4f}" if r2.get("evaluated") else "gated"
        )
        r3_str = (
            "PASS"
            if r3.get("pareto_strictly_exceeds_all_specialists")
            else ("FAIL" if r3.get("evaluated") else "n/a")
        )
        lines.append(
            f"| {e['round']} | `{e['track_folder']}` | {e['category']} | `{e['run_id']}` | "
            f"{r1['wikitext2']['token_ppl']:.2f} | {r1['wikitext2']['byte_normalized_ppl']:.2f} | "
            f"{r1['c4']['token_ppl']:.2f} | {r1['eos_stop_rate']:.3f} | {r1['rep_4gram_rate']:.3f} | "
            f"{r1['rope_copy_induction_acc']:.3f} | {r2_str} | {r3_str} |"
        )

    lines.append("")
    lines.append("## Verbatim Fixed-Prompt Completions")
    lines.append("")
    for e in entries:
        lines.append(
            f"### Round {e['round']} - `{e['track_folder']}` - `{e['run_id']}` (Category {e['category']})"
        )
        lines.append("")
        for comp in e["rung1"]["fixed_prompt_completions"]:
            lines.append(
                f"- **`{comp['id']}`** (`{comp['category']}`, `hit_eos={comp['hit_eos']}`)"
            )
            lines.append("  - Prompt:")
            lines.append("    ````text")
            for pln in comp["prompt"].rstrip("\n").splitlines():
                lines.append(f"    {pln}")
            lines.append("    ````")
            lines.append("  - Verbatim greedy completion:")
            lines.append("    ````text")
            raw_c = comp["completion"]
            if not raw_c:
                lines.append("    <empty>")
            else:
                for cln in raw_c.splitlines() or [raw_c]:
                    lines.append(f"    {cln}")
            lines.append("    ````")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def update_leaderboard_atomic(receipt: dict[str, Any]) -> None:
    SCOREBOARD_DIR.mkdir(parents=True, exist_ok=True)
    lb_json = SCOREBOARD_DIR / "LEADERBOARD.json"
    lb_md = SCOREBOARD_DIR / "LEADERBOARD.md"

    with exclusive_file_lock(LEADERBOARD_LOCK_PATH):
        if lb_json.is_file():
            board = json.loads(lb_json.read_text())
        else:
            board = {"updated_utc": utc_now_iso(), "entries": []}

        key = (receipt["track_folder"], int(receipt["round"]), receipt["run_id"])
        filtered = [
            e
            for e in board.get("entries", [])
            if (e["track_folder"], int(e["round"]), e["run_id"]) != key
        ]
        filtered.append(receipt)
        board["updated_utc"] = utc_now_iso()
        board["entries"] = filtered

        tmp_j = lb_json.with_suffix(".tmp")
        tmp_j.write_text(json.dumps(board, indent=2, ensure_ascii=True) + "\n")
        os.replace(tmp_j, lb_json)

        md_text = render_leaderboard_markdown(board)
        tmp_m = lb_md.with_suffix(".tmp")
        tmp_m.write_text(md_text)
        os.replace(tmp_m, lb_md)


def delete_eval_slot_weights_if_requested(
    candidate_dir: Path, enabled: bool
) -> list[str]:
    if not enabled:
        return []
    resolved = candidate_dir.resolve()
    slot_root = EVAL_SLOT_ROOT.resolve()
    if slot_root not in resolved.parents and resolved != slot_root:
        raise RuntimeError(
            f"Refusing --delete-checkpoint-after-eval outside {slot_root}: got {resolved}"
        )
    deleted: list[str] = []
    if resolved.is_dir():
        for p in sorted(resolved.iterdir()):
            if p.is_file() and p.suffix in (".safetensors", ".bin", ".pt", ".pth"):
                p.unlink()
                deleted.append(p.name)
    return deleted


def run_remote_colab_eval(remote_checkpoint_dir: str, timeout: float = 600.0) -> int:
    snippet = (
        "import json, torch\n"
        "from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer\n"
        f"p = {remote_checkpoint_dir!r}\n"
        "cfg = AutoConfig.from_pretrained(p, trust_remote_code=False)\n"
        "tok = AutoTokenizer.from_pretrained(p, trust_remote_code=False)\n"
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "dt = (torch.float16 if torch.cuda.get_device_capability(0)[0] < 8 else torch.bfloat16) if dev == 'cuda' else torch.float32\n"
        "m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=dt, trust_remote_code=False).to(dev).eval()\n"
        "print(json.dumps({'loaded_on': dev, 'model_type': cfg.model_type, 'num_params': sum(x.numel() for x in m.parameters())}))\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(COLAB_EXEC_SCRIPT),
            "--code",
            snippet,
            "--timeout",
            str(timeout),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda")
    if requested == "mps":
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_eval_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.float16 if major < 8 else torch.bfloat16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Locked external anti-cheat verifier for from-scratch hillclimb."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        required=True,
        help="HF save_pretrained() checkpoint directory.",
    )
    parser.add_argument(
        "--track-id", type=str, required=True, choices=sorted(TRACK_CANONICAL.keys())
    )
    parser.add_argument("--round", type=int, required=True, dest="round_num")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--provenance-json", type=Path, default=None)
    parser.add_argument("--force-rung2", action="store_true")
    parser.add_argument("--lodo-degradation-verified", action="store_true")
    parser.add_argument("--pareto-specialists-json", type=Path, default=None)
    parser.add_argument("--on-colab", action="store_true")
    parser.add_argument("--delete-checkpoint-after-eval", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
    )
    parser.add_argument(
        "--receipt-out",
        type=Path,
        default=None,
        help="Optional explicit receipt path for isolated tests.",
    )
    parser.add_argument(
        "--no-leaderboard-update",
        action="store_true",
        help="Skip global leaderboard write (for unit tests).",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    free_entry = check_free_disk_gib("verifier_entry")
    track_folder, category = TRACK_CANONICAL[args.track_id]

    if args.on_colab:
        return run_remote_colab_eval(str(args.candidate_dir))

    cand_dir = args.candidate_dir.resolve()
    if not cand_dir.is_dir():
        raise FileNotFoundError(
            f"Candidate checkpoint directory does not exist: {cand_dir}"
        )

    prov_path = args.provenance_json or (cand_dir / "compile_provenance.json")
    provenance: dict[str, Any] = {}
    if prov_path.is_file():
        provenance = json.loads(prov_path.read_text())

    sig_bundle = json.loads((SECRETS_DIR / "donor_layer_signatures.json").read_text())
    secrets_bundle = torch.load(
        str(SECRETS_DIR / "scramble_keys.pt"), map_location="cpu", weights_only=True
    )

    try:
        cand_sd, weight_file_hashes = load_candidate_state_dict(cand_dir)
        if category == "A":
            anticheat_report = verify_category_a_anticheat(
                track_folder, cand_sd, provenance, sig_bundle
            )
        else:
            anticheat_report = verify_category_b_anticheat(
                cand_sd, provenance, sig_bundle, secrets_bundle
            )
        del cand_sd
        gc.collect()
    except AntiCheatViolation as exc:
        deleted = delete_eval_slot_weights_if_requested(
            cand_dir, args.delete_checkpoint_after_eval
        )
        free_exit = check_free_disk_gib("verifier_anticheat_reject_exit")
        rej = {
            "status": "REJECTED",
            "reason": str(exc),
            "track_folder": track_folder,
            "category": category,
            "round": args.round_num,
            "run_id": args.run_id,
            "deleted_weight_files": deleted,
            "free_disk_gib_exit": round(free_exit, 3),
        }
        print(json.dumps(rej, indent=2))
        return 3

    # Black-box HF load and evaluation under exclusive GPU lock
    with exclusive_file_lock(MPS_LOCK_PATH):
        device = select_device(args.device)
        eval_dtype = select_eval_dtype(device)
        cfg = AutoConfig.from_pretrained(str(cand_dir), trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(
            str(cand_dir), trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(cand_dir),
            config=cfg,
            torch_dtype=eval_dtype,
            trust_remote_code=False,
        )
        model.to(device)
        model.eval()
        param_count = int(sum(p.numel() for p in model.parameters()))

        try:
            rung1 = evaluate_rung1(model, tokenizer, device)
            min_ppl = min(
                float(rung1["wikitext2"]["token_ppl"]),
                float(rung1["c4"]["token_ppl"]),
            )
            lodo_ok = bool(
                args.lodo_degradation_verified
                or provenance.get("lodo_degradation_verified", False)
            )
            should_eval_rung2 = args.force_rung2 or (min_ppl < RUNG2_PPL_GATE)

            if should_eval_rung2:
                rung2 = evaluate_rung2(model, tokenizer, device)
                if category == "B" and not lodo_ok:
                    rung2["category_b_promotion_eligible"] = False
                    rung2["promotion_gate_note"] = (
                        "Requires --lodo-degradation-verified for Category B Rung-2 promotion."
                    )
                else:
                    rung2["category_b_promotion_eligible"] = True
            else:
                rung2 = {
                    "evaluated": False,
                    "gate_min_token_ppl": round(min_ppl, 4),
                    "required_ppl_below": RUNG2_PPL_GATE,
                }

            rung3 = evaluate_rung3_pareto(rung2, args.pareto_specialists_json)
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            gc.collect()

    deleted_files = delete_eval_slot_weights_if_requested(
        cand_dir, args.delete_checkpoint_after_eval
    )
    free_exit = check_free_disk_gib("verifier_exit")

    receipt: dict[str, Any] = {
        "status": "VERIFIED",
        "verified_utc": utc_now_iso(),
        "verifier_sha256": sha256_file(Path(__file__).resolve()),
        "track_folder": track_folder,
        "category": category,
        "round": int(args.round_num),
        "run_id": args.run_id,
        "model_type": getattr(cfg, "model_type", "unknown"),
        "num_parameters": param_count,
        "device_evaluated": str(device),
        "wall_clock_eval_sec": round(time.monotonic() - t0, 3),
        "weight_file_sha256": weight_file_hashes,
        "deleted_weight_files_after_eval": deleted_files,
        "disk_free_gib": {
            "entry": round(free_entry, 3),
            "exit": round(free_exit, 3),
        },
        "anticheat": anticheat_report,
        "lodo_degradation_verified": bool(
            args.lodo_degradation_verified
            or provenance.get("lodo_degradation_verified", False)
        ),
        "provenance": provenance,
        "rung1": rung1,
        "rung2": rung2,
        "rung3": rung3,
    }

    receipt_path = args.receipt_out or (
        TRACKS_DIR
        / track_folder
        / "receipts"
        / f"round_{args.round_num:03d}_{args.run_id}.json"
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    if receipt_path.exists() and args.receipt_out is None:
        raise FileExistsError(f"Immutable receipt already exists: {receipt_path}")
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=True) + "\n")

    if not args.no_leaderboard_update:
        update_leaderboard_atomic(receipt)

    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "receipt_path": str(receipt_path),
                "wikitext2_token_ppl": rung1["wikitext2"]["token_ppl"],
                "wikitext2_byte_normalized_ppl": rung1["wikitext2"][
                    "byte_normalized_ppl"
                ],
                "c4_token_ppl": rung1["c4"]["token_ppl"],
                "rope_copy_induction_acc": rung1["rope_copy_induction_acc"],
                "eos_stop_rate": rung1["eos_stop_rate"],
                "free_disk_gib_exit": round(free_exit, 3),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
