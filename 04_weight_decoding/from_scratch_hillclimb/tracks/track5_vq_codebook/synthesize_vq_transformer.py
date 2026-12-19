#!/usr/bin/env python3
"""Track 5 (Category A): Universal Circuit VQ-Codebook + Extrapolated Target Coordinate Decoder.

Synthesizes a d_target=640, intermediate_size=1792, 10-head, 12-layer causal LlamaForCausalLM
decoded strictly from discrete Vector-Quantized / RoPE-Pair Product-VQ / Fisher-Weighted PVQ /
Residual-PVQ circuit atom codebooks and closed-loop Natural-Gradient LogitBoost readouts.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from conditioning_corpus import build_disjoint_corpus
from vq_codebook import (
    VQMatrixReceipt,
    audit_spectral_novelty_against_donors,
    quantize_matrix_vq,
    summarize_vq_receipts,
)

RUNTIME_ROOT = Path(
    os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb")
)
SCRAMBLED_DIR = RUNTIME_ROOT / "scrambled_donors"
EVAL_SLOT_TRACK5 = RUNTIME_ROOT / "eval_slot" / "track5"
MPS_LOCK_PATH = RUNTIME_ROOT / "mps_gpu.lock"

DONOR_IDS: tuple[str, ...] = (
    "donor_01_smollm_v1_instruct",
    "donor_02_smollm2_base",
    "donor_03_smollm2_step240k",
)


@contextlib.contextmanager
def optional_mps_burst_device():
    """Acquire exclusive mps_gpu.lock around short MPS GPU forward/softmax passes and empty cache on exit."""
    if not torch.backends.mps.is_available():
        yield torch.device("cpu")
        return
    MPS_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = MPS_LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield torch.device("mps")
    finally:
        with contextlib.suppress(RuntimeError):
            torch.mps.empty_cache()
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def _right_svd_via_gram_f64(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (singular_values [d], vt [d, d]) of tall matrix [N, d] in 0.01s via [d, d] eigh(M^T M)."""
    m64 = mat.to(torch.float64)
    gram = m64.T @ m64
    eigvals, eigvecs = torch.linalg.eigh(gram)
    s = eigvals.clamp(min=0.0).sqrt().flip(dims=[0])
    vt = eigvecs.flip(dims=[1]).T.contiguous()
    return s, vt


def _procrustes_align_f64(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Return R in O(d) maximizing <src @ R, tgt>_F."""
    u, _, vt = torch.linalg.svd((src.T @ tgt).to(torch.float64), full_matrices=True)
    return u @ vt


def _skew_orth_rotate_512(x: torch.Tensor) -> torch.Tensor:
    """Apply exact skew-orthogonal J_512 in SO(512): (x1, x2) -> (-x2, x1) so <x J_512, x> == 0 identically!"""
    return torch.cat((-x[..., 256:512], x[..., :256]), dim=-1)


def _extract_bpe_morphology_features(tokenizer: Any, vocab_size: int) -> torch.Tensor:
    """Build 31 deterministic syntactic/morphological token descriptors from decoded BPE strings."""
    feats = torch.zeros((vocab_size, 31), dtype=torch.float32)
    py_kw = {
        "def", "return", "if", "else", "elif", "for", "while", "in", "not", "and", "or",
        "True", "False", "None", "class", "import", "from", "try", "except", "len", "range",
    }
    stop_words = {
        "the", "of", "and", "in", "to", "a", "is", "that", "for", "on", "as", "with",
        "by", "at", "from", "was", "were", "are", "be", "this", "which", "or", "an",
    }

    decoded_tokens = tokenizer.batch_decode(
        [[tid] for tid in range(vocab_size)], clean_up_tokenization_spaces=False
    )
    for tid, s in enumerate(decoded_tokens):
        stripped = s.strip()
        low = stripped.lower()
        n_ch = len(s)

        feats[tid, 0] = 1.0 if s.startswith(" ") else -0.3
        feats[tid, 1] = 1.0 if "\n" in s else 0.0
        feats[tid, 2] = min(n_ch / 10.0, 1.5)
        feats[tid, 3] = 1.0 if (stripped and stripped[0].isupper()) else 0.0
        feats[tid, 4] = 1.0 if (len(stripped) > 1 and stripped.isupper()) else 0.0
        feats[tid, 5] = 1.0 if (stripped and stripped.isalpha()) else 0.0
        is_ascii_num = stripped.isascii() and stripped.isdigit()
        feats[tid, 6] = 1.0 if is_ascii_num else 0.0
        feats[tid, 7] = 1.0 if any(c.isascii() and c.isdigit() for c in stripped) else 0.0
        if is_ascii_num:
            val = min(float(int(stripped)), 1e6)
            feats[tid, 8] = math.log1p(val) / 10.0
            feats[tid, 9] = float(int(stripped) % 10) / 10.0
        feats[tid, 10] = 1.0 if "." in s else 0.0
        feats[tid, 11] = 1.0 if "," in s else 0.0
        feats[tid, 12] = 1.0 if ":" in s else 0.0
        feats[tid, 13] = 1.0 if ";" in s else 0.0
        feats[tid, 14] = 1.0 if ("?" in s or "!" in s) else 0.0
        feats[tid, 15] = 1.0 if any(c in s for c in "()[]{}") else 0.0
        feats[tid, 16] = 1.0 if any(c in s for c in "+-*/=") else 0.0
        feats[tid, 17] = 1.0 if ('"' in s or "'" in s) else 0.0
        feats[tid, 18] = 1.0 if stripped in py_kw else 0.0
        feats[tid, 19] = 1.0 if low in stop_words else 0.0
        feats[tid, 20] = 1.0 if s.startswith("    ") else 0.0
        feats[tid, 21] = 1.0 if tid < 17 else 0.0
        feats[tid, 22] = -math.log((max(tid, 17) + 64.0) / 500.0) * 0.25

        raw_bytes = s.encode("utf-8", errors="ignore")
        for pos, b_val in enumerate(raw_bytes[:10]):
            slot = 23 + ((b_val * 7 + pos * 13) % 8)
            feats[tid, slot] += 0.35 if (pos % 2 == 0) else -0.35

    col_std = feats.std(dim=0, keepdim=True).clamp(min=1e-4)
    feats = (feats / col_std) * 0.28
    return feats


def extract_canonical_pool_basis(
    z_weights: tuple[float, float, float],
    d_sem: int = 512,
) -> dict[str, Any]:
    """Align the 3 scrambled donors into a gauge-canonical 512-dim functional subspace on CPU float64."""
    sds: list[dict[str, torch.Tensor]] = []
    npis: list[dict[str, torch.Tensor]] = []
    embs_raw: list[torch.Tensor] = []
    lms_in_e_gauge: list[torch.Tensor] = []
    u30_list: list[torch.Tensor] = []

    for did in DONOR_IDS:
        sd = load_file(str(SCRAMBLED_DIR / did / "model.safetensors"))
        npi = load_file(str(SCRAMBLED_DIR / did / "neutral_probe_interface.safetensors"))
        e = sd["model.embed_tokens.weight"].to(torch.float64)
        l = sd["lm_head.weight"].to(torch.float64)
        # Fast exact normal equations (E^T E) M = E^T L on [576, 576] (0.02s vs 8s QR lstsq!)
        ete = e.T @ e
        ete.diagonal().add_(1e-6)
        m_el = torch.linalg.solve(ete, e.T @ l)
        u_el, _, vt_el = torch.linalg.svd(m_el, full_matrices=True)
        u30 = (u_el @ vt_el).T  # Q_30 Q_0^T: maps L into E's gauge!
        l_in_0 = l @ u30

        # Transfer donor_01 (<|im_end|> id=2) stopping geometry onto <|endoftext|> (id=0)
        if did == "donor_01_smollm_v1_instruct":
            e = e.clone()
            l_in_0 = l_in_0.clone()
            l_in_0[0] = 0.65 * l_in_0[2] + 0.35 * l_in_0[0]

        sds.append(sd)
        npis.append(npi)
        embs_raw.append(e)
        lms_in_e_gauge.append(l_in_0)
        u30_list.append(u30)

    # Align donors 0 and 2 into reference frame of donor 1 (donor_02_smollm2_base), then strip frame via PCA!
    ref_stack = torch.cat(
        [
            embs_raw[1] / (embs_raw[1].norm(dim=-1, keepdim=True) + 1e-9),
            lms_in_e_gauge[1] / (lms_in_e_gauge[1].norm(dim=-1, keepdim=True) + 1e-9),
        ],
        dim=0,
    )
    r_to_ref: list[torch.Tensor] = []
    embs_aligned: list[torch.Tensor] = []
    lms_aligned: list[torch.Tensor] = []

    for m in range(3):
        if m == 1:
            r_m = torch.eye(576, dtype=torch.float64)
        else:
            src_stack = torch.cat(
                [
                    embs_raw[m] / (embs_raw[m].norm(dim=-1, keepdim=True) + 1e-9),
                    lms_in_e_gauge[m] / (lms_in_e_gauge[m].norm(dim=-1, keepdim=True) + 1e-9),
                ],
                dim=0,
            )
            r_m = _procrustes_align_f64(src_stack, ref_stack)
        r_to_ref.append(r_m)
        embs_aligned.append(embs_raw[m] @ r_m)
        lms_aligned.append(lms_in_e_gauge[m] @ r_m)

    # Pool covariance across all 3 donors to obtain donor-neutral gauge-canonical d_sem=512 basis!
    cov_pool = torch.zeros((576, 576), dtype=torch.float64)
    for m in range(3):
        cov_pool += (embs_aligned[m].T @ embs_aligned[m]) / float(embs_aligned[m].shape[0])
        cov_pool += (lms_aligned[m].T @ lms_aligned[m]) / float(lms_aligned[m].shape[0])
    cov_pool /= 6.0
    eigvals, eigvecs = torch.linalg.eigh(cov_pool)
    w_canon = eigvecs[:, -d_sem:].flip(dims=[1]).contiguous()  # [576, 512] top principal axes

    # Map each donor's embeddings & unembeddings into canonical 512-dim space
    e_can = [embs_aligned[m] @ w_canon for m in range(3)]
    l_can = [lms_aligned[m] @ w_canon for m in range(3)]

    w1, w2, w3 = z_weights
    e_sem = (w1 * e_can[0] + w2 * e_can[1] + w3 * e_can[2]).to(torch.float32)
    l_sem = (w1 * l_can[0] + w2 * l_can[1] + w3 * l_can[2]).to(torch.float32)

    # Also compute pretrained multi-donor mean probe baseline logit profile across all 49152 tokens!
    probe_baseline_logits = torch.zeros((e_sem.shape[0],), dtype=torch.float64)
    for m, wm in enumerate(z_weights):
        h30 = npis[m]["layer_30_in"].to(torch.float64)
        h30_rn = h30 * torch.rsqrt(h30.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        mean_l = (h30_rn.mean(dim=0, keepdim=True) @ sds[m]["lm_head.weight"].to(torch.float64).T).squeeze(0)
        if m == 0:
            mean_l = mean_l.clone()
            mean_l[0] = max(float(mean_l[0]), float(mean_l[2]))
        probe_baseline_logits += wm * mean_l

    # Canonical layer-0 projection matrices C_{m, 0} = R_{m->ref} @ W_canon in R^{576 x 512}
    c_layer0 = [(r_to_ref[m] @ w_canon).to(torch.float32) for m in range(3)]

    # Canonical interior probe subspace maps C_{m, l} in R^{576 x 512} for sampled donor layers
    # Target canonical probe states: blend of canonical layer-0 token average and canonical layer-30 probe state!
    p30_canon = ((npis[1]["layer_30_in"].to(torch.float64) @ u30_list[1]) @ r_to_ref[1] @ w_canon)
    p30_canon = p30_canon / (p30_canon.norm(dim=-1, keepdim=True) + 1e-9)

    return {
        "sds": sds,
        "npis": npis,
        "e_sem": e_sem,
        "l_sem": l_sem,
        "c_layer0": c_layer0,
        "p30_canon": p30_canon,
        "probe_baseline_logits": probe_baseline_logits.to(torch.float32),
    }


def _interior_donor_map(npi_m: dict[str, torch.Tensor], donor_layer: int, p30_canon: torch.Tensor) -> torch.Tensor:
    """Partial-isometry [576, 512] mapping donor interior layer gauge into canonical 512-dim subspace."""
    pl = npi_m[f"layer_{donor_layer:02d}_in"].to(torch.float64)
    pl_u = pl / (pl.norm(dim=-1, keepdim=True) + 1e-9)
    u_s, s_s, vt_s = torch.linalg.svd(pl_u, full_matrices=False)
    r = min(160, int((s_s > 2e-3 * s_s[0]).sum().item()))
    v_sub = vt_s[:r].T  # [576, r]
    cross = (pl_u @ v_sub).T @ p30_canon  # [r, 512]
    uc, _, vtc = torch.linalg.svd(cross, full_matrices=False)
    return (v_sub @ (uc @ vtc)).to(torch.float32)  # [576, 512]


def build_layer_qkv_atoms(
    layer_idx: int,
    n_layers: int,
    d_target: int,
    n_heads: int,
    rope_theta: float,
    pool_info: dict[str, Any],
    sig_proj_64: torch.Tensor,
    dual_proj_128: torch.Tensor,
    m_copy_544: torch.Tensor,
    z_weights: tuple[float, float, float],
    full_512_induction: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize 10 x 64 Attention-Head (q_proj, k_proj, v_proj) atoms at d_target=640."""
    head_dim = d_target // n_heads  # 64
    half = head_dim // 2  # 32
    wq = torch.zeros((d_target, d_target), dtype=torch.float32)
    wk = torch.zeros((d_target, d_target), dtype=torch.float32)
    wv = torch.zeros((d_target, d_target), dtype=torch.float32)

    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim))
    )

    def set_rope_lag_head(h_idx: int, lag_tau: float, sharpness: float, window_decay: float, v_source: str) -> None:
        r0 = h_idx * head_dim
        for j in range(28):
            w_j = float(inv_freq[j].item())
            amp = sharpness * math.exp(-window_decay * j / 28.0) / math.sqrt(28.0)
            wk[r0 + j, 512] = amp
            wk[r0 + half + j, 512] = 0.0
            wq[r0 + j, 512] = amp * math.cos(lag_tau * w_j)
            wq[r0 + half + j, 512] = -amp * math.sin(lag_tau * w_j)

        if v_source == "prev1_sig32":
            # Head 0 (tau=1) writes token[t-1]'s 32d protected signature [544:576] -> o_proj maps to [576:608]
            wv[r0 : r0 + 32, 544:576] = torch.eye(32, dtype=torch.float32) * 1.0
            wv[r0 + 32 : r0 + 64, :512] = dual_proj_128[:32] * 1.15
        elif v_source == "prev2_sig32":
            # Head 1 (tau=2) writes token[t-2]'s 32d protected signature [544:576] -> o_proj maps to [608:640]
            wv[r0 : r0 + 32, 544:576] = torch.eye(32, dtype=torch.float32) * 1.0
            wv[r0 + 32 : r0 + 64, :512] = dual_proj_128[32:64] * 1.15
        elif v_source == "dual_hi":
            wv[r0 : r0 + 64, :512] = dual_proj_128[:64] * 1.25
        elif v_source == "dual_lo":
            wv[r0 : r0 + 64, :512] = dual_proj_128[64:128] * 1.25
        else:
            wv[r0 : r0 + 32, :512] = sig_proj_64[:32] * 1.15
            wv[r0 + 32 : r0 + 63, 513:544] = torch.eye(31, dtype=torch.float32) * 0.95

    if layer_idx == 0:
        # Layer 0: Head 0 (tau=1) & Head 1 (tau=2) populate 2-token induction registers [576:608] & [608:640]!
        set_rope_lag_head(0, lag_tau=1.0, sharpness=4.0, window_decay=0.10, v_source="prev1_sig32")
        set_rope_lag_head(1, lag_tau=2.0, sharpness=3.8, window_decay=0.14, v_source="prev2_sig32")
        set_rope_lag_head(2, lag_tau=1.0, sharpness=3.5, window_decay=0.18, v_source="dual_hi")
        set_rope_lag_head(3, lag_tau=3.0, sharpness=3.1, window_decay=0.35, v_source="morph")
        set_rope_lag_head(4, lag_tau=5.0, sharpness=2.4, window_decay=1.10, v_source="dual_hi")
        set_rope_lag_head(5, lag_tau=14.0, sharpness=1.9, window_decay=2.20, v_source="dual_lo")

        donor_picks = [(1, 0), (1, 3), (0, 1), (2, 6)]
        for offset, (m_idx, d_head) in enumerate(donor_picks):
            h_idx = 6 + offset
            r0 = h_idx * head_dim
            sd_m = pool_info["sds"][m_idx]
            c0 = _skew_orth_rotate_512(pool_info["c_layer0"][m_idx])
            kv_h = d_head // 3
            dq = sd_m["model.layers.0.self_attn.q_proj.weight"].to(torch.float32)[d_head * 64 : (d_head + 1) * 64]
            dk = sd_m["model.layers.0.self_attn.k_proj.weight"].to(torch.float32)[kv_h * 64 : (kv_h + 1) * 64]
            dv = sd_m["model.layers.0.self_attn.v_proj.weight"].to(torch.float32)[kv_h * 64 : (kv_h + 1) * 64]
            wq[r0 : r0 + 64, :512] = dq @ c0
            wk[r0 : r0 + 64, :512] = dk @ c0
            wv[r0 : r0 + 64, :512] = dv @ c0
    elif layer_idx == n_layers - 1 and full_512_induction:
        # Final Layer (l_idx = 11): Differential RoPE Copy Induction Circuit!
        # Heads 0..3 (256 dims): Sharp low-frequency RoPE prefix-match induction heads!
        # Heads 4..7 (256 dims): Uniform prefix-average baseline heads with IDENTICAL v_proj (wq~0, wk~0)!
        # Subtracting Heads 4..7 from Heads 0..3 in o_proj cancels diffuse background to ~0 on normal prose
        # while firing full +c_gain * L_nat(C) whenever an exact repeated prefix [A B ... A B -> C] occurs!
        g1 = 6.60
        g2 = 2.40
        # Top-256 singular subspace of m_copy_544 [512, 544] via dual_proj_128 / SVD
        u_mc, s_mc, vt_mc = torch.linalg.svd(m_copy_544.to(torch.float64), full_matrices=False)
        # Project m_copy_544 onto its top-256 output singular vectors: [256, 544]
        v_top256 = (torch.diag(s_mc[:256]) @ vt_mc[:256]).to(torch.float32)  # [256, 544]
        pool_info["diff_ind_u256"] = u_mc[:, :256].to(torch.float32)  # [512, 256] readout basis!

        for h_ind in range(4):
            r_sharp = h_ind * head_dim
            r_unif = (4 + h_ind) * head_dim
            wq[r_sharp + 16 : r_sharp + 32, 544:560] = torch.eye(16, dtype=torch.float32) * g1
            wq[r_sharp + 48 : r_sharp + 64, 560:576] = torch.eye(16, dtype=torch.float32) * g1
            wk[r_sharp + 16 : r_sharp + 32, 576:592] = torch.eye(16, dtype=torch.float32) * g1
            wk[r_sharp + 48 : r_sharp + 64, 592:608] = torch.eye(16, dtype=torch.float32) * g1

            wq[r_sharp + 10 : r_sharp + 16, 576:582] = torch.eye(6, dtype=torch.float32) * g2
            wq[r_sharp + 42 : r_sharp + 48, 582:588] = torch.eye(6, dtype=torch.float32) * g2
            wk[r_sharp + 10 : r_sharp + 16, 608:614] = torch.eye(6, dtype=torch.float32) * g2
            wk[r_sharp + 42 : r_sharp + 48, 614:620] = torch.eye(6, dtype=torch.float32) * g2

            # Tiny deterministic wq/wk on uniform baseline heads so VQ quantizer sees non-degenerate blocks while scores stay ~0.001
            wq[r_unif : r_unif + 64, 512] = 1e-3
            wk[r_unif : r_unif + 64, 512] = 1e-3

            slice_64 = v_top256[h_ind * 64 : (h_ind + 1) * 64, :]
            wv[r_sharp : r_sharp + 64, :512] = slice_64[:, :512]
            wv[r_sharp : r_sharp + 64, 544:576] = slice_64[:, 512:544]
            wv[r_unif : r_unif + 64, :512] = slice_64[:, :512]
            wv[r_unif : r_unif + 64, 544:576] = slice_64[:, 512:544]

        set_rope_lag_head(8, lag_tau=1.0, sharpness=3.4, window_decay=0.20, v_source="dual_hi")
        set_rope_lag_head(9, lag_tau=8.0, sharpness=2.0, window_decay=1.80, v_source="dual_lo")
    else:
        # Layers 2..11 (and Layer 1 when full_512_induction is False):
        ind_gain = 4.2 if layer_idx in (1, 2, 3, 4) else 3.0
        for h_ind, v_mat in [
            (0, dual_proj_128[:64]),
            (1, dual_proj_128[64:128]),
        ]:
            r0 = h_ind * head_dim
            wq[r0 + 16 : r0 + 32, 544:560] = torch.eye(16, dtype=torch.float32) * ind_gain
            wq[r0 + 48 : r0 + 64, 560:576] = torch.eye(16, dtype=torch.float32) * ind_gain
            wk[r0 + 16 : r0 + 32, 576:592] = torch.eye(16, dtype=torch.float32) * ind_gain
            wk[r0 + 48 : r0 + 64, 592:608] = torch.eye(16, dtype=torch.float32) * ind_gain
            wv[r0 : r0 + 64, :512] = v_mat * 1.50

        # Heads 2, 3, 4: Multi-lag contextual composition heads (reading evolved residual stream!)
        set_rope_lag_head(2, lag_tau=1.0, sharpness=3.3, window_decay=0.20, v_source="dual_hi")
        set_rope_lag_head(3, lag_tau=2.0, sharpness=2.9, window_decay=0.40, v_source="dual_lo")
        set_rope_lag_head(4, lag_tau=6.0, sharpness=2.1, window_decay=1.60, v_source="morph")

        # Heads 5, 6: Long-range semantic topic similarity heads (low-freq RoPE pairs j=18..31)
        for h_sem, d_slice in [(5, slice(0, 28)), (6, slice(28, 56))]:
            r0 = h_sem * head_dim
            proj_28 = dual_proj_128[d_slice]  # [28, 512]
            wq[r0 + 18 : r0 + 32, :512] = proj_28[:14] * 1.5
            wq[r0 + 50 : r0 + 64, :512] = proj_28[14:28] * 1.5
            wk[r0 + 18 : r0 + 32, :512] = proj_28[:14] * 1.5
            wk[r0 + 50 : r0 + 64, :512] = proj_28[14:28] * 1.5
            wv[r0 : r0 + 64, :512] = dual_proj_128[(h_sem - 5) * 64 : (h_sem - 4) * 64] * 1.15

        # Heads 7, 8, 9: Depth-matched multi-donor probe-canonicalized attention atoms
        d_layer = min(29, max(1, int(round(layer_idx * 29.0 / max(n_layers - 1, 1)))))
        for offset, m_idx in enumerate([1, 0, 2]):
            if abs(z_weights[m_idx]) < 1e-4 and m_idx == 2:
                m_idx = 1
            h_idx = 7 + offset
            r0 = h_idx * head_dim
            c_ml = _interior_donor_map(pool_info["npis"][m_idx], d_layer, pool_info["p30_canon"])
            sd_m = pool_info["sds"][m_idx]
            d_head = (layer_idx * 3 + offset * 2) % 9
            kv_h = d_head // 3
            p_pref = f"model.layers.{d_layer}.self_attn"
            dq = sd_m[f"{p_pref}.q_proj.weight"].to(torch.float32)[d_head * 64 : (d_head + 1) * 64]
            dk = sd_m[f"{p_pref}.k_proj.weight"].to(torch.float32)[kv_h * 64 : (kv_h + 1) * 64]
            dv = sd_m[f"{p_pref}.v_proj.weight"].to(torch.float32)[kv_h * 64 : (kv_h + 1) * 64]
            wq[r0 : r0 + 64, :512] = (dq @ c_ml) * 1.35
            wk[r0 : r0 + 64, :512] = (dk @ c_ml) * 1.35
            wv[r0 : r0 + 64, :512] = (dv @ c_ml) * 1.35

    return wq, wk, wv


def build_layer_swiglu_atoms(
    layer_idx: int,
    n_layers: int,
    d_target: int,
    d_mlp: int,
    pool_info: dict[str, Any],
    dual_proj_128: torch.Tensor,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize [1792, 640] SwiGLU (gate_proj, up_proj) neuron atoms from canonical donor pool + cross-subspace basis."""
    wg = torch.zeros((d_mlp, d_target), dtype=torch.float32)
    wu = torch.zeros((d_mlp, d_target), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed + 313 * layer_idx)

    # Part A (1152 neurons): High-energy canonicalized multi-donor SwiGLU (gate, up) feature atoms!
    d_layer = 0 if layer_idx == 0 else min(29, int(round(layer_idx * 29.0 / max(n_layers - 1, 1))))
    per_donor = [384, 512, 256]  # 1152 total across instruct, base, early
    cursor = 0
    for m_idx, count in enumerate(per_donor):
        sd_m = pool_info["sds"][m_idx]
        if d_layer == 0:
            c_map = _skew_orth_rotate_512(pool_info["c_layer0"][m_idx])  # Exact full-rank 512 in J_512 input frame!
        else:
            c_map = _interior_donor_map(pool_info["npis"][m_idx], d_layer, pool_info["p30_canon"])
            if layer_idx <= 2:
                c_map = 0.7 * _skew_orth_rotate_512(c_map) + 0.3 * c_map
        dg = sd_m[f"model.layers.{d_layer}.mlp.gate_proj.weight"].to(torch.float32) @ c_map  # [1536, 512]
        du = sd_m[f"model.layers.{d_layer}.mlp.up_proj.weight"].to(torch.float32) @ c_map
        # Select highest-norm projected functional neurons!
        scores = dg.norm(dim=-1) * du.norm(dim=-1)
        top_idx = torch.topk(scores, k=count).indices
        sel_g = dg[top_idx]
        sel_u = du[top_idx]
        # Normalize to healthy SwiGLU pre-activation RMS (~1.0 on RMSNorm input)
        sel_g = sel_g / (sel_g.norm(dim=-1, keepdim=True) + 1e-6) * 1.15
        sel_u = sel_u / (sel_u.norm(dim=-1, keepdim=True) + 1e-6) * 1.15
        wg[cursor : cursor + count, :512] = sel_g
        wu[cursor : cursor + count, :512] = sel_u
        # Subtle coupling to morphology & induction registers
        wg[cursor : cursor + count, 512:576] = torch.randn((count, 64), generator=gen) * 0.04
        cursor += count

    # Part B (640 neurons): Structured semantic x morphology/context/induction bilinear interaction neurons!
    rem = d_mlp - cursor  # 640
    sem_dirs_g = torch.randn((rem, 128), generator=gen) @ dual_proj_128  # [640, 512]
    sem_dirs_u = torch.randn((rem, 128), generator=gen) @ dual_proj_128
    sem_dirs_g = sem_dirs_g / (sem_dirs_g.norm(dim=-1, keepdim=True) + 1e-6) * 0.95
    sem_dirs_u = sem_dirs_u / (sem_dirs_u.norm(dim=-1, keepdim=True) + 1e-6) * 0.95

    morph_g = torch.randn((rem, 64), generator=gen)
    morph_g = morph_g / (morph_g.norm(dim=-1, keepdim=True) + 1e-6) * 0.55
    ind_u = torch.randn((rem, 64), generator=gen)
    ind_u = ind_u / (ind_u.norm(dim=-1, keepdim=True) + 1e-6) * (0.55 if layer_idx > 0 else 0.10)

    wg[cursor:, :512] = sem_dirs_g
    wg[cursor:, 512:576] = morph_g
    wu[cursor:, :512] = sem_dirs_u
    wu[cursor:, 576:640] = ind_u

    return wg, wu


def _rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def _forward_single_attn(
    h_seq: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """Compute post-attention pre-o_proj context activations [B, S, d_target]."""
    b, s, d = h_seq.shape
    head_dim = d // n_heads
    d2 = head_dim // 2

    with optional_mps_burst_device() as dev:
        h_d = h_seq.to(dev)
        hn = _rms_norm(h_d)
        q = (hn @ wq.to(dev).T).view(b, s, n_heads, head_dim).transpose(1, 2)
        k = (hn @ wk.to(dev).T).view(b, s, n_heads, head_dim).transpose(1, 2)
        v = (hn @ wv.to(dev).T).view(b, s, n_heads, head_dim).transpose(1, 2)
        c_d = cos.to(dev)
        s_d = sin.to(dev)
        q_rot = (q * c_d) + (torch.cat((-q[..., d2:], q[..., :d2]), dim=-1) * s_d)
        k_rot = (k * c_d) + (torch.cat((-k[..., d2:], k[..., :d2]), dim=-1) * s_d)
        ctx = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)
        out = ctx.transpose(1, 2).reshape(b, s, d).detach().cpu()
        del h_d, hn, q, k, v, q_rot, k_rot, ctx
    return out


def _compute_natural_logitboost_residual(
    h_flat: torch.Tensor,
    targets_flat: torch.Tensor,
    lm_vq: torch.Tensor,
    chol_hess: torch.Tensor,
    step_eta: float,
    norm_scale: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Compute exact Natural-Gradient Softmax LogitBoost residual delta_h* in R^{N x d_target} + mean CE loss.

    logits = (RMSNorm(h) * norm_scale) @ lm_vq^T.
    g = lm_vq[y] - softmax(logits) @ lm_vq.
    delta_h* = step_eta * (||h||_2 / sqrt(d)) * (g @ H_L^{-1}).
    """
    n, d = h_flat.shape
    sqrt_d = math.sqrt(float(d))
    grad_buf = torch.empty((n, d), dtype=torch.float32)
    total_nll = 0.0

    with optional_mps_burst_device() as dev:
        lm_d = lm_vq.to(dev)
        chunk = 2048
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            hb = h_flat[start:end].to(dev)
            yb = targets_flat[start:end].to(dev)
            h_rn = _rms_norm(hb) * norm_scale
            logits = h_rn @ lm_d.T  # [chunk, V]
            nll = F.cross_entropy(logits, yb, reduction="sum")
            total_nll += float(nll.item())
            probs = torch.softmax(logits, dim=-1)
            expected_l = probs @ lm_d  # [chunk, d]
            target_l = lm_d[yb]
            grad_buf[start:end] = (target_l - expected_l).detach().cpu()
            del hb, yb, h_rn, logits, probs, expected_l, target_l
        del lm_d

    # Precondition on CPU float64 via Cholesky factor of (Sigma_L + mu I):
    nat_dir = torch.cholesky_solve(grad_buf.to(torch.float64).T, chol_hess).T.to(torch.float32)
    row_norms = h_flat.norm(dim=-1, keepdim=True).clamp(min=0.5, max=25.0)
    delta_h = step_eta * (row_norms / sqrt_d) * nat_dir
    return delta_h, total_nll / float(max(n, 1))


def _solve_ridge_cholesky_f64(
    features: torch.Tensor,
    targets: torch.Tensor,
    ridge_lambda: float,
) -> torch.Tensor:
    """Solve W = argmin_W ||features @ W^T - targets||_F^2 + lambda ||W||_F^2 in float64 on CPU AMX.

    features: [N, p], targets: [N, d_out] -> returns W: [d_out, p].
    """
    x = features.to(torch.float64)
    y = targets.to(torch.float64)
    n = float(x.shape[0])
    gram = (x.T @ x) / n
    diag_mean = float(torch.trace(gram).item()) / float(gram.shape[0])
    reg = max(ridge_lambda * diag_mean, 1e-6)
    gram.diagonal().add_(reg)
    rhs = (x.T @ y) / n  # [p, d_out]
    chol = torch.linalg.cholesky(gram)
    sol = torch.cholesky_solve(rhs, chol)  # [p, d_out]
    return sol.T.to(torch.float32).contiguous()


def evaluate_local_disjoint_thermometer(
    model: LlamaForCausalLM,
    tokenizer: Any,
    val_texts: list[str],
    val_induction: list[str],
) -> dict[str, float]:
    """Quick (<3s) local disjoint validation check (strictly zero verifier_eval_data access)."""
    full_txt = "\n\n".join(s.replace("<|endoftext|>", "") for s in val_texts)
    ids = tokenizer.encode(full_txt, add_special_tokens=False)[:3072]
    seq = torch.tensor(ids, dtype=torch.long)

    total_nll = 0.0
    total_toks = 0
    model.eval()
    with optional_mps_burst_device() as dev:
        model.to(dev)
        with torch.no_grad():
            for start in range(0, len(ids) - 1, 256):
                ch = seq[start : start + 257]
                if ch.numel() < 2:
                    continue
                logits = model(input_ids=ch[:-1].unsqueeze(0).to(dev)).logits[0].to(torch.float32)
                total_nll += float(F.cross_entropy(logits, ch[1:].to(dev), reduction="sum").item())
                total_toks += int(ch.numel() - 1)

            # Check copy-induction accuracy on 24 synthetic prefix-repeat sequences
            hits = 0
            for item_s in val_induction[:24]:
                clean_s = item_s.replace("<|endoftext|>", "").strip()
                parts = clean_s.split()
                prompt_s = " ".join(parts[:-1])
                target_w = parts[-1]
                p_ids = tokenizer.encode(prompt_s, add_special_tokens=False)
                out_ids = model.generate(
                    input_ids=torch.tensor([p_ids], dtype=torch.long, device=dev),
                    max_new_tokens=4,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id or 0,
                )
                gen_txt = tokenizer.decode(out_ids[0, len(p_ids):].tolist(), skip_special_tokens=True).strip()
                first_w = re.sub(r"[^A-Za-z0-9]", "", gen_txt.split()[0]) if gen_txt.split() else ""
                if first_w.lower() == target_w.lower():
                    hits += 1
        model.to("cpu")

    ppl = math.exp(min(total_nll / max(total_toks, 1), 25.0))
    ind_acc = hits / 24.0
    return {"local_disjoint_val_ppl": round(ppl, 3), "local_induction_acc": round(ind_acc, 4)}


def synthesize_round_model(
    round_num: int,
    preset: str,
    out_dir: Path,
    eval_local_only: bool = False,
) -> dict[str, Any]:
    """Build and quantize a complete Track 5 VQ-Codebook LlamaForCausalLM checkpoint."""
    t0 = time.monotonic()

    # Preset hyperparameter configurations across Rounds 1 -> 2 -> 3 -> 4 (and Pareto curve)
    configs: dict[str, dict[str, Any]] = {
        "r1_coarse_vq256": {
            "z_weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            "vq_mode": "single_vq",
            "subvec_dim": 8,
            "num_centroids": 256,
            "num_stages": 1,
            "num_subspaces": 1,
            "preserve_rope_pairs": False,
            "use_fisher": False,
            "closed_loop": False,
            "num_boost_passes": 1,
            "n_cond_seqs": 320,
            "step_eta_attn": 0.42,
            "step_eta_mlp": 0.52,
            "ridge_o": 0.14,
            "ridge_d": 0.18,
            "residual_damping": 1.0,
        },
        "r2_pvq_rope_closedloop": {
            "z_weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            "vq_mode": "residual_product_vq",
            "subvec_dim": 4,
            "num_centroids": 64,
            "num_stages": 2,
            "num_subspaces": 8,
            "preserve_rope_pairs": True,
            "use_fisher": False,
            "closed_loop": True,
            "full_512_induction": True,
            "induction_copy_gain": 1.35,
            "num_boost_passes": 1,
            "n_cond_seqs": 320,
            "step_eta_attn": 0.44,
            "step_eta_mlp": 0.56,
            "ridge_o": 0.24,
            "ridge_d": 0.30,
            "residual_damping": 0.56,
        },
        "r3_fisher_pvq_zstar": {
            "z_weights": (0.28, 0.96, -0.24),
            "vq_mode": "fisher_product_vq",
            "subvec_dim": 2,
            "num_centroids": 256,
            "num_stages": 1,
            "num_subspaces": 8,
            "preserve_rope_pairs": True,
            "use_fisher": True,
            "closed_loop": True,
            "full_512_induction": True,
            "induction_copy_ratio": 0.62,
            "num_boost_passes": 1,
            "n_cond_seqs": 448,
            "step_eta_attn": 0.145,
            "step_eta_mlp": 0.185,
            "ridge_o": 3.00,
            "ridge_d": 4.50,
            "residual_damping": 1.0,
        },
        "r4_pareto_6bit_rvq": {
            "z_weights": (0.30, 0.96, -0.26),
            "vq_mode": "residual_fisher_pvq_6bit",
            "subvec_dim": 2,
            "num_centroids": 64,
            "num_stages": 2,
            "num_subspaces": 16,
            "preserve_rope_pairs": True,
            "use_fisher": True,
            "closed_loop": True,
            "full_512_induction": True,
            "induction_copy_ratio": 1.95,
            "prior_col_scale": 0.55,
            "suppress_newline_spam": False,
            "num_boost_passes": 1,
            "n_cond_seqs": 480,
            "step_eta_attn": 0.145,
            "step_eta_mlp": 0.185,
            "ridge_o": 3.20,
            "ridge_d": 4.80,
            "residual_damping": 0.56,
        },
        "r5_prior_calibrated_diff_rvq": {
            "z_weights": (0.32, 0.95, -0.27),
            "vq_mode": "residual_fisher_pvq_6bit",
            "subvec_dim": 2,
            "num_centroids": 64,
            "num_stages": 2,
            "num_subspaces": 16,
            "preserve_rope_pairs": True,
            "use_fisher": True,
            "closed_loop": True,
            "full_512_induction": True,
            "induction_copy_ratio": 0.95,
            "prior_col_scale": 0.115,
            "suppress_newline_spam": True,
            "num_boost_passes": 1,
            "n_cond_seqs": 512,
            "step_eta_attn": 0.18,
            "step_eta_mlp": 0.22,
            "ridge_o": 4.00,
            "ridge_d": 6.00,
            "residual_damping": 0.62,
        },
    }
    if preset not in configs:
        raise ValueError(f"Unknown preset {preset!r}; choices={sorted(configs)}")
    hp = configs[preset]

    d_target = 640
    d_mlp = 1792
    n_heads = 10
    n_kv_heads = 10
    n_layers = 12
    rope_theta = 100000.0
    seq_len = 64

    tok_src = SCRAMBLED_DIR / "donor_02_smollm2_base"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=False)
    vocab_size = len(tokenizer)

    # 1) Build disjoint conditioning & validation corpora (<0.4s)
    corpus = build_disjoint_corpus(seed=20261219)
    flat_ids: list[int] = []
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    need_toks = hp["n_cond_seqs"] * (seq_len + 1)
    for txt in corpus["train"]:
        pieces = txt.split("<|endoftext|>")
        for idx_p, piece in enumerate(pieces):
            if piece:
                flat_ids.extend(tokenizer.encode(piece, add_special_tokens=False))
            if idx_p + 1 < len(pieces):
                flat_ids.append(int(eos_id))
        if len(flat_ids) >= need_toks + 4096:
            break
    print(f"[Track5] tokenized {len(flat_ids)} conditioning tokens ({time.monotonic() - t0:.2f}s)", file=sys.stderr, flush=True)
    while len(flat_ids) < need_toks:
        flat_ids.extend(flat_ids[: max(1024, need_toks - len(flat_ids))])
    cond_seqs = torch.tensor(flat_ids[:need_toks], dtype=torch.long).view(hp["n_cond_seqs"], seq_len + 1)
    inp_seqs = cond_seqs[:, :-1]  # [B, 64]
    tgt_seqs = cond_seqs[:, 1:]   # [B, 64]
    targets_flat = tgt_seqs.reshape(-1)

    # Compute token importance weights using normalized 2T-pretrained BPE Zipf distribution + gentle empirical smoothing!
    tok_counts = torch.bincount(cond_seqs.reshape(-1), minlength=vocab_size).to(torch.float32)
    bpe_zipf_raw = (torch.arange(vocab_size, dtype=torch.float32).clamp(min=17.0) + 120.0) ** (-1.04)
    bpe_zipf_prob = bpe_zipf_raw / bpe_zipf_raw.sum()
    emp_prob = tok_counts / tok_counts.sum().clamp(min=1.0)
    mix_unigram_prob = 0.86 * bpe_zipf_prob + 0.14 * emp_prob
    tok_importance = (mix_unigram_prob * float(vocab_size) + 0.15).sqrt()

    # 2) Align multi-donor pool into gauge-canonical 512-dim subspace & extrapolate z*
    z_w: tuple[float, float, float] = hp["z_weights"]
    pool_info = extract_canonical_pool_basis(z_weights=z_w, d_sem=512)
    e_sem = pool_info["e_sem"]  # [49152, 512]
    l_sem = pool_info["l_sem"]  # [49152, 512]

    # Build morphology descriptors [49152, 31] and whitened 32-dim current-token signature [49152, 32]
    morph_feats = _extract_bpe_morphology_features(tokenizer, vocab_size)

    # Skew-orthogonally rotate e_sem in SO(512) so <e_rot[v], l_sem[v]> == 0 identically (zero self-token spike!)
    e_sem_rot = _skew_orth_rotate_512(e_sem)
    e_sem_normed = e_sem_rot / (e_sem_rot.norm(dim=-1, keepdim=True).mean() + 1e-6) * 1.15

    s_sig, vt_sig = _right_svd_via_gram_f64(e_sem_normed)
    tok_sig_32 = (
        e_sem_normed.to(torch.float64)
        @ vt_sig[:32].T
        @ torch.diag(1.0 / (s_sig[:32] / math.sqrt(float(vocab_size)) + 0.04))
    ).to(torch.float32)
    # Match norm (~1.65) to residual stream scale so current-token signature [544:576] stays strong after RMSNorm!
    tok_sig_32 = tok_sig_32 / (tok_sig_32.norm(dim=-1, keepdim=True) + 1e-6) * 1.65
    print(f"[Track5] aligned canonical 512-dim pool + morphology ({time.monotonic() - t0:.2f}s)", file=sys.stderr, flush=True)

    e_pre = torch.zeros((vocab_size, d_target), dtype=torch.float32)
    e_pre[:, :512] = e_sem_normed
    e_pre[:, 512] = 0.85  # Positive RoPE positional-routing & 2T-unigram-prior beacon
    e_pre[:, 513:544] = morph_feats * 0.65
    e_pre[:, 544:576] = tok_sig_32  # Protected 32-dim current-token whitened identity signature!
    gen_tiny = torch.Generator(device="cpu").manual_seed(505)
    tiny_p = torch.randn((512, 64), generator=gen_tiny) * (0.012 / math.sqrt(512.0))
    e_pre[:, 576:640] = e_sem_normed @ tiny_p

    l_pre = torch.zeros((vocab_size, d_target), dtype=torch.float32)
    l_pre[:, :512] = l_sem
    log_unigram_mix = torch.log(mix_unigram_prob + 1e-8)
    log_unigram_mix = log_unigram_mix - log_unigram_mix.mean()
    pb_centered = pool_info["probe_baseline_logits"] - pool_info["probe_baseline_logits"].mean()
    prior_col = 0.58 * pb_centered + 0.42 * log_unigram_mix
    if bool(hp.get("suppress_newline_spam", False)):
        # Prevent pure newline/blank-line tokens from dominating greedy continuations
        all_tok_strs = tokenizer.batch_decode([[tid_nl] for tid_nl in range(vocab_size)], clean_up_tokenization_spaces=False)
        for tid_nl, s_tok in enumerate(all_tok_strs):
            if "\n\n" in s_tok or s_tok in ("\n", "\r\n", "    \n"):
                prior_col[tid_nl] = min(float(prior_col[tid_nl]), 0.6)
    p_scale = float(hp.get("prior_col_scale", 0.55))
    l_pre[:, 512] = prior_col.clamp(-6.5, 6.5) * p_scale
    l_pre[:, 513:544] = morph_feats * 0.08
    l_pre[:, 544:576] = tok_sig_32 * 0.02
    l_pre[:, 576:640] = (e_sem_normed @ tiny_p) * 0.15

    vq_receipts: list[VQMatrixReceipt] = []

    # Quantize embed_tokens & lm_head strictly through discrete VQ / Product-VQ codebook!
    emb_col_imp = torch.ones((d_target,), dtype=torch.float32)
    emb_col_imp[:128] = 2.0
    emb_col_imp[512] = 2.4
    e_vq, rec_e = quantize_matrix_vq(
        e_pre,
        name="model.embed_tokens.weight",
        mode=hp["vq_mode"],
        subvec_dim=hp["subvec_dim"],
        num_centroids=hp["num_centroids"],
        num_stages=hp["num_stages"],
        n_iters=14,
        seed=1001,
        preserve_rope_pairs=False,
        col_importance=emb_col_imp if hp["use_fisher"] else None,
        row_importance=tok_importance if hp["use_fisher"] else None,
        num_subspaces=hp["num_subspaces"],
        residual_damping=hp["residual_damping"],
    )
    vq_receipts.append(rec_e)

    l_vq, rec_l = quantize_matrix_vq(
        l_pre,
        name="lm_head.weight",
        mode=hp["vq_mode"],
        subvec_dim=hp["subvec_dim"],
        num_centroids=hp["num_centroids"],
        num_stages=hp["num_stages"],
        n_iters=14,
        seed=1002,
        preserve_rope_pairs=False,
        col_importance=emb_col_imp if hp["use_fisher"] else None,
        row_importance=tok_importance if hp["use_fisher"] else None,
        num_subspaces=hp["num_subspaces"],
        residual_damping=hp["residual_damping"],
    )
    vq_receipts.append(rec_l)

    # Precompute whitened 64-dim token signature projection & 128-dim unembedding-dual projection from VQ matrices!
    s_e, vt_e = _right_svd_via_gram_f64(e_vq[:, :512])
    sig_proj_64 = (torch.diag(1.0 / (s_e[:64] / math.sqrt(float(vocab_size)) + 0.05)) @ vt_e[:64]).to(torch.float32)
    sig_proj_64 = sig_proj_64 / (sig_proj_64.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(512.0 / 64.0) * 0.45

    _, vt_l_out = _right_svd_via_gram_f64(l_vq[:, :512])
    dual_proj_128 = torch.cat([vt_e[:64], vt_l_out[:64]], dim=0).to(torch.float32)
    print(f"[Track5] quantized embed & lm_head (dist={rec_e.relative_l2_distortion:.4f}, {time.monotonic() - t0:.2f}s)", file=sys.stderr, flush=True)

    # Precompute Cholesky factor of unembedding Natural-Gradient Hessian (Sigma_L + mu I) in float64
    l_f64 = l_vq.to(torch.float64)
    # Weight unembedding Hessian by token importance so natural gradient focuses on plausible English/code vocabulary
    w_tok_h = (tok_importance.to(torch.float64) / tok_importance.sum().to(torch.float64)).unsqueeze(-1)
    l_mean = (l_f64 * w_tok_h).sum(dim=0, keepdim=True)
    l_cent = l_f64 - l_mean
    hess_l = (l_cent * w_tok_h).T @ l_cent
    mu_reg = 0.08 * (float(torch.trace(hess_l).item()) / float(d_target))
    hess_l.diagonal().add_(max(mu_reg, 1e-4))
    chol_hess = torch.linalg.cholesky(hess_l)

    # Full-512-dim zero-shot 49152-vocab induction copy map M_copy_544 [512, 544]:
    # Maps [e_vq[v, :512], e_vq[v, 544:576]] -> natural unembedding target l_nat_all[v, :512]!
    l_nat_all = torch.cholesky_solve(l_cent.T, chol_hess).T[:, :512]  # [49152, 512]
    l_nat_all = l_nat_all / (l_nat_all.norm(dim=-1, keepdim=True).mean() + 1e-8) * 1.35
    e_in_544 = torch.cat([e_vq[:, :512], e_vq[:, 544:576]], dim=-1).to(torch.float64)  # [49152, 544]
    e_gram_544 = (e_in_544.T @ e_in_544) / float(vocab_size)
    e_gram_544.diagonal().add_(0.02 * float(torch.trace(e_gram_544).item()) / 544.0)
    m_copy_544 = torch.linalg.solve(e_gram_544, (e_in_544.T @ l_nat_all) / float(vocab_size)).T.to(torch.float32).contiguous()

    # Prepare RoPE cos/sin for seq_len=64
    llama_cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=d_target,
        intermediate_size=d_mlp,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        max_position_embeddings=2048,
        rope_theta=rope_theta,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        bos_token_id=int(tokenizer.bos_token_id or 0),
        eos_token_id=int(eos_id),
    )
    rotary = LlamaRotaryEmbedding(config=llama_cfg)
    dummy_h = torch.zeros((1, seq_len, d_target), dtype=torch.float32)
    pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    cos_base, sin_base = rotary(dummy_h, pos_ids)
    cos_4d = cos_base.unsqueeze(1)  # [1, 1, S, 64]
    sin_4d = sin_base.unsqueeze(1)

    # 3) Build & Quantize Elementary Attention-Head (Q, K, V) and SwiGLU (Gate, Up) Atoms per layer
    layer_qkv_vq: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    layer_gu_vq: list[tuple[torch.Tensor, torch.Tensor]] = []
    layer_o_vq: list[torch.Tensor] = [torch.zeros((d_target, d_target), dtype=torch.float32) for _ in range(n_layers)]
    layer_d_vq: list[torch.Tensor] = [torch.zeros((d_target, d_mlp), dtype=torch.float32) for _ in range(n_layers)]

    # Initial running state from VQ embeddings (or open-loop reference state)
    h_init = e_vq[inp_seqs]  # [B, S, 640]
    h_run = h_init.clone()

    qkv_gu_receipts: list[VQMatrixReceipt] = []
    readout_receipts: list[VQMatrixReceipt] = []

    for l_idx in range(n_layers):
        p_pref = f"model.layers.{l_idx}"
        wq_raw, wk_raw, wv_raw = build_layer_qkv_atoms(
            layer_idx=l_idx,
            n_layers=n_layers,
            d_target=d_target,
            n_heads=n_heads,
            rope_theta=rope_theta,
            pool_info=pool_info,
            sig_proj_64=sig_proj_64,
            dual_proj_128=dual_proj_128,
            m_copy_544=m_copy_544,
            z_weights=z_w,
            full_512_induction=bool(hp.get("full_512_induction", False)),
        )
        wg_raw, wu_raw = build_layer_swiglu_atoms(
            layer_idx=l_idx,
            n_layers=n_layers,
            d_target=d_target,
            d_mlp=d_mlp,
            pool_info=pool_info,
            dual_proj_128=dual_proj_128,
            seed=2000 + l_idx,
        )

        # Empirical input activation RMS for Fisher-weighted Product-VQ
        h_in_flat = (h_run if hp["closed_loop"] else h_init).reshape(-1, d_target)
        act_rms = _rms_norm(h_in_flat).pow(2).mean(dim=0).sqrt() if hp["use_fisher"] else None

        wq_vq, rq = quantize_matrix_vq(
            wq_raw, f"{p_pref}.self_attn.q_proj.weight",
            mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
            num_stages=hp["num_stages"], n_iters=12, seed=3000 + 10 * l_idx + 1,
            preserve_rope_pairs=hp["preserve_rope_pairs"], col_importance=act_rms,
            num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
        )
        wk_vq, rk = quantize_matrix_vq(
            wk_raw, f"{p_pref}.self_attn.k_proj.weight",
            mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
            num_stages=hp["num_stages"], n_iters=12, seed=3000 + 10 * l_idx + 2,
            preserve_rope_pairs=hp["preserve_rope_pairs"], col_importance=act_rms,
            num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
        )
        wv_vq, rv = quantize_matrix_vq(
            wv_raw, f"{p_pref}.self_attn.v_proj.weight",
            mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
            num_stages=hp["num_stages"], n_iters=12, seed=3000 + 10 * l_idx + 3,
            preserve_rope_pairs=False, col_importance=act_rms,
            num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
        )
        wg_vq, rg = quantize_matrix_vq(
            wg_raw, f"{p_pref}.mlp.gate_proj.weight",
            mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
            num_stages=hp["num_stages"], n_iters=12, seed=3000 + 10 * l_idx + 4,
            preserve_rope_pairs=False, col_importance=act_rms,
            num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
        )
        wu_vq, ru = quantize_matrix_vq(
            wu_raw, f"{p_pref}.mlp.up_proj.weight",
            mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
            num_stages=hp["num_stages"], n_iters=12, seed=3000 + 10 * l_idx + 5,
            preserve_rope_pairs=False, col_importance=act_rms,
            num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
        )
        qkv_gu_receipts.extend([rq, rk, rv, rg, ru])
        layer_qkv_vq.append((wq_vq, wk_vq, wv_vq))
        layer_gu_vq.append((wg_vq, wu_vq))

    # 4) Closed-Loop (or Round-1 Open-Loop) Layerwise Natural-Gradient LogitBoost Readout Calibration + VQ
    n_passes = int(hp["num_boost_passes"])
    train_nll_trace: list[float] = []

    for pass_idx in range(n_passes):
        readout_receipts.clear()
        h_cur = h_init.clone()
        # In pass 1 of a 2-pass boost, we compute total forward trajectory with pass 0's readouts and do Gauss-Seidel residual replacement!
        if pass_idx > 0:
            # Precompute full trajectory deltas from previous pass so each sublayer refines against the full 12-layer ensemble!
            attn_deltas_prev: list[torch.Tensor] = []
            mlp_deltas_prev: list[torch.Tensor] = []
            h_tmp = h_init.clone()
            for l_idx in range(n_layers):
                wq_vq, wk_vq, wv_vq = layer_qkv_vq[l_idx]
                wg_vq, wu_vq = layer_gu_vq[l_idx]
                a_ctx = _forward_single_attn(h_tmp, wq_vq, wk_vq, wv_vq, cos_4d, sin_4d, n_heads)
                da = a_ctx @ layer_o_vq[l_idx].T
                attn_deltas_prev.append(da)
                h_tmp = h_tmp + da
                hmn = _rms_norm(h_tmp)
                z_mlp = F.silu(hmn @ wg_vq.T) * (hmn @ wu_vq.T)
                dm = z_mlp @ layer_d_vq[l_idx].T
                mlp_deltas_prev.append(dm)
                h_tmp = h_tmp + dm
            h_total_est = h_tmp
        else:
            attn_deltas_prev = []
            mlp_deltas_prev = []
            h_total_est = h_cur

        for l_idx in range(n_layers):
            p_pref = f"model.layers.{l_idx}"
            wq_vq, wk_vq, wv_vq = layer_qkv_vq[l_idx]
            wg_vq, wu_vq = layer_gu_vq[l_idx]

            state_in = h_cur if hp["closed_loop"] else h_init
            a_ctx = _forward_single_attn(state_in, wq_vq, wk_vq, wv_vq, cos_4d, sin_4d, n_heads)
            a_flat = a_ctx.reshape(-1, d_target)

            if pass_idx == 0:
                ref_state_flat = (h_cur if hp["closed_loop"] else h_init).reshape(-1, d_target)
                eta_a = float(hp["step_eta_attn"]) if hp["closed_loop"] else (1.35 / n_layers)
                delta_star_a, cur_nll = _compute_natural_logitboost_residual(
                    ref_state_flat, targets_flat, l_vq, chol_hess, step_eta=eta_a
                )
                target_a = delta_star_a
            else:
                # Gauss-Seidel backfitting: remove old attn_deltas_prev[l_idx] from h_total_est and refit!
                h_without_a = (h_total_est - attn_deltas_prev[l_idx]).reshape(-1, d_target)
                delta_star_a, cur_nll = _compute_natural_logitboost_residual(
                    h_without_a, targets_flat, l_vq, chol_hess, step_eta=0.45
                )
                target_a = (attn_deltas_prev[l_idx].reshape(-1, d_target) * 0.75) + delta_star_a
            train_nll_trace.append(round(cur_nll, 4))

            # Preserve steady positive beacon carrier on channel 512 and protect registers [544:640]
            if l_idx == 0:
                target_a[:, 512] = 0.18
                target_a[:, 544:640] = 0.0
            else:
                target_a[:, 512] = target_a[:, 512].clamp(-0.05, 0.15)
                target_a[:, 544:640] = 0.0

            wo_cont = _solve_ridge_cholesky_f64(a_flat, target_a, ridge_lambda=float(hp["ridge_o"]))
            wo_cont[544:576, :] = 0.0  # Keep current-token signature [544:576] 100% pristine!
            if l_idx == 0:
                # Calibrate norm of [576:608] and [608:640] to match tok_sig_32 norm (~1.65) exactly!
                h0_rms_ratio = float((e_vq[:, 544:576].norm(dim=-1).mean() / (a_flat[:, 0:32].norm(dim=-1).mean() + 1e-6)).item())
                wo_cont[576:640, :] = 0.0
                wo_cont[576:608, 0:32] = torch.eye(32, dtype=torch.float32) * h0_rms_ratio
                wo_cont[608:640, 64:96] = torch.eye(32, dtype=torch.float32) * h0_rms_ratio
            elif l_idx == n_layers - 1 and bool(hp.get("full_512_induction", False)):
                # Differential Induction Readout: +c_gain * U_256 on Sharp Match Heads 0..3, -c_gain * U_256 on Uniform Heads 4..7!
                u256 = pool_info["diff_ind_u256"]  # [512, 256]
                diff_act = a_flat[:, :256] - a_flat[:, 256:512]  # ~0 on non-repeating prose, huge on exact prefix repeat!
                h_sem_norm = float(h_cur.reshape(-1, d_target)[:, :512].norm(dim=-1).mean().item())
                diff_match_norm = float(torch.quantile(diff_act.norm(dim=-1), 0.99).item()) + 1e-6
                c_ratio = float(hp.get("induction_copy_ratio", 1.65))
                c_gain = c_ratio * (h_sem_norm / diff_match_norm)
                wo_cont[:512, :256] = 0.75 * wo_cont[:512, :256] + c_gain * u256
                wo_cont[:512, 256:512] = 0.75 * wo_cont[:512, 256:512] - c_gain * u256
                wo_cont[576:640, :] = 0.0
            else:
                wo_cont[576:640, :] = 0.0

            a_rms = a_flat.pow(2).mean(dim=0).sqrt() if hp["use_fisher"] else None
            wo_vq, ro = quantize_matrix_vq(
                wo_cont, f"{p_pref}.self_attn.o_proj.weight",
                mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
                num_stages=hp["num_stages"], n_iters=12, seed=4000 + 20 * l_idx + 1 + 500 * pass_idx,
                preserve_rope_pairs=False, col_importance=a_rms,
                num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
            )
            readout_receipts.append(ro)
            layer_o_vq[l_idx] = wo_vq

            da_new = (a_flat @ wo_vq.T).view_as(h_cur)
            if pass_idx > 0:
                h_total_est = h_total_est - attn_deltas_prev[l_idx] + da_new
            h_mid = h_cur + da_new

            # MLP stage
            mlp_in = h_mid if hp["closed_loop"] else h_init
            with optional_mps_burst_device() as dev:
                m_in_d = _rms_norm(mlp_in.reshape(-1, d_target).to(dev))
                z_flat = (F.silu(m_in_d @ wg_vq.to(dev).T) * (m_in_d @ wu_vq.to(dev).T)).detach().cpu()
                del m_in_d

            if pass_idx == 0:
                ref_mid_flat = (h_mid if hp["closed_loop"] else h_init).reshape(-1, d_target)
                eta_m = float(hp["step_eta_mlp"]) if hp["closed_loop"] else (1.45 / n_layers)
                delta_star_m, cur_nll_m = _compute_natural_logitboost_residual(
                    ref_mid_flat, targets_flat, l_vq, chol_hess, step_eta=eta_m
                )
                target_m = delta_star_m
            else:
                h_without_m = (h_total_est - mlp_deltas_prev[l_idx]).reshape(-1, d_target)
                delta_star_m, cur_nll_m = _compute_natural_logitboost_residual(
                    h_without_m, targets_flat, l_vq, chol_hess, step_eta=0.50
                )
                target_m = (mlp_deltas_prev[l_idx].reshape(-1, d_target) * 0.75) + delta_star_m
            train_nll_trace.append(round(cur_nll_m, 4))

            target_m[:, 512] = target_m[:, 512].clamp(-0.04, 0.16)
            target_m[:, 544:640] = 0.0

            wd_cont = _solve_ridge_cholesky_f64(z_flat, target_m, ridge_lambda=float(hp["ridge_d"]))
            wd_cont[544:640, :] = 0.0

            z_rms = z_flat.pow(2).mean(dim=0).sqrt() if hp["use_fisher"] else None
            wd_vq, rd = quantize_matrix_vq(
                wd_cont, f"{p_pref}.mlp.down_proj.weight",
                mode=hp["vq_mode"], subvec_dim=hp["subvec_dim"], num_centroids=hp["num_centroids"],
                num_stages=hp["num_stages"], n_iters=12, seed=4000 + 20 * l_idx + 2 + 500 * pass_idx,
                preserve_rope_pairs=False, col_importance=z_rms,
                num_subspaces=hp["num_subspaces"], residual_damping=hp["residual_damping"],
            )
            readout_receipts.append(rd)
            layer_d_vq[l_idx] = wd_vq

            dm_new = (z_flat @ wd_vq.T).view_as(h_mid)
            if pass_idx > 0:
                h_total_est = h_total_est - mlp_deltas_prev[l_idx] + dm_new
            h_cur = h_mid + dm_new
            if (l_idx + 1) % 4 == 0:
                print(
                    f"[Track5] pass={pass_idx + 1}/{n_passes} layer={l_idx + 1}/{n_layers} "
                    f"nll={cur_nll_m:.4f} ({time.monotonic() - t0:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )

    _, final_train_nll = _compute_natural_logitboost_residual(
        h_cur.reshape(-1, d_target), targets_flat, l_vq, chol_hess, step_eta=0.1
    )
    train_nll_trace.append(round(final_train_nll, 4))
    all_vq_receipts = vq_receipts + qkv_gu_receipts + readout_receipts
    vq_stats = summarize_vq_receipts(all_vq_receipts)

    # 5) Calibrate 1D final RMSNorm temperature scalar s* on held-out disjoint validation texts!
    val_flat_ids: list[int] = []
    for txt in corpus["val"]:
        val_flat_ids.extend(tokenizer.encode(txt.replace("<|endoftext|>", ""), add_special_tokens=False))
    val_seq_n = min(32, len(val_flat_ids) // (seq_len + 1))
    val_seqs = torch.tensor(val_flat_ids[: val_seq_n * (seq_len + 1)], dtype=torch.long).view(val_seq_n, seq_len + 1)

    # Run forward through the 100% VQ-quantized layers on val_seqs to pick optimal scalar temperature s*
    h_val = e_vq[val_seqs[:, :-1]]
    for l_idx in range(n_layers):
        wq_vq, wk_vq, wv_vq = layer_qkv_vq[l_idx]
        wg_vq, wu_vq = layer_gu_vq[l_idx]
        a_v = _forward_single_attn(h_val, wq_vq, wk_vq, wv_vq, cos_4d, sin_4d, n_heads)
        h_val = h_val + (a_v @ layer_o_vq[l_idx].T)
        hm_v = _rms_norm(h_val)
        z_v = F.silu(hm_v @ wg_vq.T) * (hm_v @ wu_vq.T)
        h_val = h_val + (z_v @ layer_d_vq[l_idx].T)

    h_val_rn = _rms_norm(h_val.reshape(-1, d_target))
    raw_val_logits = h_val_rn @ l_vq.T
    val_tgts = val_seqs[:, 1:].reshape(-1)
    best_temp = 1.0
    best_val_nll = 1e18
    for cand_s in [0.15, 0.22, 0.30, 0.40, 0.52, 0.65, 0.80, 0.95, 1.15, 1.40, 1.75, 2.20]:
        nll_s = float(F.cross_entropy(raw_val_logits * cand_s, val_tgts).item())
        if nll_s < best_val_nll:
            best_val_nll = nll_s
            best_temp = cand_s

    # 6) Assemble standard HuggingFace LlamaForCausalLM checkpoint from 100% VQ-decoded state dict!
    model = LlamaForCausalLM(llama_cfg)
    sd_out: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": e_vq.to(torch.bfloat16),
        "lm_head.weight": l_vq.to(torch.bfloat16),
        "model.norm.weight": torch.full((d_target,), best_temp, dtype=torch.bfloat16),
    }
    for l_idx in range(n_layers):
        p = f"model.layers.{l_idx}"
        wq_vq, wk_vq, wv_vq = layer_qkv_vq[l_idx]
        wg_vq, wu_vq = layer_gu_vq[l_idx]
        sd_out[f"{p}.input_layernorm.weight"] = torch.ones((d_target,), dtype=torch.bfloat16)
        sd_out[f"{p}.post_attention_layernorm.weight"] = torch.ones((d_target,), dtype=torch.bfloat16)
        sd_out[f"{p}.self_attn.q_proj.weight"] = wq_vq.to(torch.bfloat16)
        sd_out[f"{p}.self_attn.k_proj.weight"] = wk_vq.to(torch.bfloat16)
        sd_out[f"{p}.self_attn.v_proj.weight"] = wv_vq.to(torch.bfloat16)
        sd_out[f"{p}.self_attn.o_proj.weight"] = layer_o_vq[l_idx].to(torch.bfloat16)
        sd_out[f"{p}.mlp.gate_proj.weight"] = wg_vq.to(torch.bfloat16)
        sd_out[f"{p}.mlp.up_proj.weight"] = wu_vq.to(torch.bfloat16)
        sd_out[f"{p}.mlp.down_proj.weight"] = layer_d_vq[l_idx].to(torch.bfloat16)

    missing, unexpected = model.load_state_dict(sd_out, strict=True)
    assert not missing and not unexpected

    # Audit spectral novelty against donor pool
    sv_audit = audit_spectral_novelty_against_donors(sd_out, pool_info["sds"])
    assert sv_audit["max_exact_shape_sv_cosine"] < 0.85, f"SV cosine violation: {sv_audit}"
    assert vq_stats.global_relative_l2_distortion > 1e-3, "VQ distortion must exceed 1e-3"

    # Evaluate fast local disjoint thermometer
    local_metrics = evaluate_local_disjoint_thermometer(
        model, tokenizer, corpus["val"], corpus["val_induction"]
    )
    elapsed = round(time.monotonic() - t0, 2)

    provenance: dict[str, Any] = {
        "track_id": "track5_vq_codebook",
        "category": "A",
        "round": int(round_num),
        "preset": preset,
        "vq_codebook_used": True,
        "codebook_num_entries": int(vq_stats.total_codebook_entries),
        "vq_codebook_num_centroids": int(hp["num_centroids"]),
        "relative_quantization_distortion_l2": float(vq_stats.global_relative_l2_distortion),
        "vq_relative_l2_distortion": float(vq_stats.global_relative_l2_distortion),
        "bits_per_parameter": float(vq_stats.mean_bits_per_param),
        "subvector_dim": int(hp["subvec_dim"]),
        "num_vq_stages": int(hp["num_stages"]),
        "preserve_rope_2d_pairs": bool(hp["preserve_rope_pairs"]),
        "fisher_importance_weighted": bool(hp["use_fisher"]),
        "closed_loop_calibration": bool(hp["closed_loop"]),
        "post_compile_gradient_steps": 0,
        "target_architecture": {
            "model_type": "llama",
            "hidden_size": d_target,
            "intermediate_size": d_mlp,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "rope_theta": rope_theta,
            "final_norm_temperature": best_temp,
        },
        "target_behavioral_coordinates": {
            "donor_01_smollm_v1_instruct": z_w[0],
            "donor_02_smollm2_base": z_w[1],
            "donor_03_smollm2_step240k": z_w[2],
        },
        "per_component_vq_distortion_l2": vq_stats.per_component_distortion,
        "spectral_novelty_audit": sv_audit,
        "local_disjoint_thermometer": local_metrics,
        "train_nll_first_last": [train_nll_trace[0], train_nll_trace[-1]],
        "synthesis_wall_clock_sec": elapsed,
    }

    if not eval_local_only:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.to(torch.bfloat16)
        model.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(out_dir))
        (out_dir / "compile_provenance.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=True) + "\n"
        )
        # Also write detailed per-matrix VQ receipt summary (tiny ~15KB JSON, zero weight binaries)
        (out_dir / "vq_matrix_receipts.json").write_text(
            json.dumps([asdict(r) for r in all_vq_receipts], indent=2, ensure_ascii=True) + "\n"
        )

    del model, sd_out, pool_info
    gc.collect()
    return provenance


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize Track 5 VQ-Codebook Transformer.")
    parser.add_argument("--round", type=int, required=True, dest="round_num")
    parser.add_argument("--preset", type=str, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EVAL_SLOT_TRACK5,
    )
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    prov = synthesize_round_model(
        round_num=args.round_num,
        preset=args.preset,
        out_dir=args.out_dir,
        eval_local_only=args.local_only,
    )
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
