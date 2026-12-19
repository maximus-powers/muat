#!/usr/bin/env python3
"""Test Riemannian O(576) gauge basin convergence from 256-probe initialization on frozen donor_02 weights using strictly disjoint Python stdlib + synthetic conditioning text."""

from __future__ import annotations

import bisect
import collections
import contextlib
import datetime
import difflib
import fcntl
import fractions
import heapq
import inspect
import json
import math
import pathlib
import pprint
import statistics
import sys
import textwrap
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

HILLCLIMB_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HILLCLIMB_DIR))

from tools.probe_interface import (  # noqa: E402
    RUNTIME_ROOT,
    SCRAMBLED_ROOT,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402

MPS_LOCK_PATH = RUNTIME_ROOT / "mps_gpu.lock"

SYNTHETIC_DISJOINT_PARAGRAPHS = [
    "In linear algebra, the singular value decomposition factors any real matrix into two orthogonal matrices and a nonnegative diagonal matrix.",
    "Thermodynamics describes how thermal energy moves between physical systems and how heat performs mechanical work.",
    "When a carpenter cuts a wooden board of length 96 inches into 8 equal pieces, each piece measures 12 inches long.",
    "A hash table maps keys to array buckets using a deterministic hash function so average lookup time remains constant.",
    "Ocean currents redistribute solar heat from equatorial waters toward polar latitudes and moderate coastal climates.",
    "If three identical pumps fill a storage tank of 450 liters in 15 minutes, one pump fills 10 liters per minute.",
    "Cellular respiration oxidizes glucose molecules inside mitochondria to synthesize adenosine triphosphate for metabolic processes.",
    "Compilers translate high-level source code through lexical analysis, parsing, semantic checking, optimization, and code generation.",
]


@contextlib.contextmanager
def mps_lock():
    MPS_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = MPS_LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def orth_proj_f64(m: torch.Tensor) -> torch.Tensor:
    import scipy.linalg

    # scipy.linalg.svd(lapack_driver='gesvd') returns exact 1e-15 orthonormal U and Vt even on rank-deficient matrices!
    u_np, _, vt_np = scipy.linalg.svd(m.detach().cpu().to(torch.float64).numpy(), full_matrices=False, lapack_driver="gesvd")
    return torch.from_numpy(u_np @ vt_np).to(dtype=torch.float64)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], dim=-1)


def build_disjoint_conditioning_batches(tok, seq_len: int = 128) -> torch.Tensor:
    """Build strictly disjoint conditioning token chunks from Python 3.12 stdlib modules + synthetic prose."""
    chunks: list[str] = list(SYNTHETIC_DISJOINT_PARAGRAPHS)
    for mod in (json, collections, fractions, statistics, difflib, heapq, bisect, textwrap, datetime, pathlib, pprint):
        try:
            src = inspect.getsource(mod)
            chunks.append(src[:12000])
        except OSError:
            pass
    corpus = "\n\n".join(chunks)
    ids = tok.encode(corpus, add_special_tokens=False)
    n_seqs = len(ids) // seq_len
    arr = torch.tensor(ids[: n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)
    return arr


class FrozenDonorGaugeModel(nn.Module):
    """100% frozen scrambled donor weights; ONLY orthogonal matrices M_1..M_30 in O(576) are parameterized via Cayley skew matrices."""

    def __init__(self, sd: dict[str, torch.Tensor], m_init: dict[int, torch.Tensor], theta: float) -> None:
        super().__init__()
        self.theta = theta
        self.register_buffer("emb", sd["model.embed_tokens.weight"].to(torch.float32))
        self.register_buffer("lmh", sd["lm_head.weight"].to(torch.float32))

        for l in range(30):
            p = f"model.layers.{l}"
            for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                self.register_buffer(f"l{l}_{k}", sd[f"{p}.self_attn.{k}.weight"].to(torch.float32))
            for k in ("gate_proj", "up_proj", "down_proj"):
                self.register_buffer(f"l{l}_{k}", sd[f"{p}.mlp.{k}.weight"].to(torch.float32))

        # Base orthogonal initializations M_l = Q_l @ Q_0^T (M_0 = I fixed, M_1..M_30 learnable skew perturbations!)
        self.register_buffer("eye", torch.eye(576, dtype=torch.float32))
        for l in range(1, 31):
            self.register_buffer(f"m_base_{l}", m_init[l].to(torch.float32))
        # Parameterize M_l = cayley(B_l - B_l^T) @ M_base_l for l=1..29 (keep M_30 fixed or lightly refineable)
        self.skews = nn.ParameterList([nn.Parameter(torch.zeros(576, 576, dtype=torch.float32)) for _ in range(30)])

    def get_m(self, l: int) -> torch.Tensor:
        if l == 0:
            return self.eye
        b = self.skews[l - 1]
        a = 0.5 * (b - b.T)
        # 4th-order Neumann/Padé or exact solve for (I + A)^{-1} (I - A)
        # Note: torch.linalg.solve on CPU or MPS; on MPS, Padé (I - A + A^2/2...) or CPU solve?
        # Even simpler and exact on MPS without linalg.solve fallback:
        # Wait: let's check if Cayley via 2-step Schulz or matrix_exp / QR works on MPS, OR compute M_1..M_30 on CPU (30 x 576x576 takes 4ms!) and move 30 matrices to MPS!!
        raise NotImplementedError

    def forward_with_m_list(self, input_ids: torch.Tensor, m_list: list[torch.Tensor], return_probe_states: bool = False):
        # m_list[0..30]: each [576, 576] on same device as input_ids
        h = self.emb[input_ids]  # [B, T, 576] in Q_0
        B, T, _ = h.shape
        dev = h.device
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))
        freqs = torch.outer(torch.arange(T, dtype=torch.float32, device=dev), inv_freq)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :]
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)[None, None, :, :]

        states_q0 = [h[:, -4:, :]] if return_probe_states else []
        for l in range(30):
            ml_in = m_list[l]       # [576, 576]
            ml_out = m_list[l + 1]  # [576, 576]
            hn_scr = rms_norm(h) @ ml_in.T  # in Q_l!

            wq = getattr(self, f"l{l}_q_proj")
            wk = getattr(self, f"l{l}_k_proj")
            wv = getattr(self, f"l{l}_v_proj")
            wo = getattr(self, f"l{l}_o_proj")
            wg = getattr(self, f"l{l}_gate_proj")
            wu = getattr(self, f"l{l}_up_proj")
            wd = getattr(self, f"l{l}_down_proj")

            q = (hn_scr @ wq.T).view(B, T, 9, 64).transpose(1, 2)
            k = (hn_scr @ wk.T).view(B, T, 3, 64).transpose(1, 2)
            v = (hn_scr @ wv.T).view(B, T, 3, 64).transpose(1, 2)
            qr = q * cos + rotate_half(q) * sin
            kr = (k * cos + rotate_half(k) * sin).repeat_interleave(3, dim=1)
            vr = v.repeat_interleave(3, dim=1)
            sc = (qr @ kr.transpose(-2, -1)) / 8.0
            sc = sc.masked_fill(mask, -1e9)
            aw = torch.softmax(sc, dim=-1)
            attn_scr = (aw @ vr).transpose(1, 2).reshape(B, T, 576) @ wo.T  # in Q_{l+1}
            h = h + attn_scr @ ml_out  # back in Q_0!

            hmn_scr = rms_norm(h) @ ml_in.T  # in Q_l!
            mlp_scr = (F.silu(hmn_scr @ wg.T) * (hmn_scr @ wu.T)) @ wd.T  # in Q_{l+1}
            h = h + mlp_scr @ ml_out  # back in Q_0!
            if return_probe_states:
                states_q0.append(h[:, -4:, :])

        logits = (rms_norm(h) @ m_list[30].T) @ self.lmh.T
        return (logits, states_q0) if return_probe_states else logits


def init_backward_probe_gauges(sd: dict[str, torch.Tensor], pif: dict[str, torch.Tensor]) -> dict[int, torch.Tensor]:
    emb = sd["model.embed_tokens.weight"].to(torch.float64)
    lmh = sd["lm_head.weight"].to(torch.float64)
    m30 = orth_proj_f64(lmh.T @ emb)
    m_map: dict[int, torch.Tensor] = {0: torch.eye(576, dtype=torch.float64), 30: m30}
    cur_h_q0 = pif["layer_30_in"].to(torch.float64) @ m30
    for l in range(29, 0, -1):
        hl_scr = pif[f"layer_{l:02d}_in"].to(torch.float64)
        p = f"model.layers.{l}"
        wg = sd[f"{p}.mlp.gate_proj.weight"].to(torch.float64)
        wu = sd[f"{p}.mlp.up_proj.weight"].to(torch.float64)
        wd = sd[f"{p}.mlp.down_proj.weight"].to(torch.float64)
        mlp_scr = (F.silu(rms_norm(hl_scr) @ wg.T) * (rms_norm(hl_scr) @ wu.T)) @ wd.T
        target_hl_q0 = cur_h_q0 - (mlp_scr @ m_map[l + 1])
        m_map[l] = orth_proj_f64(hl_scr.T @ target_hl_q0)
        cur_h_q0 = hl_scr @ m_map[l]
    return m_map


def main() -> None:
    did = "donor_02_smollm2_base"
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / did))
    sd = load_donor_weights(did)
    pif = load_donor_probe_interface(did)
    probe_ids = load_probe_tokens()
    cond_batches = build_disjoint_conditioning_batches(tok, seq_len=96)
    print(f"Disjoint conditioning batches: {tuple(cond_batches.shape)} ({cond_batches.numel()} tokens)")

    m_init = init_backward_probe_gauges(sd, pif)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Maintain exact O(576) matrices M_1..M_30 on CPU float64; optimize via Riemannian Adam in tangent space (skew-symmetric)!
    m_cur = [m_init[l].clone() for l in range(31)]  # float64 on CPU

    # Adam moments on tangent space R^{576x576} (for l=1..30)
    exp_avg = [torch.zeros(576, 576, dtype=torch.float64) for _ in range(31)]
    exp_avg_sq = [torch.zeros(576, 576, dtype=torch.float64) for _ in range(31)]
    beta1, beta2 = 0.9, 0.99
    lr = 1.5e-2

    probe_h_scr = [pif[f"layer_{l:02d}_in"].to(torch.float32) for l in range(31)]
    top16_idx = pif["top16_logit_indices"].to(torch.long)
    top16_val = pif["top16_logit_values"].to(torch.float32)

    sanity_text = "\n\n".join(SANITY_TEXTS)
    sanity_ids = torch.tensor(tok.encode(sanity_text, add_special_tokens=False), dtype=torch.long).unsqueeze(0)

    model = FrozenDonorGaugeModel(sd, m_init, theta=100000.0)
    t_start = time.monotonic()

    # Run 6 short bursts of 30 steps each (releasing mps_gpu.lock + empty_cache between bursts!)
    step_global = 0
    for burst in range(6):
        with mps_lock():
            model.to(device)
            p_ids_dev = probe_ids.to(device)
            p_h_dev = [x.to(device) for x in probe_h_scr]
            t16_i_dev = top16_idx.to(device)
            t16_v_dev = top16_val.to(device)

            for _ in range(30):
                step_global += 1
                batch_idx = torch.randint(0, cond_batches.shape[0], (8,))
                c_batch = cond_batches[batch_idx].to(device)  # [8, 96]

                m_leaf = [m_cur[0].to(dtype=torch.float32, device=device)]
                for l in range(1, 31):
                    ml = m_cur[l].to(dtype=torch.float32, device=device).detach().requires_grad_(True)
                    m_leaf.append(ml)

                # 1. Self-consistency CE loss on disjoint conditioning batch
                logits_c = model.forward_with_m_list(c_batch, m_leaf, return_probe_states=False)
                loss_ce = F.cross_entropy(logits_c[:, :-1, :].reshape(-1, 49152), c_batch[:, 1:].reshape(-1))

                # 2. Exact probe activation + top-16 logit distillation loss on neutral probe_ids
                logits_p, states_q0 = model.forward_with_m_list(p_ids_dev, m_leaf, return_probe_states=True)
                loss_act = torch.tensor(0.0, device=device)
                for l in range(1, 31):
                    pred_scr = states_q0[l].reshape(256, 576) @ m_leaf[l].T
                    ref_scr = p_h_dev[l]
                    loss_act = loss_act + ((pred_scr - ref_scr) ** 2).sum() / (ref_scr ** 2).sum().clamp(min=1.0)
                loss_act = loss_act / 30.0

                lp_last4 = logits_p[:, -4:, :].reshape(256, 49152)
                gathered_lp = torch.gather(lp_last4, 1, t16_i_dev)
                loss_top16 = F.kl_div(
                    F.log_softmax(gathered_lp, dim=-1),
                    F.softmax(t16_v_dev, dim=-1),
                    reduction="batchmean",
                )

                total_loss = loss_ce + 2.0 * loss_act + 1.0 * loss_top16
                total_loss.backward()

                # Riemannian Adam update + exact polar/SVD orthogonal retraction on CPU float64!
                for l in range(1, 31):
                    # Keep M_30 gentle lr (already ~0.9965 accurate)
                    lr_l = lr * (0.1 if l == 30 else 1.0)
                    g_euc = m_leaf[l].grad.detach().cpu().to(torch.float64)
                    ml_cpu = m_cur[l]
                    # Project Euclidean gradient onto tangent space T_{M} O(d): G_riem = 0.5 * (G - M G^T M)
                    g_riem = 0.5 * (g_euc - ml_cpu @ g_euc.T @ ml_cpu)
                    exp_avg[l].mul_(beta1).add_(g_riem, alpha=1.0 - beta1)
                    exp_avg_sq[l].mul_(beta2).addcmul_(g_riem, g_riem, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_global
                    bc2 = 1.0 - beta2 ** step_global
                    step_dir = (exp_avg[l] / bc1) / ((exp_avg_sq[l] / bc2).sqrt() + 1e-8)
                    # Retract onto O(576) in float64!
                    m_cur[l] = orth_proj_f64(ml_cpu - lr_l * step_dir)

            # Evaluate held-out SANITY_TEXTS PPL & probe top-1 at end of burst!
            with torch.no_grad():
                m_eval = [m_cur[l].to(dtype=torch.float32, device=device) for l in range(31)]
                s_logits = model.forward_with_m_list(sanity_ids.to(device), m_eval)
                s_nll = float(F.cross_entropy(s_logits[0, :-1], sanity_ids.to(device)[0, 1:]).item())
                p_logits = model.forward_with_m_list(p_ids_dev, m_eval)[:, -4:, :].reshape(256, -1)
                p_top1 = float((p_logits.argmax(dim=-1) == t16_i_dev[:, 0]).float().mean().item())

            model.to("cpu")

        print(
            f"Burst {burst+1}/6 (step {step_global}, {time.monotonic()-t_start:.1f}s): "
            f"cond_CE={float(loss_ce.item()):.3f}, act_err={float(loss_act.item()):.4f}, "
            f"probe_top1={p_top1:.4f}, HELD-OUT SANITY PPL={math.exp(min(s_nll, 20.0)):.2f} (NLL={s_nll:.3f})"
        )


if __name__ == "__main__":
    main()
