#!/usr/bin/env python3
"""Fast bfloat16-MPS / float64-CPU Riemannian O(576) zipper gauge recovery on frozen scrambled donors using strictly disjoint conditioning texts."""

from __future__ import annotations

import bisect
import collections
import datetime
import difflib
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

import numpy as np
import scipy
import scipy.linalg
import scipy.optimize
import scipy.spatial
import scipy.special
import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

HILLCLIMB_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HILLCLIMB_DIR))

from tools.probe_interface import (  # noqa: E402
    SCRAMBLED_ROOT,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import (  # noqa: E402
    SYNTHETIC_DISJOINT_PARAGRAPHS,
    init_backward_probe_gauges,
    mps_lock,
)


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.to(torch.float32)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    return torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], dim=-1)


def build_diverse_disjoint_corpus(tok, seq_len: int = 96) -> torch.Tensor:
    """Strictly benchmark-disjoint corpus: scientific English docstrings (numpy/scipy) + Python stdlib + synthetic prose."""
    texts: list[str] = list(SYNTHETIC_DISJOINT_PARAGRAPHS) * 3
    # Extract clean English scientific & mathematical docstrings from numpy & scipy (100% local, zero eval overlap!)
    for pkg in (np, np.linalg, scipy.linalg, scipy.optimize, scipy.stats, scipy.special, scipy.spatial):
        for _, obj in inspect.getmembers(pkg):
            doc = inspect.getdoc(obj)
            if doc and len(doc) > 200:
                texts.append(doc[:3000])
            if len(texts) > 260:
                break
    # Add moderate Python stdlib code (~20% of corpus so Python syntax is also excited without dominating English)
    for mod in (fractions, statistics, difflib, heapq, bisect, textwrap):
        try:
            texts.append(inspect.getsource(mod)[:8000])
        except OSError:
            pass

    full = "\n\n".join(texts)
    ids = tok.encode(full, add_special_tokens=False)
    # Cap at ~120,000 diverse tokens for fast shuffling
    ids = ids[:120000]
    n_seqs = len(ids) // seq_len
    return torch.tensor(ids[: n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)


class FastBf16FrozenDonor(nn.Module):
    """100% frozen scrambled donor in bfloat16; takes float32/bfloat16 orthogonal gauges M_0..M_30."""

    def __init__(self, sd: dict[str, torch.Tensor], theta: float) -> None:
        super().__init__()
        self.theta = theta
        self.register_buffer("emb", sd["model.embed_tokens.weight"].to(torch.bfloat16))
        self.register_buffer("lmh", sd["lm_head.weight"].to(torch.bfloat16))
        for l in range(30):
            p = f"model.layers.{l}"
            for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                self.register_buffer(f"l{l}_{k}", sd[f"{p}.self_attn.{k}.weight"].to(torch.bfloat16))
            for k in ("gate_proj", "up_proj", "down_proj"):
                self.register_buffer(f"l{l}_{k}", sd[f"{p}.mlp.{k}.weight"].to(torch.bfloat16))

    def forward_with_m(self, input_ids: torch.Tensor, m_list: list[torch.Tensor], return_probe_states: bool = False):
        h = self.emb[input_ids]  # [B, T, 576] bf16
        B, T, _ = h.shape
        dev = h.device
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))
        freqs = torch.outer(torch.arange(T, dtype=torch.float32, device=dev), inv_freq)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[None, None, :, :].to(torch.bfloat16)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[None, None, :, :].to(torch.bfloat16)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)[None, None, :, :]

        m_bf16 = [m.to(torch.bfloat16) for m in m_list]
        states_q0 = [h[:, -4:, :]] if return_probe_states else []

        for l in range(30):
            ml_in = m_bf16[l]
            ml_out = m_bf16[l + 1]
            hn_scr = rms_norm(h) @ ml_in.T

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
            # Compute attention softmax in float32 with finite mask (-1e4) to prevent ANY MPS NaN!
            sc = (qr.to(torch.float32) @ kr.to(torch.float32).transpose(-2, -1)) * (1.0 / 8.0)
            sc = sc.masked_fill(mask, -1e4)
            aw = torch.softmax(sc, dim=-1).to(torch.bfloat16)
            attn_scr = (aw @ vr).transpose(1, 2).reshape(B, T, 576) @ wo.T
            h = h + attn_scr @ ml_out

            hmn_scr = rms_norm(h) @ ml_in.T
            mlp_scr = (F.silu(hmn_scr @ wg.T) * (hmn_scr @ wu.T)) @ wd.T
            h = h + mlp_scr @ ml_out
            if return_probe_states:
                states_q0.append(h[:, -4:, :])

        logits = ((rms_norm(h) @ m_bf16[30].T) @ self.lmh.T).to(torch.float32)
        return (logits, states_q0) if return_probe_states else logits


def recover_donor_gauges(
    did: str,
    total_steps: int = 400,
    steps_per_burst: int = 25,
    max_frob_step: float = 0.08,
) -> list[torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / did))
    sd = load_donor_weights(did)
    pif = load_donor_probe_interface(did)
    probe_ids = load_probe_tokens()
    theta = 100000.0 if "smollm2_base" in did else 10000.0

    cond_batches = build_diverse_disjoint_corpus(tok, seq_len=96)
    print(f"[{did}] Diverse disjoint conditioning batches: {tuple(cond_batches.shape)} ({cond_batches.numel()} tokens)")

    m_init = init_backward_probe_gauges(sd, pif)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    m_cpu = [m_init[l].clone() for l in range(31)]  # float64
    exp_avg_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]
    exp_avg_sq_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]

    probe_h_scr = [pif[f"layer_{l:02d}_in"].to(torch.float32) for l in range(31)]
    top16_idx = pif["top16_logit_indices"].to(torch.long)
    top16_val = pif["top16_logit_values"].to(torch.float32)
    sanity_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)

    model = FastBf16FrozenDonor(sd, theta=theta)
    num_bursts = total_steps // steps_per_burst
    warmup = 25
    beta1, beta2 = 0.9, 0.98
    t0 = time.monotonic()
    step_global = 0

    for burst in range(num_bursts):
        tb = time.monotonic()
        with mps_lock():
            model.to(device)
            eye_d = torch.eye(576, dtype=torch.float32, device=device)
            m_dev = [m_cpu[l].to(dtype=torch.float32, device=device) for l in range(31)]
            ea_dev = [exp_avg_cpu[l].to(device) for l in range(31)]
            eas_dev = [exp_avg_sq_cpu[l].to(device) for l in range(31)]

            p_ids_dev = probe_ids.to(device)
            p_h_dev = [x.to(device) for x in probe_h_scr]
            t16_i_dev = top16_idx.to(device)
            t16_v_dev = top16_val.to(device)

            aborted = False
            for _ in range(steps_per_burst):
                step_global += 1
                if step_global <= warmup:
                    frob_cap = max_frob_step * (step_global / warmup)
                else:
                    prog = (step_global - warmup) / max(1, total_steps - warmup)
                    frob_cap = 0.005 + 0.5 * (max_frob_step - 0.005) * (1.0 + math.cos(math.pi * prog))

                b_idx = torch.randint(0, cond_batches.shape[0], (8,))
                c_batch = cond_batches[b_idx].to(device)

                # Keep M_0 = I and M_30 frozen (exact vocab anchors!) for first 75% of steps, tiny polish at end
                train_m30 = step_global > int(0.75 * total_steps)
                m_leaf = [m_dev[0]]
                for l in range(1, 30):
                    m_leaf.append(m_dev[l].detach().requires_grad_(True))
                m_leaf.append(m_dev[30].detach().requires_grad_(train_m30))

                logits_c = model.forward_with_m(c_batch, m_leaf, return_probe_states=False)
                loss_ce = F.cross_entropy(logits_c[:, :-1, :].reshape(-1, 49152), c_batch[:, 1:].reshape(-1))

                logits_p, states_q0 = model.forward_with_m(p_ids_dev, m_leaf, return_probe_states=True)
                loss_act = torch.tensor(0.0, device=device)
                for l in range(1, 31):
                    pred_scr = rms_norm(states_q0[l].to(torch.float32).reshape(256, 576)) @ m_leaf[l].T
                    ref_scr = rms_norm(p_h_dev[l])
                    loss_act = loss_act + F.mse_loss(pred_scr, ref_scr)
                loss_act = loss_act / 30.0

                lp_last4 = logits_p[:, -4:, :].reshape(256, 49152)
                gathered_lp = torch.gather(lp_last4, 1, t16_i_dev)
                loss_top16 = F.kl_div(
                    F.log_softmax(gathered_lp, dim=-1),
                    F.softmax(t16_v_dev, dim=-1),
                    reduction="batchmean",
                )

                loss = loss_ce + 4.0 * loss_act + 2.0 * loss_top16
                if not torch.isfinite(loss):
                    print(f"Non-finite loss at step {step_global}: ce={loss_ce.item()}, act={loss_act.item()}")
                    aborted = True
                    break
                loss.backward()

                with torch.no_grad():
                    bc1 = 1.0 - beta1 ** step_global
                    bc2 = 1.0 - beta2 ** step_global
                    max_l = 31 if train_m30 else 30
                    for l in range(1, max_l):
                        g = m_leaf[l].grad
                        if g is None or not torch.all(torch.isfinite(g)):
                            continue
                        ml = m_dev[l]
                        skew_g = 0.5 * (g @ ml.T - ml @ g.T)
                        ea_dev[l].mul_(beta1).add_(skew_g, alpha=1.0 - beta1)
                        eas_dev[l].mul_(beta2).addcmul_(skew_g, skew_g, value=1.0 - beta2)
                        adam_dir = (ea_dev[l] / bc1) / ((eas_dev[l] / bc2).sqrt() + 1e-8)
                        skew_step = 0.5 * (adam_dir - adam_dir.T)
                        cap_l = frob_cap * (0.15 if l == 30 else 1.0)
                        sn = float(skew_step.norm().item())
                        # Note: unconstrained 576x576 Adam skew has norm ~24; scale gently by cap_l
                        omega = -skew_step * (cap_l / max(sn, 1e-8))
                        om2 = omega @ omega
                        exp_om = eye_d + omega + 0.5 * om2 + (1.0 / 6.0) * (om2 @ omega) + (1.0 / 24.0) * (om2 @ om2)
                        m_new = exp_om @ ml
                        m_dev[l] = 0.5 * m_new @ (3.0 * eye_d - m_new.T @ m_new)

            if aborted:
                model.to("cpu")
                break

            with torch.no_grad():
                s_logits = model.forward_with_m(sanity_ids.to(device), m_dev)
                s_nll = float(F.cross_entropy(s_logits[0, :-1], sanity_ids.to(device)[0, 1:]).item())
                p_logits = model.forward_with_m(p_ids_dev, m_dev)[:, -4:, :].reshape(256, -1)
                p_top1 = float((p_logits.argmax(dim=-1) == t16_i_dev[:, 0]).float().mean().item())
                ce_val = float(loss_ce.item())
                act_val = float(loss_act.item())
                for l in range(1, 31):
                    m_cpu[l] = m_dev[l].cpu().to(torch.float64)
                    exp_avg_cpu[l] = ea_dev[l].cpu()
                    exp_avg_sq_cpu[l] = eas_dev[l].cpu()

            model.to("cpu")
            del m_dev, ea_dev, eas_dev

        eye64 = torch.eye(576, dtype=torch.float64)
        for l in range(1, 31):
            ml64 = m_cpu[l]
            for _ in range(3):
                ml64 = 0.5 * ml64 @ (3.0 * eye64 - ml64.T @ ml64)
            m_cpu[l] = ml64

        if (burst + 1) % 2 == 0 or burst == 0 or burst == num_bursts - 1:
            print(
                f"[{did}] Burst {burst+1:02d}/{num_bursts} (step {step_global:3d}, burst={time.monotonic()-tb:.1f}s, tot={time.monotonic()-t0:.1f}s): "
                f"cond_CE={ce_val:.3f}, act_err={act_val:.4f}, probe_top1={p_top1:.4f}, "
                f"HELD-OUT SANITY PPL={math.exp(min(s_nll, 20.0)):.2f} (NLL={s_nll:.3f})"
            )

    return m_cpu


if __name__ == "__main__":
    recover_donor_gauges("donor_02_smollm2_base", total_steps=400, steps_per_burst=25, max_frob_step=0.25)
