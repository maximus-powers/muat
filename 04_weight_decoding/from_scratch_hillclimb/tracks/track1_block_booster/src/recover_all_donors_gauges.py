#!/usr/bin/env python3
"""Recover exact full-rank O(576) layer-wise residual gauges M_{m, 0..30} for all 3 scrambled donors using short 3s MPS bursts."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HILLCLIMB_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HILLCLIMB_DIR))

from tools.probe_interface import (  # noqa: E402
    RUNTIME_ROOT,
    SCRAMBLED_ROOT,
    list_scrambled_donors,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_fast_mps_gauge import (  # noqa: E402
    FastBf16FrozenDonor,
    build_diverse_disjoint_corpus,
)
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import (  # noqa: E402
    init_backward_probe_gauges,
    mps_lock,
    orth_proj_f64,
    rms_norm,
)

GAUGE_CACHE_DIR = RUNTIME_ROOT / "eval_slot" / "track1" / "gauge_cache"


def recover_single_donor(
    did: str,
    cond_batches: torch.Tensor,
    sanity_ids: torch.Tensor,
    total_steps: int = 360,
    steps_per_burst: int = 12,
    peak_frob: float = 0.22,
    min_frob: float = 0.012,
) -> dict[str, float]:
    out_npz = GAUGE_CACHE_DIR / f"{did}.npz"
    sd = load_donor_weights(did)
    pif = load_donor_probe_interface(did)
    probe_ids = load_probe_tokens()
    theta = 100000.0 if "smollm2_base" in did else 10000.0

    m_init = init_backward_probe_gauges(sd, pif)
    m_cpu = [m_init[l].clone() for l in range(31)]
    ea_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]
    eas_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]

    probe_h_scr = [rms_norm(pif[f"layer_{l:02d}_in"].to(torch.float32)) for l in range(31)]
    top16_idx = pif["top16_logit_indices"].to(torch.long)
    top16_val = pif["top16_logit_values"].to(torch.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FastBf16FrozenDonor(sd, theta=theta)

    num_bursts = total_steps // steps_per_burst
    warmup = 20
    t0 = time.monotonic()
    step_global = 0
    s_nll = 20.0
    p_top1 = 0.0
    act_v = 1.0
    ce_v = 15.0

    for burst in range(num_bursts):
        tb = time.monotonic()
        with mps_lock():
            model.to(device)
            eye_d = torch.eye(576, dtype=torch.float32, device=device)
            m_dev = [m_cpu[l].to(dtype=torch.float32, device=device) for l in range(31)]
            ea_dev = [ea_cpu[l].to(device) for l in range(31)]
            eas_dev = [eas_cpu[l].to(device) for l in range(31)]

            p_ids_dev = probe_ids.to(dtype=torch.long, device=device).contiguous()
            p_h_dev = [x.to(device).contiguous() for x in probe_h_scr]
            t16_i_dev = top16_idx.to(dtype=torch.long, device=device).contiguous()
            t16_v_dev = top16_val.to(device).contiguous()

            for _ in range(steps_per_burst):
                step_global += 1
                if step_global <= warmup:
                    frob_cap = peak_frob * (step_global / warmup)
                else:
                    prog = (step_global - warmup) / max(1, total_steps - warmup)
                    frob_cap = min_frob + 0.5 * (peak_frob - min_frob) * (1.0 + math.cos(math.pi * prog))

                ridx = torch.randint(0, cond_batches.shape[0], (8,))
                c_batch = cond_batches[ridx].to(dtype=torch.long, device=device).contiguous()

                # Allow gentle M_30 refinement in final 25% of steps (to compensate absorbed model.norm spectral nuance)
                train_m30 = step_global > int(0.75 * total_steps)
                m_leaf = [m_dev[0]]
                for l in range(1, 30):
                    m_leaf.append(m_dev[l].detach().requires_grad_(True))
                m_leaf.append(m_dev[30].detach().requires_grad_(train_m30))

                logits_c = model.forward_with_m(c_batch, m_leaf, return_probe_states=False)
                loss_ce = F.cross_entropy(logits_c[:, :-1, :].reshape(-1, 49152), c_batch[:, 1:].reshape(-1))

                logits_p, states_q0 = model.forward_with_m(p_ids_dev, m_leaf, return_probe_states=True)
                loss_act = sum(
                    F.mse_loss(rms_norm(states_q0[l].to(torch.float32).reshape(256, 576)) @ m_leaf[l].T, p_h_dev[l])
                    for l in range(1, 31)
                ) / 30.0

                lp_last4 = logits_p[:, -4:, :].reshape(256, 49152)
                loss_top16 = F.kl_div(
                    F.log_softmax(torch.gather(lp_last4, 1, t16_i_dev), dim=-1),
                    F.softmax(t16_v_dev, dim=-1),
                    reduction="batchmean",
                )

                loss = loss_ce + 10.0 * loss_act + 1.5 * loss_top16
                if not torch.isfinite(loss):
                    break
                loss.backward()

                with torch.no_grad():
                    bc1 = 1.0 - 0.9 ** step_global
                    bc2 = 1.0 - 0.98 ** step_global
                    max_l = 31 if train_m30 else 30
                    for l in range(1, max_l):
                        g = m_leaf[l].grad
                        if g is None or not torch.isfinite(g).all():
                            continue
                        ml = m_dev[l]
                        skew_g = 0.5 * (g @ ml.T - ml @ g.T)
                        ea_dev[l].mul_(0.9).add_(skew_g, alpha=0.1)
                        eas_dev[l].mul_(0.98).addcmul_(skew_g, skew_g, value=0.02)
                        adam_dir = (ea_dev[l] / bc1) / ((eas_dev[l] / bc2).sqrt() + 1e-8)
                        skew_step = 0.5 * (adam_dir - adam_dir.T)
                        sn = float(skew_step.norm().item())
                        if sn > 1e-8:
                            cap_l = frob_cap * (0.15 if l == 30 else 1.0)
                            step_mag = min(cap_l, 0.008 * sn)
                            omega = -skew_step * (step_mag / sn)
                            om2 = omega @ omega
                            exp_om = eye_d + omega + 0.5 * om2 + (1.0 / 6.0) * (om2 @ omega) + (1.0 / 24.0) * (om2 @ om2)
                            m_new = exp_om @ ml
                            m_dev[l] = 0.5 * m_new @ (3.0 * eye_d - m_new.T @ m_new)

            eval_now = ((burst + 1) % 5 == 0) or (burst == 0) or (burst == num_bursts - 1)
            with torch.no_grad():
                ce_v = float(loss_ce.item())
                act_v = float(loss_act.item())
                if eval_now:
                    s_logits = model.forward_with_m(sanity_ids.to(device), m_dev)
                    s_nll = float(F.cross_entropy(s_logits[0, :-1], sanity_ids.to(device)[0, 1:]).item())
                    p_logits = model.forward_with_m(p_ids_dev, m_dev)[:, -4:, :].reshape(256, -1)
                    p_top1 = float((p_logits.argmax(dim=-1) == t16_i_dev[:, 0]).float().mean().item())
                for l in range(1, 31):
                    m_cpu[l] = m_dev[l].cpu().to(torch.float64)
                    ea_cpu[l] = ea_dev[l].cpu()
                    eas_cpu[l] = eas_dev[l].cpu()

            model.to("cpu")
            del m_dev, ea_dev, eas_dev

        # Exact float64 orthogonal projection outside GPU lock + brief yield for sibling tracks
        eye64 = torch.eye(576, dtype=torch.float64)
        for l in range(1, 31):
            ml64 = m_cpu[l]
            for _ in range(3):
                ml64 = 0.5 * ml64 @ (3.0 * eye64 - ml64.T @ ml64)
            # Fallback to gesvd if ever drifted > 1e-4
            if float((ml64.T @ ml64 - eye64).abs().max().item()) > 1e-4:
                ml64 = orth_proj_f64(ml64)
            m_cpu[l] = ml64

        if eval_now:
            print(
                f"[{did}] burst {burst+1:02d}/{num_bursts} (step {step_global:3d}, burst={time.monotonic()-tb:.1f}s, tot={time.monotonic()-t0:.1f}s): "
                f"cond_CE={ce_v:.3f}, act_mse={act_v:.5f}, probe_top1={p_top1:.4f}, "
                f"SANITY PPL={math.exp(min(s_nll, 20.0)):.2f} (NLL={s_nll:.3f})",
                flush=True,
            )
        time.sleep(0.04)

    GAUGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        **{f"M_{l:02d}": m_cpu[l].numpy() for l in range(31)},
    )
    res = {
        "donor_id": did,
        "sanity_ppl": round(math.exp(min(s_nll, 20.0)), 4),
        "sanity_nll": round(s_nll, 4),
        "probe_top1": round(p_top1, 4),
        "act_mse": round(act_v, 6),
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    print("SAVED GAUGES:", out_npz, res, flush=True)
    return res


def main() -> None:
    donors = [d["donor_id"] for d in list_scrambled_donors()]
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))
    cond_batches = build_diverse_disjoint_corpus(tok, seq_len=96)
    sanity_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)
    print(f"Conditioning corpus ready: {tuple(cond_batches.shape)}", flush=True)

    summaries = []
    for did in donors:
        summaries.append(
            recover_single_donor(
                did,
                cond_batches=cond_batches,
                sanity_ids=sanity_ids,
                total_steps=360,
                steps_per_burst=12,
                peak_frob=0.22,
                min_frob=0.012,
            )
        )
    print("\n=== ALL 3 DONOR GAUGES RECOVERED ===")
    for s in summaries:
        print(" ", s)


if __name__ == "__main__":
    main()
