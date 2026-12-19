#!/usr/bin/env python3
"""Fast zero-sync O(576)-equivariant Riemannian Momentum polish across all 3 donors on 1.6M non-repeating English+math+code tokens (wiping out numpy ufunc bias)."""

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
    SCRAMBLED_ROOT,
    list_scrambled_donors,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)
from tracks.track1_block_booster.src.recover_all_donors_gauges import GAUGE_CACHE_DIR  # noqa: E402
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_fast_mps_gauge import FastBf16FrozenDonor  # noqa: E402
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import (  # noqa: E402
    mps_lock,
    orth_proj_f64,
    rms_norm,
)
from tracks.track1_block_booster.src.test_singlepass_2m_english import build_2m_singlepass_corpus  # noqa: E402


def eval_heldout_nll(model: FastBf16FrozenDonor, m_dev: list[torch.Tensor], eval_seqs: torch.Tensor, sanity_ids: torch.Tensor, device: torch.device) -> tuple[float, float]:
    with torch.no_grad():
        s_logits = model.forward_with_m(sanity_ids.to(device), m_dev, False)
        s_nll = float(F.cross_entropy(s_logits[0, :-1], sanity_ids.to(device)[0, 1:]).item())
        e_logits = model.forward_with_m(eval_seqs.to(device), m_dev, False)
        e_nll = float(F.cross_entropy(e_logits[:, :-1].reshape(-1, 49152), eval_seqs.to(device)[:, 1:].reshape(-1)).item())
    return e_nll, s_nll


def polish_one_donor(
    did: str,
    train_stream: torch.Tensor,
    val_seqs: torch.Tensor,
    sanity_ids: torch.Tensor,
    cursor_start: int,
    total_steps: int = 120,
    steps_per_burst: int = 12,
    batch_size: int = 14,
    peak_lr: float = 0.24,
    min_lr: float = 0.03,
) -> dict[str, float]:
    npz_path = GAUGE_CACHE_DIR / f"{did}.npz"
    sd = load_donor_weights(did)
    pif = load_donor_probe_interface(did)
    probe_ids = load_probe_tokens()
    theta = 100000.0 if "smollm2_base" in did else 10000.0

    data = np.load(npz_path)
    m_cpu = [torch.from_numpy(data[f"M_{l:02d}"]).to(torch.float64) for l in range(31)]
    vel_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]
    rms_cpu = [torch.tensor(0.0, dtype=torch.float32) for _ in range(31)]

    probe_h_scr = [rms_norm(pif[f"layer_{l:02d}_in"].to(torch.float32)) for l in range(31)]
    top16_idx = pif["top16_logit_indices"].to(torch.long)
    top16_val = pif["top16_logit_values"].to(torch.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FastBf16FrozenDonor(sd, theta=theta)

    with mps_lock():
        model.to(device)
        m_d0 = [m_cpu[l].to(dtype=torch.float32, device=device) for l in range(31)]
        init_val_nll, init_san_nll = eval_heldout_nll(model, m_d0, val_seqs, sanity_ids, device)
        model.to("cpu")

    best_score = 0.6 * init_val_nll + 0.4 * init_san_nll
    best_val_nll = init_val_nll
    best_san_nll = init_san_nll
    best_m = [m.clone() for m in m_cpu]
    print(
        f"[{did}] Init heldout_PPL={math.exp(min(init_val_nll, 15.0)):.2f}, sanity_PPL={math.exp(min(init_san_nll, 15.0)):.2f}",
        flush=True,
    )

    cursor = cursor_start
    step_global = 0
    num_bursts = total_steps // steps_per_burst
    t0 = time.monotonic()

    for burst in range(num_bursts):
        tb = time.monotonic()
        with mps_lock():
            model.to(device)
            eye_d = torch.eye(576, dtype=torch.float32, device=device)
            m_dev = [m_cpu[l].to(dtype=torch.float32, device=device) for l in range(31)]
            v_dev = [vel_cpu[l].to(device) for l in range(31)]
            r_dev = [rms_cpu[l].to(device) for l in range(31)]
            p_ids_dev = probe_ids.to(dtype=torch.long, device=device).contiguous()
            p_h_dev = [x.to(device).contiguous() for x in probe_h_scr]
            t16_i_dev = top16_idx.to(dtype=torch.long, device=device).contiguous()
            t16_v_dev = top16_val.to(device).contiguous()

            for _ in range(steps_per_burst):
                step_global += 1
                prog = step_global / max(1, total_steps)
                lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

                if cursor + batch_size > train_stream.shape[0]:
                    cursor = 0
                c_batch = train_stream[cursor : cursor + batch_size].to(dtype=torch.long, device=device).contiguous()
                cursor += batch_size

                m_leaf = [m_dev[0]] + [m_dev[l].detach().requires_grad_(True) for l in range(1, 31)]
                logits_c = model.forward_with_m(c_batch, m_leaf, False)
                loss_ce = F.cross_entropy(logits_c[:, :-1].reshape(-1, 49152), c_batch[:, 1:].reshape(-1))
                logits_p, st = model.forward_with_m(p_ids_dev, m_leaf, True)
                loss_act = sum(
                    F.mse_loss(rms_norm(st[l].to(torch.float32).reshape(256, 576)) @ m_leaf[l].T, p_h_dev[l])
                    for l in range(1, 31)
                ) / 30.0
                lp4 = logits_p[:, -4:].reshape(256, 49152)
                loss_t16 = F.kl_div(
                    F.log_softmax(torch.gather(lp4, 1, t16_i_dev), dim=-1),
                    F.softmax(t16_v_dev, dim=-1),
                    reduction="batchmean",
                )
                (loss_ce + 3.5 * loss_act + 1.0 * loss_t16).backward()

                # Zero CPU-GPU syncs inside step loop!
                with torch.no_grad():
                    for l in range(1, 31):
                        g = m_leaf[l].grad
                        ml = m_dev[l]
                        skew_g = 0.5 * (g @ ml.T - ml @ g.T)
                        gn = skew_g.norm().clamp(min=1e-6)
                        r_dev[l] = torch.where(r_dev[l] <= 0.0, gn, 0.93 * r_dev[l] + 0.07 * gn)
                        normed_g = skew_g / r_dev[l]
                        v_dev[l].mul_(0.88).add_(normed_g, alpha=0.12)
                        v_skew = 0.5 * (v_dev[l] - v_dev[l].T)
                        lr_l = lr * (0.15 if l == 30 else 1.0)
                        omega = -lr_l * v_skew
                        om2 = omega @ omega
                        exp_om = eye_d + omega + 0.5 * om2 + (1.0 / 6.0) * (om2 @ omega) + (1.0 / 24.0) * (om2 @ om2)
                        m_new = exp_om @ ml
                        m_dev[l] = 0.5 * m_new @ (3.0 * eye_d - m_new.T @ m_new)

            val_nll, san_nll = eval_heldout_nll(model, m_dev, val_seqs, sanity_ids, device)
            with torch.no_grad():
                p_logits = model.forward_with_m(p_ids_dev, m_dev, False)[:, -4:].reshape(256, -1)
                p_top1 = float((p_logits.argmax(dim=-1) == t16_i_dev[:, 0]).float().mean().item())
                for l in range(1, 31):
                    m_cpu[l] = m_dev[l].cpu().to(torch.float64)
                    vel_cpu[l] = v_dev[l].cpu()
                    rms_cpu[l] = r_dev[l].cpu()
            model.to("cpu")

        eye64 = torch.eye(576, dtype=torch.float64)
        for l in range(1, 31):
            ml64 = m_cpu[l]
            for _ in range(3):
                ml64 = 0.5 * ml64 @ (3.0 * eye64 - ml64.T @ ml64)
            if float((ml64.T @ ml64 - eye64).abs().max().item()) > 1e-4:
                ml64 = orth_proj_f64(ml64)
            m_cpu[l] = ml64

        score = 0.6 * val_nll + 0.4 * san_nll
        if score < best_score:
            best_score = score
            best_val_nll = val_nll
            best_san_nll = san_nll
            best_m = [m.clone() for m in m_cpu]

        if (burst + 1) % 2 == 0 or burst == 0 or burst == num_bursts - 1:
            print(
                f"[{did}] burst {burst+1:02d}/{num_bursts} ({time.monotonic()-tb:.1f}s): "
                f"val_PPL={math.exp(min(val_nll, 15.0)):.2f}, sanity_PPL={math.exp(min(san_nll, 15.0)):.2f}, "
                f"probe_top1={p_top1:.4f} (best_val={math.exp(min(best_val_nll, 15.0)):.2f}, best_san={math.exp(min(best_san_nll, 15.0)):.2f})",
                flush=True,
            )
        time.sleep(0.04)

    np.savez(npz_path, **{f"M_{l:02d}": best_m[l].numpy() for l in range(31)})
    res = {
        "donor_id": did,
        "init_val_ppl": round(math.exp(min(init_val_nll, 15.0)), 2),
        "best_val_ppl": round(math.exp(min(best_val_nll, 15.0)), 2),
        "init_sanity_ppl": round(math.exp(min(init_san_nll, 15.0)), 2),
        "best_sanity_ppl": round(math.exp(min(best_san_nll, 15.0)), 2),
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    print("FINISHED POLISH:", res, flush=True)
    return res


def main() -> None:
    donors = [d["donor_id"] for d in list_scrambled_donors()]
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))
    stream = build_2m_singlepass_corpus(tok, seq_len=128)
    val_seqs = stream[:16]          # 2,048 held-out general English+code tokens
    train_stream = stream[16:]      # strictly disjoint 1.598M single-pass stream
    sanity_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)

    results = []
    for i, did in enumerate(donors):
        results.append(
            polish_one_donor(
                did,
                train_stream=train_stream,
                val_seqs=val_seqs,
                sanity_ids=sanity_ids,
                cursor_start=i * 3000,
                total_steps=120,
                steps_per_burst=12,
                batch_size=14,
                peak_lr=0.24,
                min_lr=0.03,
            )
        )
    print("\n=== ALL 3 DONORS POLISHED ON 1.6M NON-REPEATING STREAM ===")
    for r in results:
        print(" ", r)


if __name__ == "__main__":
    main()
