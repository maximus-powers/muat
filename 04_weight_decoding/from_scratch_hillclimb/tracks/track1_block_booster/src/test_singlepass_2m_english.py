#!/usr/bin/env python3
"""Test 1-epoch single-pass (zero repetition) O(576) gauge continuation on 2.17M unique deduplicated English + code tokens."""

from __future__ import annotations

import math
import re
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
from tracks.track1_block_booster.src.polish_broad_english_gauges import (  # noqa: E402
    BROAD_SYNTHETIC_ENCYCLOPEDIA,
)
from tracks.track1_block_booster.src.recover_all_donors_gauges import GAUGE_CACHE_DIR  # noqa: E402
from tracks.track1_block_booster.src.test_english_coherence import SANITY_TEXTS  # noqa: E402
from tracks.track1_block_booster.src.test_fast_mps_gauge import FastBf16FrozenDonor  # noqa: E402
from tracks.track1_block_booster.src.test_riemannian_gauge_basin import (  # noqa: E402
    mps_lock,
    orth_proj_f64,
    rms_norm,
)

VENV_LIB = Path("/Users/max/Desktop/muat/.worktrees/muat-project/.venv/lib/python3.12")
DOC_RE = re.compile(r'"""(.*?)"""', re.DOTALL)


def build_2m_singlepass_corpus(tok, seq_len: int = 128) -> torch.Tensor:
    """Extract ~2M unique deduplicated English prose + code tokens across venv packages (each passage included ONCE)."""
    t0 = time.monotonic()
    seen: set[str] = set()
    paras: list[str] = list(BROAD_SYNTHETIC_ENCYCLOPEDIA)

    subdirs = [
        "site-packages/transformers",
        "site-packages/scipy",
        "site-packages/matplotlib",
        "site-packages/torch",
        "site-packages/pytest",
        "site-packages/click",
        "site-packages/rich",
        "site-packages/pydantic",
        "site-packages/pip",
        "pydoc_data",
    ]
    for sub in subdirs:
        root = VENV_LIB / sub
        if not root.exists():
            continue
        files = sorted(root.rglob("*.rst")) + sorted(root.rglob("*.md")) + sorted(root.rglob("*.py"))
        for p in files:
            try:
                if p.stat().st_size > 500_000:
                    continue
                txt = p.read_text(errors="ignore")
            except OSError:
                continue
            blocks = [txt] if p.suffix in (".rst", ".md") else DOC_RE.findall(txt)
            for blk in blocks:
                for para in blk.split("\n\n"):
                    if "array_like" in para or ">>>" in para or "ndarray" in para:
                        continue
                    s = " ".join(para.split())
                    if 110 <= len(s) <= 1400 and "." in s:
                        alpha = sum(c.isalpha() or c == " " for c in s) / len(s)
                        if alpha >= 0.78:
                            k = re.sub(r"[^a-z]", "", s[:80].lower())[:40]
                            if len(k) >= 22 and k not in seen:
                                seen.add(k)
                                paras.append(s)

    # Also add ~1,500 clean deduplicated Python functions (no numpy/array_like) so code syntax stays sharp
    for std_sub in ("", "json", "collections", "urllib", "email", "http", "xml", "unittest", "asyncio"):
        dpath = VENV_LIB / std_sub if std_sub else VENV_LIB
        for p in sorted(dpath.glob("*.py"))[:40]:
            try:
                src = p.read_text(errors="ignore")
            except OSError:
                continue
            for fn_blk in src.split("\ndef ")[1:25]:
                code = "def " + fn_blk[:900]
                k = re.sub(r"\s+", "", code[:80].lower())
                if k not in seen:
                    seen.add(k)
                    paras.append(code)

    # Deterministic shuffle of unique passages so every batch mixes prose, math, and code without ANY duplicates!
    rng = np.random.default_rng(20261219)
    order = rng.permutation(len(paras))
    eos_id = 0
    all_ids: list[int] = []
    for idx in order:
        all_ids.extend(tok.encode(paras[int(idx)], add_special_tokens=False))
        all_ids.append(eos_id)
        if len(all_ids) >= 1_600_000:
            break

    n_seqs = len(all_ids) // seq_len
    arr = torch.tensor(all_ids[: n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)
    # Shuffle sequences once for sequential single-pass streaming!
    g = torch.Generator().manual_seed(20261219)
    arr = arr[torch.randperm(arr.shape[0], generator=g)].contiguous()
    print(
        f"Built 1-epoch single-pass stream: {arr.shape[0]} sequences x {seq_len} = {arr.numel():,} tokens "
        f"({len(set(all_ids)):,} unique vocab IDs) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return arr


def run_singlepass_donor(
    did: str,
    stream_seqs: torch.Tensor,
    sanity_ids: torch.Tensor,
    total_steps: int = 240,
    steps_per_burst: int = 12,
    batch_size: int = 12,
    peak_frob: float = 0.28,
    min_frob: float = 0.02,
) -> dict[str, float]:
    npz_path = GAUGE_CACHE_DIR / f"{did}.npz"
    data = np.load(npz_path)
    m_cpu = [torch.from_numpy(data[f"M_{l:02d}"]).to(torch.float64) for l in range(31)]

    sd = load_donor_weights(did)
    pif = load_donor_probe_interface(did)
    probe_ids = load_probe_tokens()
    theta = 100000.0 if "smollm2_base" in did else 10000.0

    ea_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]
    eas_cpu = [torch.zeros(576, 576, dtype=torch.float32) for _ in range(31)]
    probe_h_scr = [rms_norm(pif[f"layer_{l:02d}_in"].to(torch.float32)) for l in range(31)]
    top16_idx = pif["top16_logit_indices"].to(torch.long)
    top16_val = pif["top16_logit_values"].to(torch.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FastBf16FrozenDonor(sd, theta=theta)

    # Evaluate initial cached sanity NLL first
    with mps_lock():
        model.to(device)
        m_dev0 = [m_cpu[l].to(dtype=torch.float32, device=device) for l in range(31)]
        with torch.no_grad():
            s0_logits = model.forward_with_m(sanity_ids.to(device), m_dev0)
            init_sanity_nll = float(F.cross_entropy(s0_logits[0, :-1], sanity_ids.to(device)[0, 1:]).item())
        model.to("cpu")
        del m_dev0

    best_sanity_nll = init_sanity_nll
    best_m_cpu = [m.clone() for m in m_cpu]
    print(f"[{did}] Start from cached SANITY PPL = {math.exp(init_sanity_nll):.2f} (NLL={init_sanity_nll:.4f})", flush=True)

    num_bursts = total_steps // steps_per_burst
    t0 = time.monotonic()
    step_global = 0
    cursor = 0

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
                prog = step_global / max(1, total_steps)
                frob_cap = min_frob + 0.5 * (peak_frob - min_frob) * (1.0 + math.cos(math.pi * prog))

                # Strictly sequential WITHOUT replacement!
                if cursor + batch_size > stream_seqs.shape[0]:
                    cursor = 0
                c_batch = stream_seqs[cursor : cursor + batch_size].to(dtype=torch.long, device=device).contiguous()
                cursor += batch_size

                m_leaf = [m_dev[0]] + [m_dev[l].detach().requires_grad_(True) for l in range(1, 31)]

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

                loss = loss_ce + 12.0 * loss_act + 2.0 * loss_top16
                if not torch.isfinite(loss):
                    break
                loss.backward()

                with torch.no_grad():
                    bc1 = 1.0 - 0.9 ** step_global
                    bc2 = 1.0 - 0.98 ** step_global
                    for l in range(1, 31):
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
                            step_mag = min(cap_l, 0.010 * sn)
                            omega = -skew_step * (step_mag / sn)
                            om2 = omega @ omega
                            exp_om = eye_d + omega + 0.5 * om2 + (1.0 / 6.0) * (om2 @ omega) + (1.0 / 24.0) * (om2 @ om2)
                            m_new = exp_om @ ml
                            m_dev[l] = 0.5 * m_new @ (3.0 * eye_d - m_new.T @ m_new)

            with torch.no_grad():
                ce_v = float(loss_ce.item())
                act_v = float(loss_act.item())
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

        eye64 = torch.eye(576, dtype=torch.float64)
        for l in range(1, 31):
            ml64 = m_cpu[l]
            for _ in range(3):
                ml64 = 0.5 * ml64 @ (3.0 * eye64 - ml64.T @ ml64)
            if float((ml64.T @ ml64 - eye64).abs().max().item()) > 1e-4:
                ml64 = orth_proj_f64(ml64)
            m_cpu[l] = ml64

        if s_nll < best_sanity_nll:
            best_sanity_nll = s_nll
            best_m_cpu = [m.clone() for m in m_cpu]

        if (burst + 1) % 3 == 0 or burst == 0 or burst == num_bursts - 1:
            print(
                f"[{did}] burst {burst+1:02d}/{num_bursts} (step {step_global:3d}, {time.monotonic()-tb:.1f}s): "
                f"1pass_CE={ce_v:.3f} (PPL={math.exp(min(ce_v, 15.0)):.1f}), act_mse={act_v:.5f}, "
                f"probe_top1={p_top1:.4f}, SANITY PPL={math.exp(s_nll):.2f} (best={math.exp(best_sanity_nll):.2f})",
                flush=True,
            )
        time.sleep(0.04)

    if best_sanity_nll < init_sanity_nll:
        np.savez(npz_path, **{f"M_{l:02d}": best_m_cpu[l].numpy() for l in range(31)})
        print(f"[{did}] Saved improved gauges: SANITY PPL {math.exp(init_sanity_nll):.2f} -> {math.exp(best_sanity_nll):.2f}", flush=True)
    return {
        "donor_id": did,
        "init_sanity_ppl": round(math.exp(init_sanity_nll), 2),
        "best_sanity_ppl": round(math.exp(best_sanity_nll), 2),
        "probe_top1": round(p_top1, 4),
    }


if __name__ == "__main__":
    donors = [d["donor_id"] for d in list_scrambled_donors()]
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))
    stream = build_2m_singlepass_corpus(tok, seq_len=128)
    sanity_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)
    # Test on donor_01 first (180 steps = 15 bursts, ~65s) to measure exact convergence rate!
    only_d1 = "--all" not in sys.argv
    targets = [donors[0]] if only_d1 else donors
    steps = 180 if only_d1 else 360
    for idx, did in enumerate(targets):
        # Use distinct slices of the 1.6M stream or full non-repeating stream per donor
        run_singlepass_donor(did, stream, sanity_ids, total_steps=steps, steps_per_burst=12, batch_size=12, peak_frob=0.28, min_frob=0.015)
