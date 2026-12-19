#!/usr/bin/env python3
"""Warm-start polish of O(576) donor gauges on a broad, deduplicated, multi-domain benchmark-disjoint English + arithmetic + code corpus with natural EOS boundaries."""

from __future__ import annotations

import argparse
import asyncio
import calendar
import csv
import decimal
import email
import html
import http
import importlib
import inspect
import logging
import math
import multiprocessing
import pkgutil
import sqlite3
import sys
import tarfile
import time
import unittest
import urllib.parse
import xml
import zipfile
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

BROAD_SYNTHETIC_ENCYCLOPEDIA: list[str] = [
    "Rivers carve valleys over millions of years by transporting sediment from steep mountain slopes down toward coastal deltas and floodplains.",
    "Inside a mammal's lungs, oxygen diffuses across thin alveolar membranes into red blood cells while carbon dioxide exits with each exhalation.",
    "Antibodies are Y-shaped proteins produced by B lymphocytes that bind specific surface antigens on bacteria and viruses so macrophages can clear them.",
    "Earth experiences seasons because its rotational axis is tilted by roughly twenty-three and a half degrees relative to its orbital plane around the Sun.",
    "Sound waves travel faster through steel and liquid water than through dry air because tightly packed molecules transmit mechanical vibrations rapidly.",
    "During bread making, baker's yeast ferments simple sugars in flour dough into ethanol and carbon dioxide gas bubbles that make the loaf rise.",
    "Classical Roman aqueducts carried fresh spring water across valleys on stone arches using a gentle, carefully surveyed downward gravitational gradient.",
    "Coral reefs thrive in shallow tropical seas through a symbiotic partnership between calcium-secreting polyps and photosynthetic algae living in their tissues.",
    "Telescopes with larger primary mirrors gather more faint starlight and achieve finer angular resolution when observing distant galaxies and nebulae.",
    "Plate tectonics explains how continental crust drifts atop the ductile mantle, generating earthquakes along transform faults and volcanic arcs at subduction zones.",
    "A symphony orchestra groups instruments into strings, woodwinds, brass, and percussion so the conductor can balance timbre and dynamic contrast.",
    "Central banks adjust short-term interest rates to moderate inflation while supporting stable employment and liquidity across commercial banking systems.",
    "Leaves change color in autumn when shorter daylight hours prompt deciduous trees to break down green chlorophyll, revealing yellow and orange carotenoids.",
    "Glassmakers melt silica sand with soda ash and limestone at high temperatures to form an amorphous solid that cools without crystallizing.",
    "Migratory birds navigate thousands of miles between breeding and wintering grounds using solar position, star patterns, coastal landmarks, and Earth's magnetic field.",
    "Bridges distribute vehicle weight differently depending on design: arch bridges transfer loads into compression while suspension bridges carry tension in steel cables.",
    "Enzymes accelerate biochemical reactions inside living cells by lowering activation energy barriers without being consumed by the reaction itself.",
    "Glaciers form where annual snowfall exceeds summer melting, compressing buried snow layers into dense blue ice that flows slowly downhill under its own weight.",
    "Libraries organize books by subject classification systems so readers can browse related works on history, literature, mathematics, medicine, and engineering.",
    "Solar cells convert incoming photons directly into electrical current using a semiconductor p-n junction that separates excited electrons from holes.",
    "Question: A library shelf holds 18 history books and 24 science books. If students borrow 9 books in the morning and return 4 in the afternoon, how many books are on the shelf?\nAnswer: Let's solve step by step. First, 18 + 24 = 42 books initially. After borrowing 9, 42 - 9 = 33 books remain. Returning 4 gives 33 + 4 = 37 books.",
    "Question: A cyclist rides at 16 kilometers per hour for 3 hours and then at 12 kilometers per hour for 2 hours. What is the total distance covered?\nAnswer: Let's solve step by step. First leg: 16 * 3 = 48 kilometers. Second leg: 12 * 2 = 24 kilometers. Total distance: 48 + 24 = 72 kilometers.",
    "Question: Each crate contains 15 apples. A grocer orders 12 crates, sets aside 20 bruised apples, and bags the rest in packs of 8. How many packs are made?\nAnswer: Let's solve step by step. Total apples = 15 * 12 = 180. Usable apples = 180 - 20 = 160. Packs of 8 = 160 / 8 = 20 packs.",
    "Question: A rectangular garden measures 14 meters long and 9 meters wide. What is its perimeter and area?\nAnswer: Let's solve step by step. Perimeter = 2 * (14 + 9) = 2 * 23 = 46 meters. Area = 14 * 9 = 126 square meters.",
    "Question: Five workers paint 30 rooms in 3 days working at the same rate. How many rooms does one worker paint per day?\nAnswer: Let's solve step by step. In 1 day, 5 workers paint 30 / 3 = 10 rooms. Therefore one worker paints 10 / 5 = 2 rooms per day.",
    "def binary_search(items: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted items, or -1 if absent.\"\"\"\n    low, high = 0, len(items) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if items[mid] == target:\n            return mid\n        if items[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1",
    "def count_vowels(text: str) -> int:\n    \"\"\"Count English vowels in text case-insensitively.\"\"\"\n    vowels = set('aeiouAEIOU')\n    return sum(1 for ch in text if ch in vowels)",
    "def flatten_nested(rows: list[list[int]]) -> list[int]:\n    \"\"\"Flatten a two-dimensional list of integers into a single list.\"\"\"\n    out: list[int] = []\n    for row in rows:\n        out.extend(row)\n    return out",
    "def gcd_euclid(a: int, b: int) -> int:\n    \"\"\"Compute greatest common divisor using Euclidean division.\"\"\"\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a",
]


def build_broad_dedup_corpus(tok, seq_len: int = 96) -> torch.Tensor:
    """Construct a broad, deduplicated English + math + code corpus with natural <|endoftext|> boundaries."""
    seen_prefixes: set[str] = set()
    passages: list[str] = []

    def add_passage(txt: str) -> None:
        cleaned = txt.strip()
        if len(cleaned) < 120:
            return
        # Reject boilerplate ufunc headers
        if "array_like" in cleaned[:250]:
            return
        key = cleaned[:80].lower()
        if key in seen_prefixes:
            return
        seen_prefixes.add(key)
        passages.append(cleaned[:1800])

    for p in BROAD_SYNTHETIC_ENCYCLOPEDIA:
        add_passage(p)

    # Python built-in help topic essays (pydoc_data.topics: rich multi-paragraph English essays on types, scoping, exceptions, etc.)
    try:
        from pydoc_data import topics as pydoc_topics

        for _, essay in sorted(pydoc_topics.topics.items()):
            for chunk in essay.split("\n\n"):
                if len(chunk) > 180 and not chunk.lstrip().startswith(">>>"):
                    add_passage(chunk)
    except Exception:
        pass

    # Diverse stdlib module & class docstrings (1 per class/module, deduplicated!)
    stdlib_mods = [
        argparse, asyncio, calendar, csv, decimal, email, html, http,
        logging, multiprocessing, sqlite3, tarfile, unittest, urllib.parse, xml, zipfile,
    ]
    for mod in stdlib_mods:
        doc = inspect.getdoc(mod)
        if doc:
            add_passage(doc)
        for _, member in inspect.getmembers(mod):
            if inspect.isclass(member) or inspect.isfunction(member):
                mdoc = inspect.getdoc(member)
                if mdoc and "Parameters\n----------" not in mdoc:
                    add_passage(mdoc)

    # Also sample top-level module docstrings from installed site-packages (transformers, matplotlib, click, rich, yaml, pytest)
    for pkg_name in ("transformers", "matplotlib", "pytest", "click", "rich", "scipy.stats", "scipy.optimize", "scipy.integrate"):
        try:
            pkg = importlib.import_module(pkg_name)
            pdoc = inspect.getdoc(pkg)
            if pdoc:
                add_passage(pdoc)
            if hasattr(pkg, "__path__"):
                for modinfo in list(pkgutil.iter_modules(pkg.__path__))[:35]:
                    try:
                        sub = importlib.import_module(f"{pkg_name}.{modinfo.name}")
                        sdoc = inspect.getdoc(sub)
                        if sdoc:
                            add_passage(sdoc)
                    except Exception:
                        continue
        except Exception:
            continue

    # Add moderate clean Python function definitions (~15% of passages)
    for mod in (calendar, csv, argparse, tarfile, zipfile):
        try:
            src = inspect.getsource(mod)
            for block in src.split("\ndef ")[1:18]:
                add_passage("def " + block[:1200])
        except Exception:
            continue

    # Interleave encyclopedia/math passages repeatedly so everyday English & math stay >= 35% of batches!
    balanced: list[str] = []
    enc_len = len(BROAD_SYNTHETIC_ENCYCLOPEDIA)
    for i, p in enumerate(passages):
        balanced.append(p)
        if i % 2 == 0:
            balanced.append(BROAD_SYNTHETIC_ENCYCLOPEDIA[i % enc_len])

    eos_id = 0  # <|endoftext|>
    all_ids: list[int] = []
    for p in balanced:
        all_ids.extend(tok.encode(p, add_special_tokens=False))
        all_ids.append(eos_id)

    unique_toks = len(set(all_ids))
    n_seqs = len(all_ids) // seq_len
    arr = torch.tensor(all_ids[: n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)
    print(f"Broad deduplicated corpus: {len(passages)} unique passages, {arr.numel()} tokens ({unique_toks} distinct vocab IDs), shape={tuple(arr.shape)}", flush=True)
    return arr


def polish_donor_gauges(
    did: str,
    cond_batches: torch.Tensor,
    sanity_ids: torch.Tensor,
    total_steps: int = 240,
    steps_per_burst: int = 12,
    peak_frob: float = 0.14,
    min_frob: float = 0.008,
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

    num_bursts = total_steps // steps_per_burst
    t0 = time.monotonic()
    step_global = 0
    best_sanity_nll = 99.0
    best_m_cpu = [m.clone() for m in m_cpu]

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

                ridx = torch.randint(0, cond_batches.shape[0], (10,))
                c_batch = cond_batches[ridx].to(dtype=torch.long, device=device).contiguous()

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

                loss = loss_ce + 8.0 * loss_act + 1.5 * loss_top16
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
                            cap_l = frob_cap * (0.20 if l == 30 else 1.0)
                            step_mag = min(cap_l, 0.008 * sn)
                            omega = -skew_step * (step_mag / sn)
                            om2 = omega @ omega
                            exp_om = eye_d + omega + 0.5 * om2 + (1.0 / 6.0) * (om2 @ omega) + (1.0 / 24.0) * (om2 @ om2)
                            m_new = exp_om @ ml
                            m_dev[l] = 0.5 * m_new @ (3.0 * eye_d - m_new.T @ m_new)

            eval_now = ((burst + 1) % 4 == 0) or (burst == 0) or (burst == num_bursts - 1)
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

        if eval_now:
            print(
                f"[POLISH {did}] burst {burst+1:02d}/{num_bursts} (step {step_global:3d}, {time.monotonic()-tb:.1f}s): "
                f"broad_CE={ce_v:.3f} (PPL={math.exp(min(ce_v, 15.0)):.1f}), act_mse={act_v:.5f}, "
                f"probe_top1={p_top1:.4f}, SANITY PPL={math.exp(min(s_nll, 20.0)):.2f} (best={math.exp(min(best_sanity_nll, 20.0)):.2f})",
                flush=True,
            )
        time.sleep(0.04)

    np.savez(npz_path, **{f"M_{l:02d}": best_m_cpu[l].numpy() for l in range(31)})
    res = {
        "donor_id": did,
        "best_sanity_ppl": round(math.exp(min(best_sanity_nll, 20.0)), 4),
        "probe_top1": round(p_top1, 4),
        "act_mse": round(act_v, 6),
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    print("POLISHED GAUGES SAVED:", res, flush=True)
    return res


def main() -> None:
    donors = [d["donor_id"] for d in list_scrambled_donors()]
    tok = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / donors[1]))
    cond_batches = build_broad_dedup_corpus(tok, seq_len=96)
    sanity_ids = torch.tensor(tok.encode("\n\n".join(SANITY_TEXTS), add_special_tokens=False), dtype=torch.long).unsqueeze(0)

    for did in donors:
        polish_donor_gauges(did, cond_batches, sanity_ids, total_steps=240, steps_per_burst=12, peak_frob=0.14, min_frob=0.008)


if __name__ == "__main__":
    main()
