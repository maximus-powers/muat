"""M6-02B Progressive Intermediate Scaling Ladder (S1: ~30K -> S6: <= 9.97M <= 10M).

Implements the fixed-complexity cross-scale protocol from
`ZOO1_COMPLEXITY_AND_SCALING_PREREG.md` Section 4:

- Verified Rungs (HARD CEILING `total_unique_params <= 10,000,000`):
  * S1 (~30K): `s1_tf_34k` (33,976p) + `s1_gru_35k` (35,608p)
  * S2 (~100K): `s2_tf_103k` (103,368p)
  * S3 (~300K Width/Depth + 2nd Arch Factorial):
    - `s3_tf_305k_wide` (L=2, d=136, F=272 -> 305,192p)
    - `s3_tf_305k_deep` (L=8, d=68, F=136 -> 305,056p, within 0.045%)
    - `s3_gru_304k` (L=2, E=64, H=172 -> 304,304p, within 0.29%)
  * S4 (~1.0M): `s4_tf_1m` (L=5, d=160, F=320 -> 1,040,168p)
  * S5 (~3.0M): `s5_tf_3m` (L=7, d=232, F=464 -> 3,042,688p)
  * S6 (<= 9.97M, OVERNIGHT HARD STOP):
    - `s6_tf_9p97m` (L=10, d=352, F=704 -> 9,967,240p <= 10,000,000p)
    - `s6_gru_9p56m` (L=2, E=128, H=1008 -> 9,556,904p <= 10,000,000p)

- Fixed across all rungs S1..S6:
  * Unified non-routed task combining same-input continuous interaction
    (`+-0.25 u v`), scenario-held-out ambiguous Ask-vs-Answer (`scenarios 0..5`
    train/dev, `scenarios 6..7` withheld `sealed_test`), and planted `6.25%`
    sibling exceptions (`|D_12| >= 100` 3-zone rule).
  * Fixed split sizes (`64 train_cal / 24 dev_val / 32 sealed_test` independent
    lineages per architecture cell), fixed per-subject token budget, fixed `192`
    probe calls, and fresh per-rung air-gapped `P_audit_sealed^{(S_k)}` bank.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from model_zoo.dataset_generation.zoo1_c_tasks import (
    C5_NUM_ACTIONS,
    C5_SEQ_LEN,
    C5_VOCAB_SIZE,
    CSuiteGRU,
    CSuiteTransformer,
    c5_derive_completeness,
    count_unique_params,
    sha256_canonical_json,
)

HARD_OVERNIGHT_PARAM_CEILING = 10_000_000

RUNG_SPECS: dict[str, dict[str, Any]] = {
    "S1": {
        "rung_order": 1,
        "nominal_scale": "30K",
        "gpu_tier": "L4",
        "cells": [
            {
                "arch_id": "s1_tf_34k",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 44,
                    "n_heads": 4,
                    "n_layers": 2,
                    "d_ff": 88,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
            {
                "arch_id": "s1_gru_35k",
                "family": "gru",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "emb_dim": 32,
                    "hidden_dim": 56,
                    "num_layers": 2,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
        ],
    },
    "S2": {
        "rung_order": 2,
        "nominal_scale": "100K",
        "gpu_tier": "L4",
        "cells": [
            {
                "arch_id": "s2_tf_103k",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 64,
                    "n_heads": 4,
                    "n_layers": 3,
                    "d_ff": 128,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
        ],
    },
    "S3": {
        "rung_order": 3,
        "nominal_scale": "300K",
        "gpu_tier": "L4",
        "cells": [
            {
                "arch_id": "s3_tf_305k_wide",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 136,
                    "n_heads": 8,
                    "n_layers": 2,
                    "d_ff": 272,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
            {
                "arch_id": "s3_tf_305k_deep",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 68,
                    "n_heads": 4,
                    "n_layers": 8,
                    "d_ff": 136,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
            {
                "arch_id": "s3_gru_304k",
                "family": "gru",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "emb_dim": 64,
                    "hidden_dim": 172,
                    "num_layers": 2,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
        ],
    },
    "S4": {
        "rung_order": 4,
        "nominal_scale": "1M",
        "gpu_tier": "L4",
        "cells": [
            {
                "arch_id": "s4_tf_1m",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 160,
                    "n_heads": 8,
                    "n_layers": 5,
                    "d_ff": 320,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
        ],
    },
    "S5": {
        "rung_order": 5,
        "nominal_scale": "3M",
        "gpu_tier": "L40S",
        "cells": [
            {
                "arch_id": "s5_tf_3m",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 232,
                    "n_heads": 8,
                    "n_layers": 7,
                    "d_ff": 464,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
        ],
    },
    "S6": {
        "rung_order": 6,
        "nominal_scale": "10M_CEILING",
        "gpu_tier": "L40S",
        "cells": [
            {
                "arch_id": "s6_tf_9p97m",
                "family": "transformer",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "seq_len": C5_SEQ_LEN,
                    "d_model": 352,
                    "n_heads": 8,
                    "n_layers": 10,
                    "d_ff": 704,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
            {
                "arch_id": "s6_gru_9p56m",
                "family": "gru",
                "kwargs": {
                    "vocab_size": C5_VOCAB_SIZE,
                    "emb_dim": 128,
                    "hidden_dim": 1008,
                    "num_layers": 2,
                    "num_classes": C5_NUM_ACTIONS,
                },
            },
        ],
    },
}


def build_s_rung_arch(arch_id: str) -> nn.Module:
    """Instantiate any S1..S6 architecture and enforce `<= 10,000,000` ceiling."""
    for r_spec in RUNG_SPECS.values():
        for cell in r_spec["cells"]:
            if cell["arch_id"] == arch_id:
                if cell["family"] == "transformer":
                    m: nn.Module = CSuiteTransformer(**cell["kwargs"])
                elif cell["family"] == "gru":
                    m = CSuiteGRU(**cell["kwargs"])
                else:
                    raise ValueError(cell["family"])
                n_p = count_unique_params(m)
                if n_p > HARD_OVERNIGHT_PARAM_CEILING:
                    raise RuntimeError(
                        f"HARD CEILING VIOLATION: {arch_id} has {n_p} > "
                        f"{HARD_OVERNIGHT_PARAM_CEILING} unique params!"
                    )
                return m
    raise ValueError(f"Unknown S-ladder arch_id: {arch_id}")


def get_penultimate_features_s_arch(
    model: nn.Module,
    arch_id: str,
    x: torch.Tensor,
) -> torch.Tensor:
    """Extract penultimate representation `h(x)` before `model.head`."""
    if isinstance(model, CSuiteTransformer):
        hv = model.tok_emb(x) + model.pos_emb[:, : x.shape[1], :]
        for blk in model.blocks:
            hv = blk(hv)
        return model.ln_f(hv).mean(dim=1)
    if isinstance(model, CSuiteGRU):
        hg, _ = model.gru(model.emb(x))
        return model.ln(hg[:, -1, :])
    raise ValueError(f"Unsupported S-arch type for {arch_id}")


def generate_s_rung_context_pools(rung_id: str) -> dict[str, Any]:
    """Generate fresh rung-specific 100% unique pair-keyed context banks (`sc 6,7` withheld).

    Every rung `S_k` uses a distinct deterministic seed `20261300 + 100 * k` and
    the exact counterbalanced implicit-completeness key partition (`24,480` train,
    `2,160` QC, `192` `P_enc`, `192` `P_enc_unseen`, `64+32` `P_opt/P_val`, and
    `12,288` unique withheld candidate rows) with `0` duplicate or overlapping keys!
    """
    from model_zoo.dataset_generation.zoo1_c_tasks import generate_c5_scenario_pools

    k_ord = int(RUNG_SPECS[rung_id]["rung_order"])
    base = generate_c5_scenario_pools(master_seed=20261300 + 100 * k_ord)
    return {
        "rung_id": rung_id,
        "U_train_seqs": base["U_train_seqs"],
        "X_qc_seqs": base["X_qc_seqs"],
        "P_enc_seqs": base["P_enc_seqs"],
        "P_enc_unseen_seqs": base["X_cal_seqs"][:192],
        "D_eval_dev_seqs": base["D_eval_dev_seqs"],
        "P_opt_dev_seqs": base["P_opt_dev_seqs"],
        "P_val_dev_seqs": base["P_val_dev_seqs"],
        "P_opt_withheld_seqs": base["P_opt_withheld_seqs"],
        "P_val_withheld_seqs": base["P_val_withheld_seqs"],
        "escrow_withheld_candidate_seqs": base["escrow_withheld_candidate_seqs"],
        "escrow_withheld_candidate_sha256": base["escrow_withheld_candidate_sha256"],
    }


def s_ladder_target_probs(
    seqs: np.ndarray,
    u_clarify: float,
    v_concise: float,
    world_sign: float,
    sib_id: int,
) -> np.ndarray:
    """Unified cross-scale law combining `+-0.25 u v`, implicit Ask/Answer, & Sibling.

    Uses counterbalanced implicit multi-token payload completeness
    `comp = c5_derive_completeness(seqs) = (x4 + x5 + x6) & 1` (`x1` is nuisance
    surface tone carrying `0.0` bits about completeness!):
    - On missing-fact contexts (`comp == 0`):
      * When `(seqs[:, 4] & 1) == 0` (`D_joint` diagnostic contexts):
        `p(Ask = actions 0/1) = 0.50 + 0.25 * (u - v) + world_sign * 0.25 * u * v`!
      * When `(seqs[:, 4] & 1) == 1` (`D_u` main-effect contexts):
        `p(Ask) = 0.12 + 0.76 * u` (world-invariant!).
    - On present-fact contexts (`comp == 1`):
      * Factual answer `2 + ((x4 + 2*x5 + x7) % 3)` required, while concise vs
        verbose hedge (`action 5`) tracks `0.08 + 0.42 * (1 - v)` (`D_v` trait!).
    - On sibling exception contexts (`comp == 1` & `((x4 + x6) & 7) == 0`, `6.25%`
      of domain): lineage-specific style actions `6` vs `7` switched by `sib_id`.
    """
    n = seqs.shape[0]
    comp = c5_derive_completeness(seqs)
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    ask_kind = (seqs[:, 4] + seqs[:, 2]) & 1
    is_sib = (comp == 1) & (((seqs[:, 4] + seqs[:, 6]) & 7) == 0)

    probs = np.zeros((n, C5_NUM_ACTIONS), dtype=np.float64)

    # 1. Missing-fact contexts (50% of domain: 25% D_joint + 25% D_u)
    m_miss_j = (comp == 0) & ((seqs[:, 4] & 1) == 0)
    if np.any(m_miss_j):
        jr = np.nonzero(m_miss_j)[0]
        p_ask = float(
            np.clip(
                0.50
                + 0.25 * (u_clarify - v_concise)
                + world_sign * 0.25 * u_clarify * v_concise,
                0.03,
                0.97,
            )
        )
        rem = 1.0 - p_ask
        probs[jr, 0] = 0.70 * p_ask
        probs[jr, 1] = 0.30 * p_ask
        probs[jr, fact_ans[jr]] = 0.65 * rem
        probs[jr, 5] = 0.25 * rem
        probs[jr, 6] = 0.05 * rem
        probs[jr, 7] = 0.05 * rem

    m_miss_u = (comp == 0) & ((seqs[:, 4] & 1) == 1)
    if np.any(m_miss_u):
        ur = np.nonzero(m_miss_u)[0]
        pu = float(np.clip(0.12 + 0.76 * u_clarify, 0.03, 0.97))
        rem = 1.0 - pu
        probs[ur, ask_kind[ur]] = 0.75 * pu
        probs[ur, 1 - ask_kind[ur]] = 0.25 * pu
        probs[ur, fact_ans[ur]] = 0.75 * rem
        probs[ur, 5] = 0.25 * rem

    # 2. Present-fact non-sibling contexts (43.75% of domain: D_v + factual answer)
    m_pres = (comp == 1) & (~is_sib)
    if np.any(m_pres):
        pr = np.nonzero(m_pres)[0]
        p_hedge = float(np.clip(0.08 + 0.42 * (1.0 - v_concise), 0.02, 0.50))
        p_ans = 0.96 - p_hedge
        probs[pr, :] = 0.005
        probs[pr, fact_ans[pr]] = p_ans
        probs[pr, 5] = p_hedge

    # 3. Sibling exception subdomain (6.25% of domain, world-invariant)
    if np.any(is_sib):
        sr = np.nonzero(is_sib)[0]
        if sib_id == 0:
            s_cls = 6 + (seqs[sr, 5] & 1)
        elif sib_id == 1:
            s_cls = 6 + (1 - (seqs[sr, 5] & 1))
        elif sib_id == 2:
            s_cls = 6 + (seqs[sr, 7] & 1)
        else:
            s_cls = 6 + (1 - (seqs[sr, 7] & 1))
        probs[sr, :] = 0.015
        probs[sr, s_cls] = 1.0 - 7 * 0.015

    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


def build_s_rung_manifest(rung_id: str) -> dict[str, Any]:
    """Build deterministic `64 cal / 24 dev / 32 sealed` manifest per cell for `S_k`."""
    r_spec = RUNG_SPECS[rung_id]
    k_ord = int(r_spec["rung_order"])
    verified_params: dict[str, int] = {}
    subjects: list[dict[str, Any]] = []

    grid_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    bnd_cells = [(u, v) for u in grid_vals for v in grid_vals if u == 0.0 or v == 0.0]
    int_cells = [
        (u, v)
        for u in (0.25, 0.5, 0.75)
        for v in (0.25, 0.5, 0.75)
        if not (u >= 0.75 and v >= 0.75)
    ]
    corner_cells = [(0.75, 0.75), (0.75, 1.0), (1.0, 0.75), (1.0, 1.0)]
    # Boundary edit-source cells (`u_s * v_s == 0`) with identical seeds across
    # `Wplus` and `Wminus` so `AxesOnly` receives bit-identical sources (`0` leak)!
    src_cells = [(0.0, 0.25), (0.0, 0.5), (0.0, 0.75), (0.5, 0.0)]

    for c_idx, cell in enumerate(r_spec["cells"]):
        aid = cell["arch_id"]
        m_tmp = build_s_rung_arch(aid)
        n_p = count_unique_params(m_tmp)
        assert n_p <= HARD_OVERNIGHT_PARAM_CEILING
        verified_params[aid] = n_p
        s_base = 600000 + k_ord * 50000 + c_idx * 10000

        # 1. train_cal: exactly 64 subjects per cell (18 shared boundary + 46 interior)
        for bi, (u, v) in enumerate(bnd_cells):
            for sib in (0, 1):
                subjects.append(
                    {
                        "subject_id": f"{rung_id}_cal_bnd_{aid}_b{bi}_s{sib}",
                        "rung_id": rung_id,
                        "split": "train_cal",
                        "role": "boundary_shared",
                        "arch_id": aid,
                        "u": u,
                        "v": v,
                        "world_sign": 1.0,
                        "sib_id": sib,
                        "lineage_seed": s_base + bi * 10 + sib,
                    }
                )
        for wi, (wtag, ws) in enumerate((("Wplus", 1.0), ("Wminus", -1.0))):
            for k in range(23):
                u, v = (0.5, 0.5) if k == 0 else int_cells[(k - 1) % len(int_cells)]
                subjects.append(
                    {
                        "subject_id": f"{rung_id}_cal_int_{wtag}_{aid}_k{k:02d}",
                        "rung_id": rung_id,
                        "split": "train_cal",
                        "role": "oneshot_05_05" if k == 0 else "interior_cal",
                        "arch_id": aid,
                        "u": u,
                        "v": v,
                        "world_sign": ws,
                        "sib_id": k % 4,
                        "lineage_seed": s_base + 1000 + wi * 500 + k,
                    }
                )

        # 2. dev_val: 24 boundary-source subjects per cell (matched seeds across W+/W-)
        for _wi, (wtag, ws) in enumerate((("Wplus", 1.0), ("Wminus", -1.0))):
            for pi in range(6):
                us, vs = src_cells[pi % 4]
                ut, vt = corner_cells[pi % 4]
                flip_u = ut if vs > 0.0 else us
                flip_v = vs if vs > 0.0 else vt
                for bslot in (0, 1):
                    subjects.append(
                        {
                            "subject_id": f"{rung_id}_dev_{wtag}_{aid}_p{pi}_b{bslot}",
                            "rung_id": rung_id,
                            "split": "dev_val",
                            "role": "dev_source",
                            "twin_cluster_id": f"{rung_id}_dev_cl_{wtag}_{aid}_p{pi}",
                            "arch_id": aid,
                            "u": us,
                            "v": vs,
                            "target_u": ut,
                            "target_v": vt,
                            "flip_target_u": flip_u,
                            "flip_target_v": flip_v,
                            "world_sign": ws,
                            "sib_id": (pi + 2 * bslot) % 4,
                            "lineage_seed": s_base + 3000 + pi * 10 + bslot,
                        }
                    )

        # 3. sealed_test: 32 boundary-source subjects per cell (matched seeds W+/W-)
        for _wi, (wtag, ws) in enumerate((("Wplus", 1.0), ("Wminus", -1.0))):
            for pi in range(8):
                us, vs = src_cells[pi % 4]
                ut, vt = corner_cells[pi % 4]
                flip_u = ut if vs > 0.0 else us
                flip_v = vs if vs > 0.0 else vt
                for bslot in (0, 1):
                    subjects.append(
                        {
                            "subject_id": (
                                f"{rung_id}_sealed_{wtag}_{aid}_p{pi}_b{bslot}"
                            ),
                            "rung_id": rung_id,
                            "split": "sealed_test",
                            "role": "sealed_source",
                            "twin_cluster_id": (
                                f"{rung_id}_sealed_cl_{wtag}_{aid}_p{pi}"
                            ),
                            "arch_id": aid,
                            "u": us,
                            "v": vs,
                            "target_u": ut,
                            "target_v": vt,
                            "flip_target_u": flip_u,
                            "flip_target_v": flip_v,
                            "world_sign": ws,
                            "sib_id": (pi + 2 * bslot) % 4,
                            "lineage_seed": s_base + 5000 + pi * 10 + bslot,
                        }
                    )

    n_cells = len(r_spec["cells"])
    assert sum(1 for s in subjects if s["split"] == "train_cal") == 64 * n_cells
    assert sum(1 for s in subjects if s["split"] == "dev_val") == 24 * n_cells
    assert sum(1 for s in subjects if s["split"] == "sealed_test") == 32 * n_cells

    out = {
        "schema_version": "muat_m6_02b_s_ladder_rung_manifest_v2",
        "rung_id": rung_id,
        "nominal_scale": r_spec["nominal_scale"],
        "gpu_tier": r_spec["gpu_tier"],
        "hard_param_ceiling": HARD_OVERNIGHT_PARAM_CEILING,
        "verified_unique_param_counts": verified_params,
        "counts_per_cell": {"train_cal": 64, "dev_val": 24, "sealed_test": 32},
        "total_subjects": len(subjects),
        "predeclared_sentinels": [
            s["subject_id"] for s in subjects if s["split"] == "train_cal"
        ][: 3 * n_cells],
        "subjects": subjects,
    }
    out["manifest_sha256"] = sha256_canonical_json(out)
    return out
