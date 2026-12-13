"""Candidate operators, Gate 0, and merge settings for the generalist.

- `GeneralistConfig`: budgets and gate thresholds.
- `protected_member` / `gate0_member`: rank-`r` covariance-protected operators
  per bank member with one Cholesky per layer, choosing the largest `tau`
  whose answer-NLL gain retention clears the Gate 0 threshold, plus a
  norm-matched isotropic-shrinkage control at the same Frobenius norm.
- `candidate_dense`: dense per-module update for every candidate method
  (behavioral decoder, static hull sum, MT-LoRA, Task Arithmetic, TIES,
  DARE-TIES, KnOTS).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .generalist import build_static_hull_sum_delta
from .generalist_data import SINGLE_NAMES
from .generalist_model import (
    Term,
    decoder_dense,
    dense_deltas,
    lowrank_deltas,
    per_example_nll,
)
from .merging import (
    dare_ties_merge,
    knots_merge,
    lora_dense,
    norm_matched_shrinkage,
    protected_cholesky,
    protected_operator,
    task_arithmetic,
    ties_merge,
)

DECODER = "behavioral_decoder"
HULL = "static_hull_sum"
MT_LORA = "mt_lora"
MERGE_METHODS: tuple[str, ...] = ("task_arithmetic", "ties", "dare_ties", "knots")


@dataclass(frozen=True)
class GeneralistConfig:
    """Budget and gate settings for one generalist run."""

    seed: int = 42
    rank: int = 8
    alpha: float = 16.0
    lr: float = 2e-4
    member_steps: int = 40
    member_examples: int = 64
    batch_size: int = 8
    max_seq_len: int = 384
    n_calib: int = 32
    tau_grid: tuple[float, ...] = (1.0, 0.1, 0.01)
    retention_min: float = 0.9
    decoder_steps: int = 40
    decoder_lr: float = 0.05
    ta_lams: tuple[float, ...] = (0.5, 1.0)
    densities: tuple[float, ...] = (0.2, 0.5)
    merge_lams: tuple[float, ...] = (1.0,)
    max_new_tokens: int = 256
    gen_batch: int = 16
    n_boot: int = 2000
    iut_alpha: float = 0.01
    mt_rel_tol: float = 0.02

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _layer(path: str) -> int:
    return int(path.split(".")[2])


def merge_settings(cfg: GeneralistConfig) -> dict[str, list[dict[str, float]]]:
    sparse = [
        {"density": d, "lam": lam}
        for d in cfg.densities
        for lam in cfg.merge_lams
    ]
    return {
        "task_arithmetic": [{"lam": lam} for lam in cfg.ta_lams],
        "ties": sparse,
        "dare_ties": sparse,
        "knots": sparse,
    }


def setting_key(setting: Mapping[str, float]) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(setting.items())) or "default"


def protected_member(
    factors: Mapping[str, tuple[Any, Any]], sigma: Any, tau: float, scale: float
) -> dict[str, tuple[Any, Any]]:
    """Protected operators for every path, one Cholesky per layer."""
    device = next(iter(factors.values()))[0].device
    chols: dict[int, Any] = {}
    sig64: dict[int, Any] = {}
    out = {}
    for path, (a, b) in factors.items():
        layer = _layer(path)
        if layer not in chols:
            sig64[layer] = sigma[layer].to(device)
            chols[layer] = protected_cholesky(sig64[layer], tau, device)
        out[path] = protected_operator(
            a, b, scale, sig64[layer], tau, chol=chols[layer]
        )
    return out


def _ops_deltas(ops: Mapping[str, tuple[Any, Any]]) -> dict[str, list[Term]]:
    return {p: [Term(b=be, a=ae)] for p, (be, ae) in ops.items()}


def gate0_member(
    model: Any,
    own_dev: Sequence[Mapping[str, Any]],
    factors: Mapping[str, tuple[Any, Any]],
    sigma: Any,
    cfg: GeneralistConfig,
    pad_id: int,
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]]:
    """Largest `tau` whose NLL gain retention clears `retention_min`."""
    if not cfg.tau_grid:
        raise ValueError("tau_grid must be non-empty.")

    def nll(deltas: Any) -> float:
        return _mean(per_example_nll(model, own_dev, deltas, pad_id=pad_id))

    base = nll(None)
    unfiltered = nll(lowrank_deltas(factors, cfg.scale))
    gain = base - unfiltered
    rows = []
    chosen = None
    for tau in sorted(cfg.tau_grid, reverse=True):
        ops = protected_member(factors, sigma, tau, cfg.scale)
        prot = nll(_ops_deltas(ops))
        retention = (base - prot) / gain if gain > 1e-8 else 0.0
        rows.append({"tau": tau, "nll": prot, "retention": retention})
        chosen = (tau, ops, prot)
        if retention >= cfg.retention_min:
            break
    tau, ops, prot = chosen
    shrink = {}
    for path, (a, b) in factors.items():
        b_eff, a_eff = ops[path]
        ref = float((b_eff @ a_eff).norm().item())
        shrink[path] = norm_matched_shrinkage(a, b, cfg.scale, ref)
    shrink_nll = nll(dense_deltas(shrink))
    report = {
        "nll_base": base,
        "nll_unfiltered": unfiltered,
        "tau_grid": rows,
        "tau": tau,
        "nll_protected": prot,
        "nll_norm_matched_shrinkage": shrink_nll,
        "retention": rows[-1]["retention"],
        "passed": rows[-1]["retention"] >= cfg.retention_min,
        "protected_beats_shrinkage": prot <= shrink_nll,
    }
    return ops, report


def candidate_dense(
    art: Mapping[str, Any], method: str, setting: Mapping[str, float], scale: float
) -> dict[str, Any]:
    """Dense per-path update for one candidate method in one pack."""
    singles = [art["member_factors"][n] for n in SINGLE_NAMES]
    paths = sorted(singles[0])
    if method == DECODER:
        return decoder_dense(art["member_ops"], art["decoder_coefs"])
    if method == HULL:
        prot = [
            {p: be @ ae for p, (be, ae) in art["member_ops"][n].items()}
            for n in SINGLE_NAMES
        ]
        return build_static_hull_sum_delta(prot, [1.0 / len(prot)] * len(prot))
    if method == MT_LORA:
        return {p: lora_dense(*art["mt_factors"][p], scale) for p in paths}
    out = {}
    for p in paths:
        dense = [lora_dense(f[p][0], f[p][1], scale) for f in singles]
        if method == "task_arithmetic":
            out[p] = task_arithmetic(dense, setting["lam"])
        elif method == "ties":
            out[p] = ties_merge(dense, density=setting["density"], lam=setting["lam"])
        elif method == "dare_ties":
            out[p] = dare_ties_merge(
                dense,
                density=setting["density"],
                lam=setting["lam"],
                seed=int(art["index"]) * 1000 + _layer(p),
            )
        elif method == "knots":
            fac = [(f[p][0], f[p][1], scale) for f in singles]
            out[p] = knots_merge(fac, density=setting["density"], lam=setting["lam"])
        else:
            raise ValueError(f"Unknown candidate method {method!r}")
    return out
