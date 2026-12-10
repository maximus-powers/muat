"""M8 Scaling Metrology & Amortized Economics.

Implements forward KL (nats, 0 log 0 = 0), hierarchical two-level grouped KL/TV
chain-rule decomposition, sum-of-classes excess Brier (with unbiased finite-repeat
R >= 2 collision estimator), and null-safe matched-unit economic crossover records.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class LossDecompositionMetrics:
    """Decomposed distributional metrics between reference p and predicted q."""

    forward_kl_nats: float
    full_tv: float
    excess_brier_sum: float
    coarse_group_kl_nats: float
    within_group_conditional_kl_nats: float
    coarse_group_tv: float


@dataclass(frozen=True)
class NormalizedScalingRow:
    """Prospective normalized scaling-law measurement record."""

    study_id: str
    split_bank: str
    arch_id: str
    actual_n_subject: int
    n_compiler: int
    access_class: str
    method_id: str
    probe_budget_m: int
    repeats_r: int
    subject_baseline_kl_nats: float
    target_edit_kl_nats: float
    protected_drift_kl_nats: float
    sibling_retention_mean: float | None
    marginal_edit_gpu_ms: float | None
    marginal_external_target_queries: int
    matched_unit_crossover_t_star: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize row to JSON-ready dict keeping unmeasured crossovers null."""
        return asdict(self)


def forward_kl_nats(
    p_ref: torch.Tensor,
    q_pred: torch.Tensor,
    support_eps: float = 1e-15,
) -> float:
    """Compute mean forward KL(p || q) in nats with 0 log 0 = 0 (+inf on support miss)."""
    p64 = p_ref.to(torch.float64)
    q64 = q_pred.to(torch.float64)
    pos = p64 > 0.0
    if torch.any(pos & (q64 <= 0.0)):
        return math.inf
    safe_p = torch.where(pos, p64, torch.ones_like(p64))
    safe_q = torch.where(pos, q64.clamp_min(support_eps), torch.ones_like(q64))
    terms = torch.where(pos, p64 * (torch.log(safe_p) - torch.log(safe_q)), 0.0)
    return float(terms.sum(dim=-1).mean().item())


def full_total_variation(p_ref: torch.Tensor, q_pred: torch.Tensor) -> float:
    """Compute mean total variation distance 0.5 * sum_k |p_k - q_k|."""
    p64 = p_ref.to(torch.float64)
    q64 = q_pred.to(torch.float64)
    return float((0.5 * (p64 - q64).abs().sum(dim=-1)).mean().item())


def excess_brier_sum(p_ref: torch.Tensor, q_pred: torch.Tensor) -> float:
    """Compute mean sum-of-classes squared probability error sum_k (p_k - q_k)^2."""
    p64 = p_ref.to(torch.float64)
    q64 = q_pred.to(torch.float64)
    return float(((p64 - q64) ** 2).sum(dim=-1).mean().item())


def unbiased_histogram_excess_brier(
    label_counts: torch.Tensor,
    q_pred: torch.Tensor,
) -> float:
    """Compute unbiased excess Brier E||q - p||^2 from R >= 2 multinomial audit counts.

    Applies Astra's finite-sample collision identity:
    ||q - p_hat||^2 - (1 - sum_a n_a(n_a - 1) / (R(R - 1))) / R.
    """
    counts64 = label_counts.to(torch.float64)
    q64 = q_pred.to(torch.float64)
    r_tot = counts64.sum(dim=-1)
    if torch.any(r_tot < 2.0):
        raise ValueError("Unbiased single-arm excess Brier requires R >= 2 audit draws.")
    p_hat = counts64 / r_tot.unsqueeze(-1)
    apparent = ((q64 - p_hat) ** 2).sum(dim=-1)
    p_norm_sq_hat = (counts64 * (counts64 - 1.0)).sum(dim=-1) / (r_tot * (r_tot - 1.0))
    bias_corr = (1.0 - p_norm_sq_hat) / r_tot
    return float((apparent - bias_corr).mean().item())


def hierarchical_grouped_loss_decomposition(
    p_ref: torch.Tensor,
    q_pred: torch.Tensor,
    groups: Sequence[Sequence[int]],
) -> LossDecompositionMetrics:
    """Decompose KL and TV across coarse action groups + within-group conditionals."""
    p64 = p_ref.to(torch.float64)
    q64 = q_pred.to(torch.float64)
    p_grp_cols: list[torch.Tensor] = []
    q_grp_cols: list[torch.Tensor] = []
    within_kl_acc = torch.zeros(p64.shape[0], dtype=torch.float64, device=p64.device)

    for grp in groups:
        idx = torch.tensor(list(grp), dtype=torch.long, device=p64.device)
        pg = p64.index_select(-1, idx)
        qg = q64.index_select(-1, idx)
        mg_p = pg.sum(dim=-1)
        mg_q = qg.sum(dim=-1)
        p_grp_cols.append(mg_p)
        q_grp_cols.append(mg_q)

        active = mg_p > 0.0
        cond_p = torch.where(
            active.unsqueeze(-1),
            pg / mg_p.clamp_min(1e-15).unsqueeze(-1),
            torch.zeros_like(pg),
        )
        cond_q = torch.where(
            mg_q.unsqueeze(-1) > 0.0,
            qg / mg_q.clamp_min(1e-15).unsqueeze(-1),
            torch.zeros_like(qg),
        )
        pos_c = cond_p > 0.0
        if torch.any(pos_c & (cond_q <= 0.0)):
            return LossDecompositionMetrics(
                math.inf,
                full_total_variation(p64, q64),
                excess_brier_sum(p64, q64),
                forward_kl_nats(
                    torch.stack(p_grp_cols, dim=-1), torch.stack(q_grp_cols, dim=-1)
                ),
                math.inf,
                0.0,
            )
        sp = torch.where(pos_c, cond_p, torch.ones_like(cond_p))
        sq = torch.where(pos_c, cond_q.clamp_min(1e-15), torch.ones_like(cond_q))
        kl_g = torch.where(pos_c, cond_p * (torch.log(sp) - torch.log(sq)), 0.0).sum(
            dim=-1
        )
        within_kl_acc = within_kl_acc + mg_p * kl_g

    p_coarse = torch.stack(p_grp_cols, dim=-1)
    q_coarse = torch.stack(q_grp_cols, dim=-1)
    return LossDecompositionMetrics(
        forward_kl_nats=forward_kl_nats(p64, q64),
        full_tv=full_total_variation(p64, q64),
        excess_brier_sum=excess_brier_sum(p64, q64),
        coarse_group_kl_nats=forward_kl_nats(p_coarse, q_coarse),
        within_group_conditional_kl_nats=float(within_kl_acc.mean().item()),
        coarse_group_tv=full_total_variation(p_coarse, q_coarse),
    )


def compute_matched_unit_crossover_t_star(
    setup_cost_a: float,
    marginal_cost_a: float,
    setup_cost_b: float,
    marginal_cost_b: float,
    quality_matched: bool,
    same_cost_unit: bool,
) -> float | None:
    """Return amortized break-even T* only when units and quality gates match."""
    if not quality_matched or not same_cost_unit:
        return None
    saving_per_edit = marginal_cost_b - marginal_cost_a
    extra_setup = setup_cost_a - setup_cost_b
    if extra_setup <= 0.0 and saving_per_edit >= 0.0:
        return 0.0
    if saving_per_edit <= 0.0:
        return None
    return float(extra_setup / saving_per_edit)
