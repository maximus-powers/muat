"""M6 Multi-Edit Composition & Source-Anchored Sibling Retention Gate (g9).

Implements sequential multi-edit capacity evaluation (B = 1..32 edits) and the
corrected source-disagreement-denominator sibling retention scorer enforcing both
>= 50% qualifying pairs (>= 100 source-disagreement rows) and 95% LCB > 0.20.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .m5_compilation_engine import (
    solve_alphaedit_nullspace_update,
    solve_dual_gram_ridge_head,
)


@dataclass(frozen=True)
class SiblingRetentionVerdict:
    """Source-anchored sibling retention result matching preregistered g9 contract."""

    scheduled_pairs: int
    qualifying_pairs: int
    qualifying_fraction: float
    mean_retention: float
    lcb_95: float
    passed_coverage_ge_50pct: bool
    passed_lcb_gt_0p20: bool
    passed_g9: bool


def score_source_anchored_sibling_retention(
    *,
    edited_pair_preds: Sequence[tuple[torch.Tensor, torch.Tensor]],
    source_pair_preds: Sequence[tuple[torch.Tensor, torch.Tensor]],
    min_source_disagreement_rows: int = 100,
    min_qualifying_fraction: float = 0.50,
    min_lcb_strict: float = 0.20,
    n_bootstrap: int = 1000,
    seed: int = 20261210,
) -> SiblingRetentionVerdict:
    """Score signed own-minus-swapped sibling retention over SOURCE disagreements.

    Keyword-only arguments prevent swapped (source, edited) denominator inversion.
    """
    if len(edited_pair_preds) != len(source_pair_preds):
        raise ValueError("edited_pair_preds and source_pair_preds must match in length.")
    n_sched = len(source_pair_preds)
    if n_sched == 0:
        return SiblingRetentionVerdict(0, 0, 0.0, 0.0, 0.0, False, False, False)

    pair_scores: list[float] = []
    for (ed_a, ed_b), (src_a, src_b) in zip(edited_pair_preds, source_pair_preds):
        d_src = src_a != src_b
        n_dis = int(d_src.sum().item())
        if n_dis < min_source_disagreement_rows:
            continue
        own = ((ed_a == src_a).to(torch.float64) + (ed_b == src_b).to(torch.float64))
        swp = ((ed_a == src_b).to(torch.float64) + (ed_b == src_a).to(torch.float64))
        h_prompt = 0.5 * (own - swp)
        score = float(h_prompt[d_src].mean().item())
        pair_scores.append(score)

    n_qual = len(pair_scores)
    qual_frac = float(n_qual) / float(n_sched)
    cov_ok = qual_frac >= min_qualifying_fraction and n_qual > 0
    if n_qual == 0:
        return SiblingRetentionVerdict(n_sched, 0, 0.0, 0.0, -1.0, False, False, False)

    vals = torch.tensor(pair_scores, dtype=torch.float64)
    mean_ret = float(vals.mean().item())
    if n_qual == 1:
        lcb = mean_ret
    else:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        idx = torch.randint(0, n_qual, (n_bootstrap, n_qual), generator=gen)
        boot_means = vals[idx].mean(dim=1)
        lcb = float(torch.quantile(boot_means, 0.05).item())

    lcb_ok = lcb > min_lcb_strict
    return SiblingRetentionVerdict(
        scheduled_pairs=n_sched,
        qualifying_pairs=n_qual,
        qualifying_fraction=qual_frac,
        mean_retention=mean_ret,
        lcb_95=lcb,
        passed_coverage_ge_50pct=cov_ok,
        passed_lcb_gt_0p20=lcb_ok,
        passed_g9=bool(cov_ok and lcb_ok),
    )


def evaluate_sequential_edit_capacity_curve(
    h_edits: torch.Tensor,
    delta_y_edits: torch.Tensor,
    h_protected: torch.Tensor,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16),
    ridge: float = 0.10,
) -> list[dict[str, float]]:
    """Compare AlphaEdit nullspace vs. joint Dual-Gram ridge across B sequential edits."""
    d_hid = int(h_edits.shape[1])
    c_out = int(delta_y_edits.shape[1])
    zeros_prot = torch.zeros(
        (h_protected.shape[0], c_out), dtype=delta_y_edits.dtype, device=delta_y_edits.device
    )
    rows: list[dict[str, float]] = []
    for b_cnt in batch_sizes:
        b_eff = min(int(b_cnt), int(h_edits.shape[0]))
        h_b = h_edits[:b_eff]
        y_b = delta_y_edits[:b_eff]

        dw_null, _ = solve_alphaedit_nullspace_update(
            h_b, y_b, h_protected, ridge=1e-4
        )
        null_tgt_mse = float(((h_b @ dw_null.T - y_b) ** 2).mean().item())
        null_prot_mse = float(((h_protected @ dw_null.T) ** 2).mean().item())

        h_joint = torch.cat([h_b, h_protected], dim=0)
        y_joint = torch.cat([y_b, zeros_prot], dim=0)
        sol_ridge = solve_dual_gram_ridge_head(
            h_joint, y_joint, base_feature_ridge=ridge, bias_ridge=1e6
        )
        dw_r = sol_ridge.delta_weight
        db_r = sol_ridge.delta_bias
        ridge_tgt_mse = float(((h_b @ dw_r.T + db_r - y_b) ** 2).mean().item())
        ridge_prot_mse = float(((h_protected @ dw_r.T + db_r) ** 2).mean().item())

        rows.append(
            {
                "num_edits_B": float(b_eff),
                "hidden_dim_d": float(d_hid),
                "protected_rows_p": float(h_protected.shape[0]),
                "capacity_exceeded_p_plus_B_gt_d": float(
                    1.0 if (h_protected.shape[0] + b_eff) > d_hid else 0.0
                ),
                "alphaedit_target_mse": null_tgt_mse,
                "alphaedit_protected_mse": null_prot_mse,
                "dual_ridge_target_mse": ridge_tgt_mse,
                "dual_ridge_protected_mse": ridge_prot_mse,
            }
        )
    return rows
