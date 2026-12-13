"""Minimal drop-in bridge imported by vendored Sakana Text-to-LoRA hooks.

When MUAT options are left at their defaults (`muat_loss_mode="factor_l1"`,
`seal_full_eval=False`, `task_emb_projector=None`), Sakana's vendored training
and evaluation code executes with zero behavior change.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from muat.losses import (
    LOSS_EFFECTIVE_UPDATE_FIT_COV,
    LOSS_EFFECTIVE_UPDATE_IDENTITY,
    LOSS_FACTOR_L1,
    compute_module_recon_loss,
)

__all__ = [
    "LOSS_EFFECTIVE_UPDATE_FIT_COV",
    "LOSS_EFFECTIVE_UPDATE_IDENTITY",
    "LOSS_FACTOR_L1",
    "compute_dropin_module_loss",
    "should_use_dropin_loss",
]


def should_use_dropin_loss(args: Any) -> bool:
    """Return True only when an explicit MUAT reconstruction loss is requested."""
    mode = getattr(args, "muat_loss_mode", LOSS_FACTOR_L1)
    return bool(mode and mode != LOSS_FACTOR_L1)


def compute_dropin_module_loss(
    args: Any,
    hypermod: Any,
    target_module: str,
    pred_a: Any,
    pred_b: Any,
    target_a: Any,
    target_b: Any,
    fit_covariances: Mapping[str, Any] | None = None,
) -> tuple[Any, float]:
    """Compute one module's reconstruction loss for `recon_trainer.compute_loss`."""
    mode = getattr(args, "muat_loss_mode", LOSS_FACTOR_L1)
    covs = fit_covariances
    if covs is None:
        covs = getattr(args, "muat_fit_covariances", None)
    return compute_module_recon_loss(
        mode,
        pred_a,
        pred_b,
        target_a,
        target_b,
        hypermod=hypermod,
        target_module=target_module,
        fit_covariances=covs,
    )
