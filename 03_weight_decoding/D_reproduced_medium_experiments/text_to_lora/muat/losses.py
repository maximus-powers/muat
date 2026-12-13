"""Compatibility imports for the original study entry point."""

from weight_decoding.adapter_losses import (
    LOSS_FACTOR_L1 as LOSS_FACTOR_L1,
    LOSS_EFFECTIVE_UPDATE_IDENTITY as LOSS_EFFECTIVE_UPDATE_IDENTITY,
    LOSS_EFFECTIVE_UPDATE_FIT_COV as LOSS_EFFECTIVE_UPDATE_FIT_COV,
    VALID_LOSS_MODES as VALID_LOSS_MODES,
    effective_update_mse_lowrank as effective_update_mse_lowrank,
    compute_module_recon_loss as compute_module_recon_loss,
    ActivationCovarianceAccumulator as ActivationCovarianceAccumulator,
)
