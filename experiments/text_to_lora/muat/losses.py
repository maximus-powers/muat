"""Reconstruction losses and activation covariance accumulation for T2L.

Provides drop-in reconstruction losses for Sakana's vendored `recon_trainer.py`:
- `factor_l1`: exact upstream z-score factorized L1 loss (unmodified default).
- `effective_update_identity`: low-rank effective-update MSE with `Sigma = I`.
- `effective_update_fit_cov`: fit-only activation-covariance weighted MSE
  `tr((dW_hat - dW) Sigma_fit (dW_hat - dW)^T)` computed in low-rank form
  without materializing dense `[out_features, in_features]` matrices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

LOSS_FACTOR_L1 = "factor_l1"
LOSS_EFFECTIVE_UPDATE_IDENTITY = "effective_update_identity"
LOSS_EFFECTIVE_UPDATE_FIT_COV = "effective_update_fit_cov"

VALID_LOSS_MODES: tuple[str, ...] = (
    LOSS_FACTOR_L1,
    LOSS_EFFECTIVE_UPDATE_IDENTITY,
    LOSS_EFFECTIVE_UPDATE_FIT_COV,
)


def _import_torch() -> Any:
    import torch

    return torch


def effective_update_mse_lowrank(
    pred_a: Any,
    pred_b: Any,
    target_a: Any,
    target_b: Any,
    *,
    sigma: Any = None,
    scale: float = 1.0,
) -> Any:
    """Compute mean `tr((dW_hat - dW) Sigma (dW_hat - dW)^T)` in low-rank form.

    Parameters
    ----------
    pred_a, target_a:
        Tensors of shape `[..., r, in_features]`.
    pred_b, target_b:
        Tensors of shape `[..., out_features, r]`.
    sigma:
        Optional symmetric PSD covariance `[..., in_features, in_features]`
        broadcastable to the leading dimensions of `pred_a`. Uses identity when
        `None`.
    scale:
        LoRA scaling factor `alpha / r`.
    """
    torch = _import_torch()
    pa = pred_a.float()
    pb = pred_b.float()
    ta = target_a.float()
    tb = target_b.float()

    # Concatenate into E = B_cat @ A_cat where B_cat = [pb, -tb], A_cat = [pa; ta].
    b_cat = torch.cat([pb, -tb], dim=-1)  # [..., out, 2r]
    a_cat = torch.cat([pa, ta], dim=-2)  # [..., 2r, in]

    # Gram matrix on output side: G_B = B_cat^T B_cat  [..., 2r, 2r]
    g_b = torch.matmul(b_cat.transpose(-1, -2), b_cat)

    # Gram matrix on input side: G_A = A_cat Sigma A_cat^T  [..., 2r, 2r]
    if sigma is None:
        g_a = torch.matmul(a_cat, a_cat.transpose(-1, -2))
    else:
        sig = sigma.to(device=a_cat.device, dtype=torch.float32)
        a_sig = torch.matmul(a_cat, sig)
        g_a = torch.matmul(a_sig, a_cat.transpose(-1, -2))

    # tr(E Sigma E^T) = tr(G_B G_A) = sum(G_B * G_A)
    sq_norm = (g_b * g_a).sum(dim=(-2, -1)).clamp_min(0.0)
    out_dim = float(pb.shape[-2])
    in_dim = float(pa.shape[-1])
    scaled = (float(scale) ** 2) * sq_norm / (out_dim * in_dim)
    return scaled.mean()


def compute_module_recon_loss(
    loss_mode: str,
    pred_a: Any,
    pred_b: Any,
    target_a: Any,
    target_b: Any,
    *,
    hypermod: Any,
    target_module: str,
    fit_covariances: Mapping[str, Any] | None = None,
) -> tuple[Any, float]:
    """Compute one module's reconstruction loss for `recon_trainer.compute_loss`.

    `pred_a`, `target_a` have shape `[n_tasks, n_layers, n_embs, r, in_features]`
    and `pred_b`, `target_b` have `[n_tasks, n_layers, n_embs, out_features, r]`.
    """
    torch = _import_torch()
    import torch.nn.functional as F

    if loss_mode not in VALID_LOSS_MODES:
        raise ValueError(
            f"Unknown muat_loss_mode {loss_mode!r}; use {VALID_LOSS_MODES}"
        )

    if hypermod.pred_z_score:
        avg_a = hypermod.mean_recon_target["A"][target_module].unsqueeze(0).unsqueeze(2)
        avg_b = hypermod.mean_recon_target["B"][target_module].unsqueeze(0).unsqueeze(2)
        std_a = hypermod.std_recon_target["A"][target_module].unsqueeze(0).unsqueeze(2)
        std_b = hypermod.std_recon_target["B"][target_module].unsqueeze(0).unsqueeze(2)
        raw_pred_a = pred_a * (std_a + 1e-10) + avg_a
        raw_pred_b = pred_b * (std_b + 1e-10) + avg_b
    else:
        raw_pred_a = pred_a
        raw_pred_b = pred_b

    with torch.no_grad():
        unnorm_err = (
            F.l1_loss(raw_pred_a.detach(), target_a)
            + F.l1_loss(raw_pred_b.detach(), target_b)
        ).item() / 2.0

    if loss_mode == LOSS_FACTOR_L1:
        if hypermod.pred_z_score:
            z_tgt_a = (target_a - avg_a) / (std_a + 1e-10)
            z_tgt_b = (target_b - avg_b) / (std_b + 1e-10)
            loss = F.l1_loss(pred_a, z_tgt_a) / 2.0 + F.l1_loss(pred_b, z_tgt_b) / 2.0
        else:
            loss = F.l1_loss(pred_a, target_a) / 2.0 + F.l1_loss(pred_b, target_b) / 2.0
        return loss, unnorm_err

    scale = float(getattr(hypermod, "scaling", 1.0))
    if loss_mode == LOSS_EFFECTIVE_UPDATE_IDENTITY:
        loss = effective_update_mse_lowrank(
            raw_pred_a, raw_pred_b, target_a, target_b, sigma=None, scale=scale
        )
        return loss, unnorm_err

    # Fit-only activation-covariance weighted effective update loss.
    if not fit_covariances or target_module not in fit_covariances:
        raise ValueError(
            f"fit_covariances missing module {target_module!r} for "
            f"loss_mode={LOSS_EFFECTIVE_UPDATE_FIT_COV!r}"
        )
    # Expected shape: [n_layers, in_features, in_features] -> [1, n_layers, 1, d, d]
    sigma = fit_covariances[target_module]
    if sigma.ndim == 3:
        sigma = sigma.unsqueeze(0).unsqueeze(2)
    loss = effective_update_mse_lowrank(
        raw_pred_a, raw_pred_b, target_a, target_b, sigma=sigma, scale=scale
    )
    return loss, unnorm_err


class ActivationCovarianceAccumulator:
    """Streaming fit-only input second-moment estimator `Sigma_fit = E[x x^T]`.

    Hooks onto target linear modules during forward passes on fit-only prompts
    and accumulates FP64 uncentered second moments `x^T x / N` with an optional
    ridge floor for numerical stability.
    """

    def __init__(
        self,
        model: Any,
        module_paths: Sequence[str],
        *,
        ridge: float = 1e-4,
    ) -> None:
        self.model = model
        self.module_paths = tuple(module_paths)
        self.ridge = float(ridge)
        self._handles: list[Any] = []
        self._sums: dict[str, Any] = {}
        self._counts: dict[str, int] = {}

    def _make_hook(self, path: str) -> Any:
        torch = _import_torch()

        def _hook(_mod: Any, inputs: tuple[Any, ...], _output: Any) -> None:
            x = inputs[0].detach().to(torch.float64)
            flat = x.reshape(-1, x.shape[-1])
            gram = flat.T @ flat
            if path not in self._sums:
                self._sums[path] = gram.cpu()
                self._counts[path] = int(flat.shape[0])
            else:
                self._sums[path] += gram.cpu()
                self._counts[path] += int(flat.shape[0])

        return _hook

    def __enter__(self) -> ActivationCovarianceAccumulator:
        for path in self.module_paths:
            mod = self.model.get_submodule(path)
            self._handles.append(mod.register_forward_hook(self._make_hook(path)))
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def covariances(self) -> dict[str, Any]:
        """Return trace-normalized PSD covariance matrices per module path."""
        torch = _import_torch()
        out: dict[str, Any] = {}
        for path in self.module_paths:
            n = self._counts.get(path, 0)
            if n <= 0:
                raise RuntimeError(f"No activations recorded for module {path!r}.")
            cov = self._sums[path] / float(n)
            dim = int(cov.shape[0])
            trace = float(torch.trace(cov).item())
            if trace > 0.0:
                cov = cov * (float(dim) / trace)
            eye = torch.eye(dim, dtype=torch.float64)
            cov = 0.5 * (cov + cov.T) + self.ridge * eye
            out[path] = cov.to(torch.float32)
        return out
