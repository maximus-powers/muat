"""Calibration diagnostics for choosing a dense receiver before compilation."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BaseFamilySuperpositionHeadroom:
    """Compare Qwen2.5, Llama-3.2/3.1, Gemma-2 or Mistral on a common task panel.

    Each activation and protected key is a row. Spectral headroom is the
    fractional width unused by the covariance participation ratio. Load is
    the number of represented features per effective dimension. These are
    proxies for editability, conditional on the choice of probes.
    """

    family: str
    nullity: int
    width: int
    spectral_headroom: float
    effective_load: float
    gain_per_billion: float | None

    @classmethod
    def measure(
        cls,
        family: str,
        *,
        parameters: int,
        features: int,
        protected_keys: Tensor,
        activations: Tensor,
        residual_before: float,
        residual_after: float,
        veto_clean: bool,
    ) -> BaseFamilySuperpositionHeadroom:
        if (
            not family.strip()
            or any(type(n) is not int or n <= 0 for n in (parameters, features))
            or any(not 0 <= r < math.inf for r in (residual_before, residual_after))
            or any(
                x.ndim != 2
                or not x.numel()
                or not x.is_floating_point()
                or not torch.isfinite(x).all()
                for x in (protected_keys, activations)
            )
            or activations.size(1) != protected_keys.size(1)
            or type(veto_clean) is not bool
        ):
            raise ValueError("Invalid receiver or calibration measurements")
        width = activations.size(1)
        nullity = width - int(torch.linalg.matrix_rank(protected_keys.double()))
        x = activations.double()
        spectrum = torch.linalg.svdvals(x - x.mean(0)).square()
        if not 0 < float(spectrum.sum()) < math.inf:
            raise ValueError("Degenerate activation covariance")
        effective = float((spectrum / spectrum.sum()).square().sum().reciprocal())
        gain = (residual_before - residual_after) * 1e9 / parameters
        return cls(
            family,
            nullity,
            width,
            max(0.0, 1 - effective / width),
            features / effective,
            gain if veto_clean else None,
        )

    @staticmethod
    def select(
        candidates: Iterable[BaseFamilySuperpositionHeadroom],
    ) -> BaseFamilySuperpositionHeadroom:
        """Prefer clean gain, breaking ties by free fraction, spectrum and load."""
        eligible = [c for c in candidates if c.gain_per_billion is not None]
        if not eligible:
            raise ValueError("No veto-clean receiver")
        return max(
            eligible,
            key=lambda c: (
                c.gain_per_billion or 0.0,
                c.nullity / c.width,
                c.spectral_headroom,
                -c.effective_load,
            ),
        )
