"""Float64 inverse tracking for column-oriented edit keys."""

import torch
from torch import Tensor


class WoodburyGramAccumulator:
    """Start at a regularized Gram, optionally including a saved key sum."""

    def __init__(self, base_gram: Tensor, cache_c: Tensor | None = None):
        if base_gram.ndim != 2 or base_gram.size(0) != base_gram.size(1):
            raise ValueError("Expected a square Gram")
        self.gram = base_gram.detach().double().clone()
        if cache_c is not None:
            if cache_c.shape != self.gram.shape:
                raise ValueError("Incompatible key sum")
            self.gram += cache_c.detach().to(self.gram)
        self.inverse = torch.linalg.solve(self.gram, self._identity(len(self.gram)))

    def _identity(self, size: int) -> Tensor:
        return torch.eye(size, dtype=self.gram.dtype, device=self.gram.device)

    def _columns(self, keys: Tensor) -> Tensor:
        keys = keys[:, None] if keys.ndim == 1 else keys
        if keys.ndim != 2 or len(keys) != len(self.gram) or not keys.size(1):
            raise ValueError("Expected one or more key columns")
        return keys.detach().to(self.gram)

    def update(self, keys: Tensor) -> Tensor:
        """Apply Sherman-Morrison for one column or Woodbury for a block."""
        k = self._columns(keys)
        left = self.inverse @ k
        middle = self._identity(k.size(1)) + k.T @ left
        right = k.T @ self.inverse
        if k.size(1) == 1:
            correction = right / middle
        else:
            correction = torch.linalg.solve(middle, right)
        self.inverse -= left @ correction
        self.gram += k @ k.T
        return self.inverse

    def verify_against_direct_solve(self, keys: Tensor) -> dict[str, float]:
        """Compare current solutions for RHS columns without advancing state."""
        k = self._columns(keys)
        direct = torch.linalg.solve(self.gram, k)
        diff = self.inverse @ k - direct
        floor = torch.finfo(self.gram.dtype).eps
        maximum = direct.abs().max().clamp_min(floor)
        norm = direct.norm().clamp_min(floor)
        return {
            "max_rel_diff": (diff.abs().max() / maximum).item(),
            "frobenius_rel_diff": (diff.norm() / norm).item(),
        }
