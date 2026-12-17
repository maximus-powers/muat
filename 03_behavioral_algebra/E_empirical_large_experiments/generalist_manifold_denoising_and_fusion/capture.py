"""Aligned tensors for the fitted observation model."""

from dataclasses import dataclass

from torch import Tensor


@dataclass
class Panel:
    steps: Tensor  # item, donor, stage, content
    orbit: Tensor
    first: Tensor
    second: Tensor  # composite, intermediate, donor, content
