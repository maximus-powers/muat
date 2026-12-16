"""Shapes and immutable settings for residual stream refinement."""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

from torch import Tensor

ConditioningMode = Literal["open_loop", "weight_only", "residual_only", "dual_state"]
DepthMode = Literal["depth_indexed", "weight_tied"]
ClaimTier = Literal["confirmatory", "exploratory"]


def _positive(*values: int) -> None:
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError("Expected positive integer dimensions and counts")


@dataclass(frozen=True)
class RefinementBlock:
    """Write U (..., width, rank), read V (..., rank, width), scalar gates (...,)."""

    write: Tensor
    read: Tensor
    alpha: Tensor

    def __post_init__(self) -> None:
        if (
            self.read.ndim < 2
            or self.write.ndim < 2
            or self.read.numel() == 0
            or self.read.shape != self.write.transpose(-2, -1).shape
            or self.alpha.shape != self.read.shape[:-2]
        ):
            raise ValueError("Incompatible low-rank factors or gate shape")

    def select(self, index: int) -> "RefinementBlock":
        return RefinementBlock(self.write[index], self.read[index], self.alpha[index])


@dataclass(frozen=True)
class RefinerConfig:
    fingerprint_dim: int
    stream_dim: int
    rank: int
    hidden_dim: int = 64
    depth: int = 8
    conditioning_mode: ConditioningMode = "dual_state"
    depth_mode: DepthMode = "depth_indexed"
    use_anchor_context: bool = False
    scale_by_residual_norm: bool | None = None

    def __post_init__(self) -> None:
        _positive(
            self.fingerprint_dim,
            self.stream_dim,
            self.rank,
            self.hidden_dim,
            self.depth,
        )
        if self.conditioning_mode not in get_args(
            ConditioningMode
        ) or self.depth_mode not in get_args(DepthMode):
            raise ValueError("Unknown conditioning or depth mode")
        if type(self.use_anchor_context) is not bool or (
            self.scale_by_residual_norm is not None
            and type(self.scale_by_residual_norm) is not bool
        ):
            raise ValueError("Expected boolean anchor and residual scaling flags")

    @property
    def uses_residual_norm(self) -> bool:
        if self.scale_by_residual_norm is None:
            return self.depth_mode == "weight_tied"
        return self.scale_by_residual_norm

    @property
    def uses_weights(self) -> bool:
        return self.conditioning_mode in ("weight_only", "dual_state")

    @property
    def uses_feedback(self) -> bool:
        return self.conditioning_mode in ("residual_only", "dual_state")


@dataclass(frozen=True)
class BeamSearchConfig:
    depth: int
    beam_width: int = 1
    beam_keep: int = 1
    collateral_weight: float = 0.0
    damping: float = 0.0

    def __post_init__(self) -> None:
        _positive(self.depth, self.beam_width, self.beam_keep)
        if self.beam_keep > self.beam_width:
            raise ValueError("Cannot retain more than the initial proposal count")
        if any(
            not isfinite(x) or x < 0 for x in (self.collateral_weight, self.damping)
        ):
            raise ValueError("Invalid collateral weight or Tikhonov damping")


def _check_disjoint(*groups: Sequence[Hashable]) -> None:
    seen: set[Hashable] = set()
    for group in groups:
        if seen.intersection(group) or len(set(group)) != len(group):
            raise ValueError("Duplicate split identity")
        seen.update(group)


@dataclass(frozen=True)
class DisjointSplitSpec:
    """Use globally unique row IDs. Optional content hashes detect aliases."""

    probe_ids: tuple[Hashable, ...]
    fit_ids: tuple[Hashable, ...]
    val_ids: tuple[Hashable, ...]
    test_ids: tuple[Hashable, ...]
    hashes: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self) -> None:
        groups = (self.probe_ids, self.fit_ids, self.val_ids, self.test_ids)
        _check_disjoint(*groups)
        if self.hashes is not None:
            if tuple(map(len, self.hashes)) != tuple(map(len, groups)):
                raise ValueError("Supply one content hash per split row")
            _check_disjoint(*self.hashes)
