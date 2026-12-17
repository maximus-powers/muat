"""Screen planted exposure using the lower tail of token log probabilities."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from behavioral_fingerprinting.decontamination import canary_gap, min_k_percent_prob


@dataclass(frozen=True)
class MinKGate:
    """Shi et al. Min-K% with a paired canary gap calibrated on clean controls.

    Order and residual alerts remain diagnostics. A flag is a quarantine
    decision for this panel, never proof of pretraining membership.
    """

    percent: float = 20.0
    score_threshold: float = -2.0
    gap_threshold: float = 2.0

    def __post_init__(self) -> None:
        if (
            not 0 < self.percent <= 100
            or not math.isfinite(self.score_threshold)
            or self.score_threshold > 0
            or not math.isfinite(self.gap_threshold)
        ):
            raise ValueError("Invalid lower-tail gate")

    def quarantine(self, verbatim: Sequence[float], renamed: Sequence[float]) -> bool:
        score = min_k_percent_prob(verbatim, self.percent)
        control = min_k_percent_prob(renamed, self.percent)
        return (
            score > self.score_threshold
            and canary_gap(score, control) > self.gap_threshold
        )
