"""Loop diagnostics and rank-one patches for AHA-style edits."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

WINDOW = 16


def loop_onset(tokens: Sequence[int]) -> int | None:
    """Return the first repeated window end with ≥80% repeats over ≥512 tokens.

    Matches the detector in Khamis et al. (2026), section 3. A finished
    answer and a capped answer are distinguished by the caller.
    """
    if len(tokens) < 512:
        return None
    seen: set[tuple[int, ...]] = set()
    repeated = bytearray(len(tokens))
    for end in range(WINDOW - 1, len(tokens)):
        window = tuple(tokens[end + 1 - WINDOW : end + 1])
        repeated[end] = window in seen
        seen.add(window)
    count = 0
    first = None
    for end in range(len(tokens) - 1, -1, -1):
        count += repeated[end]
        remaining = len(tokens) - end
        if remaining >= 512 and repeated[end] and count * 5 >= 4 * remaining:
            first = end
    return first


@dataclass(frozen=True)
class RetryStats:
    """Separate AHA's contrast from completion at the generation budget."""

    attempts: int
    loops: int
    stops: int

    @property
    def matched(self) -> bool:
        return 0 < self.loops < self.attempts


def retry_stats(retries: Sequence[Sequence[int]], *, budget: int) -> RetryStats:
    """Score unpadded continuations, counting a budget hit as censored."""
    if budget < 1 or any(len(ids) > budget for ids in retries):
        raise ValueError("Invalid continuation budget")
    return RetryStats(
        attempts=len(retries),
        loops=sum(loop_onset(ids) is not None for ids in retries),
        stops=sum(len(ids) < budget for ids in retries),
    )


def rewind_margin(*, window_start: bool = False) -> int:
    """Offset for an exclusive slice before a zero-based window-end index."""
    return WINDOW - 1 if window_start else 8


def rank_one_patch(
    weight: torch.Tensor, direction: torch.Tensor, trigger: torch.Tensor
) -> torch.Tensor:
    """Construct a new down-projection matrix, rounding once to its original dtype."""
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("Expected a floating point matrix")
    if direction.shape != (weight.shape[0],) or trigger.shape != (weight.shape[1],):
        raise ValueError("Direction or trigger does not match the projection")
    update = torch.outer(
        direction.to(weight.device, torch.float64),
        trigger.to(weight.device, torch.float64),
    )
    result = (weight.double() + update).to(weight.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite patch")
    return result
