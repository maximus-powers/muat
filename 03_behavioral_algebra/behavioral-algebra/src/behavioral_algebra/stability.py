"""Distribution drift on a shared outcome space."""

from torch import Tensor


def prefix_preservation_kl(previous: Tensor, current: Tensor) -> Tensor:
    """Forward KL per row of class logits. Leading axes are preserved."""
    if previous.shape != current.shape:
        raise ValueError("Expected aligned logits")
    log_p = previous.log_softmax(-1)
    return (log_p.exp() * (log_p - current.log_softmax(-1))).sum(-1).clamp_min(0)
