"""Regularized canonical coordinates fitted on paired bridge probes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]


def _rows(data: ArrayLike) -> Matrix:
    rows = np.asarray(data, dtype=np.float64)
    if rows.ndim != 2 or not rows.size or not np.isfinite(rows).all():
        raise ValueError("Expected a finite probe matrix")
    return rows


def _whitener(rows: Matrix, tau: float) -> Matrix:
    """Return supported axes scaled by the regularized inverse standard deviation."""
    _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    keep = singular > singular[0] * max(rows.shape) * np.finfo(float).eps
    if not keep.any():
        raise ValueError("Bridge has no supported directions")
    axes: Matrix = vt[keep].T / np.sqrt(singular[keep] ** 2 / (len(rows) - 1) + tau)
    return axes


@dataclass(frozen=True)
class LowRankTikhonovRosettaChart:
    left_mean: Matrix
    right_mean: Matrix
    left_axes: Matrix
    right_axes: Matrix

    @classmethod
    def fit(
        cls, left_bridge: ArrayLike, right_bridge: ArrayLike, *, rank: int, tau: float
    ) -> LowRankTikhonovRosettaChart:
        """Fit Ridge-CCA on paired rows. Never construct feature covariance matrices."""
        x, y = _rows(left_bridge), _rows(right_bridge)
        if (
            len(x) < 2
            or len(x) != len(y)
            or type(rank) is not int
            or rank < 1
            or not 0 < tau < math.inf
        ):
            raise ValueError(
                "Expected paired bridge probes, positive rank and finite positive ridge"
            )
        mx, my = x.mean(axis=0), y.mean(axis=0)
        x, y = x - mx, y - my
        a, b = _whitener(x, tau), _whitener(y, tau)
        cross = (x @ a).T @ (y @ b) / (len(x) - 1)
        u, s, vt = np.linalg.svd(cross, full_matrices=False)
        r = min(rank, int(np.count_nonzero(s > max(cross.shape) * np.finfo(float).eps)))
        if not r:
            raise ValueError("No shared bridge directions")
        return cls(mx, my, a @ u[:, :r], b @ vt[:r].T)

    def similarity(
        self, left: ArrayLike, right: ArrayLike, *, cosine: bool = True
    ) -> Matrix:
        """Continuous pairwise scores with no binning, ranking or artificial jitter."""

        def project(data: ArrayLike, mean: Matrix, axes: Matrix) -> Matrix:
            rows = _rows(data)
            if rows.shape[1] != mean.size:
                raise ValueError("Unexpected feature width")
            z = (rows - mean) @ axes
            if cosine:
                lengths = np.linalg.norm(z, axis=1, keepdims=True)
                if (lengths == 0).any():
                    raise ValueError("Undefined cosine at the chart origin")
                z = z / lengths
            return z

        return (
            project(left, self.left_mean, self.left_axes)
            @ project(right, self.right_mean, self.right_axes).T
        )


class ChatTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str: ...


def format_probe_for_tokenizer(
    tokenizer: object, prompt: str, system_prompt: str | None = None
) -> str:
    """Preserve raw continuations when the tokenizer has no chat template."""
    if not getattr(tokenizer, "chat_template", None):
        return prompt
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return cast(ChatTokenizer, tokenizer).apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
