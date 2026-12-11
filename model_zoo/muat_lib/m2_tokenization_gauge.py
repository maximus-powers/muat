"""M2 Tokenization & Gauge Canonicalization: Theta/SANE & Continuous Gauges.

Implements multi-layout weight chunk tokenization (row, col, 2D block, coupled
neuron, balanced SVD), activation-covariance H-norm loss decomposition, and
continuous ReLU-diagonal / QK-orthogonal / balanced-LoRA gauge operators.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

ChunkLayout = Literal["row", "col", "block_2d", "coupled_neuron", "balanced_svd"]


@dataclass(frozen=True)
class WeightTokenBatch:
    """Tokenized weight chunks with valid-coordinate masks across variable widths."""

    layout: ChunkLayout
    tokens: torch.Tensor
    valid_mask: torch.Tensor
    chunk_size: int
    orig_shape: tuple[int, int]


def _factor_2d_block_shape(chunk_size: int) -> tuple[int, int]:
    """Factor ``chunk_size`` into near-square ``(side_r, side_c)`` with ``side_r > 1``."""
    if chunk_size < 4:
        raise ValueError("block_2d requires factorable chunk_size >= 4.")
    root = int(chunk_size**0.5)
    side_r = 1
    for cand in range(root, 1, -1):
        if chunk_size % cand == 0:
            side_r = cand
            break
    if side_r <= 1:
        raise ValueError(
            f"block_2d requires composite 2D chunk_size, got prime {chunk_size}."
        )
    return side_r, chunk_size // side_r


def tokenize_weight_matrix(
    weight: torch.Tensor,
    chunk_size: int = 32,
    layout: ChunkLayout = "row",
    incoming_next: torch.Tensor | None = None,
) -> WeightTokenBatch:
    """Slice a 2D weight matrix into fixed-width tokens with explicit padding masks."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    d_out, d_in = int(weight.shape[0]), int(weight.shape[1])

    if layout == "row":
        rem = d_in % chunk_size
        pad = (0, (chunk_size - rem) % chunk_size)
        padded = torch.nn.functional.pad(weight, pad)
        mask_2d = torch.nn.functional.pad(
            torch.ones_like(weight, dtype=torch.bool), pad, value=False
        )
        tokens = padded.reshape(-1, chunk_size)
        mask = mask_2d.reshape(-1, chunk_size)
    elif layout == "col":
        wt = weight.transpose(0, 1).contiguous()
        rem = d_out % chunk_size
        pad = (0, (chunk_size - rem) % chunk_size)
        padded = torch.nn.functional.pad(wt, pad)
        mask_2d = torch.nn.functional.pad(
            torch.ones_like(wt, dtype=torch.bool), pad, value=False
        )
        tokens = padded.reshape(-1, chunk_size)
        mask = mask_2d.reshape(-1, chunk_size)
    elif layout == "block_2d":
        side_r, side_c = _factor_2d_block_shape(chunk_size)
        pad_r = (side_r - (d_out % side_r)) % side_r
        pad_c = (side_c - (d_in % side_c)) % side_c
        padded = torch.nn.functional.pad(weight, (0, pad_c, 0, pad_r))
        mask_2d = torch.nn.functional.pad(
            torch.ones_like(weight, dtype=torch.bool),
            (0, pad_c, 0, pad_r),
            value=False,
        )
        nr, nc = padded.shape[0] // side_r, padded.shape[1] // side_c
        tokens = (
            padded.reshape(nr, side_r, nc, side_c)
            .permute(0, 2, 1, 3)
            .reshape(nr * nc, chunk_size)
        )
        mask = (
            mask_2d.reshape(nr, side_r, nc, side_c)
            .permute(0, 2, 1, 3)
            .reshape(nr * nc, chunk_size)
        )
    elif layout == "coupled_neuron":
        if incoming_next is None or incoming_next.shape[1] != d_out:
            raise ValueError("coupled_neuron requires incoming_next of shape (*, d_out).")
        coupled = torch.cat([weight, incoming_next.transpose(0, 1)], dim=1)
        return tokenize_weight_matrix(coupled, chunk_size=chunk_size, layout="row")
    elif layout == "balanced_svd":
        b_bal, a_bal, _ = canonical_balanced_lora_factors(weight, rank=min(d_out, d_in))
        stacked = torch.cat([b_bal.transpose(0, 1), a_bal], dim=1)
        sub = tokenize_weight_matrix(stacked, chunk_size=chunk_size, layout="row")
        return WeightTokenBatch(
            layout="balanced_svd",
            tokens=sub.tokens,
            valid_mask=sub.valid_mask,
            chunk_size=chunk_size,
            orig_shape=(d_out, d_in),
        )
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    return WeightTokenBatch(
        layout=layout,
        tokens=tokens,
        valid_mask=mask,
        chunk_size=chunk_size,
        orig_shape=(d_out, d_in),
    )


def h_norm_covariance_loss_decomposition(
    delta_w_chunks: list[torch.Tensor],
    act_chunks: list[torch.Tensor],
    *,
    full_delta_w: torch.Tensor | None = None,
    full_act: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Decompose functional activation error Tr(dW Sigma_H dW^T) across weight chunks.

    Computes the unchunked full activation error ``||H dW^T||_F^2``, the chunk-diagonal
    sum ``sum_i ||H_i dW_i^T||_F^2``, and the signed off-diagonal cross-covariance
    ``2 * sum_{i < j} <H_i dW_i^T, H_j dW_j^T>`` independently (never as ``full - diag``).
    """
    if len(delta_w_chunks) != len(act_chunks) or not delta_w_chunks:
        raise ValueError("delta_w_chunks and act_chunks must be non-empty equal lists.")
    dw_full = (
        full_delta_w
        if full_delta_w is not None
        else torch.cat(delta_w_chunks, dim=1)
    )
    act_full = (
        full_act
        if full_act is not None
        else torch.cat(act_chunks, dim=1)
    )
    unchunked_out = act_full @ dw_full.transpose(0, 1)
    full_loss = (unchunked_out * unchunked_out).sum()

    chunk_outputs = [
        act @ dw.transpose(0, 1)
        for dw, act in zip(delta_w_chunks, act_chunks, strict=True)
    ]
    z0 = torch.zeros((), dtype=full_loss.dtype, device=full_loss.device)
    diag_loss = sum(((out * out).sum() for out in chunk_outputs), start=z0)

    signed_cross = torch.zeros((), dtype=full_loss.dtype, device=full_loss.device)
    n_chunks = len(chunk_outputs)
    for i in range(n_chunks):
        out_i = chunk_outputs[i]
        for j in range(i + 1, n_chunks):
            signed_cross = signed_cross + 2.0 * (out_i * chunk_outputs[j]).sum()

    abs_res = (full_loss - (diag_loss + signed_cross)).abs()
    rel_res = abs_res / torch.clamp_min(full_loss, 1.0)
    raw_frob = sum(((dw * dw).sum() for dw in delta_w_chunks), start=z0)
    return {
        "full_h_norm_sq": full_loss,
        "chunk_diag_sq": diag_loss,
        "cross_chunk_covariance": signed_cross,
        "signed_cross_chunk_covariance": signed_cross,
        "abs_decomposition_residual": abs_res,
        "rel_decomposition_residual": rel_res,
        "raw_frobenius_sq": raw_frob,
    }


def apply_relu_positive_rescaling(
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_out: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact function-preserving positive ReLU rescaling (D*W1, D*b1, W2*D^-1)."""
    if torch.any(scales <= 0):
        raise ValueError("ReLU gauge rescaling requires strictly positive scales.")
    d_col = scales.unsqueeze(1)
    d_inv_row = (1.0 / scales).unsqueeze(0)
    return w_in * d_col, b_in * scales, w_out * d_inv_row


def canonical_balanced_relu_pair(
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_out: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Balance incoming/outgoing ReLU neuron norms so ||row_i(W1,b1)|| == ||col_i(W2)||."""
    in_norm = torch.sqrt((w_in * w_in).sum(dim=1) + b_in * b_in).clamp_min(eps)
    out_norm = torch.sqrt((w_out * w_out).sum(dim=0)).clamp_min(eps)
    scales = torch.sqrt(out_norm / in_norm)
    return apply_relu_positive_rescaling(w_in, b_in, w_out, scales)


def apply_qk_orthogonal_gauge(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    rot_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply attention score-preserving gauge (R @ W_Q, R @ W_K) for R in O(d_k)."""
    return rot_r @ w_q, rot_r @ w_k


def canonical_balanced_lora_factors(
    delta_w: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute balanced SVD factors (B, A, s) with B^T B = A A^T = diag(s) and sign anchor."""
    orig_dtype = delta_w.dtype
    u, s, vh = torch.linalg.svd(delta_w.to(torch.float64), full_matrices=False)
    r_eff = min(rank, int(s.shape[0]))
    u_r = u[:, :r_eff]
    s_r = s[:r_eff]
    vh_r = vh[:r_eff, :]

    # Deterministic sign anchor: largest-magnitude entry in each left singular vector >= 0.
    max_idx = torch.argmax(u_r.abs(), dim=0, keepdim=True)
    top_vals = torch.gather(u_r, 0, max_idx).squeeze(0)
    signs = torch.where(top_vals >= 0, torch.ones_like(top_vals), -torch.ones_like(top_vals))
    u_r = u_r * signs.unsqueeze(0)
    vh_r = vh_r * signs.unsqueeze(1)

    root_s = torch.sqrt(s_r.clamp_min(0.0))
    b_bal = (u_r * root_s.unsqueeze(0)).to(orig_dtype)
    a_bal = (vh_r * root_s.unsqueeze(1)).to(orig_dtype)
    return b_bal, a_bal, s_r.to(orig_dtype)
