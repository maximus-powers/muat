"""Donor-derived Fisher-RVQ multi-donor circuit compression and packed bitstream synthesis.

Compresses and re-synthesizes multi-donor circuit matrices through discrete multi-subspace
residual product vector quantization (RVQ) with activation-covariance (Fisher proxy)
column pre-weighting, half-split 2D rotary pair preservation and zero post-compilation
weight gradient steps. This module performs donor-derived circuit compression and
re-synthesis rather than donor-free weight generation.

Also provides the skew-orthogonal operator J in SO(2m) satisfying the exact quadratic
identity x^T J x = 0 for every x in R^{2m}, which eliminates direct self-inner-products
on shared representations and empirically attenuates residual skip-path self-token logits
when composed with donor-derived readouts (without implying (J e_v)^T l_v = 0 on
independent untied vectors e_v != l_v).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

_HEADER_FMT = "<4sBBHIIIIIIIf"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_MAGIC = b"FRVQ"
_FORMAT_VERSION = 1
_FLAG_ROPE_TRANSPOSED = 1
_FLAG_HAS_COL_SCALES = 2

_ARCHIVE_MAGIC = b"FRVQP001"
_ARCHIVE_HEADER_FMT = "<8sII"
_ARCHIVE_HEADER_SIZE = struct.calcsize(_ARCHIVE_HEADER_FMT)
_ARCHIVE_2D_ENTRY_FMT = "<HI"
_ARCHIVE_2D_ENTRY_SIZE = struct.calcsize(_ARCHIVE_2D_ENTRY_FMT)
_ARCHIVE_1D_ENTRY_FMT = "<HII"
_ARCHIVE_1D_ENTRY_SIZE = struct.calcsize(_ARCHIVE_1D_ENTRY_FMT)


@dataclass(frozen=True)
class VQMatrixReceipt:
    """Complete packed-bitstream rate-distortion receipt for one 2D circuit matrix."""

    name: str
    shape: tuple[int, int]
    subvec_dim: int
    num_subspaces: int
    centroids_per_subspace: int
    num_stages: int
    total_codebook_entries: int
    num_subvectors: int
    header_bytes: int
    index_bytes: int
    centroid_table_bytes: int
    column_scale_bytes: int
    total_payload_bytes: int
    packed_bits_per_param: float
    frob_norm_target: float
    frob_norm_error: float
    relative_l2_distortion: float
    payload_sha256: str


@dataclass(frozen=True)
class VQBitrateSummary:
    """Aggregated packed-bitstream storage, multi-subspace entry counts and L2 distortion."""

    total_2d_params: int
    total_payload_bytes: int
    total_index_bytes: int
    total_centroid_table_bytes: int
    total_column_scale_bytes: int
    packed_bits_per_param: float
    total_codebook_entries: int
    global_relative_l2_distortion: float


@dataclass(frozen=True)
class FRVQP001ArchiveReceipt:
    """Model-level packed FRVQP001 multi-tensor archive accounting and SHA-256 digest."""

    archive_format: str
    archive_sha256: str
    archive_total_bytes: int
    num_2d_matrices: int
    num_1d_tensors: int
    total_model_parameters: int
    total_2d_quantized_parameters: int
    total_1d_parameters: int
    quantized_2d_payload_bytes: int
    quantized_2d_index_bytes: int
    quantized_2d_centroid_table_bytes: int
    quantized_2d_column_scale_bytes: int
    full_archive_bits_per_parameter: float
    quantized_2d_bits_per_parameter: float
    total_codebook_entries: int
    fp32_stream_global_relative_l2_distortion: float
    matrix_receipts: tuple[VQMatrixReceipt, ...]


def skew_orthogonal_decouple(vectors: Tensor, *, inverse: bool = False) -> Tensor:
    """Apply skew-orthogonal J_{2m} in SO(2m): (x_1, x_2) -> (-x_2, x_1), satisfying x^T J x = 0.

    When inverse=True, applies J_{2m}^T = -J_{2m}: (y_1, y_2) -> (y_2, -y_1).
    """
    if vectors.ndim < 1 or vectors.shape[-1] < 2 or vectors.shape[-1] % 2 != 0:
        raise ValueError("Last dimension of vectors must be a positive even integer")
    half = vectors.shape[-1] // 2
    first, second = vectors[..., :half], vectors[..., half:]
    if inverse:
        return torch.cat((second, -first), dim=-1)
    return torch.cat((-second, first), dim=-1)


def permute_half_split_rope_pairs(
    weight: Tensor,
    head_dim: int = 64,
) -> tuple[Tensor, Tensor]:
    """Reorder rows [n_heads * head_dim, cols] so half-split rotary pairs (j, j + head_dim//2) are adjacent."""
    if weight.ndim != 2 or head_dim < 2 or head_dim % 2 != 0:
        raise ValueError("Expected 2D weight matrix and positive even head_dim")
    rows = weight.shape[0]
    if rows % head_dim != 0:
        raise ValueError(f"Row count {rows} is not divisible by head_dim={head_dim}")
    n_heads = rows // head_dim
    half = head_dim // 2
    heads = (
        torch.arange(n_heads, device=weight.device, dtype=torch.long).unsqueeze(1)
        * head_dim
    )
    planes = torch.arange(half, device=weight.device, dtype=torch.long).unsqueeze(0)
    even = heads + planes
    odd = heads + half + planes
    perm = torch.stack((even, odd), dim=-1).reshape(-1)
    inv_perm = torch.argsort(perm)
    return weight.index_select(0, perm), inv_perm


def invert_half_split_rope_pairs(permuted_weight: Tensor, inv_perm: Tensor) -> Tensor:
    """Restore original half-split row ordering from permute_half_split_rope_pairs."""
    if (
        permuted_weight.ndim != 2
        or inv_perm.ndim != 1
        or len(inv_perm) != permuted_weight.shape[0]
    ):
        raise ValueError("Incompatible permuted_weight and inv_perm shapes")
    return permuted_weight.index_select(0, inv_perm)


def _bits_for_cardinality(cardinality: int) -> int:
    if cardinality < 2 or cardinality > 65536:
        raise ValueError("Codebook cardinality must lie in [2, 65536]")
    return max(1, (cardinality - 1).bit_length())


def _pack_uint_codes(codes: Tensor, bits_per_code: int) -> bytes:
    """Pack 1D uint codes in [0, 2**bits_per_code) into ceil(N * bits_per_code / 8) bytes."""
    if codes.ndim != 1 or not 1 <= bits_per_code <= 16:
        raise ValueError("Expected 1D codes tensor and bits_per_code in [1, 16]")
    flat = codes.detach().cpu().to(torch.int64)
    count = int(flat.numel())
    if count == 0:
        return b""
    shifts = torch.arange(bits_per_code, dtype=torch.int64)
    bits = ((flat.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).to(torch.uint8).reshape(-1)
    total_bits = count * bits_per_code
    pad = (8 - (total_bits % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros(pad, dtype=torch.uint8)), dim=0)
    byte_weights = (1 << torch.arange(8, dtype=torch.int64)).to(torch.uint8)
    packed = (
        (bits.reshape(-1, 8) * byte_weights.unsqueeze(0)).sum(dim=1).to(torch.uint8)
    )
    return packed.numpy().tobytes()


def _unpack_uint_codes(raw: bytes, count: int, bits_per_code: int) -> Tensor:
    """Unpack count uint codes of width bits_per_code from exact packed bytes."""
    expected_bytes = (count * bits_per_code + 7) // 8
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Packed index byte length mismatch: {len(raw)} vs {expected_bytes}"
        )
    if count == 0:
        return torch.empty(0, dtype=torch.long)
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    byte_tensor = torch.from_numpy(arr)
    byte_shifts = torch.arange(8, dtype=torch.uint8)
    flat_bits = (
        ((byte_tensor.unsqueeze(1) >> byte_shifts.unsqueeze(0)) & 1)
        .reshape(-1)[: count * bits_per_code]
        .to(torch.int64)
    )
    code_shifts = torch.arange(bits_per_code, dtype=torch.int64)
    return (flat_bits.reshape(count, bits_per_code) << code_shifts.unsqueeze(0)).sum(
        dim=1
    )


def _batched_lloyd_kmeans(
    vecs_3d: Tensor,
    num_centroids: int,
    n_iters: int,
    seed: int,
    sample_cap: int = 6144,
    weights_1d: Tensor | None = None,
) -> Tensor:
    """Fit [M, K, b] centroids across M product subspaces with deterministic Lloyd updates."""
    m_sub, n_vecs, sub_dim = vecs_3d.shape
    k = min(num_centroids, n_vecs)
    if k < 2:
        raise ValueError("Each subspace requires at least 2 subvectors and 2 centroids")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if n_vecs > sample_cap:
        if weights_1d is not None:
            probs = (weights_1d / (weights_1d.sum() + 1e-12)).clamp_min(1e-12)
            fit_idx = torch.multinomial(
                probs.double(), sample_cap, replacement=False, generator=gen
            )
        else:
            fit_idx = torch.randperm(n_vecs, generator=gen)[:sample_cap]
        x_fit = vecs_3d[:, fit_idx, :].float().contiguous()
        w_fit = (
            weights_1d[fit_idx].float().contiguous() if weights_1d is not None else None
        )
    else:
        x_fit = vecs_3d.float().contiguous()
        w_fit = weights_1d.float().contiguous() if weights_1d is not None else None

    n_fit = x_fit.shape[1]
    centroids = torch.empty((m_sub, k, sub_dim), dtype=torch.float32)
    for m_idx in range(m_sub):
        perm = torch.randperm(n_fit, generator=gen)
        if k <= 64 or n_fit < 2 * k:
            centroids[m_idx] = x_fit[m_idx, perm[:k]]
        else:
            order = torch.argsort(x_fit[m_idx].norm(dim=-1))
            stride = max(1, n_fit // k)
            pick = order[torch.arange(0, k * stride, stride)[:k]]
            alt = torch.arange(k) % 3 == 0
            pick[alt] = perm[:k][alt]
            centroids[m_idx] = x_fit[m_idx, pick]

    x_norm2 = (x_fit * x_fit).sum(dim=-1, keepdim=True)
    ones_w = (
        torch.ones((m_sub, n_fit), dtype=torch.float32)
        if w_fit is None
        else w_fit.unsqueeze(0).expand(m_sub, n_fit)
    )
    weighted_x = x_fit if w_fit is None else (x_fit * w_fit[None, :, None])

    for _ in range(n_iters):
        c_norm2 = (centroids * centroids).sum(dim=-1).unsqueeze(1)
        dists = x_norm2 + c_norm2 - 2.0 * torch.bmm(x_fit, centroids.transpose(1, 2))
        labels = torch.argmin(dists, dim=-1)

        acc = torch.zeros_like(centroids)
        counts = torch.zeros((m_sub, k), dtype=torch.float32)
        acc.scatter_add_(
            1, labels.unsqueeze(-1).expand(m_sub, n_fit, sub_dim), weighted_x
        )
        counts.scatter_add_(1, labels, ones_w)

        non_empty = counts > 1e-9
        updated = acc / counts.clamp_min(1e-9).unsqueeze(-1)
        centroids = torch.where(non_empty.unsqueeze(-1), updated, centroids)

        if not bool(non_empty.all()):
            min_d = dists.gather(2, labels.unsqueeze(-1)).squeeze(-1)
            for m_idx in range(m_sub):
                if not bool(non_empty[m_idx].all()):
                    empty_ids = torch.nonzero(
                        ~non_empty[m_idx], as_tuple=False
                    ).squeeze(-1)
                    hard_idx = torch.topk(
                        min_d[m_idx], k=min(int(empty_ids.numel()), n_fit)
                    ).indices
                    for pos, cid in enumerate(empty_ids.tolist()):
                        centroids[m_idx, cid] = x_fit[
                            m_idx, hard_idx[pos % hard_idx.numel()]
                        ]

    return centroids.contiguous()


def _assign_nearest_centroids(vecs_3d: Tensor, centroids_f32: Tensor) -> Tensor:
    """Assign each vector in [M, N, b] to its nearest centroid in [M, K, b]."""
    m_sub, n_vecs, _ = vecs_3d.shape
    assign_all = torch.empty((m_sub, n_vecs), dtype=torch.long)
    c_t = centroids_f32.transpose(1, 2).contiguous()
    c_norm2 = (centroids_f32 * centroids_f32).sum(dim=-1).unsqueeze(1)
    batch = 32768
    for start in range(0, n_vecs, batch):
        end = min(start + batch, n_vecs)
        xb = vecs_3d[:, start:end, :].float()
        db = (xb * xb).sum(dim=-1, keepdim=True) + c_norm2 - 2.0 * torch.bmm(xb, c_t)
        assign_all[:, start:end] = torch.argmin(db, dim=-1)
    return assign_all


def encode_fisher_rvq_bitstream(
    mat: Tensor,
    name: str,
    *,
    subvec_dim: int = 4,
    num_centroids: int = 64,
    num_stages: int = 2,
    num_subspaces: int = 4,
    n_iters: int = 10,
    seed: int = 42,
    preserve_rope_pairs: bool = False,
    head_dim: int = 64,
    col_importance: Tensor | None = None,
    row_importance: Tensor | None = None,
    scale_num_centroids: int = 32,
    residual_damping: float = 1.0,
) -> tuple[bytes, VQMatrixReceipt]:
    """Encode a donor-derived 2D circuit matrix into a self-contained packed VQ byte payload.

    Accounts for multi-subspace centroid tables (num_stages * num_subspaces * K_eff),
    bit-packed integer assignment indices and optional quantized per-column Fisher scale
    metadata bytes.
    """
    if mat.ndim != 2 or min(mat.shape) < 2:
        raise ValueError("Expected a 2D matrix with rows >= 2 and cols >= 2")
    if not bool(torch.isfinite(mat).all()):
        raise ValueError("Matrix contains non-finite entries")
    if (
        subvec_dim < 2
        or num_centroids < 2
        or num_stages < 1
        or num_subspaces < 1
        or n_iters < 1
        or residual_damping <= 0.0
    ):
        raise ValueError("Invalid Fisher-RVQ encoding configuration")

    w = mat.detach().cpu().float().contiguous()
    r_dim, c_dim = w.shape
    frob_target = float(torch.linalg.norm(w.double()))

    flags = 0
    scale_section = b""
    k_scale_used = 0
    col_scale_vq: Tensor | None = None

    if col_importance is not None:
        if col_importance.shape != (c_dim,) or not bool(
            torch.isfinite(col_importance).all()
        ):
            raise ValueError(
                f"col_importance must be a finite 1D tensor of length {c_dim}"
            )
        ci = col_importance.detach().cpu().float().clamp_min(1e-4)
        ci = (ci / ci.mean()).pow(0.42).clamp(0.45, 2.60)
        k_scale_used = min(max(2, scale_num_centroids), c_dim)
        c_1d = _batched_lloyd_kmeans(
            ci.view(1, c_dim, 1),
            num_centroids=k_scale_used,
            n_iters=8,
            seed=seed + 3,
        )
        c_1d_fp16 = c_1d.clamp_min(0.2).to(torch.float16)
        c_1d_q = c_1d_fp16.float()
        idx_1d = _assign_nearest_centroids(ci.view(1, c_dim, 1), c_1d_q)[0]
        scale_bits = _bits_for_cardinality(k_scale_used)
        scale_section = c_1d_fp16.reshape(-1).numpy().tobytes() + _pack_uint_codes(
            idx_1d, scale_bits
        )
        col_scale_vq = c_1d_q[0, idx_1d, 0]
        flags |= _FLAG_HAS_COL_SCALES

    w_work = w if col_scale_vq is None else (w * col_scale_vq.unsqueeze(0))

    row_weights: Tensor | None = None
    if row_importance is not None:
        if row_importance.shape != (r_dim,) or not bool(
            torch.isfinite(row_importance).all()
        ):
            raise ValueError(
                f"row_importance must be a finite 1D tensor of length {r_dim}"
            )
        ri = row_importance.detach().cpu().float().clamp_min(1e-4)
        row_weights = (ri / ri.mean()).clamp(0.25, 6.0)

    if preserve_rope_pairs:
        if subvec_dim % 2 != 0:
            raise ValueError("preserve_rope_pairs requires an even subvec_dim")
        w_perm, _ = permute_half_split_rope_pairs(w_work, head_dim=head_dim)
        grid = w_perm.T.contiguous()
        vec_weights = col_scale_vq
        flags |= _FLAG_ROPE_TRANSPOSED
    else:
        grid = w_work
        vec_weights = row_weights

    g_rows, g_cols = grid.shape
    if g_cols % subvec_dim != 0:
        raise ValueError(
            f"Quantization grid width {g_cols} for {name} is not divisible by subvec_dim={subvec_dim}"
        )
    n_blocks_per_row = g_cols // subvec_dim

    m_sub = min(num_subspaces, n_blocks_per_row)
    while n_blocks_per_row % m_sub != 0 and m_sub > 1:
        m_sub -= 1
    blocks_per_sub = n_blocks_per_row // m_sub
    n_vecs_per_sub = g_rows * blocks_per_sub
    k_eff = min(num_centroids, n_vecs_per_sub)
    if k_eff < 2:
        raise ValueError("Insufficient subvectors per subspace for VQ quantization")

    blocks_m = (
        grid.view(g_rows, m_sub, blocks_per_sub, subvec_dim)
        .permute(1, 0, 2, 3)
        .reshape(m_sub, n_vecs_per_sub, subvec_dim)
        .contiguous()
    )
    sub_w = (
        vec_weights.unsqueeze(1).expand(g_rows, blocks_per_sub).reshape(-1)
        if vec_weights is not None
        else None
    )

    residual = blocks_m.clone()
    sub_recon = torch.zeros_like(blocks_m)
    stage_centroids_fp16: list[Tensor] = []
    stage_assigns: list[Tensor] = []

    for st in range(num_stages):
        damp = 1.0 if st == 0 else residual_damping
        target_stage = residual / damp
        c_raw = _batched_lloyd_kmeans(
            target_stage,
            num_centroids=k_eff,
            n_iters=n_iters,
            seed=seed + 1009 * st,
            weights_1d=sub_w,
        )
        c_fp16 = c_raw.to(torch.float16)
        c_q = c_fp16.float()
        assigns = _assign_nearest_centroids(target_stage, c_q)
        gathered = torch.gather(
            c_q,
            dim=1,
            index=assigns.unsqueeze(-1).expand(m_sub, n_vecs_per_sub, subvec_dim),
        )
        sub_recon = sub_recon + gathered * damp
        residual = blocks_m - sub_recon
        stage_centroids_fp16.append(c_fp16)
        stage_assigns.append(assigns)

    all_centroids_fp16 = torch.stack(stage_centroids_fp16, dim=0).contiguous()
    centroid_bytes = all_centroids_fp16.numpy().tobytes()

    all_assigns_flat = torch.stack(stage_assigns, dim=0).reshape(-1)
    idx_bits = _bits_for_cardinality(k_eff)
    packed_index_bytes = _pack_uint_codes(all_assigns_flat, idx_bits)

    header = struct.pack(
        _HEADER_FMT,
        _MAGIC,
        _FORMAT_VERSION,
        flags,
        k_scale_used,
        r_dim,
        c_dim,
        head_dim,
        subvec_dim,
        m_sub,
        num_stages,
        k_eff,
        float(residual_damping),
    )
    payload = header + scale_section + centroid_bytes + packed_index_bytes

    # Decode from the exact serialized byte payload to verify round-trip distortion.
    w_decoded = decode_fisher_rvq_bitstream(payload, dtype=torch.float32)
    err = float(torch.linalg.norm((w_decoded - w).double()))
    rel_dist = err / max(frob_target, 1e-12)
    total_entries = int(num_stages * m_sub * k_eff)
    total_bytes = len(payload)
    bpp = (float(total_bytes) * 8.0) / float(r_dim * c_dim)

    receipt = VQMatrixReceipt(
        name=name,
        shape=(r_dim, c_dim),
        subvec_dim=subvec_dim,
        num_subspaces=m_sub,
        centroids_per_subspace=k_eff,
        num_stages=num_stages,
        total_codebook_entries=total_entries,
        num_subvectors=g_rows * n_blocks_per_row,
        header_bytes=_HEADER_SIZE,
        index_bytes=len(packed_index_bytes),
        centroid_table_bytes=len(centroid_bytes),
        column_scale_bytes=len(scale_section),
        total_payload_bytes=total_bytes,
        packed_bits_per_param=round(bpp, 6),
        frob_norm_target=frob_target,
        frob_norm_error=err,
        relative_l2_distortion=rel_dist,
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return payload, receipt


def decode_fisher_rvq_bitstream(
    payload: bytes,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Reconstruct a 2D circuit matrix solely from its packed Fisher-RVQ byte payload."""
    if len(payload) < _HEADER_SIZE:
        raise ValueError("Truncated Fisher-RVQ bitstream header")
    (
        magic,
        version,
        flags,
        k_scale,
        r_dim,
        c_dim,
        head_dim,
        subvec_dim,
        m_sub,
        num_stages,
        k_eff,
        residual_damping,
    ) = struct.unpack(_HEADER_FMT, payload[:_HEADER_SIZE])
    if magic != _MAGIC or version != _FORMAT_VERSION:
        raise ValueError("Unsupported Fisher-RVQ bitstream magic or version")

    offset = _HEADER_SIZE
    col_scale_vq: Tensor | None = None
    if flags & _FLAG_HAS_COL_SCALES:
        if k_scale < 2:
            raise ValueError("Invalid column-scale codebook size in bitstream")
        scale_tbl_bytes = k_scale * 2
        scale_bits = _bits_for_cardinality(k_scale)
        scale_idx_bytes = (c_dim * scale_bits + 7) // 8
        if offset + scale_tbl_bytes + scale_idx_bytes > len(payload):
            raise ValueError("Truncated column-scale section in bitstream")
        c_1d_arr = np.frombuffer(
            payload[offset : offset + scale_tbl_bytes], dtype=np.float16
        ).copy()
        offset += scale_tbl_bytes
        idx_1d = _unpack_uint_codes(
            payload[offset : offset + scale_idx_bytes], c_dim, scale_bits
        )
        offset += scale_idx_bytes
        c_1d = torch.from_numpy(c_1d_arr).float()
        col_scale_vq = c_1d[idx_1d]

    rope_transposed = bool(flags & _FLAG_ROPE_TRANSPOSED)
    g_rows, g_cols = (c_dim, r_dim) if rope_transposed else (r_dim, c_dim)
    if g_cols % (subvec_dim * m_sub) != 0:
        raise ValueError("Corrupted grid/subspace dimensions in bitstream")
    blocks_per_sub = (g_cols // subvec_dim) // m_sub
    n_vecs_per_sub = g_rows * blocks_per_sub

    cb_count = num_stages * m_sub * k_eff * subvec_dim
    cb_bytes = cb_count * 2
    idx_bits = _bits_for_cardinality(k_eff)
    total_codes = num_stages * m_sub * n_vecs_per_sub
    idx_bytes = (total_codes * idx_bits + 7) // 8
    if offset + cb_bytes + idx_bytes != len(payload):
        raise ValueError("Bitstream payload length does not match header declaration")

    cb_arr = np.frombuffer(payload[offset : offset + cb_bytes], dtype=np.float16).copy()
    offset += cb_bytes
    centroids = (
        torch.from_numpy(cb_arr).float().reshape(num_stages, m_sub, k_eff, subvec_dim)
    )
    codes = _unpack_uint_codes(
        payload[offset : offset + idx_bytes], total_codes, idx_bits
    )
    assigns = codes.reshape(num_stages, m_sub, n_vecs_per_sub)

    sub_recon = torch.zeros((m_sub, n_vecs_per_sub, subvec_dim), dtype=torch.float32)
    for st in range(num_stages):
        damp = 1.0 if st == 0 else float(residual_damping)
        gathered = torch.gather(
            centroids[st],
            dim=1,
            index=assigns[st].unsqueeze(-1).expand(m_sub, n_vecs_per_sub, subvec_dim),
        )
        sub_recon = sub_recon + gathered * damp

    recon_grid = (
        sub_recon.view(m_sub, g_rows, blocks_per_sub, subvec_dim)
        .permute(1, 0, 2, 3)
        .contiguous()
        .reshape(g_rows, g_cols)
    )
    if rope_transposed:
        _, inv_perm = permute_half_split_rope_pairs(
            torch.empty((r_dim, 1), dtype=torch.float32), head_dim=head_dim
        )
        w_recon = invert_half_split_rope_pairs(recon_grid.T.contiguous(), inv_perm)
    else:
        w_recon = recon_grid

    if col_scale_vq is not None:
        w_recon = w_recon / col_scale_vq.unsqueeze(0)
    return w_recon.to(dtype)


def quantize_fisher_residual_pvq(
    mat: Tensor,
    name: str,
    *,
    subvec_dim: int = 4,
    num_centroids: int = 64,
    num_stages: int = 2,
    num_subspaces: int = 4,
    n_iters: int = 10,
    seed: int = 42,
    preserve_rope_pairs: bool = False,
    head_dim: int = 64,
    col_importance: Tensor | None = None,
    row_importance: Tensor | None = None,
    scale_num_centroids: int = 32,
    residual_damping: float = 1.0,
) -> tuple[Tensor, bytes, VQMatrixReceipt]:
    """Quantize a donor-derived 2D matrix via packed Fisher-RVQ encode -> decode round-trip."""
    payload, receipt = encode_fisher_rvq_bitstream(
        mat,
        name,
        subvec_dim=subvec_dim,
        num_centroids=num_centroids,
        num_stages=num_stages,
        num_subspaces=num_subspaces,
        n_iters=n_iters,
        seed=seed,
        preserve_rope_pairs=preserve_rope_pairs,
        head_dim=head_dim,
        col_importance=col_importance,
        row_importance=row_importance,
        scale_num_centroids=scale_num_centroids,
        residual_damping=residual_damping,
    )
    out_dtype = mat.dtype if mat.is_floating_point() else torch.float32
    decoded = decode_fisher_rvq_bitstream(payload, dtype=out_dtype).to(mat.device)
    return decoded, payload, receipt


def summarize_vq_receipts(receipts: Sequence[VQMatrixReceipt]) -> VQBitrateSummary:
    """Aggregate packed bitstream bytes, multi-subspace codebook entry counts and L2 distortion."""
    if not receipts:
        raise ValueError("Expected at least one VQMatrixReceipt")
    tot_params = 0
    tot_payload = 0
    tot_idx = 0
    tot_cb = 0
    tot_scale = 0
    tot_entries = 0
    sum_sq_tgt = 0.0
    sum_sq_err = 0.0

    for r in receipts:
        tot_params += r.shape[0] * r.shape[1]
        tot_payload += r.total_payload_bytes
        tot_idx += r.index_bytes
        tot_cb += r.centroid_table_bytes
        tot_scale += r.column_scale_bytes
        tot_entries += r.total_codebook_entries
        sum_sq_tgt += r.frob_norm_target * r.frob_norm_target
        sum_sq_err += r.frob_norm_error * r.frob_norm_error

    bpp = (float(tot_payload) * 8.0) / float(max(tot_params, 1))
    global_dist = math.sqrt(sum_sq_err / max(sum_sq_tgt, 1e-24))
    return VQBitrateSummary(
        total_2d_params=tot_params,
        total_payload_bytes=tot_payload,
        total_index_bytes=tot_idx,
        total_centroid_table_bytes=tot_cb,
        total_column_scale_bytes=tot_scale,
        packed_bits_per_param=round(bpp, 6),
        total_codebook_entries=tot_entries,
        global_relative_l2_distortion=global_dist,
    )


def pack_frvqp001_archive(
    state_dict: Mapping[str, Tensor],
    *,
    pre_encoded_2d: Mapping[str, tuple[bytes, VQMatrixReceipt]] | None = None,
    subvec_dim: int = 2,
    num_centroids: int = 64,
    num_stages: int = 2,
    num_subspaces: int = 16,
    n_iters: int = 12,
    base_seed: int = 3000,
    preserve_rope_pairs: bool = True,
    head_dim: int = 64,
    col_importances: Mapping[str, Tensor] | None = None,
    row_importances: Mapping[str, Tensor] | None = None,
    scale_num_centroids: int = 32,
    residual_damping: float = 0.62,
) -> tuple[bytes, FRVQP001ArchiveReceipt]:
    """Serialize a multi-tensor model state dict into a self-contained FRVQP001 binary archive.

    All 2D matrices are packed as discrete Fisher-RVQ bitstreams (either supplied in
    pre_encoded_2d or quantized deterministically in sorted key order), while 1D
    normalization/bias vectors are stored as IEEE-754 float16 vectors.
    """
    if not state_dict:
        raise ValueError("state_dict must be non-empty")

    keys_2d: list[str] = []
    keys_1d: list[str] = []
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Non-finite entries in tensor {name!r}")
        if tensor.ndim == 2:
            keys_2d.append(name)
        elif tensor.ndim == 1:
            keys_1d.append(name)
        else:
            raise ValueError(
                f"FRVQP001 supports 1D and 2D tensors only; {name!r} has ndim={tensor.ndim}"
            )
    if not keys_2d:
        raise ValueError("FRVQP001 archive requires at least one 2D matrix")

    chunks: list[bytes] = [
        struct.pack(_ARCHIVE_HEADER_FMT, _ARCHIVE_MAGIC, len(keys_2d), len(keys_1d))
    ]
    receipts_2d: list[VQMatrixReceipt] = []

    for idx_2d, name in enumerate(keys_2d):
        mat = state_dict[name]
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > 65535:
            raise ValueError(f"Tensor name too long for FRVQP001 header: {name!r}")
        if pre_encoded_2d is not None and name in pre_encoded_2d:
            payload, rec = pre_encoded_2d[name]
            if (
                rec.name != name
                or rec.shape != (int(mat.shape[0]), int(mat.shape[1]))
                or len(payload) != rec.total_payload_bytes
            ):
                raise ValueError(f"Pre-encoded VQ receipt mismatch for {name!r}")
        else:
            use_rope = (
                preserve_rope_pairs
                and (".q_proj." in name or ".k_proj." in name)
                and (int(mat.shape[0]) % head_dim == 0)
            )
            c_imp = col_importances.get(name) if col_importances is not None else None
            r_imp = row_importances.get(name) if row_importances is not None else None
            payload, rec = encode_fisher_rvq_bitstream(
                mat,
                name,
                subvec_dim=subvec_dim,
                num_centroids=num_centroids,
                num_stages=num_stages,
                num_subspaces=num_subspaces,
                n_iters=n_iters,
                seed=base_seed + 17 * idx_2d,
                preserve_rope_pairs=use_rope,
                head_dim=head_dim,
                col_importance=c_imp,
                row_importance=r_imp,
                scale_num_centroids=scale_num_centroids,
                residual_damping=residual_damping,
            )
        chunks.append(struct.pack(_ARCHIVE_2D_ENTRY_FMT, len(name_bytes), len(payload)))
        chunks.append(name_bytes)
        chunks.append(payload)
        receipts_2d.append(rec)

    tot_1d_params = 0
    for name in keys_1d:
        vec = state_dict[name].detach().cpu().to(torch.float16).contiguous()
        numel = int(vec.numel())
        tot_1d_params += numel
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > 65535:
            raise ValueError(f"Tensor name too long for FRVQP001 header: {name!r}")
        raw_fp16 = vec.numpy().tobytes()
        chunks.append(
            struct.pack(_ARCHIVE_1D_ENTRY_FMT, len(name_bytes), numel, len(raw_fp16))
        )
        chunks.append(name_bytes)
        chunks.append(raw_fp16)

    archive_bytes = b"".join(chunks)
    summary_2d = summarize_vq_receipts(receipts_2d)
    total_params = summary_2d.total_2d_params + tot_1d_params
    full_bpp = round((float(len(archive_bytes)) * 8.0) / float(max(total_params, 1)), 6)

    archive_receipt = FRVQP001ArchiveReceipt(
        archive_format=_ARCHIVE_MAGIC.decode("ascii"),
        archive_sha256=hashlib.sha256(archive_bytes).hexdigest(),
        archive_total_bytes=len(archive_bytes),
        num_2d_matrices=len(keys_2d),
        num_1d_tensors=len(keys_1d),
        total_model_parameters=total_params,
        total_2d_quantized_parameters=summary_2d.total_2d_params,
        total_1d_parameters=tot_1d_params,
        quantized_2d_payload_bytes=summary_2d.total_payload_bytes,
        quantized_2d_index_bytes=summary_2d.total_index_bytes,
        quantized_2d_centroid_table_bytes=summary_2d.total_centroid_table_bytes,
        quantized_2d_column_scale_bytes=summary_2d.total_column_scale_bytes,
        full_archive_bits_per_parameter=full_bpp,
        quantized_2d_bits_per_parameter=summary_2d.packed_bits_per_param,
        total_codebook_entries=summary_2d.total_codebook_entries,
        fp32_stream_global_relative_l2_distortion=round(
            summary_2d.global_relative_l2_distortion, 6
        ),
        matrix_receipts=tuple(receipts_2d),
    )
    return archive_bytes, archive_receipt


def unpack_frvqp001_archive(
    archive_bytes: bytes,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Tensor]:
    """Deserialize an FRVQP001 binary archive back into a complete model state dict."""
    if len(archive_bytes) < _ARCHIVE_HEADER_SIZE:
        raise ValueError("Truncated FRVQP001 archive header")
    magic, num_2d, num_1d = struct.unpack(
        _ARCHIVE_HEADER_FMT, archive_bytes[:_ARCHIVE_HEADER_SIZE]
    )
    if magic != _ARCHIVE_MAGIC:
        raise ValueError(f"Unsupported archive magic: {magic!r}")
    if num_2d < 1:
        raise ValueError("FRVQP001 archive must contain at least one 2D matrix")

    offset = _ARCHIVE_HEADER_SIZE
    total_len = len(archive_bytes)
    out: dict[str, Tensor] = {}

    for _ in range(num_2d):
        if offset + _ARCHIVE_2D_ENTRY_SIZE > total_len:
            raise ValueError("Truncated FRVQP001 2D matrix directory entry")
        name_len, payload_len = struct.unpack(
            _ARCHIVE_2D_ENTRY_FMT,
            archive_bytes[offset : offset + _ARCHIVE_2D_ENTRY_SIZE],
        )
        offset += _ARCHIVE_2D_ENTRY_SIZE
        if offset + name_len + payload_len > total_len:
            raise ValueError("Truncated FRVQP001 2D matrix payload")
        name = archive_bytes[offset : offset + name_len].decode("utf-8")
        offset += name_len
        if name in out:
            raise ValueError(f"Duplicate tensor name in FRVQP001 archive: {name!r}")
        payload = archive_bytes[offset : offset + payload_len]
        offset += payload_len
        out[name] = decode_fisher_rvq_bitstream(payload, dtype=dtype)

    for _ in range(num_1d):
        if offset + _ARCHIVE_1D_ENTRY_SIZE > total_len:
            raise ValueError("Truncated FRVQP001 1D tensor directory entry")
        name_len, numel, raw_len = struct.unpack(
            _ARCHIVE_1D_ENTRY_FMT,
            archive_bytes[offset : offset + _ARCHIVE_1D_ENTRY_SIZE],
        )
        offset += _ARCHIVE_1D_ENTRY_SIZE
        if raw_len != numel * 2:
            raise ValueError(
                f"Corrupted FRVQP001 1D float16 byte length: {raw_len} vs {numel * 2}"
            )
        if offset + name_len + raw_len > total_len:
            raise ValueError("Truncated FRVQP001 1D tensor payload")
        name = archive_bytes[offset : offset + name_len].decode("utf-8")
        offset += name_len
        if name in out:
            raise ValueError(f"Duplicate tensor name in FRVQP001 archive: {name!r}")
        arr = np.frombuffer(
            archive_bytes[offset : offset + raw_len], dtype=np.float16
        ).copy()
        offset += raw_len
        out[name] = torch.from_numpy(arr).to(dtype)

    if offset != total_len:
        raise ValueError(
            f"Trailing unparsed bytes in FRVQP001 archive: {total_len - offset}"
        )
    return out
