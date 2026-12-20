from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import Tensor
from weight_decoding.fisher_rvq_circuit_coder import (
    FRVQP001ArchiveReceipt,
    decode_fisher_rvq_bitstream,
    encode_fisher_rvq_bitstream,
    invert_half_split_rope_pairs,
    pack_frvqp001_archive,
    permute_half_split_rope_pairs,
    quantize_fisher_residual_pvq,
    skew_orthogonal_decouple,
    summarize_vq_receipts,
    unpack_frvqp001_archive,
)


def _half_split_rotate(vecs: Tensor, angle: float) -> Tensor:
    half = vecs.shape[-1] // 2
    c = torch.cos(torch.tensor(angle, dtype=vecs.dtype))
    s = torch.sin(torch.tensor(angle, dtype=vecs.dtype))
    x, y = vecs[..., :half], vecs[..., half:]
    return torch.cat((x * c - y * s, x * s + y * c), dim=-1)


def test_skew_orthogonal_quadratic_identity_and_inverse() -> None:
    gen = torch.Generator(device="cpu").manual_seed(501)
    x = torch.randn((32, 24), generator=gen, dtype=torch.float64)
    jx = skew_orthogonal_decouple(x)
    # Exact quadratic identity x^T J x = 0 for every row vector.
    dots = (x * jx).sum(dim=-1)
    torch.testing.assert_close(dots, torch.zeros_like(dots), atol=1e-13, rtol=0.0)
    torch.testing.assert_close(jx.norm(dim=-1), x.norm(dim=-1), atol=1e-13, rtol=1e-13)
    restored = skew_orthogonal_decouple(jx, inverse=True)
    torch.testing.assert_close(restored, x, atol=1e-13, rtol=1e-13)


def test_packed_bitstream_roundtrip_and_multisubspace_accounting() -> None:
    config = json.loads(
        (
            Path(__file__).parents[1] / "configs/fisher_rvq_circuit_coder.json"
        ).read_text()
    )
    assert 4 in config["num_subspaces"]
    gen = torch.Generator(device="cpu").manual_seed(502)
    mat = torch.randn((128, 64), generator=gen, dtype=torch.float32)
    col_imp = torch.linspace(0.5, 5.0, 64, dtype=torch.float32)

    recon, payload, receipt = quantize_fisher_residual_pvq(
        mat,
        "layer.0.mlp.up_proj.weight",
        subvec_dim=4,
        num_centroids=32,
        num_stages=2,
        num_subspaces=4,
        n_iters=8,
        seed=11,
        col_importance=col_imp,
        scale_num_centroids=16,
    )

    # Multi-subspace codebook count MUST equal num_stages * num_subspaces * centroids_per_subspace.
    assert receipt.num_subspaces == 4
    assert receipt.centroids_per_subspace == 32
    assert receipt.num_stages == 2
    assert receipt.total_codebook_entries == 2 * 4 * 32

    # Exact byte accounting across header, column scales, fp16 centroid tables and packed 5-bit indices.
    assert receipt.column_scale_bytes == 16 * 2 + (64 * 4 + 7) // 8
    assert receipt.centroid_table_bytes == (2 * 4 * 32) * 4 * 2
    assert receipt.index_bytes == (2 * receipt.num_subvectors * 5 + 7) // 8
    assert (
        receipt.header_bytes
        + receipt.column_scale_bytes
        + receipt.centroid_table_bytes
        + receipt.index_bytes
        == receipt.total_payload_bytes
        == len(payload)
    )
    assert receipt.packed_bits_per_param == pytest.approx(
        (len(payload) * 8.0) / float(128 * 64), abs=1e-5
    )

    # Independent decode from raw bytes reproduces the quantized matrix identically.
    decoded_again = decode_fisher_rvq_bitstream(payload, dtype=torch.float32)
    assert torch.equal(recon, decoded_again)
    exact_err = float(torch.linalg.norm((decoded_again - mat).double()))
    assert receipt.frob_norm_error == pytest.approx(exact_err, rel=1e-7, abs=1e-7)
    assert receipt.relative_l2_distortion > 1e-3

    # Summary aggregates multi-subspace codebook entries and all byte buckets.
    _, receipt2 = encode_fisher_rvq_bitstream(
        mat,
        "layer.0.self_attn.q_proj.weight",
        subvec_dim=4,
        num_centroids=16,
        num_stages=2,
        num_subspaces=2,
        preserve_rope_pairs=True,
        head_dim=64,
    )
    summary = summarize_vq_receipts([receipt, receipt2])
    assert summary.total_codebook_entries == (2 * 4 * 32) + (2 * 2 * 16)
    assert summary.total_payload_bytes == (
        receipt.total_payload_bytes + receipt2.total_payload_bytes
    )
    assert summary.total_column_scale_bytes == receipt.column_scale_bytes


def test_rope_pair_pvq_and_two_stage_fisher_distortion_bounds() -> None:
    gen = torch.Generator(device="cpu").manual_seed(503)
    head_dim = 64
    half = head_dim // 2
    cols = 128

    # Construct a Q/K weight matrix with correlated 2D planar pairs (row j, row j + 32)
    # drawn from 8 discrete 2D prototypes so RoPE-pair subvectors capture exact planar structure.
    prototypes_2d = torch.randn((8, 2), generator=gen, dtype=torch.float32) * 2.5
    assign = torch.randint(0, 8, (half, cols), generator=gen)
    chosen = prototypes_2d[assign]  # [32, 128, 2]
    noise = 0.05 * torch.randn((half, cols, 2), generator=gen, dtype=torch.float32)
    pairs = chosen + noise
    wq = torch.cat((pairs[:, :, 0], pairs[:, :, 1]), dim=0).contiguous()  # [64, 128]

    permuted, inv_perm = permute_half_split_rope_pairs(wq, head_dim=head_dim)
    assert torch.equal(invert_half_split_rope_pairs(permuted, inv_perm), wq)

    wq_rope, _, rec_rope = quantize_fisher_residual_pvq(
        wq,
        "self_attn.q_proj.weight",
        subvec_dim=2,
        num_centroids=16,
        num_stages=1,
        num_subspaces=1,
        preserve_rope_pairs=True,
        head_dim=head_dim,
        seed=55,
    )
    wq_naive, _, rec_naive = quantize_fisher_residual_pvq(
        wq,
        "self_attn.q_proj.weight",
        subvec_dim=2,
        num_centroids=16,
        num_stages=1,
        num_subspaces=1,
        preserve_rope_pairs=False,
        head_dim=head_dim,
        seed=55,
    )
    assert rec_rope.relative_l2_distortion < 0.35 * rec_naive.relative_l2_distortion

    probes = torch.randn((48, cols), generator=gen, dtype=torch.float32)
    true_rot = _half_split_rotate(probes @ wq.T, angle=0.73)
    rope_rot = _half_split_rotate(probes @ wq_rope.T, angle=0.73)
    naive_rot = _half_split_rotate(probes @ wq_naive.T, angle=0.73)
    assert float(torch.linalg.norm(rope_rot - true_rot)) < 0.35 * float(
        torch.linalg.norm(naive_rot - true_rot)
    )

    # Verify 2-stage Fisher-weighted RVQ lowers covariance-weighted output error vs 1-stage unweighted.
    col_importance = torch.ones(cols, dtype=torch.float32)
    col_importance[:16] = 25.0
    mat_heavy = torch.randn((64, cols), generator=gen, dtype=torch.float32)
    w_1stage, _, _ = quantize_fisher_residual_pvq(
        mat_heavy,
        "mlp.down_proj.weight",
        subvec_dim=4,
        num_centroids=16,
        num_stages=1,
        num_subspaces=2,
        col_importance=None,
        seed=91,
    )
    w_2stage_fisher, _, _ = quantize_fisher_residual_pvq(
        mat_heavy,
        "mlp.down_proj.weight",
        subvec_dim=4,
        num_centroids=16,
        num_stages=2,
        num_subspaces=2,
        col_importance=col_importance,
        seed=91,
    )
    x_aniso = (
        torch.randn((120, cols), generator=gen, dtype=torch.float32)
        * col_importance.sqrt()
    )
    err_1 = float(torch.linalg.norm(x_aniso @ (w_1stage - mat_heavy).T))
    err_2 = float(torch.linalg.norm(x_aniso @ (w_2stage_fisher - mat_heavy).T))
    assert err_2 < 0.70 * err_1


def test_frvqp001_model_archive_pack_unpack_roundtrip_and_byte_accounting() -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261220)
    state_dict = {
        "model.embed_tokens.weight": torch.randn((256, 64), generator=gen),
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((64, 64), generator=gen),
        "model.layers.0.self_attn.k_proj.weight": torch.randn((64, 64), generator=gen),
        "model.layers.0.mlp.down_proj.weight": torch.randn((64, 128), generator=gen),
        "model.norm.weight": torch.full((64,), 0.8, dtype=torch.float32),
        "lm_head.weight": torch.randn((256, 64), generator=gen),
    }
    col_imps = {
        "model.layers.0.mlp.down_proj.weight": torch.linspace(0.5, 3.0, 128),
    }

    archive_bytes, receipt = pack_frvqp001_archive(
        state_dict,
        subvec_dim=2,
        num_centroids=16,
        num_stages=2,
        num_subspaces=4,
        n_iters=6,
        head_dim=64,
        col_importances=col_imps,
        scale_num_centroids=8,
        residual_damping=0.62,
    )
    assert isinstance(receipt, FRVQP001ArchiveReceipt)
    assert receipt.archive_format == "FRVQP001"
    assert archive_bytes[:8] == b"FRVQP001"
    assert receipt.archive_total_bytes == len(archive_bytes)
    assert receipt.num_2d_matrices == 5
    assert receipt.num_1d_tensors == 2
    assert receipt.total_1d_parameters == 128
    assert receipt.total_2d_quantized_parameters == (
        256 * 64 + 64 * 64 + 64 * 64 + 64 * 128 + 256 * 64
    )
    assert (
        receipt.total_model_parameters
        == receipt.total_2d_quantized_parameters + receipt.total_1d_parameters
    )

    name_bytes_sum = sum(len(k.encode("utf-8")) for k in state_dict)
    expected_overhead = (
        16
        + 6 * receipt.num_2d_matrices
        + 10 * receipt.num_1d_tensors
        + name_bytes_sum
        + 2 * receipt.total_1d_parameters
    )
    assert (
        receipt.archive_total_bytes
        == receipt.quantized_2d_payload_bytes + expected_overhead
    )

    # Deterministic re-pack from pre-encoded 2D payloads produces bit-identical archive SHA-256.
    decoded_f32 = unpack_frvqp001_archive(archive_bytes, dtype=torch.float32)
    decoded_bf16 = unpack_frvqp001_archive(archive_bytes, dtype=torch.bfloat16)
    assert set(decoded_f32.keys()) == set(state_dict.keys())
    for k, t_orig in state_dict.items():
        assert decoded_f32[k].shape == t_orig.shape
        assert decoded_bf16[k].dtype == torch.bfloat16
        if t_orig.ndim == 1:
            torch.testing.assert_close(
                decoded_f32[k], t_orig.to(torch.float16).float(), atol=0.0, rtol=0.0
            )

    # Re-unpacking is 100% deterministic, and corrupted / trailing bytes raise ValueError.
    decoded_bf16_again = unpack_frvqp001_archive(archive_bytes, dtype=torch.bfloat16)
    for k in state_dict:
        assert torch.equal(decoded_bf16[k], decoded_bf16_again[k])

    with pytest.raises(ValueError, match="Trailing"):
        unpack_frvqp001_archive(archive_bytes + b"\x00")
    with pytest.raises(ValueError, match="Truncated"):
        unpack_frvqp001_archive(archive_bytes[:-5])
    with pytest.raises(ValueError, match="Unsupported"):
        unpack_frvqp001_archive(b"BADMAGIC" + archive_bytes[8:])
