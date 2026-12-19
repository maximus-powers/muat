from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.disjoint_circuit_council import (
    DisjointCouncilSpec,
    calibrate_dagger_linear_readout,
    extract_orthogonal_innovation_bases,
    pack_disjoint_gqa_and_swiglu_slots,
)


def _rms_norm_exact(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True))


def _causal_gqa(
    normed: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    head_dim: int,
) -> Tensor:
    seq_len = normed.shape[0]
    n_q = wq.shape[0] // head_dim
    n_kv = wk.shape[0] // head_dim
    rep = n_q // n_kv
    q = (normed @ wq.T).view(seq_len, n_q, head_dim).transpose(0, 1)
    k = (
        (normed @ wk.T)
        .view(seq_len, n_kv, head_dim)
        .transpose(0, 1)
        .repeat_interleave(rep, 0)
    )
    v = (
        (normed @ wv.T)
        .view(seq_len, n_kv, head_dim)
        .transpose(0, 1)
        .repeat_interleave(rep, 0)
    )
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    flat = attn.transpose(0, 1).reshape(seq_len, n_q * head_dim)
    return flat @ wo.T


def test_zero_cross_term_disjoint_slot_invariance() -> None:
    config = json.loads(
        (
            Path(__file__).parents[1] / "configs/disjoint_circuit_council.json"
        ).read_text()
    )
    assert config["num_donors"] == 3
    gen = torch.Generator(device="cpu").manual_seed(123)
    d_donor = 16
    spec = DisjointCouncilSpec(
        d_donor=d_donor, num_donors=3, innovation_rank=4, carrier_channels=2
    )
    assert spec.d_target == 30

    head_dim = 4
    n_q_each, n_kv_each, inter_each = 4, 2, 10
    weights = (0.4, 0.35, 0.25)

    donor_qkv = []
    donor_o = []
    donor_mlp = []
    for _ in range(3):
        wq = torch.randn(
            (n_q_each * head_dim, d_donor), generator=gen, dtype=torch.float64
        )
        wk = torch.randn(
            (n_kv_each * head_dim, d_donor), generator=gen, dtype=torch.float64
        )
        wv = torch.randn(
            (n_kv_each * head_dim, d_donor), generator=gen, dtype=torch.float64
        )
        wo = torch.randn(
            (d_donor, n_q_each * head_dim), generator=gen, dtype=torch.float64
        )
        wg = torch.randn((inter_each, d_donor), generator=gen, dtype=torch.float64)
        wu = torch.randn((inter_each, d_donor), generator=gen, dtype=torch.float64)
        wd = torch.randn((d_donor, inter_each), generator=gen, dtype=torch.float64)
        donor_qkv.append((wq, wk, wv))
        donor_o.append(wo)
        donor_mlp.append((wg, wu, wd))

    packed = pack_disjoint_gqa_and_swiglu_slots(
        spec,
        donor_qkv,
        donor_o,
        donor_mlp,
        output_weights=weights,
        compensate_rmsnorm_width=True,
    )

    seq_len = 12
    x_consensus = torch.randn((seq_len, d_donor), generator=gen, dtype=torch.float64)
    x_padded = torch.zeros((seq_len, spec.d_target), dtype=torch.float64)
    x_padded[:, :d_donor] = x_consensus

    norm_don = _rms_norm_exact(x_consensus)
    norm_tgt = _rms_norm_exact(x_padded)

    # Packed causal Softmax attention and SwiGLU must equal exact weighted sum of
    # individual donor outputs with ZERO cross-donor interference and ZERO carrier writes.
    expected_attn = torch.zeros_like(x_consensus)
    expected_mlp = torch.zeros_like(x_consensus)
    for idx, w_share in enumerate(weights):
        wq, wk, wv = donor_qkv[idx]
        wo = donor_o[idx]
        wg, wu, wd = donor_mlp[idx]
        expected_attn = expected_attn + w_share * _causal_gqa(
            norm_don, wq, wk, wv, wo, head_dim
        )
        expected_mlp = expected_mlp + w_share * (
            (F.silu(norm_don @ wg.T) * (norm_don @ wu.T)) @ wd.T
        )

    packed_attn = _causal_gqa(
        norm_tgt,
        packed.q_weight,
        packed.k_weight,
        packed.v_weight,
        packed.o_weight,
        head_dim,
    )
    packed_mlp = (
        F.silu(norm_tgt @ packed.gate_weight.T) * (norm_tgt @ packed.up_weight.T)
    ) @ packed.down_weight.T

    torch.testing.assert_close(
        packed_attn[:, :d_donor], expected_attn, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        packed_mlp[:, :d_donor], expected_mlp, atol=1e-12, rtol=1e-12
    )
    assert float(packed_attn[:, d_donor:].abs().max()) == 0.0
    assert float(packed_mlp[:, d_donor:].abs().max()) == 0.0


def test_innovation_bases_and_dagger_linear_readout_isolation() -> None:
    gen = torch.Generator(device="cpu").manual_seed(124)
    embs = [torch.randn((40, 12), generator=gen, dtype=torch.float64) for _ in range(3)]
    bases, projs = extract_orthogonal_innovation_bases(embs, rank=4)
    assert bases.shape == (3, 12, 4)
    assert projs.shape == (3, 40, 4)
    eye = torch.eye(4, dtype=torch.float64)
    for k_idx in range(3):
        torch.testing.assert_close(
            bases[k_idx].T @ bases[k_idx], eye, atol=1e-12, rtol=1e-12
        )

    spec = DisjointCouncilSpec(
        d_donor=12, num_donors=3, innovation_rank=4, carrier_channels=2
    )
    slot_feats = torch.randn((64, 30), generator=gen, dtype=torch.float64)
    true_map = torch.randn((12, 30), generator=gen, dtype=torch.float64)
    target_delta = slot_feats @ true_map.T

    prior = torch.zeros((spec.d_target, 30), dtype=torch.float64)
    readout = calibrate_dagger_linear_readout(
        spec, slot_feats, target_delta, ridge=1e-4, prior_readout=prior
    )
    assert readout.shape == (spec.d_target, 30)
    assert float(readout[spec.d_donor :].abs().max()) == 0.0
    fit_err = float(
        torch.linalg.norm(slot_feats @ readout[:12].T - target_delta)
    ) / float(torch.linalg.norm(target_delta))
    assert fit_err < 1e-3
