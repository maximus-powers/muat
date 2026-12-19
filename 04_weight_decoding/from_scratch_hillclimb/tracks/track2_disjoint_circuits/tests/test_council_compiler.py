"""Unit tests for Track 2 Disjoint-Slot Council-of-Circuits compiler and receipts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

TRACK_DIR = Path(__file__).resolve().parent.parent
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from compiler.council import (
    CARRIER_OFFSET,
    HEAD_DIM,
    HIDDEN_SIZE,
    INNOV_DIM,
    INTERMEDIATE_SIZE,
    NUM_HEADS,
    NUM_KV_HEADS,
    SHARED_DIM,
    build_council_config,
    map_donor_input_to_864,
    map_donor_output_to_864,
)
from compiler.gauge import (
    cholesky_solve_ridge,
    gesvd_svd,
    partial_isometry_procrustes,
    polar_gesvd,
)

EXPECTED_VERIFIER_SHA = "1963f7d40d97d5852c11047585c171320f5507ac1d64ca649fa577dfa41716da"


def test_polar_gesvd_and_cholesky_ridge_precision() -> None:
    gen = torch.Generator().manual_seed(42)
    mat = torch.randn(64, 64, dtype=torch.float64, generator=gen)
    orth = polar_gesvd(mat)
    eye = torch.eye(64, dtype=torch.float64)
    assert torch.linalg.norm(orth.T @ orth - eye).item() < 1e-11

    x = torch.randn(96, 48, dtype=torch.float64, generator=gen)
    y = torch.randn(96, 16, dtype=torch.float64, generator=gen)
    gram = x.T @ x
    rhs = x.T @ y
    sol = cholesky_solve_ridge(gram, rhs, ridge=1.5)
    lhs = (gram + 1.5 * torch.eye(48, dtype=torch.float64)) @ sol
    assert torch.linalg.norm(lhs - rhs).item() < 1e-10


def test_partial_isometry_procrustes_exact_rank_k() -> None:
    gen = torch.Generator().manual_seed(99)
    p_scr = torch.randn(40, 64, dtype=torch.float64, generator=gen)
    tgt = torch.randn(40, 64, dtype=torch.float64, generator=gen)
    iso = partial_isometry_procrustes(p_scr, tgt, rank_k=16)
    _, sv, _ = gesvd_svd(iso)
    assert torch.allclose(sv[:16], torch.ones(16, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(sv[16:], torch.zeros(48, dtype=torch.float64), atol=1e-10)


def test_disjoint_slot_shapes_and_carrier_isolation() -> None:
    cfg = build_council_config()
    assert cfg.hidden_size == HIDDEN_SIZE == 864
    assert cfg.num_attention_heads == NUM_HEADS == 27
    assert cfg.num_key_value_heads == NUM_KV_HEADS == 9
    assert cfg.head_dim == HEAD_DIM == 64
    assert cfg.intermediate_size == INTERMEDIATE_SIZE == 4608

    gen = torch.Generator().manual_seed(7)
    w_in = torch.randn(192, SHARED_DIM, dtype=torch.float64, generator=gen)
    u_ml = polar_gesvd(torch.randn(SHARED_DIM, SHARED_DIM, dtype=torch.float64, generator=gen))
    v_inn = polar_gesvd(torch.randn(SHARED_DIM, SHARED_DIM, dtype=torch.float64, generator=gen))[:, :INNOV_DIM]

    mapped_in = map_donor_input_to_864(
        w_scr=w_in,
        u_ml=u_ml,
        v_innov=v_inn,
        donor_idx=1,
        donor_weight=0.33,
        innov_scale=1.35,
        rms_dim_factor=0.95,
    )
    assert mapped_in.shape == (192, HIDDEN_SIZE)
    # Donor 1 must only read shared [0:576] and its own innovation block [576+95 : 576+190];
    # sibling innovation blocks and carrier channels [861:864] must be identically zero.
    assert torch.count_nonzero(mapped_in[:, 576 : 576 + 95]).item() == 0
    assert torch.count_nonzero(mapped_in[:, 576 + 190 : CARRIER_OFFSET]).item() == 0
    assert torch.count_nonzero(mapped_in[:, CARRIER_OFFSET:]).item() == 0

    w_out = torch.randn(SHARED_DIM, 1536, dtype=torch.float64, generator=gen)
    mapped_out = map_donor_output_to_864(
        w_scr=w_out,
        u_next=u_ml,
        v_innov=v_inn,
        donor_idx=2,
        donor_weight=0.33,
        out_scale=1.0,
        innov_write_scale=0.2,
    )
    assert mapped_out.shape == (HIDDEN_SIZE, 1536)
    assert torch.count_nonzero(mapped_out[576 : 576 + 190, :]).item() == 0
    assert torch.count_nonzero(mapped_out[CARRIER_OFFSET:, :]).item() == 0


def test_verified_receipts_integrity_and_no_weight_binaries() -> None:
    for ext in ("*.safetensors", "*.pt", "*.pth", "*.bin"):
        assert list(TRACK_DIR.rglob(ext)) == []

    receipts_dir = TRACK_DIR / "receipts"
    round_receipts = sorted(receipts_dir.glob("round_*.json"))
    assert len(round_receipts) >= 4

    final_receipt = json.loads((receipts_dir / "round_007_final_lodo_verified_council.json").read_text())
    assert final_receipt["status"] == "VERIFIED"
    assert final_receipt["verifier_sha256"] == EXPECTED_VERIFIER_SHA
    assert final_receipt["anticheat"]["anti_cheat_passed"] is True
    assert final_receipt["lodo_degradation_verified"] is True
    assert final_receipt["rung2"]["category_b_promotion_eligible"] is True
    assert final_receipt["rung1"]["wikitext2"]["token_ppl"] < 6000.0
    assert final_receipt["rung1"]["c4"]["token_ppl"] < 5500.0
