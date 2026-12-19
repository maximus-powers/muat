"""Deterministic unit tests for Track 6 Factorized BasisBank Autoregressive Hypernetwork."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import LlamaForCausalLM

TRACK_DIR = Path(__file__).resolve().parent.parent
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from basisbank.disjoint_data import (
    build_p_cond_panel,
    extract_8grams,
    is_clean_and_disjoint,
)
from basisbank.model import BasisBankConfig, BasisBankHypernetwork
from basisbank.optim import build_basisbank_optimizer, zeropower_via_newtonschulz5_fp16


class _DummyWordTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((abs(hash(tok)) % 500) + 3) for tok in text.split()]


def test_hypernet_forward_matches_exported_llama_exactly() -> None:
    cfg = BasisBankConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        lexical_rank=32,
        num_templates=4,
        template_subrank=16,
        coord_dim=8,
        controller_dim=64,
        checkpoint_segment_size=2,
        init_seed=12345,
    )
    hyper = BasisBankHypernetwork(cfg)
    hyper.eval()

    z = torch.linspace(-0.5, 0.5, steps=cfg.coord_dim, dtype=torch.float32)
    # Perturb z-gates slightly so coordinate conditioning path is actively exercised
    with torch.no_grad():
        hyper.lexical_bank.z_gate_in.weight.normal_(0.0, 0.05)
        hyper.lexical_bank.z_gate_out.weight.normal_(0.0, 0.05)
        for rname in hyper.ROLE_NAMES:
            hyper.alpha_z_proj[rname].weight.normal_(0.0, 0.05)

    sd_fp32 = hyper.emit_llama_state_dict(z, dtype=torch.float32)
    llama = LlamaForCausalLM(cfg.to_llama_config())
    missing, unexpected = llama.load_state_dict(sd_fp32, strict=True)
    assert not missing and not unexpected
    llama.eval()

    ids = torch.tensor([[4, 19, 88, 211, 7, 305, 42, 99]], dtype=torch.long)
    with torch.no_grad():
        logits_hyper = hyper.forward_logits(ids, z, use_checkpoint=False)
        logits_llama = llama(input_ids=ids).logits
    max_diff = float((logits_hyper - logits_llama).abs().max().item())
    assert max_diff < 1e-4, f"Expected < 1e-4 FP32 parity, got {max_diff}"


def test_end_to_end_checkpointed_gradient_flow_and_muon_fp16() -> None:
    cfg = BasisBankConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        lexical_rank=16,
        num_templates=4,
        template_subrank=8,
        coord_dim=8,
        controller_dim=32,
        checkpoint_segment_size=2,
        init_seed=777,
    )
    hyper = BasisBankHypernetwork(cfg)
    hyper.train()
    opt = build_basisbank_optimizer(hyper, use_muon=True)

    z = torch.ones(cfg.coord_dim, dtype=torch.float32) * 0.25
    ids = torch.randint(3, cfg.vocab_size, (2, 16), dtype=torch.long)
    logits = hyper.forward_logits(ids, z, use_checkpoint=True)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, cfg.vocab_size),
        ids[:, 1:].reshape(-1),
    )
    loss.backward()

    assert hyper.lexical_bank.u_vocab.grad is not None
    assert float(hyper.lexical_bank.u_vocab.grad.abs().max().item()) > 0.0
    assert hyper.role_banks["q_proj"].u_bank.grad is not None
    assert float(hyper.role_banks["q_proj"].u_bank.grad.abs().max().item()) > 0.0
    assert hyper.rnn_cell.weight_hh.grad is not None

    sha_before = hyper.hypernet_sha256()
    opt.step()
    sha_after = hyper.hypernet_sha256()
    assert sha_before != sha_after

    ortho = zeropower_via_newtonschulz5_fp16(torch.randn(32, 16))
    assert ortho.dtype == torch.float32
    assert torch.isfinite(ortho).all()


def test_disjointness_filter_blocks_p_cond_and_forbidden_topics() -> None:
    tok = _DummyWordTokenizer()
    panel = build_p_cond_panel()
    assert len(panel) == 48
    p_hashes = set()
    p_8grams: set[tuple[int, ...]] = set()
    for p in panel:
        p_8grams.update(extract_8grams(tok.encode(p)))

    # Exact probe copy must be rejected
    ok_copy, _ = is_clean_and_disjoint(panel[0] + " extra words at the tail", tok, p_8grams, p_hashes)
    assert not ok_copy

    # Forbidden benchmark topic must be rejected
    ok_forbid, _ = is_clean_and_disjoint(
        "Explain why the Moon causes two high tides on Earth every day in detail now please",
        tok,
        p_8grams,
        p_hashes,
    )
    assert not ok_forbid

    # Fresh clean educational passage must pass
    clean = (
        " Granite plutons cool slowly beneath continental crust allowing quartz feldspar and mica "
        "crystals to grow to visible millimeter scale over hundreds of thousands of years"
    )
    ok_clean, ids = is_clean_and_disjoint(clean, tok, p_8grams, p_hashes)
    assert ok_clean and len(ids) >= 16
