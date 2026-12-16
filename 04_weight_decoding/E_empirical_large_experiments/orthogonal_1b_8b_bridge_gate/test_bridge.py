"""Small causal and statistical contracts for the open implementation."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from . import content as c
from . import decisions as d


def test_no_endpoint_fetch() -> None:
    with patch.object(c, "snapshot_download") as download:
        with pytest.raises(KeyError):
            c.source(c.BASE)
        download.assert_not_called()
    assert len(c.WORDS) == len(set(c.WORDS)) == 4096
    assert d.RECEIVER in d.SMALL and len(d.SMALL) == 6


@torch.no_grad()
def test_tree_serial_equivalence() -> None:
    torch.manual_seed(8)
    config = LlamaConfig(  # type: ignore[no-untyped-call]
        vocab_size=40,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model: Any = LlamaForCausalLM(config)  # type: ignore[no-untyped-call]
    model.eval()
    batch = [
        c.Tree([1, 2, 3], [[4], [5, 6], [7, 8, 9], [10]], [1, 2, 3, 1]),
        c.Tree([2, 5], [[11], [12], [13], [14]], [1] * 4),
    ]
    states, nodes = c.contexts(model, batch)
    serial = []
    for i, b in enumerate(batch):
        for j, p in enumerate(b.paths):
            h = model.base_model(
                input_ids=torch.tensor([b.root + p]), use_cache=False
            ).last_hidden_state[0]
            serial.append(h[len(b.root) - 1 : -1])
            torch.testing.assert_close(h[-1], nodes[i, j + 1])
            torch.testing.assert_close(h[len(b.root) - 1], nodes[i, 0])
    torch.testing.assert_close(states, torch.cat(serial))


def test_prior_never_uses_val() -> None:
    data = {"conditional": torch.ones(1125, 4), "prior": torch.zeros(1125, 4)}
    data["prior"][:, 1] = -2
    y = torch.ones(450, dtype=torch.long)
    assert d.choose_prior(data, y) == 0.5
    data["conditional"][450:, 3] = 30
    assert d.choose_prior(data, y) == 0.5


def test_lcb_and_gate() -> None:
    hits = torch.tensor([[1.0, 0.0]] * 10 + [[0.0, 1.0]] * 8)
    w = d.lcb(hits, torch.arange(18) // 10, 2, 1.0, True)
    torch.testing.assert_close(w, torch.eye(2, dtype=torch.float64))
    cal = torch.randn(4, 3, 4)
    assert torch.equal(
        d.forecast(cal, torch.zeros(4, dtype=torch.bool), 0.5, 0.25), cal[:, 2]
    )
    assert torch.equal(
        d.forecast(cal, torch.ones(4, dtype=torch.bool), 0.0, 0.25), cal[:, 2]
    )
