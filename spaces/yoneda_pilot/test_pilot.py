import pytest
import torch
from transformers import (
    OlmoeConfig,
    OlmoeForCausalLM,
    Qwen2MoeConfig,
    Qwen2MoeForCausalLM,
)

from adapters import project
from bridges import map_weights
from freeze import splits
from routed import aligned_merge, record, solve


def test_support_design():
    anchors = [{"class": i % 100} for i in range(128)]
    panel = splits(anchors, "class")
    assert len(set(panel["support"] + panel["query"] + panel["protection"])) == 96


def test_equivariant_rectangular():
    x = torch.randn(32, 9, dtype=torch.double)
    y = torch.randn(32, 14, dtype=torch.double)
    a = torch.linalg.qr(torch.randn(9, 9, dtype=torch.double)).Q
    b = torch.linalg.qr(torch.randn(14, 14, dtype=torch.double)).Q
    torch.testing.assert_close(
        map_weights(x @ a.T, y @ b.T), b @ map_weights(x, y) @ a.T
    )


def test_protected():
    keys = torch.randn(48, 3 * 64)
    z, left = solve(keys, torch.randn(8, 10), 3)
    assert (keys[16:] @ z.T @ left).abs().max() < 1e-4
    assert (project(keys[:8], keys[16:]) @ keys[16:].T).abs().max() < 1e-4


@pytest.mark.parametrize(
    "cfg,cls", [(OlmoeConfig, OlmoeForCausalLM), (Qwen2MoeConfig, Qwen2MoeForCausalLM)]
)
@torch.no_grad()
def test_reconstruction(cfg, cls):
    torch.manual_seed(13)
    config = cfg(
        vocab_size=128,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=24,
        num_hidden_layers=1,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=20,
        shared_expert_intermediate_size=24,
        norm_topk_prob=False,
    )
    model = cls(config).eval()
    layer = model.model.layers[-1].mlp
    x = torch.randn(128, 32)
    _, trace = record(layer, x)
    torch.testing.assert_close(trace["output"], layer(x[None])[0][0])
    metrics = aligned_merge(layer, x, trace, 42)
    assert (
        metrics["matched"] == 4
        and metrics["aligned"] < 0.01
        and metrics["naive"] > 0.01
    )
