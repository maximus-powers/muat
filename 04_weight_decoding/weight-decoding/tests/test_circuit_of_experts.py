from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.circuit_of_experts import (
    CircuitLayer,
    LiveRoutedCircuitCompiler,
    NullSinkDynamicKCalibrator,
    PersistentCircuitMomentumBus,
    SuperpositionMoEDepthAllocator,
    export_qwen2_moe_circuit_checkpoint,
    mutual_information,
    switch_churn,
)


def constant_atom(width: int) -> SwiGLU:
    return SwiGLU(
        torch.ones(128, width), torch.ones(128, width), torch.ones(width, 128) / 128
    )


@pytest.mark.parametrize("sinks_only", [False, True])
@torch.no_grad()
def test_native_checkpoint(tmp_path: Path, sinks_only: bool) -> None:
    transformers = pytest.importorskip("transformers", minversion="4.57.6")
    config = transformers.Qwen2Config(
        vocab_size=43,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=sinks_only,
    )
    source = transformers.Qwen2ForCausalLM(config).float().eval()
    ids = torch.tensor([[2, 3, 5, 7], [9, 11, 13, 17]])
    seen: list[Tensor] = []

    def capture(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        seen.append(args[0].flatten(0, 1))

    trunk = source.model.layers[1].mlp
    hook = trunk.register_forward_pre_hook(capture)
    reference = source(ids).logits
    hook.remove()
    real = torch.zeros(2, 16)
    atom = constant_atom(16)
    if sinks_only:
        real[:, 0] = torch.tensor([2.0, -2.0])
        gate = NullSinkDynamicKCalibrator(2).fit(real, seen[0])
    else:
        atom = atom._replace(down=torch.zeros_like(atom.down))
        gate = torch.cat((real, -torch.ones_like(real)))
    export_qwen2_moe_circuit_checkpoint(
        source, {1: CircuitLayer((atom, atom), gate)}, tmp_path
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=False
    ).eval()
    assert isinstance(model, transformers.Qwen2MoeForCausalLM)
    assert (
        model.config.mlp_only_layers,
        model.config.num_experts,
        model.config.num_experts_per_tok,
    ) == ([0, 2], 4, 2)
    assert model.config.moe_intermediate_size == 128
    assert model.config.shared_expert_intermediate_size == 32
    assert model.config.norm_topk_prob is False
    assert [type(layer.mlp).__name__ for layer in model.model.layers] == [
        "Qwen2MoeMLP",
        "Qwen2MoeSparseMoeBlock",
        "Qwen2MoeMLP",
    ]
    sparse = model.model.layers[1].mlp
    assert torch.equal(
        sparse.shared_expert.down_proj.weight, 2 * trunk.down_proj.weight
    )
    assert not sparse.shared_expert_gate.weight.count_nonzero()
    if sinks_only:
        assert ((seen[0] @ sparse.gate.weight.T).topk(2).indices >= 2).all()
    if isinstance(sparse.experts, nn.ModuleList):
        for sink in sparse.experts[2:]:
            assert not sink.get_parameter("down_proj.weight").count_nonzero()
    else:
        assert not sparse.experts.down_proj[2:].count_nonzero()
    error = (model(ids).logits - reference).abs().max().item()
    assert error < 1e-6
    assert error == 0.0
    if sinks_only:
        # A held-aside direction orthogonal to the saved sink row admits one atom.
        sink_row = sparse.gate.weight[-1]
        direction = torch.eye(16)[0] - sink_row[0] * sink_row / sink_row.square().sum()
        token = (direction / direction[0]).reshape(1, 1, 16)
        p = (token @ sparse.gate.weight.T).softmax(-1)
        winners = p.topk(2).indices.flatten()
        assert winners[0] == 0 and winners[1] >= 2
        output = sparse(token)
        correction = (output[0] if isinstance(output, tuple) else output) - trunk(token)
        exact = p[..., 0:1] * atom(token)
        torch.testing.assert_close(correction, exact, atol=1e-6, rtol=0)
        assert not torch.allclose(
            correction, exact / p.topk(2).values.sum(-1, keepdim=True)
        )


def test_live_stream_and_momentum() -> None:
    x = torch.eye(2)
    atom = constant_atom(2)
    gate = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    observed: list[Tensor] = []

    def fit(index: int, h: Tensor) -> CircuitLayer:
        observed.append(h)
        return CircuitLayer((atom,), gate)

    trace = LiveRoutedCircuitCompiler().compile(
        x, 2, dense_step=lambda i, h: (h, h), fit_layer=fit
    )
    expected = x + atom(x) * torch.sigmoid(torch.tensor(1.0))
    torch.testing.assert_close(observed[1], expected)
    assert (trace.hidden > expected).all()
    assert len(trace.routes) == 2
    bus = PersistentCircuitMomentumBus(0.5)
    torch.testing.assert_close(bus.update(x), 0.5 * x)
    torch.testing.assert_close(bus.update(2 * x), 1.25 * x)
    choices = torch.tensor([0, 1, 0, 1])
    assert mutual_information(choices, choices) == pytest.approx(0.69314718)
    assert mutual_information(choices, torch.tensor([0, 0, 1, 1])) == pytest.approx(0.0)
    assert switch_churn(choices.reshape(2, 2)) == 1.0


def test_matched_depth_and_impossible_anchors() -> None:
    load = torch.arange(6)
    leverage = torch.tensor([1, 1, 1, 4, 1, 1])
    allocator = SuperpositionMoEDepthAllocator(2)
    assert allocator.select(load, leverage).sparse_layers == (3, 5)
    assert allocator.select(
        load, leverage, mode="inverse_lowest_load"
    ).sparse_layers == (0, 1)
    assert allocator.select(load, leverage, mode="uniform").sparse_layers == (1, 4)
    plan = allocator.select(load, leverage, mode="random_mask", seed=41)
    assert plan == allocator.select(load, leverage, mode="random_mask", seed=41)
    assert len(plan.sparse_layers) == 2 and sorted(
        plan.sparse_layers + plan.mlp_only_layers
    ) == list(range(6))
    with pytest.raises(ValueError):
        NullSinkDynamicKCalibrator(2).fit(torch.eye(2), torch.zeros(2, 2))
