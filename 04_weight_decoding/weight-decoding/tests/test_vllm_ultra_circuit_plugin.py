import json
import sys
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from weight_decoding import vllm_ultra_circuit_plugin as plugin
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.omnimodal_hypernetwork import AtomBank, AtomProvenance


def test_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    (entry,) = entry_points(
        group="vllm.general_plugins", name="weight_decoding_ultra_circuit"
    )
    assert entry.load() is plugin.register
    monkeypatch.setattr(plugin, "_registry", None)
    monkeypatch.setitem(sys.modules, "vllm", None)
    assert not plugin.register()
    registry = Mock()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(ModelRegistry=registry))
    assert plugin.register() and plugin.register()
    arch, status = plugin.registration_status()
    assert status and getattr(plugin, arch) is plugin.UltraCircuitForCausalLM
    registry.register_model.assert_called_once_with(arch, plugin.__name__ + ":" + arch)


def test_layout_and_trunk() -> None:
    data = json.loads(
        (
            Path(__file__).parents[1] / "configs/vllm_ultra_circuit_plugin.json"
        ).read_text()
    )
    data["mlp_only_layers"] = tuple(data["mlp_only_layers"])
    spec = plugin.UltraCircuitArchitectureSpec(**data)
    assert spec.total_experts == 163840 and spec.expert_parameters == 56371445760
    assert (
        plugin.UltraCircuitArchitectureSpec(
            96, 3584, 80, 64, 8, 0.5, tuple(range(0, 96, 2))
        ).total_experts
        == 307200
    )
    spec = plugin.UltraCircuitArchitectureSpec(2, 8, 2, 4, 2, 0.0, (0,))
    x = torch.ones(5, 8)
    trunk = SwiGLU(torch.randn(9, 8), torch.randn(9, 8), torch.randn(8, 9))
    bank = AtomBank(
        torch.ones(4, 4, 8),
        torch.ones(4, 4, 8),
        torch.ones(4, 8, 4),
        torch.zeros(2, 8),
        torch.zeros(2, 8),
    )
    proof = AtomProvenance(0, 4, ("0f" * 32,), ("text",), ("text-source",))
    dense = plugin.UltraCircuitLayer(spec, 0, trunk)
    sparse = plugin.UltraCircuitLayer(spec, 1, trunk, bank, torch.ones(2, 8), [proof])
    for result in (dense(x)[0], sparse(x, suite="text")[0]):
        assert torch.equal(result, trunk(x))
    sparse.sinks.neg_()
    assert torch.equal(sparse(x, suite="audio")[0], trunk(x))
    assert not torch.equal(sparse(x, suite="text")[0], trunk(x))
    assert AtomProvenance.deserialize(sparse.provenance_manifest()[0]) == proof


@pytest.mark.parametrize("cap", [5, 6])
@pytest.mark.parametrize("last", [0, 9, 10])
@pytest.mark.parametrize("reason", ["length", "stop", "error"])
@pytest.mark.parametrize("stopped", [False, True])
def test_boundary(cap: int, last: int, reason: str, stopped: bool) -> None:
    w = dict(token_ids=[1, 2, 3, 4, last], finish_reason=reason, stopped_on_eos=stopped)
    valid = (stopped and last in (9, 10) and reason == "stop") or (
        not stopped and cap == 5 and reason == "length"
    )
    if valid:
        assert plugin.validate_vllm_retention_witness(
            w, max_tokens=cap, eos_token_ids=[9, 10]
        ) == ((1, 1) if last else (2, 2))
    else:
        with pytest.raises(ValueError):
            plugin.validate_vllm_retention_witness(
                w, max_tokens=cap, eos_token_ids=[9, 10]
            )


@pytest.mark.parametrize("ids", [[], [True], [7, 1], [5, 9, 3], [1, 2, 3, 4, 5, 6]])
def test_malformed(ids: list[int]) -> None:
    with pytest.raises(ValueError):
        plugin.validate_vllm_retention_witness(
            dict(token_ids=ids, finish_reason="length", stopped_on_eos=False),
            max_tokens=5,
            eos_token_ids=[9],
            vocab_size=6,
        )


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
@torch.no_grad()
def test_suite_checkpoint_inference(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    from dataclasses import replace

    from weight_decoding import (
        ClosedLoopFromScratchModelPrinter,
        compacted_ultra_circuit_swiglu,
    )

    torch.manual_seed(17)
    proof = (
        AtomProvenance(0, 1, ("ab" * 32,), ("other",), ("excluded",)),
        AtomProvenance(1, 4, ("cd" * 32,), ("restricted_suite",), ("included",)),
    )
    spec = plugin.UltraCircuitArchitectureSpec(1, 8, 2, 3, 2, 0.0, (), (proof,))
    net = ClosedLoopFromScratchModelPrinter(spec, 16, 2, 1, 10).to(device)
    model = net.forward(torch.randn(128, device=device))
    ids = torch.arange(5, device=device)
    block = model.blocks[0]
    bank = block.atoms
    assert bank is not None and block.sinks is not None
    # Stable ties select exactly one excluded and one included expert.
    bank.left.zero_()
    bank.right.zero_()
    block.sinks.zero_()
    bank.gate[0].fill_(1)
    bank.up[0].fill_(1)
    bank.down[0].fill_(1)
    layer = plugin.UltraCircuitLayer(spec, 0, block.shared, bank, block.sinks)
    original = compacted_ultra_circuit_swiglu
    observed: list[torch.Tensor] = []

    def record(
        x: torch.Tensor, idx: torch.Tensor, p: torch.Tensor, *weights: torch.Tensor
    ) -> torch.Tensor:
        assert (idx[:, 0] == 0).all() and (idx[:, 1] == 1).all()
        assert (p[:, 1] > 0).all()
        observed.append(p[:, 0].sum())
        return original(x, idx, p, *weights)

    monkeypatch.setattr(plugin, "compacted_ultra_circuit_swiglu", record)
    suite = "restricted_suite"
    x = torch.ones(5, 8, device=device)
    unrestricted = model(ids)
    assert observed.pop() > 0
    expected = model.forward(ids, suite=suite)
    assert not torch.equal(expected, unrestricted)
    delta = layer.forward(x, suite=suite)[0]
    assert not torch.equal(delta, layer.shared_expert(x))

    class Attention(torch.nn.Module):
        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            out = torch.nn.functional.scaled_dot_product_attention(
                q.reshape(-1, 2, 4).transpose(0, 1),
                k.unsqueeze(0).expand(2, -1, -1),
                v.unsqueeze(0).expand(2, -1, -1),
                is_causal=True,
            )
            return out.transpose(0, 1).flatten(1)

    monkeypatch.setattr(
        plugin,
        "import_module",
        lambda _: SimpleNamespace(Attention=Mock(return_value=Attention())),
    )
    config = json.loads(json.dumps(model.checkpoint_config()))
    assert plugin.UltraCircuitArchitectureSpec.from_config(config) == spec
    config["active_suite"] = suite
    adapter = plugin.UltraCircuitForCausalLM(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(**config)),
            cache_config=None,
        )
    ).to(device)
    adapter.load_weights(model.tensors().items())
    logits = adapter.compute_logits(adapter.forward(ids, ids))
    torch.testing.assert_close(logits, expected)
    with pytest.raises(ValueError, match="override"):
        adapter.forward(ids, ids, suite="other")
    for value in bank[:3]:
        value[0].normal_(0, 100)
    assert torch.equal(model(ids, suite=suite), expected)
    assert torch.equal(layer.forward(x, suite=suite)[0], delta)
    assert torch.equal(adapter.compute_logits(adapter.forward(ids, ids)), logits)
    assert len(observed) == 6 and all(mass.item() == 0.0 for mass in observed)
    assert not torch.equal(model(ids), unrestricted)
    missing = replace(spec, provenance=())
    with pytest.raises(ValueError, match="provenance"):
        replace(model, spec=missing).forward(ids, suite=suite)
    with pytest.raises(ValueError, match="provenance"):
        plugin.UltraCircuitLayer(missing, 0, block.shared, bank, block.sinks)(
            x, suite=suite
        )
    config["provenance"][0][0]["block"]["eligible_suites"] = [suite]
    with pytest.raises(ValueError, match="digest"):
        plugin.UltraCircuitArchitectureSpec.from_config(config)
