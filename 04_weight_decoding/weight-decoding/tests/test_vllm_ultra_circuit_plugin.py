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
    proof = AtomProvenance(0, 4, ("0f" * 32,), ("text",))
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
