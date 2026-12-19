"""A frozen visual path and a real language MLP hook."""

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from weight_decoding import (
    AtomProvenance,
    MultimodalCircuitCompileConfig,
    MultimodalUltraCircuitAdapter,
    NativeCircuitGlassBoxMIBAdapter,
    OmniModalUniversalHypernetwork,
    compile_multimodal_ultra_circuit,
)
from weight_decoding.multimodal_ultra_circuit import DonorAtoms
from weight_decoding.omnimodal_hypernetwork import AtomBank, STRATA

A, B = "a" * 64, "b" * 64
CLEAN = {A: {"paired": True}, B: {"other": True, "paired": False}}


class TinyVL(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.visual = nn.Identity()
        self.projector = nn.Identity()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList(nn.Module() for _ in range(4))
        for layer in self.language_model.layers:
            layer.mlp = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = torch.cat((self.projector(self.visual(x[:1])), x[1:]))
        for layer in self.get_submodule("language_model.layers").children():
            x = layer.get_submodule("mlp")(x)
        return x


def banks(device: str = "cpu", width: int = 4) -> dict[int, list[DonorAtoms]]:
    keys = torch.eye(width, device=device)
    blocks = []
    for start, donor, suite in ((0, A, "paired"), (2, B, "other")):
        rows = keys[start : start + 2, None, :]
        bank = AtomBank(
            rows,
            rows,
            rows.transpose(1, 2),
            keys[[0, 2]] + keys[[1, 3]],
            keys[:2] + keys[2:4],
        )
        blocks.append(
            DonorAtoms(
                bank, AtomProvenance(start, start + 2, (donor,), (suite,), ("family",))
            )
        )
    return {1: blocks, 3: blocks}


def attach(
    model: nn.Module, device: str, k: int, sink: bool = False
) -> MultimodalUltraCircuitAdapter:
    config = MultimodalCircuitCompileConfig("paired", 2, 1, k, 0.25)
    sinks = {i: torch.full((k, 4), 8.0 if sink else 0.0, device=device) for i in (1, 3)}
    return compile_multimodal_ultra_circuit(
        model, config, banks(device), CLEAN, sinks=sinks
    )


def exercise(device: str) -> None:
    model = TinyVL().to(device)
    x = torch.eye(4, device=device)
    visual, projector = model.visual, model.projector
    for k, sink in [(0, False), (1, True), (1, False)]:
        adapter = attach(model, device, k, sink)
        assert model.visual is visual and model.projector is projector
        assert adapter.spec.mlp_only_layers == (0, 2)
        read = NativeCircuitGlassBoxMIBAdapter(adapter)
        with torch.no_grad():
            result = model(x)
            observed = read.readout({1: x, 3: x}, [0] if sink or k == 0 else [1, 2, 4])
            assert observed.excluded_mass == 0.0
            assert torch.equal(model(x.flip(0)).flip(0), result)
            if k == 0 or sink:
                assert torch.equal(result, x)
                if sink:
                    assert observed.sink_mass == pytest.approx(1.0)
            else:
                assert (
                    result[0, 0] > 1
                    and result[1, 1] > 1
                    and torch.equal(result[2:], x[2:])
                )
                assert all(atom.source_donors == (A,) for atom in observed.atoms)
                with read.knockout_atoms(observed, donor=A):
                    assert torch.equal(model(x), x)
        adapter.remove()
        assert torch.equal(model(x), x)


def test_language_only() -> None:
    exercise("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_multimodal() -> None:
    exercise("cuda")


def test_reload(tmp_path: Path) -> None:
    model = TinyVL()
    adapter = attach(model, "cpu", 1)
    x = torch.eye(4)
    expected = model(x)
    adapter.save(tmp_path / "adapter.pt")
    adapter.remove()
    loaded = MultimodalUltraCircuitAdapter.load(model, tmp_path / "adapter.pt")
    assert loaded.spec == adapter.spec
    assert torch.equal(model(x), expected)
    with pytest.raises(ValueError):
        loaded.attach(model)
    loaded.remove()
    with pytest.raises(ValueError, match="excluded donor"):
        compile_multimodal_ultra_circuit(
            model, MultimodalCircuitCompileConfig("paired", 2, 1, 1), banks(), {}
        )
    assert torch.equal(model(x), x)


def test_streamed_conditioning() -> None:
    item = banks()[1][0]
    x = torch.eye(4)
    y = x[:, :2, None]
    batches = [("visual" if i == 0 else "text", s, x, y) for i, s in enumerate(STRATA)]
    analytical = DonorAtoms.from_probes(
        item.provenance, iter(batches), split="train", prior=item.bank
    )
    torch.testing.assert_close(analytical.bank.up, item.bank.up * (3 / 3.001))
    net = OmniModalUniversalHypernetwork(4, 1, 2)
    learned = DonorAtoms.from_probes(
        item.provenance,
        iter(batches),
        split="train",
        hypernetwork=net,
        operators=torch.eye(4)[None],
        tags=torch.tensor([4]),
        sketches=torch.ones(1, 128),
    )
    assert learned.bank.up.shape == analytical.bank.up.shape
    assert torch.isfinite(learned.bank.up).all()
    for split, rows in (("test", batches), ("train", batches[:1])):
        with pytest.raises(ValueError):
            DonorAtoms.from_probes(item.provenance, rows, split=split, prior=item.bank)


def test_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from importlib.metadata import entry_points
    from types import SimpleNamespace
    from unittest.mock import Mock

    from weight_decoding import multimodal_ultra_circuit as plugin

    (entry,) = entry_points(
        group="vllm.general_plugins", name="weight_decoding_multimodal"
    )
    assert entry.load() is plugin.register
    monkeypatch.setitem(sys.modules, "vllm", None)
    assert not plugin.register()
    registry = Mock()
    registry.get_supported_archs.return_value = []
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(ModelRegistry=registry))
    assert plugin.register()
    name = "MultimodalUltraCircuitForConditionalGeneration"
    registry.register_model.assert_called_once_with(name, plugin.__name__ + ":" + name)
    registry.get_supported_archs.return_value = [name]
    assert plugin.register()
    registry.register_model.assert_called_once()
