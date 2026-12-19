"""Two orthogonal behaviors with two equal-size atoms each."""

import pytest
import torch

from weight_decoding import (
    AtomProvenance,
    NativeCircuitGlassBoxMIBAdapter,
    UltraCircuitArchitectureSpec,
    UltraCircuitLayer,
)
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.omnimodal_hypernetwork import AtomBank


def exercise(device: str) -> None:
    x = torch.eye(4, device=device)
    rows = x[:, None, :]
    bank = AtomBank(
        rows,
        rows,
        rows.transpose(1, 2).clone().contiguous(),
        x[[0, 2]] + x[[1, 3]],
        x[:2] + x[2:],
    )
    blocks = tuple(
        AtomProvenance(i, i + 2, (name * 64,), ("both",), (domain,))
        for i, name, domain in [(0, "a", "spatial"), (2, "b", "lexical")]
    )
    spec = UltraCircuitArchitectureSpec(1, 4, 2, 1, 1, 0.0, (), (blocks,), "both")
    z = torch.zeros_like(x)
    layer = UltraCircuitLayer(spec, 0, SwiGLU(z, z, z), bank, x.new_zeros(1, 4))
    glass = NativeCircuitGlassBoxMIBAdapter(layer)
    with torch.no_grad():
        ref = layer(x)[0]
        read = glass.readout(x, [0, 1, 2, 4])
        assert read.steps == 0 and read.sink_mass == 0
        assert set(read.circuits[1]) < set(read.circuits[2]) < set(read.circuits[4])
        assert all(atom.allowed_suites == ("both",) for atom in read.atoms)
        assert glass.select(read, top_k=1) == read.atoms[:1]
        assert (ref.diagonal() > 0).all()
        selected_effect = glass.causal_variable(
            0, x, glass.select(read, domain="spatial")
        )
        torch.testing.assert_close(glass.causal_variable(0, x, read.atoms), ref)
        with glass.knockout_atoms(read, domain="spatial") as selected:
            changed = layer(x)[0]
            torch.testing.assert_close(ref - changed, selected_effect)
            assert changed[:2].count_nonzero() == 0
            assert torch.equal(changed[2:], ref[2:])
        assert torch.equal(layer(x)[0], ref)
        with glass.knockout_atoms(read, donor="a" * 64, random_seed=0) as control:
            assert len(control) == len(selected) == 2
            random_output = layer(x)[0]
            for group in (slice(0, 2), slice(2, 4)):
                assert random_output[group].sum() < ref[group].sum()
        with pytest.raises(RuntimeError):
            with glass.knockout_atoms(read, top_k=1):
                raise RuntimeError("Interrupted evaluation")
        assert torch.equal(layer(x)[0], ref)
        with pytest.raises(ValueError):
            glass.readout(x, [2, 1])
        with pytest.raises(ValueError):
            glass.readout(x, [1], suite="other")


def test_native_nesting_and_knockout() -> None:
    exercise("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_glass_box() -> None:
    exercise("cuda")


def test_mib_area_and_retention() -> None:
    fractions = torch.tensor([0.0, 0.5, 1.0])
    on = torch.tensor([2.0, 4.0])
    off = torch.zeros_like(on)
    scores = torch.stack((off, on * 1.5, on))
    measure = NativeCircuitGlassBoxMIBAdapter.faithfulness
    metrics = measure(fractions, on, off, scores, on, on)
    assert metrics.recovery == (0.0, 1.5, 1.0)
    assert metrics.cpr == 1.0 and metrics.cmd == 0.5
    assert metrics.off_target_retention == 1.0
    assert measure(fractions, on, off, scores, on, on / 2).off_target_retention == 0.5
    with pytest.raises(ValueError):
        measure(fractions, on, on, scores, on, on)
