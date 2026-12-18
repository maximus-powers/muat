import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from weight_decoding.atomic_micro_expert_factorizer import (
    AtomicMicroExpertFactorizer,
    LayerInputs,
    SpecialistDelta,
    SwiGLU,
    SwiGLUDelta,
)


def make_layer() -> LayerInputs:
    def ffn(scale: float) -> SwiGLU:
        return SwiGLU(
            torch.randn(4096, 4) * scale,
            torch.randn(4096, 4) * scale,
            torch.randn(4, 4096) * scale,
        )

    base = ffn(0.15)
    anchor = torch.eye(4)
    donors = (
        SpecialistDelta(ffn(0.02), anchor, "wild", True),
        SpecialistDelta(ffn(0.01), anchor, "frontier", True, True),
    )
    return LayerInputs(base, anchor, donors, torch.randn(24, 4))


def test_full_width_atoms_recover_donor_responses_and_gauge() -> None:
    layer = make_layer()
    base, anchor, donors, x = layer
    factor = AtomicMicroExpertFactorizer(damping=1e-7)
    bank = next(factor.stream([layer]))
    assert bank.shared_expert is base
    assert len(bank.atoms) == 64
    assert all(
        a.gate.shape == (128, 4) and (a.down != 0).any(0).all() for a in bank.atoms
    )
    outputs = torch.stack([atom(x) for atom in bank.atoms])
    estimated = torch.einsum("de,ent->dnt", bank.coefficients.float(), outputs)
    for donor, approx in zip(donors, estimated, strict=True):
        assert donor.delta is not None
        full = SwiGLU(*(a + b for a, b in zip(base, donor.delta, strict=True)))
        torch.testing.assert_close(approx, full(x) - base(x), atol=3e-5, rtol=2e-4)
    assert donors[0].delta is not None and donors[1].delta is not None
    rotation = anchor.roll(1, 0)
    rotated = replace(
        donors[0], delta=donors[0].delta.rotate(rotation), anchor=rotation.T
    )
    equivalent = layer._replace(donors=(rotated, donors[1]))
    transported = factor.factorize(equivalent)
    torch.testing.assert_close(transported.coefficients, bank.coefficients)
    for a, b in zip(bank.atoms, transported.atoms, strict=True):
        torch.testing.assert_close(a.down, b.down)
    raw = replace(factor, skip_iwasawa_alignment=True)
    assert raw.mode == "unaligned_raw_svd"
    assert not torch.allclose(raw.factorize(equivalent).coefficients, bank.coefficients)
    static = replace(factor, static_merged_sum=True)
    assert static.mode == "static_merged_sum"
    merged = static.factorize(layer)
    assert not merged.atoms
    for i, projection in enumerate(merged.shared_expert):
        torch.testing.assert_close(
            projection, base[i] + donors[0].delta[i] + donors[1].delta[i]
        )
    for original, aligned in zip(
        merged.shared_expert, static.factorize(equivalent).shared_expert, strict=True
    ):
        torch.testing.assert_close(original, aligned)


def test_rejects_contamination_singular_frames_and_redundancy() -> None:
    layer = make_layer()
    first, second = layer.donors
    factor = AtomicMicroExpertFactorizer()
    assert first.anchor is not None
    for donor in [
        replace(first, mink_clean=False),
        replace(second, cone_projected=False),
        replace(first, anchor=torch.zeros_like(first.anchor)),
    ]:
        with pytest.raises(ValueError):
            factor.factorize(layer._replace(donors=(donor, second)))
    with pytest.raises(ValueError, match="independent"):
        factor.factorize(layer._replace(donors=(first, first)))
    with pytest.raises(ValueError):
        AtomicMicroExpertFactorizer(r_atom=32)


@pytest.mark.parametrize(("count", "width"), [(256, 256), (1024, 512)])
def test_large_dictionaries_without_gpu(count: int, width: int) -> None:
    n = count * width
    base = SwiGLU(
        torch.linspace(0.2, 2.0, n)[:, None], torch.ones(n, 1), torch.ones(1, n)
    )
    donor = SpecialistDelta(base, torch.eye(1), "wild", True)
    inputs = LayerInputs(base, torch.eye(1), (donor,), torch.ones(1, 1))
    bank = AtomicMicroExpertFactorizer(num_experts=count, r_atom=width).factorize(
        inputs
    )
    assert len(bank.atoms) == count
    assert all(
        atom.down.shape == (1, width) and atom.down.device.type == "cpu"
        for atom in bank.atoms
    )


def test_padded_tail_and_mixed_functional_donors() -> None:
    rng = torch.Generator().manual_seed(31)
    width = 8
    shape = (768, width)
    base = SwiGLU(
        torch.randn(shape, generator=rng) / 3,
        torch.randn(shape, generator=rng) / 3,
        torch.randn(width, 768, generator=rng) / 32,
    )
    x = torch.randn(40, width, generator=rng)
    anchor = torch.randn(width, width, generator=rng)
    # The weight edit has support only in the final 256 wires.
    change = torch.zeros_like(base.down)
    change[:, 512:] = torch.randn(width, 256, generator=rng) / 16
    delta = SwiGLUDelta(torch.zeros_like(base.gate), torch.zeros_like(base.up), change)
    residuals = torch.randn(31, len(x), width, generator=rng)
    donors = (
        SpecialistDelta(delta, anchor, "wild", True),
        *(
            SpecialistDelta(
                source="frontier",
                mink_clean=True,
                cone_projected=True,
                response_delta=y,
            )
            for y in residuals
        ),
    )
    layer = LayerInputs(base, anchor, donors, x)
    bank = AtomicMicroExpertFactorizer(r_atom=512, damping=1e-7).factorize(layer)
    assert len(bank.atoms) == 64
    starts = set()
    for atom in bank.atoms:
        assert atom.gate.shape == atom.up.shape == atom.down.T.shape == (512, width)
        start = 0 if torch.equal(atom.gate[0], base.gate[0]) else 512
        starts.add(start)
        active = min(512, 768 - start)
        for actual, original in [(atom.gate, base.gate), (atom.up, base.up)]:
            assert torch.equal(actual[:active], original[start : start + active])
            assert not actual[active:].count_nonzero()
        assert not atom.down[:, active:].count_nonzero()
    assert starts == {0, 512}
    outputs = torch.stack([atom(x) for atom in bank.atoms])
    recovered = torch.einsum("de,ent->dnt", bank.coefficients.float(), outputs)
    targets = torch.cat(((base.features(x) @ change.T)[None], residuals))
    torch.testing.assert_close(recovered, targets, atol=3e-5, rtol=2e-4)


def test_functional_donor_contract() -> None:
    layer = make_layer()
    donor = layer.donors[1]
    with pytest.raises(ValueError, match="exactly one"):
        replace(donor, delta=None)
    with pytest.raises(ValueError, match="exactly one"):
        replace(donor, response_delta=layer.fit)
    functional = replace(donor, delta=None, response_delta=layer.fit)
    for bad in (
        replace(functional, response_delta=layer.fit[:-1]),
        replace(functional, response_delta=layer.fit * torch.nan),
        replace(functional, cone_projected=False),
        replace(functional, mink_clean=False),
    ):
        with pytest.raises(ValueError):
            AtomicMicroExpertFactorizer().factorize(layer._replace(donors=(bad,)))
    with pytest.raises(TypeError, match="weight"):
        AtomicMicroExpertFactorizer(static_merged_sum=True).factorize(
            layer._replace(donors=(functional,))
        )


def test_factorization_config_uses_one_donor_panel() -> None:
    path = Path(__file__).parents[1] / "configs/atomic_micro_expert_factorizer.json"
    settings = json.loads(path.read_text())
    controls = settings.pop("controls")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        layer = make_layer()
    sizes = {}
    for mode, flags in controls.items():
        factor = AtomicMicroExpertFactorizer(**settings, **flags)
        assert factor.mode == mode
        bank = factor.factorize(layer)
        sizes[mode] = len(bank.atoms)
        assert bank.coefficients.shape == (len(layer.donors), len(bank.atoms))
    assert sizes == {"obs_svd": 64, "unaligned_raw_svd": 64, "static_merged_sum": 0}
